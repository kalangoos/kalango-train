//! Installing, repairing and removing, as the window and the command line ask for it.
//!
//! There is one way in: [`Setup::install`] looks at what is there, fetches only what is missing or changed, puts a new
//! environment together beside the one in use, proves that it trains, and only then gives it the name in use. So a cut,
//! a cancel or a full disk leaves what there was, and the next time goes on from the files already fetched.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader};
use std::os::fd::AsRawFd;
use std::os::unix::fs::MetadataExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::Duration;

use serde::Serialize;
use train_runner::env::{Tool, SYSTEM};
use train_runner::installed::{self, State, CURRENT, STATE};
use train_runner::isolated;
use train_runner::output::Output;
use train_runner::own::{Kept, Own, OwnError, HERS};

use crate::fetch::{self, Failure, Item};
use crate::helper::{Line, HELPER};
use crate::manifest::{self, Manifest, Model};
use crate::unpack::{self, Made, PYTHON, SOURCE};

/// Kept free besides what is written.
const MARGIN: u64 = 2 << 30;
/// Of the standalone Python, whose size its list does not tell: what to count for it, fetched and installed.
const PYTHON_SIZE: u64 = 150 << 20;

/// What a wheel may hold besides what the manifest counted: commands that are not installed and its own list.
const SLACK: u64 = 4 << 20;

const FETCHED: &str = "baixados";
const NEW: &str = "novo";
const OLD: &str = "velho";
const PROOF: &str = "prova";
const LOCK: &str = "trava";

/// Why this machine cannot have the environment. Told before anything is fetched.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Blocker {
    #[error("o ambiente é de uma pessoa: não instale como root")]
    Root,
    #[error("este computador não tem placa de vídeo da NVIDIA, e o treino só roda nela")]
    NoGpu,
    #[error("há uma placa da NVIDIA, mas o driver dela não está instalado ou não está funcionando")]
    NoDriver,
    #[error("este kernel não isola o treino: {0}")]
    Kernel(String),
    #[error("o Python desta versão ainda não foi conferido com a publicação oficial")]
    Unconfirmed,
    #[error("faltam arquivos do sistema em {0}")]
    System(PathBuf),
    #[error("faltam {} GB de espaço: são precisos {}, e há {}", gb(needed - free), gb(*needed), gb(*free))]
    Disk { needed: u64, free: u64 },
}

/// What the person reads before accepting.
#[derive(Clone, Debug)]
pub struct Plan {
    /// Still to fetch, by where it comes from.
    pub downloads: Vec<(String, u64)>,
    /// Taken by the environment and by the model once installed.
    pub installed: u64,
    pub model: u64,
    /// Most that is taken during the installation, and what there is.
    pub needed: u64,
    pub free: u64,
    /// Name and licence of each part.
    pub licenses: Vec<(String, String)>,
    /// NVIDIA's, which the person accepts with NVIDIA.
    pub nvidia: Vec<String>,
    pub blockers: Vec<Blocker>,
    manifest: String,
}

/// The person's yes to a [`Plan`].
#[derive(Clone, Debug, Serialize)]
pub struct Accepted {
    manifest: String,
    who: String,
    at_ns: i64,
}

impl Plan {
    pub fn download(&self) -> u64 {
        self.downloads.iter().map(|(_, n)| n).sum()
    }

    /// Only after the person, reading this plan, said yes.
    pub fn accept(&self, who: &str) -> Accepted {
        Accepted { manifest: self.manifest.clone(), who: who.into(), at_ns: train_core::time::now_ns() }
    }
}

/// Where the last proof that failed wrote, under [`Setup::root`].
pub const PROOF_LOG: &str = "prova/prova.log";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Checking,
    Downloading,
    Installing,
    Proving,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    Step(Step),
    /// Bytes of the download so far, what was already there included.
    Bytes { done: u64, total: u64 },
    /// What was not deleted of the environment that gave way to the new one, and why: to be shown at the end.
    Stayed(Vec<Kept>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    Absent,
    /// Installed and as it was installed.
    Ready,
    /// Made from the manifest of another version of the program.
    Old,
    /// These files changed.
    Broken(Vec<String>),
}

#[derive(Debug, thiserror::Error)]
pub enum SetupError {
    #[error(transparent)]
    Blocked(#[from] Blocker),
    #[error("{0}")]
    Step(#[from] Failure),
    #[error(transparent)]
    Own(#[from] OwnError),
    #[error("cancelado")]
    Canceled,
    #[error("já há uma instalação em andamento")]
    Busy,
    #[error("o que foi aceito é de outra versão do ambiente: leia e aceite de novo")]
    OtherPlan,
    #[error("o ambiente foi montado, mas não treinou: {0}")]
    Proof(String),
    #[error("E/S em {0}: {1}")]
    Io(PathBuf, std::io::Error),
}

fn gb(n: u64) -> String {
    format!("{:.1}", n as f64 / 1e9).replace('.', ",")
}

/// Where things are. [`Setup::system`] is the product's; tests make their own.
pub struct Setup {
    pub root: PathBuf,
    /// liquid-finetune as the system ships it.
    pub source: PathBuf,
    pub hub: PathBuf,
    pub helper: PathBuf,
    pub manifest: Manifest,
    pub manifest_id: String,
    pub mirror: Option<String>,
    /// Where the kernel tells the cards and NVIDIA's driver.
    pub pci: PathBuf,
    pub driver: PathBuf,
}

impl Setup {
    pub fn system() -> Setup {
        Setup {
            root: installed::root(),
            source: Path::new(SYSTEM).join("liquid-finetune"),
            hub: train_runner::code::hub_cache(),
            helper: train_runner::sandbox::beside(HELPER).unwrap_or_else(|_| HELPER.into()),
            manifest: manifest::manifest(),
            manifest_id: manifest::id(),
            mirror: None,
            pci: "/sys/bus/pci/devices".into(),
            driver: "/proc/driver/nvidia/version".into(),
        }
    }

    fn current(&self) -> PathBuf {
        self.root.join(CURRENT)
    }

    /// Whole reads every byte (tens of seconds); otherwise sizes and dates.
    pub fn status(&self, whole: bool) -> Status {
        // without its list it is no environment: never installed, or removed and only files of the person's are left
        if !self.current().join(STATE).exists() {
            return Status::Absent;
        }
        match State::read(&self.current()) {
            Err(e) => Status::Broken(vec![e.to_string()]),
            Ok(s) if s.manifest != self.manifest_id => Status::Old,
            Ok(s) => match s.changed(&self.current(), whole) {
                c if c.is_empty() => Status::Ready,
                c => Status::Broken(c),
            },
        }
    }

    /// Bytes an installation that did not end left fetched: the next one goes on from them.
    pub fn fetched(&self) -> u64 {
        let files = std::fs::read_dir(self.root.join(FETCHED)).into_iter().flatten().flatten();
        files.filter_map(|f| f.metadata().ok()).map(|m| m.len()).sum()
    }

    /// Whether some program is installing or removing right now.
    pub fn busy(&self) -> bool {
        let Ok(f) = std::fs::File::open(self.root.join(LOCK)) else { return false };
        // SAFETY: a descriptor this function holds; what it takes goes with it
        unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) != 0 }
    }

    /// What the machine lacks, without looking at the disk's room.
    pub fn machine(&self) -> Vec<Blocker> {
        let mut b = Vec::new();
        // SAFETY: only reads this process's user
        if unsafe { libc::geteuid() } == 0 {
            b.push(Blocker::Root);
        }
        match (nvidia_card(&self.pci), self.driver.exists()) {
            (_, true) => {}
            (true, false) => b.push(Blocker::NoDriver),
            (false, false) => b.push(Blocker::NoGpu),
        }
        if let Err(e) = train_runner::sandbox::landlock_abi().and_then(train_runner::sandbox::abi_is_enough) {
            b.push(Blocker::Kernel(e));
        }
        if !self.manifest.python.confirmed && !cfg!(debug_assertions) {
            b.push(Blocker::Unconfirmed);
        }
        for p in [&self.source, &self.helper] {
            if !p.exists() {
                b.push(Blocker::System(p.clone()));
            }
        }
        b
    }

    pub fn plan(&self) -> Plan {
        let missing = self.missing_origins();
        let items = self.items(&missing);
        let have = |i: &Item| {
            let dir = self.root.join(FETCHED);
            let len = |p: PathBuf| p.metadata().map_or(0, |m| m.len());
            len(dir.join(&i.sha256)).max(len(dir.join(format!("{}.part", i.sha256))))
        };
        let mut downloads: BTreeMap<String, u64> = BTreeMap::new();
        for i in &items {
            let host = i.url.split('/').nth(2).unwrap_or_default().to_owned();
            *downloads.entry(host).or_default() += i.size.unwrap_or(PYTHON_SIZE / 5).saturating_sub(have(i));
        }
        let m = &self.manifest;
        let installed = m.wheels.iter().map(|w| w.installed).sum::<u64>() + PYTHON_SIZE;
        let model = m.models.iter().flat_map(|m| &m.files).map(|f| f.size).sum();
        // intact packages are linked, not copied
        let unpacked = m.wheels.iter().filter(|w| missing.contains(&w.name)).map(|w| w.installed).sum::<u64>();
        let needed = if items.is_empty() { 0 } else { downloads.values().sum::<u64>() + unpacked + PYTHON_SIZE + MARGIN };
        let free = free_of(&self.root);
        let mut blockers = self.machine();
        if needed > free {
            blockers.push(Blocker::Disk { needed, free });
        }
        let models: u64 = self.missing_models().iter().flat_map(|m| &m.files).map(|f| f.size).sum();
        // on the same disk the files fetched only change place
        if device(&self.hub) != device(&self.root) && models + MARGIN > free_of(&self.hub) && models > 0 {
            blockers.push(Blocker::Disk { needed: models + MARGIN, free: free_of(&self.hub) });
        }
        let mut licenses = vec![(format!("Python {}", m.python.version), m.python.license.clone())];
        licenses.extend(m.models.iter().map(|m| (m.id.clone(), m.license.clone())));
        licenses.extend(m.wheels.iter().map(|w| (format!("{} {}", w.name, w.version), w.license.clone())));
        let nvidia = m.wheels.iter().filter(|w| w.nvidia()).map(|w| w.name.clone()).collect();
        Plan { downloads: downloads.into_iter().collect(), installed, model, needed, free, licenses, nvidia, blockers, manifest: self.manifest_id.clone() }
    }

    /// The packages (with `python` and `liquid-finetune`) that are not there as installed.
    fn missing_origins(&self) -> BTreeSet<String> {
        let all = || self.manifest.wheels.iter().map(|w| w.name.clone()).chain([PYTHON.into(), SOURCE.into()]);
        let current = self.current();
        let Ok(state) = State::read(&current) else { return all().collect() };
        if state.manifest != self.manifest_id {
            return all().collect();
        }
        let known: BTreeSet<&String> = state.files.values().map(|s| &s.from).collect();
        let changed = state.changed(&current, true);
        let mut missing: BTreeSet<String> = all().filter(|n| !known.contains(n)).collect();
        missing.extend(changed.iter().filter_map(|f| state.files.get(f)).map(|s| s.from.clone()));
        missing
    }

    fn missing_models(&self) -> Vec<&Model> {
        let there = |m: &&Model| {
            let dir = snapshot(&self.hub, m);
            m.files.iter().all(|f| train_runner::consent::sha256_file(&dir.join(&f.path)).is_ok_and(|s| s == f.sha256))
        };
        self.manifest.models.iter().filter(|m| !there(m)).collect()
    }

    fn items(&self, missing: &BTreeSet<String>) -> Vec<Item> {
        let m = &self.manifest;
        let mut items = Vec::new();
        if missing.contains(PYTHON) {
            items.push(Item { name: PYTHON.into(), url: m.python.url.clone(), sha256: m.python.sha256.clone(), size: None });
        }
        let wheels = m.wheels.iter().filter(|w| missing.contains(&w.name));
        items.extend(wheels.map(|w| Item { name: w.name.clone(), url: w.url.clone(), sha256: w.sha256.clone(), size: Some(w.size) }));
        for model in self.missing_models() {
            let file = |f: &manifest::ModelFile| Item { name: format!("{}/{}", model.id, f.path), url: model.url(f), sha256: f.sha256.clone(), size: Some(f.size) };
            items.extend(model.files.iter().map(file));
        }
        items
    }

    /// Installs, or puts right what is there. Returns when the environment in use is whole and trained a step.
    pub fn install(&self, accepted: &Accepted, cancel: &AtomicBool, event: &mut dyn FnMut(Event)) -> Result<(), SetupError> {
        if accepted.manifest != self.manifest_id {
            return Err(SetupError::OtherPlan);
        }
        let io = |e| SetupError::Io(self.root.clone(), e);
        // a folder there that this app did not make is not touched
        let own = match Own::open(&self.root)? {
            Some(own) => own,
            None => Own::begin(&self.root)?,
        };
        let _only_one = self.lock(&own)?;
        event(Event::Step(Step::Checking));
        if let Some(b) = self.plan().blockers.into_iter().next() {
            return Err(b.into());
        }
        let text = serde_json::to_vec_pretty(accepted).unwrap_or_default();
        own.here().write(Path::new("aceite.json"), &text, 0o600).map_err(io)?;
        let fetched = match own.folder(FETCHED).map_err(io)? {
            Some(there) => there,
            None => own.make(FETCHED).map_err(io)?,
        };

        let missing = self.missing_origins();
        let items = self.items(&missing);
        if !items.is_empty() {
            event(Event::Step(Step::Downloading));
            self.download(&own, fetched.path(), items, cancel, event)?;
        }
        if !missing.is_empty() || self.status(false) != Status::Ready {
            event(Event::Step(Step::Installing));
            let made = self.put_together(&own, fetched.path(), &missing, cancel);
            let done = made.and_then(|()| {
                event(Event::Step(Step::Proving));
                self.prove(&own, cancel)
            });
            if let Err(e) = done {
                let _ = own.delete(NEW);
                return Err(e);
            }
            let stayed = swap(&own).map_err(io)?;
            if !stayed.is_empty() {
                event(Event::Stayed(stayed));
            }
        }
        self.place_models(&own, &fetched)?;
        own.delete(FETCHED).map_err(io)
    }

    /// Deletes the environment and what was fetched for it and, when asked, the model this app put in the hub's folder.
    /// Only what the record in [`Setup::root`] proves this app made: what stays is returned, with why, to be shown.
    pub fn remove(&self, models: bool) -> Result<Vec<Kept>, SetupError> {
        let Some(own) = Own::open(&self.root)? else {
            let models = self.manifest.models.iter().filter(|_| models).map(|m| repo(&self.hub, m));
            let there = std::iter::once(self.root.clone()).chain(models).filter(|p| p.symlink_metadata().is_ok());
            return Ok(there.map(|path| Kept { path, why: HERS.into() }).collect());
        };
        let _only_one = self.lock(&own)?;
        let mut kept = Vec::new();
        let io = |e| SetupError::Io(self.root.clone(), e);
        // what was in use goes file by file: she may have put something there
        kept.extend(delete_items(&own, CURRENT));
        kept.extend(delete_old(&own).map_err(io)?);
        // these were only ever this app's work in progress
        for name in [NEW, FETCHED, PROOF] {
            kept.extend(own.delete(name).err().map(|e| Kept { path: self.root.join(name), why: e.to_string() }));
        }
        if models && self.hub.is_dir() {
            let hub = own.placing(&self.hub).map_err(|e| SetupError::Io(self.hub.clone(), e))?;
            for m in &self.manifest.models {
                let stayed = hub.delete(Path::new(&folder(m)));
                kept.extend(stayed.unwrap_or_else(|e| vec![Kept { path: repo(&self.hub, m), why: e.to_string() }]));
            }
        }
        Ok(kept)
    }

    /// One installation at a time, whatever program asks. The kernel undoes it when this process ends.
    fn lock(&self, own: &Own) -> Result<Locked, SetupError> {
        let f = own.lock_file(LOCK).map_err(|e| SetupError::Io(self.root.join(LOCK), e))?;
        // SAFETY: a descriptor this function holds
        match unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } {
            0 => Ok(Locked(f)),
            _ => Err(SetupError::Busy),
        }
    }

    fn download(&self, own: &Own, dir: &Path, files: Vec<Item>, cancel: &AtomicBool, event: &mut dyn FnMut(Event)) -> Result<(), SetupError> {
        let expected = |size: Option<u64>| size.unwrap_or(PYTHON_SIZE / 5);
        let mut total: u64 = files.iter().map(|f| expected(f.size)).sum();
        let mut done: BTreeMap<String, u64> = BTreeMap::new();
        let order = fetch::Order { dir: dir.into(), files, hosts: manifest::HOSTS.iter().map(|h| h.to_string()).collect(), mirror: self.mirror.clone() };
        self.help(own, "baixar", &order, cancel, &mut |line| {
            if let Line::Progress(p) = line {
                done.insert(p.name, p.done);
                let sum = done.values().sum();
                total = total.max(sum);
                event(Event::Bytes { done: sum, total });
            }
        })
    }

    /// The new environment: what is intact in the one in use, linked, and the rest out of the archives.
    fn put_together(&self, own: &Own, fetched: &Path, missing: &BTreeSet<String>, cancel: &AtomicBool) -> Result<(), SetupError> {
        let io = |p: &Path| { let p = p.to_path_buf(); move |e| SetupError::Io(p, e) };
        let made = own.delete(NEW).and_then(|_| own.make(NEW)).map_err(io(&self.root))?;
        let new = made.path();
        let current = self.current();
        let mut files = match State::read(&current) {
            Ok(s) if s.manifest == self.manifest_id => s.files,
            _ => Made::new(),
        };
        files.retain(|_, seen| !missing.contains(&seen.from));
        for (name, seen) in &files {
            let to = new.join(name);
            std::fs::create_dir_all(to.parent().unwrap_or(new)).map_err(io(&to))?;
            match &seen.link {
                Some(target) => std::os::unix::fs::symlink(target, &to).map_err(io(&to))?,
                None => std::fs::hard_link(current.join(name), &to).map_err(io(&to))?,
            }
        }
        let wheels = self.manifest.wheels.iter().filter(|w| missing.contains(&w.name)).map(part).collect();
        let order = unpack::Order {
            dir: fetched.into(),
            python: missing.contains(PYTHON).then(|| self.manifest.python.sha256.clone()),
            wheels,
            source: missing.contains(SOURCE).then(|| self.source.clone()),
            dest: new.into(),
        };
        self.help(own, "instalar", &order, cancel, &mut |_| {})?;
        let report = new.join(unpack::REPORT);
        let text = std::fs::read(&report).map_err(io(&report))?;
        made.remove(Path::new(unpack::REPORT)).map_err(io(&report))?;
        let unpacked: Made = serde_json::from_slice(&text).map_err(|e| Failure::Other(e.to_string()))?;
        files.extend(unpacked);
        let state = State { manifest: self.manifest_id.clone(), files };
        let text = serde_json::to_vec(&state).map_err(|e| Failure::Other(e.to_string()))?;
        std::fs::write(new.join(STATE), text).map_err(io(new))?;
        own.note_items(NEW, state.files.keys().map(String::as_str).chain([STATE])).map_err(io(new))
    }

    /// Trains a small model with the new environment, in the isolation of every training.
    fn prove(&self, own: &Own, cancel: &AtomicBool) -> Result<(), SetupError> {
        let failed = |e: &dyn std::fmt::Display| SetupError::Proof(e.to_string());
        let io = |e| SetupError::Io(self.root.join(PROOF), e);
        let here = own.delete(PROOF).and_then(|_| own.make(PROOF)).map_err(io)?;
        let work = here.path();
        let out = here.sub(Path::new("saidas")).map_err(io)?;
        let home = here.sub(Path::new(isolated::HOME_DIR)).map_err(io)?;
        let tool = Tool { repo: self.root.join(NEW), memory_max: "12G".into(), llama_cpp: None };
        let launcher = isolated::launcher(&here).map_err(|e| failed(&e))?;
        let mut policy = isolated::base_policy(&tool, work, &home, out.path()).map_err(|e| failed(&e))?;
        policy.read.push(launcher.clone());
        let log = here.create(Path::new("prova.log"), 0o600).map_err(|e| failed(&e))?;
        let err = log.try_clone().map_err(|e| failed(&e))?;
        let args = [launcher.display().to_string(), "prove".into()];
        let mut child = isolated::start(&tool, "instalação do ambiente", &policy, &work.join("isolamento.json"), &args, [Stdio::null(), log.into(), err.into()]).map_err(|e| failed(&e))?;
        while child.try_wait().map_err(|e| failed(&e))?.is_none() {
            if cancel.load(Ordering::Relaxed) {
                let _ = child.cancel(Duration::from_secs(1));
                let _ = child.wait();
                return Err(SetupError::Canceled);
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        let status = child.wait().map_err(|e| failed(&e))?;
        if !status.success() {
            let text = here.tail(Path::new("prova.log"), 4096).unwrap_or_default();
            let last = text.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("sem mensagem");
            return Err(SetupError::Proof(train_runner::output::clean(last)));
        }
        own.delete(PROOF).map_err(io)
    }

    /// The model goes where the programs of Hugging Face keep theirs, in the same shape.
    fn place_models(&self, own: &Own, fetched: &Output) -> Result<(), SetupError> {
        let io = |e| SetupError::Io(self.hub.clone(), e);
        for m in self.missing_models() {
            std::fs::create_dir_all(&self.hub).map_err(io)?;
            let hub = own.placing(&self.hub).map_err(io)?;
            let (repo, snap) = (PathBuf::from(folder(m)), snapshot(Path::new(""), m));
            let blobs = repo.join("blobs");
            hub.folder(&blobs).map_err(io)?;
            for f in &m.files {
                let link = snap.join(&f.path);
                // a good file of the person's stays hers
                if train_runner::consent::sha256_file(&self.hub.join(&link)).is_ok_and(|s| s == f.sha256) {
                    continue;
                }
                hub.folder(link.parent().unwrap_or(&snap)).map_err(io)?;
                hub.file(&blobs.join(&f.sha256), fetched, Path::new(&f.sha256), &f.sha256).map_err(io)?;
                let up: PathBuf = Path::new(&f.path).components().map(|_| "..").collect();
                hub.link(&link, &Path::new("..").join(up).join("blobs").join(&f.sha256)).map_err(io)?;
            }
            hub.folder(&repo.join("refs")).map_err(io)?;
            hub.text(&repo.join("refs/main"), &m.revision).map_err(io)?;
        }
        match self.missing_models().first() {
            Some(m) => Err(Failure::Hash(m.id.clone()).into()),
            None => Ok(()),
        }
    }

    /// Runs a step of the helper to its end, with nothing of this process's environment.
    fn help<O: Serialize>(&self, own: &Own, step: &str, order: &O, cancel: &AtomicBool, on: &mut dyn FnMut(Line)) -> Result<(), SetupError> {
        let file = self.root.join("ordem.json");
        own.here().write(Path::new("ordem.json"), &serde_json::to_vec(order).unwrap_or_default(), 0o600).map_err(|e| SetupError::Io(file.clone(), e))?;
        let mut c = Command::new(&self.helper);
        c.arg(step).arg(&file).env_clear().stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
        // SAFETY: prctl and nice are async-signal-safe and touch only the child
        unsafe {
            c.pre_exec(|| {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
                libc::nice(10);
                Ok(())
            });
        }
        let mut child = c.spawn().map_err(|e| SetupError::Io(self.helper.clone(), e))?;
        let out = child.stdout.take().expect("stdout pedido acima");
        let (tx, lines) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            for line in BufReader::new(out).lines().map_while(Result::ok) {
                let _ = serde_json::from_str::<Line>(&line).map(|l| tx.send(l));
            }
        });
        let mut end = None;
        let canceled = loop {
            if cancel.load(Ordering::Relaxed) {
                break true;
            }
            match lines.recv_timeout(Duration::from_millis(100)) {
                Ok(Line::Progress(p)) => on(Line::Progress(p)),
                Ok(line) => end = Some(line),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break false,
            }
        };
        if canceled {
            // what was received is in the `.part`, and the next time goes on from there
            let _ = child.kill();
        }
        let _ = child.wait();
        let _ = reader.join();
        match end {
            _ if canceled => Err(SetupError::Canceled),
            Some(Line::Done) => Ok(()),
            Some(Line::Failed(f)) => Err(f.into()),
            _ => Err(Failure::Other(format!("{HELPER} {step} parou sem dizer por quê")).into()),
        }
    }
}

fn part(w: &manifest::Wheel) -> unpack::Part {
    unpack::Part { name: w.name.clone(), sha256: w.sha256.clone(), limit: w.installed + SLACK, pth: w.pth.clone() }
}

/// The folder of a model in the hub's.
fn folder(m: &Model) -> String {
    format!("models--{}", m.id.replace('/', "--"))
}

fn repo(hub: &Path, m: &Model) -> PathBuf {
    hub.join(folder(m))
}

fn snapshot(hub: &Path, m: &Model) -> PathBuf {
    repo(hub, m).join("snapshots").join(&m.revision)
}

/// Puts the new environment in the place of the one in use. Returns what stayed of that one and why: a file the person
/// had put there is never deleted.
fn swap(own: &Own) -> std::io::Result<Vec<Kept>> {
    delete_old(own)?;
    if own.folder(CURRENT)?.is_some() {
        let mut free = (1..).map(|n| if n == 1 { OLD.to_owned() } else { format!("{OLD}-{n}") });
        let old = loop {
            let name = free.next().unwrap_or_default();
            if own.here().kind(Path::new(&name))?.is_none() {
                break name;
            }
        };
        own.rename(CURRENT, &old)?;
    }
    own.rename(NEW, CURRENT)?;
    delete_old(own)
}

/// The environments that were in use before, also the ones that stayed for a file of the person's.
fn delete_old(own: &Own) -> std::io::Result<Vec<Kept>> {
    let all = own.here().list(1)?;
    let names = all.iter().filter_map(|e| e.rel.to_str()).filter(|n| *n == OLD || n.strip_prefix(OLD).is_some_and(|r| r.starts_with('-')));
    Ok(names.flat_map(|n| delete_items(own, n)).collect())
}

fn delete_items(own: &Own, name: &str) -> Vec<Kept> {
    own.delete_items(name).unwrap_or_else(|e| vec![Kept { path: own.path().join(name), why: e.to_string() }])
}

/// Undone at the end even if a child being started has a copy of the descriptor for a moment.
struct Locked(std::fs::File);

impl Drop for Locked {
    fn drop(&mut self) {
        // SAFETY: a descriptor this value holds
        unsafe { libc::flock(self.0.as_raw_fd(), libc::LOCK_UN) };
    }
}

/// A display or compute card of NVIDIA's on the PCI bus, with or without a driver.
fn nvidia_card(devices: &Path) -> bool {
    let is = |dev: &Path, file: &str, start: &str| std::fs::read_to_string(dev.join(file)).is_ok_and(|t| t.starts_with(start));
    std::fs::read_dir(devices).into_iter().flatten().flatten().any(|d| is(&d.path(), "vendor", "0x10de") && is(&d.path(), "class", "0x03"))
}

/// The folder itself or the nearest above it that exists.
fn existing(p: &Path) -> &Path {
    p.ancestors().find(|a| a.exists()).unwrap_or(Path::new("/"))
}

fn device(p: &Path) -> u64 {
    existing(p).metadata().map_or(0, |m| m.dev())
}

fn free_of(p: &Path) -> u64 {
    use std::os::unix::ffi::OsStrExt;
    let Ok(path) = std::ffi::CString::new(existing(p).as_os_str().as_bytes()) else { return 0 };
    // SAFETY: a valid path and a struct of the right size, read only when the call says it filled it
    unsafe {
        let mut s: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(path.as_ptr(), &mut s) != 0 {
            return 0;
        }
        s.f_bavail * s.f_frsize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_card_is_found_on_the_bus_without_a_driver() {
        let dir = tempfile::tempdir().unwrap();
        let add = |name: &str, vendor: &str, class: &str| {
            let d = dir.path().join(name);
            std::fs::create_dir(&d).unwrap();
            std::fs::write(d.join("vendor"), vendor).unwrap();
            std::fs::write(d.join("class"), class).unwrap();
        };
        add("a", "0x8086\n", "0x030000\n");
        // the sound part of a card is not a card
        add("b", "0x10de\n", "0x040300\n");
        assert!(!nvidia_card(dir.path()));
        add("c", "0x10de\n", "0x030000\n");
        assert!(nvidia_card(dir.path()));
    }
}
