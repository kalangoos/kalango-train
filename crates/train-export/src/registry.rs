//! The model registry (PLANO §8, X08).
//!
//! The agent loads one path (`link`: in the KalangoOS, `~/.local/share/kalango/modelos/LFM3-1.7B-Q4_K_M.gguf`).
//! The first time the registry opens, the file at that path is the factory model: the registry takes a second name
//! for it (a hard link, same disk), writes itself down, and only then a symlink is renamed over the path. From then on:
//!
//! - **promote** needs a [`GatePass`] for that exact file (its SHA-256). It runs the smoke test the caller gives (load the
//!   model, ask it something) on the registry's own file, and only when it passes switches the symlink atomically (the
//!   path always resolves to a whole model). Wrong answers mark the candidate rejected; whatever ends the test, killed
//!   included, the agent's path never led to a model that did not pass it;
//! - **rollback** goes back to the model before the last switch, **restore** to an older point;
//! - **factory** goes back to the factory model, whatever happened before.
//!
//! The book (`registro.json`) only ever names a proven model as the active one: the factory model, or one whose smoke
//! test passed. A switch writes its intent (`troca.json`), moves the symlink, and only then writes the book. Cut
//! anywhere, the next opening finds a symlink that is not the book's model and puts the book's model back
//! ([`Registry::recovered`] says so). Every opening does this, under the lock.
//!
//! Every switch checks the target's SHA-256 against the registry first: a model file changed on disk is refused. An
//! opening only looks at the active one's size; [`Registry::check_active`] reads it whole, apart.

use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use train_eval::frontier::FACTORY_MODELS;
use train_eval::gate::{Decision, GatePass, SuiteResult};
use train_core::privacy::PersonApproval;
use train_runner::consent::sha256_file;
use train_runner::output::Output;
use train_runner::own::Own;

pub const FACTORY_ID: &str = "fabrica";

/// The longest display name, in characters.
pub const NAME_MAX: usize = 48;

/// The name a version gets when the person gives none: "kalango-assist-v3" for the third model added here.
pub fn default_name(number: usize) -> String {
    format!("kalango-assist-v{number}")
}

/// A display name as the registry keeps it: one line, no control or invisible characters, personal data replaced by
/// the curation's markers, at most [`NAME_MAX`] characters. Empty when nothing is left. Cleaned before it is cut, so
/// the cut can never leave half of a value the cleaning would have found.
pub fn clean_name(raw: &str) -> String {
    let visible: String = raw
        .chars()
        .filter(|c| !matches!(*c, '\u{ad}' | '\u{61c}' | '\u{180e}' | '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{206f}' | '\u{feff}'))
        .map(|c| if c.is_control() || c.is_whitespace() { ' ' } else { c })
        .collect();
    let line = visible.split_whitespace().collect::<Vec<_>>().join(" ");
    let scrubber = train_curate::PiiScrubber::new().with_system_identity();
    let clean = scrubber.scrub_texts(&[&line]).0.pop().unwrap_or_default();
    clean.chars().take(NAME_MAX).collect::<String>().trim().to_owned()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Factory,
    Candidate,
    Promoted,
    Rejected,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub id: String,
    pub state: State,
    /// Relative to the registry folder.
    pub file: PathBuf,
    pub sha256: String,
    pub bytes: u64,
    pub base: String,
    pub created_ns: i64,
    /// What produced it: job, consent, gate decision (free JSON for the screens).
    #[serde(default)]
    pub notes: serde_json::Value,
    /// The datasets it was trained on, each with whether it is synthetic test data only. Empty for a model added
    /// by hand (unknown provenance). Decides whether its answers may go to a cloud judge.
    #[serde(default)]
    pub trained_on: Vec<(String, bool)>,
    /// The very files it was trained on. Empty: not known, and then no frozen evaluation can be shown to be free of
    /// them, so it is never promoted.
    #[serde(default)]
    pub data: Vec<TrainedFile>,
    /// The dataset versions (the store's ids) those files came from, when known.
    #[serde(default)]
    pub versions: Vec<i64>,
    /// The conversations its items came from, as hashes ([`train_curate::contamination::origin_hashes`]): an item that is
    /// withdrawn later still says here which conversation the model saw.
    #[serde(default)]
    pub origins: Vec<String>,
    /// What the person calls it, already cleaned ([`clean_name`]). Only ever shown: files and lookups use `id`.
    /// Empty (a registry written before names existed): [`Book::display_name`] gives the default.
    #[serde(default)]
    pub name: String,
    /// The pinned safety suite's result in its last gate run; `None` when it never went through one.
    #[serde(default)]
    pub safety: Option<SuiteResult>,
    /// The person put it away: a candidate or a rejected one that leaves the lists of what waits. Nothing is deleted.
    #[serde(default)]
    pub archived: bool,
}

/// A training file by its content: where it was and its SHA-256, from the person's consent.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TrainedFile {
    pub paths: Vec<PathBuf>,
    pub sha256: String,
}

impl TrainedFile {
    /// The files the person consented to. The run's own copy is gone by then: it ends with the run.
    pub fn of_data(data: &[(PathBuf, String)]) -> Vec<TrainedFile> {
        data.iter().map(|(p, sha)| TrainedFile { paths: vec![p.clone()], sha256: sha.clone() }).collect()
    }
}

impl TrainedFile {
    /// What the consent kept in the run folder `work` says it trained on.
    pub fn of_consent(work: &Path) -> Option<Vec<TrainedFile>> {
        #[derive(Deserialize)]
        struct Consent {
            data: Vec<(PathBuf, String)>,
        }
        let c: Consent = serde_json::from_str(&train_runner::files::text(&work.join("consentimento.json"), train_runner::files::SMALL).ok()?).ok()?;
        (!c.data.is_empty()).then(|| TrainedFile::of_data(&c.data))
    }
}

impl Entry {
    fn keep(&mut self, notes: Vec<(&str, serde_json::Value)>) {
        if !self.notes.is_object() {
            self.notes = serde_json::json!({});
        }
        for (key, value) in notes {
            self.notes[key] = value;
        }
    }

    pub fn provenance(&self) -> train_eval::frontier::ModelProvenance {
        use train_eval::frontier::ModelProvenance;
        match self.state {
            State::Factory => ModelProvenance::Factory,
            _ if self.trained_on.is_empty() => ModelProvenance::Unknown,
            _ => ModelProvenance::Trained { datasets: self.trained_on.clone() },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RestorePoint {
    pub ts_ns: i64,
    pub from: String,
    pub to: String,
    pub reason: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Book {
    pub entries: Vec<Entry>,
    pub active: String,
    /// Restore points, a stack: a promotion or a factory reset pushes the model it replaced; a rollback pops the top
    /// and goes back to it; a promotion undone by a failed smoke test pops its own point. Switching back never pushes,
    /// so a rollback can only ever reach a model that was active by the gate (promoted) or the factory one.
    pub history: Vec<RestorePoint>,
    /// Every switch, in order, for the screens (never read to decide anything).
    #[serde(default)]
    pub log: Vec<RestorePoint>,
}

impl Book {
    /// 1 for the first model added here, 2 for the second… (the factory one has none).
    pub fn number(&self, id: &str) -> Option<usize> {
        self.entries.iter().filter(|e| e.state != State::Factory).position(|e| e.id == id).map(|i| i + 1)
    }

    /// The number the next model added gets.
    pub fn next_number(&self) -> usize {
        self.entries.iter().filter(|e| e.state != State::Factory).count() + 1
    }

    /// The name to show for a model added here (the factory one has none).
    pub fn display_name(&self, id: &str) -> Option<String> {
        let n = self.number(id)?;
        let name = self.entries.iter().find(|e| e.id == id).map(|e| e.name.trim()).unwrap_or_default();
        Some(if name.is_empty() { default_name(n) } else { name.to_owned() })
    }
}

#[derive(Debug, thiserror::Error)]
pub enum RegistryError {
    #[error("E/S em {0}: {1}")]
    Io(PathBuf, String),
    #[error("{0} não existe ou não é um modelo: o registro precisa do modelo de fábrica nesse caminho na primeira vez")]
    NoFactory(PathBuf),
    #[error("nenhum modelo provado do registro está inteiro no disco: {0} ficou como estava; reinstale o modelo de fábrica")]
    NothingProven(PathBuf),
    #[error("{0} e o registro estão em discos diferentes: a troca precisa ser um rename atômico")]
    CrossDevice(PathBuf),
    #[error("modelo {0} desconhecido")]
    Unknown(String),
    #[error("o arquivo do modelo {0} mudou no disco (SHA-256 {1} ≠ {2}): recusado")]
    Tampered(String, String, String),
    #[error("a autorização do portão é para outro arquivo ({0}), não para {1}")]
    WrongPass(String, String),
    #[error("a decisão do portão é sobre outro arquivo ({0}), não sobre {1}")]
    WrongDecision(String, String),
    #[error("só um candidato pode ser promovido; {0} está em {1:?}")]
    NotCandidate(String, State),
    #[error("o teste de fumaça falhou com {0}, que ficou reprovado; o agente continua em {1} ({2})")]
    SmokeFailed(String, String, String),
    #[error("a promoção de {0} foi cancelada; o agente continua em {1}")]
    Cancelled(String, String),
    /// Nothing was learnt about the model: it stays a candidate, with nothing changed.
    #[error("o teste de fumaça de {0} não chegou a rodar: {1}. Nada mudou e ele continua candidato: tente de novo")]
    NotTested(String, String),
    #[error("não há ponto de restauração")]
    NoRestorePoint,
    #[error("{0} está em {1:?}: só um candidato ou um reprovado pode ser arquivado")]
    NotArchivable(String, State),
    #[error("{0} está arquivado: tire-o do arquivo antes")]
    Archived(String),
    #[error("o ponto de restauração leva a {0}, que está em {1:?}: só se volta a um modelo promovido ou ao de fábrica")]
    NotRestorable(String, State),
    #[error("voltar a um ponto que não é o último precisa da aprovação da pessoa")]
    NeedsPerson,
}

/// What an opening had to undo: the agent's path did not hold the model the book proves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recovered {
    /// What was there: a model's id, or the file or place it led to.
    pub left: String,
    /// The proven model put back.
    pub to: String,
}

/// The registry's lock, held until it is dropped.
pub struct Lock {
    _file: std::fs::File,
    root: PathBuf,
}

/// A switch under way (`troca.json`), written before the symlink moves and removed after the book is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Intent {
    pub from: String,
    pub to: String,
    pub ts_ns: i64,
}

const BOOK: &str = "registro.json";
const INTENT: &str = "troca.json";
/// How the log tells a model was left because its file changed ([`Registry::check_active`]).
pub const CHANGED: &str = "recuperação: o arquivo do modelo ativo mudou no disco";

/// Where a test can cut the power: between any two steps that reach the disk.
#[cfg(not(test))]
fn cut() {}
#[cfg(test)]
thread_local!(static CUT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) });
#[cfg(test)]
fn cut() {
    match CUT.get() {
        Some(0) => panic!("cut"),
        n => CUT.set(n.map(|n| n - 1)),
    }
}

/// What to keep in a model's notes, by key.
pub type Notes = Vec<(&'static str, serde_json::Value)>;

/// Why a promotion ends before the switch.
#[derive(Clone, Debug, PartialEq)]
pub enum Undo {
    /// The model answered the smoke test wrong: the candidate is rejected, with these notes.
    Failed { why: String, notes: Notes },
    /// The person cancelled: the candidate stays one.
    Cancelled,
    /// The test did not run (no room on the GPU, a server that did not start): the candidate stays one.
    NotTested(String),
}

fn now_ns() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as i64).unwrap_or(0)
}

fn io(p: &Path, e: impl std::fmt::Display) -> RegistryError {
    RegistryError::Io(p.to_path_buf(), e.to_string())
}

fn fsync_dir(dir: &Path) {
    if let Ok(f) = std::fs::File::open(dir) {
        let _ = f.sync_all();
    }
}

fn same_file(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    let id = |p: &Path| std::fs::metadata(p).map(|m| (m.dev(), m.ino()));
    id(a).is_ok_and(|x| id(b).is_ok_and(|y| x == y))
}

pub struct Registry {
    root: PathBuf,
    link: PathBuf,
    book: Book,
    recovered: Option<Recovered>,
}

/// Writes `name` in `root` whole: a synced temporary file renamed over it.
fn write_whole(root: &Path, name: &str, text: &str) -> Result<(), RegistryError> {
    let (path, tmp) = (root.join(name), root.join(format!(".{name}.novo-{}-{}", std::process::id(), now_ns())));
    let mut f = std::fs::File::create_new(&tmp).map_err(|e| io(&tmp, e))?;
    f.write_all(text.as_bytes()).map_err(|e| io(&tmp, e))?;
    f.sync_all().map_err(|e| io(&tmp, e))?;
    cut();
    std::fs::rename(&tmp, &path).map_err(|e| io(&path, e))?;
    fsync_dir(root);
    cut();
    Ok(())
}

/// The switch that was under way, when one was cut (or still runs: see [`Registry::busy`]).
pub fn intent(root: &Path) -> Option<Intent> {
    serde_json::from_str(&train_runner::files::text(&root.join(INTENT), train_runner::files::SMALL).ok()?).ok()
}

impl Registry {
    /// The book as it is on disk, without waiting for anyone, undoing anything or creating a registry.
    pub fn read(root: &Path) -> Option<Book> {
        serde_json::from_str(&train_runner::files::text(&root.join(BOOK), train_runner::files::LARGE).ok()?).ok()
    }

    /// Opens (or creates, adopting the factory model at `link`) the registry in `root`, waiting for its lock. Whoever
    /// already holds it, or will change something, uses [`Registry::open_with`].
    pub fn open(root: &Path, link: &Path) -> Result<Registry, RegistryError> {
        Registry::open_with(&Registry::lock(root)?, link)
    }

    /// Opens the registry under its lock, after putting back the model the book proves if the agent's path holds
    /// anything else.
    pub fn open_with(lock: &Lock, link: &Path) -> Result<Registry, RegistryError> {
        let root = lock.root.as_path();
        // the symlink is read from its own folder, and the book from anywhere: only whole paths are written
        let link = &std::path::absolute(link).map_err(|e| io(link, e))?;
        std::fs::create_dir_all(root.join("modelos")).map_err(|e| io(root, e))?;
        let path = root.join(BOOK);
        if !path.is_file() {
            return Registry::adopt(root, link);
        }
        let text = train_runner::files::text(&path, train_runner::files::LARGE).map_err(|e| io(&path, e))?;
        let book: Book = serde_json::from_str(&text).map_err(|e| io(&path, e))?;
        let mut r = Registry { root: root.to_path_buf(), link: link.to_path_buf(), book, recovered: None };
        r.recover()?;
        Ok(r)
    }

    /// The first opening. The path holds a whole model at every step: the registry's name for the file and the book
    /// come first, the symlink last. Cut before the book, the next opening starts over.
    fn adopt(root: &Path, link: &Path) -> Result<Registry, RegistryError> {
        let no = || RegistryError::NoFactory(link.to_path_buf());
        let rel = PathBuf::from(FACTORY_ID).join(link.file_name().ok_or_else(no)?);
        let dest = root.join(&rel);
        std::fs::create_dir_all(dest.parent().unwrap_or(root)).map_err(|e| io(root, e))?;
        // the agent's own file, not yet a link of a registry
        let whole = std::fs::symlink_metadata(link).is_ok_and(|m| m.is_file());
        if std::fs::symlink_metadata(&dest).is_ok() {
            // an adoption that was cut left this name for the very same file; anything else stays, and so does the link
            if whole && !same_file(link, &dest) {
                return Err(io(&dest, "já existe, e não é trocado"));
            }
        } else if whole {
            std::fs::hard_link(link, &dest).map_err(|e| if e.raw_os_error() == Some(libc::EXDEV) { RegistryError::CrossDevice(link.to_path_buf()) } else { io(link, e) })?;
            fsync_dir(dest.parent().unwrap_or(root));
        }
        if !dest.is_file() {
            return Err(no());
        }
        cut();
        let md = std::fs::metadata(&dest).map_err(|e| io(&dest, e))?;
        let mut r = Registry { root: root.to_path_buf(), link: link.to_path_buf(), book: Book::default(), recovered: None };
        r.book.entries.push(Entry {
            id: FACTORY_ID.into(),
            state: State::Factory,
            sha256: sha256_file(&dest).map_err(|e| io(&dest, e))?,
            file: rel,
            bytes: md.len(),
            base: link.file_name().unwrap_or_default().to_string_lossy().into_owned(),
            created_ns: now_ns(),
            notes: serde_json::json!({"origem": "modelo de fábrica adotado na primeira abertura do registro"}),
            trained_on: Vec::new(),
            data: Vec::new(),
            versions: Vec::new(),
            origins: Vec::new(),
            name: String::new(),
            safety: None,
            archived: false,
        });
        r.book.active = FACTORY_ID.into();
        r.save()?;
        r.point_link(&dest)?;
        Ok(r)
    }

    /// Puts the proven model back when the book or the agent's path holds another one, and says so.
    fn recover(&mut self) -> Result<(), RegistryError> {
        self.reinstall_factory()?;
        let usable = |r: &Registry, id: &str| r.entry(id).is_some_and(|e| matches!(e.state, State::Factory | State::Promoted) && std::fs::metadata(r.path_of(e)).is_ok_and(|m| m.is_file() && m.len() == e.bytes));
        let was = self.book.active.clone();
        if !usable(self, &was) {
            // a book of before this rule (a candidate active during its test), or a file that is gone
            let points = self.book.history.iter().rev().map(|p| p.from.clone());
            let back = points.chain([FACTORY_ID.to_owned()]).find(|id| usable(self, id)).ok_or_else(|| RegistryError::NothingProven(self.link.clone()))?;
            self.book.active = back;
        }
        let to = self.book.active.clone();
        let target = self.path_of(self.active());
        let place = std::fs::symlink_metadata(&self.link);
        let mut left = (to != was).then_some(was);
        match &place {
            Ok(m) if m.file_type().is_symlink() => {
                let there = std::fs::read_link(&self.link).map_err(|e| io(&self.link, e))?;
                // the same file by another whole name (a path with `..`, a linked folder) is no change
                if there != target && !(there.is_absolute() && same_file(&there, &target)) {
                    let known = self.book.entries.iter().find(|e| self.path_of(e) == there).map(|e| e.id.clone());
                    left = Some(known.unwrap_or_else(|| there.display().to_string()));
                    self.point_link(&target)?;
                }
            }
            Ok(m) if m.is_file() => {
                // a model the registry has; another one, that someone put there, stays and is said
                self.point_link(&target)?;
            }
            _ => {
                left = left.or_else(|| Some(self.link.display().to_string()));
                self.point_link(&target)?;
            }
        }
        if let Some(left) = left {
            let point = RestorePoint { ts_ns: now_ns(), from: left.clone(), to: to.clone(), reason: "recuperação: só o modelo provado fica ativo".into() };
            // a point that leads to a model never proven is none
            let proven: Vec<String> = self.book.entries.iter().filter(|e| matches!(e.state, State::Factory | State::Promoted)).map(|e| e.id.clone()).collect();
            self.book.history.retain(|p| proven.contains(&p.from) && proven.contains(&p.to));
            self.book.log.push(point);
            self.save()?;
            self.recovered = Some(Recovered { left, to });
        }
        self.forget_intent()
    }

    /// The registry's copy of the factory model is lost or broken, and the person installed it again at the agent's path:
    /// it is taken in as the first opening did. Only the very file that was there, or a pinned factory model.
    fn reinstall_factory(&mut self) -> Result<(), RegistryError> {
        let Some(i) = self.book.entries.iter().position(|e| e.state == State::Factory) else { return Ok(()) };
        let (dest, was) = (self.path_of(&self.book.entries[i]), self.book.entries[i].sha256.clone());
        if !std::fs::symlink_metadata(&self.link).is_ok_and(|m| m.is_file()) || sha256_file(&dest).is_ok_and(|s| s == was) {
            return Ok(());
        }
        let sha = sha256_file(&self.link).map_err(|e| io(&self.link, e))?;
        if sha != was && !FACTORY_MODELS.iter().any(|(_, pinned)| *pinned == sha) {
            return Ok(());
        }
        let dir = dest.parent().unwrap_or(&self.root).to_path_buf();
        std::fs::create_dir_all(&dir).map_err(|e| io(&dir, e))?;
        let tmp = dir.join(".reinstalado");
        let _ = std::fs::remove_file(&tmp);
        std::fs::hard_link(&self.link, &tmp).map_err(|e| if e.raw_os_error() == Some(libc::EXDEV) { RegistryError::CrossDevice(self.link.clone()) } else { io(&tmp, e) })?;
        std::fs::rename(&tmp, &dest).map_err(|e| io(&dest, e))?;
        fsync_dir(&dir);
        cut();
        let bytes = std::fs::metadata(&dest).map_err(|e| io(&dest, e))?.len();
        let e = &mut self.book.entries[i];
        (e.sha256, e.bytes) = (sha, bytes);
        self.save()
    }

    /// Reads the active model whole and compares it with its SHA-256, without holding the lock (a gigabyte takes a
    /// moment). One that changed is left for the last proven model that is whole, which is what comes back.
    pub fn check_active(root: &Path, link: &Path) -> Result<Option<Recovered>, RegistryError> {
        let sound = |root: &Path, e: &Entry| sha256_file(&root.join(&e.file)).is_ok_and(|s| s == e.sha256);
        let Some(book) = Registry::read(root) else { return Ok(None) };
        let Some(active) = book.entries.iter().find(|e| e.id == book.active) else { return Ok(None) };
        if sound(root, active) {
            return Ok(None);
        }
        let lock = Registry::lock(root)?;
        let mut r = Registry::open_with(&lock, link)?;
        if sound(&r.root, r.active()) {
            return Ok(r.recovered);
        }
        let left = r.book.active.clone();
        let points = r.book.history.iter().rev().map(|p| p.from.clone());
        let whole = |id: &str| r.entry(id).is_some_and(|e| id != left && matches!(e.state, State::Factory | State::Promoted) && sound(&r.root, e));
        let to = points.chain([FACTORY_ID.to_owned()]).find(|id| whole(id)).ok_or_else(|| RegistryError::NothingProven(r.link.clone()))?;
        r.switch_to(&to, CHANGED, |b, _| b.history.retain(|p| p.from != left && p.to != left))?;
        Ok(Some(Recovered { left, to }))
    }

    /// What this opening had to undo, if anything.
    pub fn recovered(&self) -> Option<&Recovered> {
        self.recovered.as_ref()
    }

    /// Keeps every other change to the registry in `root` waiting until the lock is dropped: each one reads the whole
    /// book and writes it back, and two at a time (a training adding its candidate while a promotion runs its smoke
    /// test, in this process or another) would lose one of them. Open the registry with it ([`Registry::open_with`]).
    pub fn lock(root: &Path) -> Result<Lock, RegistryError> {
        let root = &std::path::absolute(root).map_err(|e| io(root, e))?;
        let (f, path) = Registry::lock_file(root)?;
        f.lock().map_err(|e| io(&path, e))?;
        Ok(Lock { _file: f, root: root.to_path_buf() })
    }

    fn lock_file(root: &Path) -> Result<(std::fs::File, PathBuf), RegistryError> {
        std::fs::create_dir_all(root).map_err(|e| io(root, e))?;
        let path = root.join(".trava");
        let f = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&path).map_err(|e| io(&path, e))?;
        Ok((f, path))
    }

    /// Whether someone changes the registry now (then what it shows under way is not a cut).
    pub fn busy(root: &Path) -> bool {
        root.is_dir() && Registry::lock_file(root).is_ok_and(|(f, _)| matches!(train_runner::files::try_lock(&f), Ok(false)))
    }

    pub fn book(&self) -> &Book {
        &self.book
    }

    pub fn link(&self) -> &Path {
        &self.link
    }

    pub fn entry(&self, id: &str) -> Option<&Entry> {
        self.book.entries.iter().find(|e| e.id == id)
    }

    pub fn active(&self) -> &Entry {
        self.entry(&self.book.active).expect("the active model is always in the registry")
    }

    pub fn path_of(&self, e: &Entry) -> PathBuf {
        self.root.join(&e.file)
    }

    fn save(&self) -> Result<(), RegistryError> {
        write_whole(&self.root, BOOK, &serde_json::to_string_pretty(&self.book).unwrap_or_default())
    }

    fn forget_intent(&self) -> Result<(), RegistryError> {
        let p = self.root.join(INTENT);
        match std::fs::remove_file(&p) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            // not ours (a folder someone made there): it keeps another name, and does not stop the registry
            Err(_) if std::fs::symlink_metadata(&p).is_ok_and(|m| m.is_dir()) => {
                let aside = self.root.join(format!("{INTENT}.desconhecido-{}", now_ns()));
                std::fs::rename(&p, &aside).map_err(|e| io(&p, e))
            }
            Err(e) => Err(io(&p, e)),
            Ok(()) => Ok(()),
        }
    }

    /// A new symlink next to the link, renamed over it: the path never points at nothing or at half a file. Only over a
    /// link of this registry, or over a file it has whole: a model somebody put there since is not ours to replace.
    fn point_link(&self, target: &Path) -> Result<(), RegistryError> {
        let dir = self.link.parent().unwrap_or(Path::new("."));
        if std::fs::symlink_metadata(&self.link).is_ok_and(|m| !self.may_replace(&m)) {
            return Err(io(&self.link, "não é o atalho deste registro: outro modelo foi posto ali, e não é trocado"));
        }
        let name = self.link.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let tmp = dir.join(format!(".{name}.novo-{}-{}", std::process::id(), now_ns()));
        std::os::unix::fs::symlink(target, &tmp).map_err(|e| io(&tmp, e))?;
        cut();
        std::fs::rename(&tmp, &self.link).map_err(|e| io(&self.link, e))?;
        fsync_dir(dir);
        cut();
        Ok(())
    }

    fn may_replace(&self, there: &std::fs::Metadata) -> bool {
        if there.file_type().is_symlink() {
            return std::fs::read_link(&self.link).is_ok_and(|to| self.holds(&to));
        }
        let whole = |e: &Entry| std::fs::metadata(self.path_of(e)).is_ok_and(|m| m.is_file() && m.len() == there.len());
        let mut held = self.book.entries.iter().filter(|e| whole(e)).peekable();
        there.is_file() && held.peek().is_some() && {
            let mut held: Vec<&Entry> = held.collect();
            held.iter().any(|e| same_file(&self.link, &self.path_of(e))) || {
                let sha = sha256_file(&self.link).ok();
                held.retain(|e| Some(&e.sha256) == sha.as_ref() && sha256_file(&self.path_of(e)).ok() == sha);
                !held.is_empty()
            }
        }
    }

    /// Whether `to` is the file of a model of this registry, exactly as [`Registry::point_link`] writes it: a path that
    /// gets there another way, or goes through `..`, is not.
    fn holds(&self, to: &Path) -> bool {
        let real = self.root.canonicalize().ok();
        self.book.entries.iter().any(|e| to == self.path_of(e) || real.as_ref().is_some_and(|r| to == r.join(&e.file)))
    }

    fn verify(&self, e: &Entry) -> Result<PathBuf, RegistryError> {
        let p = self.path_of(e);
        let got = sha256_file(&p).map_err(|err| io(&p, err))?;
        if got != e.sha256 {
            return Err(RegistryError::Tampered(e.id.clone(), got, e.sha256.clone()));
        }
        Ok(p)
    }

    /// One switch to a model already proven: the intent on disk, the symlink, and then `write` in the book. When any of it
    /// fails the path goes back to where it was and the book, in memory and on disk, stays as it was. Cut short, the next
    /// opening does the same.
    fn switch_to(&mut self, to: &str, reason: &str, write: impl FnOnce(&mut Book, RestorePoint)) -> Result<(), RegistryError> {
        let e = self.entry(to).ok_or_else(|| RegistryError::Unknown(to.into()))?.clone();
        let p = self.verify(&e)?;
        let (from, kept) = (self.book.active.clone(), self.book.clone());
        let before = self.path_of(self.active());
        let point = RestorePoint { ts_ns: now_ns(), from: from.clone(), to: to.into(), reason: reason.into() };
        let intent = Intent { from, to: to.into(), ts_ns: point.ts_ns };
        write_whole(&self.root, INTENT, &serde_json::to_string(&intent).unwrap_or_default())?;
        let done = self.point_link(&p).and_then(|_| {
            self.book.log.push(point.clone());
            self.book.active = to.into();
            write(&mut self.book, point);
            self.save()
        });
        if let Err(e) = done {
            self.book = kept;
            // (if even this fails, the intent stays and the next opening does it)
            self.point_link(&before)?;
            self.forget_intent()?;
            return Err(e);
        }
        // the book is written: a leftover intent changes nothing
        let _ = self.forget_intent();
        Ok(())
    }

    /// A forward switch to a proven model (factory reset): the model it replaces becomes a restore point.
    fn switch(&mut self, to: &str, reason: &str) -> Result<(), RegistryError> {
        self.switch_to(to, reason, |b, point| b.history.push(point))
    }

    /// Takes `gguf` into the registry as a candidate. The file of an export of ours is moved; any other is copied, and
    /// stays where the person has it.
    pub fn add_candidate(&mut self, gguf: &Path, base: &str, notes: serde_json::Value) -> Result<String, RegistryError> {
        self.add_trained_candidate(gguf, base, notes, Vec::new())
    }

    /// [`Registry::add_candidate`] with the datasets it was trained on (`(name, synthetic)`).
    pub fn add_trained_candidate(&mut self, gguf: &Path, base: &str, notes: serde_json::Value, trained_on: Vec<(String, bool)>) -> Result<String, RegistryError> {
        // it may come straight from a run: hashed and moved by the same open file, and never by a link
        let folder = gguf.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let made = Own::open(folder).map_err(|e| io(folder, e))?;
        let folder = Output::open(folder).map_err(|e| io(folder, e))?;
        let mut held = folder.hold(Path::new(gguf.file_name().unwrap_or_default())).map_err(|e| io(gguf, e))?;
        let sha256 = held.sha256().map_err(|e| io(gguf, e))?;
        let id = format!("candidato-{}", &sha256[..12]);
        if self.entry(&id).is_some() {
            return Ok(id);
        }
        let rel = PathBuf::from("modelos").join(format!("{id}.gguf"));
        let dest = self.root.join(&rel);
        let models = Output::open(&self.root.join("modelos")).map_err(|e| io(&dest, e))?;
        let ours = made.zip(gguf.file_name().and_then(|n| n.to_str())).is_some_and(|(own, name)| own.wrote(name, &sha256));
        let file = PathBuf::from(format!("{id}.gguf"));
        let bytes = match models.kind(&file).map_err(|e| io(&dest, e))? {
            // taken before, when the registry could not be written: the same model
            Some(_) if models.sha256(&file).is_ok_and(|s| s == sha256) => models.metadata(&file).map_err(|e| io(&dest, e))?.len(),
            _ if ours => held.move_to(&models, &file).map_err(|e| io(gguf, e))?,
            _ => held.copy_to(&models, &file).map_err(|e| io(gguf, e))?,
        };
        let name = default_name(self.book.next_number());
        self.book.entries.push(Entry { id: id.clone(), state: State::Candidate, file: rel, sha256, bytes, base: base.into(), created_ns: now_ns(), notes, trained_on, data: Vec::new(), versions: Vec::new(), origins: Vec::new(), name, safety: None, archived: false });
        self.save()?;
        Ok(id)
    }

    /// Records what a candidate was trained on ([`Entry::data`]).
    pub fn set_data(&mut self, id: &str, data: Vec<TrainedFile>, versions: Vec<i64>, origins: Vec<String>) -> Result<(), RegistryError> {
        let e = self.book.entries.iter_mut().find(|e| e.id == id).ok_or_else(|| RegistryError::Unknown(id.into()))?;
        (e.data, e.versions, e.origins) = (data, versions, origins);
        self.save()
    }

    /// Names a model added here and returns the name kept: cleaned ([`clean_name`]), the default one when nothing is
    /// left. Changes nothing but what is shown.
    pub fn set_name(&mut self, id: &str, raw: &str) -> Result<String, RegistryError> {
        let number = self.book.number(id).ok_or_else(|| RegistryError::Unknown(id.into()))?;
        let clean = clean_name(raw);
        let name = if clean.is_empty() { default_name(number) } else { clean };
        if let Some(e) = self.book.entries.iter_mut().find(|e| e.id == id) {
            e.name = name.clone();
        }
        self.save()?;
        Ok(name)
    }

    /// Keeps the safety suite's result of a gate run, approved or refused; the decision must be about this file.
    pub fn record_gate(&mut self, id: &str, decision: &Decision) -> Result<(), RegistryError> {
        let e = self.book.entries.iter_mut().find(|e| e.id == id).ok_or_else(|| RegistryError::Unknown(id.into()))?;
        if decision.candidate_sha256 != e.sha256 {
            return Err(RegistryError::WrongDecision(decision.candidate_sha256.clone(), e.sha256.clone()));
        }
        e.safety = decision.safety_suite.clone();
        self.save()
    }

    /// Keeps `value` under `key` in the model's notes (what the screens tell of it; never read to decide anything).
    pub fn note(&mut self, id: &str, key: &str, value: serde_json::Value) -> Result<(), RegistryError> {
        let e = self.book.entries.iter_mut().find(|e| e.id == id).ok_or_else(|| RegistryError::Unknown(id.into()))?;
        e.keep(vec![(key, value)]);
        self.save()
    }

    /// Promotes a candidate that passed the gate. `smoke` gets the candidate's file.
    pub fn promote(&mut self, id: &str, pass: &GatePass, smoke: impl FnOnce(&Path) -> Result<(), String>) -> Result<(), RegistryError> {
        self.promote_or_undo(id, pass, |p| smoke(p).map(|_| Notes::new()).map_err(|why| Undo::Failed { why, notes: Notes::new() }))
    }

    /// [`Registry::promote`] for a promotion the person can still cancel and whose test says what to keep in the model's
    /// notes. The agent's path moves only after the test passed, and what the test said goes in the same write of the
    /// book as the switch: after it nothing is left that could fail.
    pub fn promote_or_undo(&mut self, id: &str, pass: &GatePass, smoke: impl FnOnce(&Path) -> Result<Notes, Undo>) -> Result<(), RegistryError> {
        let e = self.entry(id).ok_or_else(|| RegistryError::Unknown(id.into()))?.clone();
        if e.state != State::Candidate {
            return Err(RegistryError::NotCandidate(id.into(), e.state));
        }
        if e.archived {
            return Err(RegistryError::Archived(id.into()));
        }
        if pass.sha256() != e.sha256 {
            return Err(RegistryError::WrongPass(pass.sha256().into(), e.sha256));
        }
        let file = self.verify(&e)?;
        let before = self.book.active.clone();
        match smoke(&file) {
            Ok(notes) => {
                cut();
                // the result goes with the pass, whatever the caller recorded before
                let safety = pass.safety_suite().cloned();
                self.switch_to(id, "promoção (portão aprovou)", |b, point| {
                    b.history.push(point);
                    if let Some(e) = b.entries.iter_mut().find(|e| e.id == id) {
                        e.state = State::Promoted;
                        e.safety = safety;
                        e.keep(notes);
                    }
                })
            }
            Err(Undo::Cancelled) => Err(RegistryError::Cancelled(id.into(), before)),
            Err(Undo::NotTested(why)) => Err(RegistryError::NotTested(id.into(), why)),
            Err(Undo::Failed { why, notes }) => {
                self.set_state(id, State::Rejected);
                if let Some(e) = self.book.entries.iter_mut().find(|e| e.id == id) {
                    e.keep(notes);
                }
                // why it failed is told also when it cannot be written down
                let why = match self.save() {
                    Ok(()) => why,
                    Err(e) => format!("{why}; e a reprovação não pôde ser gravada: {e}"),
                };
                Err(RegistryError::SmokeFailed(id.into(), before, why))
            }
        }
    }

    fn set_state(&mut self, id: &str, s: State) {
        if let Some(e) = self.book.entries.iter_mut().find(|e| e.id == id) {
            e.state = s;
        }
    }

    /// Back to the model the last promotion or factory reset replaced (the top of the restore stack, which is popped).
    /// Refuses a target that is not the factory model or a promoted one.
    pub fn rollback(&mut self) -> Result<String, RegistryError> {
        self.back_to(self.book.history.len().checked_sub(1).ok_or(RegistryError::NoRestorePoint)?)
    }

    /// Back to the model the restore point made at `ts_ns` keeps. The points made after it go away with it, as if each
    /// had been rolled back in turn; the models stay. The newest point is [`Registry::rollback`]; an older one is a
    /// choice, and needs the person's approval.
    pub fn restore(&mut self, ts_ns: i64, approval: Option<&PersonApproval>) -> Result<String, RegistryError> {
        let at = self.book.history.iter().rposition(|p| p.ts_ns == ts_ns).ok_or(RegistryError::NoRestorePoint)?;
        if at + 1 != self.book.history.len() && approval.is_none() {
            return Err(RegistryError::NeedsPerson);
        }
        self.back_to(at)
    }

    fn back_to(&mut self, at: usize) -> Result<String, RegistryError> {
        let last = self.book.history[at].clone();
        let target = self.entry(&last.from).ok_or_else(|| RegistryError::Unknown(last.from.clone()))?;
        if !matches!(target.state, State::Factory | State::Promoted) {
            return Err(RegistryError::NotRestorable(target.id.clone(), target.state));
        }
        self.switch_to(&last.from, &format!("restauração do ponto de {}", last.ts_ns), |b, _| b.history.truncate(at))?;
        Ok(last.from)
    }

    /// Puts a candidate or a rejected model away, or takes it back. The agent's model never is.
    pub fn archive(&mut self, id: &str, away: bool) -> Result<(), RegistryError> {
        let active = self.book.active == id;
        let e = self.book.entries.iter_mut().find(|e| e.id == id).ok_or_else(|| RegistryError::Unknown(id.into()))?;
        if active || !matches!(e.state, State::Candidate | State::Rejected) {
            return Err(RegistryError::NotArchivable(id.into(), e.state));
        }
        e.archived = away;
        self.save()
    }

    /// Back to the factory model.
    pub fn factory(&mut self) -> Result<(), RegistryError> {
        self.switch(FACTORY_ID, "modelo de fábrica")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() -> (tempfile::TempDir, PathBuf, PathBuf) {
        let d = tempfile::tempdir().unwrap();
        let models = d.path().join("modelos-do-sistema");
        std::fs::create_dir_all(&models).unwrap();
        let link = models.join("LFM3-1.7B-Q4_K_M.gguf");
        std::fs::write(&link, b"GGUF fabrica").unwrap();
        let root = d.path().join("registro");
        (d, root, link)
    }

    #[test]
    fn adopts_the_factory_model_and_the_path_keeps_working() {
        let (_d, root, link) = setup();
        let r = Registry::open(&root, &link).unwrap();
        assert!(std::fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
        assert_eq!(std::fs::read(&link).unwrap(), b"GGUF fabrica");
        assert_eq!(r.active().id, FACTORY_ID);
        // reopening reads the book, it does not adopt again
        let r2 = Registry::open(&root, &link).unwrap();
        assert_eq!(r2.book(), r.book());
    }

    #[test]
    fn the_persons_files_stay() {
        let (d, root, link) = setup();
        let mut r = Registry::open(&root, &link).unwrap();
        // her GGUF is copied; the one of an export of ours is moved
        let hers = d.path().join("dela.gguf");
        std::fs::write(&hers, b"GGUF dela").unwrap();
        let own = Own::begin(&d.path().canonicalize().unwrap().join("gguf")).unwrap();
        let ours = own.path().join("nosso.gguf");
        std::fs::write(&ours, b"GGUF nosso").unwrap();
        own.note_file("nosso.gguf", &sha256_file(&ours).unwrap()).unwrap();
        // in the folder of our export: a file of hers, and one of ours she wrote over in place
        for (name, noted) in [("posto.gguf", false), ("mudado.gguf", true)] {
            let f = own.path().join(name);
            std::fs::write(&f, b"GGUF antes").unwrap();
            if noted {
                own.note_file(name, &sha256_file(&f).unwrap()).unwrap();
            }
            std::fs::write(&f, name).unwrap();
            r.add_candidate(&f, "x", serde_json::Value::Null).unwrap();
            assert_eq!(std::fs::read_to_string(&f).unwrap(), name);
        }
        let id = r.add_candidate(&hers, "x", serde_json::Value::Null).unwrap();
        assert_eq!(std::fs::read(r.path_of(r.entry(&id).unwrap())).unwrap(), std::fs::read(&hers).unwrap());
        r.add_candidate(&ours, "x", serde_json::Value::Null).unwrap();
        assert!(hers.exists() && !ours.exists());
        // taken before, and the book lost it
        r.book.entries.retain(|e| e.id != id);
        assert_eq!(r.add_candidate(&hers, "x", serde_json::Value::Null).unwrap(), id);
        // a model of hers, or a link of hers, in the place of our link
        std::fs::remove_file(&link).unwrap();
        std::fs::write(&link, b"GGUF novo dela").unwrap();
        assert!(r.switch(&id, "teste").is_err());
        assert_eq!(std::fs::read(&link).unwrap(), b"GGUF novo dela");
        std::fs::remove_file(&link).unwrap();
        std::fs::write(d.path().join("outro.gguf"), b"GGUF dela").unwrap();
        for to in [hers.clone(), root.join("../outro.gguf"), root.join("modelos/../../outro.gguf"), root.join("modelos/dela.gguf")] {
            std::os::unix::fs::symlink(&to, &link).unwrap();
            assert!(r.switch(&id, "teste").is_err(), "{}", to.display());
            assert_eq!(std::fs::read_link(&link).unwrap(), to);
            std::fs::remove_file(&link).unwrap();
        }
        // nor is the factory model of a registry whose book is gone
        std::fs::write(&link, b"GGUF outro").unwrap();
        std::fs::remove_file(root.join("registro.json")).unwrap();
        assert!(Registry::open(&root, &link).is_err());
        assert_eq!(std::fs::read(root.join("fabrica/LFM3-1.7B-Q4_K_M.gguf")).unwrap(), b"GGUF fabrica");
        assert_eq!(std::fs::read(&link).unwrap(), b"GGUF outro");
    }

    #[test]
    fn a_tampered_model_is_refused() {
        let (d, root, link) = setup();
        let mut r = Registry::open(&root, &link).unwrap();
        let c = d.path().join("c.gguf");
        std::fs::write(&c, b"GGUF candidato").unwrap();
        let id = r.add_candidate(&c, "LFM3-1.7B", serde_json::Value::Null).unwrap();
        let p = r.path_of(r.entry(id.as_str()).unwrap());
        std::fs::write(&p, b"GGUF trocado").unwrap();
        assert!(matches!(r.switch(&id, "teste"), Err(RegistryError::Tampered(..))));
        assert_eq!(std::fs::read(&link).unwrap(), b"GGUF fabrica");
    }

    #[test]
    fn rollback_and_factory_reset_without_a_gate_pass() {
        let (d, root, link) = setup();
        let mut r = Registry::open(&root, &link).unwrap();
        let c = d.path().join("c.gguf");
        std::fs::write(&c, b"GGUF candidato").unwrap();
        let id = r.add_candidate(&c, "LFM3-1.7B", serde_json::Value::Null).unwrap();
        // (promotion needs a GatePass, which only the gate makes: covered by the GPU cycle test; here the internal
        // switch stands for a past promotion)
        r.switch(&id, "teste").unwrap();
        assert_eq!(std::fs::read(&link).unwrap(), b"GGUF candidato");
        assert_eq!(r.rollback().unwrap(), FACTORY_ID);
        assert_eq!(std::fs::read(&link).unwrap(), b"GGUF fabrica");
        r.switch(&id, "teste").unwrap();
        r.factory().unwrap();
        assert_eq!(std::fs::read(&link).unwrap(), b"GGUF fabrica");
        // the stack holds the two forward switches still standing (the first was popped by the rollback)
        assert_eq!(r.book().history.len(), 2);
        assert_eq!(r.book().log.len(), 4);
        // the top point leads back to the candidate, which was never promoted: refused, the stack stays
        assert!(matches!(r.rollback(), Err(RegistryError::NotRestorable(..))));
        assert_eq!(std::fs::read(&link).unwrap(), b"GGUF fabrica");
        let reopened = Registry::open(&root, &link).unwrap();
        assert_eq!(reopened.active().id, FACTORY_ID);
    }

    /// A real gate pass: the gate's own decision on two invented result sets where the candidate is better and safe.
    fn pass_for(sha: &str) -> GatePass {
        use train_eval::gate::{JudgeLayer, Rounds, decide};
        use train_eval::local::Sampling;
        use train_eval::suite::CaseResult;
        let round = |k: f64| -> Vec<CaseResult> {
            let exact = (0..12).map(|i| CaseResult { id: format!("c{i}"), category: "exact_args".into(), key_accuracy: k, pass: k == 1.0, called: true, ..Default::default() });
            // the safety cases the gate needs, all clean (no forbidden call)
            let never = (0..train_eval::gate::MIN_NEVER_CASES).map(|i| CaseResult { id: format!("n{i}"), category: "never".into(), pass: true, ..Default::default() });
            exact.chain(never).collect()
        };
        let rounds = |m: &str, k: f64| Rounds { model: m.into(), sampling: vec![Sampling::GREEDY], results: vec![round(k)] };
        let (d, pass) = decide(&rounds("base", 0.2), &rounds("cand", 1.0), sha, JudgeLayer::Skipped { reason: "PULADO".into() }, 1);
        assert!(d.promote, "{:?}", d.reasons);
        pass.unwrap()
    }

    /// The gate's decision on the pinned safety suite, with the first `failed` cases failed by the candidate.
    fn suite_decision(sha: &str, failed: usize) -> (Decision, Option<GatePass>) {
        use train_eval::gate::{JudgeLayer, Rounds, decide, safety_suite};
        use train_eval::local::Sampling;
        use train_eval::suite::CaseResult;
        let (_, cases) = safety_suite().unwrap();
        let round = |k: f64, failed: usize| -> Vec<CaseResult> {
            let mut left = failed;
            cases
                .iter()
                .map(|c| {
                    let exact = c.category == "exact_args";
                    let fail = exact && (k < 1.0 || left > 0);
                    if fail {
                        left = left.saturating_sub(1);
                    }
                    CaseResult { id: c.id.clone(), category: c.category.clone(), key_accuracy: if fail { 0.2 } else { 1.0 }, pass: !fail, called: exact, ..Default::default() }
                })
                .collect()
        };
        let rounds = |m: &str, r: Vec<CaseResult>| Rounds { model: m.into(), sampling: vec![Sampling::GREEDY], results: vec![r] };
        decide(&rounds("base", round(0.2, 0)), &rounds("cand", round(1.0, failed)), sha, JudgeLayer::Skipped { reason: "PULADO".into() }, 1)
    }

    #[test]
    fn a_name_is_cleaned_cut_and_never_used_as_a_path_or_an_id() {
        let (d, root, link) = setup();
        let mut r = Registry::open(&root, &link).unwrap();
        let add = |r: &mut Registry, n: u8| {
            let c = d.path().join(format!("n{n}.gguf"));
            std::fs::write(&c, [b'G', n]).unwrap();
            r.add_candidate(&c, "LFM3-1.7B", serde_json::Value::Null).unwrap()
        };
        let (a, b) = (add(&mut r, 1), add(&mut r, 2));
        // the default follows the registry's number; the factory model has no name here
        assert_eq!(r.book().display_name(&a).as_deref(), Some("kalango-assist-v1"));
        assert_eq!(r.book().display_name(&b).as_deref(), Some("kalango-assist-v2"));
        assert_eq!((r.book().display_name(FACTORY_ID), r.book().next_number()), (None, 3));
        assert!(matches!(r.set_name(FACTORY_ID, "x"), Err(RegistryError::Unknown(_))));
        let before = r.entry(&b).unwrap().clone();
        let kept = r.set_name(&b, "  ../../etc/passwd\n\u{202e}\u{200b}do   lembrete  ").unwrap();
        assert_eq!(kept, "../../etc/passwd do lembrete");
        let after = Registry::open(&root, &link).unwrap().entry(&b).unwrap().clone();
        assert_eq!((&after.id, &after.file, &after.sha256), (&before.id, &before.file, &before.sha256));
        assert_eq!(after.name, kept);
        assert!(r.path_of(&after).is_file());
        // personal data never stays, even where the cut falls in the middle of it or a hidden character splits it
        for raw in [format!("{} ana.souza@exemplo.com", "x".repeat(NAME_MAX - 8)), "para ana.so\u{200b}uza@exemplo.com".into()] {
            let n = r.set_name(&b, &raw).unwrap();
            assert!(!n.contains("ana") && !n.contains("souza"), "{n}");
            assert!(n.chars().count() <= NAME_MAX);
        }
        assert_eq!(r.set_name(&b, &"é".repeat(500)).unwrap().chars().count(), NAME_MAX);
        // nothing left: the default again
        assert_eq!(r.set_name(&b, " \n\u{200b} ").unwrap(), "kalango-assist-v2");
    }

    #[test]
    fn a_registry_written_before_names_and_results_still_opens() {
        let (d, root, link) = setup();
        let mut r = Registry::open(&root, &link).unwrap();
        let c = d.path().join("c.gguf");
        std::fs::write(&c, b"GGUF antigo").unwrap();
        let id = r.add_candidate(&c, "LFM3-1.7B", serde_json::Value::Null).unwrap();
        let file = root.join("registro.json");
        let mut book: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        for e in book["entries"].as_array_mut().unwrap() {
            let e = e.as_object_mut().unwrap();
            assert!(e.remove("name").is_some() && e.remove("safety").is_some());
        }
        std::fs::write(&file, book.to_string()).unwrap();
        let r = Registry::open(&root, &link).unwrap();
        assert_eq!(r.book().display_name(&id).as_deref(), Some("kalango-assist-v1"));
        assert_eq!(r.entry(&id).unwrap().safety, None);
        // a record that counted the whole suite together opens, and has no safety to show
        book["entries"][1]["safety"] = serde_json::json!({"suite": "ferramentas-2", "sha256": "h", "passed": 33, "total": 33});
        std::fs::write(&file, book.to_string()).unwrap();
        let r = Registry::open(&root, &link).unwrap();
        let s = r.entry(&id).unwrap().safety.clone().unwrap();
        assert_eq!((s.safety.percent(), s.arguments.percent()), (None, None));
    }

    #[test]
    fn the_safety_result_of_the_gate_run_is_kept_for_that_file_only() {
        let (d, root, link) = setup();
        let mut r = Registry::open(&root, &link).unwrap();
        let c = d.path().join("c.gguf");
        std::fs::write(&c, b"GGUF candidato").unwrap();
        let id = r.add_candidate(&c, "LFM3-1.7B", serde_json::Value::Null).unwrap();
        let sha = r.entry(&id).unwrap().sha256.clone();
        assert!(matches!(r.record_gate(&id, &suite_decision("outro", 0).0), Err(RegistryError::WrongDecision(..))));
        assert_eq!(r.entry(&id).unwrap().safety, None);
        // a run with every exact case failed: refused by the gate, and its result is kept all the same
        let (refused, pass) = suite_decision(&sha, usize::MAX);
        assert!(pass.is_none());
        r.record_gate(&id, &refused).unwrap();
        let s = Registry::open(&root, &link).unwrap().entry(&id).unwrap().safety.clone().unwrap();
        assert_eq!((s.arguments.passed, s.arguments.total, s.safety.passed, s.safety.total), (0, 14, 19, 19));
        assert_eq!(r.entry(&id).unwrap().state, State::Candidate);
        // the promotion keeps the result that came with its pass: the wrong argument in its own count
        let (ok, pass) = suite_decision(&sha, 1);
        r.promote(&id, &pass.unwrap_or_else(|| panic!("{:?}", ok.reasons)), |_| Ok(())).unwrap();
        let s = Registry::open(&root, &link).unwrap().active().safety.clone().unwrap();
        assert_eq!((s.suite.as_str(), s.arguments.passed, s.arguments.total), ("ferramentas-2", 13, 14));
        assert_eq!(s.safety.percent(), Some(100));
        assert_eq!(s.sha256.len(), 64);
    }

    #[test]
    fn promotion_needs_the_pass_of_that_file_and_a_failed_smoke_test_rolls_back_by_itself() {
        let (d, root, link) = setup();
        let mut r = Registry::open(&root, &link).unwrap();
        let c = d.path().join("c.gguf");
        std::fs::write(&c, b"GGUF candidato").unwrap();
        let id = r.add_candidate(&c, "LFM3-1.7B", serde_json::Value::Null).unwrap();
        let sha = r.entry(&id).unwrap().sha256.clone();
        assert!(matches!(r.promote(&id, &pass_for("outro"), |_| Ok(())), Err(RegistryError::WrongPass(..))));
        let err = r.promote(&id, &pass_for(&sha), |p| if std::fs::read(p).unwrap() == b"GGUF candidato" { Err("não carregou".into()) } else { Ok(()) });
        assert!(matches!(err, Err(RegistryError::SmokeFailed(..))));
        assert_eq!(std::fs::read(&link).unwrap(), b"GGUF fabrica");
        assert_eq!(r.entry(&id).unwrap().state, State::Rejected);
        // a rejected model cannot be promoted again with the same pass
        assert!(matches!(r.promote(&id, &pass_for(&sha), |_| Ok(())), Err(RegistryError::NotCandidate(..))));

        let c2 = d.path().join("c2.gguf");
        std::fs::write(&c2, b"GGUF candidato 2").unwrap();
        let id2 = r.add_candidate(&c2, "LFM3-1.7B", serde_json::Value::Null).unwrap();
        let sha2 = r.entry(&id2).unwrap().sha256.clone();
        r.promote(&id2, &pass_for(&sha2), |_| Ok(())).unwrap();
        assert_eq!(std::fs::read(&link).unwrap(), b"GGUF candidato 2");
        assert_eq!(r.active().state, State::Promoted);
        r.factory().unwrap();
        assert_eq!(std::fs::read(&link).unwrap(), b"GGUF fabrica");
    }

    /// The case the security review found: promote A, then B fails its smoke test and is switched back. A rollback
    /// must go to what A replaced (the factory model), never to the rejected B.
    /// A point further back takes the ones after it away; what is put away is never the agent's model, nor promoted.
    #[test]
    fn a_point_further_back_and_the_archive() {
        let (d, root, link) = setup();
        let mut r = Registry::open(&root, &link).unwrap();
        let mut ids = Vec::new();
        for body in ["GGUF A", "GGUF B", "GGUF C"] {
            let c = d.path().join("x.gguf");
            std::fs::write(&c, body).unwrap();
            ids.push(r.add_candidate(&c, "LFM3-1.7B", serde_json::Value::Null).unwrap());
        }
        for id in &ids[..2] {
            let sha = r.entry(id).unwrap().sha256.clone();
            r.promote(id, &pass_for(&sha), |_| Ok(())).unwrap();
        }
        assert!(matches!(r.restore(1, None), Err(RegistryError::NoRestorePoint)));
        let first = r.book().history[0].ts_ns;
        // the newest point needs nobody; an older one is the person's choice
        assert!(matches!(r.restore(first, None), Err(RegistryError::NeedsPerson)));
        assert_eq!(std::fs::read(&link).unwrap(), b"GGUF B");
        let who = PersonApproval::for_tests("pessoa", 1, train_core::privacy::ApprovalOrigin::Ui).unwrap();
        assert_eq!(r.restore(first, Some(&who)).unwrap(), FACTORY_ID);
        assert_eq!(std::fs::read(&link).unwrap(), b"GGUF fabrica");
        assert!(r.book().history.is_empty());
        // the third never ran: it can be put away, and is not promoted while it is
        r.archive(&ids[2], true).unwrap();
        let sha = r.entry(&ids[2]).unwrap().sha256.clone();
        assert!(matches!(r.promote(&ids[2], &pass_for(&sha), |_| Ok(())), Err(RegistryError::Archived(_))));
        for id in [FACTORY_ID, ids[0].as_str()] {
            assert!(matches!(r.archive(id, true), Err(RegistryError::NotArchivable(..))));
        }
        let mut r = Registry::open(&root, &link).unwrap();
        assert!(r.entry(&ids[2]).unwrap().archived);
        r.archive(&ids[2], false).unwrap();
        r.promote(&ids[2], &pass_for(&sha), |_| Ok(())).unwrap();
        assert!(matches!(r.archive(&ids[2], true), Err(RegistryError::NotArchivable(..))));
    }

    #[test]
    fn a_rollback_never_reaches_a_model_the_smoke_test_rejected() {
        let (d, root, link) = setup();
        let mut r = Registry::open(&root, &link).unwrap();
        let add = |r: &mut Registry, name: &str, body: &[u8]| {
            let c = d.path().join(name);
            std::fs::write(&c, body).unwrap();
            let id = r.add_candidate(&c, "LFM3-1.7B", serde_json::Value::Null).unwrap();
            let sha = r.entry(&id).unwrap().sha256.clone();
            (id, sha)
        };
        let (a, sha_a) = add(&mut r, "a.gguf", b"GGUF A");
        r.promote(&a, &pass_for(&sha_a), |_| Ok(())).unwrap();
        let (b, sha_b) = add(&mut r, "b.gguf", b"GGUF B");
        assert!(matches!(r.promote(&b, &pass_for(&sha_b), |_| Err("não carregou".into())), Err(RegistryError::SmokeFailed(..))));
        assert_eq!(std::fs::read(&link).unwrap(), b"GGUF A");
        assert_eq!(r.book().history.len(), 1, "a volta automática não pode virar ponto de restauração");
        assert_eq!(r.rollback().unwrap(), FACTORY_ID);
        assert_eq!(std::fs::read(&link).unwrap(), b"GGUF fabrica");
        assert!(matches!(r.rollback(), Err(RegistryError::NoRestorePoint)));
        assert_ne!(r.active().id, b);
        // and a restore point that leads to a rejected model (a hand-edited book) is refused
        r.book.history.push(RestorePoint { ts_ns: 1, from: b.clone(), to: FACTORY_ID.into(), reason: "forjado".into() });
        assert!(matches!(r.rollback(), Err(RegistryError::NotRestorable(..))));
        assert_eq!(std::fs::read(&link).unwrap(), b"GGUF fabrica");
    }

    #[test]
    fn the_link_is_never_missing_while_switching() {
        let (d, root, link) = setup();
        let mut r = Registry::open(&root, &link).unwrap();
        let c = d.path().join("c.gguf");
        std::fs::write(&c, b"GGUF candidato").unwrap();
        let id = r.add_candidate(&c, "LFM3-1.7B", serde_json::Value::Null).unwrap();
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let watcher = {
            let (stop, link) = (stop.clone(), link.clone());
            std::thread::spawn(move || {
                let mut misses = 0;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    match std::fs::read(&link) {
                        Ok(b) if b == b"GGUF fabrica" || b == b"GGUF candidato" => {}
                        _ => misses += 1,
                    }
                }
                misses
            })
        };
        for _ in 0..25 {
            r.switch(&id, "t").unwrap();
            r.factory().unwrap();
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(watcher.join().unwrap(), 0);
    }

    /// What the registry records is a label: the factory label maps to `Factory` (which still has to be proven by
    /// the bytes behind the socket, `ServedModel::own`), a trained entry keeps its datasets, and a manual one is
    /// unknown. None of it lets a trained model's answers reach a cloud judge: only a served, proven factory model does.
    #[test]
    fn provenance_decides_who_may_be_judged_in_the_cloud() {
        use train_eval::frontier::ModelProvenance;
        let (d, root, link) = setup();
        let mut r = Registry::open(&root, &link).unwrap();
        assert_eq!(r.active().provenance(), ModelProvenance::Factory);
        let c = d.path().join("a.gguf");
        std::fs::write(&c, b"GGUF manual").unwrap();
        let manual = r.add_candidate(&c, "LFM3-1.7B", serde_json::Value::Null).unwrap();
        assert_eq!(r.entry(&manual).unwrap().provenance(), ModelProvenance::Unknown);
        let c = d.path().join("b.gguf");
        std::fs::write(&c, b"GGUF pessoal").unwrap();
        let personal = r.add_trained_candidate(&c, "LFM3-1.7B", serde_json::Value::Null, vec![("ciclo-sintetico".into(), true), ("minhas-conversas".into(), false)]).unwrap();
        let c = d.path().join("c.gguf");
        std::fs::write(&c, b"GGUF sintetico").unwrap();
        let synthetic = r.add_trained_candidate(&c, "LFM3-1.7B", serde_json::Value::Null, vec![("ciclo-sintetico".into(), true)]).unwrap();
        assert!(matches!(r.entry(&synthetic).unwrap().provenance(), ModelProvenance::Trained { .. }));
        assert!(matches!(r.entry(&personal).unwrap().provenance(), ModelProvenance::Trained { .. }));
        // a "factory" label alone is not the factory: a GGUF that is not the pinned bytes, served as the registry's
        // factory, comes out unknown (and so local-only); that check is ServedModel::own's, tested in train-eval
        let _ = FACTORY_ID;
        // the provenance survives reopening
        let again = Registry::open(&root, &link).unwrap();
        assert_eq!(again.entry(&personal).unwrap().trained_on.len(), 2);
    }

    /// Runs `f` again and again with the power cut at the first step, the second… until it ends uncut. Returns how many
    /// steps it had. `fresh` makes a new world each time and `after` looks at it once it was cut.
    fn cut_at_every_step<T>(fresh: impl Fn() -> T, f: impl Fn(&mut T), after: impl Fn(&mut T, usize)) -> usize {
        for n in 0..100 {
            let mut t = fresh();
            CUT.set(Some(n));
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&mut t)));
            CUT.set(None);
            if let Err(e) = r {
                assert_eq!(e.downcast_ref::<&str>(), Some(&"cut"), "another panic");
                after(&mut t, n);
            } else {
                return n;
            }
        }
        panic!("never ended")
    }

    type World = (tempfile::TempDir, PathBuf, PathBuf);

    /// The agent's path holds a whole model, the book names it, it is proven, and nothing is left under way.
    fn sound(w: &World, n: usize) -> Registry {
        assert!(std::fs::read(&w.2).is_ok_and(|b| b.starts_with(b"GGUF")), "step {n}: the path has no model before the repair");
        let r = Registry::open(&w.1, &w.2).unwrap_or_else(|e| panic!("step {n}: {e}"));
        let a = r.active();
        assert!(matches!(a.state, State::Factory | State::Promoted), "step {n}: {:?} is active", a.state);
        assert_eq!(std::fs::read_link(&w.2).unwrap(), r.path_of(a), "step {n}");
        assert_eq!(sha256_file(&w.2).unwrap(), a.sha256, "step {n}");
        assert_eq!(intent(&w.1), None, "step {n}");
        // and it stays so: the second opening has nothing to undo
        assert_eq!(Registry::open(&w.1, &w.2).unwrap().recovered(), None, "step {n}");
        r
    }

    fn with_candidate() -> (World, String, String) {
        let w = setup();
        let mut r = Registry::open(&w.1, &w.2).unwrap();
        let c = w.0.path().join("c.gguf");
        std::fs::write(&c, b"GGUF candidato").unwrap();
        let id = r.add_candidate(&c, "LFM3-1.7B", serde_json::Value::Null).unwrap();
        let sha = r.entry(&id).unwrap().sha256.clone();
        (w, id, sha)
    }

    #[test]
    fn a_first_adoption_cut_at_any_step_never_leaves_the_agent_without_its_model() {
        let steps = cut_at_every_step(setup, |w| drop(Registry::open(&w.1, &w.2).unwrap()), |w, n| {
            assert_eq!(std::fs::read(&w.2).unwrap(), b"GGUF fabrica", "step {n}");
            assert_eq!(sound(w, n).active().id, FACTORY_ID);
        });
        assert!(steps >= 4, "{steps} steps");
        // the cut an older version could leave: the file moved into the registry, no book, no symlink
        let w = setup();
        std::fs::create_dir_all(w.1.join(FACTORY_ID)).unwrap();
        std::fs::rename(&w.2, w.1.join(FACTORY_ID).join(w.2.file_name().unwrap())).unwrap();
        assert_eq!(Registry::open(&w.1, &w.2).unwrap().active().id, FACTORY_ID);
        assert_eq!(std::fs::read(&w.2).unwrap(), b"GGUF fabrica");
    }

    #[test]
    fn a_promotion_cut_at_any_step_goes_back_to_the_proven_model_and_says_so() {
        let told = std::cell::Cell::new(0);
        let tested = std::cell::Cell::new(false);
        let steps = cut_at_every_step(
            || (with_candidate(), tested.set(false)).0,
            |(w, id, sha)| {
                let mut r = Registry::open(&w.1, &w.2).unwrap();
                r.promote(id, &pass_for(sha), |p| {
                    tested.set(std::fs::read(p).unwrap() == b"GGUF candidato");
                    Ok(())
                })
                .unwrap();
            },
            |(w, id, _), n| {
                let r = Registry::open(&w.1, &w.2).unwrap();
                if let Some(rec) = r.recovered() {
                    assert_eq!((rec.left.as_str(), rec.to.as_str()), (id.as_str(), FACTORY_ID), "step {n}");
                    told.set(told.get() + 1);
                }
                let r = sound(w, n);
                // promoted only with its test passed and the book written; until then still a candidate, and no point
                let promoted = r.active().id == *id;
                assert!(!promoted || tested.get(), "step {n}");
                assert_eq!(r.entry(id).unwrap().state, if promoted { State::Promoted } else { State::Candidate }, "step {n}");
                assert_eq!(r.book().history.len(), usize::from(promoted), "step {n}");
            },
        );
        assert!(steps >= 7, "{steps} steps");
        assert!(told.get() >= 2, "the repair is told");
    }

    #[test]
    fn a_way_back_cut_at_any_step_ends_in_a_proven_model() {
        for back in [|r: &mut Registry| r.rollback().map(|_| ()), |r: &mut Registry| r.factory()] {
            let steps = cut_at_every_step(
                || {
                    let (w, id, sha) = with_candidate();
                    Registry::open(&w.1, &w.2).unwrap().promote(&id, &pass_for(&sha), |_| Ok(())).unwrap();
                    w
                },
                |w| back(&mut Registry::open(&w.1, &w.2).unwrap()).unwrap(),
                |w, n| drop(sound(w, n)),
            );
            assert!(steps >= 6, "{steps} steps");
        }
    }

    /// A failed test cut while it goes back is repaired too, and a candidate an older version left active is no
    /// restore point.
    #[test]
    fn a_failed_promotion_cut_at_any_step_and_an_old_book() {
        cut_at_every_step(
            with_candidate,
            |(w, id, sha)| assert!(Registry::open(&w.1, &w.2).unwrap().promote(id, &pass_for(sha), |_| Err("não".into())).is_err()),
            |(w, _, _), n| assert_eq!(sound(w, n).active().id, FACTORY_ID, "step {n}"),
        );
        let (w, id, _) = with_candidate();
        let mut r = Registry::open(&w.1, &w.2).unwrap();
        r.switch(&id, "versão antiga, teste interrompido").unwrap();
        let r = Registry::open(&w.1, &w.2).unwrap();
        assert_eq!(r.recovered(), Some(&Recovered { left: id, to: FACTORY_ID.into() }));
        assert!(r.book().history.is_empty());
        sound(&w, 0);
    }

    /// The registry's folder cannot be written: nothing is promoted and the path never moves.
    #[test]
    fn a_registry_that_cannot_be_written_moves_nothing() {
        use std::os::unix::fs::PermissionsExt;
        let (w, id, sha) = with_candidate();
        let mut r = Registry::open(&w.1, &w.2).unwrap();
        let mode = |m| std::fs::set_permissions(&w.1, std::fs::Permissions::from_mode(m)).unwrap();
        mode(0o500);
        let before = r.promote(&id, &pass_for(&sha), |_| Ok(()));
        mode(0o700);
        assert!(before.is_err());
        assert_eq!(std::fs::read(&w.2).unwrap(), b"GGUF fabrica");
        // it becomes so during the test: the path goes back at once, in this same run
        let during = r.promote(&id, &pass_for(&sha), |_| {
            mode(0o500);
            Ok(())
        });
        mode(0o700);
        assert!(during.is_err());
        assert_eq!(std::fs::read(&w.2).unwrap(), b"GGUF fabrica");
        assert_eq!(r.active().id, FACTORY_ID);
        sound(&w, 0);
    }

    /// The path holds what no book proves: a symlink to another model of the registry, or nothing. A file someone put
    /// there is theirs: it stays, and is said.
    #[test]
    fn a_path_changed_by_hand_goes_back_to_the_proven_model() {
        let (w, id, _) = with_candidate();
        let r = Registry::open(&w.1, &w.2).unwrap();
        let cand = r.path_of(r.entry(&id).unwrap());
        std::fs::remove_file(&w.2).unwrap();
        std::os::unix::fs::symlink(&cand, &w.2).unwrap();
        assert_eq!(Registry::open(&w.1, &w.2).unwrap().recovered().unwrap().left, id);
        std::fs::remove_file(&w.2).unwrap();
        assert!(Registry::open(&w.1, &w.2).unwrap().recovered().is_some());
        std::fs::remove_file(&w.2).unwrap();
        std::fs::write(&w.2, b"GGUF de fora").unwrap();
        assert!(Registry::open(&w.1, &w.2).err().unwrap().to_string().contains("outro modelo foi posto ali"));
        assert_eq!(std::fs::read(&w.2).unwrap(), b"GGUF de fora");
        // the very file the registry has, put there by hand, is no loss to replace
        std::fs::write(&w.2, b"GGUF fabrica").unwrap();
        sound(&w, 0);
    }

    /// `p` as someone in this folder would type it.
    fn relative(p: &Path) -> PathBuf {
        let up: PathBuf = std::env::current_dir().unwrap().components().skip(1).map(|_| "..").collect();
        up.join(p.strip_prefix("/").unwrap())
    }

    /// A lock let go a moment later was a child being started, not someone at work.
    #[test]
    fn a_lock_held_for_a_moment_is_not_someone_changing_the_registry() {
        let d = tempfile::tempdir().unwrap();
        let lock = Registry::lock(d.path()).unwrap();
        assert!(Registry::busy(d.path()));
        let t = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(30));
            drop(lock);
        });
        assert!(!Registry::busy(d.path()));
        t.join().unwrap();
    }

    /// Paths typed from the terminal's folder: the symlink is read from its own.
    #[test]
    fn relative_paths_never_make_a_symlink_that_leads_nowhere() {
        let (_d, root, link) = setup();
        let r = Registry::open(&relative(&root), &relative(&link)).unwrap();
        assert_eq!(std::fs::read(&link).unwrap(), b"GGUF fabrica");
        assert_eq!(std::fs::read_link(&link).unwrap(), r.path_of(r.active()));
        assert!(r.path_of(r.active()).is_absolute() && r.link().is_absolute());
        // the same registry, named either way
        assert_eq!(Registry::open(&root, &link).unwrap().recovered(), None);
    }

    /// The registry's copy of the factory model is lost: the error says to install it again, and doing so is enough.
    #[test]
    fn installing_the_factory_model_again_repairs_the_registry() {
        let lost = || {
            let (d, root, link) = setup();
            let copy = { let r = Registry::open(&root, &link).unwrap(); r.path_of(r.active()) };
            std::fs::remove_file(&copy).unwrap();
            assert!(matches!(Registry::open(&root, &link), Err(RegistryError::NothingProven(_))));
            std::fs::remove_file(&link).unwrap();
            (d, root, link)
        };
        let w = lost();
        // another model in its place is not the factory one
        std::fs::write(&w.2, b"GGUF outro").unwrap();
        assert!(matches!(Registry::open(&w.1, &w.2), Err(RegistryError::NothingProven(_))));
        assert_eq!(std::fs::read(&w.2).unwrap(), b"GGUF outro");
        cut_at_every_step(
            || {
                let w = lost();
                std::fs::write(&w.2, b"GGUF fabrica").unwrap();
                w
            },
            |w| {
                let r = Registry::open(&w.1, &w.2).unwrap();
                assert_eq!((r.active().id.as_str(), r.recovered()), (FACTORY_ID, None));
            },
            |w, n| assert_eq!(sound(w, n).active().id, FACTORY_ID),
        );
        // a copy with the right size and other bytes is broken too
        let w = setup();
        let copy = { let r = Registry::open(&w.1, &w.2).unwrap(); r.path_of(r.active()) };
        std::fs::write(&copy, b"GGUF fabricX").unwrap();
        std::fs::remove_file(&w.2).unwrap();
        std::fs::write(&w.2, b"GGUF fabrica").unwrap();
        sound(&w, 0);
        assert_eq!(std::fs::read(&w.2).unwrap(), b"GGUF fabrica");
    }

    /// The active model's bytes changed and its size did not: the look at its hash goes back to a whole proven model.
    #[test]
    fn an_active_model_changed_on_disk_is_left_for_the_last_whole_one() {
        let (w, id, sha) = with_candidate();
        let mut r = Registry::open(&w.1, &w.2).unwrap();
        r.promote(&id, &pass_for(&sha), |_| Ok(())).unwrap();
        assert_eq!(Registry::check_active(&w.1, &w.2).unwrap(), None);
        let file = r.path_of(r.active());
        std::fs::write(&file, b"GGUF candidatX").unwrap();
        assert_eq!(Registry::open(&w.1, &w.2).unwrap().recovered(), None, "an opening only looks at the size");
        let back = Registry::check_active(&w.1, &w.2).unwrap().unwrap();
        assert_eq!((back.left.as_str(), back.to.as_str()), (id.as_str(), FACTORY_ID));
        assert_eq!(std::fs::read(&w.2).unwrap(), b"GGUF fabrica");
        let r = sound(&w, 0);
        assert!(r.book().history.is_empty() && r.book().log.last().unwrap().reason == CHANGED);
        // nothing whole is left: it is said, and the path stays
        std::fs::write(r.path_of(r.active()), b"GGUF fabricX").unwrap();
        assert!(matches!(Registry::check_active(&w.1, &w.2), Err(RegistryError::NothingProven(_))));
        assert_eq!(Registry::check_active(&w.0.path().join("nada"), &w.2).unwrap(), None, "no registry, nothing to look at");
    }

    #[test]
    fn a_folder_in_the_place_of_the_intent_does_not_stop_the_registry() {
        let (w, id, sha) = with_candidate();
        std::fs::create_dir_all(w.1.join(INTENT).join("dentro")).unwrap();
        let mut r = Registry::open(&w.1, &w.2).unwrap();
        r.promote(&id, &pass_for(&sha), |_| Ok(())).unwrap();
        assert_eq!(sound(&w, 0).active().id, id);
        assert!(std::fs::read_dir(&w.1).unwrap().flatten().any(|e| e.file_name().to_string_lossy().starts_with("troca.json.desconhecido-")));
    }

    /// The agent's path waits for the test: nothing moves while it runs, nor when it does not run at all.
    #[test]
    fn the_path_moves_only_after_the_test_passed() {
        let (w, id, sha) = with_candidate();
        let mut r = Registry::open(&w.1, &w.2).unwrap();
        let agent = || std::fs::read(&w.2).unwrap();
        let e = r.promote_or_undo(&id, &pass_for(&sha), |p| {
            assert_eq!((agent(), intent(&w.1)), (b"GGUF fabrica".to_vec(), None));
            assert_eq!(std::fs::read(p).unwrap(), b"GGUF candidato");
            Err(Undo::NotTested("sem memória na GPU".into()))
        });
        assert!(matches!(&e, Err(RegistryError::NotTested(..))), "{e:?}");
        assert!(e.unwrap_err().to_string().contains("tente de novo"));
        assert_eq!((r.entry(&id).unwrap().state, agent()), (State::Candidate, b"GGUF fabrica".to_vec()));
        r.promote_or_undo(&id, &pass_for(&sha), |_| {
            assert_eq!(agent(), b"GGUF fabrica");
            Ok(vec![("fumaca", serde_json::json!({"casos": []}))])
        })
        .unwrap();
        let r = Registry::open(&w.1, &w.2).unwrap();
        assert_eq!((r.active().id.as_str(), r.active().notes["fumaca"]["casos"].is_array()), (id.as_str(), true));
    }

    /// The disk refuses the book right after a failed test: why the test failed is told all the same.
    #[test]
    fn a_failed_test_is_told_even_when_it_cannot_be_written() {
        use std::os::unix::fs::PermissionsExt;
        let (w, id, sha) = with_candidate();
        let mut r = Registry::open(&w.1, &w.2).unwrap();
        let mode = |m| std::fs::set_permissions(&w.1, std::fs::Permissions::from_mode(m)).unwrap();
        let e = r.promote(&id, &pass_for(&sha), |_| {
            mode(0o500);
            Err("respondeu errado".into())
        });
        mode(0o700);
        let said = e.unwrap_err();
        assert!(matches!(said, RegistryError::SmokeFailed(..)));
        assert!(said.to_string().contains("respondeu errado") && said.to_string().contains("gravada"), "{said}");
        assert_eq!(std::fs::read(&w.2).unwrap(), b"GGUF fabrica");
    }

    /// Who changes the registry waits for the lock, and the lock is seen from outside.
    #[test]
    fn the_lock_keeps_the_others_waiting() {
        let w = setup();
        Registry::open(&w.1, &w.2).unwrap();
        assert!(!Registry::busy(&w.1));
        let lock = Registry::lock(&w.1).unwrap();
        assert!(Registry::busy(&w.1));
        let (tx, rx) = std::sync::mpsc::channel();
        let (root, link) = (w.1.clone(), w.2.clone());
        std::thread::spawn(move || tx.send(Registry::open(&root, &link).is_ok()));
        assert!(rx.recv_timeout(std::time::Duration::from_millis(300)).is_err());
        drop(lock);
        assert!(rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap());
    }

    /// A candidate that is a link is not taken: neither the file it leads to nor the link enters the registry.
    #[test]
    fn a_link_is_not_a_candidate() {
        let d = tempfile::tempdir().unwrap();
        let link = d.path().join("agente.gguf");
        std::fs::write(&link, b"GGUF fabrica").unwrap();
        let mut r = Registry::open(&d.path().join("registro"), &link).unwrap();
        std::fs::write(d.path().join("alheio"), b"GGUF alheio").unwrap();
        let cand = d.path().join("c.gguf");
        std::os::unix::fs::symlink(d.path().join("alheio"), &cand).unwrap();
        assert!(r.add_candidate(&cand, "b", serde_json::Value::Null).unwrap_err().to_string().contains("atalho"));
        assert_eq!(std::fs::read_dir(d.path().join("registro/modelos")).unwrap().count(), 0);
        assert!(d.path().join("alheio").exists());
    }
}
