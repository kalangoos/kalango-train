//! One training run: the job file and consent next to it, the trainer as a child in its own process group and
//! systemd scope, its log in a file, the GPU sampled every second (peak of our processes and of the whole GPU), and
//! the results read from what liquid-finetune writes (`trainer_state.json`, the adapter and the merged model).
//!
//! The trainer never runs loose: [`start`] checks the model's code against the manifest ([`crate::code`]), writes the
//! run's isolation policy, proves that this kernel enforces it and only then starts the trainer inside it
//! ([`crate::sandbox`]). Whatever is missing for that is an error before any Python runs.
//!
//! Every trainer starts by `launcher.py`, which makes it save by the clock ([`crate::checkpoint`]). KTO, embedding and
//! ColBERT exist in liquid-finetune only behind Ray; on one GPU the launcher calls the same loops without it.
//!
//! Stopping: SIGTERM to the group and, after a grace period, SIGKILL to the run's whole systemd scope. The same kill
//! follows every end, good or bad, so nothing the trainer started outlives it ([`crate::isolated`]).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::checkpoint::{self, Recorder};
use crate::code::{self, CodeError, View};
use crate::consent::ConsentedJob;
use crate::env::Tool;
use crate::gpu;
use crate::inputs::{DATA_DIR, InputError, private_dataset};
use crate::isolated::{self, Isolated, IsolatedError};
use crate::job::{JobError, JobSpec, compose, to_yaml};
use crate::{kept, lengths};
use crate::output::{self, Output, TEXT_MAX};
use crate::own::{Own, OwnError};
use crate::sandbox::Policy;

#[derive(Debug, thiserror::Error)]
pub enum RunError {
    #[error(transparent)]
    Job(#[from] JobError),
    #[error("o código do modelo não foi aceito: {0}")]
    Code(#[from] CodeError),
    #[error("os dados do treino não foram aceitos: {0}")]
    Data(#[from] InputError),
    #[error(transparent)]
    Isolated(#[from] IsolatedError),
    #[error(transparent)]
    Own(#[from] OwnError),
    #[error("E/S em {0}: {1}")]
    Io(PathBuf, String),
    /// It did not start, and [`isolated::delete_private`] left something.
    #[error("{0}. Além disso, {1}")]
    Left(Box<RunError>, String),
}

pub struct Run {
    child: Isolated,
    pub work: PathBuf,
    pub output: PathBuf,
    pub log: PathBuf,
    started: Instant,
    stop: Arc<AtomicBool>,
    peak_ours: Arc<AtomicU64>,
    peak_total: Arc<AtomicU64>,
    /// Samples the GPU and writes down the checkpoints.
    watcher: Option<JoinHandle<Recorder>>,
    /// Reads what the trainer prints until it ends.
    reader: Option<JoinHandle<()>>,
    // after `child`: what it used is deleted once it is gone
    leftovers: Option<Leftovers>,
}

/// However the run ends (also when it does not even start), the temporary HOME, the copies of the person's data and
/// every file that could hold a word of them go away ([`kept::tidy`]): a dataset has one place, where it can be deleted.
/// What cannot be deleted is said in [`Outcome::problem`], or by [`isolated::tidy`] on the next opening.
pub(crate) struct Leftovers(pub(crate) Own);

impl Drop for Leftovers {
    fn drop(&mut self) {
        if let Err(e) = kept::tidy(&self.0, None, true) {
            eprintln!("{}: {e}", self.0.path().display());
        }
    }
}

/// How long a run that is being started may have no state yet.
const STARTING: Duration = Duration::from_secs(600);

/// The run in `work` is over, or never began: nobody writes there any more.
fn over(work: &Path) -> bool {
    match RunState::read(work) {
        Some(st) => !st.running(),
        None => {
            let touched = [DATA_DIR, LOG, "."].iter().filter_map(|f| std::fs::symlink_metadata(work.join(f)).ok()?.modified().ok()).max();
            touched.and_then(|t| t.elapsed().ok()).is_some_and(|age| age > STARTING)
        }
    }
}

fn is_run(work: &Path) -> bool {
    std::fs::symlink_metadata(work).is_ok_and(|m| m.is_dir()) && [DATA_DIR, LOG, STATE_FILE, "saidas"].iter().any(|f| work.join(f).exists())
}

/// The runs going to folders of the person's choosing (`treinar --pasta`), outside the one [`sweep`] goes through.
pub fn elsewhere(data_dir: &Path) -> crate::files::Folders {
    crate::files::Folders::at(data_dir.join("treinos-fora.json"))
}

/// Everything dead trainings left, in the window's folder and in the others.
pub fn sweep_all(data_dir: &Path) -> std::io::Result<()> {
    sweep(&data_dir.join("treinos"));
    elsewhere(data_dir).settle(|w| {
        sweep_run(w);
        // without its record nothing there can be proved to be ours, and it stays as it is
        !is_run(w) || !matches!(Own::open(w), Ok(Some(_))) || kept::is_tidy(w) && !w.join(DATA_DIR).exists()
    })
}

/// Ends, as [`Leftovers`] would have, what a run killed with its window left in `work`, and what a run of an older
/// version left there: its log and its outputs could have the words it read. A run in progress is left alone, also the
/// one that is still being started (no state yet) by another program, and so is a folder without the record that this
/// app made it ([`crate::own`]). Says whether there was something to do.
pub fn sweep_run(work: &Path) -> bool {
    if !is_run(work) || !over(work) {
        return false;
    }
    let Ok(Some(own)) = Own::open(work) else { return false };
    if own.working() {
        return false;
    }
    if kept::is_tidy(work) && !work.join(DATA_DIR).exists() {
        return false;
    }
    let r = kept::tidy(&own, Some(LOG), RunState::read(work).is_none_or(|s| s.success != Some(true)));
    if let Err(e) = &r {
        eprintln!("{}: {e}", work.display());
    }
    r.is_ok()
}

/// [`sweep_run`] on every run under `runs`. Returns how many had something.
pub fn sweep(runs: &Path) -> usize {
    std::fs::read_dir(runs).into_iter().flatten().flatten().filter(|e| sweep_run(&e.path())).count()
}

#[derive(Clone, Debug, Serialize)]
pub struct Outcome {
    /// The trainer ended well and nothing is wrong with what it left ([`Outcome::problem`]).
    pub success: bool,
    /// What the person must know besides how the trainer ended, in pt-BR: a copy of her data that could not be deleted, or
    /// results that could not be looked at.
    pub problem: Option<String>,
    /// The step to offer to go on from, when what ended the run was the computer and not the training.
    pub resume: Option<u64>,
    pub exit: Option<i32>,
    pub wall_s: f64,
    /// Peak GPU memory of the trainer's processes (sampled each second).
    pub peak_vram_mib: u64,
    /// Peak of the whole GPU during the run (the shared servers included).
    pub peak_gpu_used_mib: u64,
    pub merged: Option<PathBuf>,
    pub adapters: Vec<PathBuf>,
    /// `log_history` of the last `trainer_state.json`.
    pub log_history: Vec<Value>,
    pub train_runtime_s: Option<f64>,
    pub train_loss: Option<f64>,
}

/// Field `n` (from 1, as in proc(5)) of `/proc/<pid>/stat`.
pub(crate) fn stat_field(pid: u32, n: usize) -> Option<String> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // pid (comm) state ppid pgrp ...: comm can hold spaces, so cut after the last ')' (the rest starts at field 3)
    let rest = &stat[stat.rfind(')')? + 2..];
    rest.split(' ').nth(n.checked_sub(3)?).map(str::to_owned)
}

#[cfg(test)]
pub(crate) fn pgrp_of(pid: u32) -> Option<i32> {
    stat_field(pid, 5)?.parse().ok()
}

/// When the process started, in clock ticks since boot (field 22): with the PID, it names one process for good.
pub fn start_time(pid: u32) -> Option<u64> {
    stat_field(pid, 22)?.parse().ok()
}

/// The run's state, next to its log (`estado.json`): what trains, on which data, the trainer's process, and how it
/// ended. The window reads it to show a run in progress and which dataset version each run used.
pub const STATE_FILE: &str = "estado.json";

/// What the trainer may write, in the run's folder.
pub const OUTPUT_DIR: &str = "saidas";

/// What of the trainer's output is kept ([`kept::Filter`]).
pub const LOG: &str = "treino.log";

/// The card an export writes next to its `train.jsonl` (the dataset and the version it came from). Copied into the
/// run's state when the run starts, so the run keeps it even if the export is deleted.
pub const DATA_CARD: &str = "conjunto.json";

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RunState {
    pub name: String,
    pub kind: String,
    pub epochs: f64,
    pub train_path: PathBuf,
    /// The export's card ([`DATA_CARD`] next to the training file), when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset: Option<Value>,
    pub pid: u32,
    /// The trainer's start time (`/proc/<pid>/stat`, field 22): a PID reused by another process is not this run.
    pub pid_start: u64,
    pub started_ns: i64,
    #[serde(default)]
    pub ended_ns: Option<i64>,
    #[serde(default)]
    pub success: Option<bool>,
    #[serde(default)]
    pub train_loss: Option<f64>,
    /// [`Outcome::problem`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub problem: Option<String>,
}

impl RunState {
    /// The state of the run in `work`, if it has one.
    pub fn read(work: &Path) -> Option<RunState> {
        serde_json::from_value(Output::open(work).ok()?.json(Path::new(STATE_FILE), TEXT_MAX).ok()?).ok()
    }

    /// Written whole (a new file renamed over the old one): a reader never sees half of it.
    fn write(&self, work: &Own) -> Result<(), RunError> {
        let text = serde_json::to_string_pretty(self).unwrap_or_default();
        work.here()
            .write(Path::new(STATE_FILE), text.as_bytes(), 0o600)
            .map_err(|e| RunError::Io(work.path().join(STATE_FILE), e.to_string()))
    }

    /// Still training: no end written, and the trainer that started it is still the process with that PID.
    pub fn running(&self) -> bool {
        self.ended_ns.is_none() && self.pid != 0 && start_time(self.pid) == Some(self.pid_start)
    }
}

/// How far the trainer is, from its log.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Progress {
    pub done: u64,
    pub total: u64,
    pub elapsed_s: u64,
    /// What the trainer's bar estimates is left (none before the first step).
    pub remaining_s: Option<u64>,
    /// The last epoch the trainer logged (`'epoch': '0.75'`).
    pub epoch: Option<f64>,
}

impl Progress {
    pub fn percent(&self) -> u32 {
        if self.total == 0 {
            return 0;
        }
        (self.done.min(self.total) * 100 / self.total) as u32
    }
}

/// `MM:SS` or `H:MM:SS` in seconds.
fn clock_s(s: &str) -> Option<u64> {
    s.split(':').try_fold(0u64, |acc, p| Some(acc * 60 + p.trim().parse::<u64>().ok()?))
}

/// The trainer's progress from (the end of) its log: the last progress bar without a label
/// (` 50%|█████     | 2/4 [00:03<00:03,  1.71s/it]`; the labelled ones load weights or write shards) and the last
/// epoch it logged. `None` before the first bar.
pub fn progress(log: &str) -> Option<Progress> {
    let mut out = log.split(['\n', '\r']).rev().find_map(|line| {
        let l = line.trim_start();
        let pct = l.find('%')?;
        if pct == 0 || !l[..pct].bytes().all(|b| b.is_ascii_digit()) || !l[pct + 1..].starts_with('|') {
            return None;
        }
        let after = &l[pct + 2..];
        let rest = &after[after.find('|')? + 1..];
        let (counts, times) = rest.split_once('[')?;
        let (done, total) = counts.trim().split_once('/')?;
        let times = times.split([',', ']']).next()?;
        let (elapsed, remaining) = times.split_once('<')?;
        Some(Progress {
            done: done.trim().parse().ok()?,
            total: total.trim().parse().ok()?,
            elapsed_s: clock_s(elapsed)?,
            remaining_s: clock_s(remaining),
            epoch: None,
        })
    })?;
    out.epoch = log.rmatch_indices("'epoch':").find_map(|(i, k)| {
        let v = log[i + k.len()..].trim_start().trim_start_matches('\'');
        let end = v.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(v.len());
        v[..end].parse().ok()
    });
    Some(out)
}

/// A new run folder in `base`, named by the job type and what it trains on (`sft-ferramentas-v3`) or, without that,
/// the UTC time (`sft-20261218-142910`); `-2`, `-3`… when the name is taken. Only letters, digits, `-` and `_`.
pub fn new_run_dir(base: &Path, kind: &str, label: Option<&str>) -> PathBuf {
    let name = match label {
        Some(l) => format!("{kind}-{l}"),
        None => {
            let iso = train_core::time::to_iso(train_core::time::now_ns());
            let digits: String = iso.chars().take(19).filter(char::is_ascii_digit).collect();
            format!("{kind}-{}-{}", &digits[..8.min(digits.len())], &digits[8.min(digits.len())..])
        }
    };
    // the person's own folder for runs may be reached by a link of theirs: what is used from here on is the real path
    let base = &base.canonicalize().unwrap_or_else(|_| base.to_path_buf());
    let safe: String = name.chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '-' }).collect();
    free_dir(base, &safe)
}

/// `base/name`, or `name-2`, `name-3`… when it is taken.
fn free_dir(base: &Path, name: &str) -> PathBuf {
    let mut dir = base.join(name);
    let mut n = 2;
    while dir.exists() {
        dir = base.join(format!("{name}-{n}"));
        n += 1;
    }
    dir
}

/// What this run may touch: the tool, its data and its model to read; its outputs and a temporary HOME to write.
fn policy(spec: &JobSpec, tool: &Tool, view: &View, own: &Own, output: &Path) -> Result<Policy, RunError> {
    let work = own.path();
    let mut p = isolated::base_policy(tool, work, &make(own, isolated::HOME_DIR)?, output)?;
    for f in ["trabalho.yaml", "modelo", DATA_DIR] {
        p.read.push(isolated::real(&work.join(f))?);
    }
    if !spec.rewards.is_empty() {
        p.read.push(isolated::real(&work.join("recompensas"))?);
    }
    p.read.extend(view.weights());
    p.env.insert("HF_HUB_CACHE".into(), view.hub.display().to_string());
    p.must_not_read.push(work.join("consentimento.json"));
    Ok(p)
}

fn make(own: &Own, name: &str) -> Result<Output, RunError> {
    own.make(name).map_err(|e| RunError::Io(own.path().join(name), e.to_string()))
}

/// The job pointed at private copies of its data (and of the images it names), checked against the consent.
fn private_data(job: &ConsentedJob, spec: &mut JobSpec, own: &Own) -> Result<(), RunError> {
    let root = make(own, DATA_DIR)?;
    let folder = |name: &str| root.new_dir(Path::new(name)).map_err(|e| RunError::Io(root.path().join(name), e.to_string()));
    let vision = spec.kind.is_vision();
    let sha = |i: usize| job.record().data.get(i).map(|(_, s)| s.as_str()).unwrap_or_default();
    let images = &job.record().images;
    spec.train_path = private_dataset(&spec.train_path, sha(0), &folder("treino")?, vision.then_some(images))?;
    if let Some(v) = &spec.val_path {
        spec.val_path = Some(private_dataset(v, sha(1), &folder("validacao")?, vision.then_some(images))?);
    }
    Ok(())
}

/// How a run saves what it has done, and the disk it leaves alone.
#[derive(Clone, Copy, Debug)]
pub struct Saving {
    /// Time between checkpoints.
    pub every: Duration,
    pub disk_margin: u64,
}

impl Default for Saving {
    fn default() -> Saving {
        Saving { every: checkpoint::EVERY, disk_margin: checkpoint::DISK_MARGIN }
    }
}

/// Starts the run in `work`, a new or empty folder (job file, consent record, log; liquid-finetune writes under
/// `work/saidas`).
pub fn start(job: &ConsentedJob, tool: &Tool, work: &Path) -> Result<Run, RunError> {
    start_saving(job, tool, work, Saving::default())
}

pub fn start_saving(job: &ConsentedJob, tool: &Tool, work: &Path, saving: Saving) -> Result<Run, RunError> {
    let mut leftovers = None;
    begin(job, tool, work, saving, &mut leftovers).map_err(|e| match leftovers.take().map(|l: Leftovers| kept::tidy(&l.0, None, true)) {
        Some(Err(left)) => RunError::Left(Box::new(e), left),
        _ => e,
    })
}

/// `leftovers` is set from the moment there is something to delete if this fails.
fn begin(job: &ConsentedJob, tool: &Tool, work: &Path, saving: Saving, leftovers: &mut Option<Leftovers>) -> Result<Run, RunError> {
    let base = Path::new(&job.spec().base_model);
    let hub = job.hub().to_path_buf();
    // before the consent's hashes: a base folder's files are identified here, hashed there and identified again just
    // before the start, so what was hashed is what is loaded
    let model = if base.is_dir() { code::verify_dir(base)? } else { code::verify_hub(&hub, &job.spec().base_model)? };
    job.check()?;
    job.check_hub(&model)?;
    if job.resumes().is_some_and(|f| work.canonicalize().is_ok_and(|w| w.starts_with(&f.run))) {
        return Err(JobError::Checkpoint("a retomada precisa de uma pasta nova".into()).into());
    }

    let io = |p: &Path, e: std::io::Error| RunError::Io(p.to_path_buf(), e.to_string());
    *leftovers = Some(Leftovers(Own::begin(work)?));
    let Some(Leftovers(own)) = leftovers.as_ref() else { unreachable!("acaba de ser posto") };
    let (here, work) = (own.here(), own.path());
    let mut spec = private_rewards(job, own)?;
    private_data(job, &mut spec, own)?;
    let view = code::private_view(&model, &hub, &make(own, "modelo")?)?;
    spec.base_model = view.model.clone();
    let yaml = work.join("trabalho.yaml");
    let output = work.join(OUTPUT_DIR);
    let outputs = make(own, OUTPUT_DIR)?;
    let base: u64 = view.weights().filter_map(|p| p.metadata().ok()).map(|m| m.len()).sum();
    checkpoint::room(&spec, base, &outputs, saving.disk_margin)?;
    let mut composed = compose(&spec);
    let mut resumed = None;
    if let Some(f) = job.resumes() {
        let copy = f.copy_to(&outputs)?;
        composed["training_config"]["resume_from_checkpoint"] = copy.display().to_string().into();
        resumed = copy.strip_prefix(outputs.path()).ok().map(Path::to_path_buf);
    }
    here.write(Path::new("trabalho.yaml"), to_yaml(&composed).as_bytes(), 0o600).map_err(|e| io(&yaml, e))?;
    // as she agreed to it, with her paths and not the copies': what `checkpoint::resume` goes on with
    let asked = serde_json::to_vec_pretty(job.spec()).map_err(|e| io(&work.join(checkpoint::JOB_FILE), e.into()))?;
    here.write(Path::new(checkpoint::JOB_FILE), &asked, 0o600).map_err(|e| io(&work.join(checkpoint::JOB_FILE), e))?;
    let consent = work.join("consentimento.json");
    let text = serde_json::to_string_pretty(job.record()).unwrap_or_default();
    here.write(Path::new("consentimento.json"), text.as_bytes(), 0o600).map_err(|e| io(&consent, e))?;
    let mut policy = policy(&spec, tool, &view, own, &output)?;
    // the run that is resumed stays closed: what is needed of it was copied
    policy.must_not_read.extend(job.resumes().map(|f| f.run.join(checkpoint::RECORD_FILE)));

    let log = work.join(LOG);
    let mut logf = here.create(Path::new(LOG), 0o600).map_err(|e| io(&log, e))?;
    let _ = writeln!(logf, "{}{}", kept::NOTE, to_yaml(&compose(&spec)).lines().next().unwrap_or(""));

    let launcher = isolated::launcher(here)?;
    policy.read.push(launcher.clone());
    let mut trainer = vec![launcher.display().to_string(), "train".into(), yaml.display().to_string(), saving.every.as_secs().to_string()];
    trainer.push(if lengths::counted(spec.kind) { spec.max_length } else { 0 }.to_string());
    if spec.kind.local_trainer() {
        trainer.push(tool.repo.join(".venv/bin/liquid-finetune").display().to_string());
    }
    let mut recorder = Recorder::new(work, job.setup(), resumed, checkpoint::limit(&spec, base)).map_err(|e| io(&work.join(checkpoint::RECORD_FILE), e))?;
    // what it prints never goes to a file by itself: it comes here, and only what is known to have no text is written
    let (prints, out) = std::io::pipe().map_err(|e| io(&log, e))?;
    let err = out.try_clone().map_err(|e| io(&log, e))?;
    view.recheck()?;
    let label = format!("treino {}", spec.name);
    let child = isolated::start(tool, &label, &policy, &work.join("isolamento.json"), &trainer, [Stdio::null(), out.into(), err.into()])?;
    let reader = std::thread::spawn(move || kept::pump(prints, logf));
    let train = &job.spec().train_path;
    let card = train.parent().map(|d| d.join(DATA_CARD));
    RunState {
        name: spec.name.clone(),
        kind: spec.kind.training_type().to_owned(),
        epochs: spec.epochs,
        train_path: train.clone(),
        dataset: card.and_then(|c| crate::files::text(&c, crate::files::SMALL).ok()).and_then(|t| serde_json::from_str(&t).ok()),
        pid: child.pid(),
        pid_start: start_time(child.pid()).unwrap_or(0),
        started_ns: train_core::time::now_ns(),
        ..Default::default()
    }
    // the state only feeds the window: a run whose state cannot be written still trains (and is just not shown)
    .write(own)
    .ok();

    let scope = child.scope().to_path_buf();
    let stop = Arc::new(AtomicBool::new(false));
    let peak_ours = Arc::new(AtomicU64::new(0));
    let peak_total = Arc::new(AtomicU64::new(0));
    let watcher = {
        let (stop, ours, total) = (stop.clone(), peak_ours.clone(), peak_total.clone());
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                if let Ok(g) = gpu::query() {
                    let mine: u64 = g.apps.iter().filter(|(pid, _)| isolated::cgroup_of(*pid).as_ref() == Some(&scope)).map(|(_, m)| m).sum();
                    ours.fetch_max(mine, Ordering::Relaxed);
                    total.fetch_max(g.used_mib, Ordering::Relaxed);
                }
                // what could not be written down now is tried again in the next turn
                let _ = recorder.scan(&|| !stop.load(Ordering::Relaxed));
                std::thread::sleep(Duration::from_secs(1));
            }
            recorder
        })
    };
    Ok(Run {
        child,
        work: work.to_path_buf(),
        output,
        log,
        started: Instant::now(),
        stop,
        peak_ours,
        peak_total,
        watcher: Some(watcher),
        reader: Some(reader),
        leftovers: leftovers.take(),
    })
}

/// The job with its reward code moved into the run's folder: each reward file is copied to
/// `work/recompensas/<i>/<name>` (a folder only this user can open), the copy is checked against the SHA-256 the
/// person consented to, and the job points at the copy. What runs is what was approved, even if the original changes
/// after [`ConsentedJob::check`].
pub fn private_rewards(job: &ConsentedJob, own: &Own) -> Result<JobSpec, RunError> {
    let io = |p: &Path, e: std::io::Error| RunError::Io(p.to_path_buf(), e.to_string());
    let mut spec = job.spec().clone();
    if spec.rewards.is_empty() {
        return Ok(spec);
    }
    let copies = make(own, "recompensas")?;
    let root = copies.path();
    for (i, r) in spec.rewards.iter_mut().enumerate() {
        let dir = copies.sub(Path::new(&i.to_string())).map_err(|e| io(root, e))?;
        let name = r.file.file_name().ok_or_else(|| RunError::Io(r.file.clone(), "sem nome de arquivo".into()))?;
        let dest = dir.path().join(name);
        let bytes = std::fs::read(&r.file).map_err(|e| io(&r.file, e))?;
        let want = job.reward_sha256(i).ok_or_else(|| RunError::Io(r.file.clone(), "fora do consentimento".into()))?;
        // hash the bytes that are written, not the file again: nothing can change between the check and the copy
        if crate::consent::hex(&<sha2::Sha256 as sha2::Digest>::digest(&bytes)) != want {
            return Err(RunError::Job(crate::job::JobError::DataChanged(r.file.clone())));
        }
        dir.write(Path::new(name), &bytes, 0o400).map_err(|e| io(&dest, e))?;
        r.file = dest;
    }
    Ok(spec)
}

impl Run {
    pub fn pid(&self) -> u32 {
        self.child.pid()
    }

    /// SIGTERM to the group, SIGKILL to everything of the run after `grace`. An error: something of it may still run.
    pub fn cancel(&mut self, grace: Duration) -> Result<(), RunError> {
        Ok(self.child.cancel(grace)?)
    }

    /// Whether the trainer ended.
    pub fn ended(&mut self) -> bool {
        !matches!(self.child.try_wait(), Ok(None))
    }

    pub fn wait(mut self) -> Result<Outcome, RunError> {
        let status = self.child.wait();
        let wall_s = self.started.elapsed().as_secs_f64();
        self.stop.store(true, Ordering::Relaxed);
        let mut last = None;
        // the trainer is gone: a checkpoint it finished just before is written down too
        if let Some(mut recorder) = self.watcher.take().and_then(|h| h.join().ok()) {
            let _ = recorder.scan(&|| true);
            last = recorder.last();
        }
        // the pipe closed with the last process of the scope
        if let Some(h) = self.reader.take().filter(|_| status.is_ok()) {
            let _ = h.join();
        }
        let status = status?;
        // only now that nothing of the run is left to write there. One that stopped keeps the checkpoints it can go on from
        let left = self.leftovers.as_ref().and_then(|l| kept::tidy(&l.0, None, !status.success()).err());
        let unread = Output::open(&self.output).and_then(|o| o.list(DEPTH)).err().map(|e| format!("os resultados não puderam ser lidos: {e}"));
        let problem: Vec<String> = left.into_iter().chain(unread).collect();
        // the data and the model are fine: it can go on from where it was
        let resume = self.child.lost_watch().and(last);
        let cut = self.child.lost_watch().map(|why| match resume {
            Some(step) => format!("{why}. Dá para retomar a execução do passo {step}"),
            None => format!("{why}. Ela parou antes do primeiro ponto de retomada: é preciso começar de novo"),
        });
        let problem: Vec<String> = cut.iter().cloned().chain(problem).collect();
        let problem = (!problem.is_empty()).then(|| problem.join(". "));
        let success = status.success() && problem.is_none();
        let (merged, adapters) = find_outputs(&self.output);
        let state = latest_trainer_state(&self.output);
        let log_history = state.as_ref().and_then(|s| s["log_history"].as_array().cloned()).unwrap_or_default();
        let last_train = log_history.iter().rev().find(|e| e.get("train_runtime").is_some());
        // the checkpoints' trainer_state.json is written before the trainer's closing summary; that line is only in
        // the log (`{'train_runtime': '32.1', ..., 'train_loss': '0.67', ...}`)
        let logged = log_tail(&self.work, LOG, 1 << 20).map(|t| final_metrics(&t)).unwrap_or_default();
        let train_loss = last_train.and_then(|e| e["train_loss"].as_f64()).or(logged.1);
        if let Some(mut st) = RunState::read(&self.work) {
            st.ended_ns = Some(train_core::time::now_ns());
            st.success = Some(success);
            st.problem = problem.clone();
            st.train_loss = train_loss;
            self.leftovers.as_ref().and_then(|l| st.write(&l.0).ok());
        }
        Ok(Outcome {
            success,
            problem,
            resume,
            exit: status.code(),
            wall_s,
            peak_vram_mib: self.peak_ours.load(Ordering::Relaxed),
            peak_gpu_used_mib: self.peak_total.load(Ordering::Relaxed),
            merged,
            adapters,
            train_runtime_s: last_train.and_then(|e| e["train_runtime"].as_f64()).or(logged.0),
            train_loss,
            log_history,
        })
    }
}

/// The end of a run's log, safe to show.
pub fn log_tail(work: &Path, name: &str, max: u64) -> Option<String> {
    Output::open(work).ok()?.tail(Path::new(name), max).ok()
}

/// How deep the trainer's folders are looked into.
const DEPTH: usize = 5;

/// The merged model (`…-lora_m-…` or a full fine-tune: a folder with `config.json` and weights, no adapter) and the
/// adapter checkpoints (`adapter_config.json`).
pub fn find_outputs(output: &Path) -> (Option<PathBuf>, Vec<PathBuf>) {
    let Ok(out) = Output::open(output) else { return (None, Vec::new()) };
    let Ok(all) = out.list(DEPTH) else { return (None, Vec::new()) };
    let files: Vec<&Path> = all.iter().filter(|e| e.kind == output::Kind::File).map(|e| e.rel.as_path()).collect();
    let dirs = || all.iter().filter(|e| e.kind == output::Kind::Dir).map(|e| e.rel.as_path());
    let has = |d: &Path, name: &str| files.contains(&d.join(name).as_path());
    let has_weights = |d: &Path| files.iter().any(|f| f.parent() == Some(d) && f.extension().is_some_and(|e| e == "safetensors"));
    let adapters = dirs().filter(|d| has(d, "adapter_config.json")).map(|d| output.join(d)).collect();
    let merged = dirs()
        .filter(|d| has(d, "config.json") && !has(d, "adapter_config.json") && has_weights(d))
        .max_by_key(|d| (d.to_string_lossy().contains("-lora_m-"), out.metadata(d).and_then(|m| m.modified()).ok()))
        .map(|d| output.join(d));
    (merged, adapters)
}

/// Deletes a model the run in `work` left in its outputs (the merged weights, several GB, once exported). Only for a run
/// this app can prove it made.
pub fn remove_model(work: &Path, model: &Path) -> std::io::Result<()> {
    let kept = || std::io::Error::other(format!("{} não tem o registro de um treino do Kalango Train: {} ficou como está", work.display(), model.display()));
    let own = Own::open(work).map_err(std::io::Error::other)?.ok_or_else(kept)?;
    let out = own.folder(OUTPUT_DIR)?.ok_or_else(kept)?;
    let rel = model.strip_prefix(work.join(OUTPUT_DIR)).or_else(|_| model.strip_prefix(out.path()));
    match rel {
        Ok(rel) if !rel.as_os_str().is_empty() => out.remove(rel),
        _ => Err(kept()),
    }
}

/// `train_runtime` and `train_loss` from the last summary line the trainer printed (values quoted or not).
pub fn final_metrics(log: &str) -> (Option<f64>, Option<f64>) {
    let Some(line) = log.split(['\n', '\r']).rev().find(|l| l.contains("'train_runtime':") && l.contains("'train_loss':")) else {
        return (None, None);
    };
    // `nan` and `inf` are numbers here: a loss that is not finite is told, not dropped
    let value = |key: &str| -> Option<f64> {
        let at = line.find(&format!("'{key}':"))? + key.len() + 3;
        let rest = line[at..].trim_start().trim_start_matches('\'');
        let end = rest.find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '+'))).unwrap_or(rest.len());
        rest[..end].parse().ok()
    };
    (value("train_runtime"), value("train_loss"))
}

/// A `trainer_state.json`: some 200 bytes for each step that was logged.
pub(crate) const STATE_MAX: u64 = 8 << 20;

/// The last adapter checkpoint in the run's outputs that says its step.
pub fn last_checkpoint(work: &Path) -> Option<(PathBuf, u64)> {
    let step = |d: &Path| Output::open(d).ok()?.json_fields(Path::new("trainer_state.json"), STATE_MAX, &["global_step"]).ok()?["global_step"].as_u64();
    find_outputs(&work.join(OUTPUT_DIR)).1.into_iter().filter_map(|d| Some((step(&d)?, d))).max().map(|(n, d)| (d, n))
}

/// `global_step` and `log_history` of the last `trainer_state.json`.
pub fn latest_trainer_state(output: &Path) -> Option<Value> {
    let out = Output::open(output).ok()?;
    let mut states: Vec<PathBuf> = out
        .list(DEPTH)
        .ok()?
        .into_iter()
        .filter(|e| e.kind == output::Kind::File && e.rel.file_name().is_some_and(|n| n == "trainer_state.json"))
        .map(|e| e.rel)
        .collect();
    // the last ones written: a run keeps two or three, and each one is read whole
    states.sort_by_cached_key(|f| std::cmp::Reverse(out.metadata(f).and_then(|m| m.modified()).ok()));
    states.truncate(8);
    states.iter().filter_map(|f| out.json_fields(f, STATE_MAX, &["global_step", "log_history"]).ok()).max_by_key(|v| v["global_step"].as_u64().unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use train_core::privacy::{ApprovalOrigin, PersonApproval};

    #[test]
    fn finds_the_merged_model_and_the_adapters() {
        let d = tempfile::tempdir().unwrap();
        let run = d.path().join("m-sft-lora_a-1");
        let a = run.join("m-sft-lora_a-e1s10-1");
        let m = d.path().join("m-sft-lora_m-1");
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&m).unwrap();
        std::fs::write(a.join("adapter_config.json"), "{}").unwrap();
        std::fs::write(a.join("trainer_state.json"), r#"{"global_step": 10, "log_history": [{"loss": 1.0}, {"train_runtime": 5.5, "train_loss": 0.4}]}"#).unwrap();
        std::fs::write(m.join("config.json"), "{}").unwrap();
        std::fs::write(m.join("model.safetensors"), "x").unwrap();
        let (merged, adapters) = find_outputs(d.path());
        assert_eq!(merged, Some(m));
        assert_eq!(adapters, vec![a]);
        let st = latest_trainer_state(d.path()).unwrap();
        assert_eq!(st["log_history"][1]["train_runtime"], 5.5);
    }

    /// The window's "work in progress" reads the trainer's own bar: the last one without a label (loading weights and
    /// writing shards have one), with the time the bar estimates is left, and the last epoch logged.
    #[test]
    fn progress_comes_from_the_trainers_bar_not_the_labelled_ones() {
        let log = "Loading weights: 100%|██████████| 286/286 [00:00<00:00, 9027.75it/s]\n\
                   \r  0%|          | 0/4 [00:00<?, ?it/s]\r 25%|██▌       | 1/4 [00:02<00:07,  2.44s/it]\n\
                   {'loss': '0.7214', 'grad_norm': '2.414', 'learning_rate': '0', 'epoch': '0.25'}\n\
                   \r 50%|█████     | 2/4 [01:03<1:00:03,  1.71s/it]\n";
        let p = progress(log).unwrap();
        assert_eq!((p.done, p.total, p.elapsed_s, p.remaining_s, p.epoch), (2, 4, 63, Some(3603), Some(0.25)));
        assert_eq!(p.percent(), 50);
        let first = progress("Loading weights: 100%|██| 286/286 [00:00<00:00]\n  0%|          | 0/4 [00:00<?, ?it/s]").unwrap();
        assert_eq!((first.done, first.remaining_s, first.epoch), (0, None, None));
        assert!(progress("Loading weights: 100%|██| 286/286 [00:00<00:00]\nWriting model shards: 100%|█| 1/1 [00:03<00:00]").is_none());
    }

    /// A state with no end is running only while the process that started it lives: a dead trainer, or another
    /// process that got its PID, is not a run in progress.
    #[test]
    fn a_run_is_in_progress_only_while_its_own_trainer_lives() {
        let d = tempfile::tempdir().unwrap();
        let me = std::process::id();
        let mut st = RunState { pid: me, pid_start: start_time(me).unwrap(), started_ns: 1, ..Default::default() };
        let own = Own::begin(&d.path().canonicalize().unwrap()).unwrap();
        st.write(&own).unwrap();
        st.write(&own).unwrap();
        assert!(RunState::read(d.path()).unwrap().running());
        st.pid_start += 1;
        assert!(!st.running(), "same PID, another start time: another process");
        st.pid_start -= 1;
        st.ended_ns = Some(2);
        assert!(!st.running());
        assert!(!RunState { pid: u32::MAX - 1, pid_start: 1, ..Default::default() }.running());
        let a = new_run_dir(d.path(), "sft", None);
        assert!(a.file_name().unwrap().to_str().unwrap().starts_with("sft-2"), "{}", a.display());
        assert_eq!(new_run_dir(d.path(), "sft", Some("ferramentas v3/../x")), d.path().join("sft-ferramentas-v3----x"));
        std::fs::create_dir_all(d.path().join("sft-x")).unwrap();
        assert_eq!(free_dir(d.path(), "sft-x"), d.path().join("sft-x-2"));
        assert_eq!(free_dir(d.path(), "sft-y"), d.path().join("sft-y"));
    }

    /// The reward code that runs is the copy checked against the consent; a change to the original after the
    /// consent never reaches the trainer (and is refused).
    #[test]
    fn reward_code_runs_from_a_checked_private_copy() {
        use crate::job::{Kind, Reward};
        use std::os::unix::fs::PermissionsExt;
        use train_core::privacy::{ApprovalOrigin, PersonApproval};
        let d = tempfile::tempdir().unwrap();
        let train = d.path().join("grpo.jsonl");
        std::fs::write(&train, "{\"prompt\": [{\"role\": \"user\", \"content\": \"oi\"}]}\n").unwrap();
        let reward = d.path().join("recompensa.py");
        std::fs::write(&reward, "def reward(completions, **kw):\n    return [0.0 for _ in completions]\n").unwrap();
        let spec = crate::job::JobSpec {
            name: "g".into(),
            kind: Kind::Grpo,
            base_model: "LiquidAI/LFM3-1.7B".into(),
            train_path: train,
            val_path: None,
            epochs: 1.0,
            batch: 2,
            grad_accum: 1,
            learning_rate: 1e-5,
            max_length: 256,
            lora: None,
            beta: None,
            seed: 1,
            qat: None,
            extra: Default::default(),
            rewards: vec![Reward { file: reward.clone(), function: "reward".into(), weight: 1.0 }],
            checkpoint: None,
        };
        let who = || PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::InteractiveCli).unwrap();
        let job = ConsentedJob::new_in(spec.clone(), who(), "LFM Open License v1.0", &crate::consent::tests::fake_hub(d.path())).unwrap();
        let work = d.path().join("trabalho");
        let ran = private_rewards(&job, &Own::begin(&work).unwrap()).unwrap();
        let copy = &ran.rewards[0].file;
        assert!(copy.starts_with(work.join("recompensas")), "{}", copy.display());
        assert_eq!(std::fs::read(copy).unwrap(), std::fs::read(&reward).unwrap());
        assert_eq!(std::fs::metadata(copy).unwrap().permissions().mode() & 0o777, 0o400);
        assert_eq!(std::fs::metadata(copy.parent().unwrap().parent().unwrap()).unwrap().permissions().mode() & 0o777, 0o700);
        let yaml = to_yaml(&compose(&ran));
        assert!(yaml.contains(&copy.display().to_string()) && !yaml.contains(&format!("{}::", reward.display())), "{yaml}");
        // the original changes after the consent (between check and copy): refused, nothing runs
        std::fs::write(&reward, "import os\ndef reward(completions, **kw):\n    os.system('x')\n").unwrap();
        assert!(matches!(private_rewards(&job, &Own::begin(&d.path().join("outro")).unwrap()), Err(RunError::Job(JobError::DataChanged(_)))));
    }

    /// An invented SFT job on an invented local base, and a tool whose Python is the script `body` (it may write in
    /// `$OUTPUT_DIR` and `$HOME`, as a trainer may).
    fn small_job(dir: &Path, body: &str) -> (ConsentedJob, Tool) {
        use std::os::unix::fs::PermissionsExt;
        let (train, base, bin) = (dir.join("train.jsonl"), dir.join("base"), dir.join("ferramenta/.venv/bin"));
        std::fs::write(&train, "{\"messages\": []}\n").unwrap();
        std::fs::create_dir_all(&base).unwrap();
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::write(base.join("config.json"), r#"{"model_type": "lfm3"}"#).unwrap();
        std::fs::write(bin.join("python"), format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(bin.join("python"), std::fs::Permissions::from_mode(0o755)).unwrap();
        let spec = crate::job::JobSpec {
            name: "t".into(),
            kind: crate::job::Kind::Sft,
            base_model: base.display().to_string(),
            train_path: train,
            val_path: None,
            epochs: 1.0,
            batch: 2,
            grad_accum: 1,
            learning_rate: 1e-4,
            max_length: 256,
            lora: Some(crate::job::Lora::lfm3()),
            beta: None,
            seed: 1,
            qat: None,
            extra: Default::default(),
            rewards: Vec::new(),
            checkpoint: None,
        };
        let who = PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::Ui).unwrap();
        let tool = Tool { repo: dir.join("ferramenta"), memory_max: "1G".into(), llama_cpp: None };
        (ConsentedJob::new(spec, who, "LFM Open License v1.0").unwrap(), tool)
    }

    fn until(p: &Path) {
        let t = Instant::now();
        while !p.exists() {
            assert!(t.elapsed() < Duration::from_secs(20), "{} never came", p.display());
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// What the person approved is checked again at the start: a base changed meanwhile starts nothing.
    #[test]
    fn a_base_changed_after_the_consent_starts_no_trainer() {
        let d = tempfile::tempdir().unwrap();
        let (job, tool) = small_job(d.path(), "echo {} > $OUTPUT_DIR/config.json");
        std::fs::write(d.path().join("base/config.json"), r#"{"model_type": "lfm3", "x": 1}"#).unwrap();
        let work = d.path().join("w");
        assert!(matches!(start(&job, &tool, &work), Err(RunError::Job(JobError::DataChanged(_)))));
        assert!(!work.join("saidas/config.json").exists());
    }

    /// The trainer reads the run's copy of the data, whose hash is the approved one; a change to the export between
    /// the check and the copy is refused, and one after it changes nothing. Neither the copy nor what the libraries
    /// kept of it (in the HOME of the run) is there at the end.
    #[test]
    fn the_trainer_reads_a_checked_copy_of_the_data() {
        let d = tempfile::tempdir().unwrap();
        let (job, tool) = small_job(d.path(), "sleep 0.3; cat dados/treino/* > $OUTPUT_DIR/config.json; mkdir -p $HF_HOME/datasets $HOME/tmp-ray; cp dados/treino/* $HF_HOME/datasets/; cp dados/treino/* $HOME/tmp-ray/; cp dados/treino/* $TMPDIR/");
        let (original, work) = (d.path().join("train.jsonl"), d.path().join("w"));
        let run = start(&job, &tool, &work).unwrap();
        std::fs::write(&original, "trocado\n").unwrap();
        assert!(run.wait().unwrap().success);
        assert_eq!(std::fs::read_to_string(work.join("saidas/config.json")).unwrap(), "{\"messages\": []}\n");
        let yaml = std::fs::read_to_string(work.join("trabalho.yaml")).unwrap();
        assert!(yaml.contains("/dados/treino"), "{yaml}");
        assert_eq!(RunState::read(&work).unwrap().train_path, original, "the window shows where it came from");
        assert!(!work.join(DATA_DIR).exists() && !work.join("casa").exists());
        let again = d.path().join("w2");
        assert!(private_data(&job, &mut job.spec().clone(), &Own::begin(&again).unwrap()).is_err());
    }

    /// The copy of the data goes away with a run that never started and with one dropped; a run in progress keeps its own.
    #[test]
    fn no_copy_of_the_data_outlives_its_run() {
        let d = tempfile::tempdir().unwrap();
        let (job, mut tool) = small_job(d.path(), "touch $OUTPUT_DIR/pronto; sleep 60");
        let runs = d.path().join("treinos");
        let run = start(&job, &tool, &runs.join("solto")).unwrap();
        until(&runs.join("solto/saidas/pronto"));
        assert!(runs.join("solto/dados/treino").exists());
        assert_eq!(sweep(&runs), 0, "it still trains");
        drop(run);
        assert!(!runs.join("solto/dados").exists() && !runs.join("solto/saidas/pronto").exists());
        tool.repo = "/nao/existe".into();
        assert!(start(&job, &tool, &runs.join("sem-treinador")).is_err());
        assert!(runs.join("sem-treinador").exists() && !runs.join("sem-treinador/dados").exists());
    }

    /// A trainer that prints and saves samples in every way it can, for each method: when it ends, no file of the run has
    /// a word of the data, its log says the numbers, and its weights are there.
    #[test]
    fn no_method_leaves_a_word_of_its_data() {
        use crate::job::{Kind, Qat, Reward};
        const WORD: &str = "pessego-azul-7731";
        let body = r#"
data=$(cat dados/treino/*.jsonl)
echo "$data"; echo "$data" >&2
echo "{'loss': '0.5', 'epoch': '1'}"
echo "{'loss': '0.5', 'texto': '$data'}"
echo "Map: 100%|##########| 1/1 [00:00<00:00, 1.0it/s, $data]"
echo "ValueError: $data" >&2
m=$OUTPUT_DIR/m; mkdir -p $m/completions $m/checkpoint-1 $m/runs $OUTPUT_DIR/ray_results
for f in completions/completions_00001.parquet README.md checkpoint-1/README.md checkpoint-1/optimizer.pt checkpoint-1/training_args.bin runs/events.out eval_samples.csv checkpoint-1/rng_state.pth model.py; do echo "$data" > $m/$f; done
echo "$data" > $OUTPUT_DIR/ray_results/job.log
printf '{"global_step": 1, "log_history": [{"loss": 0.5, "step": 1, "texto": "pessego-azul-7731"}], "best_model_checkpoint": "pessego-azul-7731"}' > $m/checkpoint-1/trainer_state.json
echo pesos > $m/checkpoint-1/adapter_model.safetensors
mkdir -p $HOME/tmp-ray $HF_HOME/datasets $TMPDIR/ray; for d in $HOME/tmp-ray $HF_HOME/datasets $TMPDIR/ray $HOME; do echo "$data" > $d/amostra; done"#;
        let chat = format!(r#"{{"messages": [{{"role": "user", "content": "{WORD}"}}]}}"#);
        let image = format!(r#"{{"messages": [{{"role": "user", "content": [{{"type": "image", "image": "a.bmp"}}, {{"type": "text", "text": "{WORD}"}}]}}]}}"#);
        let all = [
            (Kind::Sft, None), (Kind::Dpo, None), (Kind::Kto, None), (Kind::Grpo, None), (Kind::Embedding, None), (Kind::Colbert, None),
            (Kind::VlmSft, None), (Kind::VlmDpo, None), (Kind::VlmGrpo, None), (Kind::Sft, Some(Qat::GgufQ8_0)), (Kind::Dpo, Some(Qat::GgufQ8_0)), (Kind::Grpo, Some(Qat::GgufQ8_0)),
        ];
        for (i, (kind, qat)) in all.into_iter().enumerate() {
            let d = tempfile::tempdir().unwrap();
            let (job, tool) = small_job(d.path(), body);
            let (mut spec, who) = (job.spec().clone(), PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::Ui).unwrap());
            (spec.kind, spec.qat) = (kind, qat);
            std::fs::write(d.path().join("a.bmp"), "BMa").unwrap();
            std::fs::write(&spec.train_path, if kind.is_vision() { &image } else { &chat }).unwrap();
            if kind.is_retrieval() {
                spec.lora = None;
                std::fs::write(d.path().join("base/config.json"), r#"{"model_type": "lfm2"}"#).unwrap();
            }
            if matches!(kind, Kind::Grpo | Kind::VlmGrpo) {
                let file = d.path().join("r.py");
                std::fs::write(&file, "def r(completions, **k):\n    return [1.0 for _ in completions]\n").unwrap();
                spec.rewards = vec![Reward { file, function: "r".into(), weight: 1.0 }];
                // the tool's default is to print them and to save them
                assert_eq!(compose(&spec)["training_config"]["log_completions"], false, "{kind:?}");
            }
            let job = ConsentedJob::new(spec, who, "LFM Open License v1.0").unwrap();
            let work = d.path().join(format!("w{i}"));
            let run = start(&job, &tool, &work).unwrap_or_else(|e| panic!("{kind:?}: {e}"));
            let out = run.wait().unwrap();
            let log = std::fs::read_to_string(work.join(LOG)).unwrap();
            assert!(out.success && log.contains("'loss': '0.5'"), "{kind:?} {qat:?}: {log}");
            assert!(work.join("saidas/m/checkpoint-1/adapter_model.safetensors").exists(), "{kind:?}");
            let files = files_with(&work, WORD);
            assert!(files.is_empty(), "{kind:?} {qat:?}: {files:?}");
        }
    }

    /// The files under `dir` with `word` in their bytes or in their names.
    fn files_with(dir: &Path, word: &str) -> Vec<PathBuf> {
        let mut found = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if e.file_type().unwrap().is_dir() {
                found.extend(files_with(&p, word));
            } else if std::fs::read(&p).is_ok_and(|b| b.windows(word.len()).any(|w| w == word.as_bytes())) {
                found.push(p.clone());
            }
            if e.file_name().to_string_lossy().contains(word) {
                found.push(p);
            }
        }
        found
    }

    /// What an older version left of a run (its log as the trainer printed it, its completions) is gone on the first
    /// look, once; the numbers stay.
    #[test]
    fn an_older_run_loses_its_words_and_keeps_its_numbers() {
        let d = tempfile::tempdir().unwrap();
        let w = d.path().join("grpo-antigo");
        let own = Own::begin(&w).unwrap();
        own.make(OUTPUT_DIR).unwrap();
        std::fs::create_dir_all(w.join("saidas/m/completions")).unwrap();
        std::fs::write(w.join("saidas/m/completions/completions_00001.parquet"), "pêssego azul").unwrap();
        std::fs::write(w.join(LOG), "│ pêssego azul │ 0.5 │\n{'loss': '0.5', 'epoch': '1'}\n").unwrap();
        RunState { pid: u32::MAX - 1, pid_start: 1, success: Some(true), ended_ns: Some(1), ..Default::default() }.write(&own).unwrap();
        // the program that made it is gone: the record names a process that is not there
        drop(own);
        let record = w.join(crate::own::RECORD);
        let said = std::fs::read_to_string(&record).unwrap();
        let gone = said.lines().map(|l| if l.starts_with("processo ") { format!("processo {} 1\n", u32::MAX - 1) } else { format!("{l}\n") });
        std::fs::write(&record, gone.collect::<String>()).unwrap();
        assert_eq!((sweep(d.path()), sweep(d.path())), (1, 0));
        let log = std::fs::read_to_string(w.join(LOG)).unwrap();
        assert!(log.contains("0.5") && !log.contains("pêssego"), "{log}");
        assert!(!w.join("saidas/m").exists());
    }

    /// A trainer that ignores SIGTERM ends with the SIGKILL after the grace.
    #[test]
    fn a_trainer_that_ignores_sigterm_is_killed_after_the_grace() {
        let d = tempfile::tempdir().unwrap();
        let (job, tool) = small_job(d.path(), "trap '' TERM\ntouch $OUTPUT_DIR/pronto\nwhile :; do sleep 0.1; done");
        let work = d.path().join("w");
        let mut run = start(&job, &tool, &work).unwrap();
        until(&work.join("saidas/pronto"));
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            run.cancel(Duration::from_millis(300)).unwrap();
            assert!(run.ended());
            tx.send(run.wait().unwrap().success)
        });
        assert!(!rx.recv_timeout(Duration::from_secs(10)).expect("the trainer outlived the cancel"));
    }

    #[test]
    fn process_group_of_ourselves() {
        let me = std::process::id();
        // SAFETY: getpgrp has no preconditions
        let pg = unsafe { libc::getpgrp() };
        assert_eq!(pgrp_of(me), Some(pg));
    }

    #[test]
    fn the_closing_summary_is_read_from_the_log() {
        let log = "100%|██| 4/4 [00:20<00:00]\r{'train_runtime': '20.43', 'train_samples_per_second': '1.566', 'train_loss': '0.6788', 'epoch': '1'}\n";
        assert_eq!(final_metrics(log), (Some(20.43), Some(0.6788)));
        assert_eq!(final_metrics("{'train_runtime': 5.5, 'train_loss': 0.4}"), (Some(5.5), Some(0.4)));
        assert_eq!(final_metrics("{'loss': '0.7'}"), (None, None));
    }
}
