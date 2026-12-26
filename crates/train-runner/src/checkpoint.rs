//! Going on from where a run stopped. A checkpoint is written by the run itself, inside its isolation, and part of it is
//! pickle (the optimizer, the schedule, the random states), which can execute code when it is loaded. So:
//!
//! - it is named by a run of ours and a step ([`CheckpointRef`]), never by a path;
//! - as soon as it is whole, this app writes down every file of it with its SHA-256 in [`RECORD_FILE`], next to the run
//!   and out of its reach. What has no such record (half written, or put there by somebody) is not a checkpoint;
//! - the record says what was being trained ([`Setup`]), and only the same training goes on from it;
//! - the new run gets a copy made of the bytes that were checked, and never sees the old run;
//! - it is loaded only inside the isolation, with `torch.load` kept to weights ([`crate::isolated::base_policy`]).
//!
//! `launcher.py` asks the trainer to save every [`EVERY`] and marks what is whole.

use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::job::{CHECKPOINTS_KEPT, CheckpointRef, JobError, JobSpec};
use crate::own::Own;
use crate::output::{Kind, Output, TEXT_MAX};
use crate::run::{OUTPUT_DIR, RunState};

/// Next to the run's log: the run's checkpoints, file by file.
pub const RECORD_FILE: &str = "pontos.json";
/// The last file of a checkpoint, written by `launcher.py` (the same name there) once the trainer is done with it.
const WHOLE: &str = ".kalango-completo";
/// Where a resumed run finds its copy, and goes on writing (liquid-finetune writes next to what it resumes from).
const RESUMED_DIR: &str = "retomada";
/// How often a checkpoint is asked for: what a stopped run loses at most, give or take a step.
pub const EVERY: Duration = Duration::from_secs(5 * 60);
/// Free disk left alone.
pub const DISK_MARGIN: u64 = 2 << 30;
/// `saidas/<run name>/<checkpoint>/<file>`, and one more for what a trainer keeps in folders.
const DEPTH: usize = 5;
/// Files in one checkpoint: the trainers write about twenty.
const FILES_MAX: usize = 1024;
/// What a checkpoint has besides weights and optimizer, whatever the model's size: the tokenizer and the history.
const SMALL_FILES: u64 = 64 << 20;

/// What a run trains, part by part, each as a SHA-256: a checkpoint continues only the same training.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Setup {
    pub model: String,
    pub data: String,
    pub rewards: String,
    /// Everything else of the job but its name and the batch.
    pub config: String,
    pub batch: u32,
}

impl Setup {
    /// What is not the same in `other`.
    fn difference(&self, other: &Setup) -> Option<String> {
        let part = [
            ("o modelo base", self.model != other.model),
            ("os dados", self.data != other.data),
            ("o código de recompensa", self.rewards != other.rewards),
            ("a configuração", self.config != other.config),
        ];
        if let Some((what, _)) = part.iter().find(|(_, differs)| *differs) {
            return Some(format!("{what} não é o mesmo do treino que o gravou"));
        }
        (self.batch != other.batch).then(|| format!("o treino que o gravou usa lote {}, e este usaria {}", self.batch, other.batch))
    }
}

/// One checkpoint: every file of it, relative to its folder.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Point {
    pub step: u64,
    /// Relative to the run's outputs.
    folder: PathBuf,
    /// All of it: no more than this is read again.
    bytes: u64,
    pub files: Vec<(PathBuf, String)>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Record {
    setup: Setup,
    points: Vec<Point>,
}

/// Keeps [`RECORD_FILE`] of a run in progress.
pub(crate) struct Recorder {
    work: PathBuf,
    record: Record,
    /// The copy this run goes on from, in the outputs: it belongs to the run that wrote it.
    resumed: Option<PathBuf>,
    /// Bytes a checkpoint may have ([`needed`]): the folder is written by others, and all of it is read.
    limit: u64,
}

impl Recorder {
    /// Starts the record of a run.
    pub(crate) fn new(work: &Path, setup: Setup, resumed: Option<PathBuf>, limit: u64) -> std::io::Result<Recorder> {
        let r = Recorder { work: work.to_path_buf(), record: Record { setup, points: Vec::new() }, resumed, limit };
        r.write()?;
        Ok(r)
    }

    fn write(&self) -> std::io::Result<()> {
        let text = serde_json::to_vec_pretty(&self.record)?;
        // (written again at each checkpoint: only in a folder proved to be of a run of ours)
        let own = Own::open(&self.work).map_err(std::io::Error::other)?;
        own.ok_or_else(|| std::io::Error::other("a pasta não é de uma execução deste app"))?.here().write(Path::new(RECORD_FILE), &text, 0o600)
    }

    /// The step of the newest checkpoint written down.
    pub(crate) fn last(&self) -> Option<u64> {
        self.record.points.iter().map(|p| p.step).max()
    }

    /// Writes down the checkpoints that became whole and drops the ones that are gone. One already written down is not
    /// read again: what it was when it became whole is what counts. Stops when `go_on` says no, with nothing half read
    /// written down.
    pub(crate) fn scan(&mut self, go_on: &dyn Fn() -> bool) -> std::io::Result<()> {
        let out = Output::open(&self.work)?.dir(Path::new(OUTPUT_DIR))?;
        let all = out.list(DEPTH)?;
        let whole: Vec<&Path> = all
            .iter()
            .filter(|e| e.kind == Kind::File && e.rel.file_name().is_some_and(|n| n == WHOLE))
            .filter_map(|e| e.rel.parent())
            .filter(|f| self.resumed.as_deref() != Some(*f))
            .collect();
        let before = self.record.points.len();
        self.record.points.retain(|p| whole.contains(&p.folder.as_path()));
        let mut changed = self.record.points.len() != before;
        for folder in whole {
            if self.record.points.iter().any(|p| p.folder == folder) {
                continue;
            }
            // deleted by the trainer meanwhile, or not what a trainer leaves: not a checkpoint
            let Ok(point) = out.dir(folder).and_then(|dir| point(&dir, folder, self.limit, go_on)) else { continue };
            self.record.points.push(point);
            changed = true;
        }
        if changed { self.write() } else { Ok(()) }
    }
}

fn point(dir: &Output, folder: &Path, limit: u64, go_on: &dyn Fn() -> bool) -> std::io::Result<Point> {
    let state = dir.json_fields(Path::new("trainer_state.json"), crate::run::STATE_MAX, &["global_step"])?;
    let step = state["global_step"].as_u64().ok_or_else(|| std::io::Error::other("sem o passo"))?;
    let files = names(dir)?;
    if files.len() > FILES_MAX {
        return Err(std::io::Error::other("arquivos demais para um ponto"));
    }
    let bytes = files.iter().map(|f| Ok(dir.metadata(f)?.len())).sum::<std::io::Result<u64>>()?;
    if bytes > limit {
        return Err(std::io::Error::other(format!("{bytes} bytes, mais que os {limit} que um ponto deste treino pode ter")));
    }
    let mut left = bytes;
    let files = files.into_iter().map(|f| dir.sha256_within(&f, &mut left, go_on).map(|sha| (f, sha))).collect::<std::io::Result<_>>()?;
    Ok(Point { step, folder: folder.to_path_buf(), bytes, files })
}

/// The files of a checkpoint's folder; anything that is not a plain file or folder refuses it.
fn names(dir: &Output) -> std::io::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for e in dir.list(DEPTH)? {
        match e.kind {
            Kind::File => files.push(e.rel),
            Kind::Dir => {}
            Kind::Link | Kind::Other => return Err(std::io::Error::other(format!("{} não é um arquivo comum", e.rel.display()))),
        }
    }
    Ok(files)
}

/// The checkpoint a job names, found in our runs.
#[derive(Clone, Debug)]
pub struct Found {
    /// The folder of the run that wrote it.
    pub run: PathBuf,
    pub point: Point,
    setup: Setup,
}

fn refuse(why: impl Into<String>) -> JobError {
    JobError::Checkpoint(why.into())
}

/// The job of a run as the person agreed to it, in the run's folder: with it the run can be gone on with.
pub const JOB_FILE: &str = "pedido.json";

/// The step that the run in the folder `run` can go on from: it ended without finishing, however that was (an error, a
/// computer that froze or was turned off), and wrote a checkpoint down. Reads little, for a list on a screen: [`resume`]
/// is what looks at the checkpoint itself.
pub fn offer(run: &Path) -> Option<u64> {
    if RunState::read(run).is_none_or(|s| s.running() || s.success == Some(true)) {
        return None;
    }
    let here = Output::open(run).ok()?;
    here.file(Path::new(JOB_FILE), TEXT_MAX).ok()?;
    read_record(&here).ok()?.points.iter().map(|p| p.step).max()
}

/// The job of the run `name` in `runs`, to go on from the newest checkpoint that is still as it was written. Like
/// [`prepare`]: the person is shown [`Found::describe`] and agrees, and only then
/// [`crate::consent::ConsentedJob::resuming`].
pub fn resume(runs: &Path, name: &str) -> Result<(JobSpec, Found), JobError> {
    let (run, record) = open_run(runs, name)?;
    if RunState::read(run.path()).is_some_and(|s| s.success == Some(true)) {
        return Err(refuse(format!("a execução {name:?} já terminou")));
    }
    let mut spec: JobSpec = run
        .bytes(Path::new(JOB_FILE), TEXT_MAX)
        .and_then(|b| Ok(serde_json::from_slice(&b)?))
        .map_err(|e| refuse(format!("a execução {name:?} não guardou o pedido dela: {e}")))?;
    let mut steps: Vec<u64> = record.points.iter().map(|p| p.step).collect();
    steps.sort();
    let mut why = refuse(format!("a execução {name:?} parou antes de gravar o primeiro ponto: é preciso começar de novo"));
    for step in steps.into_iter().rev() {
        spec.checkpoint = Some(CheckpointRef { run: name.into(), step });
        match prepare(runs, &mut spec) {
            Ok(found) => return Ok((spec, found)),
            Err(e) => why = e,
        }
    }
    Err(why)
}

/// The folders of the checkpoints the run in `work` wrote down, relative to its outputs: while it can be gone on from,
/// they stay file by file as they were recorded.
pub(crate) fn recorded(work: &Output) -> Vec<PathBuf> {
    read_record(work).map(|r| r.points.into_iter().map(|p| p.folder).collect()).unwrap_or_default()
}

fn read_record(run: &Output) -> std::io::Result<Record> {
    Ok(serde_json::from_slice(&run.bytes(Path::new(RECORD_FILE), TEXT_MAX)?)?)
}

/// Looks `r` up among the runs in `runs`.
pub fn find(runs: &Path, r: &CheckpointRef) -> Result<Found, JobError> {
    let (run, record) = open_run(runs, &r.run)?;
    let steps: Vec<String> = record.points.iter().map(|p| p.step.to_string()).collect();
    let point = record.points.into_iter().find(|p| p.step == r.step);
    let point = point.ok_or_else(|| refuse(format!("a execução {:?} não registrou o passo {} (registrados: {})", r.run, r.step, steps.join(", "))))?;
    Ok(Found { run: run.path().to_path_buf(), point, setup: record.setup })
}

/// The run `named`, which is over, and its record.
fn open_run(runs: &Path, named: &str) -> Result<(Output, Record), JobError> {
    let name = Path::new(named);
    let mut parts = name.components();
    if !matches!((parts.next(), parts.next()), (Some(Component::Normal(n)), None) if n == name.as_os_str()) {
        return Err(refuse(format!("{named:?} não é o nome de uma execução")));
    }
    // the person's folder for runs may be a link of theirs; inside it there are none
    let runs = runs.canonicalize().map_err(|e| JobError::Io(runs.to_path_buf(), e.to_string()))?;
    let run = Output::open(&runs).and_then(|o| o.dir(name)).map_err(|e| refuse(format!("a execução {named:?} não pode ser aberta: {e}")))?;
    if RunState::read(run.path()).is_some_and(|s| s.running()) {
        return Err(refuse(format!("a execução {named:?} ainda está treinando")));
    }
    let record = read_record(&run).map_err(|e| refuse(format!("a execução {named:?} não registrou os pontos dela: {e}")))?;
    Ok((run, record))
}

/// Before the person is asked: finds the checkpoint of `spec` among the runs in `runs`, checks it, and gives the job the
/// batch that run had, the only one that goes on. What the consent shows is what is returned ([`Found::describe`]), and
/// [`crate::consent::ConsentedJob::resuming`] takes it as it is: nothing is looked up again after the answer.
pub fn prepare(runs: &Path, spec: &mut JobSpec) -> Result<Found, JobError> {
    let found = find(runs, spec.checkpoint.as_ref().ok_or_else(|| refuse("o trabalho não diz qual"))?)?;
    found.check()?;
    spec.batch = found.batch();
    Ok(found)
}

impl Found {
    /// For the consent, in pt-BR.
    pub fn describe(&self) -> String {
        let run = self.run.file_name().unwrap_or_default().to_string_lossy();
        format!("Retoma a execução {run} do passo {}, com lote {}, o mesmo de antes.", self.point.step, self.batch())
    }

    pub fn step(&self) -> u64 {
        self.point.step
    }

    /// Whether this is the checkpoint `r` names.
    pub(crate) fn is(&self, r: &CheckpointRef) -> bool {
        self.run.file_name() == Some(r.run.as_ref()) && self.point.step == r.step
    }

    /// The batch it was trained with: a resumed run uses the same.
    pub fn batch(&self) -> u32 {
        self.setup.batch
    }

    pub fn same_training(&self, setup: &Setup) -> Result<(), JobError> {
        self.setup.difference(setup).map_or(Ok(()), |d| Err(refuse(d)))
    }

    fn open(&self) -> Result<Output, JobError> {
        let rel = Path::new(OUTPUT_DIR).join(&self.point.folder);
        Output::open(&self.run).and_then(|o| o.dir(&rel)).map_err(|e| refuse(format!("a pasta dele não pode ser aberta: {e}")))
    }

    /// It is, file by file, what the record says.
    pub fn check(&self) -> Result<(), JobError> {
        let dir = self.open()?;
        let now = names(&dir).map_err(|e| refuse(e.to_string()))?;
        if let Some(new) = now.iter().find(|f| !self.point.files.iter().any(|(k, _)| k == *f)) {
            return Err(refuse(format!("{} não fazia parte dele", new.display())));
        }
        let mut left = self.point.bytes;
        for (f, sha) in &self.point.files {
            if !now.contains(f) {
                return Err(refuse(format!("falta {}", f.display())));
            }
            if dir.sha256_within(f, &mut left, &|| true).map_err(|e| refuse(format!("{}: {e}", f.display())))? != *sha {
                return Err(refuse(format!("{} mudou depois de gravado", f.display())));
            }
        }
        Ok(())
    }

    /// Copies it into the outputs of a new run, only the files of the record and only with the bytes of the record.
    /// Returns the copy's folder.
    pub(crate) fn copy_to(&self, outputs: &Output) -> Result<PathBuf, JobError> {
        let from = self.open()?;
        let io = |e: std::io::Error| refuse(format!("não foi possível copiá-lo: {e}"));
        let name = self.point.folder.file_name().ok_or_else(|| refuse("sem nome de pasta"))?;
        let to = outputs.new_dir(Path::new(RESUMED_DIR)).and_then(|d| d.sub(Path::new(name))).map_err(io)?;
        let mut left = self.point.bytes;
        for (f, sha) in &self.point.files {
            if let Some(dir) = f.parent() {
                to.sub(dir).map_err(io)?;
            }
            if from.copy(f, &to, f, &mut left).map_err(io)? != *sha {
                return Err(refuse(format!("{} mudou depois de gravado", f.display())));
            }
        }
        Ok(to.path().to_path_buf())
    }
}

/// Disk a run may need at its fullest: the checkpoints it keeps, the one being written before the oldest goes, and the
/// model it saves at the end. `base` is the size of the base model's weights.
fn needed(spec: &JobSpec, base: u64) -> u64 {
    // the weights and the optimizer's two averages; QAT without LoRA trains in twice the precision of the file
    let full = base * 3 * if spec.qat.is_some() && spec.lora.is_none() { 2 } else { 1 };
    // a layer of n x m becomes r x (n + m), in twice the precision of the file: at most 4r/1024 of it, the layers being
    // 1024 wide or more; three times that, as above
    let one = spec.lora.as_ref().map_or(full, |l| full.min(base.saturating_mul(u64::from(l.r) * 12) / 1024));
    one * u64::from(CHECKPOINTS_KEPT + 1) + base
}

/// Bytes one checkpoint of this run may have: no more of it is read.
pub(crate) fn limit(spec: &JobSpec, base: u64) -> u64 {
    needed(spec, base).saturating_add(SMALL_FILES)
}

/// Refuses a run the disk has no room for, before it starts.
pub(crate) fn room(spec: &JobSpec, base: u64, outputs: &Output, margin: u64) -> Result<(), JobError> {
    let free = outputs.free_bytes().map_err(|e| JobError::Io(outputs.path().to_path_buf(), e.to_string()))?;
    let need = needed(spec, base).saturating_add(margin);
    if free < need {
        let gb = |b: u64| format!("{:.1} GB", b as f64 / 1e9);
        return Err(JobError::Bad("disco", format!("há {} livres e o treino pode precisar de {}", gb(free), gb(need))));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A run of ours with one checkpoint written down, `sft-a`, step 10, batch 4.
    fn runs() -> (tempfile::TempDir, PathBuf, PathBuf) {
        let d = tempfile::tempdir().unwrap();
        let work = d.path().join("sft-a");
        let ckpt = work.join("saidas/m/m-e1s10-1");
        Own::begin(&work).unwrap();
        std::fs::create_dir_all(ckpt.join("sub")).unwrap();
        for (f, t) in [("trainer_state.json", r#"{"global_step": 10}"#), ("optimizer.pt", "pickle"), ("sub/x", "x"), (WHOLE, "")] {
            std::fs::write(ckpt.join(f), t).unwrap();
        }
        let mut r = Recorder::new(&work, setup(), None, 1000).unwrap();
        r.scan(&|| true).unwrap();
        (d, work, ckpt)
    }

    fn setup() -> Setup {
        Setup { model: "m".into(), data: "d".into(), rewards: "r".into(), config: "c".into(), batch: 4 }
    }

    fn at(run: &str, step: u64) -> CheckpointRef {
        CheckpointRef { run: run.into(), step }
    }

    fn why<T: std::fmt::Debug>(r: Result<T, JobError>) -> String {
        match r.expect_err("deveria recusar") {
            JobError::Checkpoint(why) => why,
            e => panic!("{e}"),
        }
    }

    #[test]
    fn a_checkpoint_is_one_a_run_of_ours_finished_and_nothing_else() {
        let (d, work, ckpt) = runs();
        let found = find(d.path(), &at("sft-a", 10)).unwrap();
        found.check().unwrap();
        assert_eq!((found.point.files.len(), found.batch()), (4, 4));
        // never a path
        for run in ["", ".", "..", "../sft-a", "sft-a/", "/sft-a", "sft-a/saidas", "./sft-a", &work.display().to_string()] {
            assert!(why(find(d.path(), &at(run, 10))).contains("nome de uma execução"), "{run}");
        }
        assert!(why(find(d.path(), &at("sft-b", 10))).contains("não pode ser aberta"));
        std::os::unix::fs::symlink(&work, d.path().join("ligada")).unwrap();
        assert!(why(find(d.path(), &at("ligada", 10))).contains("atalho"));
        assert!(why(find(d.path(), &at("sft-a", 11))).contains("registrados: 10"));
        // half written: without the last file it is not written down
        let half = work.join("saidas/m/checkpoint-20");
        std::fs::create_dir(&half).unwrap();
        std::fs::write(half.join("trainer_state.json"), r#"{"global_step": 20}"#).unwrap();
        let mut r = Recorder::new(&work, setup(), None, 1000).unwrap();
        r.scan(&|| true).unwrap();
        assert!(why(find(d.path(), &at("sft-a", 20))).contains("registrados: 10"));
        // one with a link in it neither
        std::os::unix::fs::symlink("/etc/passwd", half.join("optimizer.pt")).unwrap();
        std::fs::write(half.join(WHOLE), "").unwrap();
        r.scan(&|| true).unwrap();
        assert!(why(find(d.path(), &at("sft-a", 20))).contains("registrados: 10"));
        // deleted by the trainer, it leaves the record
        std::fs::remove_dir_all(&ckpt).unwrap();
        r.scan(&|| true).unwrap();
        assert!(why(find(d.path(), &at("sft-a", 10))).contains("não registrou o passo 10"));
        // a folder with no record: not a run of ours
        std::fs::remove_file(work.join(RECORD_FILE)).unwrap();
        assert!(why(find(d.path(), &at("sft-a", 10))).contains("não registrou os pontos"));
    }

    #[test]
    fn a_run_still_training_is_not_resumed() {
        let (d, work, _) = runs();
        let me = std::process::id();
        let state = serde_json::json!({"name": "t", "kind": "sft", "epochs": 1.0, "train_path": "/x", "pid": me,
            "pid_start": crate::run::start_time(me).unwrap(), "started_ns": 1});
        std::fs::write(work.join(crate::run::STATE_FILE), state.to_string()).unwrap();
        assert!(why(find(d.path(), &at("sft-a", 10))).contains("ainda está treinando"));
    }

    #[test]
    fn a_changed_checkpoint_is_refused_with_the_reason_and_never_copied() {
        let (d, work, ckpt) = runs();
        let found = find(d.path(), &at("sft-a", 10)).unwrap();
        let new = d.path().join("nova");
        std::fs::create_dir(&new).unwrap();
        let outputs = Output::open(&new).unwrap();
        let copy = found.copy_to(&outputs).unwrap();
        assert_eq!(copy, new.join("retomada/m-e1s10-1"));
        assert_eq!(std::fs::read_to_string(copy.join("sub/x")).unwrap(), "x");

        std::fs::write(ckpt.join("optimizer.pt"), "pickl3").unwrap();
        assert_eq!(why(found.check()), "optimizer.pt mudou depois de gravado");
        // (each copy goes to a new run: nothing made is replaced)
        let other = |name: &str| {
            std::fs::create_dir(d.path().join(name)).unwrap();
            Output::open(&d.path().join(name)).unwrap()
        };
        assert_eq!(why(found.copy_to(&other("outra"))), "optimizer.pt mudou depois de gravado");
        // the record does not follow the change
        let mut r = Recorder { work: work.clone(), resumed: None, limit: 1000, record: serde_json::from_slice(&std::fs::read(work.join(RECORD_FILE)).unwrap()).unwrap() };
        r.scan(&|| true).unwrap();
        assert!(find(d.path(), &at("sft-a", 10)).unwrap().check().is_err());
        std::fs::remove_file(ckpt.join("optimizer.pt")).unwrap();
        assert_eq!(why(found.check()), "falta optimizer.pt");
        assert!(found.copy_to(&other("mais uma")).is_err());
        std::os::unix::fs::symlink("/etc/passwd", ckpt.join("optimizer.pt")).unwrap();
        assert!(why(found.check()).contains("não é um arquivo comum"));
        std::fs::remove_file(ckpt.join("optimizer.pt")).unwrap();
        std::fs::write(ckpt.join("optimizer.pt"), "pickle").unwrap();
        found.check().unwrap();
        std::fs::write(ckpt.join("a_mais.pt"), "x").unwrap();
        assert_eq!(why(found.check()), "a_mais.pt não fazia parte dele");
    }

    /// The outputs belong to the trainer: a folder there is read only up to what a checkpoint can be, and only while the
    /// run is watched.
    #[test]
    fn what_is_too_large_or_is_the_copy_is_not_written_down() {
        let (_d, work, ckpt) = runs();
        let steps = |resumed: Option<&str>, limit: u64, go_on: bool| {
            let mut r = Recorder::new(&work, setup(), resumed.map(PathBuf::from), limit).unwrap();
            r.scan(&|| go_on).unwrap();
            r.record.points.iter().map(|p| p.step).collect::<Vec<_>>()
        };
        // 19 bytes of state, 6 of the optimizer and 1 in `sub`
        assert_eq!(steps(None, 26, true), [10]);
        assert_eq!(steps(None, 25, true), [0u64; 0]);
        assert_eq!(steps(None, 26, false), [0u64; 0]);
        assert_eq!(steps(Some("m/m-e1s10-1"), 26, true), [0u64; 0]);
        for i in 0..FILES_MAX {
            std::fs::write(ckpt.join(format!("sub/{i}")), "").unwrap();
        }
        assert_eq!(steps(None, 26, true), [0u64; 0]);
    }

    #[test]
    fn a_file_is_read_up_to_what_is_left_and_while_it_may() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("a"), vec![0; 100]).unwrap();
        let dir = Output::open(d.path()).unwrap();
        let mut left = 150;
        dir.sha256_within(Path::new("a"), &mut left, &|| true).unwrap();
        assert_eq!(left, 50);
        assert!(dir.sha256_within(Path::new("a"), &mut left, &|| true).is_err());
        assert!(dir.copy(Path::new("a"), &dir, Path::new("b"), &mut left).is_err());
        let e = dir.sha256_within(Path::new("a"), &mut 100, &|| false).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::Interrupted);
    }

    #[test]
    fn only_the_same_training_goes_on() {
        let (d, ..) = runs();
        let found = find(d.path(), &at("sft-a", 10)).unwrap();
        found.same_training(&setup()).unwrap();
        let with = |f: &dyn Fn(&mut Setup)| {
            let mut s = setup();
            f(&mut s);
            why(found.same_training(&s))
        };
        assert!(with(&|s| s.model = "x".into()).contains("modelo base"));
        assert!(with(&|s| s.data = "x".into()).contains("dados"));
        assert!(with(&|s| s.rewards = "x".into()).contains("recompensa"));
        assert!(with(&|s| s.config = "x".into()).contains("configuração"));
        assert!(with(&|s| s.batch = 2).contains("lote 4"));
    }

    #[test]
    fn the_launcher_marks_with_the_same_name() {
        assert!(crate::isolated::LAUNCHER.contains(&format!("WHOLE = \"{WHOLE}\"")));
    }
}
