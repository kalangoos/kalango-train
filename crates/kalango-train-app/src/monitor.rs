//! Treino › Execução: a training run as its own files tell it (the state, the job file, the consent, the trainer's
//! log), the GPU as the driver reports it, and the two things the window does to a run it started: give the GPU back
//! (stop the trainer, keep its checkpoints) and cancel.
//!
//! Only the runner starts, stops and writes a run. What the window adds (that a run was paused, or which one another
//! continues) is in a file of its own outside the run's folder.

use std::collections::{BTreeMap, HashMap};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use train_runner::checkpoint;
use train_runner::files;
use train_runner::output;
use train_runner::run::{self, Outcome, Progress, Run, RunState, LOG};

use crate::cycle::Paths;

const JOB: &str = "trabalho.yaml";
const CONSENT: &str = "consentimento.json";
/// The end of the log that is read for its text (the curves come from all of it: [`logged`]).
const LOG_MAX: u64 = 4 * 1024 * 1024;
/// The lines of it that are shown.
const SHOWN_LINES: usize = 400;
/// What a stopped trainer has to finish before it is killed.
const GRACE: Duration = Duration::from_secs(15);

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// --------------------------------------------------------------------------------------- stopping a run of this window

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// The GPU is needed for something else: the run goes on later from its last checkpoint.
    Pause,
    Cancel,
}

/// The runs this window started and has not seen end, with what was asked of them (0: nothing).
static MINE: Mutex<Vec<(PathBuf, Arc<AtomicU8>)>> = Mutex::new(Vec::new());

/// Asks a run of this window to stop. `false`: it is not one (the terminal started it, or another window did).
pub fn ask(work: &Path, how: Stop) -> bool {
    let mine = locked(&MINE);
    let Some((_, asked)) = mine.iter().find(|(w, _)| w == work) else { return false };
    asked.store(if how == Stop::Pause { 1 } else { 2 }, Ordering::Relaxed);
    true
}

/// Whether any run of this window is under way.
pub fn training_here() -> bool {
    !locked(&MINE).is_empty()
}

/// The window closes: every run of it is stopped, and kept as cancelled by the person who closed it.
pub fn stop_mine() {
    for (_, asked) in locked(&MINE).iter() {
        asked.store(2, Ordering::Relaxed);
    }
}

/// Waits for a run, stopping it when the window is asked to ([`ask`]). Returns how it ended and what stopped it.
pub fn follow(mut started: Run) -> Result<(Outcome, Option<Stop>), String> {
    let work = started.work.clone();
    let asked = Arc::new(AtomicU8::new(0));
    locked(&MINE).push((work.clone(), asked.clone()));
    let wanted = || match asked.load(Ordering::Relaxed) {
        0 => None,
        1 => Some(Stop::Pause),
        _ => Some(Stop::Cancel),
    };
    let mut how = None;
    while !started.ended() {
        how = wanted();
        if how.is_some() {
            match started.cancel(GRACE) {
                Ok(()) => break,
                // it still trains, and is not said to have stopped: she may ask again
                Err(e) => {
                    eprintln!("{}: {e}", work.display());
                    how = None;
                    asked.store(0, Ordering::Relaxed);
                }
            }
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    let end = started.wait().map_err(|e| e.to_string());
    locked(&MINE).retain(|(w, _)| *w != work);
    // closing the window ends the trainer by itself: it may be over before it was seen here
    Ok((end?, how.or_else(wanted)))
}

// ---------------------------------------------------------------------------------------------- what the window notes

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WindowNote {
    /// "pausado" or "cancelado" by the person.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended: Option<String>,
    /// The training finished and its model could not be made (exported or kept): why.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unmade: Option<String>,
    /// The folder's name of the run this one continues, and the step it continues from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<(String, u64)>,
    /// The job as it was consented to (the batch asked for, not the fitted one): what "Train again" asks a new consent
    /// for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec: Option<train_runner::job::JobSpec>,
}

fn notes_path(data_dir: &Path) -> PathBuf {
    data_dir.join("treinos-janela.json")
}

pub fn notes(data_dir: &Path) -> HashMap<String, WindowNote> {
    files::text(&notes_path(data_dir), files::LARGE).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
}

pub fn note(data_dir: &Path, work: &Path, f: impl FnOnce(&mut WindowNote)) -> Result<(), String> {
    static WRITING: Mutex<()> = Mutex::new(());
    let _one = locked(&WRITING);
    let mut all = notes(data_dir);
    f(all.entry(dir_name(work)).or_default());
    crate::evals::write_private(&notes_path(data_dir), &serde_json::to_string_pretty(&all).unwrap_or_default())
}

pub fn dir_name(work: &Path) -> String {
    work.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

// ---------------------------------------------------------------------------------------------------------- one run

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// The trainer loads the model and the data: no step yet.
    Loading,
    Training,
    Paused,
    Cancelled,
    Failed,
    Done,
    /// No end was written and the trainer is gone (the window or the machine stopped).
    Lost,
}

/// The four curves of the design, each only when the trainer logged it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Curve {
    Loss,
    Rate,
    /// Accuracy of the preference on the validation part (DPO), or the loss there.
    Accuracy,
    ValidationLoss,
    GradNorm,
}

/// The values of a curve as the trainer wrote them, the ones that are not finite numbers too.
#[derive(Clone, Debug, Default)]
pub struct Points(pub Vec<f64>);

impl Deref for Points {
    type Target = [f64];
    fn deref(&self) -> &[f64] {
        &self.0
    }
}

/// The same bits: "not a number" is the same as itself, so an unchanged curve is not drawn again.
impl PartialEq for Points {
    fn eq(&self, o: &Points) -> bool {
        self.0.iter().map(|x| x.to_bits()).eq(o.0.iter().map(|x| x.to_bits()))
    }
}

/// What became of a finished training's result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Made {
    /// Not finished, or nothing to say.
    None,
    /// Being turned into a GGUF.
    Making,
    /// A model of the registry.
    InModels,
    /// Its model never got to the registry.
    Missing,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RunView {
    pub work: PathBuf,
    pub state: RunState,
    pub phase: Phase,
    pub progress: Option<Progress>,
    pub curves: Vec<(Curve, Points)>,
    pub result: Made,
    pub log: Vec<String>,
    pub yaml: String,
    pub base: String,
    pub lora: Option<u32>,
    pub batch: Option<u32>,
    /// The last checkpoint on disk, and its step.
    pub checkpoint: Option<(PathBuf, u64)>,
    /// The step the run can go on from: it stopped before its end, and wrote that point down.
    pub offer: Option<u64>,
    /// When the person consented to it.
    pub consent_ns: Option<i64>,
    /// The GPU ran out of memory.
    pub out_of_memory: bool,
    /// Started by this window, which can still stop it.
    pub mine: bool,
    pub note: WindowNote,
    /// The items of its dataset that were withdrawn since it started: it still reads them in its own copy.
    pub withdrawn: usize,
}

impl RunView {
    pub fn running(&self) -> bool {
        matches!(self.phase, Phase::Loading | Phase::Training)
    }
    /// The first loss that was not a finite number: from there on the training went wrong.
    pub fn diverged(&self) -> Option<f64> {
        self.curves.iter().filter(|(c, _)| matches!(c, Curve::Loss | Curve::ValidationLoss)).flat_map(|(_, v)| v.iter()).find(|v| !v.is_finite()).copied()
    }
    /// What it trains on: the export's name, or the run's folder.
    pub fn title(&self) -> String {
        let set = self.state.train_path.parent().map(dir_name).filter(|n| !n.is_empty());
        set.unwrap_or_else(|| dir_name(&self.work))
    }
}

/// The runs, newest first.
pub fn runs(p: &Paths) -> Vec<(PathBuf, RunState)> {
    let mut v: Vec<(PathBuf, RunState)> =
        std::fs::read_dir(&p.runs).into_iter().flatten().flatten().filter_map(|e| Some((e.path(), RunState::read(&e.path())?))).collect();
    v.sort_by_key(|(_, st)| std::cmp::Reverse(st.started_ns));
    v
}

/// The run to show: the one picked, else the newest still training, else the last one.
pub fn load(data_dir: &Path, p: &Paths, picked: Option<&Path>) -> Option<RunView> {
    let all = runs(p);
    let (work, state) = picked
        .and_then(|w| all.iter().find(|(d, _)| d == w))
        .or_else(|| all.iter().find(|(_, st)| st.running()))
        .or_else(|| all.first())?
        .clone();
    let log = run::log_tail(&work, LOG, LOG_MAX).unwrap_or_default();
    let yaml = files::text(&work.join(JOB), files::SMALL).unwrap_or_default();
    let note = notes(data_dir).remove(&dir_name(&work)).unwrap_or_default();
    let progress = run::progress(&log);
    let phase = match (state.running(), state.success, note.ended.as_deref()) {
        (true, ..) if progress.as_ref().is_some_and(|p| p.done > 0) => Phase::Training,
        (true, ..) => Phase::Loading,
        (_, _, Some("pausado")) => Phase::Paused,
        (_, _, Some(_)) => Phase::Cancelled,
        (_, Some(true), _) => Phase::Done,
        (_, Some(false), _) => Phase::Failed,
        (_, None, _) => Phase::Lost,
    };
    let newest = all.first().is_some_and(|(d, _)| *d == work);
    let result = match phase {
        Phase::Done if in_registry(p, &work) => Made::InModels,
        Phase::Done if newest && crate::queue::now().is_some() => Made::Making,
        Phase::Done => Made::Missing,
        _ => Made::None,
    };
    Some(RunView {
        phase,
        progress,
        result,
        curves: curves(&logged(&work.join(LOG))),
        log: lines(&log),
        base: base_of(&work),
        lora: yaml_value(&yaml, "r").and_then(|r| r.parse().ok()),
        batch: yaml_value(&yaml, "per_device_train_batch_size").and_then(|r| r.parse().ok()),
        yaml,
        offer: resumable(&work),
        checkpoint: run::last_checkpoint(&work),
        consent_ns: consent_ns(&work),
        out_of_memory: phase == Phase::Failed && ["CUDA out of memory", "OutOfMemoryError"].iter().any(|m| log.contains(m)),
        mine: is_mine(&work),
        withdrawn: if state.running() { withdrawn(data_dir, &state) } else { 0 },
        note,
        work,
        state,
    })
}

/// The items of the run's dataset whose turns turned out to have a secret after it started.
fn withdrawn(data_dir: &Path, st: &RunState) -> usize {
    let Some(version) = st.dataset.as_ref().and_then(|d| d["version_id"].as_i64()) else { return 0 };
    let store = train_export::frozen::open_store(data_dir).ok().flatten();
    store.and_then(|s| s.withheld_items(version).ok()).map_or(0, |v| v.iter().filter(|w| w.ts_ns > st.started_ns).count())
}

/// The step a run that is over can go on from ([`checkpoint::offer`]).
pub fn resumable(work: &Path) -> Option<u64> {
    let over = || RunState::read(work).is_some_and(|s| !s.running() && s.success != Some(true));
    // the pictures' runs have no record of their points
    if pretended() { over().then(|| run::last_checkpoint(work)).flatten().map(|c| c.1) } else { checkpoint::offer(work) }
}

/// The end of a run's log has a loss that is not a finite number.
pub fn went_wrong(work: &Path) -> bool {
    let end = steps(&run::log_tail(work, LOG, 256 * 1024).unwrap_or_default());
    end.iter().any(|s| ["loss", "eval_loss", "train_loss"].iter().any(|k| s.get(*k).is_some_and(|v| !v.is_finite())))
}

/// The registry has the model this run made.
fn in_registry(p: &Paths, work: &Path) -> bool {
    pretended() || crate::cycle::read_book(p).is_some_and(|b| b.entries.iter().any(|e| e.notes.get("treino").and_then(|t| t.as_str()).is_some_and(|t| Path::new(t) == work)))
}

/// When the person consented to a run.
pub fn consent_ns(work: &Path) -> Option<i64> {
    let v: serde_json::Value = serde_json::from_str(&files::text(&work.join(CONSENT), files::SMALL).ok()?).ok()?;
    v["ts_ns"].as_i64()
}

/// This window started the run (and it did not end): only then can it be stopped from here.
pub fn is_mine(work: &Path) -> bool {
    locked(&MINE).iter().any(|(w, _)| w == work) || pretended()
}

/// The base model's short name, from the run's job file.
pub fn base_of(work: &Path) -> String {
    let yaml = files::text(&work.join(JOB), files::SMALL).unwrap_or_default();
    yaml_value(&yaml, "model_name").map(|b| b.rsplit('/').next().unwrap_or(&b).to_owned()).unwrap_or_default()
}

/// Captures only: the run of the picture counts as this window's, which shows its buttons (they stop nothing).
fn pretended() -> bool {
    cfg!(feature = "test-geometry") && std::env::var_os("KALANGO_TRAIN_CAPTURA_MEU").is_some()
}

/// The value of a key of the job file the runner wrote (one scalar per line, `key: value`).
pub fn yaml_value(yaml: &str, key: &str) -> Option<String> {
    yaml.lines().find_map(|l| {
        // the runner writes `"key": value`
        let l = l.trim_start();
        let v = l.strip_prefix('"').unwrap_or(l).strip_prefix(key)?.trim_start_matches('"').strip_prefix(':')?.trim();
        (!v.is_empty()).then(|| v.trim_matches('"').to_owned())
    })
}

/// The job's type and adapter ("SFT", LoRA rank) of the run that made a model.
pub fn made_by(work: &Path) -> Option<(String, Option<u32>)> {
    let st = RunState::read(work)?;
    let yaml = files::text(&work.join(JOB), files::SMALL).unwrap_or_default();
    Some((st.kind.to_uppercase(), yaml_value(&yaml, "r").and_then(|r| r.parse().ok())))
}

/// Its training already counted on one size of the GGUF (QAT).
pub fn trained_for_a_size(work: &Path) -> bool {
    // a job that cannot be read is not one to make another size of
    files::text(&work.join(JOB), files::SMALL).map_or(true, |y| yaml_value(&y, "qat").is_some_and(|v| !matches!(v.as_str(), "null" | "false" | "none")) || y.lines().any(|l| l.trim() == "qat:"))
}

type Step = BTreeMap<String, f64>;

/// Every step of a log, however long it is: what was read of it once is kept, and only what came after is read again.
fn logged(path: &Path) -> Vec<Step> {
    use std::io::{Read, Seek, SeekFrom};
    use std::os::unix::fs::MetadataExt;
    type Kept = (u64, u64, Vec<Step>);
    static READ: Mutex<Option<HashMap<PathBuf, Kept>>> = Mutex::new(None);
    let mut kept = locked(&READ);
    let kept = kept.get_or_insert_default();
    let Ok(mut f) = output::split(path).and_then(|(dir, name)| dir.file(name, u64::MAX)) else { return Vec::new() };
    let Ok(m) = f.metadata() else { return Vec::new() };
    if kept.len() > 32 && !kept.contains_key(path) {
        kept.clear();
    }
    let (inode, at, done) = kept.entry(path.to_path_buf()).or_default();
    if *inode != m.ino() || m.len() < *at {
        (*inode, *at, *done) = (m.ino(), 0, Vec::new());
    }
    let mut buf = Vec::new();
    loop {
        buf.clear();
        // a piece at a time: the first look at a long log does not hold it whole
        if f.seek(SeekFrom::Start(*at)).and_then(|_| (&mut f).take(LOG_MAX).read_to_end(&mut buf)).is_err() {
            break;
        }
        // up to the last end of a line; the rest may still be being written
        let end = buf.iter().rposition(|b| matches!(b, b'\n' | b'\r')).map(|i| i + 1);
        let whole = end.or((buf.len() as u64 == LOG_MAX).then_some(buf.len())).unwrap_or(0);
        done.extend(steps(&String::from_utf8_lossy(&buf[..whole])));
        *at += whole as u64;
        if (buf.len() as u64) < LOG_MAX {
            buf.drain(..whole);
            break;
        }
    }
    let mut out = done.clone();
    out.extend(steps(&String::from_utf8_lossy(&buf)));
    out
}

/// The numbers the trainer logged, in order: each `{'loss': '0.72', 'grad_norm': …}` it printed (after a progress bar
/// on the same line, sometimes). `nan` and `inf` are kept: a training that went wrong has to show it.
fn steps(log: &str) -> Vec<Step> {
    log.split(['\n', '\r'])
        .filter_map(|l| {
            let at = l.find("{'")?;
            let body = &l[at + 1..at + l[at..].find('}')?];
            let m: Step = body
                .split(", ")
                .filter_map(|kv| {
                    let (k, v) = kv.split_once(':')?;
                    let v: f64 = v.trim().trim_matches('\'').parse().ok()?;
                    Some((k.trim().trim_matches('\'').to_owned(), v))
                })
                .collect();
            (!m.is_empty()).then_some(m)
        })
        .collect()
}

fn curves(steps: &[Step]) -> Vec<(Curve, Points)> {
    let of = |keys: &[&str]| Points(steps.iter().filter_map(|s| keys.iter().find_map(|k| s.get(*k)).copied()).collect());
    let accuracy = of(&["eval_rewards/accuracies"]);
    let middle = if accuracy.is_empty() { (Curve::ValidationLoss, of(&["eval_loss"])) } else { (Curve::Accuracy, accuracy) };
    [(Curve::Loss, of(&["loss"])), (Curve::Rate, of(&["learning_rate"])), middle, (Curve::GradNorm, of(&["grad_norm"]))]
        .into_iter()
        .filter(|(_, v)| !v.is_empty())
        .collect()
}

/// The log's last lines as a terminal would leave them: of a line redrawn by a progress bar, what it ended as.
fn lines(log: &str) -> Vec<String> {
    let all: Vec<&str> = log
        .split('\n')
        .filter_map(|l| l.trim_end_matches('\r').rsplit('\r').next())
        .map(str::trim_end)
        .filter(|l| !l.trim().is_empty())
        .collect();
    all[all.len().saturating_sub(SHOWN_LINES)..].iter().map(|l| l.chars().take(600).collect()).collect()
}

// ------------------------------------------------------------------------------------------------------------ the GPU

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Gpu {
    pub name: String,
    pub util: u32,
    pub used_mib: u64,
    pub total_mib: u64,
    pub temperature: Option<u32>,
}

/// `nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits`.
fn parse_gpu(csv: &str) -> Option<Gpu> {
    let f: Vec<&str> = csv.lines().next()?.split(',').map(str::trim).collect();
    let [name, util, used, total, temp] = f.as_slice() else { return None };
    Some(Gpu {
        name: name.trim_start_matches("NVIDIA ").trim_start_matches("GeForce ").to_owned(),
        util: util.parse().ok()?,
        used_mib: used.parse().ok()?,
        total_mib: total.parse().ok()?,
        temperature: temp.parse().ok(),
    })
}

/// The first GPU now (a process of the driver's tool: call it off the main loop).
pub fn gpu() -> Result<Gpu, String> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits", "--id=0"])
        .output()
        .map_err(|e| format!("nvidia-smi: {e}"))?;
    parse_gpu(&String::from_utf8_lossy(&out.stdout)).ok_or_else(|| "nvidia-smi: saída ilegível".into())
}

/// The memory of the trainer's process group, in bytes.
pub fn memory_of(pid: u32) -> u64 {
    let group = |stat: &str| -> Option<u32> { stat.get(stat.rfind(')')? + 1..)?.split_whitespace().nth(2)?.parse().ok() };
    std::fs::read_dir("/proc")
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().bytes().all(|b| b.is_ascii_digit()))
        .filter(|e| std::fs::read_to_string(e.path().join("stat")).ok().and_then(|s| group(&s)) == Some(pid))
        .filter_map(|e| {
            let status = std::fs::read_to_string(e.path().join("status")).ok()?;
            let kb = status.lines().find_map(|l| l.strip_prefix("VmRSS:"))?.trim().trim_end_matches("kB").trim().parse::<u64>().ok()?;
            Some(kb * 1024)
        })
        .sum()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// As if this window had started a run in `work`; what is asked of it can be read.
    pub(crate) fn pretend_mine(work: &Path) -> Arc<AtomicU8> {
        let asked = Arc::new(AtomicU8::new(0));
        locked(&MINE).push((work.to_path_buf(), asked.clone()));
        asked
    }
    pub(crate) fn forget_mine() {
        locked(&MINE).clear();
    }

    /// An item withdrawn while a run reads its copy is told on the run; what left before it started is not its.
    #[test]
    fn a_withdrawal_during_a_run_is_told_on_it() {
        let d = tempfile::tempdir().unwrap();
        let p = Paths { runs: d.path().join("treinos"), registry: d.path().join("r"), link: d.path().join("m") };
        let x = crate::compose::tests::exported(d.path());
        let version = x.card.as_ref().unwrap().version_id;
        let me = std::process::id();
        let st = RunState { pid: me, pid_start: run::start_time(me).unwrap(), started_ns: 50, dataset: Some(serde_json::json!({"version_id": version})), ..Default::default() };
        let w = p.runs.join("sft-x");
        std::fs::create_dir_all(&w).unwrap();
        std::fs::write(w.join(run::STATE_FILE), serde_json::to_string(&st).unwrap()).unwrap();
        let now = || load(d.path(), &p, None).unwrap().withdrawn;
        assert_eq!(now(), 0);
        let s = train_store::Store::open(d.path()).unwrap();
        s.conn().execute_batch("DROP TRIGGER withheld_items_ins;").unwrap();
        let put = |ts: i64| {
            s.conn()
                .execute_batch(&format!("INSERT INTO withheld_items(item_id,version_id,status,ts_ns,reason,row_hash) VALUES('x{ts}',{version},'approved',{ts},'secret',NULL);"))
                .unwrap()
        };
        put(40);
        assert_eq!(now(), 0);
        put(60);
        assert_eq!(now(), 1);
    }

    const SAMPLE: &str = "# kalango-train\nLoading weights: 100%|██| 286/286 [00:00<00:00]\n\
        \r  0%|          | 0/4 [00:00<?, ?it/s]\r 25%|██▌       | 1/4 [00:02<00:07,  2.44s/it]{'loss': '0.7214', 'grad_norm': '2.414', 'learning_rate': '4e-05', 'epoch': '0.25'}\n\
        {'eval_loss': '0.61', 'eval_runtime': '1.2', 'epoch': '0.5'}\n\
        {'loss': 'nan', 'grad_norm': '1.5', 'learning_rate': '8e-05', 'epoch': '0.5'}\n";

    #[test]
    fn the_curves_hold_only_what_the_trainer_logged() {
        let c = curves(&steps(SAMPLE));
        assert_eq!(
            c,
            vec![
                (Curve::Loss, Points(vec![0.7214, f64::NAN])),
                (Curve::Rate, Points(vec![4e-5, 8e-5])),
                (Curve::ValidationLoss, Points(vec![0.61])),
                (Curve::GradNorm, Points(vec![2.414, 1.5])),
            ],
            "a loss that is not a number is a point of the curve: the last good one does not hide it"
        );
        assert!(curves(&steps("carregando\n")).is_empty());
        let dpo = curves(&steps("{'eval_loss': 0.5, 'eval_rewards/accuracies': 0.71}\n"));
        assert_eq!(dpo, vec![(Curve::Accuracy, Points(vec![0.71]))]);
    }

    #[test]
    fn a_redrawn_line_shows_as_it_ended() {
        let l = lines(SAMPLE);
        assert_eq!(l.len(), 5);
        assert!(l[2].starts_with(" 25%") && l[2].contains("'loss'"), "{}", l[2]);
    }

    #[test]
    fn the_job_file_says_the_model_the_rank_and_the_batch() {
        let y = "model_name: \"LiquidAI/LFM3-1.7B\"\npeft_config:\n  lora_alpha: 16\n  r: 8\ntraining_config:\n  per_device_train_batch_size: 4\n";
        assert_eq!(yaml_value(y, "model_name").as_deref(), Some("LiquidAI/LFM3-1.7B"));
        assert_eq!(yaml_value(y, "r").as_deref(), Some("8"));
        assert_eq!(yaml_value(y, "per_device_train_batch_size").as_deref(), Some("4"));
        assert_eq!(yaml_value(y, "rewards"), None);
    }

    #[test]
    fn the_gpu_line_is_read_and_a_missing_temperature_is_not_invented() {
        let g = parse_gpu("NVIDIA GeForce RTX 3090, 92, 17800, 24576, 71\n").unwrap();
        assert_eq!((g.name.as_str(), g.util, g.used_mib, g.total_mib, g.temperature), ("RTX 3090", 92, 17_800, 24_576, Some(71)));
        assert_eq!(parse_gpu("RTX, 1, 2, 3, [N/A]").unwrap().temperature, None);
        assert!(parse_gpu("").is_none());
    }

    /// A log longer than what is read for its text still gives the whole curve, also while it grows and when it is
    /// started over; an infinite loss is a point too.
    #[test]
    fn a_long_log_keeps_the_start_of_its_curves() {
        use std::io::Write;
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join(LOG);
        let mut f = std::fs::File::create(&p).unwrap();
        let filler = format!("{}\n", "x".repeat(199)).repeat(5_000);
        for i in 0..10 {
            write!(f, "{{'loss': '{i}.5', 'epoch': '1'}}\n{filler}").unwrap();
        }
        assert!(f.metadata().unwrap().len() > 2 * LOG_MAX);
        let loss = |s: &[Step]| curves(s).into_iter().find(|(c, _)| *c == Curve::Loss).unwrap().1;
        assert_eq!(loss(&logged(&p)), Points((0..10).map(|i| f64::from(i) + 0.5).collect()));
        // half a line is read when it is whole, and no step twice
        write!(f, "{{'loss': 'in").unwrap();
        assert_eq!(loss(&logged(&p)).len(), 10);
        writeln!(f, "f'}}").unwrap();
        assert_eq!((loss(&logged(&p)).len(), loss(&logged(&p)).last().copied()), (11, Some(f64::INFINITY)));
        std::fs::write(&p, "{'loss': '9.0'}\n").unwrap();
        assert_eq!(loss(&logged(&p)), Points(vec![9.0]));
    }

    /// "Finished" promises a model only when there is one.
    #[test]
    fn a_finished_run_without_a_model_does_not_promise_one() {
        let d = tempfile::tempdir().unwrap();
        let p = Paths { runs: d.path().join("treinos"), registry: d.path().join("r"), link: d.path().join("m.gguf") };
        let w = p.runs.join("sft-x");
        std::fs::create_dir_all(&w).unwrap();
        let st = RunState { kind: "sft".into(), started_ns: 5, ended_ns: Some(9), success: Some(true), ..Default::default() };
        std::fs::write(w.join(run::STATE_FILE), serde_json::to_string(&st).unwrap()).unwrap();
        let what = || load(d.path(), &p, None).unwrap().result;
        assert_eq!(what(), Made::Missing);
        std::fs::write(&p.link, b"GGUF fabrica").unwrap();
        let c = d.path().join("c.gguf");
        std::fs::write(&c, b"GGUF um").unwrap();
        let mut reg = train_export::registry::Registry::open(&p.registry, &p.link).unwrap();
        reg.add_candidate(&c, "LiquidAI/LFM3-1.7B", serde_json::json!({"treino": w})).unwrap();
        assert_eq!(what(), Made::InModels);
    }

    /// A run folder as the runner leaves it, read back: paused by the person, with the checkpoint to go on from.
    #[test]
    fn a_paused_run_says_where_it_goes_on_from() {
        let d = tempfile::tempdir().unwrap();
        let p = Paths { runs: d.path().join("treinos"), registry: d.path().join("r"), link: d.path().join("m") };
        assert!(load(d.path(), &p, None).is_none());
        let w = p.runs.join("sft-x");
        for step in [10, 20] {
            let c = w.join(format!("saidas/m/checkpoint-{step}"));
            std::fs::create_dir_all(&c).unwrap();
            std::fs::write(c.join("adapter_config.json"), "{}").unwrap();
            std::fs::write(c.join("trainer_state.json"), format!("{{\"global_step\": {step}}}")).unwrap();
        }
        let st = RunState { kind: "sft".into(), started_ns: 5, ended_ns: Some(9), success: Some(false), ..Default::default() };
        std::fs::write(w.join(run::STATE_FILE), serde_json::to_string(&st).unwrap()).unwrap();
        std::fs::write(w.join(LOG), format!("{SAMPLE}torch.OutOfMemoryError: CUDA out of memory.\n")).unwrap();
        let v = load(d.path(), &p, None).unwrap();
        assert!(v.phase == Phase::Failed && v.out_of_memory && !v.mine && !v.running());
        assert!(v.diverged().is_some_and(f64::is_nan), "the warning");
        assert!(went_wrong(&w));
        assert_eq!(v.checkpoint.as_ref().map(|c| c.1), Some(20));
        note(d.path(), &w, |n| n.ended = Some("pausado".into())).unwrap();
        let v = load(d.path(), &p, None).unwrap();
        assert!(v.phase == Phase::Paused && !v.out_of_memory);
        assert!(!ask(&w, Stop::Pause), "a run this window did not start is not its to stop");
    }
}
