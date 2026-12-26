//! The window's queue of trainings: one at a time, in the order they were consented to, each waiting for the GPU to
//! have room and for a run started elsewhere to end. What waits is written down, so that closing the window loses
//! nothing, but never the consent: it is a person's act for one run, and is not used later without her. Opened again,
//! each job is checked again whole (`compose::review`: what was written down vouches for nothing) and asks again.
//!
//! One window has the queue: it holds the file's lock for as long as it lives, and another one says so instead of
//! writing over it.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use train_runner::consent::ConsentedJob;
use train_runner::gpu;
use train_runner::job::JobSpec;

use crate::cycle::{self, ExportRow, Paths};
use crate::i18n::{tr, trf};
use crate::{compose, evals, export, monitor};

/// A training the person consented to.
pub struct Order {
    pub job: ConsentedJob,
    pub export: ExportRow,
    /// The name of the model it makes (empty: the default one).
    pub name: String,
}

/// What the pages show of an order.
#[derive(Clone, Debug, PartialEq)]
pub struct Waiting {
    pub id: u64,
    pub export: String,
    pub kind: String,
    pub lora: Option<u32>,
    pub base: String,
    pub rows: usize,
    /// `None`: a closed window left it here, and it has to ask again.
    pub consent_ns: Option<i64>,
    /// Why it has not started.
    pub why: String,
}

/// A job as the file keeps it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Kept {
    spec: JobSpec,
    export: String,
    rows: usize,
    name: String,
}

impl Kept {
    fn of(o: &Order) -> Kept {
        Kept { spec: o.job.spec().clone(), export: o.export.name.clone(), rows: o.export.rows, name: o.name.clone() }
    }

    fn row(&self, id: u64, consent_ns: Option<i64>, why: &str) -> Waiting {
        let s = &self.spec;
        Waiting {
            id,
            export: crate::plain::shown(&self.export),
            kind: s.kind.training_type().to_owned(),
            lora: s.lora.as_ref().map(|l| l.r),
            base: crate::plain::shown(s.base_model.rsplit('/').next().unwrap_or(&s.base_model)),
            rows: self.rows,
            consent_ns,
            why: why.to_owned(),
        }
    }
}

#[derive(Default)]
struct Queue {
    /// Where it is written down.
    dir: PathBuf,
    /// The lock of the file: this window has the queue.
    owner: Option<std::fs::File>,
    /// Left by a window that closed: each waits for the person, not for the GPU.
    asking: Vec<(u64, Kept)>,
    last: u64,
    waiting: VecDeque<(Waiting, Order)>,
    /// What trains now (from its start to its model in the registry).
    now: Option<Waiting>,
    /// The messages of the trainings that ended, not shown yet.
    ended: Vec<Result<String, String>>,
    worker: bool,
}

static QUEUE: Mutex<Option<Queue>> = Mutex::new(None);

fn with<T>(f: impl FnOnce(&mut Queue) -> T) -> T {
    let mut q: MutexGuard<'_, Option<Queue>> = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    f(q.get_or_insert_with(Queue::default))
}

static TURN: Mutex<()> = Mutex::new(());
/// The window is closing: nothing more starts.
static CLOSING: AtomicBool = AtomicBool::new(false);

/// Held while someone looks whether the GPU is free and takes it, so two never find it free at once.
pub fn turn() -> MutexGuard<'static, ()> {
    TURN.lock().unwrap_or_else(|e| e.into_inner())
}

/// What uses the GPU now, as the reason why something else that needs it does not start: what [`gpu_taken`] says, or a
/// question to a model. The evaluations say it for themselves. Ask with the [`turn`] in hand.
pub fn gpu_user(p: &Paths) -> Option<String> {
    gpu_taken(p).or_else(|| cycle::answering().then(|| tr("A model is answering a question: wait for it.").into()))
}

/// A training (this window's, or one of the terminal) or an export.
pub fn gpu_taken(p: &Paths) -> Option<String> {
    if now().is_some() || monitor::training_here() || monitor::runs(p).iter().any(|(_, st)| st.running()) {
        return Some(tr("A training is using the GPU: wait for it, or cancel it.").into());
    }
    export::busy().then(|| tr("An export is running: wait for it, or cancel it.").into())
}

/// The window closes: what waits stays written down, and is not started by a place that becomes free now.
pub fn close() {
    let _turn = turn();
    CLOSING.store(true, Ordering::SeqCst);
}

fn file(dir: &Path) -> PathBuf {
    dir.join("fila.json")
}

impl Queue {
    /// Takes the file's lock, with what another window left in it. `false`: another window has it.
    fn own(&mut self, dir: &Path) -> Result<bool, String> {
        self.dir = dir.to_path_buf();
        if self.owner.is_some() {
            return Ok(true);
        }
        train_store::paths::ensure_private_dir(dir).map_err(|e| e.to_string())?;
        let path = dir.join(".fila.trava");
        let f = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if !train_runner::files::try_lock(&f).map_err(|e| format!("{}: {e}", path.display()))? {
            return Ok(false);
        }
        self.owner = Some(f);
        let left = read(dir);
        for k in left.as_ref().ok().into_iter().flatten() {
            self.last += 1;
            self.asking.push((self.last, k.clone()));
        }
        left.map(|_| true)
    }

    fn save(&self) {
        let all: Vec<Kept> = self.waiting.iter().map(|(_, o)| Kept::of(o)).chain(self.asking.iter().map(|(_, k)| k.clone())).collect();
        if let Err(e) = compose::write_json(&file(&self.dir), &all) {
            eprintln!("kalango-train-app: {e}");
        }
    }
}

/// Reads what a closed window left waiting, when the window opens.
pub fn restore(data_dir: &Path) -> Result<(), String> {
    match with(|q| q.own(data_dir)) {
        Ok(true) => Ok(()),
        Ok(false) => Err(elsewhere()),
        Err(e) => Err(e),
    }
}

fn elsewhere() -> String {
    tr("Another Kalango Train window has the queue of trainings: start and follow them there.").into()
}

/// What the file holds. One that cannot be read is kept under another name: the next thing written would be over it.
fn read(data_dir: &Path) -> Result<Vec<Kept>, String> {
    use train_runner::files;
    let path = file(data_dir);
    match files::text(&path, files::SMALL) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => Err(e.to_string()),
        Ok(t) => serde_json::from_str(&t).map_err(|e| e.to_string()),
    }
    .map_err(|e| {
        let aside = path.with_file_name(format!("fila-ilegivel-{}.json", train_core::time::now_ns()));
        let kept = if std::fs::rename(&path, &aside).is_ok() { aside } else { path };
        trf("The queue of the last window could not be read: {error}. It was kept in {file}.", &[("error", e), ("file", kept.display().to_string())])
    })
}

/// The job a closed window left with this number, and the name asked for its model.
pub fn asking(id: u64) -> Option<(JobSpec, String)> {
    with(|q| q.asking.iter().find(|(n, _)| *n == id).map(|(_, k)| (k.spec.clone(), k.name.clone())))
}

/// Puts a training at the end of the queue and starts the worker when none runs.
pub fn add(data_dir: &Path, o: Order) -> Result<u64, String> {
    let (id, start) = with(|q| {
        if !q.own(data_dir)? {
            return Err(elsewhere());
        }
        q.last += 1;
        let id = q.last;
        let w = Kept::of(&o).row(id, Some(o.job.record().ts_ns), tr("waiting for its turn"));
        q.waiting.push_back((w, o));
        q.save();
        Ok((id, !std::mem::replace(&mut q.worker, true)))
    })?;
    if start {
        let dir = data_dir.to_path_buf();
        std::thread::spawn(move || work(dir));
    }
    Ok(id)
}

/// The trainings that did not start yet, in order; the ones that have to ask again come last.
pub fn waiting() -> Vec<Waiting> {
    if let Some(w) = pretended() {
        return vec![w];
    }
    with(|q| q.waiting.iter().map(|(w, _)| w.clone()).chain(q.asking.iter().map(|(id, k)| k.row(*id, None, tr("needs your consent again")))).collect())
}

pub fn now() -> Option<Waiting> {
    with(|q| q.now.clone())
}

/// Takes a training that did not start out of the queue, with its consent.
pub fn remove(id: u64) -> bool {
    with(|q| {
        let before = q.waiting.len() + q.asking.len();
        q.waiting.retain(|(w, _)| w.id != id);
        q.asking.retain(|(n, _)| *n != id);
        let found = before != q.waiting.len() + q.asking.len();
        if found {
            q.save();
        }
        found
    })
}

/// The ends not told yet.
pub fn take_ended() -> Vec<Result<String, String>> {
    with(|q| std::mem::take(&mut q.ended))
}

/// Something trains or waits with a consent (which closing the window would lose).
pub fn busy() -> bool {
    with(|q| q.now.is_some() || !q.waiting.is_empty())
}

/// Why the first training of the queue waits, when what it waits for is the GPU (every language writes "GPU").
pub fn waits_for_gpu() -> Option<String> {
    waiting().first().map(|w| w.why.clone()).filter(|w| w.contains("GPU"))
}

/// Captures only: one training waiting for the GPU.
fn pretended() -> Option<Waiting> {
    if !cfg!(feature = "test-geometry") {
        return None;
    }
    let export = std::env::var("KALANGO_TRAIN_CAPTURA_FILA").ok()?;
    Some(Waiting { id: 1, export, kind: "dpo".into(), lora: Some(8), base: "LFM3-1.7B".into(), rows: 640, consent_ns: Some(train_core::time::now_ns()), why: tr("waiting for the GPU").into() })
}

/// Why the first of the queue cannot start now: another training, something of this window that uses the GPU, no room
/// on the GPU for the job as consented to (it is never made smaller here), or on the disk.
fn held(data_dir: &Path, p: &Paths, spec: &JobSpec, rows: usize) -> Option<String> {
    if monitor::runs(p).iter().any(|(_, st)| st.running()) {
        return Some(tr("another training is under way").into());
    }
    if busy_here() {
        return Some(tr("waiting for what this window is running on the GPU").into());
    }
    let room = gpu::query().ok().map(|g| compose::gpu_room(&g, compose::vram_cap(data_dir)));
    let disk = compose::base_bytes(&spec.base_model).map(|w| compose::disk_need_of(spec, w, rows)).zip(compose::disk_free(data_dir));
    short_of(spec, room, disk)
}

/// An evaluation, an export, a question to a model.
fn busy_here() -> bool {
    evals::live().is_some() || export::busy() || !cycle::under_way().is_empty()
}

/// What is missing for the job: `room` MiB of the GPU, and the disk it needs and has.
fn short_of(spec: &JobSpec, room: Option<u64>, disk: Option<(u64, u64)>) -> Option<String> {
    let Some(room) = room else { return Some(tr("waiting for the GPU").into()) };
    let need = gpu::estimate(spec).at(spec.batch);
    if need > room {
        return Some(trf("waiting for the GPU: it needs {need} and may use {room} now", &[("need", cycle::gigabytes(need << 20)), ("room", cycle::gigabytes(room << 20))]));
    }
    let (need, free) = disk.filter(|(need, free)| need > free)?;
    Some(trf("waiting for the disk: it needs {need} and {free} are free", &[("need", cycle::gigabytes(need)), ("free", cycle::gigabytes(free))]))
}

/// What a step of the queue gives, also when it panics: the queue goes on with the next one.
fn safely<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|_| Err(tr("The training stopped by a fault of this program; what it wrote is in its folder.").into()))
}

fn work(dir: PathBuf) {
    let p = Paths::for_data(&dir);
    loop {
        let first = with(|q| {
            if q.waiting.is_empty() {
                q.worker = false;
            }
            q.waiting.front().map(|(w, o)| (w.id, o.job.spec().clone(), o.export.rows))
        });
        let Some((id, spec, rows)) = first else { return };
        // looked at while it stays in the queue: the person can still take it out
        let turn = turn();
        if CLOSING.load(Ordering::SeqCst) {
            return;
        }
        if let Some(why) = safely(|| Ok(held(&dir, &p, &spec, rows))).unwrap_or_else(Some) {
            drop(turn);
            with(|q| {
                if let Some((w, _)) = q.waiting.iter_mut().find(|(w, _)| w.id == id) {
                    w.why = why;
                }
            });
            std::thread::sleep(Duration::from_secs(5));
            continue;
        }
        let taken = with(|q| {
            let at = q.waiting.iter().position(|(w, _)| w.id == id)?;
            let (w, o) = q.waiting.remove(at)?;
            q.now = Some(w);
            q.save();
            Some(o)
        });
        drop(turn);
        let Some(order) = taken else { continue };
        let end = safely(|| cycle::train(&dir, &p, order).and_then(|e| if e.went_wrong() { Err(e.message()) } else { Ok(e.message()) }));
        with(|q| {
            q.now = None;
            q.ended.push(end);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A closed window leaves its jobs, and none of them can train by itself: the file holds no consent.
    #[test]
    fn what_waits_is_written_down_without_its_consent() {
        use train_core::privacy::{ApprovalOrigin, PersonApproval};
        let d = tempfile::tempdir().unwrap();
        let train = d.path().join("train.jsonl");
        std::fs::write(&train, "{}\n").unwrap();
        let spec: JobSpec = serde_json::from_value(serde_json::json!({
            "name": "t", "kind": "sft", "base_model": "LiquidAI/LFM3-1.7B", "train_path": train, "val_path": null, "epochs": 1.0,
            "batch": 1, "grad_accum": 1, "learning_rate": 1e-5, "max_length": 512, "lora": null, "beta": null, "seed": 1, "qat": null
        }))
        .unwrap();
        let who = PersonApproval::for_tests("maria", 1, ApprovalOrigin::Ui).unwrap();
        let job = ConsentedJob::new_in(spec.clone(), who, "LFM Open License", &crate::compose::tests::fake_hub(d.path())).unwrap();
        let order = Order { job, export: ExportRow { name: "aulas-v1".into(), train, rows: 1, card: None }, name: "meu".into() };
        let mut q = Queue { dir: d.path().to_path_buf(), ..Default::default() };
        let w = Kept::of(&order).row(1, Some(1), "");
        q.waiting.push_back((w, order));
        q.save();
        let text = std::fs::read_to_string(file(d.path())).unwrap();
        for secret in ["maria", "LFM Open License", "ts_ns", "approver"] {
            assert!(!text.contains(secret), "{secret}");
        }
        q.dir = PathBuf::new();
        let left = read(d.path()).unwrap();
        assert_eq!((left[0].spec.clone(), left[0].name.as_str()), (spec, "meu"));
        assert_eq!(left[0].row(1, None, "").consent_ns, None);
        // a file that cannot be read is said and kept, not taken as an empty queue and written over
        std::fs::write(file(d.path()), "{").unwrap();
        assert!(read(d.path()).is_err());
        let kept: Vec<_> = std::fs::read_dir(d.path()).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().starts_with("fila-ilegivel-")).collect();
        assert_eq!(kept.len(), 1);
        assert_eq!(std::fs::read(kept[0].path()).unwrap(), b"{");
        assert!(!file(d.path()).exists());
    }

    /// Two windows, one queue: the second says so and writes nothing; when the first is gone it takes what was left.
    #[test]
    fn only_one_window_has_the_queue() {
        let d = tempfile::tempdir().unwrap();
        let kept = Kept {
            spec: serde_json::from_value(serde_json::json!({
                "name": "t", "kind": "sft", "base_model": "LiquidAI/LFM3-1.7B", "train_path": "/x", "val_path": null, "epochs": 1.0,
                "batch": 1, "grad_accum": 1, "learning_rate": 1e-5, "max_length": 512, "lora": null, "beta": null, "seed": 1, "qat": null
            }))
            .unwrap(),
            export: "aulas-v1".into(),
            rows: 1,
            name: String::new(),
        };
        let (mut first, mut second) = (Queue::default(), Queue::default());
        assert_eq!(first.own(d.path()), Ok(true));
        first.asking.push((1, kept.clone()));
        first.save();
        assert_eq!(second.own(d.path()), Ok(false));
        assert!(second.asking.is_empty());
        drop(first);
        assert_eq!(second.own(d.path()), Ok(true));
        assert_eq!(second.asking, vec![(1, kept)]);
    }

    /// The job waits for the memory and the disk it needs as it was consented to; it is never made smaller.
    #[test]
    fn a_job_waits_for_what_it_needs_whole() {
        let spec: JobSpec = serde_json::from_value(serde_json::json!({
            "name": "t", "kind": "sft", "base_model": "LiquidAI/LFM3-1.7B", "train_path": "/x", "val_path": null, "epochs": 1.0,
            "batch": 8, "grad_accum": 1, "learning_rate": 1e-5, "max_length": 512, "lora": {"r": 8, "alpha": 16, "dropout": 0.1, "target_modules": []}, "beta": null, "seed": 1, "qat": null
        }))
        .unwrap();
        let need = gpu::estimate(&spec).at(8);
        assert!(need > gpu::estimate(&spec).at(1));
        assert_eq!(short_of(&spec, Some(need), Some((10, 20))), None);
        assert!(short_of(&spec, Some(need - 1), None).unwrap().contains("GPU"), "one example would fit, the job does not");
        assert!(short_of(&spec, None, None).is_some());
        assert!(short_of(&spec, Some(need), Some((21, 20))).unwrap().contains("disk"));
    }

    /// Runs `test` in a process of its own: it uses what the whole window shares. `true`: this is that process.
    fn alone(test: &str) -> bool {
        const ALONE: &str = "KALANGO_TRAIN_TESTE_SO";
        if std::env::var(ALONE).as_deref() == Ok(test) {
            return true;
        }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([&format!("queue::tests::{test}"), "--exact", "--nocapture"])
            .env(ALONE, test)
            .output()
            .unwrap();
        let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success() && said.contains("1 passed"), "{said}");
        false
    }

    fn order(d: &Path) -> Order {
        use train_core::privacy::{ApprovalOrigin, PersonApproval};
        let x = compose::tests::exported(d);
        let who = PersonApproval::for_tests("maria", 1, ApprovalOrigin::Ui).unwrap();
        let job = ConsentedJob::new_in(compose::tests::job_of(&x), who, "LFM Open License", &compose::tests::fake_hub(d)).unwrap();
        Order { job, export: x, name: String::new() }
    }

    /// Whatever uses the GPU keeps the others out, each way round: an evaluation, an export, a question, a training of
    /// this window, of its queue or of the terminal.
    #[test]
    fn one_thing_uses_the_gpu_at_a_time() {
        if !alone("one_thing_uses_the_gpu_at_a_time") {
            return;
        }
        let d = tempfile::tempdir().unwrap();
        let p = Paths { runs: d.path().join("treinos"), registry: d.path().join("r"), link: d.path().join("m.gguf") };
        let job = evals::Job::Gate;
        let test = export::Order { id: "m".into(), what: export::What::Gguf, quant: "Q8_0".into(), folder: d.path().join("x"), test: true };
        let begins = || evals::begin(&p, job, "m").map(|_| ());
        let asks = || cycle::ask(&p, Path::new("/nao/existe.gguf"), "oi").unwrap_err();
        let exports = || export::run(d.path(), &p, &test).unwrap_err();
        let (training, evaluating) = ("A training is using", "Another evaluation is running");
        assert!(!busy_here() && cycle::under_way().is_empty());
        assert!(!asks().contains("wait for it") && !exports().contains("wait for it"), "nothing in the way");

        let o = order(d.path());
        let w = Kept::of(&o).row(1, Some(1), "");
        with(|q| q.now = Some(w));
        for said in [begins().unwrap_err(), asks(), exports()] {
            assert!(said.contains(training), "{said}");
        }
        assert_eq!(cycle::under_way(), ["a training"]);
        with(|q| q.now = None);

        let asked = monitor::tests::pretend_mine(Path::new("/x"));
        assert!(begins().unwrap_err().contains(training));
        monitor::stop_mine();
        assert_eq!(asked.load(Ordering::Relaxed), 2, "asked to stop, as cancelled");
        monitor::tests::forget_mine();

        let me = std::process::id();
        let st = train_runner::run::RunState { pid: me, pid_start: train_runner::run::start_time(me).unwrap(), started_ns: 1, ..Default::default() };
        std::fs::create_dir_all(p.runs.join("do-terminal")).unwrap();
        std::fs::write(p.runs.join("do-terminal/estado.json"), serde_json::to_string(&st).unwrap()).unwrap();
        assert!(begins().unwrap_err().contains(training) && asks().contains(training));
        std::fs::remove_dir_all(&p.runs).unwrap();

        let exporting = export::tests::pretend_busy();
        assert!(begins().unwrap_err().contains("An export is running") && asks().contains("An export is running"));
        assert!(busy_here());
        assert_eq!(cycle::under_way(), ["an export"]);
        drop(exporting);

        let question = cycle::Asking::begin();
        assert!(begins().unwrap_err().contains("answering a question") && exports().contains("answering a question"));
        assert!(busy_here());
        drop(question);

        begins().unwrap();
        for said in [begins().unwrap_err(), asks(), exports()] {
            assert!(said.contains(evaluating), "{said}");
        }
        assert!(busy_here());
        assert_eq!(held(d.path(), &p, o.job.spec(), 1).as_deref(), Some("waiting for what this window is running on the GPU"));
    }

    /// Closing the window: what waits does not start, the export and the evaluation are asked to stop, the runs are
    /// cancelled, and every process of this program is gone when it returns.
    #[test]
    fn closing_ends_everything_and_starts_nothing() {
        if !alone("closing_ends_everything_and_starts_nothing") {
            return;
        }
        let d = tempfile::tempdir().unwrap();
        // were the queue to go on, it would wait for this one and never train here
        let p = Paths::for_data(d.path());
        let me = std::process::id();
        let st = train_runner::run::RunState { pid: me, pid_start: train_runner::run::start_time(me).unwrap(), started_ns: 1, ..Default::default() };
        std::fs::create_dir_all(p.runs.join("outro")).unwrap();
        std::fs::write(p.runs.join("outro/estado.json"), serde_json::to_string(&st).unwrap()).unwrap();

        let null = std::process::Stdio::null;
        let mut child = train_runner::isolated::Isolated::spawn_alone("um teste", &["sleep".into(), "300".into()], [null(), null(), null()]).unwrap();
        let pid = child.pid();
        let asked = monitor::tests::pretend_mine(Path::new("/x"));
        let run = {
            let asked = asked.clone();
            std::thread::spawn(move || {
                // as the thread of a run: it puts things away when its process is gone
                let t = std::time::Instant::now();
                while t.elapsed() < Duration::from_secs(10) && (asked.load(Ordering::Relaxed) == 0 || child.try_wait().unwrap().is_none()) {
                    std::thread::sleep(Duration::from_millis(20));
                }
                monitor::tests::forget_mine();
                child
            })
        };
        let t = std::time::Instant::now();
        cycle::stop_everything(Duration::from_secs(5));
        assert!(t.elapsed() < Duration::from_secs(4), "nothing was left to wait for");
        assert_eq!(asked.load(Ordering::Relaxed), 2);
        let alive = std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|s| !s.contains(") Z "));
        assert!(!alive, "the process outlived the window");

        let (id, o) = (7, order(d.path()));
        let row = Kept::of(&o).row(id, Some(1), "as it was");
        with(|q| {
            q.own(d.path()).unwrap();
            q.waiting.push_back((row, o));
        });
        let dir = d.path().to_path_buf();
        let queue = std::thread::spawn(move || work(dir));
        std::thread::sleep(Duration::from_secs(1));
        assert!(queue.is_finished(), "the queue goes on after the window closed");
        assert_eq!((waiting()[0].why.as_str(), now()), ("as it was", None));
        drop(run.join().unwrap());
    }

    #[test]
    fn a_fault_in_a_training_ends_only_that_training() {
        assert_eq!(safely(|| Ok(1)), Ok(1));
        assert!(safely::<()>(|| panic!("invented")).unwrap_err().contains("fault"));
    }
}
