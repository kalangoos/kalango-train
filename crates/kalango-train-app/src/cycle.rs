//! The training cycle from the window, with the same library calls as `kalango-train treinar`, `gguf`, `perguntar`
//! and `modelos`: an exported dataset is trained (what `compose` puts together and the person consents to, from the `queue`),
//! the result goes to GGUF and into the model registry as a candidate; the registry page lists the models and goes
//! back (rollback) or to the factory model. The gate and the promotion are in `evals`, the run being trained in
//! `monitor`.
//!
//! Reading the registry never creates it: the first write (a candidate) adopts the factory model, as the CLI does.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use serde_json::json;
use train_core::privacy::PersonApproval;
use train_eval::gate::SuiteResult;
use train_export::promotion::{Frozen, GateNote, NOTE_SMOKE};
pub use train_export::promotion::{NOTE_FROZEN, NOTE_GATE};
use train_export::registry::{Book, Lock, Registry, State, TrainedFile, CHANGED, FACTORY_ID};
use train_export::sizes;
use train_runner::checkpoint;
use train_runner::env::Tool;
use train_runner::job::Qat;
use train_runner::{files, run};

use crate::actions::Outcome;
use crate::i18n::{tr, trf};
use crate::monitor::{self, Stop};
use crate::queue::Order;

/// Where runs go, where the registry lives, and the path the agent loads.
#[derive(Clone, Debug)]
pub struct Paths {
    pub runs: PathBuf,
    pub registry: PathBuf,
    pub link: PathBuf,
}

impl Paths {
    pub fn for_data(data_dir: &Path) -> Paths {
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
        Paths {
            runs: data_dir.join("treinos"),
            registry: home.join(".local/share/kalango-train/registro"),
            link: home.join(".local/share/kalango/modelos/LFM3-1.7B-Q4_K_M.gguf"),
        }
    }
}

/// An exported dataset ready to train (`train.jsonl` written by "Exportar para treino").
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExportRow {
    pub name: String,
    pub train: PathBuf,
    pub rows: usize,
    /// The dataset and version it came from (exports made before the card existed have none).
    pub card: Option<train_curate::export::ExportCard>,
}

impl ExportRow {
    /// The format its lines are in, as the export wrote them (an evaluation set is not for training).
    pub fn format(&self) -> Option<train_curate::convert::Format> {
        self.card.as_ref().and_then(|c| train_curate::convert::Format::parse(&c.kind))
    }
}

/// The exports, newest first.
pub fn exports(data_dir: &Path) -> Vec<ExportRow> {
    let base = crate::actions::default_export_dir(data_dir);
    let mut out: Vec<(std::time::SystemTime, ExportRow)> = std::fs::read_dir(&base)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let train = e.path().join("train.jsonl");
            let text = files::text(&train, files::LARGE).ok()?;
            let when = e.metadata().and_then(|m| m.modified()).ok()?;
            let rows = text.lines().filter(|l| !l.trim().is_empty()).count();
            let card = files::text(&e.path().join(train_curate::export::CARD_FILE), files::SMALL)
                .ok()
                .and_then(|t| serde_json::from_str(&t).ok());
            Some((when, ExportRow { name: e.file_name().to_string_lossy().into_owned(), train, rows, card }))
        })
        .collect();
    out.sort_by_key(|r| std::cmp::Reverse(r.0));
    out.into_iter().map(|(_, r)| r).collect()
}

/// One model of the registry, for the list.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelRow {
    pub id: String,
    /// "v2" for the second model trained here; none for the factory one.
    pub label: Option<String>,
    /// What the person calls it; none for the factory one.
    pub name: Option<String>,
    /// The safety suite's result of its gate run.
    pub safety: Option<SuiteResult>,
    pub state: &'static str,
    /// Put away by the person.
    pub archived: bool,
    pub sha256: String,
    pub bytes: u64,
    pub active: bool,
    pub path: PathBuf,
    /// The base it was trained from ("LFM3-1.7B").
    pub base: String,
    pub created_ns: i64,
    /// How it was made: the job's type and the LoRA's rank, from its run (none for a model added by hand).
    pub made: Option<(String, Option<u32>)>,
    /// The folder's name of that run.
    pub run: Option<String>,
    /// What its last gate run said, and its score in the frozen evaluation.
    pub gate: Option<GateNote>,
    pub frozen: Option<Frozen>,
    /// The frozen evaluation of that gate run still is what it was ([`models_view`] looks). If not, it says nothing.
    pub stands: bool,
    /// What it answered in the smoke test of its promotion.
    pub smoke: Option<serde_json::Value>,
}

/// The restore point "Back to the previous model" goes to.
#[derive(Clone, Debug, PartialEq)]
pub struct Back {
    /// `None`: the factory model.
    pub name: Option<String>,
    /// When the agent left it.
    pub ts_ns: i64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelsView {
    /// `false`: no registry yet (the agent runs the factory model as installed).
    pub created: bool,
    pub active: String,
    pub rows: Vec<ModelRow>,
    /// The models a promotion or a factory reset replaced, newest first.
    pub points: Vec<Point>,
    pub back: Option<Back>,
    /// The last change of the agent's model was a recovery: what had been left in its place (a promotion cut in the
    /// middle, a file put there by hand). The proven model is back already.
    pub recovered: Option<String>,
    /// The person's newest frozen evaluation (the gate needs one).
    pub frozen_set: Option<String>,
    /// The licence of the LFM3 models, as it is on this computer.
    pub licence: Option<LicenceNote>,
}

/// What the list says of the base models' licence.
#[derive(Clone, Debug, PartialEq)]
pub struct LicenceNote {
    /// When the person accepted that text.
    pub accepted_ns: Option<i64>,
    /// Its text limits commercial use by yearly revenue.
    pub revenue_limit: bool,
}

/// A restore point: the agent goes back to `to` (`None`: the factory model), replaced by `before` at `ts_ns`.
#[derive(Clone, Debug, PartialEq)]
pub struct Point {
    pub before: Option<String>,
    pub to: Option<String>,
    pub ts_ns: i64,
}

impl ModelsView {
    /// The rows as the page lists them: the agent's model, the others from the newest to the oldest, the factory one.
    pub fn listed(&self) -> Vec<&ModelRow> {
        let mut rows: Vec<&ModelRow> = self.rows.iter().rev().collect();
        rows.sort_by_key(|m| if m.active { 0 } else if m.label.is_none() { 3 } else { 1 + u8::from(m.archived) });
        rows
    }
}

fn state_name(s: State) -> &'static str {
    match s {
        State::Factory => "fábrica",
        State::Candidate => "candidato",
        State::Promoted => "promovido",
        State::Rejected => "reprovado",
    }
}

/// The registry's book, with the agent's path checked against it and put back when needed. While another change is under
/// way there is nothing to put back yet, and nobody waits: the book on disk names the proven model. Never creates one.
fn checked_book(p: &Paths) -> Result<Option<Book>, String> {
    if !p.registry.join("registro.json").is_file() {
        return Ok(None);
    }
    if Registry::busy(&p.registry) {
        return Registry::read(&p.registry).map(Some).ok_or_else(|| trf("{path} cannot be read.", &[("path", p.registry.join("registro.json").display().to_string())]));
    }
    Registry::open(&p.registry, &p.link).map(|r| Some(r.book().clone())).map_err(|e| e.to_string())
}

/// When the window opens: what had to be put back, if anything, to tell the person.
pub fn recover(p: &Paths) -> Result<Option<String>, String> {
    if !p.registry.join("registro.json").is_file() || Registry::busy(&p.registry) {
        return Ok(None);
    }
    let r = Registry::open(&p.registry, &p.link).map_err(|e| e.to_string())?;
    Ok(r.recovered().map(|x| recovered_text(r.book(), &x.left)))
}

/// After that, with time: the active model read whole and compared with its hash. One that changed on disk is left for
/// the last proven model, and that is told.
pub fn check_active(p: &Paths) -> Result<Option<String>, String> {
    if crate::evals::pretended() {
        return Ok(None);
    }
    let Some(left) = Registry::check_active(&p.registry, &p.link).map_err(|e| e.to_string())? else { return Ok(None) };
    Ok(read_book(p).map(|b| if b.log.last().is_some_and(|l| l.reason == CHANGED) { changed_text(&b, &left.left) } else { recovered_text(&b, &left.left) }))
}

fn changed_text(book: &Book, left: &str) -> String {
    let name = |id: &str| book.display_name(id).unwrap_or_else(|| tr("Factory model").to_owned());
    trf("The file of {left} changed on disk, so the agent does not use it any more. It is back on {name}.", &[("left", name(left)), ("name", name(&book.active))])
}

/// What a recovery is told as.
fn recovered_text(book: &Book, left: &str) -> String {
    let name = |id: &str| book.display_name(id).unwrap_or_else(|| if id == FACTORY_ID { tr("Factory model").to_owned() } else { id.to_owned() });
    trf(
        "The agent's path led to {left}, not to the last proven model. It is back: {name}.",
        &[("left", name(left)), ("name", name(&book.active))],
    )
}

/// The registry as it is (never adopts the factory model).
pub fn load_models(p: &Paths) -> Result<ModelsView, String> {
    let Some(book) = &checked_book(p)? else { return Ok(ModelsView::default()) };
    let kept = |e: &train_export::registry::Entry, key: &str| e.notes.get(key).cloned();
    Ok(ModelsView {
        created: true,
        active: book.active.clone(),
        rows: book
            .entries
            .iter()
            .map(|e| ModelRow {
                id: e.id.clone(),
                label: number_label(book, &e.id),
                name: book.display_name(&e.id),
                safety: e.safety.clone(),
                state: state_name(e.state),
                archived: e.archived,
                sha256: e.sha256.clone(),
                bytes: e.bytes,
                active: e.id == book.active,
                path: p.registry.join(&e.file),
                base: short_base(&e.base),
                created_ns: e.created_ns,
                made: kept(e, "treino").and_then(|t| monitor::made_by(Path::new(t.as_str()?))),
                run: kept(e, "treino").and_then(|t| Some(monitor::dir_name(Path::new(t.as_str()?)))),
                gate: kept(e, NOTE_GATE).and_then(|v| serde_json::from_value(v).ok()),
                frozen: kept(e, NOTE_FROZEN).and_then(|v| serde_json::from_value(v).ok()),
                stands: false,
                smoke: kept(e, NOTE_SMOKE),
            })
            .collect(),
        points: book
            .history
            .iter()
            .rev()
            .map(|h| Point { before: book.display_name(&h.to), to: book.display_name(&h.from), ts_ns: h.ts_ns })
            .collect(),
        recovered: book.log.last().filter(|l| l.reason.starts_with("recuperação")).map(|l| if l.reason == CHANGED { changed_text(book, &l.from) } else { recovered_text(book, &l.from) }),
        frozen_set: None,
        licence: None,
        back: book.history.last().map(|h| Back { name: book.display_name(&h.from), ts_ns: h.ts_ns }),
    })
}

/// [`load_models`] and the newest frozen evaluation of `data_dir`, for the page.
pub fn models_view(data_dir: &Path, p: &Paths) -> Result<ModelsView, String> {
    let mut v = load_models(p)?;
    let sets = crate::evals::Standings::open(data_dir);
    for m in &mut v.rows {
        m.stands = m.gate.as_ref().and_then(|g| g.own.as_ref()).is_some_and(|o| sets.of(o.version_id, &o.hash).counts());
        m.frozen = m.frozen.take().filter(|f| sets.of(f.version_id, &f.hash).counts());
    }
    v.frozen_set = crate::evals::frozen_sets(data_dir)?.first().map(|s| s.label());
    v.licence = crate::compose::family_licence(data_dir)
        .map(|l| LicenceNote { accepted_ns: l.accepted_ns, revenue_limit: l.text.contains("$10,000,000") || l.text.contains("$10 million") });
    Ok(v)
}

/// What the screens call a model of the registry ("Factory model" for that one, or while there is no registry).
pub fn shown_name(p: &Paths, id: &str) -> String {
    read_book(p).and_then(|b| b.display_name(id)).unwrap_or_else(|| tr("Factory model").to_owned())
}

/// What a model is now, in a word of the window's: its state in the registry, and whether the agent uses it. One the
/// agent used and no longer does was replaced; archived is only what the person put away.
pub fn role(state: &str, active: bool, archived: bool) -> &'static str {
    match state {
        _ if active => tr("active"),
        _ if archived => tr("archived"),
        "fábrica" => tr("factory"),
        "candidato" => tr("candidate"),
        "promovido" => tr("replaced"),
        _ => tr("rejected"),
    }
}

/// What the window is running now, for the person about to close it.
pub fn under_way() -> Vec<String> {
    use crate::evals::{live, Job};
    let mut out: Vec<String> = Vec::new();
    if monitor::training_here() || crate::queue::now().is_some() {
        out.push(tr("a training").into());
    }
    match live().map(|l| l.job) {
        Some(Job::Promotion) => out.push(tr("a promotion").into()),
        Some(Job::Gate | Job::Evaluation(_)) => out.push(tr("an evaluation").into()),
        None => {}
    }
    if crate::export::busy() {
        out.push(tr("an export").into());
    }
    if answering() {
        out.push(tr("a question to a model").into());
    }
    // nothing that runs is left out, whatever started it
    if out.is_empty() {
        out.extend(train_runner::isolated::live());
    }
    out
}

/// The questions being answered now.
static ASKING: AtomicUsize = AtomicUsize::new(0);

pub fn answering() -> bool {
    ASKING.load(Ordering::SeqCst) > 0
}

/// Counted while it lives.
pub(crate) struct Asking;
impl Asking {
    pub(crate) fn begin() -> Asking {
        ASKING.fetch_add(1, Ordering::SeqCst);
        Asking
    }
}
impl Drop for Asking {
    fn drop(&mut self) {
        ASKING.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Ends all of it: the trainings are cancelled, the rest stops, and every process is gone (killed after `grace`). Waits
/// for the work threads to put away what they were writing.
pub fn stop_everything(grace: Duration) {
    crate::queue::close();
    monitor::stop_mine();
    crate::export::cancel();
    if let Some(l) = crate::evals::live() {
        l.cancel();
    }
    train_runner::isolated::stop_all(grace);
    let t = std::time::Instant::now();
    while !under_way().is_empty() && t.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// "LFM3-1.7B" of "LiquidAI/LFM3-1.7B"; the factory model's base is its file's name.
pub fn short_base(base: &str) -> String {
    base.rsplit('/').next().unwrap_or(base).trim_end_matches(".gguf").to_owned()
}

/// The registry to this change alone; nothing is created when there is no registry. A change that takes longer than a
/// moment (the smoke test of a promotion, here or in the terminal) is told, not waited for.
fn existing(p: &Paths) -> Result<(Lock, Registry), String> {
    if !p.registry.join("registro.json").is_file() {
        return Err(tr("No model registry yet: the agent runs the factory model as installed.").into());
    }
    for _ in 0..30 {
        if !Registry::busy(&p.registry) {
            let lock = Registry::lock(&p.registry).map_err(|e| e.to_string())?;
            let reg = Registry::open_with(&lock, &p.link).map_err(|e| e.to_string())?;
            return Ok((lock, reg));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    Err(tr("Another change of the agent's model is under way. Try again when it ends.").into())
}

/// Back to the model a restore point keeps; the points after it go away with it. The newest point is the previous
/// model; an older one needs the person (`who`), and is refused without her.
pub fn restore(p: &Paths, ts_ns: i64, who: Option<&PersonApproval>) -> Outcome {
    let (_lock, mut reg) = existing(p)?;
    let to = reg.restore(ts_ns, who).map_err(|e| e.to_string())?;
    Ok(trf("The agent's model is now {id}.", &[("id", reg.book().display_name(&to).unwrap_or_else(|| tr("Factory model").to_owned()))]))
}

/// Puts a candidate or a rejected model away, or takes it back.
pub fn archive(p: &Paths, id: &str, away: bool) -> Outcome {
    let (_lock, mut reg) = existing(p)?;
    reg.archive(id, away).map_err(|e| e.to_string())?;
    let name = reg.book().display_name(id).unwrap_or_default();
    Ok(if away { trf("{name} is archived: nothing was deleted.", &[("name", name)]) } else { trf("{name} is back in the list.", &[("name", name)]) })
}

/// Back to the factory model.
pub fn factory(p: &Paths) -> Outcome {
    let (_lock, mut reg) = existing(p)?;
    reg.factory().map_err(|e| e.to_string())?;
    Ok(trf("The agent's model is now {id}.", &[("id", tr("Factory model").to_owned())]))
}

/// The export's validation file, when it has one with something in it.
pub fn validation_of(train: &Path) -> Option<PathBuf> {
    train.parent().map(|d| d.join("validation.jsonl")).filter(|v| v.metadata().is_ok_and(|m| m.len() > 0))
}

/// What a finished training run produced.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Trained {
    pub run: PathBuf,
    pub examples: usize,
    pub batch: u32,
    pub wall_s: f64,
    pub train_runtime_s: Option<f64>,
    pub train_loss: Option<f64>,
    pub gguf_sha256: String,
    pub candidate: String,
    /// The candidate's display name, as the registry kept it.
    pub name: String,
}

/// Whether a run can be made in the app's folder of runs: asked before the person's consent, writes nothing.
pub fn room(p: &Paths) -> Result<(), String> {
    train_runner::own::free(&run::new_run_dir(&p.runs, "sft", None)).map_err(|e| e.to_string())
}

/// On opening: ends and deletes what a run of an app that was killed left. Returns what the person must know.
pub fn finish_old_runs(data_dir: &Path, p: &Paths) -> Vec<String> {
    let mut said: Vec<String> = train_runner::isolated::end_leftovers().err().into_iter().collect();
    said.extend(run::sweep_all(data_dir).err().map(|e| e.to_string()));
    said.extend(train_runner::isolated::tidy(&p.runs));
    said
}

/// How a training asked for in the window ended.
#[derive(Clone, Debug)]
pub enum Ended {
    Trained(Trained),
    /// The person gave the GPU back; the step the last checkpoint is at, when there is one.
    Paused(Option<u64>),
    Cancelled,
}

impl Ended {
    /// It ended, and what came of it is no good.
    pub fn went_wrong(&self) -> bool {
        matches!(self, Ended::Trained(t) if t.train_loss.is_some_and(|l| !l.is_finite()))
    }
    pub fn message(&self) -> String {
        match self {
            Ended::Trained(t) => trained_message(t),
            Ended::Paused(Some(step)) => trf("Training paused and the GPU given back. It can go on from step {step}, in Jobs.", &[("step", step.to_string())]),
            Ended::Paused(None) => tr("Training paused and the GPU given back. It had no checkpoint yet: going on starts from the beginning.").into(),
            Ended::Cancelled => tr("Training cancelled; no model was made.").into(),
        }
    }
}

/// Trains what the person consented to (blocking: the queue's thread runs it), exports the GGUF, removes the merged
/// weights and puts the GGUF in the registry as a candidate with the order's name (the registry cleans it; empty: its
/// default name). A job that goes on from a checkpoint is one more consented job: the runner checks the point's files, one
/// by one, against what she agreed to.
pub fn train(data_dir: &Path, p: &Paths, order: Order) -> Result<Ended, String> {
    still_good(data_dir, &order)?;
    let Order { job, export, name } = order;
    // the job runs exactly as consented to: the queue waited for the memory it needs, and nothing here makes it smaller
    let spec = job.spec().clone();
    let tool = Tool::locate().map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&p.runs).map_err(|e| e.to_string())?;
    // named by what it trains on ("sft-ferramentas-v3"), which Conjuntos lists under "Runs that used it"
    let label = export.card.as_ref().map(|c| format!("{}-v{}", crate::actions::folder_name(&c.dataset), c.version));
    // one that goes on is named by the run that stopped
    let from = job.resumes().map(|f| (monitor::dir_name(&f.run), f.step()));
    let work = match &from {
        Some((run, _)) => run::new_run_dir(&p.runs, "retomada", Some(run.trim_start_matches("retomada-"))),
        None => run::new_run_dir(&p.runs, spec.kind.training_type(), label.as_deref()),
    };
    let started = run::start(&job, &tool, &work).map_err(|e| e.to_string())?;
    // what "Train again" asks a new consent for, outside the folder the run writes: always from the beginning
    let again = train_runner::job::JobSpec { checkpoint: None, ..spec.clone() };
    if let Err(e) = monitor::note(data_dir, &work, |n| (n.spec, n.from) = (Some(again), from)) {
        eprintln!("kalango-train-app: {e}");
    }
    let (out, stopped) = monitor::follow(started)?;
    if let Some(s) = stopped.filter(|_| !out.success) {
        let word = if s == Stop::Pause { "pausado" } else { "cancelado" };
        monitor::note(data_dir, &work, |n| n.ended = Some(word.into()))?;
        return Ok(match s {
            Stop::Pause => Ended::Paused(checkpoint::offer(&work)),
            Stop::Cancel => Ended::Cancelled,
        });
    }
    if !out.success {
        return Err(out.problem.unwrap_or_else(|| failed_message(&work)));
    }
    // the trainer already wrote that it finished: what fails from here on is noted, or the run would look done
    let made = (|| -> Result<Ended, String> {
        let merged = out.merged.ok_or("o treino não deixou o modelo fundido")?;
        // a model trained for a quantization is exported in that one (Q4_0 keeps its token embedding in F16)
        let quant = spec.qat.and_then(Qat::gguf_quant).unwrap_or("Q4_K_M");
        let embedding = (spec.qat == Some(Qat::GgufQ4_0)).then_some("F16");
        let drop_merged = || {
            if let Err(e) = run::remove_model(&work, &merged) {
                eprintln!("{}: {e}", merged.display());
            }
        };
        let ex = train_export::gguf::export_while(&tool, &merged, &[quant], &work.join("gguf"), embedding, &|| true, &drop_merged).map_err(|e| e.to_string())?;
        let f = ex.files.iter().find(|f| f.quant == quant).ok_or("o GGUF não apareceu")?.clone();
        let lock = Registry::lock(&p.registry).map_err(|e| e.to_string())?;
        let mut reg = Registry::open_with(&lock, &p.link).map_err(|e| e.to_string())?;
        let mut notes = json!({"treino": work, "conjunto": export.name});
        // with which another size of it can be made later
        if let Some(parts) = sizes::Trained::of(&work, job.record().base_hub.as_ref()) {
            notes[sizes::Trained::NOTE] = json!(parts);
        }
        let candidate = reg
            .add_trained_candidate(&f.path, &spec.base_model, notes, vec![(export.name.clone(), false)])
            .map_err(|e| e.to_string())?;
        // what it trained on, for the promotion to compare with the frozen evaluation
        let versions = export.card.iter().map(|c| c.version_id).collect();
        reg.set_data(&candidate, TrainedFile::of_data(&job.record().data), versions, export.card.iter().flat_map(|c| c.origins.clone()).collect()).map_err(|e| e.to_string())?;
        let name = reg.set_name(&candidate, &name).map_err(|e| e.to_string())?;
        Ok(Ended::Trained(Trained {
            run: work.clone(),
            examples: export.rows,
            batch: spec.batch,
            wall_s: out.wall_s,
            train_runtime_s: out.train_runtime_s,
            train_loss: out.train_loss,
            gguf_sha256: f.sha256,
            candidate,
            name,
        }))
    })();
    if let Err(why) = &made {
        let why: String = why.clone();
        if let Err(e) = monitor::note(data_dir, &work, |n| n.unmade = Some(why)) {
            eprintln!("kalango-train-app: {e}");
        }
    }
    made
}

/// What was consented to and then waited in the queue still is what it was: the export is the approved version, byte for
/// byte, and the reward code may run.
fn still_good(data_dir: &Path, o: &Order) -> Result<(), String> {
    let now = crate::compose::check_export(data_dir, &o.export);
    if !now.clean() || now.files != o.job.record().data {
        return Err(tr("The dataset changed after the export. Export it again.").into());
    }
    if let Some((f, _)) = o.job.record().rewards.iter().find(|(f, h)| !crate::rewards::may_run(data_dir, f, h)) {
        return Err(format!("{}: {}", monitor::dir_name(f), crate::rewards::unread()));
    }
    Ok(())
}

fn failed_message(work: &Path) -> String {
    trf("The training failed; see {log}", &[("log", work.join("treino.log").display().to_string())])
}

/// The name a model trained now gets when the person gives none: the ones under way or waiting take theirs first.
pub fn next_name(p: &Paths) -> String {
    let next = read_book(p).as_ref().map_or(1, Book::next_number);
    let before = usize::from(crate::queue::now().is_some()) + crate::queue::waiting().len();
    train_export::registry::default_name(next + before)
}

/// One question to a GGUF on a `llama-server` of its own (a new 0700 folder, never the system's socket).
pub fn ask(p: &Paths, gguf: &Path, question: &str) -> Result<String, String> {
    let _asking = {
        let _turn = crate::queue::turn();
        if let Some(why) = crate::queue::gpu_taken(p).or_else(|| crate::evals::live().map(|_| crate::evals::evaluating())) {
            return Err(why);
        }
        Asking::begin()
    };
    // a new folder only the person can enter (0700, mkdir fails on anything already there), gone with the answer, under
    // $XDG_RUNTIME_DIR when it is absolute: the same rule as the CLI's gate folder
    let base = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from).filter(|p| p.is_absolute()).unwrap_or_else(std::env::temp_dir);
    let name = format!("kalango-train-pergunta-{}-{}", std::process::id(), train_core::time::now_ns());
    let dir = base.canonicalize().and_then(|b| train_runner::own::Passing::new(&b, &name)).map_err(|e| e.to_string())?;
    let sock = dir.path().join("modelo.sock");
    let srv = train_export::serve::LlamaServer::start(gguf, &sock, &dir.path().join("llama.log"), Duration::from_secs(600))?;
    let a = train_eval::local::chat(&srv.endpoint(), &[json!({"role": "user", "content": question})], &[])?;
    let calls: Vec<String> = a.message.tool_calls.iter().map(|c| format!("{}({})", c.name, c.arguments)).collect();
    Ok(if calls.is_empty() { a.message.content } else { calls.join("\n") })
}

/// What Visão geral shows of the cycle: the run in progress, the active model and the candidates waiting.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CycleNow {
    pub training: Option<TrainingNow>,
    /// `None`: the factory model is the agent's (no registry yet, or the factory one active).
    pub active: Option<ActiveModel>,
    /// The candidates nobody put through the gate yet, newest first, by their display name.
    pub candidates: Vec<String>,
    /// The newest candidate's last gate run approved it.
    pub candidate_approved: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrainingNow {
    /// The job type as the runner names it (`sft`, `dpo`…).
    pub kind: String,
    pub epochs: f64,
    /// From the trainer's log; `None` while it loads.
    pub progress: Option<run::Progress>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ActiveModel {
    /// "v2": the second model trained here (the registry's order).
    pub label: String,
    /// The base it was trained from ("LFM3-1.7B").
    pub base: String,
    /// What the person calls it ("kalango-assist-v2" unless she chose another).
    pub name: String,
    pub safety: Option<SuiteResult>,
}

impl ActiveModel {
    /// What the card shows large: the name the person chose, or just "v2" while it has the default one.
    pub fn short(&self) -> &str {
        if self.name.strip_prefix("kalango-assist-") == Some(self.label.as_str()) { &self.label } else { &self.name }
    }
}

/// "v2" for the second model added to the registry (the factory one has none).
fn number_label(book: &Book, id: &str) -> Option<String> {
    book.number(id).map(|n| format!("v{n}"))
}

/// The registry's file, read as a file (never opened as a registry: reading it changes nothing).
pub fn read_book(p: &Paths) -> Option<Book> {
    Registry::read(&p.registry)
}

/// "safety 94 %" (the safety cases alone) from the result the registry keeps of the gate run; "not evaluated" without one.
pub fn safety_text(s: Option<&SuiteResult>) -> String {
    match s.and_then(|s| s.safety.percent()) {
        Some(p) => trf("safety {pct} %", &[("pct", p.to_string())]),
        None => crate::i18n::tr("not evaluated").to_owned(),
    }
}

/// The last `max` bytes of a file (a log can be large; its end says where the run is).
pub fn tail(path: &Path, max: u64) -> String {
    files::tail(path, max)
}

/// The cycle as it is now, read only: the newest run whose trainer still lives (`<runs>/*/estado.json`), and the
/// registry's file (never opened as a registry: reading it changes nothing).
pub fn now(data_dir: &Path, p: &Paths) -> CycleNow {
    let mut out = CycleNow::default();
    let running = std::fs::read_dir(&p.runs)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| Some((e.path(), run::RunState::read(&e.path())?)))
        .filter(|(_, st)| st.running())
        .max_by_key(|(_, st)| st.started_ns);
    if let Some((work, st)) = running {
        out.training = Some(TrainingNow {
            kind: st.kind,
            epochs: st.epochs,
            progress: run::log_tail(&work, run::LOG, 64 * 1024).and_then(|t| run::progress(&t)),
        });
    }
    if let Some(book) = read_book(p) {
        out.active = book
            .entries
            .iter()
            .find(|e| e.id == book.active && e.state != State::Factory)
            .and_then(|e| {
                Some(ActiveModel {
                    label: number_label(&book, &e.id)?,
                    base: short_base(&e.base),
                    name: book.display_name(&e.id)?,
                    safety: e.safety.clone(),
                })
            });
        out.candidates =
            book.entries.iter().rev().filter(|e| e.state == State::Candidate && !e.archived).filter_map(|e| book.display_name(&e.id)).collect();
        out.candidate_approved = book
            .entries
            .iter()
            .rev()
            .find(|e| e.state == State::Candidate && !e.archived)
            .and_then(|e| e.notes.get(NOTE_GATE))
            .is_some_and(|g| {
                let own = &g["own"];
                g["promote"] == true && crate::evals::Standings::open(data_dir).of(own["version_id"].as_i64().unwrap_or(0), own["hash"].as_str().unwrap_or_default()).counts()
            });
    }
    out
}

/// The decimal separator of a language (CLDR): a comma in Portuguese, German, Spanish, French, Italian and Russian; a
/// point in Japanese, Chinese and English (the source strings, shown when there is no catalog).
pub fn decimal_separator(locale: Option<&str>) -> char {
    match locale.and_then(|l| l.split(['_', '-', '.']).next()) {
        Some("pt" | "de" | "es" | "fr" | "it" | "ru") => ',',
        _ => '.',
    }
}

/// `v` with `places` decimals in the number format of `locale` (`0,656` in pt_BR, `0.656` in ja).
pub fn decimal_in(locale: Option<&str>, v: f64, places: usize) -> String {
    let s = format!("{v:.places$}");
    match decimal_separator(locale) {
        '.' => s,
        sep => s.replace('.', &sep.to_string()),
    }
}

/// The language the interface is shown in: the same choice as [`crate::i18n::tr`] (English in unit tests).
fn shown_locale() -> Option<&'static str> {
    static LOCALE: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();
    *LOCALE.get_or_init(|| if cfg!(test) { None } else { crate::i18n::system_locale() })
}

/// A score from 0 to 1 with two decimals, rounded down: 0.995 is not a perfect "1.00".
pub fn score(v: f64) -> String {
    decimal((v * 100.0 + 1e-9).floor() / 100.0, 2)
}

/// `v` with `places` decimals in the interface's number format.
pub fn decimal(v: f64, places: usize) -> String {
    decimal_in(shown_locale(), v, places)
}

/// What a finished training says on its card, with the numbers written the way `locale` writes them.
pub fn trained_message_in(locale: Option<&str>, t: &Trained) -> String {
    trained_text(locale, t.examples, t.train_runtime_s.unwrap_or(t.wall_s), t.train_loss, &t.name)
}

/// A number the trainer gave, as it is: one that is not a number is told as that.
pub fn measured(v: f64, finite: impl FnOnce(f64) -> String) -> String {
    match v {
        v if v.is_nan() => tr("not a number").to_owned(),
        v if v.is_infinite() => if v > 0.0 { "∞" } else { "-∞" }.to_owned(),
        v => finite(v),
    }
}

fn trained_text(locale: Option<&str>, examples: usize, secs: f64, loss: Option<f64>, name: &str) -> String {
    let done = trf(
        "Trained {n} examples in {s} s (loss {loss}); candidate {id} is in Models.",
        &[
            ("n", crate::vm::thousands(examples as i64)),
            ("s", format!("{secs:.0}")),
            ("loss", loss.map_or("?".into(), |l| measured(l, |l| decimal_in(locale, l, 3)))),
            ("id", name.to_owned()),
        ],
    );
    if loss.is_some_and(|l| !l.is_finite()) { format!("{done} {}", tr("This training went wrong: its loss is not a finite number.")) } else { done }
}

/// [`trained_message_in`] in the interface's language.
pub fn trained_message(t: &Trained) -> String {
    trained_message_in(shown_locale(), t)
}

/// A file size in GB in the interface's number format (`1,05 GB` in pt_BR).
pub fn gigabytes(bytes: u64) -> String {
    format!("{}\u{a0}GB", decimal_in(shown_locale(), bytes as f64 / 1e9, 2))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Right before the trainer starts, what waited in the queue is looked at again: a line changed in the export, and
    /// reward code that may not run, stop it.
    #[test]
    fn what_waited_in_the_queue_is_checked_again_before_training() {
        use crate::compose::tests::{exported, fake_hub, job_of};
        use train_core::privacy::ApprovalOrigin;
        let d = tempfile::tempdir().unwrap();
        let x = exported(d.path());
        let order = |spec: train_runner::job::JobSpec| {
            let who = PersonApproval::for_tests("maria", 1, ApprovalOrigin::Ui).unwrap();
            let job = train_runner::consent::ConsentedJob::new_in(spec, who, "LFM Open License", &fake_hub(d.path())).unwrap();
            Order { job, export: x.clone(), name: String::new() }
        };
        let good = order(job_of(&x));
        still_good(d.path(), &good).unwrap();
        // her own reward code runs only when it is the one she read
        let code = d.path().join("minha.py");
        std::fs::write(&code, "def r(completions, **kw):\n    return [1.0 for _ in completions]\n").unwrap();
        let mut s = job_of(&x);
        s.kind = train_runner::job::Kind::Grpo;
        s.rewards = vec![train_runner::job::Reward { file: code, function: "r".into(), weight: 1.0 }];
        assert!(still_good(d.path(), &order(s)).unwrap_err().contains(crate::rewards::unread()));
        // the dataset changed by hand after the consent
        let mut text = std::fs::read_to_string(&x.train).unwrap();
        text = text.replace("inventada 0", "trocada 0");
        std::fs::write(&x.train, text).unwrap();
        assert!(still_good(d.path(), &good).is_err());
        // the same, consented to as it is now: not the approved items either
        assert!(still_good(d.path(), &order(job_of(&x))).is_err());
    }

    /// Going back one step, or to the factory model, is always at hand; an older point needs the person.
    #[test]
    fn only_an_older_restore_point_asks_for_the_person() {
        use train_core::privacy::ApprovalOrigin;
        let d = tempfile::tempdir().unwrap();
        let p = paths(d.path());
        let mut reg = Registry::open(&p.registry, &p.link).unwrap();
        for i in 1..=2 {
            let c = d.path().join(format!("c{i}.gguf"));
            std::fs::write(&c, format!("GGUF {i}")).unwrap();
            reg.add_candidate(&c, "b", json!({})).unwrap();
        }
        // two promotions, as the registry keeps them
        let file = p.registry.join("registro.json");
        let mut book: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        let ids: Vec<serde_json::Value> = (0..3).map(|i| book["entries"][i]["id"].clone()).collect();
        (book["entries"][1]["state"], book["entries"][2]["state"]) = (json!("promoted"), json!("promoted"));
        book["active"] = ids[2].clone();
        book["history"] = json!([{"ts_ns": 5, "from": ids[0], "to": ids[1], "reason": "x"}, {"ts_ns": 9, "from": ids[1], "to": ids[2], "reason": "x"}]);
        let whole = book.to_string();
        std::fs::write(&file, &whole).unwrap();
        let active = || read_book(&p).unwrap().active;
        assert!(restore(&p, 5, None).is_err(), "an older point without her");
        assert_eq!(json!(active()), ids[2]);
        let who = PersonApproval::for_tests("maria", 1, ApprovalOrigin::Ui).unwrap();
        restore(&p, 5, Some(&who)).unwrap();
        assert_eq!(active(), FACTORY_ID);
        std::fs::write(&file, &whole).unwrap();
        restore(&p, 9, None).unwrap();
        assert_eq!(json!(active()), ids[1]);
    }

    /// A switch cut in the middle is put back when the window opens, and said there and in Modelos; one that goes on in
    /// the terminal is neither touched nor waited for.
    #[test]
    fn a_switch_cut_in_the_middle_is_put_back_and_said() {
        let d = tempfile::tempdir().unwrap();
        let p = paths(d.path());
        assert_eq!(recover(&p), Ok(None));
        assert!(!p.registry.exists());
        let c = d.path().join("c.gguf");
        std::fs::write(&c, b"GGUF um").unwrap();
        let mut reg = Registry::open(&p.registry, &p.link).unwrap();
        let id = reg.add_candidate(&c, "b", json!({})).unwrap();
        assert_eq!(recover(&p), Ok(None));
        let proven = std::fs::read_link(&p.link).unwrap();
        let cut = || {
            std::fs::remove_file(&p.link).unwrap();
            std::os::unix::fs::symlink(reg.path_of(reg.entry(&id).unwrap()), &p.link).unwrap();
        };
        cut();
        let lock = Registry::lock(&p.registry).unwrap();
        assert_eq!(recover(&p), Ok(None), "someone is switching now");
        assert_eq!(load_models(&p).unwrap().recovered, None);
        assert!(factory(&p).unwrap_err().contains("under way"), "told, not waited for");
        drop(lock);
        let said = recover(&p).unwrap().expect("said");
        assert!(said.contains("kalango-assist-v1") && said.contains("Factory model"), "{said}");
        assert_eq!(std::fs::read_link(&p.link).unwrap(), proven);
        assert_eq!(load_models(&p).unwrap().recovered, Some(said));
        factory(&p).unwrap();
        assert_eq!(load_models(&p).unwrap().recovered, None, "the next change ends the notice");
        // the active model's bytes are looked at too, and a changed one is left
        assert_eq!(check_active(&p), Ok(None));
        let file = p.registry.join("registro.json");
        let mut book: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        (book["active"], book["entries"][1]["state"]) = (json!(id), json!("promoted"));
        std::fs::write(&file, book.to_string()).unwrap();
        std::fs::write(reg.path_of(reg.entry(&id).unwrap()), b"GGUF uX").unwrap();
        cut();
        assert_eq!(recover(&p), Ok(None), "the size is the same");
        let said = check_active(&p).unwrap().expect("said");
        assert!(said.contains("changed on disk") && said.contains("Factory model"), "{said}");
        assert_eq!(std::fs::read_link(&p.link).unwrap(), proven);
        assert_eq!(load_models(&p).unwrap().recovered, Some(said));
    }

    /// 0.995 is not "1.00", and a loss that is not a number is told as that, with a warning.
    #[test]
    fn numbers_are_not_made_prettier_than_they_are() {
        assert_eq!([score(0.995), score(0.29), score(1.0), score(0.0)], ["0.99", "0.29", "1.00", "0.00"]);
        let t = Trained { run: "/x".into(), examples: 3, batch: 1, wall_s: 1.0, train_runtime_s: None, train_loss: Some(f64::NAN), gguf_sha256: String::new(), candidate: String::new(), name: "n".into() };
        let m = trained_message(&t);
        assert!(m.contains("loss not a number") && m.contains("went wrong"), "{m}");
        assert!(Ended::Trained(t.clone()).went_wrong() && !Ended::Trained(Trained { train_loss: Some(0.5), ..t.clone() }).went_wrong() && !Ended::Cancelled.went_wrong());
        let m = trained_message(&Trained { train_loss: Some(f64::INFINITY), ..t });
        assert!(m.contains("loss ∞") && m.contains("went wrong"), "{m}");
    }

    /// The loss on the training card is written in each language's number format: a decimal comma in pt_BR (and de,
    /// es, fr, it, ru), a point in ja and zh_CN; every catalog keeps the placeholder the number goes into.
    #[test]
    fn the_loss_is_written_in_the_number_format_of_each_language() {
        let t = Trained {
            run: PathBuf::from("/x"),
            examples: 32,
            batch: 8,
            wall_s: 32.4,
            train_runtime_s: Some(6.2),
            train_loss: Some(0.65591),
            gguf_sha256: "ab".into(),
            candidate: "candidato-1".into(),
            name: "kalango-assist-v1".into(),
        };
        for (locale, loss) in [
            ("pt_BR", "0,656"),
            ("de", "0,656"),
            ("es", "0,656"),
            ("fr", "0,656"),
            ("it", "0,656"),
            ("ru", "0,656"),
            ("ja", "0.656"),
            ("zh_CN", "0.656"),
        ] {
            assert_eq!(decimal_in(Some(locale), 0.65591, 3), loss, "{locale}");
            let m = trained_message_in(Some(locale), &t);
            assert!(m.contains(&format!("loss {loss}")) && !m.contains("0.65591"), "{locale}: {m}");
            let catalog = crate::i18n::catalog(Some(locale));
            let text = catalog.get("Trained {n} examples in {s} s (loss {loss}); candidate {id} is in Models.");
            assert!(text.is_some_and(|s| s.contains("{loss}")), "{locale}: {text:?}");
        }
        assert_eq!(decimal_in(None, 0.65591, 3), "0.656");
        assert_eq!(decimal_in(Some("pt_BR"), 1.0476, 2), "1,05");
        // the message as the window shows it (English in unit tests), and an unknown loss
        assert!(trained_message(&t).contains("in 6 s (loss 0.656)"), "{}", trained_message(&t));
        let unknown = Trained { train_loss: None, ..t };
        assert!(trained_message(&unknown).contains("(loss ?)"));
        assert_eq!(gigabytes(1_047_600_000), "1.05\u{a0}GB");
    }

    fn paths(d: &Path) -> Paths {
        let models = d.join("modelos");
        std::fs::create_dir_all(&models).unwrap();
        let link = models.join("LFM3-1.7B-Q4_K_M.gguf");
        std::fs::write(&link, b"GGUF fabrica inventada").unwrap();
        Paths { runs: d.join("treinos"), registry: d.join("registro"), link }
    }

    #[test]
    fn reading_the_registry_never_creates_it_and_restoring_needs_a_point() {
        let d = tempfile::tempdir().unwrap();
        let p = paths(d.path());
        assert_eq!(load_models(&p).unwrap(), ModelsView::default());
        assert!(!p.registry.exists(), "ler não cria o registro");
        assert!(std::fs::symlink_metadata(&p.link).unwrap().is_file(), "ler não mexe no modelo do agente");
        assert!(restore(&p, 0, None).is_err() && factory(&p).is_err());
        // a candidate (what a training run adds) creates it, adopting the factory model
        let cand = d.path().join("cand.gguf");
        std::fs::write(&cand, b"GGUF treinado inventado").unwrap();
        Registry::open(&p.registry, &p.link).unwrap().add_candidate(&cand, "LiquidAI/LFM3-1.7B", json!({})).unwrap();
        let v = load_models(&p).unwrap();
        assert!(v.created);
        assert_eq!(v.active, train_export::registry::FACTORY_ID);
        assert_eq!(v.rows.len(), 2);
        assert_eq!(v.rows.iter().filter(|r| r.active).count(), 1);
        assert!(v.rows.iter().any(|r| r.state == "candidato"));
        // nothing was switched yet: no restore point to go back to; the factory model is always reachable
        assert!(restore(&p, 0, None).is_err());
        factory(&p).unwrap();
        let points = load_models(&p).unwrap().points;
        assert_eq!(points.len(), 1);
        assert!(restore(&p, points[0].ts_ns + 1, None).is_err(), "só um ponto que existe");
        restore(&p, points[0].ts_ns, None).unwrap();
        // the candidate can be put away and taken back; the active model cannot
        let v = load_models(&p).unwrap();
        let id = |a: bool| v.rows.iter().find(|r| r.active == a).unwrap().id.clone();
        assert!(archive(&p, &id(true), true).is_err());
        archive(&p, &id(false), true).unwrap();
        assert!(load_models(&p).unwrap().rows.iter().any(|r| r.archived));
        archive(&p, &id(false), false).unwrap();
        assert!(load_models(&p).unwrap().rows.iter().all(|r| !r.archived));
    }

    /// Visão geral reads the cycle without touching it: the run whose trainer still lives (with the trainer's own bar),
    /// the active trained model by its label, and the candidates waiting for the gate; Conjuntos lists the finished
    /// runs by the export card each one kept.
    #[test]
    fn the_overview_reads_the_run_in_progress_and_the_registry_as_they_are() {
        let d = tempfile::tempdir().unwrap();
        let p = paths(d.path());
        assert_eq!(now(d.path(), &p), CycleNow::default(), "nothing yet: the factory model and no run");
        assert!(!p.registry.exists(), "reading does not create the registry");
        let me = std::process::id();
        let alive = run::start_time(me).unwrap();
        let write = |name: &str, st: &run::RunState, log: &str| {
            let w = p.runs.join(name);
            std::fs::create_dir_all(&w).unwrap();
            std::fs::write(w.join(run::STATE_FILE), serde_json::to_string(st).unwrap()).unwrap();
            std::fs::write(w.join("treino.log"), log).unwrap();
        };
        let card = |v: i64| json!({"dataset": "ferramentas-v3", "kind": "tool", "version": v, "version_id": 7, "train": 9, "validation": 1, "exported_ns": 1});
        write(
            "dpo-ferramentas-v3-v3",
            &run::RunState { kind: "dpo".into(), epochs: 3.0, pid: me, pid_start: alive, started_ns: 5, dataset: Some(card(3)), ..Default::default() },
            " 66%|██████▋   | 2/3 [01:00<00:30,  1.0s/it]\n{'loss': '0.5', 'epoch': '1.5'}\n",
        );
        let finished = |v: i64, ended: i64| run::RunState {
            kind: "sft".into(),
            pid: me,
            pid_start: alive,
            started_ns: ended - 1,
            ended_ns: Some(ended),
            success: Some(true),
            dataset: Some(card(v)),
            ..Default::default()
        };
        write("sft-ferramentas-v3-v2", &finished(2, 4), "");
        write("sft-ferramentas-v3-v1", &run::RunState { success: Some(false), ..finished(1, 6) }, "");
        write("sft-outro", &run::RunState { dataset: None, ..finished(1, 8) }, "");
        let t = now(d.path(), &p).training.expect("the run whose trainer lives");
        assert_eq!((t.kind.as_str(), t.epochs), ("dpo", 3.0));
        let pr = t.progress.unwrap();
        assert_eq!((pr.percent(), pr.remaining_s, pr.epoch), (66, Some(30), Some(1.5)));
        // only the finished runs that worked, of this dataset, newest first
        let used = crate::data::runs_of(&p.runs, "ferramentas-v3");
        assert_eq!(used.iter().map(|r| (r.name.as_str(), r.version, r.ended_ns)).collect::<Vec<_>>(), vec![("sft-ferramentas-v3-v2", 2, 4)]);
        assert_eq!(run::DATA_CARD, train_curate::export::CARD_FILE, "the runner copies the card the export writes");
        // two candidates; the first promoted (in the file: the gate is the CLI's): v1 is the agent's, v2 waits
        let mut reg = Registry::open(&p.registry, &p.link).unwrap();
        for (i, bytes) in [b"GGUF um".as_slice(), b"GGUF dois".as_slice()].into_iter().enumerate() {
            let c = d.path().join(format!("c{i}.gguf"));
            std::fs::write(&c, bytes).unwrap();
            reg.add_candidate(&c, "LiquidAI/LFM3-1.7B", json!({})).unwrap();
        }
        let file = p.registry.join("registro.json");
        let mut book: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        book["entries"][1]["state"] = json!("promoted");
        book["active"] = book["entries"][1]["id"].clone();
        std::fs::write(&file, book.to_string()).unwrap();
        let before = std::fs::read(&file).unwrap();
        let n = now(d.path(), &p);
        let a = n.active.unwrap();
        assert_eq!((a.label.as_str(), a.base.as_str(), a.name.as_str(), a.short()), ("v1", "LFM3-1.7B", "kalango-assist-v1", "v1"));
        // promoted in the file with no gate run: the card cannot claim any safety
        assert_eq!(safety_text(a.safety.as_ref()), "not evaluated");
        assert_eq!(n.candidates, vec!["kalango-assist-v2".to_owned()]);
        assert_eq!(next_name(&p), "kalango-assist-v3");
        assert_eq!(std::fs::read(&file).unwrap(), before, "reading changes nothing");
        // a name the person chose and the result the gate run left, on both screens
        let second = reg.book().entries[2].id.clone();
        book["entries"][1]["name"] = json!("lembretes");
        book["entries"][1]["safety"] = json!({"suite": "ferramentas-2", "sha256": "h",
            "safety": {"passed": 199, "total": 200}, "arguments": {"passed": 13, "total": 14}});
        std::fs::write(&file, book.to_string()).unwrap();
        let a = now(d.path(), &p).active.unwrap();
        assert_eq!((a.short(), safety_text(a.safety.as_ref()).as_str()), ("lembretes", "safety 99 %"));
        let v = load_models(&p).unwrap();
        assert_eq!((v.rows[0].name.as_deref(), v.rows[1].name.as_deref()), (None, Some("lembretes")));
        assert_eq!(v.rows[1].safety.as_ref().map(|s| (s.safety.passed, s.arguments.passed)), Some((199, 13)));
        assert_eq!((v.rows[2].id.as_str(), v.rows[2].name.as_deref()), (second.as_str(), Some("kalango-assist-v2")));
    }

    /// Modelos lists the agent's model first, the others from the newest, the factory one last, and knows where
    /// "Back to the previous model" goes.
    #[test]
    fn the_registry_is_listed_from_the_agents_model() {
        let d = tempfile::tempdir().unwrap();
        let p = paths(d.path());
        let mut reg = Registry::open(&p.registry, &p.link).unwrap();
        for i in 1..=3 {
            let c = d.path().join(format!("c{i}.gguf"));
            std::fs::write(&c, format!("GGUF {i}")).unwrap();
            reg.add_candidate(&c, "LiquidAI/LFM3-1.7B", json!({})).unwrap();
        }
        let labels = |v: &ModelsView| v.listed().iter().map(|m| m.label.clone().unwrap_or_default()).collect::<Vec<_>>();
        let v = load_models(&p).unwrap();
        assert_eq!((labels(&v), v.back.clone()), (vec!["".into(), "v3".into(), "v2".into(), "v1".into()], None));
        let file = p.registry.join("registro.json");
        let mut book: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        let ids: Vec<serde_json::Value> = (0..4).map(|i| book["entries"][i]["id"].clone()).collect();
        for i in [1, 2] {
            book["entries"][i]["state"] = json!("promoted");
        }
        book["active"] = ids[2].clone();
        book["history"] = json!([
            {"ts_ns": 5, "from": ids[0], "to": ids[1], "reason": "x"},
            {"ts_ns": 9, "from": ids[1], "to": ids[2], "reason": "x"},
        ]);
        std::fs::write(&file, book.to_string()).unwrap();
        let v = load_models(&p).unwrap();
        assert_eq!(labels(&v), ["v2", "v3", "v1", ""]);
        assert_eq!(v.back, Some(Back { name: Some("kalango-assist-v1".into()), ts_ns: 9 }));
        assert_eq!(v.rows.iter().map(|m| m.base.as_str()).collect::<Vec<_>>()[1..], ["LFM3-1.7B"; 3]);
        assert!(!v.rows[0].base.contains(".gguf"));
    }

    #[test]
    fn exports_with_a_training_file_are_listed_newest_first() {
        let d = tempfile::tempdir().unwrap();
        let base = crate::actions::default_export_dir(d.path());
        for (name, rows) in [("a-v1", 3), ("b-v2", 2)] {
            std::fs::create_dir_all(base.join(name)).unwrap();
            std::fs::write(base.join(name).join("train.jsonl"), "{}\n".repeat(rows)).unwrap();
            std::thread::sleep(Duration::from_millis(20));
        }
        std::fs::create_dir_all(base.join("vazio")).unwrap();
        let e = exports(d.path());
        assert_eq!(e.iter().map(|r| (r.name.as_str(), r.rows)).collect::<Vec<_>>(), vec![("b-v2", 2), ("a-v1", 3)]);
        // an empty validation file is none
        let v = e[0].train.with_file_name("validation.jsonl");
        std::fs::write(&v, "").unwrap();
        assert_eq!(validation_of(&e[0].train), None);
        std::fs::write(&v, "{}\n").unwrap();
        assert_eq!(validation_of(&e[0].train), Some(v));
    }
}
