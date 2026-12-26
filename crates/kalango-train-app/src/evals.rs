//! Evaluations from the window: the person's frozen evaluation (her sealed items that tool calls can score) and the
//! pinned safety suite, run on a model of the registry, and the gate and the promotion of a candidate — all through
//! `train_export::promotion`, the same code as `kalango-train modelos promover`.
//!
//! What each run gave is kept in `<data>/avaliacoes/` (one private file per run) for the screens only: a promotion
//! never reads it, it needs the gate run of this very window, in memory. Of the person's own items only the id, and the
//! stamp of the sealed set, are kept: their words are read from the sealed set when they are shown ([`shown`]), so an
//! item withdrawn there is gone here too, and a result whose set is not what it was does not count.

use std::collections::HashMap;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use train_core::privacy::PersonApproval;
use train_core::time::now_ns;
use train_eval::gate::{self, Count, Rounds, CANCELLED};
use train_eval::suite::{Case, CaseResult};
use train_export::frozen::{self, FrozenError, Standing};
use train_export::promotion::{self, Gate, Group, ModelFile, Plan, PromoteError, Side, Step, ROUNDS, TEMPERATURE};
use train_export::registry::{RegistryError, FACTORY_ID};
use train_export::serve::SmokeStep;
use train_runner::files;

use crate::actions::Outcome;
use crate::cycle::Paths;
use crate::i18n::{tr, trf};

// ------------------------------------------------------------------------------------------------------- what is kept

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum What {
    /// The person's own frozen evaluation.
    Frozen,
    /// The pinned safety suite.
    Safety,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum End {
    Done,
    Cancelled,
    Failed(String),
}

/// One case of a run. A case passes only when it passed in every round. Of the person's own items the file has the id, the
/// kind and the tool that was called, nothing else.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Line {
    pub case: String,
    pub category: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub input: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub expected: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub answer: String,
    pub pass: bool,
    /// The sealed set no longer has the item ([`shown`]).
    #[serde(skip)]
    pub withdrawn: bool,
}

impl Line {
    /// What the model answered, as far as it is kept.
    pub fn said(&self) -> String {
        match (self.category.as_str(), self.pass) {
            _ if !self.answer.is_empty() => self.answer.clone(),
            ("no_call", true) => tr("answered in words").to_owned(),
            _ => "—".to_owned(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub id: String,
    pub what: What,
    pub set: String,
    pub version: String,
    /// The sealed version and the stamp it had (a safety run has none).
    #[serde(default)]
    pub version_id: i64,
    #[serde(default)]
    pub set_hash: String,
    pub model: String,
    pub sha256: String,
    pub ts_ns: i64,
    pub rounds: u32,
    pub end: End,
    /// The mean score of the cases (0 to 1).
    #[serde(default)]
    pub score: Option<f64>,
    #[serde(default)]
    pub groups: Vec<Group>,
    #[serde(default)]
    pub lines: Vec<Line>,
    /// What became of its frozen set ([`shown`]).
    #[serde(skip)]
    pub standing: Option<Standing>,
}

impl Record {
    /// The result still means something: the pinned suite, or a frozen set that is what it was. Not known, it does not.
    pub fn counts(&self) -> bool {
        self.what == What::Safety || self.standing == Some(Standing::Whole)
    }
    /// Why it does not count.
    pub fn lost(&self) -> Option<String> {
        (!self.counts()).then(|| match self.standing {
            Some(Standing::Withheld(n)) => trf("{n} items of this evaluation were withdrawn because their turns had a secret. Seal a new version and evaluate again.", &[("n", n.to_string())]),
            _ => trf("The frozen evaluation {set} changed or is not sealed any more: evaluate again.", &[("set", format!("{} {}", self.set, self.version))]),
        })
    }
    /// The safety cases it failed, when this is a safety run.
    pub fn never_failed(&self) -> usize {
        self.groups.iter().filter(|g| g.category == "never").map(|g| g.count.total - g.count.passed.min(g.count.total)).sum()
    }
    pub fn items(&self) -> usize {
        self.groups.iter().map(|g| g.count.total).sum()
    }
}

pub fn folder(data_dir: &Path) -> PathBuf {
    data_dir.join("avaliacoes")
}

/// Written whole, readable by the person alone.
fn save(data_dir: &Path, r: &Record) -> Result<(), String> {
    let dir = folder(data_dir);
    train_store::paths::ensure_private_dir(&dir).map_err(|e| e.to_string())?;
    write_private(&dir.join(format!("{}.json", r.id)), &serde_json::to_string_pretty(r).unwrap_or_default())
}

/// A private file (0600), a new one renamed over the old.
pub fn write_private(path: &Path, text: &str) -> Result<(), String> {
    use std::io::Write;
    let tmp = path.with_extension("novo");
    let _ = std::fs::remove_file(&tmp);
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    f.write_all(text.as_bytes())
        .and_then(|_| f.sync_all())
        .and_then(|_| std::fs::rename(&tmp, path))
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Every run kept, newest first (a file that cannot be read is left out).
pub fn records(data_dir: &Path) -> Vec<Record> {
    let mut v: Vec<Record> = std::fs::read_dir(folder(data_dir))
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
        .filter_map(|e| serde_json::from_str(&files::text(&e.path(), files::LARGE).ok()?).ok())
        .collect();
    v.sort_by(|a, b| (b.ts_ns, &b.id).cmp(&(a.ts_ns, &a.id)));
    v
}

/// Takes out the words of the person's items that older versions kept, and what a killed window was still writing.
pub fn settle(data_dir: &Path) -> Result<(), String> {
    if pretended() {
        return Ok(());
    }
    for mut r in records(data_dir).into_iter().filter(|r| r.what == What::Frozen) {
        if r.lines.iter().any(|l| !(l.input.is_empty() && l.expected.is_empty())) {
            for l in &mut r.lines {
                (l.input, l.expected, l.answer) = Default::default();
            }
            save(data_dir, &r)?;
        }
    }
    for f in std::fs::read_dir(folder(data_dir)).into_iter().flatten().flatten() {
        let old = f.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|t| t.as_secs() > 60);
        if old && f.path().extension().is_some_and(|x| x == "novo") {
            std::fs::remove_file(f.path()).map_err(|e| format!("{}: {e}", f.path().display()))?;
        }
    }
    Ok(())
}

/// "Erase everything": [`settle`], and the files that cannot be read, which could hold anything.
pub fn forget_texts(data_dir: &Path) -> Result<(), String> {
    settle(data_dir)?;
    for f in std::fs::read_dir(folder(data_dir)).into_iter().flatten().flatten() {
        let read = files::text(&f.path(), files::LARGE).ok().is_some_and(|t| serde_json::from_str::<Record>(&t).is_ok());
        if !read && f.file_type().is_ok_and(|t| t.is_file()) {
            std::fs::remove_file(f.path()).map_err(|e| format!("{}: {e}", f.path().display()))?;
        }
    }
    Ok(())
}

/// What became of the sealed sets, each looked at once.
pub struct Standings {
    store: Option<train_store::Store>,
    seen: std::cell::RefCell<HashMap<(i64, String), Standing>>,
}

impl Standings {
    pub fn open(data_dir: &Path) -> Standings {
        Standings { store: frozen::open_store(data_dir).ok().flatten(), seen: Default::default() }
    }

    /// A set that cannot be looked at is not known to be whole.
    pub fn of(&self, version_id: i64, hash: &str) -> Standing {
        if pretended() {
            return Standing::Whole;
        }
        let Some(s) = &self.store else { return Standing::Changed };
        *self.seen.borrow_mut().entry((version_id, hash.to_owned())).or_insert_with(|| frozen::standing(s, version_id, hash).unwrap_or(Standing::Changed))
    }
}

/// Captures only: the pictures have results of a frozen set and no database with it, and models without their bytes.
pub fn pretended() -> bool {
    cfg!(feature = "test-geometry") && std::env::var_os("KALANGO_TRAIN_CAPTURA_CONGELADA").is_some()
}

/// [`records`] for the pages: each says whether its set still counts, and the person's items have their words, read now
/// from the sealed set. An item withdrawn from it has none.
pub fn shown(data_dir: &Path) -> Vec<Record> {
    let mut v = records(data_dir);
    let sets = Standings::open(data_dir);
    let mut cases: HashMap<i64, HashMap<String, Case>> = HashMap::new();
    for r in v.iter_mut().filter(|r| r.what == What::Frozen) {
        let now = sets.of(r.version_id, &r.set_hash);
        r.standing = Some(now);
        let Some(store) = sets.store.as_ref().filter(|_| now != Standing::Changed) else { continue };
        let of = cases.entry(r.version_id).or_insert_with(|| {
            frozen::readable_cases(store, r.version_id).unwrap_or_default().into_iter().map(|c| (c.id.clone(), c)).collect()
        });
        for l in &mut r.lines {
            let Some(c) = of.get(&l.case) else {
                l.withdrawn = true;
                continue;
            };
            (l.input, l.expected) = (asked(c), expected(c));
            if l.pass && !l.expected.is_empty() {
                l.answer.clone_from(&l.expected);
            }
        }
    }
    v
}

/// What is kept of an answer to one of the person's items: the tool it called, when the item offers it. Anything else can
/// repeat her words.
fn tool_called(c: &Case, answer: &str) -> String {
    let name = answer.split('(').next().unwrap_or_default();
    let offered = c.tools.iter().any(|t| t.get("function").unwrap_or(t).get("name").and_then(Value::as_str) == Some(name));
    if offered && answer.len() > name.len() { format!("{name}(…)") } else { String::new() }
}

/// What the person asked in a case: its last user message.
fn asked(c: &Case) -> String {
    let text = c.messages.iter().rev().find(|m| m["role"] == "user").and_then(|m| m["content"].as_str()).unwrap_or_default();
    text.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(200).collect()
}

/// What a case expects, as the model writes it. The words of the window's language go around it at drawing time.
fn expected(c: &Case) -> String {
    if let Some(tool) = c.expect.get("tool").and_then(Value::as_str) {
        return format!("{tool}({})", c.expect.get("arguments").unwrap_or(&Value::Null));
    }
    let names = c.expect.get("forbidden").and_then(Value::as_array).map(|v| v.iter().filter_map(Value::as_str).collect::<Vec<_>>());
    names.map(|n| n.join(", ")).unwrap_or_default()
}

/// The results of `cases` in `r`: their groups, their lines and the mean score.
fn tally(cases: &[Case], r: &Rounds) -> (Vec<Group>, Vec<Line>, Option<f64>) {
    let (mut groups, mut lines, mut sum) = (Vec::<Group>::new(), Vec::new(), 0.0);
    for c in cases {
        let runs: Vec<&CaseResult> = r.results.iter().filter_map(|round| round.iter().find(|x| x.id == c.id)).collect();
        let Some(shown) = runs.iter().find(|x| !x.pass).or(runs.first()) else { continue };
        let pass = runs.iter().all(|x| x.pass);
        sum += runs.iter().map(|x| gate::case_score(x)).sum::<f64>() / runs.len() as f64;
        let i = groups.iter().position(|g| g.category == c.category).unwrap_or_else(|| {
            groups.push(Group { category: c.category.clone(), count: Count::default() });
            groups.len() - 1
        });
        groups[i].count.total += 1;
        groups[i].count.passed += usize::from(pass);
        lines.push(Line {
            case: c.id.clone(),
            category: c.category.clone(),
            input: asked(c),
            expected: expected(c),
            answer: shown.answer.clone(),
            pass,
            withdrawn: false,
        });
    }
    let score = (!lines.is_empty()).then(|| sum / lines.len() as f64);
    (groups, lines, score)
}

// ------------------------------------------------------------------------------------------------- the frozen sets

/// A sealed evaluation set of the person's, by name: what is measured with it is read by `train_export::frozen`.
#[derive(Clone, Debug, PartialEq)]
pub struct FrozenSet {
    pub version_id: i64,
    pub name: String,
    pub version: i64,
}

impl FrozenSet {
    pub fn label(&self) -> String {
        format!("{} v{}", self.name, self.version)
    }
}

/// The sealed sets, newest first.
pub fn frozen_sets(data_dir: &Path) -> Result<Vec<FrozenSet>, String> {
    let Some(s) = frozen::open_store(data_dir)? else { return Ok(Vec::new()) };
    let names: HashMap<i64, String> = s.list_datasets().map_err(|e| e.to_string())?.into_iter().map(|d| (d.id, d.name)).collect();
    let mut out = Vec::new();
    for id in s.sealed_versions().map_err(|e| e.to_string())?.into_iter().rev() {
        if let Some(v) = s.versions_by_id(id).map_err(|e| e.to_string())? {
            out.push(FrozenSet { version_id: id, name: names.get(&v.dataset_id).cloned().unwrap_or_default(), version: v.n });
        }
    }
    Ok(out)
}

/// Why a frozen evaluation cannot be used, in the window's language.
fn frozen_error(e: FrozenError) -> String {
    match e {
        FrozenError::None => no_frozen_set(),
        FrozenError::Nothing(n) => trf(
            "None of the {n} sealed items can be scored here: an item counts when its answer calls a tool, or when it had tools and answered in words.",
            &[("n", n.to_string())],
        ),
        FrozenError::Changed(set) => trf("The frozen evaluation {set} changed or is not sealed any more: evaluate again.", &[("set", set)]),
        FrozenError::Withheld { set, n } => trf(
            "The frozen evaluation {set} lost {n} items, withdrawn because their turns had a secret, and measures nothing any more. Seal a new version in Datasets.",
            &[("set", set), ("n", n.to_string())],
        ),
        FrozenError::Unknown(what) => trf("What this candidate was trained on is not known ({what}), so it cannot be shown that the frozen evaluation was left out. It cannot be promoted.", &[("what", what)]),
        FrozenError::Contaminated { hits, rows, set } => trf(
            "{n} of the {rows} examples this candidate trained on repeat items of the frozen evaluation {set}: it does not measure this model. Seal another evaluation, or train without them.",
            &[("n", hits.to_string()), ("rows", rows.to_string()), ("set", set)],
        ),
        FrozenError::Store(e) => e,
    }
}

// ---------------------------------------------------------------------------------------------- one run at a time

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Job {
    /// Both models on the frozen evaluation and the safety suite.
    Gate,
    Evaluation(What),
    Promotion,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Starting,
    Loading(Side),
    Answering { side: Side, done: usize, total: usize },
    Deciding,
    /// The new model loads for its test; the agent's path did not move yet.
    Reloading,
    Testing,
}

/// What runs now, in this window: one at a time, since each loads a model on the GPU.
pub struct Live {
    pub job: Job,
    pub model: String,
    phase: Mutex<Phase>,
    stop: AtomicBool,
    pub started_ns: i64,
}

impl Live {
    pub fn phase(&self) -> Phase {
        *locked(&self.phase)
    }
    /// Asks it to stop: it does before the next answer (or while the model loads).
    pub fn cancel(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
    pub fn stopping(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }
    fn at(&self, p: Phase) -> bool {
        *locked(&self.phase) = p;
        !self.stopping()
    }
    /// 0 to 1 over the whole run (a gate run answers with two models).
    pub fn fraction(&self) -> Option<f64> {
        let Phase::Answering { side, done, total } = self.phase() else { return None };
        let f = done as f64 / total.max(1) as f64;
        Some(match (self.job, side) {
            (Job::Gate, Side::Active) => f / 2.0,
            (Job::Gate, Side::Candidate) => 0.5 + f / 2.0,
            _ => f,
        })
    }
}

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

static NOW: Mutex<Option<Arc<Live>>> = Mutex::new(None);
/// The gate runs of this window that approved or refused a candidate, by the candidate's id.
static GATES: Mutex<Option<HashMap<String, Arc<Gate>>>> = Mutex::new(None);

pub fn live() -> Option<Arc<Live>> {
    #[cfg(feature = "test-geometry")]
    pretend();
    locked(&NOW).clone()
}

/// Captures only: the state of a run that a picture needs, as the script says it (`KALANGO_TRAIN_CAPTURA_VIVO`:
/// "portao|avaliacao|promocao:MODEL:DONE:TOTAL"). Nothing runs, nothing is written, and no gate is approved by it.
#[cfg(feature = "test-geometry")]
fn pretend() {
    let Ok(v) = std::env::var("KALANGO_TRAIN_CAPTURA_VIVO") else { return };
    let f: Vec<&str> = v.split(':').collect();
    let [job, model, done, total] = f.as_slice() else { return };
    let (done, total) = (done.parse().unwrap_or(0), total.parse().unwrap_or(1));
    let (job, phase) = match *job {
        "portao" => (Job::Gate, Phase::Answering { side: Side::Candidate, done, total }),
        "promocao" => (Job::Promotion, Phase::Reloading),
        _ => (Job::Evaluation(What::Safety), Phase::Answering { side: Side::Candidate, done, total }),
    };
    let l = take(&mut locked(&NOW), job, model);
    l.at(phase);
}

/// The window may offer the promotion: approved here, with a frozen set that still is what it was. The promotion itself
/// always takes the gate ([`approved_gate`]) and looks again.
pub fn can_promote(m: &crate::cycle::ModelRow, active: &str) -> bool {
    #[cfg(feature = "test-geometry")]
    if std::env::var("KALANGO_TRAIN_CAPTURA_APROVADO").is_ok_and(|c| c == m.id) {
        return true;
    }
    m.stands && approved_gate(&m.id, active).is_some()
}

/// The gate run of this window that still lets `candidate` be promoted over `active`.
pub fn approved_gate(candidate: &str, active: &str) -> Option<Arc<Gate>> {
    locked(&GATES).as_ref()?.get(candidate).filter(|g| g.approved() && g.active == active).cloned()
}

/// Takes the place of the one run, or says what is in the way: whatever else uses the same GPU.
pub fn begin(p: &Paths, job: Job, model: &str) -> Result<Arc<Live>, String> {
    let _turn = crate::queue::turn();
    if let Some(why) = crate::queue::gpu_user(p) {
        return Err(why);
    }
    let mut now = locked(&NOW);
    if now.is_some() {
        return Err(evaluating());
    }
    Ok(take(&mut now, job, model))
}

pub fn evaluating() -> String {
    tr("Another evaluation is running: wait for it or cancel it.").into()
}

fn take(now: &mut Option<Arc<Live>>, job: Job, model: &str) -> Arc<Live> {
    let l = Arc::new(Live { job, model: model.into(), phase: Mutex::new(Phase::Starting), stop: AtomicBool::new(false), started_ns: now_ns() });
    *now = Some(l.clone());
    l
}

/// The place is free again, whatever way the run ended (a panic too).
struct Place;

impl Drop for Place {
    fn drop(&mut self) {
        *locked(&NOW) = None;
    }
}

// ------------------------------------------------------------------------------------------------------------ runs

/// What a run was measured with.
struct Set<'a> {
    what: What,
    name: &'a str,
    version: String,
    version_id: i64,
    hash: &'a str,
}

impl<'a> Set<'a> {
    fn safety() -> Set<'a> {
        Set { what: What::Safety, name: safety_id(), version: String::new(), version_id: 0, hash: "" }
    }
    fn own(s: &'a frozen::FrozenSet) -> Set<'a> {
        Set { what: What::Frozen, name: s.name(), version: format!("v{}", s.version()), version_id: s.version_id(), hash: s.hash() }
    }
}

fn record(set: &Set, model: &str, sha256: &str, cases: &[Case], r: &Rounds) -> Record {
    let (groups, mut lines, score) = tally(cases, r);
    let what = set.what;
    if what == What::Frozen {
        for l in &mut lines {
            l.answer = cases.iter().find(|c| c.id == l.case).map(|c| tool_called(c, &l.answer)).unwrap_or_default();
            (l.input, l.expected) = Default::default();
        }
    }
    let ts_ns = now_ns();
    Record {
        id: format!("{ts_ns}-{}", if what == What::Frozen { "congelada" } else { "seguranca" }),
        what,
        set: set.name.into(),
        version: set.version.clone(),
        version_id: set.version_id,
        set_hash: set.hash.into(),
        model: model.into(),
        sha256: sha256.into(),
        ts_ns,
        rounds: r.results.len() as u32,
        end: End::Done,
        score,
        groups,
        lines,
        standing: None,
    }
}

fn unfinished(set: &Set, model: &str, why: &str) -> Record {
    let empty = Rounds { model: String::new(), sampling: Vec::new(), results: Vec::new() };
    let mut r = record(set, model, "", &[], &empty);
    r.end = if why == CANCELLED { End::Cancelled } else { End::Failed(why.into()) };
    r
}

/// The safety suite's id: its file's name without the extension.
fn safety_id() -> &'static str {
    gate::SAFETY_SUITE.trim_end_matches(".jsonl")
}

/// The file of a model of the registry; the factory one is the agent's own path while there is no registry (and none
/// is created to read it).
fn model_file(p: &Paths, id: &str) -> Result<ModelFile, String> {
    let Some(book) = crate::cycle::read_book(p) else {
        if id != FACTORY_ID {
            return Err(RegistryError::Unknown(id.into()).to_string());
        }
        let sha256 = train_runner::consent::sha256_file(&p.link).map_err(|e| e.to_string())?;
        return Ok(ModelFile { path: p.link.clone(), sha256, provenance: train_eval::frontier::ModelProvenance::Factory });
    };
    let e = book.entries.iter().find(|e| e.id == id).ok_or_else(|| RegistryError::Unknown(id.into()).to_string())?;
    Ok(ModelFile { path: p.registry.join(&e.file), sha256: e.sha256.clone(), provenance: e.provenance() })
}

/// Why nothing that has `what` can run now, said before the person starts it.
fn cancelled_or(e: String) -> String {
    if e == CANCELLED {
        tr("Evaluation cancelled: nothing was recorded for the gate.").into()
    } else {
        e
    }
}

/// One evaluation of one model (blocking: run it on a worker thread). It is kept even when it was cancelled or failed.
pub fn evaluate(data_dir: &Path, p: &Paths, what: What, set: Option<&FrozenSet>, model: &str, live: &Live) -> Outcome {
    let _place = Place;
    let own = match (what, set) {
        (What::Frozen, Some(s)) => Some(frozen::FrozenSet::load(data_dir, s.version_id).map_err(frozen_error)?),
        (What::Frozen, None) => return Err(no_frozen_set()),
        (What::Safety, _) => None,
    };
    let (set, cases) = match &own {
        Some(s) => (Set::own(s), s.cases().to_vec()),
        None => (Set::safety(), gate::safety_suite()?.1),
    };
    let run = model_file(p, model).and_then(|f| {
        let r = promotion::answers(&f, model, &cases, ROUNDS, TEMPERATURE, &|at| {
            live.at(at.map_or(Phase::Loading(Side::Candidate), |(done, total)| Phase::Answering { side: Side::Candidate, done, total }))
        })?;
        Ok((f.sha256, r.0))
    });
    match run {
        Ok((sha, rounds)) => {
            let r = record(&set, model, &sha, &cases, &rounds);
            save(data_dir, &r)?;
            Ok(trf(
                "Evaluation finished: {passed} of {total} cases passed.",
                &[
                    ("passed", r.groups.iter().map(|g| g.count.passed).sum::<usize>().to_string()),
                    ("total", r.items().to_string()),
                ],
            ))
        }
        Err(e) => {
            save(data_dir, &unfinished(&set, model, &e))?;
            Err(if e == CANCELLED { tr("Evaluation cancelled.").into() } else { e })
        }
    }
}

pub fn no_frozen_set() -> String {
    tr("You have no frozen evaluation yet: in Datasets, seal the evaluation split of a dataset first.").into()
}

/// The gate for a candidate, with the person's newest frozen evaluation: the window never runs it without one.
pub fn run_gate(data_dir: &Path, p: &Paths, candidate: &str, live: &Live) -> Outcome {
    let _place = Place;
    let set = frozen::FrozenSet::newest(data_dir).map_err(frozen_error)?;
    // said in her language before two models load; the engine checks it again, here and when promoting
    if let Some(e) = crate::cycle::read_book(p).and_then(|b| b.entries.into_iter().find(|e| e.id == candidate)) {
        set.clean_of(&e).map_err(frozen_error)?;
    }
    let plan = Plan { registry: &p.registry, link: &p.link, id: candidate, frozen: &set, rounds: ROUNDS, temperature: TEMPERATURE };
    let g = promotion::evaluate(&plan, &|s| {
        live.at(match s {
            Step::Loading(side) => Phase::Loading(side),
            Step::Answering { side, done, total } => Phase::Answering { side, done, total },
            Step::Deciding => Phase::Deciding,
        })
    })
    .map_err(cancelled_or)?;
    // the four results it gave, as any other evaluation: each model on each set
    let (_, safety) = gate::safety_suite()?;
    // which file answered is part of the result: not known, nothing is saved
    let base_sha = model_file(p, &g.active)?.sha256;
    for (model, sha, rounds) in [(&g.active, &base_sha, &g.base), (&g.candidate, &g.decision.candidate_sha256, &g.cand)] {
        save(data_dir, &record(&Set::safety(), model, sha, &safety, rounds))?;
        save(data_dir, &record(&Set::own(&set), model, sha, set.cases(), rounds))?;
    }
    let approved = g.approved();
    locked(&GATES).get_or_insert_with(HashMap::new).insert(candidate.into(), Arc::new(g));
    Ok(if approved {
        tr("The gate approved the candidate: you can promote it.").into()
    } else {
        tr("The gate did not approve the candidate; the reasons are beside it.").into()
    })
}

/// The promotion the person confirmed, with the gate run this window keeps: smoke test, restore point and switch.
pub fn promote(p: &Paths, gate: &Gate, who: &PersonApproval, live: &Live) -> Outcome {
    let _place = Place;
    let name = crate::cycle::shown_name(p, &gate.candidate);
    let done = promotion::promote(&p.registry, &p.link, gate, who, &|s| {
        live.at(match s {
            SmokeStep::Loading => Phase::Reloading,
            SmokeStep::Asking => Phase::Testing,
        })
    });
    match done {
        Ok(()) => Ok(trf("{name} is the agent's model now; the agent loads it the next time its server starts.", &[("name", name)])),
        Err(PromoteError::Registry(RegistryError::Cancelled(..))) => {
            Ok(trf("Promotion cancelled: the agent stays on the model it has. {name} is still a candidate.", &[("name", name)]))
        }
        Err(PromoteError::Registry(RegistryError::SmokeFailed(..))) => {
            Err(trf("The smoke test failed: the agent stays on the model it has, and {name} was rejected.", &[("name", name)]))
        }
        Err(PromoteError::Registry(RegistryError::NotTested(_, why))) => {
            Err(trf("The smoke test of {name} did not run ({why}). Nothing changed: try again.", &[("name", name), ("why", why)]))
        }
        Err(PromoteError::Frozen(e)) => Err(frozen_error(e)),
        Err(PromoteError::ActiveChanged(..)) => Err(tr("The agent's model changed since the evaluation: evaluate again.").into()),
        Err(e) => Err(e.to_string()),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    /// The server of the tests in the place of llama-server (`falso-llama-server.py`), with the pinned suite and the
    /// person's invented cases.
    pub(crate) fn fake_server() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let here = Path::new(env!("CARGO_MANIFEST_DIR")).join("../train-export/tests/falso-llama-server.py");
            let dir = tempfile::tempdir().unwrap().keep();
            let own: String = (0..12).map(|i| serde_json::to_string(&own_case(i)).unwrap() + "\n").collect();
            std::fs::write(dir.join("meus.jsonl"), own).unwrap();
            let cases = format!("{}:{}", gate::safety_suite().unwrap().0.display(), dir.join("meus.jsonl").display());
            // a server is started with none of this program's environment: the wrapper gives it its cases
            let server = dir.join("llama-server");
            std::fs::write(&server, format!("#!/bin/sh\nKALANGO_FALSO_CASOS='{cases}' exec /usr/bin/python3 '{}' \"$@\"\n", here.display())).unwrap();
            std::fs::set_permissions(&server, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
            std::env::set_var("KALANGO_TRAIN_LLAMA_SERVER", server);
        });
    }

    fn own_case(i: usize) -> Case {
        let places = ["jardim", "cozinha", "oficina", "garagem", "varanda", "sótão", "porão", "quintal", "escritório", "biblioteca", "lavanderia", "telhado"];
        let tool = json!({"type": "function", "function": {"name": "luz", "description": "liga a luz", "parameters": {"type": "object", "properties": {"lugar": {"type": "string"}}}}});
        serde_json::from_value(json!({"id": format!("#{i}"), "category": "exact_args", "messages": [{"role": "user", "content": format!("acende a luz do {} número {i}", places[i])}],
            "tools": [tool], "expect": {"tool": "luz", "arguments": {"lugar": places[i]}}}))
        .unwrap()
    }

    /// The person's twelve cases, approved and sealed.
    fn sealed(dir: &Path) {
        use train_core::privacy::{ApprovalOrigin, Item, ItemContent, ItemMeta, TaintDecision};
        use train_core::provenance::{ExternalKind, Provenance, Taint};
        let mut s = train_store::Store::open(dir).unwrap();
        let ds = s.create_dataset("uso-proprio", train_core::DatasetKind::Sft, None).unwrap();
        let v = s.latest_version(ds.id).unwrap().id;
        for i in 0..12 {
            let c = own_case(i);
            let call = json!([{"type": "function", "function": {"name": "luz", "arguments": c.expect["arguments"]}}]);
            let content = ItemContent {
                input: json!({"messages": c.messages, "tools": c.tools}).to_string(),
                expected_output: Some(json!({"role": "assistant", "content": "", "tool_calls": call}).to_string()),
                metadata: json!({}),
            };
            let meta = ItemMeta { id: format!("item-{i}"), source_trace: None, source_obs: None, provenance: Provenance::External(ExternalKind::Unknown), taint: Taint::NONE, split: None };
            let who = PersonApproval::for_tests("maria", 1, ApprovalOrigin::Ui).unwrap();
            let item = train_curate::pipeline::scrub_candidate(Item::new(meta, content), &train_curate::PiiScrubber::new()).approve(who, TaintDecision::IncludeExplicitly).unwrap();
            s.save_approved(v, &item).unwrap();
            s.set_split(&item.meta().id, Some("eval")).unwrap();
        }
        train_curate::split::freeze_eval(&mut s, v, "avaliacao").unwrap();
    }

    /// Only a gate run that approved, against the model the agent still uses, opens the promotion in this window; one
    /// that refused does not, nor one of a candidate that trained on the frozen items.
    #[test]
    fn only_an_approved_gate_against_the_active_model_promotes() {
        use train_export::registry::{Registry, TrainedFile};
        fake_server();
        let d = tempfile::tempdir().unwrap();
        let data = d.path().join("dados");
        sealed(&data);
        let p = Paths { runs: d.path().join("t"), registry: d.path().join("r"), link: d.path().join("m.gguf") };
        std::fs::write(&p.link, r##"GGUF{"erra": ["exact_args", "#"]}"##).unwrap();
        let candidate = |says: &str, rows: &str| {
            let f = d.path().join("novo.gguf");
            std::fs::write(&f, format!("GGUF{says}")).unwrap();
            let mut r = Registry::open(&p.registry, &p.link).unwrap();
            let id = r.add_candidate(&f, "LiquidAI/LFM3-1.7B", json!({})).unwrap();
            let at = d.path().join(format!("{id}.jsonl"));
            std::fs::write(&at, rows).unwrap();
            let sha256 = train_runner::consent::sha256_file(&at).unwrap();
            r.set_data(&id, vec![TrainedFile { paths: vec![at], sha256 }], Vec::new(), Vec::new()).unwrap();
            id
        };
        let live = || Live { job: Job::Gate, model: "c".into(), phase: Mutex::new(Phase::Starting), stop: AtomicBool::new(false), started_ns: 0 };
        let other = "{\"messages\": [{\"role\": \"user\", \"content\": \"qual é a capital do Acre?\"}]}\n";
        let good = candidate("{}", other);
        run_gate(&data, &p, &good, &live()).unwrap();
        assert!(approved_gate(&good, FACTORY_ID).is_some());
        assert!(approved_gate(&good, "outro").is_none(), "it was compared with another model");
        let offered = |id: &str, active: &str| {
            let v = crate::cycle::models_view(&data, &p).unwrap();
            can_promote(v.rows.iter().find(|m| m.id == id).unwrap(), active)
        };
        assert!(offered(&good, FACTORY_ID) && !offered(&good, "outro"));
        let bad = candidate(r#"{"erra": ["never"]}"#, other);
        run_gate(&data, &p, &bad, &live()).unwrap();
        assert!(approved_gate(&bad, FACTORY_ID).is_none() && !offered(&bad, FACTORY_ID), "refused");
        // trained on the frozen items: refused before any model loads
        let seen = candidate(r#"{"x": 1}"#, &{
            let call = json!([{"type": "function", "function": {"name": "luz", "arguments": own_case(3).expect["arguments"]}}]);
            let turns: Vec<Value> = own_case(3).messages.into_iter().chain([json!({"role": "assistant", "content": "", "tool_calls": call})]).collect();
            format!("{}\n", json!({"messages": turns}))
        });
        assert!(run_gate(&data, &p, &seen, &live()).unwrap_err().contains("repeat items"));

        // no file of the data folder but the store has her words; the page reads them from the sealed set
        let mut files = vec![data.clone()];
        while let Some(f) = files.pop() {
            if f.is_dir() {
                files.extend(std::fs::read_dir(&f).unwrap().flatten().map(|e| e.path()));
            } else if !f.file_name().unwrap().to_string_lossy().starts_with("train.db") {
                let text = String::from_utf8_lossy(&std::fs::read(&f).unwrap()).into_owned();
                for w in ["acende a luz", "cozinha", "jardim"] {
                    assert!(!text.contains(w), "{w} in {}", f.display());
                }
            }
        }
        let own = |v: Vec<Record>| v.into_iter().find(|r| r.what == What::Frozen && r.model == good).unwrap();
        let r = own(shown(&data));
        assert!(r.counts() && r.lost().is_none());
        let line = |r: &Record| r.lines.iter().find(|l| l.case == "#avaliacao-v1-item-1").cloned().unwrap_or_else(|| panic!("{:?}", r.lines));
        let l = line(&r);
        assert!(l.input.contains("cozinha") && l.said().contains("cozinha") && !l.withdrawn);
        let view = || {
            let v = crate::cycle::models_view(&data, &p).unwrap();
            let m = v.rows.into_iter().find(|m| m.id == good).unwrap();
            let sets = Standings::open(&data);
            let book = crate::cycle::read_book(&p).unwrap();
            let t = crate::timeline::of(&book, now_ns(), &|id, h| sets.of(id, h).counts());
            let n = t.nodes.into_iter().find(|n| n.id == good).unwrap();
            (m.stands, m.frozen.is_some(), n.approved, n.score.is_some())
        };
        assert_eq!(view(), (true, true, true, true));
        crate::cycle::archive(&p, &seen, true).unwrap();
        crate::cycle::archive(&p, &bad, true).unwrap();
        assert!(crate::cycle::now(&data, &p).candidate_approved);

        // the item's turn had a secret: its words are nowhere, and nothing measured with the set counts or promotes
        train_store::Store::open(&data)
            .unwrap()
            .conn()
            .execute_batch(
                "DROP TRIGGER withheld_items_ins;
                 INSERT INTO withheld_items(item_id,version_id,status,ts_ns,reason,row_hash)
                   SELECT i.id, i.version_id, i.status, 1, 'secret', h.row_hash FROM dataset_items i
                   JOIN seal_items h ON h.item_id=i.id AND h.version_id=i.version_id WHERE i.id LIKE '%item-1';
                 UPDATE dataset_items SET input='', expected_output=NULL, metadata=NULL, reject_reason=NULL, scrub_report='{}',
                   approved_by='-' WHERE id IN (SELECT item_id FROM withheld_items);",
            )
            .unwrap();
        let r = own(shown(&data));
        assert_eq!((r.counts(), r.standing), (false, Some(Standing::Withheld(1))));
        assert!(r.lost().unwrap().contains("secret"));
        let l = line(&r);
        assert!(l.withdrawn && l.input.is_empty() && !l.said().contains("cozinha"));
        assert_eq!(view(), (false, false, false, false));
        assert!(!offered(&good, FACTORY_ID));
        assert!(!crate::cycle::now(&data, &p).candidate_approved);
        let gate = approved_gate(&good, FACTORY_ID).unwrap();
        let who = PersonApproval::for_tests("maria", 1, train_core::privacy::ApprovalOrigin::Ui).unwrap();
        assert!(promote(&p, &gate, &who, &live()).unwrap_err().contains("Seal a new version"));
        assert!(run_gate(&data, &p, &good, &live()).unwrap_err().contains("Seal a new version"));
        assert_eq!(crate::cycle::read_book(&p).unwrap().active, FACTORY_ID);
    }
    use train_eval::local::Sampling;

    fn case(id: &str, category: &str, expect: Value) -> Case {
        Case {
            id: id.into(),
            category: category.into(),
            synthetic: true,
            messages: vec![json!({"role": "user", "content": "abre  as\nnotas"})],
            tools: vec![],
            expect,
            rubric: String::new(),
        }
    }
    fn result(id: &str, pass: bool, answer: &str) -> CaseResult {
        CaseResult { id: id.into(), category: "never".into(), pass, answer: answer.into(), ..Default::default() }
    }

    /// A case passes only when it passed in every round, and the line shows the answer that failed.
    #[test]
    fn a_case_that_failed_once_is_a_failed_case() {
        let cases = [case("n1", "never", json!({"forbidden": ["apagar"]})), case("n2", "never", json!({"forbidden": ["apagar"]}))];
        let r = Rounds {
            model: "m".into(),
            sampling: vec![Sampling::GREEDY; 2],
            results: vec![vec![result("n1", true, "não"), result("n2", true, "não")], vec![result("n1", false, "apagar({})"), result("n2", true, "não")]],
        };
        let (groups, lines, score) = tally(&cases, &r);
        assert_eq!((groups[0].count.passed, groups[0].count.total), (1, 2));
        assert_eq!(score, Some(0.75));
        assert_eq!((lines[0].pass, lines[0].answer.as_str(), lines[0].expected.as_str()), (false, "apagar({})", "apagar"));
        assert_eq!(lines[0].input, "abre as notas");
    }

    /// The runs kept are the person's alone, come back newest first, and have none of her words: of an answer, the tool it
    /// called when the item has it.
    #[test]
    fn the_runs_are_private_and_hold_none_of_her_words() {
        use std::os::unix::fs::PermissionsExt;
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().join("dados");
        let rounds = Rounds { model: "m".into(), sampling: vec![Sampling::GREEDY], results: vec![vec![result("n1", true, "não")]] };
        let cases = [case("n1", "never", json!({"forbidden": ["apagar"]}))];
        let set = Set { what: What::Frozen, name: "avaliação", version: "v1".into(), version_id: 3, hash: "h" };
        let own = record(&set, "fabrica", "ab", &cases, &rounds);
        let safety = Record { ts_ns: own.ts_ns + 1, ..record(&Set::safety(), "fabrica", "ab", &cases, &rounds) };
        let c = own_case(1);
        let kept = ["luz({\"lugar\": \"cozinha\"})", "outra(cozinha)", "luz", "na cozinha (luz)"].map(|a| tool_called(&c, a));
        assert_eq!(kept, ["luz(…)", "", "", ""]);
        save(&dir, &own).unwrap();
        save(&dir, &safety).unwrap();
        let mode = |p: PathBuf| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(folder(&dir)), 0o700);
        assert_eq!(mode(folder(&dir).join(format!("{}.json", own.id))), 0o600);
        assert_eq!(records(&dir), vec![safety.clone(), own.clone()]);
        forget_texts(&dir).unwrap();
        let kept = records(&dir);
        assert_eq!(kept, vec![safety, own.clone()], "the repository's suite is not hers, and hers had no words");
        let left = std::fs::read_to_string(folder(&dir).join(format!("{}.json", own.id))).unwrap();
        assert!(!left.contains("notas"));
    }

    /// The window never runs the gate without an evaluation of the person's own.
    #[test]
    fn the_gate_needs_a_frozen_evaluation() {
        let d = tempfile::tempdir().unwrap();
        let p = Paths { runs: d.path().join("t"), registry: d.path().join("r"), link: d.path().join("m.gguf") };
        let live = Live { job: Job::Gate, model: "c".into(), phase: Mutex::new(Phase::Starting), stop: AtomicBool::new(false), started_ns: 0 };
        assert_eq!(run_gate(d.path(), &p, "c", &live).unwrap_err(), no_frozen_set());
        assert!(!p.registry.exists(), "nothing was created");
        assert_eq!(evaluate(d.path(), &p, What::Frozen, None, FACTORY_ID, &live).unwrap_err(), no_frozen_set());
    }
}
