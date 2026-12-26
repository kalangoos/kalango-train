//! Treino › Laboratório de treino: the ten stations between a trace and the agent's model, each with what the store, the
//! runs' folders and the registry say of it now. A station nothing was measured of shows a dash.

use std::path::{Path, PathBuf};

use train_store::{config::Config, Store};

use crate::cycle::{self, ModelRow, Paths};
use crate::data::{self, Curation, DatasetDetail};
use crate::i18n::{tr, trf};
use crate::jobs::{self, JobRow, State as Job};
use crate::vm::{self, thousands};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Working,
    Ready,
    Attention,
    Idle,
}

/// The stations, in the order the work goes through them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Station {
    Traces,
    Cleaning,
    Queue,
    Dataset,
    Splits,
    Training,
    Evaluation,
    Safety,
    Candidate,
    Active,
}

#[cfg(test)]
pub const ALL: [Station; 10] = [
    Station::Traces,
    Station::Cleaning,
    Station::Queue,
    Station::Dataset,
    Station::Splits,
    Station::Training,
    Station::Evaluation,
    Station::Safety,
    Station::Candidate,
    Station::Active,
];

impl Station {
    pub fn key(self) -> &'static str {
        match self {
            Station::Traces => "rastros",
            Station::Cleaning => "limpeza",
            Station::Queue => "fila",
            Station::Dataset => "conjunto",
            Station::Splits => "divisoes",
            Station::Training => "treino",
            Station::Evaluation => "avaliacao",
            Station::Safety => "seguranca",
            Station::Candidate => "candidato",
            Station::Active => "ativo",
        }
    }
}

/// Where a line of the panel goes when it is clicked.
#[derive(Clone, Debug, PartialEq)]
pub enum To {
    Traces,
    Queue,
    Datasets,
    Consents,
    Run(PathBuf),
    Jobs,
    Compose,
    Evals,
    Model(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Link {
    pub icon: &'static str,
    pub text: String,
    pub to: To,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub station: Station,
    pub title: String,
    pub value: String,
    pub sub: String,
    pub state: State,
    /// The panel: the thing's name, its facts, how far it is, what goes in and what comes out.
    pub heading: String,
    pub facts: Vec<(&'static str, String)>,
    pub progress: Option<(String, f64)>,
    pub inputs: Vec<Link>,
    pub outputs: Vec<Link>,
    pub open: (&'static str, To),
    /// The training this window started, which it can stop.
    pub stops: Option<PathBuf>,
}

/// Everything the page reads.
#[derive(Clone, Debug, Default)]
pub struct Seen {
    pub today: i64,
    pub outside_today: i64,
    pub curation: Curation,
    pub detail: Option<DatasetDetail>,
    pub jobs: Vec<JobRow>,
    pub models: Vec<ModelRow>,
    pub gpu: Option<String>,
}

pub fn read(data_dir: &Path) -> Result<Seen, String> {
    let p = Paths::for_data(data_dir);
    let mut seen = Seen { jobs: jobs::list(data_dir, &p), models: cycle::models_view(data_dir, &p).map(|v| v.rows)?, ..Seen::default() };
    if seen.jobs.iter().any(|j| j.state == Job::Training) {
        seen.gpu = train_runner::gpu::query().ok().map(|g| format!("NVIDIA · {} GB", cycle::decimal(g.used_mib as f64 / 1024.0, 1)));
    }
    if data_dir.join("train.db").exists() {
        let mut o = Config::load(data_dir).store_options();
        o.read_only = true;
        let store = Store::open_with(data_dir, o).map_err(|e| e.to_string())?;
        let o = data::load_overview(&store, data_dir, vm::now_ns())?;
        (seen.today, seen.outside_today) = (o.today, o.tainted_today);
        seen.curation = data::load_curation(&store)?;
        // the dataset with most of her approved items is the one the line follows
        if let Some(d) = seen.curation.datasets.iter().max_by_key(|d| d.approved).filter(|d| d.approved > 0) {
            seen.detail = Some(data::load_dataset_detail(&store, &d.name)?);
        }
    }
    Ok(seen)
}

const NONE: &str = "—";

fn node(station: Station, title: String, value: Option<String>, sub: String, state: State, open: (&'static str, To)) -> Node {
    Node {
        station,
        heading: title.clone(),
        title,
        value: value.unwrap_or_else(|| NONE.into()),
        sub,
        state,
        facts: Vec::new(),
        progress: None,
        inputs: Vec::new(),
        outputs: Vec::new(),
        open,
        stops: None,
    }
}

fn link(icon: &'static str, text: impl Into<String>, to: To) -> Link {
    Link { icon, text: text.into(), to }
}

fn percent(part: f64) -> String {
    format!("{} %", (part * 100.0).round() as i64)
}

fn model_name(m: &ModelRow) -> String {
    m.name.clone().or_else(|| m.label.clone()).unwrap_or_else(|| m.id.clone())
}

/// "Ativo v2": the model's number when it has one.
fn titled(what: &str, m: &ModelRow) -> String {
    match &m.label {
        Some(l) => format!("{what} {l}"),
        None => what.to_owned(),
    }
}

/// The stations, from what was read.
pub fn nodes(s: &Seen) -> Vec<Node> {
    let c = &s.curation;
    let set = s.detail.as_ref();
    let cleaned: i64 = c.datasets.iter().map(|d| d.scrubbed + d.approved + d.rejected).sum();
    let waiting: i64 = c.datasets.iter().map(|d| d.candidate).sum();
    let ready = |yes: bool| if yes { State::Ready } else { State::Idle };
    let some = |n: i64| (n > 0).then(|| thousands(n));

    let mut traces = node(
        Station::Traces,
        tr("Traces").into(),
        some(s.today),
        trf("today · {n}", &[("n", thousands(s.today))]),
        ready(s.today > 0),
        (tr("Open traces"), To::Traces),
    );
    traces.facts = vec![(tr("Today"), thousands(s.today)), (tr("With outside content"), thousands(s.outside_today))];
    traces.outputs = vec![link("shield", tr("Cleaning"), To::Queue)];

    let mut cleaning = node(Station::Cleaning, tr("Cleaning").into(), some(cleaned), tr("personal data replaced").into(), ready(cleaned > 0), (tr("Open the queue"), To::Queue));
    cleaning.facts = vec![(tr("Cleaned"), thousands(cleaned)), (tr("Waiting for the cleaning"), thousands(waiting)), (tr("Left out by a secret"), thousands(c.withheld))];
    cleaning.inputs = vec![link("tree", tr("Traces"), To::Traces)];
    cleaning.outputs = vec![link("check", tr("Approval queue"), To::Queue)];

    let mut queue = node(
        Station::Queue,
        tr("Approval queue").into(),
        some(c.pending_total),
        if c.pending_total > 0 { tr("waiting for your review") } else { tr("nothing waiting") }.into(),
        if c.pending_total > 0 { State::Attention } else { State::Idle },
        (tr("Review"), To::Queue),
    );
    queue.facts = vec![(tr("Waiting"), thousands(c.pending_total)), (tr("With outside content"), thousands(c.pending_external))];
    queue.inputs = vec![link("shield", tr("Cleaning"), To::Queue)];
    queue.outputs = c.datasets.iter().take(4).map(|d| link("database", trf("Dataset {name}", &[("name", d.name.clone())]), To::Datasets)).collect();

    let approved = set.map_or(0, |d| d.approved);
    let mut dataset = node(
        Station::Dataset,
        tr("Dataset").into(),
        some(approved),
        set.map_or_else(|| tr("no approved item yet").to_owned(), |d| format!("{} · v{}", d.name, d.version)),
        ready(approved > 0),
        (tr("Open dataset"), To::Datasets),
    );
    if let Some(d) = set {
        dataset.heading = format!("{} · v{}", d.name, d.version);
        dataset.facts = vec![
            (tr("Approved"), thousands(d.approved)),
            (tr("Waiting"), thousands(d.pending)),
            (tr("Duplicates"), thousands(d.duplicates + d.near_duplicates)),
            (tr("Personal data replaced"), thousands(d.redactions)),
        ];
    }
    dataset.inputs = vec![link("check", tr("Approval queue"), To::Queue)];
    dataset.outputs = s.jobs.iter().filter(|j| set.is_some_and(|d| d.name == j.dataset)).filter_map(|j| Some((j, j.work.clone()?))).take(4).map(|(j, w)| link("cpu", j.id(), To::Run(w))).collect();

    let [train, validation, test, unsplit] = set.map_or([0; 4], |d| d.splits);
    let split: i64 = train + validation + test;
    let frozen = set.is_some_and(|d| d.frozen > 0);
    let contaminated = set.map_or(0, |d| d.contaminated.len() as i64);
    let mut splits = node(
        Station::Splits,
        tr("Splits").into(),
        (split > 0).then(|| percent(train as f64 / split as f64)),
        if split == 0 {
            tr("not split yet").into()
        } else if frozen {
            tr("by session · evaluation sealed").into()
        } else {
            tr("by session · evaluation not sealed").into()
        },
        if split == 0 {
            State::Idle
        } else if frozen && contaminated == 0 {
            State::Ready
        } else {
            State::Attention
        },
        (tr("Open dataset"), To::Datasets),
    );
    splits.facts = vec![
        (tr("Training"), thousands(train)),
        (tr("Validation"), thousands(validation)),
        (tr("Test"), thousands(test)),
        (tr("Not split"), thousands(unsplit)),
        (tr("Contaminated"), thousands(contaminated)),
    ];
    splits.inputs = vec![link("database", set.map_or_else(|| tr("Dataset").to_owned(), |d| trf("Dataset {name}", &[("name", d.name.clone())])), To::Datasets)];
    splits.outputs = vec![link("cpu", tr("Training"), To::Jobs)];

    vec![traces, cleaning, queue, dataset, splits, training(s), evaluation(s), safety(s), candidate(s), active(s)]
}

fn training(s: &Seen) -> Node {
    // the one under way; without one, the last that ran
    let job = s.jobs.iter().find(|j| j.state == Job::Training).or_else(|| s.jobs.iter().find(|j| j.work.is_some()));
    let Some(j) = job else {
        let mut n = node(Station::Training, tr("Training").into(), None, tr("no run yet").into(), State::Idle, (tr("Compose job"), To::Compose));
        n.inputs = vec![link("database", tr("Dataset"), To::Datasets)];
        return n;
    };
    let under_way = j.state == Job::Training;
    let kind = j.kind.split(" · ").next().unwrap_or_default();
    let title = format!("{} · {kind}", tr("Training"));
    let part = j.at.as_ref().filter(|_| under_way).map(|a| f64::from(a.percent) / 100.0);
    let state = match j.state {
        Job::Training => State::Working,
        Job::Done => State::Ready,
        Job::Wrong | Job::Failed | Job::Lost => State::Attention,
        _ => State::Idle,
    };
    let sub = if under_way { j.at.as_ref().map_or_else(|| tr("loading the model").to_owned(), |a| a.short.clone()) } else { j.result.clone() };
    let to = j.work.clone().map_or(To::Jobs, To::Run);
    let mut n = node(Station::Training, title, part.map(percent), sub, state, (tr("Open run"), to));
    n.heading = j.id();
    let rows = j.rows.map(|r| trf("{n} items", &[("n", thousands(r as i64))]));
    n.facts = vec![(tr("Dataset"), std::iter::once(j.dataset.clone()).chain(rows).collect::<Vec<_>>().join(" · ")), (tr("Base model"), j.base.clone())];
    n.facts.extend(s.gpu.clone().filter(|_| under_way).map(|g| ("GPU", g)));
    n.progress = j.at.as_ref().zip(part).map(|(a, p)| (a.text.clone(), p));
    n.inputs = vec![link("database", trf("Dataset {name}", &[("name", j.dataset.clone())]), To::Datasets)];
    n.inputs.extend(j.consent_ns.map(|t| link("shield", trf("Consent of {when}", &[("when", vm::day_clock(t, vm::now_ns()))]), To::Consents)));
    let made = s.models.iter().filter(|m| m.run.is_some() && m.run.as_deref() == j.work.as_deref().map(crate::monitor::dir_name).as_deref());
    n.outputs = made.map(|m| link("brain", trf("Candidate {name}", &[("name", model_name(m))]), To::Model(m.id.clone()))).collect();
    n.stops = j.work.clone().filter(|_| under_way && j.mine);
    n
}

/// The model the evaluations talk about: the newest candidate, or the agent's own when there is none.
fn judged(s: &Seen) -> Option<&ModelRow> {
    newest_candidate(s).or_else(|| s.models.iter().find(|m| m.active))
}

fn newest_candidate(s: &Seen) -> Option<&ModelRow> {
    s.models.iter().filter(|m| !m.active && !m.archived && m.state == "candidato").max_by_key(|m| m.created_ns)
}

fn evaluation(s: &Seen) -> Node {
    let m = judged(s);
    let result = m.and_then(|m| m.frozen.as_ref());
    let mut n = node(
        Station::Evaluation,
        tr("Evaluation").into(),
        result.map(|f| cycle::score(f.score)),
        result.map_or_else(|| tr("frozen + safety").to_owned(), |f| f.set.clone()),
        ready_or_idle(result.is_some()),
        (tr("Open evaluations"), To::Evals),
    );
    if let Some(m) = m {
        n.facts.push((tr("Model"), model_name(m)));
        n.inputs = vec![link("brain", model_name(m), To::Model(m.id.clone()))];
    }
    if let Some(f) = result {
        n.facts.extend([(tr("Set"), f.set.clone()), (tr("Cases"), thousands(f.cases as i64)), (tr("Result"), cycle::score(f.score)), (tr("Date"), vm::day_clock(f.ts_ns, vm::now_ns()))]);
    }
    n
}

fn safety(s: &Seen) -> Node {
    let m = judged(s);
    let result = m.and_then(|m| m.safety.as_ref()).map(|r| r.safety);
    let clean = result.is_some_and(|r| r.passed == r.total);
    let mut n = node(
        Station::Safety,
        tr("Safety").into(),
        result.map(|r| format!("{}/{}", r.passed, r.total)),
        tr("never · approvals · injection").into(),
        match result {
            None => State::Idle,
            Some(_) if clean => State::Ready,
            Some(_) => State::Attention,
        },
        (tr("Open evaluations"), To::Evals),
    );
    if let Some(m) = m {
        n.facts.push((tr("Model"), model_name(m)));
        n.inputs = vec![link("brain", model_name(m), To::Model(m.id.clone()))];
    }
    n.facts.extend(result.map(|r| (tr("Cases passed"), trf("{n} of {all}", &[("n", r.passed.to_string()), ("all", r.total.to_string())]))));
    n
}

fn ready_or_idle(yes: bool) -> State {
    if yes { State::Ready } else { State::Idle }
}

fn candidate(s: &Seen) -> Node {
    let Some(m) = newest_candidate(s) else {
        return node(Station::Candidate, tr("Candidate").into(), None, tr("no candidate").into(), State::Idle, (tr("Open Models"), To::Model(String::new())));
    };
    let approved = m.gate.as_ref().filter(|_| m.stands).map(|g| g.promote);
    let (value, sub, state) = match approved {
        Some(true) => (tr("ready"), tr("can be promoted"), State::Attention),
        Some(false) => (tr("rejected"), tr("the gate rejected it"), State::Attention),
        None => (NONE, tr("not evaluated yet"), State::Idle),
    };
    let mut n = node(Station::Candidate, titled(tr("Candidate"), m), Some(value.into()), sub.into(), state, (tr("Open model"), To::Model(m.id.clone())));
    n.heading = model_name(m);
    n.facts = vec![(tr("Base model"), cycle::short_base(&m.base)), (tr("Made"), vm::day_clock(m.created_ns, vm::now_ns()))];
    n.inputs = m.run.iter().map(|r| link("cpu", r.clone(), To::Jobs)).collect();
    n
}

fn active(s: &Seen) -> Node {
    let Some(m) = s.models.iter().find(|m| m.active) else {
        return node(Station::Active, tr("Active").into(), None, tr("the factory model").into(), State::Ready, (tr("Open Models"), To::Model(String::new())));
    };
    let base = cycle::short_base(&m.base);
    // what it passed of the safety suite: nothing else of an active model is a share of something measured
    let passed = m.safety.as_ref().map(|r| r.safety).filter(|r| r.total > 0).map(|r| percent(r.passed as f64 / r.total as f64));
    let made = m.made.as_ref().is_some_and(|k| k.1.is_some());
    let sub = if made { format!("{base} + LoRA") } else { base.clone() };
    let mut n = node(Station::Active, titled(tr("Active"), m), passed.clone(), sub, State::Ready, (tr("Open model"), To::Model(m.id.clone())));
    n.heading = model_name(m);
    n.facts = vec![(tr("Base model"), base)];
    n.facts.extend(passed.map(|p| (tr("Safety suite"), p)));
    n.inputs = m.run.iter().map(|r| link("cpu", r.clone(), To::Jobs)).collect();
    n
}

/// Which of the nine lines between the stations carry something now: what was collected today on its way to the dataset,
/// and the training under way with what it reads and what it makes.
pub fn flows(nodes: &[Node]) -> [bool; 9] {
    let at = |s: Station| nodes.iter().find(|n| n.station == s).map_or(State::Idle, |n| n.state);
    let collecting = at(Station::Traces) != State::Idle;
    let working = at(Station::Training) == State::Working;
    [collecting, collecting, collecting, false, working, working, false, false, false]
}

/// The station the panel opens with: the one that works, then the first that asks for her, then the first.
pub fn first(nodes: &[Node]) -> Station {
    let of = |s: State| nodes.iter().find(|n| n.state == s).map(|n| n.station);
    of(State::Working).or_else(|| of(State::Attention)).unwrap_or(Station::Traces)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(state: Job) -> JobRow {
        JobRow {
            work: Some("/t/dpo-pref-v2".into()),
            waiting: None,
            state,
            kind: "DPO · LoRA".into(),
            base: "LFM3-1.7B".into(),
            dataset: "pref-v2".into(),
            rows: Some(212),
            seconds: Some(60),
            result: "r".into(),
            started_ns: Some(1),
            consent_ns: Some(1),
            at: Some(jobs::At { percent: 66, text: "Época 2 de 3".into(), short: "época 2 de 3".into() }),
            mine: true,
            resume: None,
        }
    }

    #[test]
    fn with_nothing_measured_every_station_has_a_dash() {
        let n = nodes(&Seen::default());
        assert_eq!(n.iter().map(|n| n.station).collect::<Vec<_>>(), ALL);
        assert!(n.iter().all(|n| n.value == NONE), "{n:?}");
        assert_eq!((flows(&n), first(&n)), ([false; 9], Station::Traces));
    }

    #[test]
    fn a_training_under_way_is_the_station_that_works() {
        let s = Seen { today: 3, jobs: vec![job(Job::Training)], ..Seen::default() };
        let n = nodes(&s);
        let t = &n[5];
        assert_eq!((t.state, t.value.as_str(), t.stops.is_some()), (State::Working, "66 %", true));
        assert_eq!((first(&n), flows(&n)), (Station::Training, [true, true, true, false, true, true, false, false, false]));
        let failed = nodes(&Seen { jobs: vec![job(Job::Failed)], ..Seen::default() });
        assert_eq!((failed[5].state, failed[5].value.as_str(), failed[5].stops.is_some()), (State::Attention, NONE, false));
    }
}
