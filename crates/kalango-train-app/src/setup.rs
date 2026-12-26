//! Ajustes › Ambiente: what the page says about the training environment. The engine is `train-setup`; this turns what it
//! answers into one state of the page and keeps the installation that runs, whatever page is open.
//!
//! [`start`] is the only way to the engine's `install`, and only the click on the page's button calls it: the person
//! reads the plan there. No message, tool or command line of the window reaches it.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use train_setup::fetch::Failure;
use train_runner::own::Kept;
use train_setup::install::{Blocker, Event, Plan, Setup, SetupError, Status, Step};

use crate::i18n::{tr, trf};

/// Why the last installation ended before its end.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stop {
    Canceled,
    Network,
    Hash(String),
    Http(String, u16),
    Host(String),
    NotTrained,
    /// Another window or the command line is installing.
    Busy,
    /// The list changed under the person: the plan has to be read again.
    OtherPlan,
    /// Root, no card…: the page says it by itself when it looks again.
    Blocked,
    Disk,
    Other(String),
}

impl From<SetupError> for Stop {
    fn from(e: SetupError) -> Stop {
        match e {
            SetupError::Canceled => Stop::Canceled,
            SetupError::Busy => Stop::Busy,
            SetupError::OtherPlan => Stop::OtherPlan,
            SetupError::Proof(_) => Stop::NotTrained,
            SetupError::Blocked(Blocker::Disk { .. }) | SetupError::Step(Failure::Disk) => Stop::Disk,
            SetupError::Blocked(_) => Stop::Blocked,
            SetupError::Step(Failure::Network(_)) => Stop::Network,
            SetupError::Step(Failure::Hash(name)) => Stop::Hash(name),
            SetupError::Step(Failure::Http(name, code)) => Stop::Http(name, code),
            SetupError::Step(Failure::Host(name, _)) => Stop::Host(name),
            // the engine's own sentence: what it found, or that it does not install nor remove yet
            e => Stop::Other(e.to_string()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum State {
    Checking,
    Absent,
    Installing { step: u8, done: u64, total: u64 },
    /// Another program is installing.
    Elsewhere,
    Stopped(Stop),
    NoSpace { needed: u64, free: u64 },
    /// This version (or, if not, this computer) cannot install it, and why.
    Unavailable { why: String, version: bool },
    Ready,
    /// Files that changed; 0 when a whole part is missing.
    Changed(usize),
    Old,
}

impl State {
    /// The page ends in "Instalar" with the sentence about the licences.
    pub fn asks(&self) -> bool {
        matches!(self, State::Absent | State::NoSpace { .. } | State::Unavailable { .. })
    }

    /// The environment is there: the page shows what it is instead of what would be fetched.
    pub fn installed(&self) -> bool {
        matches!(self, State::Ready | State::Changed(_) | State::Old)
    }
}

/// The figures of the page, from the plan and the list of the installer.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Figures {
    pub packages: usize,
    /// Still to fetch, by what it is.
    pub fetch_packages: u64,
    pub fetch_model: u64,
    pub fetch_python: u64,
    /// Fetched by an installation that stopped.
    pub fetched: u64,
    pub needed: u64,
    pub free: u64,
    /// Taken by the environment and by the model.
    pub installed: u64,
    pub model_bytes: u64,
    pub model: String,
    pub python: String,
    pub nvidia: Vec<String>,
    pub nvidia_bytes: u64,
    /// Name (with its version) and licence of each part.
    pub licenses: Vec<(String, String)>,
    pub hosts: Vec<String>,
    pub root: PathBuf,
}

impl Figures {
    pub fn fetch(&self) -> u64 {
        self.fetch_packages + self.fetch_model + self.fetch_python
    }

    pub fn license_of(&self, name: &str) -> &str {
        self.licenses.iter().find(|(n, _)| n == name).map_or("", |(_, l)| l)
    }
}

/// What the page knows after looking.
#[derive(Clone, Debug)]
pub struct Seen {
    pub state: State,
    pub figures: Figures,
    /// What the person accepts. `None` in the captures, which install nothing.
    pub plan: Option<Plan>,
}

/// The one state, from what was found. What stops an installation comes before how the last one ended.
pub fn state_of(status: &Status, blockers: &[Blocker], to_fetch: u64, fetched: u64, busy: bool, last: Option<Stop>) -> State {
    if busy {
        return State::Elsewhere;
    }
    if *status == Status::Ready && to_fetch == 0 {
        return State::Ready;
    }
    if let Some(b) = blockers.iter().find(|b| !matches!(b, Blocker::Disk { .. })) {
        return State::Unavailable { why: why(b), version: *b == Blocker::Unconfirmed };
    }
    if let Some(Blocker::Disk { needed, free }) = blockers.iter().find(|b| matches!(b, Blocker::Disk { .. })) {
        return State::NoSpace { needed: *needed, free: *free };
    }
    match last {
        // these say nothing that the look just made does not say better
        None | Some(Stop::Busy | Stop::OtherPlan | Stop::Blocked | Stop::Disk) => {}
        Some(stop) => return State::Stopped(stop),
    }
    match status {
        Status::Broken(files) => State::Changed(files.len()),
        Status::Old => State::Old,
        Status::Ready => State::Changed(0),
        Status::Absent if fetched > 0 => State::Stopped(Stop::Canceled),
        Status::Absent => State::Absent,
    }
}

pub fn why(b: &Blocker) -> String {
    match b {
        Blocker::Root => tr("The environment belongs to a person: do not open Kalango Train as root.").into(),
        Blocker::NoGpu => tr("This computer has no NVIDIA graphics card, and training only runs on one.").into(),
        Blocker::NoDriver => tr("There is an NVIDIA card, but its driver is not installed or not working.").into(),
        Blocker::Kernel(what) => trf("This system cannot isolate the training: {what}", &[("what", what.clone())]),
        Blocker::Unconfirmed => tr("This version's Python was not checked against the official release yet.").into(),
        Blocker::System(dir) => trf("System files are missing in {folder}.", &[("folder", dir.display().to_string())]),
        Blocker::Disk { .. } => String::new(),
    }
}

pub fn figures(setup: &Setup, plan: &Plan) -> Figures {
    let by: BTreeMap<&str, u64> = plan.downloads.iter().map(|(h, n)| (h.as_str(), *n)).collect();
    let at = |host: &str| by.get(host).copied().unwrap_or(0);
    let m = &setup.manifest;
    Figures {
        packages: m.wheels.len(),
        fetch_packages: by.iter().filter(|(h, _)| !matches!(**h, "huggingface.co" | "github.com")).map(|(_, n)| n).sum(),
        fetch_model: at("huggingface.co"),
        fetch_python: at("github.com"),
        fetched: setup.fetched(),
        needed: plan.needed,
        free: plan.free,
        installed: plan.installed,
        model_bytes: plan.model,
        model: m.models.first().map(|m| m.id.clone()).unwrap_or_default(),
        python: m.python.version.clone(),
        nvidia: plan.nvidia.clone(),
        nvidia_bytes: m.wheels.iter().filter(|w| w.nvidia()).map(|w| w.size).sum(),
        licenses: plan.licenses.clone(),
        hosts: plan.downloads.iter().map(|(h, _)| h.clone()).collect(),
        root: setup.root.clone(),
    }
}

/// Looks at the whole environment. The plan hashes every file that is there (tens of seconds): never on the window's
/// thread. The quick status is enough next to it.
pub fn look(setup: &Setup) -> Seen {
    let (status, plan, busy) = (setup.status(false), setup.plan(), setup.busy());
    let figures = figures(setup, &plan);
    let last = last().lock().unwrap_or_else(PoisonError::into_inner).clone();
    Seen { state: state_of(&status, &plan.blockers, plan.download(), figures.fetched, busy, last), figures, plan: Some(plan) }
}

/// The installation under way.
#[derive(Default)]
pub struct Job {
    cancel: AtomicBool,
    now: Mutex<(u8, u64, u64)>,
    over: AtomicBool,
}

impl Job {
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn state(&self) -> State {
        let (step, done, total) = *self.now.lock().unwrap_or_else(PoisonError::into_inner);
        State::Installing { step, done, total }
    }
}

static JOB: Mutex<Option<Arc<Job>>> = Mutex::new(None);

fn last() -> &'static Mutex<Option<Stop>> {
    static LAST: Mutex<Option<Stop>> = Mutex::new(None);
    &LAST
}

/// What the last removal or repair left here, with the reason, until the person says she read it.
static KEPT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());

pub fn kept() -> Vec<Kept> {
    KEPT.lock().unwrap_or_else(PoisonError::into_inner).clone()
}

pub fn keep(list: Vec<Kept>) {
    *KEPT.lock().unwrap_or_else(PoisonError::into_inner) = list;
}

/// Removes the environment, never the model. Gone is what the engine finds afterwards, not an empty list.
pub fn remove(setup: &Setup) -> Result<(), Stop> {
    keep(setup.remove(false)?);
    match setup.status(false) {
        Status::Absent => Ok(()),
        _ => Err(Stop::Other(tr("part of it is still there").to_owned())),
    }
}

/// The installation of this window, while it runs.
pub fn running() -> Option<Arc<Job>> {
    JOB.lock().unwrap_or_else(PoisonError::into_inner).clone().filter(|j| !j.over.load(Ordering::Acquire))
}

/// The person read `plan` and pressed the button: installs, on a thread of its own. `who` is written with the time.
pub fn start(setup: Setup, plan: &Plan, who: &str) {
    let mut place = JOB.lock().unwrap_or_else(PoisonError::into_inner);
    if place.as_ref().is_some_and(|j| !j.over.load(Ordering::Acquire)) {
        return;
    }
    let job = Arc::new(Job::default());
    *job.now.lock().unwrap_or_else(PoisonError::into_inner) = (1, 0, plan.download());
    *place = Some(job.clone());
    *last().lock().unwrap_or_else(PoisonError::into_inner) = None;
    let accepted = plan.accept(who);
    std::thread::spawn(move || {
        let mut say = |e: Event| {
            let mut now = job.now.lock().unwrap_or_else(PoisonError::into_inner);
            match e {
                Event::Step(s) => now.0 = place_of(s),
                Event::Bytes { done, total } => (now.1, now.2) = (done, total),
                Event::Stayed(list) => keep(list),
            }
        };
        let end = setup.install(&accepted, &job.cancel, &mut say);
        *last().lock().unwrap_or_else(PoisonError::into_inner) = end.err().map(Stop::from);
        job.over.store(true, Ordering::Release);
    });
}

fn place_of(s: Step) -> u8 {
    match s {
        Step::Checking => 1,
        Step::Downloading => 2,
        Step::Installing => 3,
        Step::Proving => 4,
    }
}

/// `6,58 GB`: the page adds these up, so two places and always the same unit.
pub fn gb(n: u64) -> String {
    format!("{} GB", crate::cycle::decimal(n as f64 / 1e9, 2))
}

/// For the space: one place, what is needed rounded up and what there is rounded down.
pub fn space(n: u64, needed: bool) -> String {
    let tenths = n as f64 / 1e8;
    format!("{} GB", crate::cycle::decimal(if needed { tenths.ceil() } else { tenths.floor() } / 10.0, 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_state_from_what_was_found() {
        let disk = Blocker::Disk { needed: 20, free: 5 };
        let s = |st: &Status, b: &[Blocker], fetch, had, last| state_of(st, b, fetch, had, false, last);
        assert_eq!(s(&Status::Absent, &[], 9, 0, None), State::Absent);
        assert_eq!(s(&Status::Absent, &[], 9, 3, None), State::Stopped(Stop::Canceled));
        assert_eq!(s(&Status::Absent, &[], 9, 3, Some(Stop::Network)), State::Stopped(Stop::Network));
        assert_eq!(
            s(&Status::Absent, std::slice::from_ref(&disk), 9, 3, Some(Stop::Network)),
            State::NoSpace { needed: 20, free: 5 }
        );
        // what cannot be helped by making room is said first
        assert!(matches!(s(&Status::Absent, &[disk, Blocker::NoGpu], 9, 0, None), State::Unavailable { version: false, .. }));
        assert!(matches!(s(&Status::Absent, &[Blocker::Unconfirmed], 9, 0, None), State::Unavailable { version: true, .. }));
        // a computer that lost its card keeps its environment
        assert_eq!(s(&Status::Ready, &[Blocker::NoGpu], 0, 0, None), State::Ready);
        // the environment is whole and the model is not there
        assert_eq!(s(&Status::Ready, &[], 4, 0, None), State::Changed(0));
        assert_eq!(s(&Status::Broken(vec!["a".into(), "b".into()]), &[], 4, 0, None), State::Changed(2));
        assert_eq!(s(&Status::Old, &[], 4, 0, Some(Stop::OtherPlan)), State::Old);
        assert_eq!(state_of(&Status::Absent, &[], 9, 3, true, None), State::Elsewhere);
    }

    #[test]
    fn each_failure_has_its_own_card() {
        assert_eq!(Stop::from(SetupError::Step(Failure::Network("x".into()))), Stop::Network);
        assert_eq!(Stop::from(SetupError::Step(Failure::Http("p".into(), 403))), Stop::Http("p".into(), 403));
        assert_eq!(Stop::from(SetupError::Step(Failure::Host("p".into(), "onde".into()))), Stop::Host("p".into()));
        assert_eq!(Stop::from(SetupError::Blocked(Blocker::Disk { needed: 1, free: 0 })), Stop::Disk);
        assert_eq!(Stop::from(SetupError::Proof("x".into())), Stop::NotTrained);
    }

    #[test]
    fn the_real_list_gives_the_figures_of_the_design() {
        let d = tempfile::tempdir().unwrap();
        let mut setup = Setup::system();
        (setup.root, setup.hub) = (d.path().join("ambiente"), d.path().join("hub"));
        let f = figures(&setup, &setup.plan());
        assert_eq!((f.packages, f.nvidia.len(), f.model.as_str(), f.python.as_str()), (136, 16, "LiquidAI/LFM3-1.7B", "3.12.13"));
        assert_eq!([f.fetch_packages, f.fetch_model, f.fetch_python, f.fetch()].map(|n| n / 10_000_000), [307, 347, 3, 657]);
        assert!(f.needed > f.fetch() + f.installed, "{}", f.needed);
        assert_eq!(f.license_of("LiquidAI/LFM3-1.7B"), "LFM Open License v1.0");
    }

    #[test]
    fn space_is_rounded_to_the_safe_side() {
        assert!(space(14_610_000_000, true).contains('7'));
        assert!(space(14_690_000_000, false).contains('6'));
    }

    /// Nothing but the person's click installs: the plan is accepted here only, and `start` is called from that button
    /// only. A tool of an agent, a queue or a start of the app that reached either would show up in this list.
    #[test]
    fn only_the_click_installs() {
        fn files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for e in std::fs::read_dir(dir).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() { files(&p, out) } else if p.extension().is_some_and(|x| x == "rs") { out.push(p) }
            }
        }
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut all = Vec::new();
        files(&root, &mut all);
        let uses = |what: &str| -> Vec<(String, usize)> {
            let mut v: Vec<_> = all
                .iter()
                .filter_map(|p| {
                    let text = std::fs::read_to_string(p).unwrap();
                    let code = text.split("#[cfg(test)]\nmod tests").next().unwrap_or_default();
                    let n = code.lines().filter(|l| !l.trim_start().starts_with("//") && l.contains(what)).count();
                    (n > 0).then(|| (p.strip_prefix(&root).unwrap().display().to_string(), n))
                })
                .collect();
            v.sort();
            v
        };
        assert_eq!(uses("setup::start("), [("ui/environment.rs".to_owned(), 1)]);
        assert_eq!(uses(".install(&"), [("setup.rs".to_owned(), 1)]);
        let page = std::fs::read_to_string(root.join("ui/environment.rs")).unwrap();
        let click = page.find("b.connect_clicked(move |b| {").unwrap();
        assert!(click < page.find("setup::start(").unwrap());
    }
}
