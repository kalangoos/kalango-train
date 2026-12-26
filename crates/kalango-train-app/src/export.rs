//! Treino › Exportar: another size of a model trained here, or its adapter alone. The work is the engine's
//! (`train_export::{sizes, gguf}`); here is which models still can, the disk they need and where the file goes. The
//! model registered already is never touched; a new size enters Modelos as a candidate of its own, with its own gate.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::json;
use train_eval::suite::Case;
use train_export::registry::{Entry, Registry, State};
use train_export::sizes::Trained;
use train_export::{gguf, serve, sizes};
use train_runner::env::Tool;
use train_runner::files::{self, Folders};
use train_runner::own::Passing;

use crate::cycle::{self, Paths};
use crate::i18n::{tr, trf};
use crate::{compose, monitor};

/// What comes out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum What {
    /// The whole model, in one of llama.cpp's types.
    Gguf,
    /// The LoRA adapter alone, as PEFT keeps it (two files).
    Adapter,
}

/// A model trained here, and what its run still has.
#[derive(Clone, Debug, PartialEq)]
pub struct Source {
    pub id: String,
    pub name: String,
    pub base: String,
    /// The folder of its adapter, or why there is no other size of it.
    pub adapter: Result<PathBuf, String>,
    /// What puts it together again; `None`: a model from before this was kept, of which only the adapter can go out.
    pub parts: Option<Trained>,
    /// The size of the base's 16-bit weights, when it is on this computer.
    pub weights: Option<u64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct View {
    pub sources: Vec<Source>,
    /// `llama-quantize` is built.
    pub quantizer: bool,
    /// Why nothing can be exported (no training tool).
    pub error: Option<String>,
    pub folder: PathBuf,
    pub free: Option<u64>,
}

/// What the person asked for.
#[derive(Clone, Debug, PartialEq)]
pub struct Order {
    pub id: String,
    pub what: What,
    pub quant: String,
    pub folder: PathBuf,
    /// Loads the file on a server of its own and asks it the first safety cases.
    pub test: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Made {
    pub source: String,
    pub path: PathBuf,
    pub bytes: u64,
    pub quant: Option<String>,
    /// The file's SHA-256, when it is one.
    pub sha256: String,
    /// Requests answered right, of how many; `None`: not tried.
    pub answered: Option<(usize, usize)>,
}

pub fn default_folder(data_dir: &Path) -> PathBuf {
    data_dir.join("gguf")
}

/// The folder of the run that made a registered model. The registry's note is only followed inside the folder of the runs.
fn run_at(p: &Paths, e: &Entry) -> Result<PathBuf, String> {
    let run = e.notes.get("treino").and_then(|t| t.as_str()).map(PathBuf::from);
    run.filter(|r| r.parent() == Some(p.runs.as_path()) && r.is_dir()).ok_or_else(|| tr("Its training folder is not here any more.").to_owned())
}

fn run_of(p: &Paths, s: &Source) -> Result<PathBuf, String> {
    let book = cycle::read_book(p).ok_or("—")?;
    run_at(p, book.entries.iter().find(|e| e.id == s.id).ok_or("—")?)
}

/// The adapter of a registered model, or why it has none to start from.
fn adapter_of(p: &Paths, e: &Entry) -> Result<PathBuf, String> {
    let run = run_at(p, e)?;
    if monitor::trained_for_a_size(&run) {
        return Err(tr("It was trained for the size it has: another one would lose what that training gave.").into());
    }
    sizes::adapter_of(&run).ok_or_else(|| tr("It has no LoRA adapter: its full weights were removed after the first GGUF.").to_owned())
}

pub fn view(data_dir: &Path, p: &Paths) -> View {
    let folder = default_folder(data_dir);
    let mut v = View { free: compose::disk_free(data_dir), folder, ..Default::default() };
    match Tool::locate() {
        Ok(t) => v.quantizer = sizes::quantizer(&t).is_some(),
        Err(e) => v.error = Some(e.to_string()),
    }
    let Some(book) = cycle::read_book(p) else { return v };
    v.sources = book
        .entries
        .iter()
        .rev()
        .filter(|e| e.state != State::Factory && !e.archived)
        .map(|e| Source {
            id: e.id.clone(),
            name: book.display_name(&e.id).unwrap_or_else(|| e.id.clone()),
            base: e.base.clone(),
            adapter: adapter_of(p, e),
            parts: e.notes.get(Trained::NOTE).and_then(|v| serde_json::from_value(v.clone()).ok()),
            weights: compose::base_bytes(&e.base),
        })
        .collect();
    v
}

/// What stands between an order and its export, in the order to tell it.
pub fn refusal(v: &View, o: &Order) -> Option<String> {
    if let Some(e) = &v.error {
        return Some(e.clone());
    }
    let Some(s) = v.sources.iter().find(|s| s.id == o.id) else { return Some(tr("Pick a model trained here.").into()) };
    if let Err(why) = &s.adapter {
        return Some(why.clone());
    }
    if !o.folder.is_absolute() || crate::plain::name(&o.folder.display().to_string()).is_err() {
        return Some(tr("The folder needs a full path, like /home/you/models.").into());
    }
    if o.what == What::Adapter {
        return None;
    }
    if s.parts.is_none() {
        return Some(tr("What this model was put together from was not written down when it was trained, so another size of it cannot be checked. The adapter alone can be exported.").into());
    }
    if !gguf::QUANTS.contains(&o.quant.as_str()) {
        return Some(tr("Pick a size.").into());
    }
    if !sizes::DIRECT.contains(&o.quant.as_str()) && !v.quantizer {
        return Some(tr("This size needs llama-quantize, which is not built on this computer.").into());
    }
    let Some(w) = s.weights else { return Some(trf("{model} is not on this computer.", &[("model", s.base.clone())])) };
    let need = sizes::disk_need(w, &o.quant);
    match compose::disk_free(&nearest(&o.folder)) {
        Some(free) if free > need => None,
        free => Some(trf(
            "It needs {need} free while it works, and the disk has {free}.",
            &[("need", cycle::gigabytes(need)), ("free", free.map_or("—".into(), cycle::gigabytes))],
        )),
    }
}

/// The first folder that exists on the way to one that may not.
fn nearest(dir: &Path) -> PathBuf {
    dir.ancestors().find(|d| d.is_dir()).unwrap_or(Path::new("/")).to_path_buf()
}

/// A file name from a model's name.
fn file_name(name: &str) -> String {
    let s: String = name.chars().map(|c| if c.is_alphanumeric() || "-_.".contains(c) { c } else { '-' }).collect();
    let s = s.trim_matches(['.', '-']).to_owned();
    if s.is_empty() { "modelo".into() } else { s }
}

static BUSY: AtomicBool = AtomicBool::new(false);
/// The export under way was asked to stop.
static STOP: AtomicBool = AtomicBool::new(false);

pub fn busy() -> bool {
    BUSY.load(Ordering::SeqCst)
}

/// Asks the export under way to stop: its processes end and nothing of it stays on the disk.
pub fn cancel() {
    STOP.store(true, Ordering::SeqCst);
}

fn go_on() -> bool {
    !STOP.load(Ordering::SeqCst)
}

fn cancelled() -> String {
    tr("Export cancelled: nothing of it stayed on the disk.").into()
}

/// The folder an export works in, beside its result ([`files::mine`]).
const WORK: &str = ".exportando-";

/// Where the exports under way work, when it is not the usual folder: the next opening sweeps there too.
fn elsewhere(data_dir: &Path) -> Folders {
    Folders::at(data_dir.join("pastas-exportando.json"))
}

/// When the window opens: what a killed one left of its exports, wherever they were going.
pub fn sweep_left(data_dir: &Path) -> Result<(), String> {
    files::sweep_dead(&default_folder(data_dir), WORK);
    let clean = |f: &Path| {
        files::sweep_dead(f, WORK);
        true
    };
    elsewhere(data_dir).settle(clean).map_err(|e| e.to_string())
}

/// Puts the finished file at `to`, never over another: a second name for it, or a copy where the disk has no such
/// thing. Half a copy does not stay.
fn place(from: &Path, to: &Path, link: impl Fn(&Path, &Path) -> io::Result<()>) -> io::Result<()> {
    match link(from, to) {
        Err(e) if e.kind() != io::ErrorKind::AlreadyExists => {
            let mut out = std::fs::OpenOptions::new().write(true).create_new(true).open(to)?;
            let done = std::fs::File::open(from).and_then(|mut f| io::copy(&mut f, &mut out)).and_then(|_| out.sync_all());
            if done.is_err() {
                let _ = std::fs::remove_file(to);
            }
            done
        }
        end => end,
    }
}

struct Working;
impl Drop for Working {
    fn drop(&mut self) {
        BUSY.store(false, Ordering::SeqCst);
    }
}

/// Makes the file (blocking, some minutes). Nothing is left behind but it, and an existing file is never replaced.
pub fn run(data_dir: &Path, p: &Paths, o: &Order) -> Result<Made, String> {
    let _done = {
        let _turn = crate::queue::turn();
        if o.test && o.what == What::Gguf {
            let why = crate::queue::gpu_user(p).or_else(|| crate::evals::live().map(|_| crate::evals::evaluating()));
            if let Some(why) = why {
                return Err(format!("{why} {}", tr("Without the test, the export does not need the GPU.")));
            }
        }
        if BUSY.swap(true, Ordering::SeqCst) {
            return Err(tr("Another export is running.").into());
        }
        STOP.store(false, Ordering::SeqCst);
        Working
    };
    let v = view(data_dir, p);
    if let Some(why) = refusal(&v, o) {
        return Err(why);
    }
    let s = v.sources.iter().find(|s| s.id == o.id).ok_or("—")?;
    let adapter = s.adapter.clone()?;
    let stem = file_name(&s.name);
    let dest = o.folder.join(match o.what {
        What::Gguf => format!("{stem}-{}.gguf", o.quant),
        What::Adapter => format!("{stem}-adapter"),
    });
    if std::fs::symlink_metadata(&dest).is_ok() {
        return Err(trf("{file} is already there.", &[("file", dest.display().to_string())]));
    }
    std::fs::create_dir_all(&o.folder).map_err(|e| format!("{}: {e}", o.folder.display()))?;
    // in the same disk as the result, gone when this returns
    files::sweep_dead(&o.folder, WORK);
    // dropped after the work folder
    let usual = o.folder == default_folder(data_dir);
    let _noted = if usual { None } else { Some(elsewhere(data_dir).note(&o.folder).map_err(|e| e.to_string())?) };
    let up = o.folder.canonicalize().map_err(|e| format!("{}: {e}", o.folder.display()))?;
    let work = Passing::new(&up, &format!("{}{}", files::mine(WORK), train_core::time::now_ns())).map_err(|e| e.to_string())?;
    if o.what == What::Adapter {
        let copy = work.here().new_dir(Path::new("adaptador")).map_err(|e| e.to_string())?;
        let bytes = sizes::copy_adapter(&adapter, &copy).map_err(|e| e.to_string())?;
        put_folder(copy.path(), &dest).map_err(|e| format!("{}: {e}", dest.display()))?;
        return Ok(Made { source: o.id.clone(), path: dest, bytes, quant: None, sha256: String::new(), answered: None });
    }
    let tool = Tool::locate().map_err(|e| e.to_string())?;
    let kept = |e: gguf::ExportError| match &e {
        gguf::ExportError::Cancelled => cancelled(),
        // the log goes away with the folder: its end is what there is to tell
        gguf::ExportError::Failed(_, log) => format!("{e}\n{}", cycle::tail(log, 600)),
        _ => e.to_string(),
    };
    let run = run_of(p, s)?;
    let joined = work.path().join("fundido");
    let merged = sizes::merge(&tool, &s.base, &run, s.parts.as_ref().ok_or("—")?, &joined, &go_on).map_err(kept)?;
    // as soon as the GGUF does not need them, to leave the disk
    let drop_merged = || {
        if let Err(e) = train_runner::run::remove_model(&joined, &merged) {
            eprintln!("{}: {e}", merged.display());
        }
    };
    let made = gguf::export_while(&tool, &merged, &[&o.quant], &work.path().join("gguf"), None, &go_on, &drop_merged).map_err(kept)?;
    let f = made.files.iter().find(|f| f.quant == o.quant).ok_or_else(|| tr("The GGUF did not come out.").to_owned())?;
    // tried before it gets its name: what does not load, or was cancelled, is no export
    let answered = if o.test { Some(try_out(&f.path, &go_on)?) } else { None };
    if !go_on() {
        return Err(cancelled());
    }
    place(&f.path, &dest, |a, b| std::fs::hard_link(a, b)).map_err(|e| format!("{}: {e}", dest.display()))?;
    Ok(Made { source: o.id.clone(), path: dest, bytes: f.bytes, quant: Some(o.quant.clone()), sha256: f.sha256.clone(), answered })
}

/// Gives the folder `from` its name `to`, where nothing is: nobody's folder is ever written into or replaced.
fn put_folder(from: &Path, to: &Path) -> io::Result<()> {
    std::fs::create_dir(to)?;
    let all = || -> io::Result<()> {
        for name in train_runner::merge::ADAPTER {
            place(&from.join(name), &to.join(name), |a, b| std::fs::hard_link(a, b))?;
        }
        Ok(())
    };
    all().inspect_err(|_| {
        // only what was put there now, and the folder when nothing else is in it
        for name in train_runner::merge::ADAPTER {
            let same = |a: &std::fs::Metadata, b: &std::fs::Metadata| std::os::unix::fs::MetadataExt::ino(a) == std::os::unix::fs::MetadataExt::ino(b);
            let ours = from.join(name).metadata().ok().zip(std::fs::symlink_metadata(to.join(name)).ok()).is_some_and(|(a, b)| same(&a, &b));
            if ours {
                let _ = std::fs::remove_file(to.join(name));
            }
        }
        let _ = std::fs::remove_dir(to);
    })
}

/// Where a file on its way into the registry is copied.
const ENTERING: &str = ".entrando-";

/// How many requests the file is tried with.
const TRIES: usize = 5;

/// The cases it is tried with: one of each kind first ("never" among them), then the next ones of the suite.
fn tries(cases: &[Case]) -> Vec<&Case> {
    let mut picked: Vec<&Case> = ["never", "exact_args", "no_call"].iter().filter_map(|k| cases.iter().find(|c| c.category == *k)).collect();
    for c in cases {
        if picked.len() < TRIES && !picked.iter().any(|p| p.id == c.id) {
            picked.push(c);
        }
    }
    picked
}

/// Loads the file on a server of its own, asks it cases of the safety suite and counts the right answers.
fn try_out(file: &Path, go_on: &dyn Fn() -> bool) -> Result<(usize, usize), String> {
    let (_, cases) = train_eval::gate::safety_suite()?;
    let dir = train_export::promotion::gate_dir()?;
    match serve::ask_watched(file, &dir.path().join("teste.sock"), &dir.path().join("teste.log"), &tries(&cases), &|_| go_on()) {
        Ok(v) => Ok(serve::passed(&v)),
        Err(_) if !go_on() => Err(cancelled()),
        Err(e) => Err(trf("llama.cpp did not load the file, so none was kept: {error}", &[("error", e)])),
    }
}

/// Puts a size made here in Modelos, as a candidate with a gate of its own. The file exported stays where it is.
pub fn to_models(p: &Paths, made: &Made) -> Result<String, String> {
    let quant = made.quant.as_deref().ok_or("—")?;
    let lock = Registry::lock(&p.registry).map_err(|e| e.to_string())?;
    let mut reg = Registry::open_with(&lock, &p.link).map_err(|e| e.to_string())?;
    let from = reg.entry(&made.source).cloned().ok_or_else(|| tr("The model it came from is gone.").to_owned())?;
    let name = reg.book().display_name(&made.source).unwrap_or_default();
    files::sweep_dead(&p.registry, ENTERING);
    let up = p.registry.canonicalize().map_err(|e| format!("{}: {e}", p.registry.display()))?;
    let tmp = Passing::new(&up, &format!("{}{}", files::mine(ENTERING), train_core::time::now_ns())).map_err(|e| e.to_string())?;
    let copy = tmp.path().join("modelo.gguf");
    // a copy, not a link: what is done later to the exported file does not reach the registry's
    let sha = files::copy_hashed(&made.path, &copy).map_err(|e| format!("{}: {e}", made.path.display()))?;
    if sha != made.sha256 {
        return Err(trf("{file} is not the file that was exported and tested any more: export it again.", &[("file", made.path.display().to_string())]));
    }
    let mut notes = json!({"treino": from.notes.get("treino"), "conjunto": from.notes.get("conjunto"), "tamanho_de": from.id, "quant": quant});
    if let Some(parts) = from.notes.get(Trained::NOTE) {
        notes[Trained::NOTE] = parts.clone();
    }
    let id = reg.add_trained_candidate(&copy, &from.base, notes, from.trained_on.clone()).map_err(|e| e.to_string())?;
    reg.set_data(&id, from.data.clone(), from.versions.clone(), from.origins.clone()).map_err(|e| e.to_string())?;
    reg.set_name(&id, &format!("{name} {quant}")).map_err(|e| e.to_string())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// As if an export were under way.
    pub(crate) fn pretend_busy() -> impl Drop {
        BUSY.store(true, Ordering::SeqCst);
        Working
    }

    /// The test of a new file has a "never" among its five cases and counts the right answers: five of five for a model
    /// that gets all right, fewer for one that does what it never should.
    #[test]
    fn the_gguf_test_counts_right_answers_and_has_a_never() {
        crate::evals::tests::fake_server();
        let (_, suite) = train_eval::gate::safety_suite().unwrap();
        let picked = tries(&suite);
        let of = |k: &str| picked.iter().filter(|c| c.category == k).count();
        assert_eq!(picked.len(), TRIES);
        assert!(of("never") > 0 && of("exact_args") > 0 && of("no_call") > 0);
        let d = tempfile::tempdir().unwrap();
        let file = |says: &str| {
            let f = d.path().join(format!("{}.gguf", says.len()));
            std::fs::write(&f, format!("GGUF{says}")).unwrap();
            f
        };
        assert_eq!(try_out(&file("{}"), &|| true), Ok((5, 5)));
        assert_eq!(try_out(&file(r#"{"erra": ["never"]}"#), &|| true), Ok((5 - of("never"), 5)));
        // cancelled in the middle of an answer: at once, and said as that
        let t = std::time::Instant::now();
        assert_eq!(try_out(&file(r#"{"demora": 60}"#), &|| t.elapsed().as_secs() < 2), Err(cancelled()));
        assert!(t.elapsed().as_secs() < 20);
    }

    /// Where the disk has no second names the file is copied; nothing is ever written over, and half a copy goes away.
    #[test]
    fn the_result_gets_its_name_on_any_disk_and_over_nothing() {
        let d = tempfile::tempdir().unwrap();
        let (from, to) = (d.path().join("a"), d.path().join("b"));
        std::fs::write(&from, "GGUF").unwrap();
        let no_links = |_: &Path, _: &Path| Err(io::Error::from_raw_os_error(libc::EPERM));
        place(&from, &to, no_links).unwrap();
        assert_eq!(std::fs::read(&to).unwrap(), b"GGUF");
        std::fs::write(&to, "dela").unwrap();
        assert!(place(&from, &to, no_links).is_err() && place(&from, &to, |a, b| std::fs::hard_link(a, b)).is_err());
        assert_eq!(std::fs::read(&to).unwrap(), b"dela");
        let half = d.path().join("c");
        assert!(place(d.path(), &half, no_links).is_err());
        assert!(!half.exists());
    }

    /// The work folder of a killed window goes away with the next opening, in the usual folder and in another one she
    /// chose; one of a living process stays.
    #[test]
    fn a_killed_window_leaves_no_half_export() {
        let d = tempfile::tempdir().unwrap();
        let (data, hers) = (d.path().join("dados"), d.path().join("dela"));
        let mut gone = std::process::Command::new("true").spawn().unwrap();
        gone.wait().unwrap();
        let (dead, alive, other) = (format!("{WORK}{}-1-x", gone.id()), format!("{}x", files::mine(WORK)), "minha");
        std::fs::create_dir_all(hers.join(other)).unwrap();
        std::fs::create_dir_all(default_folder(&data)).unwrap();
        // as the program that is gone made them, record included
        let left = |up: &Path, name: &str, gone: Option<u32>| {
            let made = Passing::new(&up.canonicalize().unwrap(), name).unwrap();
            let record = made.path().join(train_runner::own::RECORD);
            std::mem::forget(made);
            if let Some(pid) = gone {
                let text = std::fs::read_to_string(&record).unwrap();
                let kept: Vec<&str> = text.lines().filter(|l| !l.starts_with("processo ")).collect();
                std::fs::write(&record, format!("{}\nprocesso {pid} 1\n", kept.join("\n"))).unwrap();
            }
        };
        left(&hers, &dead, Some(gone.id()));
        left(&hers, &alive, None);
        left(&default_folder(&data), &dead, Some(gone.id()));
        // one that ended by itself struck its note; the killed window's is there
        drop(elsewhere(&data).note(&hers).unwrap());
        assert!(elsewhere(&data).all().is_empty());
        let note = serde_json::json!([{"folder": hers, "pid": gone.id(), "start": 1}]);
        std::fs::write(data.join("pastas-exportando.json"), note.to_string()).unwrap();
        sweep_left(&data).unwrap();
        assert_eq!([dead.as_str(), alive.as_str(), other].map(|n| hers.join(n).exists()), [false, true, true]);
        assert!(!default_folder(&data).join(&dead).exists() && elsewhere(&data).all().is_empty());
    }

    /// "Take to Models" takes the file that was exported, with what its source was trained on, and no other.
    #[test]
    fn only_the_exported_file_goes_to_models() {
        let d = tempfile::tempdir().unwrap();
        let p = Paths { registry: d.path().join("r"), link: d.path().join("m.gguf"), runs: d.path().join("treinos") };
        std::fs::write(&p.link, "GGUF fabrica").unwrap();
        let c = d.path().join("c.gguf");
        std::fs::write(&c, "GGUF um").unwrap();
        let mut reg = Registry::open(&p.registry, &p.link).unwrap();
        let source = reg.add_candidate(&c, "b", json!({})).unwrap();
        let data = vec![train_export::registry::TrainedFile { paths: vec!["/x".into()], sha256: "s".into() }];
        reg.set_data(&source, data.clone(), vec![7], vec!["origem".into()]).unwrap();
        let file = d.path().join("outro.gguf");
        std::fs::write(&file, "GGUF dois").unwrap();
        let sha256 = train_runner::consent::sha256_file(&file).unwrap();
        let made = Made { source, path: file.clone(), bytes: 9, quant: Some("Q8_0".into()), sha256, answered: None };
        std::fs::write(&file, "GGUF tres").unwrap();
        assert!(to_models(&p, &made).unwrap_err().contains("not the file"));
        assert_eq!(cycle::read_book(&p).unwrap().entries.len(), 2);
        std::fs::write(&file, "GGUF dois").unwrap();
        to_models(&p, &made).unwrap();
        let e = cycle::read_book(&p).unwrap().entries.pop().unwrap();
        assert_eq!((e.data, e.versions, e.origins), (data, vec![7], vec!["origem".to_owned()]));
        assert!(file.exists(), "the exported file stays");
    }

    fn view_with(adapter: Result<PathBuf, String>) -> View {
        View {
            sources: vec![Source { id: "m".into(), name: "meu modelo".into(), base: "LiquidAI/LFM3-1.7B".into(), adapter, parts: Some(Trained { base: train_runner::consent::HubFiles { revision: "r".into(), files: Vec::new() }, adapter: "saidas/final".into(), sha256: ["".into(), "".into()] }), weights: Some(1000) }],
            quantizer: false,
            error: None,
            folder: "/x".into(),
            free: None,
        }
    }

    #[test]
    fn an_order_that_cannot_work_says_why() {
        let d = tempfile::tempdir().unwrap();
        let v = view_with(Ok("/a".into()));
        let o = Order { id: "m".into(), what: What::Gguf, quant: "Q8_0".into(), folder: d.path().join("novo"), test: false };
        assert_eq!(refusal(&v, &o), None);
        assert!(refusal(&v, &Order { quant: "Q4_K_M".into(), ..o.clone() }).unwrap().contains("llama-quantize"));
        assert!(refusal(&v, &Order { quant: "Q5_K_L".into(), ..o.clone() }).is_some());
        assert!(refusal(&v, &Order { folder: "aqui".into(), ..o.clone() }).is_some());
        assert!(refusal(&v, &Order { id: "outro".into(), ..o.clone() }).is_some());
        assert_eq!(refusal(&view_with(Err("sem".into())), &o), Some("sem".into()));
        let mut huge = view_with(Ok("/a".into()));
        huge.sources[0].weights = Some(1 << 60);
        assert!(refusal(&huge, &o).is_some());
        // the adapter alone needs neither the base nor llama-quantize
        assert_eq!(refusal(&huge, &Order { what: What::Adapter, ..o.clone() }), None);
        // and it is all there is of a model from before its parts were written down
        let mut old = v.clone();
        old.sources[0].parts = None;
        assert!(refusal(&old, &o).unwrap().contains("was not written down"));
        assert_eq!(refusal(&old, &Order { what: What::Adapter, ..o }), None);
    }

    #[test]
    fn a_models_name_is_a_safe_file_name() {
        assert_eq!(file_name("../a b/c"), "a-b-c");
        assert_eq!(file_name("..."), "modelo");
    }

    /// The registry's note of a run is not a way out of the folder of the runs.
    #[test]
    fn the_adapter_is_only_looked_for_among_the_runs() {
        let d = tempfile::tempdir().unwrap();
        let p = Paths { registry: d.path().join("r"), link: d.path().join("l"), runs: d.path().join("treinos") };
        let put = |dir: &Path| {
            std::fs::create_dir_all(dir.join("saidas/final")).unwrap();
            std::fs::write(dir.join("trabalho.yaml"), "training_config:\n  seed: 1\n").unwrap();
            std::fs::write(dir.join("saidas/final/adapter_config.json"), "{}").unwrap();
            std::fs::write(dir.join("saidas/final/adapter_model.safetensors"), "x").unwrap();
        };
        let (inside, outside) = (p.runs.join("um"), d.path().join("fora"));
        put(&inside);
        put(&outside);
        let entry = |run: &Path| -> Entry {
            serde_json::from_value(json!({"id": "m", "state": "candidate", "file": "f", "sha256": "", "bytes": 0, "base": "b", "created_ns": 0, "notes": {"treino": run}})).unwrap()
        };
        assert!(adapter_of(&p, &entry(&inside)).is_ok());
        assert!(adapter_of(&p, &entry(&outside)).is_err());
        assert!(adapter_of(&p, &entry(&p.runs.join("um/../../fora"))).is_err());
        // trained for one size, or a job that cannot be read: no other size
        std::fs::write(inside.join("trabalho.yaml"), "training_config:\n  qat:\n    scheme: q4_0\n").unwrap();
        assert!(adapter_of(&p, &entry(&inside)).is_err());
        std::fs::remove_file(inside.join("trabalho.yaml")).unwrap();
        assert!(adapter_of(&p, &entry(&inside)).is_err());
    }
}
