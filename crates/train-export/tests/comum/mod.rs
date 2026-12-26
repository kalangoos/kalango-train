//! Helpers shared by the GPU tests: curation into a store as a person would do it, the run report, folders.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::Value;
use train_core::privacy::{ApprovalOrigin, Candidate, Item, ItemContent, ItemMeta, PersonApproval, TaintDecision};
use train_core::provenance::{Provenance, Taint};
use train_curate::PiiScrubber;
use train_curate::convert::Message;
use train_store::Store;

pub fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A GPU test runs only with `KALANGO_TRAIN_GPU=1`. Asked for (`--ignored`) without it, it FAILS with the reason:
/// a test that did not run never shows up as passed.
pub fn require_gpu() {
    if std::env::var("KALANGO_TRAIN_GPU").as_deref() != Ok("1") {
        panic!("PULADO: este teste usa a GPU de verdade; defina KALANGO_TRAIN_GPU=1. NÃO passou, não rodou.");
    }
}

/// The frontier keys for the gate's judge: the real file (`~/.config/kalango/fronteira.env`) only when
/// `KALANGO_TRAIN_JUIZ_PAGO=1` says a paid judge may run; otherwise none (the judge layer says PULADO).
pub fn judge_keys() -> Result<train_eval::frontier::Keys, train_eval::frontier::FrontierError> {
    if std::env::var("KALANGO_TRAIN_JUIZ_PAGO").as_deref() == Ok("1") {
        train_eval::frontier::Keys::load()
    } else {
        eprintln!("juiz de fronteira: sem KALANGO_TRAIN_JUIZ_PAGO=1, o arquivo de chaves não é lido (o juiz fica PULADO)");
        Ok(train_eval::frontier::Keys::default())
    }
}

pub fn now_ns() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as i64
}

pub fn home() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap())
}

pub fn person() -> PersonApproval {
    // the person here is the test's operator approving invented data; the screens and the CLI make the real one
    PersonApproval::for_tests("ciclo-1 (dados sintéticos do teste)", now_ns(), ApprovalOrigin::InteractiveCli).unwrap()
}

pub struct Report {
    pub path: PathBuf,
    pub v: serde_json::Map<String, Value>,
    pub t0: Instant,
}

impl Report {
    pub fn put(&mut self, k: &str, v: Value) {
        eprintln!("== {k} ({:.0} s): {}", self.t0.elapsed().as_secs_f64(), serde_json::to_string(&v).unwrap().chars().take(600).collect::<String>());
        self.v.insert(k.into(), v);
        std::fs::write(&self.path, serde_json::to_string_pretty(&Value::Object(self.v.clone())).unwrap()).unwrap();
    }
}

pub fn item(id: &str, input: String, expected: Option<String>, metadata: Value, split: &str) -> Item<Candidate> {
    let meta = ItemMeta { id: id.into(), source_trace: None, source_obs: None, provenance: Provenance::User, taint: Taint::NONE, split: Some(split.into()) };
    Item::new(meta, ItemContent { input, expected_output: expected, metadata })
}

/// Saves candidates, scrubs them, and the person approves each one through the review queue.
pub fn curate_into(store: &mut Store, version: i64, items: Vec<Item<Candidate>>) -> usize {
    let s = PiiScrubber::new();
    let mut redactions = 0;
    for it in items {
        let id = it.meta().id.clone();
        store.save_candidate(version, &it).unwrap();
        let sc = it.scrub(&s, now_ns()).unwrap();
        redactions += sc.report().redactions as usize;
        store.save_scrubbed(version, &sc).unwrap();
        train_curate::queue::approve(store, &id, person(), TaintDecision::Exclude).unwrap();
    }
    redactions
}

pub fn read_jsonl(p: &Path) -> Vec<Value> {
    std::fs::read_to_string(p).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).unwrap()).collect()
}

pub fn messages(v: &Value) -> Vec<Message> {
    v.as_array().unwrap().iter().map(|m| Message::from_value(m).unwrap()).collect()
}

/// The folder of one GPU test: the one `var` names, which must be new or empty, or a new one in `/dev/shm/kalango-ciclo`.
pub fn run_root(var: &str, name: &str) -> PathBuf {
    let root = std::env::var_os(var).map(PathBuf::from).unwrap_or_else(|| format!("/dev/shm/kalango-ciclo/{name}-{}", now_ns()).into());
    train_runner::own::free(&root).unwrap_or_else(|e| panic!("{var}: {e}"));
    private_dir(&root);
    eprintln!("pasta deste teste: {}", root.display());
    root
}

/// The weights a run left, once measured.
pub fn drop_outputs(work: &Path) {
    train_runner::own::Own::open(work).unwrap().expect("sem registro").delete("saidas").unwrap();
}

/// A run folder the GPU tests own: each missing component is made with a plain `mkdir` at 0700 (never recursive,
/// so nothing is followed); every component must be a real folder, not a link, and owned by root (the system's
/// folders, e.g. `/dev/shm`) or by this user; the last one must be this user's and ends at 0700 whatever the umask.
/// The default run folders are fixed names under `/dev/shm`, so one made in advance by someone else (or a link
/// planted there) is refused instead of reused.
pub fn private_dir(p: &Path) {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
    let me = unsafe { libc::getuid() };
    let p = std::path::absolute(p).unwrap();
    let mut cur = PathBuf::new();
    for comp in p.components() {
        cur.push(comp);
        match std::fs::symlink_metadata(&cur) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                std::fs::DirBuilder::new().mode(0o700).create(&cur).unwrap_or_else(|e| panic!("{}: {e}", cur.display()));
            }
            Err(e) => panic!("{}: {e}", cur.display()),
            Ok(_) => {}
        }
        let md = std::fs::symlink_metadata(&cur).unwrap();
        assert!(md.is_dir() && !md.file_type().is_symlink(), "{} não é uma pasta de verdade (link?): recusado", cur.display());
        assert!(md.uid() == 0 || md.uid() == me, "{} é de outro usuário: recusado", cur.display());
    }
    assert_eq!(std::fs::symlink_metadata(&p).unwrap().uid(), me, "{} não é deste usuário", p.display());
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o700)).unwrap();
}
