//! Which Python of a model's repository may run. liquid-finetune loads every model with `trust_remote_code=True`: the
//! `.py` files next to the weights are executed by the trainer. So they are listed here, per model and revision, with
//! the SHA-256 of the bytes that were read and approved. A file that is missing, changed or not on the list refuses
//! the whole model; there is no general permission.
//!
//! What runs is what was checked: the trainer does not see the Hugging Face cache, only a view of it made for the run
//! ([`private_view`]), with the pinned revision. Code, configuration and tokenizer are copies, hashed again after they
//! are written; only weights (`.safetensors`, which are data) are links, to files whose identity is checked again just
//! before the run ([`View::recheck`]). A link in a local model folder is refused; in the Hugging Face cache, which is
//! made of them, it must stay inside the same repository (or be a large file of the cache's shared store, whose content
//! is then hashed).
//!
//! Pickled weights (`.bin`, `.pt`…), which execute code when loaded, are left out of the view.

use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::output::{Kind, Output};

/// The code of one model at one revision.
#[derive(Clone, Copy, Debug)]
pub struct ModelCode {
    pub repo: &'static str,
    pub revision: &'static str,
    /// Read and approved: (file, SHA-256).
    pub files: &'static [(&'static str, &'static str)],
    /// Needed by the model but not authorized by the person yet. While there is one, the model does not load.
    pub pending: &'static [&'static str],
}

pub const MANIFEST: &[ModelCode] = &[
    ModelCode {
        repo: "LiquidAI/LFM3-1.7B",
        revision: "1da06bec6a819da10b54c67e5c90972b46d81871",
        files: &[
            ("configuration_lfm3.py", "176cced35657aedfea7d7002221360582d1c05fcaca882c21508bc3a73b282e5"),
            ("lfm3_conv.py", "80d4a985382a22774212759248a6b4c737bfbf9c2a47b3dd7f797dda748e4bb4"),
            ("modeling_lfm3.py", "e8cd5254ea99ce6bd731b57b10908c2e8b5010ce8315341f895a38484885eeab"),
        ],
        pending: &[],
    },
    // the two retrieval models (the only LFM2.5 in use, until an LFM3 one exists): one file each, read whole. It only
    // imports torch and Transformers and replaces the attention mask and the convolution of LFM2 by two-way ones
    ModelCode {
        repo: "LiquidAI/LFM2.5-Embedding-350M",
        revision: "650bb3b73b340c6752956e2335c66c981557cc17",
        files: &[("modeling_lfm2_bidirectional.py", "74d29564fa20242e4bbdc3271a88cead12f0b7573d7c4b4017fbe4da80b14893")],
        pending: &[],
    },
    ModelCode {
        repo: "LiquidAI/LFM2.5-ColBERT-350M",
        revision: "9772bdf797255d8693b83e84aa98e9b2d36dd0be",
        files: &[("modeling_lfm2_bidirectional.py", "1bb5a940998b150ee3b7fedd3279435591c586795b091031f4093755fd97afd7")],
        pending: &[],
    },
    ModelCode {
        repo: "LiquidAI/LFM3-VL-2B",
        revision: "f0d0e1df7bbbfad5bee7ea013f07ab1e9045645e",
        files: &[
            ("configuration_lfm3.py", "dd2f4b18eed69f3a303dbf438a5ecd20d6375abad8d1aa62699b3d5294e6a71a"),
            ("configuration_lfm3_vl.py", "ddd68fa327d634db8bbaade1080264dc1206be613db6fbc3521998251a00e2a5"),
            ("image_processing_lfm3_vl.py", "57db0cfa668bf89a6ff898874e1321e78c257d200f25c98e0ea52b30b8740088"),
            ("lfm3_conv.py", "80d4a985382a22774212759248a6b4c737bfbf9c2a47b3dd7f797dda748e4bb4"),
            ("modeling_lfm3.py", "4a676bee2cf184d51a9dacbb9d7c4abae85515a042a920f8e2578b22bba3d6e8"),
            ("modeling_lfm3_vl.py", "a41cbe7242f379808bcc005207ee0d7b1709528966c1e4da46baa7c41827ac79"),
            ("processing_lfm3_vl.py", "d770011e71c8b8e94ea9436d4f6768b42db60c5db70145d47f326f5d76f633f6"),
            ("video_processing_lfm3_vl.py", "9a6b7804c520b59ae6a20bff4814196c187ef5b3ed8c93cbd7d0a9a66c413478"),
        ],
        pending: &[],
    },
];

#[derive(Debug, PartialEq, thiserror::Error)]
pub enum CodeError {
    #[error("{0} não está no cache do Hugging Face ({1})")]
    NotCached(String, PathBuf),
    #[error("{repo} só carrega com código Python que ainda não foi lido nem autorizado: {}", files.join(", "))]
    Pending { repo: String, files: Vec<String> },
    #[error("{0} é um atalho que sai da pasta do modelo")]
    Link(PathBuf),
    #[error("{0} mudou depois de conferido")]
    ChangedAfter(PathBuf),
    #[error("falta o arquivo de código {file} de {repo} (revisão fixada {revision})")]
    Missing { repo: String, revision: String, file: String },
    #[error("o código {0} mudou: SHA-256 {1}, e o autorizado é outro")]
    Changed(PathBuf, String),
    #[error("{0} é código Python que não está na lista autorizada")]
    Unlisted(PathBuf),
    #[error("{0} manda carregar {1:?}, que não está na lista autorizada")]
    AutoMap(PathBuf, String),
    #[error("a pasta do modelo não tem o código Python que a lista autorizada exige ({0})")]
    UnknownFolder(PathBuf),
    #[error("E/S em {0}: {1}")]
    Io(PathBuf, String),
}

fn io(p: &Path, e: impl std::fmt::Display) -> CodeError {
    CodeError::Io(p.to_path_buf(), e.to_string())
}

/// A model whose code was checked: what the run's view is made from.
#[derive(Debug)]
pub struct Verified {
    /// Hub id and revision; none for a local folder.
    pub hub: Option<(String, String)>,
    pub source: PathBuf,
    /// The checked bytes, by file name.
    code: Vec<(String, Vec<u8>)>,
    /// Configuration, tokenizer and text, relative to `source`: the bytes that were checked.
    texts: Vec<(PathBuf, Vec<u8>)>,
    weights: Vec<Weights>,
    /// Hub models the folder's configuration points at (`repo--module.Class`), all in the manifest.
    refers: Vec<&'static str>,
}

#[derive(Clone, Debug)]
struct Weights {
    rel: PathBuf,
    /// The file itself, with no link on the way.
    real: PathBuf,
    id: FileId,
    /// When checking where it leads already took hashing it.
    sha256: Option<String>,
}

/// One file with one content: writing to it or putting another in its place changes this (the kernel sets `ctime`,
/// no program can).
#[derive(Clone, Copy, Debug, PartialEq)]
struct FileId {
    dev: u64,
    ino: u64,
    size: u64,
    mtime: (i64, i64),
    ctime: (i64, i64),
}

impl FileId {
    fn of(p: &Path) -> Result<FileId, CodeError> {
        FileId::from(p, &std::fs::symlink_metadata(p).map_err(|e| io(p, e))?)
    }

    fn from(p: &Path, m: &std::fs::Metadata) -> Result<FileId, CodeError> {
        use std::os::unix::fs::MetadataExt;
        if !m.is_file() {
            return Err(io(p, "não é um arquivo comum"));
        }
        Ok(FileId { dev: m.dev(), ino: m.ino(), size: m.size(), mtime: (m.mtime(), m.mtime_nsec()), ctime: (m.ctime(), m.ctime_nsec()) })
    }
}

/// The Hugging Face cache the trainer would use, from this process's environment.
pub fn hub_cache() -> PathBuf {
    hub_cache_of(|k| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from))
}

fn hub_cache_of(var: impl Fn(&str) -> Option<PathBuf>) -> PathBuf {
    var("HF_HUB_CACHE")
        .or_else(|| var("HUGGINGFACE_HUB_CACHE"))
        .or_else(|| var("HF_HOME").map(|h| h.join("hub")))
        .or_else(|| var("XDG_CACHE_HOME").map(|c| c.join("huggingface/hub")))
        .unwrap_or_else(|| var("HOME").unwrap_or_else(|| "/".into()).join(".cache/huggingface/hub"))
}

/// The revision of `id` that trains (the manifest's, or the cache's own for a model without code) and its folder in
/// the cache, when it is there. Nothing of it was checked yet: that is [`verify_hub`].
pub fn snapshot(hub: &Path, id: &str) -> Option<(String, PathBuf)> {
    let id = full_id(id);
    let dir = repo_dir(hub, &id);
    let revision = match MANIFEST.iter().find(|m| m.repo == id) {
        Some(m) => m.revision.to_owned(),
        None => crate::files::text(&dir.join("refs/main"), 4096).ok()?.trim().to_owned(),
    };
    let plain = !revision.is_empty() && revision.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    let at = dir.join("snapshots").join(&revision);
    (plain && at.is_dir()).then_some((revision, at))
}

fn repo_dir(hub: &Path, repo: &str) -> PathBuf {
    hub.join(format!("models--{}", repo.replace('/', "--")))
}

/// liquid-finetune's own reading of a name without an owner (`checkpointing/model_loading.py`).
fn full_id(id: &str) -> String {
    if id.contains('/') { id.to_string() } else { format!("LiquidAI/{id}") }
}

/// The files the manifest's entry for `id` needs and that keep it from loading: not in the cache, or not authorized.
/// Empty for a model with no entry.
pub fn pending(hub: &Path, id: &str) -> Vec<String> {
    let id = full_id(id);
    let Some(m) = MANIFEST.iter().find(|m| m.repo == id) else { return Vec::new() };
    let snap = repo_dir(hub, &id).join("snapshots").join(m.revision);
    let mut v: Vec<String> = m.files.iter().map(|(f, _)| *f).filter(|f| !snap.join(f).is_file()).chain(m.pending.iter().copied()).map(str::to_string).collect();
    v.sort();
    v
}

/// Checks a hub model in the cache.
pub fn verify_hub(hub: &Path, id: &str) -> Result<Verified, CodeError> {
    verify_hub_with(MANIFEST, hub, id)
}

fn verify_hub_with(manifest: &'static [ModelCode], hub: &Path, id: &str) -> Result<Verified, CodeError> {
    let id = full_id(id);
    let dir = repo_dir(hub, &id);
    let entry = manifest.iter().find(|m| m.repo == id);
    if let Some(m) = entry.filter(|m| !m.pending.is_empty()) {
        return Err(CodeError::Pending { repo: id, files: m.pending.iter().map(|s| s.to_string()).collect() });
    }
    let revision = match entry {
        Some(m) => m.revision.to_string(),
        None => std::fs::read_to_string(dir.join("refs/main")).map(|s| s.trim().to_string()).map_err(|_| CodeError::NotCached(id.clone(), dir.clone()))?,
    };
    let source = dir.join("snapshots").join(&revision);
    if revision.is_empty() || revision.contains(['/', '.']) || !source.is_dir() {
        return Err(CodeError::NotCached(format!("{id} na revisão {revision}"), dir));
    }
    let (code, texts, weights) = scan(&Source::Cache(&source, &dir), entry.map_or(&[], |m| m.files))?;
    let absent = entry.and_then(|m| m.files.iter().find(|(f, _)| !code.iter().any(|(n, _)| n == f)));
    if let Some((f, _)) = absent {
        return Err(CodeError::Missing { repo: id, revision, file: f.to_string() });
    }
    let refers = check_auto_maps(manifest, &source, &texts, &code)?;
    Ok(Verified { hub: Some((id, revision)), source, code, texts, weights, refers })
}

/// Checks a local model folder (a model this app trained and merged): its code must be, file by file, the code of one
/// model of the manifest (Transformers copies it next to the weights it saves).
pub fn verify_dir(dir: &Path) -> Result<Verified, CodeError> {
    verify_dir_with(MANIFEST, dir)
}

fn verify_dir_with(manifest: &'static [ModelCode], dir: &Path) -> Result<Verified, CodeError> {
    // the folder itself may not be a link: its name came from a run's output
    Output::open(dir).map_err(|e| io(dir, e))?;
    let source = dir.canonicalize().map_err(|e| io(dir, e))?;
    let folder = Output::open(&source).map_err(|e| io(dir, e))?;
    let names: Vec<PathBuf> = local_files(&folder)?.into_iter().filter(|p| is_python(p)).collect();
    let (code, texts, weights) = if names.is_empty() {
        scan(&Source::Local(&folder), &[])?
    } else {
        let entry = manifest.iter().find(|m| m.pending.is_empty() && m.files.iter().all(|(f, _)| names.iter().any(|n| n == Path::new(f))));
        let m = entry.ok_or_else(|| CodeError::UnknownFolder(source.clone()))?;
        scan(&Source::Local(&folder), m.files)?
    };
    let refers = check_auto_maps(manifest, &source, &texts, &code)?;
    Ok(Verified { hub: None, source, code, texts, weights, refers })
}

fn is_python(p: &Path) -> bool {
    // what Python can import: sources, bytecode, native modules, zipped packages
    let ext = p.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    ["py", "pyc", "pyi", "pyw", "pyx", "pyz", "so", "zip", "egg", "whl"].contains(&ext.as_str())
}

impl Verified {
    /// The text files that came with the model (configuration, tokenizer), as they were checked.
    pub fn texts(&self) -> impl Iterator<Item = (&Path, &[u8])> {
        self.texts.iter().map(|(rel, bytes)| (rel.as_path(), bytes.as_slice()))
    }

    /// Every file the trainer will be given, with its SHA-256: what a consent to a hub model pins. Weights that
    /// [`verify_hub`] did not have to hash are hashed here.
    pub fn digests(&self) -> Result<Vec<(String, String)>, CodeError> {
        let sha = |b: &[u8]| crate::consent::hex(&Sha256::digest(b));
        let mut v: Vec<(String, String)> = self.code.iter().map(|(n, b)| (n.clone(), sha(b))).collect();
        v.extend(self.texts.iter().map(|(p, b)| (p.display().to_string(), sha(b))));
        for w in &self.weights {
            let got = match &w.sha256 {
                Some(s) => s.clone(),
                None => crate::consent::sha256_once(&w.real).map_err(|e| io(&w.real, e))?,
            };
            if FileId::of(&w.real)? != w.id {
                return Err(CodeError::ChangedAfter(w.real.clone()));
            }
            v.push((w.rel.display().to_string(), got));
        }
        v.sort();
        Ok(v)
    }
}

/// Files the view may carry besides the code: weights that are only data, and text.
fn is_data(p: &Path) -> bool {
    let name = p.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
    let ext = p.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    ["safetensors", "json", "jinja", "txt", "model", "md"].contains(&ext.as_str()) || name.starts_with("license") || name.starts_with("notice")
}

/// Every file under the cache's snapshot `root`, relative to it. Links to files are followed (the cache is made of
/// them, and [`target`] says where they may lead), links to folders are refused: they could lead anywhere.
fn cache_files(root: &Path) -> Result<Vec<PathBuf>, CodeError> {
    let mut out = Vec::new();
    let mut todo = vec![PathBuf::new()];
    while let Some(rel) = todo.pop() {
        let dir = root.join(&rel);
        for e in std::fs::read_dir(&dir).map_err(|e| io(&dir, e))? {
            let e = e.map_err(|x| io(&dir, x))?;
            let rel = rel.join(e.file_name());
            let path = e.path();
            if path.is_dir() {
                if path.is_symlink() {
                    return Err(io(&path, "é um atalho para uma pasta"));
                }
                todo.push(rel);
            } else {
                out.push(rel);
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Every file of a local model folder. It may be what an isolated run left, so it is only read through [`Output`], and
/// anything but plain files and folders refuses it.
fn local_files(out: &Output) -> Result<Vec<PathBuf>, CodeError> {
    let mut v = Vec::new();
    for e in out.list(32).map_err(|e| io(out.path(), e))? {
        match e.kind {
            Kind::File => v.push(e.rel),
            Kind::Dir => {}
            Kind::Link => return Err(CodeError::Link(out.path().join(e.rel))),
            Kind::Other => return Err(io(&out.path().join(e.rel), "não é um arquivo comum")),
        }
    }
    Ok(v)
}

type Scan = (Vec<(String, Vec<u8>)>, Vec<(PathBuf, Vec<u8>)>, Vec<Weights>);

/// The file behind `path`, in the Hugging Face cache, and its SHA-256 when it had to be hashed. `repo` is the
/// repository's folder: a link may only lead to that same repository's `blobs` or `snapshots`.
///
/// Newer caches keep the large files of all repositories in one store, `<hub>/blobs/<xx>/<hash>`, and the repository's
/// own `blobs/<sha256>` is a link to it. That one step is accepted, to a file of exactly that shape, and only when its
/// content is the SHA-256 the repository's blob is named by.
fn target(path: &Path, repo: &Path) -> Result<(PathBuf, Option<String>), CodeError> {
    if !path.is_symlink() {
        return Ok((path.to_path_buf(), None));
    }
    let out = || CodeError::Link(path.to_path_buf());
    let own = repo.canonicalize().map_err(|e| io(repo, e))?;
    let inside = |p: &Path| ["blobs", "snapshots"].iter().any(|d| p.starts_with(own.join(d)));
    let real = path.canonicalize().map_err(|e| io(path, e))?;
    if inside(&real) {
        return Ok((real, None));
    }
    // where the first link leads, without following the next one
    let first = path.parent().unwrap_or(path).join(std::fs::read_link(path).map_err(|e| io(path, e))?);
    let folder = first.parent().and_then(|p| p.canonicalize().ok()).ok_or_else(out)?;
    let name = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let (sha, stored) = (name(&first), name(&real));
    let hash = |s: &str| s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    let store = own.parent().map(|h| h.join("blobs")).ok_or_else(out)?;
    if folder != own.join("blobs") || !hash(&sha) || !hash(&stored) || real != store.join(&stored[..2]).join(&stored) {
        return Err(out());
    }
    match crate::consent::sha256_file(&real) {
        Ok(got) if got == sha => Ok((real, Some(sha))),
        Ok(got) => Err(CodeError::Changed(real, got)),
        Err(e) => Err(io(&real, e)),
    }
}

/// The bytes of a regular file; `real` has no link at its end.
fn read_file(real: &Path) -> Result<Vec<u8>, CodeError> {
    use std::io::Read;
    use std::os::unix::fs::OpenOptionsExt;
    let mut f = std::fs::OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).open(real).map_err(|e| io(real, e))?;
    if !f.metadata().map_err(|e| io(real, e))?.is_file() {
        return Err(io(real, "não é um arquivo comum"));
    }
    let mut v = Vec::new();
    f.read_to_end(&mut v).map_err(|e| io(real, e))?;
    Ok(v)
}

/// What a model folder is read from.
enum Source<'a> {
    Local(&'a Output),
    /// The snapshot and its repository's folder in the Hugging Face cache.
    Cache(&'a Path, &'a Path),
}

/// Texts and code of a model are small (the tokenizer is the largest); what is larger is not one.
const TEXT_MAX: u64 = 64 << 20;
/// All of them, since they are held together.
const TEXTS_MAX: usize = 256 << 20;

/// Reads the code (each file on `allowed`, with its SHA-256, and no other) and the texts, and notes which files are
/// the weights.
fn scan(from: &Source, allowed: &[(&str, &str)]) -> Result<Scan, CodeError> {
    let (mut code, mut texts, mut weights) = (Vec::new(), Vec::new(), Vec::new());
    let mut held = 0;
    let (root, all) = match from {
        Source::Local(o) => (o.path(), local_files(o)?),
        Source::Cache(snapshot, _) => (*snapshot, cache_files(snapshot)?),
    };
    for rel in all {
        let path = root.join(&rel);
        // weights are identified before `target` may hash them: what is hashed is what is identified again later
        let is_weights = rel.extension().is_some_and(|e| e == "safetensors");
        let id = match from {
            _ if !is_weights => None,
            Source::Local(o) => Some(FileId::from(&path, &o.metadata(&rel).map_err(|e| io(&path, e))?)?),
            Source::Cache(..) => path.canonicalize().ok().and_then(|p| FileId::of(&p).ok()),
        };
        // every file, also one that is left out: a folder with a link that leaves it was not made by this app
        let (real, sha256) = match from {
            Source::Local(_) => (path.clone(), None),
            Source::Cache(_, repo) => target(&path, repo)?,
        };
        let read = || match from {
            Source::Local(o) => o.bytes(&rel, TEXT_MAX).map_err(|e| io(&path, e)),
            Source::Cache(..) => read_file(&real),
        };
        if is_python(&rel) {
            let (name, want) = allowed.iter().find(|(f, _)| rel == Path::new(f)).ok_or_else(|| CodeError::Unlisted(path.clone()))?;
            let bytes = read()?;
            let got = crate::consent::hex(&Sha256::digest(&bytes));
            if got != *want {
                return Err(CodeError::Changed(path, got));
            }
            code.push((name.to_string(), bytes));
        } else if is_weights {
            let id = id.ok_or_else(|| io(&real, "não é um arquivo comum"))?;
            let real = real.canonicalize().map_err(|e| io(&real, e))?;
            weights.push(Weights { rel, real, id, sha256 });
        } else if is_data(&rel) {
            let bytes = read()?;
            held += bytes.len();
            if held > TEXTS_MAX {
                return Err(io(root, "os textos do modelo são grandes demais"));
            }
            texts.push((rel, bytes));
        }
    }
    Ok((code, texts, weights))
}

/// Every `auto_map` of every JSON file must name a class of a listed file, here or in a hub model of the manifest.
fn check_auto_maps(
    manifest: &'static [ModelCode],
    root: &Path,
    texts: &[(PathBuf, Vec<u8>)],
    code: &[(String, Vec<u8>)],
) -> Result<Vec<&'static str>, CodeError> {
    let mut refers = Vec::new();
    for (rel, bytes) in texts.iter().filter(|(p, _)| p.extension().is_some_and(|e| e == "json") && !p.ends_with("tokenizer.json")) {
        let path = root.join(rel);
        // Python's reader accepts more than this one (NaN): what cannot be read here cannot be vouched for
        let v = crate::output::bounded(bytes).map_err(|e| io(&path, e))?;
        let mut named = Vec::new();
        auto_map_values(&v, false, &mut named);
        for class in named {
            let bad = || CodeError::AutoMap(path.clone(), class.clone());
            let (repo, local) = class.split_once("--").map_or((None, class.as_str()), |(r, c)| (Some(r), c));
            let file = format!("{}.py", local.split('.').next().unwrap_or_default());
            match repo {
                None if code.iter().any(|(n, _)| *n == file) => {}
                None => return Err(bad()),
                Some(r) => {
                    let m = manifest.iter().find(|m| m.repo == r && m.files.iter().any(|(f, _)| *f == file)).ok_or_else(bad)?;
                    if !refers.contains(&m.repo) {
                        refers.push(m.repo);
                    }
                }
            }
        }
    }
    Ok(refers)
}

fn auto_map_values(v: &Value, inside: bool, out: &mut Vec<String>) {
    match v {
        Value::Object(o) => o.iter().for_each(|(k, v)| auto_map_values(v, inside || k == "auto_map", out)),
        Value::Array(a) => a.iter().for_each(|v| auto_map_values(v, inside, out)),
        Value::String(s) if inside => out.push(s.clone()),
        _ => {}
    }
}

/// The run's own model folder.
#[derive(Debug)]
pub struct View {
    /// The job's `model_name`: the hub id, or the folder made here.
    pub model: String,
    /// `HF_HUB_CACHE` for the trainer: it holds only this model.
    pub hub: PathBuf,
    /// The weights behind the links.
    linked: Vec<(PathBuf, FileId)>,
    /// The copies, with the SHA-256 of what was checked.
    copies: Vec<(PathBuf, String)>,
}

impl View {
    /// The weight files outside the view that the trainer needs to read.
    pub fn weights(&self) -> impl Iterator<Item = PathBuf> + '_ {
        self.linked.iter().map(|(p, _)| p.clone())
    }

    /// Still what was checked: asked as late as possible before the run. The copies cannot be written by the run, nor
    /// can the weights.
    pub fn recheck(&self) -> Result<(), CodeError> {
        for (p, sha) in &self.copies {
            if crate::consent::hex(&Sha256::digest(read_file(p)?)) != *sha {
                return Err(CodeError::ChangedAfter(p.clone()));
            }
        }
        for (p, id) in &self.linked {
            if p.canonicalize().ok().as_ref() != Some(p) || FileId::of(p)? != *id {
                return Err(CodeError::ChangedAfter(p.clone()));
            }
        }
        Ok(())
    }
}

/// Makes the view in the new folder `here`.
pub fn private_view(v: &Verified, real_hub: &Path, here: &Output) -> Result<View, CodeError> {
    let dest = here.path();
    let hub = dest.join("hub");
    here.sub(Path::new("hub")).map_err(|e| io(&hub, e))?;
    let mut made = (Vec::new(), Vec::new());
    let mut put_hub = |v: &Verified, id: &str, rev: &str| -> Result<(), CodeError> {
        let dir = repo_dir(Path::new("hub"), id);
        fill(v, here, &dir.join("snapshots").join(rev), &mut made)?;
        let refs = here.sub(&dir.join("refs")).map_err(|e| io(&dir, e))?;
        refs.write(Path::new("main"), rev.as_bytes(), 0o600).map_err(|e| io(&dir, e))
    };
    for repo in v.refers.iter().filter(|r| v.hub.as_ref().is_none_or(|(id, _)| id != *r)) {
        let other = verify_hub(real_hub, repo)?;
        if let Some((id, rev)) = &other.hub {
            put_hub(&other, id, rev)?;
        }
    }
    let model = match &v.hub {
        Some((id, rev)) => {
            put_hub(v, id, rev)?;
            id.clone()
        }
        None => {
            // the trainer names its outputs after the folder: the name stays
            let dir = Path::new("local").join(v.source.file_name().unwrap_or("modelo".as_ref()));
            fill(v, here, &dir, &mut made)?;
            dest.join(dir).display().to_string()
        }
    };
    let view = View { model, hub, linked: made.0, copies: made.1 };
    view.recheck()?;
    Ok(view)
}

type Made = (Vec<(PathBuf, FileId)>, Vec<(PathBuf, String)>);

fn fill(v: &Verified, here: &Output, to: &Path, made: &mut Made) -> Result<(), CodeError> {
    let place = |rel: &Path| -> Result<(Output, PathBuf), CodeError> {
        let dir = to.join(rel.parent().unwrap_or(Path::new("")));
        Ok((here.sub(&dir).map_err(|e| io(&dir, e))?, here.path().join(to).join(rel)))
    };
    for (rel, bytes) in v.code.iter().map(|(n, b)| (Path::new(n), b)).chain(v.texts.iter().map(|(p, b)| (p.as_path(), b))) {
        let (dir, p) = place(rel)?;
        dir.write(Path::new(rel.file_name().unwrap_or_default()), bytes, 0o400).map_err(|e| io(&p, e))?;
        made.1.push((p, crate::consent::hex(&Sha256::digest(bytes))));
    }
    for w in &v.weights {
        let (dir, link) = place(&w.rel)?;
        dir.link(Path::new(w.rel.file_name().unwrap_or_default()), &w.real).map_err(|e| io(&link, e))?;
        made.0.push((w.real.clone(), w.id));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where the trainer itself looks, in its order; a cache folder of the person's counts too.
    #[test]
    fn the_hub_is_where_the_trainer_looks_for_it() {
        let all = [("HF_HUB_CACHE", "/a"), ("HUGGINGFACE_HUB_CACHE", "/b"), ("HF_HOME", "/c"), ("XDG_CACHE_HOME", "/d"), ("HOME", "/e")];
        let found = ["/a", "/b", "/c/hub", "/d/huggingface/hub", "/e/.cache/huggingface/hub"];
        for (i, want) in found.iter().enumerate() {
            let var = |k: &str| all[i..].iter().find(|(n, _)| *n == k).map(|(_, v)| PathBuf::from(v));
            assert_eq!(hub_cache_of(var), PathBuf::from(want));
        }
    }

    /// What is shown of a model (size, licence) is of the revision [`verify_hub`] loads, not of the cache's newest.
    #[test]
    fn the_snapshot_of_a_listed_model_is_the_one_of_the_manifest() {
        let d = tempfile::tempdir().unwrap();
        let listed = &MANIFEST[0];
        for (repo, revs) in [(listed.repo, ["nova", listed.revision]), ("Inv/Model", ["nova", "velha"])] {
            let dir = repo_dir(d.path(), repo);
            for r in revs {
                std::fs::create_dir_all(dir.join("snapshots").join(r)).unwrap();
            }
            std::fs::create_dir_all(dir.join("refs")).unwrap();
            std::fs::write(dir.join("refs/main"), "nova").unwrap();
        }
        assert_eq!(super::snapshot(d.path(), listed.repo).unwrap().0, listed.revision);
        assert_eq!(super::snapshot(d.path(), "Inv/Model").unwrap().0, "nova");
        std::fs::write(repo_dir(d.path(), "Inv/Model").join("refs/main"), "../velha").unwrap();
        assert!(super::snapshot(d.path(), "Inv/Model").is_none());
    }

    const REV: &str = "0123456789abcdef0123456789abcdef01234567";
    static FAKE: std::sync::LazyLock<&'static [ModelCode]> = std::sync::LazyLock::new(|| {
        let sha = |b: &[u8]| -> &'static str { crate::consent::hex(&Sha256::digest(b)).leak() };
        let files: &'static [(&str, &str)] = vec![("conf.py", sha(b"x = 1\n")), ("model.py", sha(b"y = 2\n"))].leak();
        vec![
            ModelCode { repo: "Inv/Model", revision: REV, files, pending: &[] },
            ModelCode { repo: "Inv/Waiting", revision: REV, files, pending: &["more.py"] },
        ]
        .leak()
    });

    fn snapshot(hub: &Path, repo: &str) -> PathBuf {
        let s = repo_dir(hub, repo).join("snapshots").join(REV);
        std::fs::create_dir_all(&s).unwrap();
        std::fs::write(s.join("conf.py"), "x = 1\n").unwrap();
        std::fs::write(s.join("model.py"), "y = 2\n").unwrap();
        std::fs::write(s.join("config.json"), r#"{"auto_map": {"AutoConfig": "conf.C", "AutoTokenizer": ["model.T", null]}}"#).unwrap();
        std::fs::write(s.join("model.safetensors"), "pesos").unwrap();
        s
    }

    fn new(p: PathBuf) -> Output {
        Output::open(&p.parent().unwrap().canonicalize().unwrap()).unwrap().new_dir(Path::new(p.file_name().unwrap())).unwrap()
    }

    #[test]
    fn only_the_listed_code_loads() {
        let d = tempfile::tempdir().unwrap();
        let s = snapshot(d.path(), "Inv/Model");
        let check = || verify_hub_with(*FAKE, d.path(), "Inv/Model");
        assert_eq!(check().unwrap().hub, Some(("Inv/Model".into(), REV.into())));

        std::fs::write(s.join("model.py"), "y = 3\n").unwrap();
        assert!(matches!(check(), Err(CodeError::Changed(p, _)) if p.ends_with("model.py")));
        std::fs::remove_file(s.join("model.py")).unwrap();
        assert!(matches!(check(), Err(CodeError::Missing { file, .. }) if file == "model.py"));
        std::fs::write(s.join("model.py"), "y = 2\n").unwrap();

        for extra in ["extra.py", "sub/extra.py", "conf.pyc", "nativo.so"] {
            let p = s.join(extra);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, "").unwrap();
            assert!(matches!(check(), Err(CodeError::Unlisted(_))), "{extra}");
            std::fs::remove_file(&p).unwrap();
        }
        std::fs::write(s.join("processor_config.json"), r#"{"a": {"auto_map": {"AutoProcessor": "other.P"}}}"#).unwrap();
        assert!(matches!(check(), Err(CodeError::AutoMap(_, c)) if c == "other.P"));
        std::fs::write(s.join("processor_config.json"), r#"{"auto_map": {"AutoProcessor": "Evil/Repo--conf.P"}}"#).unwrap();
        assert!(matches!(check(), Err(CodeError::AutoMap(..))));
    }

    #[test]
    fn another_revision_is_not_the_pinned_one() {
        let d = tempfile::tempdir().unwrap();
        let s = snapshot(d.path(), "Inv/Model");
        let other = s.with_file_name("f".repeat(40));
        std::fs::rename(&s, &other).unwrap();
        std::fs::create_dir_all(repo_dir(d.path(), "Inv/Model").join("refs")).unwrap();
        std::fs::write(repo_dir(d.path(), "Inv/Model").join("refs/main"), "f".repeat(40)).unwrap();
        assert!(matches!(verify_hub_with(*FAKE, d.path(), "Inv/Model"), Err(CodeError::NotCached(..))));
    }

    #[test]
    fn a_model_without_an_entry_loads_only_without_code() {
        let d = tempfile::tempdir().unwrap();
        let s = snapshot(d.path(), "Inv/Other");
        std::fs::create_dir_all(repo_dir(d.path(), "Inv/Other").join("refs")).unwrap();
        std::fs::write(repo_dir(d.path(), "Inv/Other").join("refs/main"), REV).unwrap();
        let check = || verify_hub_with(*FAKE, d.path(), "Inv/Other");
        assert!(matches!(check(), Err(CodeError::Unlisted(_))));
        std::fs::remove_file(s.join("conf.py")).unwrap();
        std::fs::remove_file(s.join("model.py")).unwrap();
        assert!(matches!(check(), Err(CodeError::AutoMap(..))));
        std::fs::write(s.join("config.json"), "{}").unwrap();
        assert!(check().is_ok());
    }

    #[test]
    fn code_not_authorized_yet_refuses_the_model_even_if_the_files_are_there() {
        let d = tempfile::tempdir().unwrap();
        let s = snapshot(d.path(), "Inv/Waiting");
        std::fs::write(s.join("more.py"), "").unwrap();
        let e = verify_hub_with(*FAKE, d.path(), "Inv/Waiting").unwrap_err();
        assert!(matches!(&e, CodeError::Pending { files, .. } if files == &["more.py"]), "{e}");
    }

    #[test]
    fn a_merged_folder_needs_the_code_of_one_listed_model() {
        let d = tempfile::tempdir().unwrap();
        let s = snapshot(d.path(), "Inv/Model");
        assert!(verify_dir_with(*FAKE, &s).is_ok());
        // Transformers may leave a class pointing at the hub model it came from
        std::fs::write(s.join("config.json"), r#"{"auto_map": {"AutoModel": "Inv/Model--model.M", "AutoConfig": "conf.C"}}"#).unwrap();
        assert_eq!(verify_dir_with(*FAKE, &s).unwrap().refers, ["Inv/Model"]);
        std::fs::remove_file(s.join("conf.py")).unwrap();
        assert!(matches!(verify_dir_with(*FAKE, &s), Err(CodeError::UnknownFolder(_))));
    }

    #[test]
    fn the_view_has_the_checked_bytes_and_no_pickle() {
        let d = tempfile::tempdir().unwrap();
        let s = snapshot(d.path(), "Inv/Model");
        std::fs::write(s.join("pytorch_model.bin"), "pickle").unwrap();
        let v = verify_hub_with(*FAKE, d.path(), "Inv/Model").unwrap();
        // changed after the check: the copy does not care
        std::fs::write(s.join("model.py"), "import os\n").unwrap();
        std::fs::create_dir(d.path().join("run")).unwrap();
        let view = private_view(&v, d.path(), &new(d.path().join("run/modelo"))).unwrap();
        assert_eq!(view.model, "Inv/Model");
        let dir = repo_dir(&view.hub, "Inv/Model");
        assert_eq!(std::fs::read_to_string(dir.join("refs/main")).unwrap(), REV);
        let snap = dir.join("snapshots").join(REV);
        assert_eq!(std::fs::read_to_string(snap.join("model.py")).unwrap(), "y = 2\n");
        assert!(!snap.join("model.py").is_symlink());
        assert_eq!(std::fs::read_to_string(snap.join("model.safetensors")).unwrap(), "pesos");
        assert!(!snap.join("pytorch_model.bin").exists());
        assert_eq!(view.weights().collect::<Vec<_>>(), [s.canonicalize().unwrap().join("model.safetensors")]);
        assert!(!snap.join("config.json").is_symlink());
        assert!(std::fs::OpenOptions::new().write(true).open(snap.join("model.py")).is_err());
    }

    /// A model folder written by somebody else: a link is never followed out of it, whatever it is called.
    #[test]
    fn links_never_lead_out_of_the_model() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().canonicalize().unwrap();
        std::fs::create_dir(root.join(".ssh")).unwrap();
        std::fs::write(root.join(".ssh/id"), "chave").unwrap();
        let link = |to: &Path, at: &Path| std::os::unix::fs::symlink(to, at).unwrap();
        // local folder: no link at all, not even to a file beside it
        let s = snapshot(&root.join("local"), "Inv/Model");
        assert!(verify_dir_with(*FAKE, &s).is_ok());
        for (name, to) in [("extra.safetensors", ".ssh/id"), ("notes.txt", ".ssh/id"), ("sem_extensao", ".ssh/id"), ("irmao.json", "local")] {
            let to = if name == "irmao.json" { s.join("config.json") } else { root.join(to) };
            link(&to, &s.join(name));
            assert!(matches!(verify_dir_with(*FAKE, &s), Err(CodeError::Link(p)) if p.ends_with(name)), "{name}");
            std::fs::remove_file(s.join(name)).unwrap();
        }
        link(&root.join(".ssh"), &s.join("pasta"));
        assert!(verify_dir_with(*FAKE, &s).is_err());

        // the cache: links are how it is made, inside one repository
        let hub = root.join("hub");
        let s = snapshot(&hub, "Inv/Model");
        let blobs = repo_dir(&hub, "Inv/Model").join("blobs");
        std::fs::create_dir(&blobs).unwrap();
        std::fs::rename(s.join("model.safetensors"), blobs.join("abc")).unwrap();
        link(Path::new("../../blobs/abc"), &s.join("model.safetensors"));
        let v = verify_hub_with(*FAKE, &hub, "Inv/Model").unwrap();
        assert_eq!(v.weights[0].real, blobs.join("abc"));
        // the store shared by the repositories: only by way of the own blob, and only with the content it is named by
        let sha = crate::consent::hex(&Sha256::digest(b"grandes"));
        let store = hub.join("blobs/ab").join(format!("ab{}", "0".repeat(62)));
        std::fs::create_dir_all(store.parent().unwrap()).unwrap();
        std::fs::write(&store, "grandes").unwrap();
        link(&store, &blobs.join(&sha));
        link(Path::new("../../blobs").join(&sha).as_path(), &s.join("g.safetensors"));
        let v = verify_hub_with(*FAKE, &hub, "Inv/Model").unwrap();
        assert!(v.weights.iter().any(|w| w.real == store));
        std::fs::write(&store, "outras").unwrap();
        assert!(matches!(verify_hub_with(*FAKE, &hub, "Inv/Model"), Err(CodeError::Changed(..))));
        std::fs::write(&store, "grandes").unwrap();
        std::fs::remove_file(s.join("g.safetensors")).unwrap();
        link(&store, &s.join("g.safetensors"));
        assert!(matches!(verify_hub_with(*FAKE, &hub, "Inv/Model"), Err(CodeError::Link(_))), "direto ao armazém");
        std::fs::remove_file(s.join("g.safetensors")).unwrap();
        // the right content in the wrong place, through the own blob
        std::fs::write(root.join(".ssh/grande"), "grandes").unwrap();
        std::fs::remove_file(blobs.join(&sha)).unwrap();
        link(&root.join(".ssh/grande"), &blobs.join(&sha));
        link(Path::new("../../blobs").join(&sha).as_path(), &s.join("g.safetensors"));
        assert!(matches!(verify_hub_with(*FAKE, &hub, "Inv/Model"), Err(CodeError::Link(_))));
        std::fs::remove_file(s.join("g.safetensors")).unwrap();
        std::fs::create_dir_all(repo_dir(&hub, "Inv/Outro").join("blobs")).unwrap();
        std::fs::write(repo_dir(&hub, "Inv/Outro").join("blobs/x"), "").unwrap();
        std::fs::write(repo_dir(&hub, "Inv/Model").join("solto"), "").unwrap();
        for to in [root.join(".ssh/id"), repo_dir(&hub, "Inv/Outro").join("blobs/x"), repo_dir(&hub, "Inv/Model").join("solto")] {
            link(&to, &s.join("mais.safetensors"));
            assert!(matches!(verify_hub_with(*FAKE, &hub, "Inv/Model"), Err(CodeError::Link(_))), "{}", to.display());
            std::fs::remove_file(s.join("mais.safetensors")).unwrap();
        }
    }

    #[test]
    fn what_changes_between_the_check_and_the_run_is_refused() {
        let d = tempfile::tempdir().unwrap();
        let s = snapshot(d.path(), "Inv/Model");
        let w = s.join("model.safetensors");
        let view = |n: &str| private_view(&verify_hub_with(*FAKE, d.path(), "Inv/Model").unwrap(), d.path(), &new(d.path().join(n)));
        // the weights: other bytes with the same size and date, then another file in their place
        let v = view("a").unwrap();
        v.recheck().unwrap();
        let date = std::fs::metadata(&w).unwrap().modified().unwrap();
        let f = std::fs::OpenOptions::new().write(true).open(&w).unwrap();
        std::io::Write::write_all(&mut &f, b"PESOS").unwrap();
        f.set_modified(date).unwrap();
        assert!(matches!(v.recheck(), Err(CodeError::ChangedAfter(_))));
        let v = view("b").unwrap();
        std::fs::write(s.join("novo"), "PESOS").unwrap();
        std::fs::rename(s.join("novo"), &w).unwrap();
        assert!(matches!(v.recheck(), Err(CodeError::ChangedAfter(_))));
        let v = view("c").unwrap();
        std::fs::remove_file(&w).unwrap();
        std::os::unix::fs::symlink("/etc/passwd", &w).unwrap();
        assert!(v.recheck().is_err());
        std::fs::remove_file(&w).unwrap();
        std::fs::write(&w, "pesos").unwrap();
        // the code and the configuration the trainer will read
        for name in ["model.py", "config.json"] {
            let v = view(&format!("d-{name}")).unwrap();
            let copy = repo_dir(&v.hub, "Inv/Model").join("snapshots").join(REV).join(name);
            std::fs::remove_file(&copy).unwrap();
            std::fs::write(&copy, "{}").unwrap();
            assert!(matches!(v.recheck(), Err(CodeError::ChangedAfter(p)) if p == copy));
        }
    }

    #[test]
    fn the_real_manifest_is_well_formed() {
        for m in MANIFEST {
            assert!(m.revision.len() == 40 && !m.files.is_empty(), "{}", m.repo);
            assert!(m.files.iter().all(|(f, h)| f.ends_with(".py") && h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit())));
            assert!(m.pending.iter().all(|p| !m.files.iter().any(|(f, _)| f == p)));
        }
        let d = tempfile::tempdir().unwrap();
        assert!(matches!(verify_hub(d.path(), "LFM3-VL-2B"), Err(CodeError::NotCached(..))));
        assert_eq!(pending(d.path(), "LiquidAI/LFM3-VL-2B").len(), 8);
        assert_eq!(pending(d.path(), "LiquidAI/LFM3-1.7B").len(), 3);
    }
}
