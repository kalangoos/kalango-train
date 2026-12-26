//! An adapter put back into its base model outside a training: what the registry keeps is the adapter, and another size
//! of GGUF needs the whole model again. The same isolation as a training (the base model's code runs here too), on the
//! processor only, with both parts checked against the hashes the caller kept. Nothing is loaded from a pickle.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use crate::code;
use crate::consent::HubFiles;
use crate::env::Tool;
use crate::isolated;
use crate::output::{self, Output};
use crate::own::Own;
use crate::run::{RunError, OUTPUT_DIR};

/// What is put together, and the hashes it had when it was trained.
#[derive(Clone, Copy, Debug)]
pub struct Parts<'a> {
    /// The hub id of the base model, and the files the training was given ([`crate::consent::ConsentRecord::base_hub`]).
    pub base: &'a str,
    pub base_files: &'a HubFiles,
    /// Holds [`ADAPTER`]; anything else in it is not looked at.
    pub adapter: &'a Path,
    /// SHA-256 of each file of [`ADAPTER`], in that order.
    pub adapter_sha256: [&'a str; 2],
}

/// The files of an adapter. Weights only as safetensors: the other format is a pickle.
pub const ADAPTER: [&str; 2] = ["adapter_config.json", "adapter_model.safetensors"];

/// How long it has to leave after SIGTERM.
const GRACE: Duration = Duration::from_secs(5);

/// Free disk left alone.
const DISK_MARGIN: u64 = 2 << 30;

/// Puts them together in `work`, a new or empty folder, and returns the folder of the whole model in it. The caller
/// deletes the model with [`crate::run::remove_model`] when done with it.
pub fn merge(parts: &Parts, tool: &Tool, work: &Path) -> Result<PathBuf, RunError> {
    let whole = merge_while(parts, tool, work, &|| true)?;
    whole.ok_or_else(|| RunError::Io(work.to_path_buf(), "a fusão foi interrompida".into()))
}

/// [`merge`], ended (`None`) as soon as `go_on` says no.
pub fn merge_while(parts: &Parts, tool: &Tool, work: &Path, go_on: &dyn Fn() -> bool) -> Result<Option<PathBuf>, RunError> {
    let io = |e: std::io::Error| RunError::Io(work.to_path_buf(), e.to_string());
    let hub = code::hub_cache();
    let model = code::verify_hub(&hub, parts.base)?;
    if HubFiles::of(&model)?.as_ref() != Some(parts.base_files) {
        return Err(RunError::Io(parts.base.into(), "não é o modelo base com que o adaptador foi treinado".into()));
    }
    let own = Own::begin(work)?;
    let (here, work) = (own.here(), own.path());
    let from = Output::open(parts.adapter).map_err(|e| RunError::Io(parts.adapter.to_path_buf(), e.to_string()))?;
    let adapter = here.sub(Path::new("adaptador")).map_err(io)?;
    for (name, sha256) in ADAPTER.iter().zip(parts.adapter_sha256) {
        let name = Path::new(name);
        let bad = |why: String| RunError::Io(parts.adapter.join(name), why);
        let mut size = from.metadata(name).map_err(|e| bad(e.to_string()))?.len();
        if from.copy(name, &adapter, name, &mut size).map_err(|e| bad(e.to_string()))? != sha256 {
            return Err(bad("não é o arquivo que o treino deixou".into()));
        }
    }
    let view = code::private_view(&model, &hub, &own.make("modelo").map_err(io)?)?;
    let weights: u64 = view.weights().filter_map(|p| p.metadata().ok()).map(|m| m.len()).sum();
    if here.free_bytes().map_err(io)? < weights + DISK_MARGIN {
        return Err(io(std::io::ErrorKind::StorageFull.into()));
    }

    let outputs = own.make(OUTPUT_DIR).map_err(io)?;
    let launcher = isolated::launcher(here)?;
    let home = own.make(isolated::HOME_DIR).map_err(io)?;
    let mut policy = isolated::base_policy(tool, work, &home, outputs.path())?;
    policy.read.extend([launcher.clone(), isolated::real(&work.join("modelo"))?, isolated::real(adapter.path())?]);
    policy.read.extend(view.weights());
    policy.env.insert("HF_HUB_CACHE".into(), view.hub.display().to_string());
    policy.env.insert("CUDA_VISIBLE_DEVICES".into(), String::new());
    let log = here.create(Path::new("fusao.log"), 0o600).map_err(io)?;
    let err = log.try_clone().map_err(io)?;
    let args = [launcher.display().to_string(), "merge".into(), view.model.clone(), adapter.path().display().to_string(), outputs.path().display().to_string()];
    view.recheck()?;
    let mut child = isolated::start(tool, "fusão do adaptador", &policy, &work.join("isolamento.json"), &args, [Stdio::null(), log.into(), err.into()])?;
    let status = child.wait_while(go_on, GRACE)?;
    isolated::delete_private(&own).map_err(|e| io(std::io::Error::other(e)))?;
    let Some(status) = status else { return Ok(None) };
    if !status.success() {
        let log = here.tail(Path::new("fusao.log"), 4096).unwrap_or_default();
        let last = output::clean(log.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("sem mensagem"));
        return Err(RunError::Io(parts.adapter.to_path_buf(), format!("a fusão com o modelo base falhou: {last}")));
    }
    let merged = outputs.list(1).map_err(io)?.into_iter().find(|e| e.kind == output::Kind::Dir);
    merged.map(|e| Some(outputs.path().join(e.rel))).ok_or_else(|| io(std::io::Error::other("a fusão não deixou modelo")))
}
