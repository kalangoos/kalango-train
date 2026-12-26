//! Treino › Backends remotos: writes the files a SLURM cluster, Modal or a KubeRay cluster would need to run the job
//! composed in Compor. Nothing is sent and nothing is submitted: there is no code here that could. The files are the
//! engine's (`train_runner::remote`), and the job passes the same review as one that trains here.

use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};
use train_runner::env::Tool;
use train_runner::job::JobSpec;
use train_runner::remote::{generate, Backend};

use crate::i18n::{tr, trf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Where {
    Slurm,
    Modal,
    Kubernetes,
}

/// One thing to fill in: the engine's key, its name, its first value, and whether it is needed.
pub struct Ask {
    pub key: &'static str,
    pub name: &'static str,
    pub value: &'static str,
    pub needed: bool,
    number: bool,
}

impl Where {
    pub const ALL: [Where; 3] = [Where::Slurm, Where::Modal, Where::Kubernetes];

    pub fn title(self) -> &'static str {
        match self {
            Where::Slurm => "SLURM",
            Where::Modal => "Modal",
            Where::Kubernetes => "Kubernetes (KubeRay)",
        }
    }

    /// The name in files and widgets.
    pub fn key(self) -> &'static str {
        match self {
            Where::Slurm => "slurm",
            Where::Modal => "modal",
            Where::Kubernetes => "kuberay",
        }
    }

    pub fn asks(self) -> Vec<Ask> {
        let text = |key, name, value, needed| Ask { key, name, value, needed, number: false };
        let count = |key, name, value| Ask { key, name, value, needed: true, number: true };
        match self {
            Where::Slurm => vec![
                text("job_name", tr("Job name"), "kalango", true),
                count("nodes", tr("Nodes"), "1"),
                count("gpus_per_node", tr("GPUs per node"), "1"),
                text("partition", tr("Partition"), "", false),
            ],
            Where::Modal => vec![text("app_name", tr("App name"), "kalango", true), text("gpu", "GPU", "A100", true), count("timeout", tr("Time limit (s)"), "14400")],
            Where::Kubernetes => vec![
                text("image", tr("Container image"), "", true),
                text("namespace", "Namespace", "default", true),
                count("worker_replicas", tr("Workers"), "1"),
                count("gpus_per_worker", tr("GPUs per worker"), "1"),
            ],
        }
    }

    /// The engine's backend from what was typed, in the order of [`Where::asks`].
    pub fn backend(self, typed: &[String]) -> Result<Backend, String> {
        let mut section = Map::new();
        for (a, t) in self.asks().iter().zip(typed) {
            let t = t.trim();
            if t.is_empty() {
                if a.needed {
                    return Err(trf("{name} is missing.", &[("name", a.name.to_owned())]));
                }
                continue;
            }
            crate::plain::name(t)?;
            let v: Value = if a.number {
                json!(t.parse::<u32>().ok().filter(|n| *n > 0).ok_or_else(|| trf("{name} needs a whole number above zero.", &[("name", a.name.to_owned())]))?)
            } else {
                json!(t)
            };
            section.insert(a.key.into(), v);
        }
        let b = match self {
            Where::Slurm => Backend::Slurm { section },
            Where::Modal => Backend::Modal { section },
            Where::Kubernetes => Backend::Kuberay { section },
        };
        b.validate().map_err(|e| e.to_string())?;
        Ok(b)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Written {
    pub folder: PathBuf,
    pub files: Vec<PathBuf>,
}

/// Writes the files in a new folder of the data folder. The job is reviewed as any other: from a checked export, with
/// the composer's rules.
pub fn write(data_dir: &Path, spec: &JobSpec, b: &Backend) -> Result<Written, String> {
    let r = crate::compose::review(data_dir, spec.clone(), "")?;
    let tool = Tool::locate().map_err(|e| e.to_string())?;
    let root = data_dir.join("remotos");
    train_store::paths::ensure_private_dir(&root).map_err(|e| e.to_string())?;
    let folder = root.join(format!("{}-{}", b.name(), train_core::time::now_ns() / 1_000_000_000));
    std::fs::create_dir(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let g = generate(&tool, &r.spec, b, None, &folder).map_err(|e| {
        let _ = std::fs::remove_dir_all(&folder);
        e.to_string()
    })?;
    Ok(Written { files: std::iter::once(g.job_file).chain(g.files).collect(), folder })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn typed(w: Where) -> Vec<String> {
        w.asks().iter().map(|a| a.value.to_owned()).collect()
    }

    #[test]
    fn what_is_typed_is_checked_by_the_engine() {
        assert!(Where::Slurm.backend(&typed(Where::Slurm)).is_ok());
        assert!(Where::Modal.backend(&typed(Where::Modal)).is_ok());
        // there is no image to suggest: it is the person's
        assert!(Where::Kubernetes.backend(&typed(Where::Kubernetes)).is_err());
        let mut k = typed(Where::Kubernetes);
        k[0] = "registro.exemplo/treino:1".into();
        assert!(Where::Kubernetes.backend(&k).is_ok());
        k[2] = "0".into();
        assert!(Where::Kubernetes.backend(&k).is_err());
        // a secret never goes into a file
        let mut m = typed(Where::Modal);
        m[0] = "hf_abcdefghijklmnopqrstuvwxyz123456".into();
        assert!(Where::Modal.backend(&m).is_err());
        let mut s = typed(Where::Slurm);
        s[0] = "nome\u{200b}".into();
        assert!(Where::Slurm.backend(&s).is_err());
    }

    /// The job goes through the review: one that is not from a checked export writes nothing.
    #[test]
    fn a_job_that_is_not_reviewed_writes_nothing() {
        let d = tempfile::tempdir().unwrap();
        let spec: JobSpec = serde_json::from_value(json!({
            "name": "t", "kind": "sft", "base_model": "LiquidAI/LFM3-1.7B", "train_path": d.path().join("x.jsonl"), "val_path": null, "epochs": 1.0,
            "batch": 1, "grad_accum": 1, "learning_rate": 1e-5, "max_length": 512, "lora": null, "beta": null, "seed": 1, "qat": null
        }))
        .unwrap();
        assert!(write(d.path(), &spec, &Where::Slurm.backend(&typed(Where::Slurm)).unwrap()).is_err());
        assert!(!d.path().join("remotos").exists());
    }
}
