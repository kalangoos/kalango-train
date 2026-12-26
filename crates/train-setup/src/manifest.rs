//! What is fetched: the standalone Python, the wheels of liquid-finetune's `uv.lock` and the model, each by URL and
//! SHA-256. It is part of the program (`scripts/ambiente-manifesto.py` writes it), never fetched.

use serde::Deserialize;
use sha2::{Digest, Sha256};

const TEXT: &str = include_str!("manifesto.json");

/// Where the files are, and where those places send to: files.pythonhosted.org answers itself; GitHub and Hugging Face
/// answer with the address of their storage. No other host is followed.
pub const HOSTS: &[&str] = &[
    "files.pythonhosted.org",
    "github.com",
    "release-assets.githubusercontent.com",
    "huggingface.co",
    "cdn-lfs.hf.co",
    "cdn-lfs-us-1.hf.co",
    "cas-bridge.xethub.hf.co",
];

#[derive(Clone, Debug, Deserialize)]
pub struct Manifest {
    pub python: Python,
    pub wheels: Vec<Wheel>,
    pub models: Vec<Model>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Python {
    pub version: String,
    pub url: String,
    pub sha256: String,
    pub license: String,
    /// Whether the hash was compared with the official release's. A release build installs nothing until it was.
    pub confirmed: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Wheel {
    pub name: String,
    pub version: String,
    pub url: String,
    pub size: u64,
    pub sha256: String,
    /// Bytes on the disk once installed.
    pub installed: u64,
    /// As the package itself declares it; empty when it does not.
    pub license: String,
    /// Files Python runs at every start.
    pub pth: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Model {
    pub id: String,
    pub revision: String,
    pub license: String,
    pub files: Vec<ModelFile>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ModelFile {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

impl Wheel {
    /// NVIDIA's own licence, which the person accepts with NVIDIA: we do not pass these files on.
    pub fn nvidia(&self) -> bool {
        // cuda-toolkit, which only names the others, declares nothing
        self.license.contains("NVIDIA") || (self.license.is_empty() && self.name.starts_with("cuda"))
    }
}

impl Model {
    pub fn url(&self, f: &ModelFile) -> String {
        format!("https://huggingface.co/{}/resolve/{}/{}", self.id, self.revision, f.path)
    }
}

/// The program's own manifest.
pub fn manifest() -> Manifest {
    serde_json::from_str(TEXT).expect("manifesto.json")
}

/// What an installation was made from: another manifest is another environment.
pub fn id() -> String {
    Sha256::digest(TEXT.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn everything_has_a_hash_a_known_host_and_a_name_that_is_a_name() {
        let m = manifest();
        let hash = |s: &str| assert!(s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()), "{s}");
        let host = |url: &str| {
            let host = url.strip_prefix("https://").and_then(|u| u.split('/').next()).unwrap_or_default();
            assert!(HOSTS.contains(&host), "{url}");
        };
        hash(&m.python.sha256);
        host(&m.python.url);
        for w in &m.wheels {
            hash(&w.sha256);
            host(&w.url);
            assert!(w.url.ends_with(".whl"), "só rodas prontas, nunca código a compilar: {}", w.url);
            assert!(w.size > 0 && w.installed > 0);
        }
        for (model, f) in m.models.iter().flat_map(|m| m.files.iter().map(move |f| (m, f))) {
            hash(&f.sha256);
            host(&model.url(f));
            assert!(!f.path.contains("..") && !f.path.starts_with(['/', '.']), "{}", f.path);
        }
        // the packages that decide the training, and the ones that must not be there
        for name in ["torch", "transformers", "peft", "trl", "datasets", "ray"] {
            assert_eq!(m.wheels.iter().filter(|w| w.name == name).count(), 1, "{name}");
        }
        assert!(!m.wheels.iter().any(|w| ["kernels", "deepspeed", "mpi4py", "uv", "pip"].contains(&w.name.as_str())));
        assert_eq!(m.wheels.iter().flat_map(|w| &w.pth).collect::<Vec<_>>(), ["distutils-precedence.pth"]);
        assert!(m.wheels.iter().any(|w| w.nvidia() && w.license.contains("NVIDIA")));
    }

    /// Fails in `cargo test --release` until the Python of the manifest was compared with the official release.
    #[test]
    fn a_release_has_its_python_confirmed() {
        assert!(cfg!(debug_assertions) || manifest().python.confirmed, "o SHA-256 do Python do manifesto não foi confirmado");
    }
}
