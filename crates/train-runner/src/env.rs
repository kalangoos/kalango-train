//! The Python tool (liquid-finetune at a pinned commit, its own `uv` environment) and how a child is started: offline,
//! telemetry off, in its own memory-limited systemd scope, at low CPU priority.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::installed;

/// The pinned liquid-finetune commit (PLANO §6.1). Anything else is refused: the job file, the validators and the
/// converters were checked against this one.
pub const PINNED_COMMIT: &str = "f773cb715c34320d587f6c456ec0c031330c87c4";

/// What the system ships for training, with licences that allow it: liquid-finetune's source and llama.cpp's converter.
pub const SYSTEM: &str = "/usr/lib/kalango/treino";

/// Everything a training or export child needs to stay off the network (the models and data are already local).
pub const OFFLINE_ENV: &[(&str, &str)] = &[
    ("HF_HUB_OFFLINE", "1"),
    ("HF_DATASETS_OFFLINE", "1"),
    ("TRANSFORMERS_OFFLINE", "1"),
    ("UV_OFFLINE", "1"),
    ("WANDB_MODE", "disabled"),
    ("HF_HUB_DISABLE_TELEMETRY", "1"),
    ("DO_NOT_TRACK", "1"),
    ("RAY_USAGE_STATS_ENABLED", "0"),
    ("TOKENIZERS_PARALLELISM", "false"),
    // the log is a file: without this Python buffers it and the screen sees nothing until the end
    ("PYTHONUNBUFFERED", "1"),
];

/// What a Python child inherits from this process, and nothing else: where the programs are, the user's own folders
/// and session (`systemd-run --user` reaches the user manager through `XDG_RUNTIME_DIR`/`DBUS_SESSION_BUS_ADDRESS`),
/// the model caches, the GPU and the language. Every other variable is dropped, so a token (`HF_TOKEN`, any
/// `*_API_KEY`, the frontier keys) never reaches Python, whatever the parent's environment holds.
pub const INHERITED_ENV: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LANGUAGE",
    "LC_ALL",
    "LC_CTYPE",
    "LC_NUMERIC",
    "TZ",
    "TERM",
    "TMPDIR",
    "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_DATASETS_CACHE",
    "TRANSFORMERS_CACHE",
    "TRITON_CACHE_DIR",
    "UV_CACHE_DIR",
    "UV_PYTHON_INSTALL_DIR",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER",
    "CUDA_HOME",
    "CUDA_PATH",
    "LD_LIBRARY_PATH",
    "PYTORCH_CUDA_ALLOC_CONF",
    "NVIDIA_VISIBLE_DEVICES",
    "NVIDIA_DRIVER_CAPABILITIES",
];

/// A cleared environment with only [`INHERITED_ENV`] (as this process has them) and [`OFFLINE_ENV`].
pub fn child_env(c: &mut Command) -> &mut Command {
    c.env_clear();
    for k in INHERITED_ENV {
        if let Some(v) = std::env::var_os(k) {
            c.env(k, v);
        }
    }
    c.envs(OFFLINE_ENV.iter().copied())
}

#[derive(Clone, Debug)]
pub struct Tool {
    /// liquid-finetune checkout with its `.venv` (`uv sync --frozen`, minimal profile; docs/FUMACA-1.md §2).
    pub repo: PathBuf,
    pub memory_max: String,
    /// llama.cpp checkout with `convert_hf_to_gguf.py` and `build/bin/llama-quantize` (GGUF export).
    pub llama_cpp: Option<PathBuf>,
}

#[derive(Debug, thiserror::Error)]
pub enum ToolError {
    #[error("o ambiente de treino não está instalado ({0}): rode `kalango-train ambiente instalar`")]
    Missing(PathBuf),
    #[error("liquid-finetune em {0} está no commit {1}, não no fixado {PINNED_COMMIT}")]
    WrongCommit(PathBuf, String),
    #[error("o ambiente Python do liquid-finetune não existe em {0}: rode `uv sync --frozen` (docs/FUMACA-1.md §2)")]
    NoVenv(PathBuf),
    #[error("o pacote Python `kernels` está em {0}: ele troca partes do modelo por código baixado do Hugging Face; remova-o do ambiente")]
    HubKernels(PathBuf),
}

fn home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/"))
}

/// The commit of a source folder: the checkout's, read from `.git` without running git, or what the file `COMMIT` says
/// where the system ships the files alone.
pub fn git_head(repo: &Path) -> Option<String> {
    if !repo.join(".git").exists() {
        return Some(std::fs::read_to_string(repo.join("COMMIT")).ok()?.trim().to_string());
    }
    let head = std::fs::read_to_string(repo.join(".git/HEAD")).ok()?;
    let head = head.trim();
    if let Some(r) = head.strip_prefix("ref: ") {
        if let Ok(c) = std::fs::read_to_string(repo.join(".git").join(r)) {
            return Some(c.trim().to_string());
        }
        let packed = std::fs::read_to_string(repo.join(".git/packed-refs")).ok()?;
        return packed.lines().find(|l| l.ends_with(r)).and_then(|l| l.split(' ').next()).map(str::to_string);
    }
    Some(head.to_string())
}

/// Transformers replaces layers with code fetched from the Hub when the `kernels` package can be imported (the models'
/// own files ask for it: `use_kernel_forward_from_hub`). That code is in no manifest, so the package must not be there.
pub fn no_hub_kernels(venv: &Path) -> Result<(), ToolError> {
    for lib in ["lib", "lib64"] {
        for py in std::fs::read_dir(venv.join(lib)).into_iter().flatten().flatten() {
            for e in std::fs::read_dir(py.path().join("site-packages")).into_iter().flatten().flatten() {
                let name = e.file_name().to_string_lossy().to_lowercase();
                if name == "kernels" || name.starts_with("kernels-") || name.starts_with("kernels.") {
                    return Err(ToolError::HubKernels(e.path()));
                }
            }
        }
    }
    Ok(())
}

impl Tool {
    /// `KALANGO_TRAIN_TOOL` or the installed environment ([`installed::root`]); `KALANGO_TRAIN_LLAMA_CPP` or the
    /// system's converter. A debug build also finds the folders this is developed with.
    pub fn locate() -> Result<Tool, ToolError> {
        let place = |var: &str, installed: PathBuf, developed: &str| {
            let made_here = Some(home().join(".cache/kalango-train").join(developed)).filter(|p| cfg!(debug_assertions) && !installed.exists() && p.exists());
            std::env::var_os(var).map(PathBuf::from).or(made_here).unwrap_or(installed)
        };
        let repo = place("KALANGO_TRAIN_TOOL", installed::root().join(installed::CURRENT), "liquid-finetune");
        if !repo.join("pyproject.toml").is_file() {
            return Err(ToolError::Missing(repo));
        }
        match git_head(&repo) {
            Some(c) if c == PINNED_COMMIT => {}
            Some(c) => return Err(ToolError::WrongCommit(repo, c)),
            None => return Err(ToolError::WrongCommit(repo, "desconhecido".into())),
        }
        if !repo.join(".venv/bin/python").exists() {
            return Err(ToolError::NoVenv(repo.join(".venv")));
        }
        no_hub_kernels(&repo.join(".venv"))?;
        let llama_cpp = Some(place("KALANGO_TRAIN_LLAMA_CPP", Path::new(SYSTEM).join("llama.cpp"), "llama.cpp"))
            .filter(|p| p.join("convert_hf_to_gguf.py").is_file());
        Ok(Tool { repo, llama_cpp, ..Tool::limits_only() })
    }

    /// No liquid-finetune, only the limits: for starting another program in a scope of its own
    /// ([`crate::isolated::Isolated::spawn`]).
    pub fn limits_only() -> Tool {
        Tool { repo: PathBuf::new(), memory_max: "20G".into(), llama_cpp: None }
    }

    pub fn python(&self) -> PathBuf {
        self.repo.join(".venv/bin/python")
    }

    /// `argv` at low CPU priority in a systemd scope of its own, called `unit`, with the memory limit. The scope ends when
    /// the service `<unit>-vigia` does ([`crate::isolated::Isolated::spawn`]). The environment is cleared
    /// ([`child_env`]) and only serves `systemd-run`: what is isolated gets the policy's.
    pub fn limited(&self, unit: &str, argv: &[String]) -> Command {
        let mut c = Command::new("systemd-run");
        c.args(["--user", "--scope", "--quiet", "--collect", &format!("--unit={unit}")]);
        let watch = format!("{unit}-vigia.service");
        let memory = format!("MemoryMax={}", self.memory_max);
        for p in [&memory, "MemorySwapMax=2G", "TasksMax=4096", &format!("BindsTo={watch}"), &format!("After={watch}"), "KillSignal=SIGKILL", "TimeoutStopSec=5"] {
            c.args(["-p", p]);
        }
        c.arg("--");
        c.args(["nice", "-n", "10"]).args(argv);
        child_env(&mut c);
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Secrets in the parent's environment never reach the Python child: its environment is cleared, then only the
    /// allowlist and the offline variables are set.
    #[test]
    fn no_token_reaches_the_training_process() {
        let t = Tool { repo: "/r".into(), memory_max: "8G".into(), llama_cpp: None };
        let c = t.limited("u", &["python".into(), "job.yaml".into()]);
        let set: Vec<String> = c.get_envs().filter(|(_, v)| v.is_some()).map(|(k, _)| k.to_string_lossy().into_owned()).collect();
        for k in &set {
            assert!(INHERITED_ENV.contains(&k.as_str()) || OFFLINE_ENV.iter().any(|(o, _)| o == k), "{k} reaches the child");
        }
        for secret in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY", "WANDB_API_KEY"] {
            assert!(!INHERITED_ENV.contains(&secret));
        }
        assert!(!INHERITED_ENV.iter().any(|k| k.contains("TOKEN") || k.contains("KEY") || k.contains("SECRET") || k.contains("PASS")));
        // the clearing itself, on a real child: this process has variables outside the list (cargo sets CARGO_* for
        // a test), and `env` in the child prints none of them
        let allowed = |k: &str| INHERITED_ENV.contains(&k) || OFFLINE_ENV.iter().any(|(o, _)| *o == k);
        assert!(std::env::vars_os().any(|(k, _)| !allowed(&k.to_string_lossy())), "nothing to drop in this environment");
        let mut probe = std::process::Command::new("env");
        child_env(&mut probe);
        let out = String::from_utf8(probe.output().unwrap().stdout).unwrap();
        for line in out.lines() {
            let k = line.split('=').next().unwrap_or_default();
            assert!(allowed(k), "{k} reached the child");
        }
    }

    #[test]
    fn the_child_is_offline_and_always_in_a_scope() {
        let t = Tool { repo: "/r".into(), memory_max: "8G".into(), llama_cpp: None };
        let c = t.limited("u", &["python".into(), "job.yaml".into()]);
        let argv: Vec<String> = std::iter::once(c.get_program()).chain(c.get_args()).map(|s| s.to_string_lossy().into_owned()).collect();
        assert_eq!(argv[0], "systemd-run");
        assert!(argv.ends_with(&["--", "nice", "-n", "10", "python", "job.yaml"].map(String::from)));
        for a in ["--scope", "--unit=u", "MemoryMax=8G", "BindsTo=u-vigia.service", "After=u-vigia.service", "KillSignal=SIGKILL"] {
            assert!(argv.iter().any(|b| a == b), "{a}");
        }
        let env: Vec<(String, String)> = c
            .get_envs()
            .filter_map(|(k, v)| Some((k.to_string_lossy().into_owned(), v?.to_string_lossy().into_owned())))
            .collect();
        for (k, v) in OFFLINE_ENV {
            assert!(env.contains(&(k.to_string(), v.to_string())), "{k}");
        }
    }

    #[test]
    fn the_kernels_package_is_refused() {
        let d = tempfile::tempdir().unwrap();
        let sp = d.path().join("lib/python3.12/site-packages");
        std::fs::create_dir_all(sp.join("nvidia_kernels")).unwrap();
        assert!(no_hub_kernels(d.path()).is_ok());
        for name in ["kernels", "kernels-0.12.1.dist-info"] {
            std::fs::create_dir_all(sp.join(name)).unwrap();
            assert!(matches!(no_hub_kernels(d.path()), Err(ToolError::HubKernels(_))), "{name}");
            std::fs::remove_dir(sp.join(name)).unwrap();
        }
    }

    #[test]
    fn reads_the_head_commit_from_a_ref() {
        let d = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(d.path().join(".git/refs/heads")).unwrap();
        std::fs::write(d.path().join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
        std::fs::write(d.path().join(".git/refs/heads/main"), format!("{PINNED_COMMIT}\n")).unwrap();
        assert_eq!(git_head(d.path()).as_deref(), Some(PINNED_COMMIT));
    }
}
