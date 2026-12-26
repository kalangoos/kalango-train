//! Remote backends (P5): SLURM, Modal and KubeRay. Training is local only in the KalangoOS, so this module only
//! **generates** the files a person would take to a cluster: the job file with the backend section, the `sbatch`
//! script (liquid-finetune's own generator, `auto_submit=False`) and the KubeRay `RayJob` manifest (liquid-finetune's
//! own builder). Nothing here submits, connects or reads a token.
//!
//! Secrets never go in these files: a backend section may name a secret that exists on the cluster (`secrets: [..]`),
//! never carry its value. Before anything is written, the **whole** document (the training config, the dataset, the
//! rewards and the backend section) is scanned: a key named like a secret (`token`, `secret`, `password`, `api_key`,
//! …) is refused whatever its value, and so is any value with a piece that looks like a token, inside paths and URLs
//! too.

use std::path::{Path, PathBuf};
use std::process::Stdio;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::env::Tool;
use crate::isolated;
use crate::job::{JobSpec, compose, to_yaml, validate};
use crate::output::{self, Output};
use crate::own::Passing;

/// Where a generator works, in the system's temporary folder ([`crate::files::mine`]).
pub const GENERATOR_DIR: &str = "kalango-train-gerador-";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "tipo", rename_all = "snake_case")]
pub enum Backend {
    /// B03 (`slurm:`): `job_name`, `nodes`, `ntasks_per_node`, `gpus_per_task`, `gpus_per_node`, `cpus_per_gpu`,
    /// `directives`, `setup_commands`, `output`, `error`.
    Slurm { section: Map<String, Value> },
    /// B05 (`modal:`): `app_name`, `gpu`, `timeout`, `output_volume`, `output_dir`, `detach`, `secrets`.
    Modal { section: Map<String, Value> },
    /// B06 (`kuberay:`): `image`, `namespace`, `worker_replicas`, `gpus_per_worker`, `output_dir`, `output_pvc`, `env`,
    /// `ray_version`, `head_*`, `worker_*`, `node_selector`, `tolerations`, `service_account_name`, `secrets`.
    Kuberay { section: Map<String, Value> },
}

const SLURM_KEYS: &[&str] =
    &["job_name", "nodes", "ntasks_per_node", "gpus_per_task", "gpus_per_node", "cpus_per_gpu", "directives", "setup_commands", "output", "error", "partition", "account", "time"];
const MODAL_KEYS: &[&str] = &["app_name", "gpu", "timeout", "output_volume", "output_dir", "detach", "secrets"];
const KUBERAY_KEYS: &[&str] = &[
    "image", "namespace", "worker_replicas", "gpus_per_worker", "gpu_type", "output_dir", "output_pvc", "env", "ray_version", "head_cpu", "head_memory",
    "worker_cpu", "worker_memory", "node_selector", "tolerations", "service_account_name", "secrets",
];

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum RemoteError {
    #[error("chave {1:?} não existe na seção {0}")]
    UnknownKey(&'static str, String),
    #[error("{0}.{1} parece um segredo: segredos ficam no cluster, aqui só o nome")]
    SecretValue(&'static str, String),
    #[error("a chave {1:?} (em {0}) tem nome de segredo: segredos ficam no cluster, nunca no arquivo")]
    SecretKey(&'static str, String),
    #[error("{0}: {1}")]
    Bad(&'static str, String),
    #[error("{0}")]
    Job(String),
    #[error("a geração falhou: {0}")]
    Generate(String),
}

fn looks_like_secret(s: &str) -> bool {
    const PREFIXES: &[&str] = &["hf_", "sk-", "sk_", "ghp_", "gho_", "ghs_", "github_pat_", "glpat-", "xoxb-", "xoxp-", "AKIA", "ASIA", "ak-", "as-", "AIza"];
    let t = s.trim();
    // 1. the whole value (the original rule, kept): a long run with no spaces or slashes, digits and letters mixed
    if t.len() >= 32 && !t.contains(' ') && !t.contains('/') && t.chars().any(|c| c.is_ascii_digit()) && t.chars().any(|c| c.is_ascii_alphabetic()) {
        return true;
    }
    // 2. base64-shaped runs, before any splitting on / + = (those are base64 characters)
    let b64 = |c: char| c.is_ascii_alphanumeric() || "+/=_-".contains(c);
    for run in t.split(|c: char| !b64(c)) {
        let up = run.chars().filter(char::is_ascii_uppercase).count();
        let low = run.chars().filter(char::is_ascii_lowercase).count();
        let dig = run.chars().filter(char::is_ascii_digit).count();
        if run.len() >= 32 && up >= 2 && low >= 2 && dig >= 2 && entropy(run) >= 4.0 {
            return true;
        }
    }
    // 3. every piece: paths, URLs, `k=v` pairs and lists hide tokens inside longer strings
    t.split(|c: char| c.is_whitespace() || "/:?&=,;@#\"'()[]{}<>".contains(c)).any(|piece| {
        let piece = piece.trim_matches('.');
        if PREFIXES.iter().any(|p| piece.starts_with(p)) && piece.len() >= 16 {
            return true;
        }
        if piece.len() >= 32 && piece.chars().all(|c| c.is_ascii_hexdigit()) {
            return true;
        }
        if piece.len() < 32 || !piece.chars().all(|c| c.is_ascii_alphanumeric() || "_-+.".contains(c)) {
            return false;
        }
        let digits = piece.chars().filter(char::is_ascii_digit).count();
        let up = piece.chars().any(|c| c.is_ascii_uppercase());
        let low = piece.chars().any(|c| c.is_ascii_lowercase());
        let letters = piece.chars().filter(char::is_ascii_alphabetic).count();
        // mixed case is already random-looking: fewer digits are enough
        let need = if up && low { 2 } else { 4 };
        digits >= need && letters >= 4 && entropy(piece) >= 3.5
    })
}

/// Shannon entropy in bits per character.
fn entropy(t: &str) -> f64 {
    let mut n = std::collections::HashMap::new();
    for c in t.chars() {
        *n.entry(c).or_insert(0usize) += 1;
    }
    let len = t.chars().count() as f64;
    n.values().map(|&k| { let p = k as f64 / len; -p * p.log2() }).sum()
}

/// Keys that are named like a secret but are not one, by exact path: tokenizer and generation settings of the
/// training config and of the evaluation, and the backends' `secrets` list (names of secrets kept on the cluster).
const EXEMPT_PATHS: &[&str] = &[
    "training_config.pad_token", "training_config.eos_token", "training_config.bos_token", "training_config.unk_token",
    "training_config.pad_token_id", "training_config.eos_token_id", "training_config.bos_token_id",
    "training_config.max_new_tokens", "training_config.max_tokens", "training_config.min_new_tokens",
    "evals.max_new_tokens", "modal.secrets", "kuberay.secrets",
];

/// A name that says "secret": the words below as case-insensitive substrings (plurals included), and the usual
/// key pairs.
fn secret_name(k: &str) -> bool {
    let l = k.to_ascii_lowercase();
    // the shell's working directory (`PWD`, exactly) is the one "pwd" that is not a password (DB_PWD, pwd_hash are)
    if l == "pwd" {
        return false;
    }
    ["password", "passwd", "pwd", "secret", "token", "credential", "passphrase", "apikey", "api_key", "api-key", "accesskey", "access_key", "privatekey", "private_key", "bearer", "auth"]
        .iter()
        .any(|w| l.contains(w))
}

/// `NAME=value` pieces inside a string (`export HF_TOKEN=...`, `--password=x`).
fn assigned_names(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for (i, _) in s.match_indices('=') {
        let head = &s[..i];
        let of_name = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.';
        // from the end: the first byte of a name is never inside a character
        let start = head.char_indices().rev().take_while(|(_, c)| of_name(*c)).last().map_or(head.len(), |(i, _)| i);
        let name = head[start..].trim_start_matches('-');
        if !name.is_empty() {
            out.push(name);
        }
    }
    out
}

fn scan(section: &'static str, path: &str, v: &Value) -> Result<(), RemoteError> {
    match v {
        Value::String(s) => {
            if let Some(n) = assigned_names(s).into_iter().find(|n| secret_name(n)) {
                return Err(RemoteError::SecretKey(section, format!("{path} ({n}=…)")));
            }
            if looks_like_secret(s) {
                return Err(RemoteError::SecretValue(section, path.into()));
            }
            Ok(())
        }
        Value::Array(a) => a.iter().try_for_each(|x| scan(section, path, x)),
        Value::Object(o) => {
            // a name/value pair (`env: [{name: HF_TOKEN, value: ...}]`): the name is a key too
            for nk in ["name", "key"] {
                if let Some(n) = o.get(nk).and_then(Value::as_str) {
                    if o.contains_key("value") && secret_name(n) {
                        return Err(RemoteError::SecretKey(section, format!("{path}.{n}")));
                    }
                }
            }
            o.iter().try_for_each(|(k, x)| {
                let at = if path.is_empty() { k.clone() } else { format!("{path}.{k}") };
                if secret_name(k) && !EXEMPT_PATHS.contains(&at.as_str()) {
                    return Err(RemoteError::SecretKey(section, at));
                }
                scan(section, &at, x)
            })
        }
        _ => Ok(()),
    }
}

/// The whole document, as it would be written.
pub fn scan_document(doc: &Value) -> Result<(), RemoteError> {
    scan("arquivo", "", doc)
}

impl Backend {
    pub fn name(&self) -> &'static str {
        match self {
            Backend::Slurm { .. } => "slurm",
            Backend::Modal { .. } => "modal",
            Backend::Kuberay { .. } => "kuberay",
        }
    }

    fn section(&self) -> &Map<String, Value> {
        match self {
            Backend::Slurm { section } | Backend::Modal { section } | Backend::Kuberay { section } => section,
        }
    }

    pub fn validate(&self) -> Result<(), RemoteError> {
        let (name, keys) = match self {
            Backend::Slurm { .. } => ("slurm", SLURM_KEYS),
            Backend::Modal { .. } => ("modal", MODAL_KEYS),
            Backend::Kuberay { .. } => ("kuberay", KUBERAY_KEYS),
        };
        for k in self.section().keys() {
            if !keys.contains(&k.as_str()) {
                return Err(RemoteError::UnknownKey(name, k.clone()));
            }
        }
        scan(name, "", &json!({ name: Value::Object(self.section().clone()) }))?;
        if let Backend::Kuberay { section } = self {
            if section.get("image").and_then(Value::as_str).is_none_or(|s| s.trim().is_empty()) {
                return Err(RemoteError::Bad("kuberay.image", "a imagem com o liquid-finetune é obrigatória".into()));
            }
        }
        for k in ["nodes", "gpus_per_task", "gpus_per_node", "worker_replicas", "gpus_per_worker"] {
            if let Some(v) = self.section().get(k) {
                if v.as_u64().is_none_or(|n| n == 0) {
                    return Err(RemoteError::Bad("contagem", format!("{k} = {v}")));
                }
            }
        }
        Ok(())
    }
}

/// The job file with the backend section (what liquid-finetune would read on the cluster side).
pub fn compose_remote(spec: &JobSpec, backend: &Backend) -> Result<Value, RemoteError> {
    validate(spec).map_err(|e| RemoteError::Job(e.to_string()))?;
    if spec.checkpoint.is_some() {
        return Err(RemoteError::Job("a retomada só vale nesta máquina, onde está o ponto de retomada".into()));
    }
    backend.validate()?;
    let mut c = compose(spec);
    c[backend.name()] = Value::Object(backend.section().clone());
    scan_document(&c)?;
    Ok(c)
}

/// The same, with E12 asynchronous evaluation (`sidecar`: SLURM only).
pub fn compose_remote_with_eval(spec: &JobSpec, backend: &Backend, a: &crate::bench::AsyncEval) -> Result<Value, RemoteError> {
    if !matches!(backend, Backend::Slurm { .. }) {
        return Err(RemoteError::Bad("async_eval", "o modo sidecar só existe com SLURM".into()));
    }
    let mut c = compose_remote(spec, backend)?;
    let (evals, ae) = a.sections().map_err(|e| RemoteError::Bad("async_eval", e.to_string()))?;
    c["evals"] = evals;
    c["async_eval"] = ae;
    scan_document(&c)?;
    Ok(c)
}

/// The helper run with liquid-finetune's Python: uses its own generators, never a submit path.
const GENERATOR: &str = r#"
import json, pathlib, sys, yaml
cfg_path = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2]); kind = sys.argv[3]
cfg = yaml.safe_load(cfg_path.read_text())
out.mkdir(parents=True, exist_ok=True)
from liquid_finetune.config.parser import parse_job_config
parse_job_config(str(cfg_path))  # liquid-finetune's own validation of the whole file (async_eval included)
if kind == "slurm":
    from liquid_finetune.distribution.backends.slurm import generate_slurm_script
    p = generate_slurm_script(cfg_path, cfg, out, auto_submit=False)
    print(json.dumps({"arquivo": str(p)}))
elif kind == "kuberay":
    from liquid_finetune.distribution.backends import kuberay as k
    kcfg = cfg["kuberay"]
    sub, outdir = k._build_submission_config(cfg, kcfg)
    name = cfg.get("project_name", "liquid-finetune").replace("_", "-").lower()
    manifest = k._generate_rayjob_manifest(name, name + "-config", kcfg, outdir)
    (out / "rayjob.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    (out / "configmap-trabalho.yaml").write_text(yaml.safe_dump(sub, sort_keys=False))
    print(json.dumps({"arquivo": str(out / "rayjob.yaml"), "config": str(out / "configmap-trabalho.yaml")}))
else:
    print(json.dumps({"arquivo": str(cfg_path)}))
"#;

#[derive(Clone, Debug, Serialize)]
pub struct Generated {
    pub job_file: PathBuf,
    pub files: Vec<PathBuf>,
    /// Never true: this module does not submit.
    pub submitted: bool,
}

/// A path as one word of a shell script.
fn shell_word(p: &Path) -> String {
    let s = p.display().to_string();
    let plain = |c: char| c.is_alphanumeric() || "/._-+@~".contains(c);
    if s.chars().all(plain) { s } else { format!("'{}'", s.replace('\'', "'\\''")) }
}

/// Writes `trabalho-<backend>.yaml` in `out` and, for SLURM and KubeRay, liquid-finetune's generated files. `out` may be
/// a folder of the person's: a file with one of those names stops this before anything is written.
pub fn generate(tool: &Tool, spec: &JobSpec, backend: &Backend, async_eval: Option<&crate::bench::AsyncEval>, out: &Path) -> Result<Generated, RemoteError> {
    let cfg = match async_eval {
        Some(a) => compose_remote_with_eval(spec, backend, a)?,
        None => compose_remote(spec, backend)?,
    };
    // again right before writing: whatever path built `cfg`, nothing secret reaches the disk
    scan_document(&cfg)?;
    let gen = |e: &dyn std::fmt::Display| RemoteError::Generate(e.to_string());
    let name = format!("trabalho-{}.yaml", backend.name());
    let yaml = to_yaml(&cfg);
    let out = Output::make(out).map_err(|e| gen(&e))?;
    let job_file = out.path().join(&name);
    // what each backend makes, and nothing else that may be there
    let expected: &[(&str, u32)] = match backend {
        Backend::Slurm { .. } => &[("trabalho-slurm.sh", 0o755)],
        Backend::Kuberay { .. } => &[("rayjob.yaml", 0o644), ("configmap-trabalho.yaml", 0o644)],
        _ => &[],
    };
    for file in std::iter::once(name.as_str()).chain(expected.iter().map(|(f, _)| *f)) {
        if out.kind(Path::new(file)).map_err(|e| gen(&e))?.is_some() {
            return Err(gen(&format!("{} já existe, e não é trocado: escolha outra pasta", out.path().join(file).display())));
        }
    }

    // the generator runs isolated like everything else that is Python, in a folder of its own that nothing else writes;
    // `out` may hold files of others, and is neither seen nor written from inside
    let tmp = std::env::temp_dir().canonicalize().map_err(|e| gen(&e))?;
    let own = format!("kalango-train-gerador-{}-{}", std::process::id(), train_core::time::now_ns());
    let work = Passing::new(&tmp, &own).map_err(|e| gen(&e))?;
    let here = work.here();
    let made = here.new_dir(Path::new("saidas")).map_err(|e| gen(&e))?;
    let home = here.new_dir(Path::new(isolated::HOME_DIR)).map_err(|e| gen(&e))?;
    here.write(Path::new(&name), yaml.as_bytes(), 0o600).map_err(|e| gen(&e))?;
    let private_job = here.path().join(&name);
    let mut policy = isolated::base_policy(tool, here.path(), &home, made.path()).map_err(|e| gen(&e))?;
    policy.read.push(private_job.clone());
    for p in std::iter::once(&spec.train_path).chain(&spec.val_path) {
        policy.read.push(isolated::real(p).map_err(|e| gen(&e))?);
    }
    let args = ["-c", GENERATOR, &private_job.display().to_string(), &made.path().display().to_string(), backend.name()].map(String::from);
    let log = |name: &str| here.create(Path::new(name), 0o600).map_err(|e| gen(&e));
    let stdio = [Stdio::null(), log("resposta")?.into(), log("erros")?.into()];
    let status = isolated::start(tool, "gerador de arquivos remotos", &policy, &here.path().join("isolamento.json"), &args, stdio)
        .map_err(|e| gen(&e))?
        .wait()
        .map_err(|e| gen(&e))?;
    if !status.success() {
        return Err(RemoteError::Generate(here.tail(Path::new("erros"), 1500).unwrap_or_default()));
    }
    out.write(Path::new(&name), yaml.as_bytes(), 0o644).map_err(|e| gen(&e))?;
    let mut files = Vec::new();
    for (file, mode) in expected {
        let text = made.bytes(Path::new(file), output::TEXT_MAX).map_err(|e| RemoteError::Generate(format!("{file}: {e}")))?;
        let text = String::from_utf8(text).map_err(|e| gen(&e))?;
        // made with the private folder's name, used from `out`
        let text = text.replace(&private_job.display().to_string(), &shell_word(&job_file));
        if text.contains(&here.path().display().to_string()) {
            return Err(RemoteError::Generate(format!("{file} cita a pasta temporária do gerador")));
        }
        out.write(Path::new(file), text.as_bytes(), *mode).map_err(|e| gen(&e))?;
        files.push(out.path().join(file));
    }
    Ok(Generated { job_file, files, submitted: false })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_after_a_character_of_many_bytes_is_found() {
        assert_eq!(assigned_names("export HF_TOKEN=x --password=y"), ["HF_TOKEN", "password"]);
        assert_eq!(assigned_names("senhaé=x \u{3000}TOKEN=y =z"), ["TOKEN"]);
    }

    fn map(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn a_path_is_one_word_of_the_script() {
        assert_eq!(shell_word(Path::new("/home/ana/saída/x.yaml")), "/home/ana/saída/x.yaml");
        assert_eq!(shell_word(Path::new("/a b/$(id)'s")), "'/a b/$(id)'\\''s'");
    }

    #[test]
    fn unknown_keys_and_secret_values_are_refused() {
        let b = Backend::Slurm { section: map(json!({"nodes": 1, "partiton": "gpu"})) };
        assert_eq!(b.validate(), Err(RemoteError::UnknownKey("slurm", "partiton".into())));
        let b = Backend::Modal { section: map(json!({"secrets": ["hf_abcdefghijklmnopqrstuvwxyz123456"]})) };
        assert!(matches!(b.validate(), Err(RemoteError::SecretValue("modal", _))));
        let b = Backend::Modal { section: map(json!({"secrets": ["huggingface"], "gpu": "A100"})) };
        assert_eq!(b.validate(), Ok(()));
        let b = Backend::Kuberay { section: map(json!({"worker_replicas": 1})) };
        assert!(matches!(b.validate(), Err(RemoteError::Bad("kuberay.image", _))));
        let b = Backend::Kuberay { section: map(json!({"image": "x/y:1", "worker_replicas": 0})) };
        assert!(matches!(b.validate(), Err(RemoteError::Bad("contagem", _))));
    }

    fn spec() -> JobSpec {
        // data files that exist (the job checks them), in one private folder for the whole test process
        static DIR: std::sync::OnceLock<tempfile::TempDir> = std::sync::OnceLock::new();
        let d = DIR.get_or_init(|| {
            let d = tempfile::tempdir().unwrap();
            std::fs::write(d.path().join("treino-2.jsonl"), "{}\n").unwrap();
            std::fs::write(d.path().join("validacao-2025-12-01.jsonl"), "{}\n").unwrap();
            d
        });
        let d = d.path();
        JobSpec {
            name: "remoto".into(),
            kind: crate::job::Kind::Sft,
            base_model: "LiquidAI/LFM3-1.7B".into(),
            train_path: d.join("treino-2.jsonl"),
            val_path: Some(d.join("validacao-2025-12-01.jsonl")),
            epochs: 1.0,
            batch: 4,
            grad_accum: 1,
            learning_rate: 1e-4,
            max_length: 1024,
            lora: Some(crate::job::Lora::lfm3()),
            beta: None,
            seed: 7,
            qat: None,
            extra: Default::default(),
            rewards: Vec::new(),
            checkpoint: None,
        }
    }

    /// The security review's cases: a secret in the training config (not in the backend section), a secret key name
    /// whatever its value, and a token hidden in a path or URL.
    /// Security review 2: the whole-value rule stays, hex and base64-shaped runs are secrets, mixed case needs fewer
    /// digits; names are substrings (plurals too), in name/value lists and in `NAME=value` inside strings.
    #[test]
    fn secret_values_and_names_in_every_shape_are_refused() {
        // the original whole-value rule
        assert!(looks_like_secret("kalangoabcdefghij1klmnopqrstuvwxyz"));
        // pure hex of 32+, even inside a path
        assert!(looks_like_secret("/x/0123456789abcdef0123456789abcdef/y"));
        // base64 with / + = inside (would be cut into short pieces by the per-piece split)
        assert!(looks_like_secret("chave: aGVsbG8+d29y/bGQ9PXRva2Vu/U2VjcmV0S2V5MTIzNA=="));
        // mixed case with only two digits
        assert!(looks_like_secret("run QwErTyUiOpAsDfGhJkLzXcVbNm9MqWeRt8"));
        // names: substrings and plurals, any case
        for k in ["HF_TOKEN", "hf_tokens", "dbPasswords", "client_secrets", "AWS_CREDENTIALS", "x-api-key", "Authorization"] {
            assert!(secret_name(k), "{k}");
        }
        // name/value pairs in a list
        let b = Backend::Kuberay { section: map(json!({"image": "x/y:1", "env": [{"name": "HF_TOKEN", "value": ""}]})) };
        assert!(matches!(b.validate(), Err(RemoteError::SecretKey(..))));
        let b = Backend::Kuberay { section: map(json!({"image": "x/y:1", "env": [{"name": "HF_HOME", "value": "/cache"}]})) };
        assert_eq!(b.validate(), Ok(()));
        // NAME=value inside a string
        let b = Backend::Slurm { section: map(json!({"setup_commands": ["export HF_TOKEN=abc"]})) };
        assert!(matches!(b.validate(), Err(RemoteError::SecretKey(..))));
        let b = Backend::Slurm { section: map(json!({"directives": ["--mail-password=x"]})) };
        assert!(matches!(b.validate(), Err(RemoteError::SecretKey(..))));
        let b = Backend::Slurm { section: map(json!({"setup_commands": ["export HF_HOME=/scratch/hf", "module load cuda/12.4"]})) };
        assert_eq!(b.validate(), Ok(()));
    }

    #[test]
    fn the_whole_document_is_scanned_and_secret_names_are_refused() {
        let slurm = Backend::Slurm { section: map(json!({"nodes": 1, "partition": "gpu"})) };
        // an ordinary job passes (paths with digits, model ids, LoRA modules)
        compose_remote(&spec(), &slurm).unwrap();
        // a token in training_config, through `extra`
        let mut s = spec();
        s.extra.insert("my_hub_token".into(), json!("qualquer coisa"));
        // the job's own rules refuse the key; the scan of the document would too
        assert!(matches!(compose_remote(&s, &slurm), Err(RemoteError::Job(_))));
        assert!(matches!(scan_document(&compose(&s)), Err(RemoteError::SecretKey("arquivo", k)) if k.ends_with("my_hub_token")));
        let mut s = spec();
        s.extra.insert("hub_token".into(), json!("qualquer coisa"));
        assert!(matches!(compose_remote(&s, &slurm), Err(RemoteError::Job(_))));
        let mut s = spec();
        s.extra.insert("run_name".into(), json!("https://x.example/run?key=hf_AbCdEfGhIjKlMnOpQrStUv123456"));
        assert!(matches!(compose_remote(&s, &slurm), Err(RemoteError::Job(_))));
        assert!(matches!(scan_document(&compose(&s)), Err(RemoteError::SecretValue("arquivo", _))));
        let mut s = spec();
        s.checkpoint = Some(crate::job::CheckpointRef { run: "sft-x".into(), step: 1 });
        assert!(matches!(compose_remote(&s, &slurm), Err(RemoteError::Job(m)) if m.contains("retomada")));
        // a key name alone is enough, empty value or not
        for k in ["HF_TOKEN", "wandbApiKey", "db-password", "aws_secret_access_key", "authToken", "api_key"] {
            let b = Backend::Kuberay { section: map(json!({"image": "x/y:1", "env": {k: ""}})) };
            assert!(matches!(b.validate(), Err(RemoteError::SecretKey(..))), "{k}");
        }
        // a secret hidden in a path: no exemption for '/'
        let b = Backend::Slurm { section: map(json!({"setup_commands": ["export X=/run/secrets/9f8e7d6c5b4a39281706f5e4d3c2b1a0ffeeddcc"]})) };
        assert!(matches!(b.validate(), Err(RemoteError::SecretValue(..))));
        let b = Backend::Slurm { section: map(json!({"output": "/scratch/ghp_abcdefghijklmnopqrstuvwxyz0123/log"})) };
        assert!(matches!(b.validate(), Err(RemoteError::SecretValue(..))));
        // what is not a secret: tokenizer settings, the list of cluster secret names, ordinary long paths
        // exemptions are exact paths, never a name alone
        assert!(scan_document(&json!({"training_config": {"max_new_tokens": 10, "pad_token": "<|pad|>"}, "evals": {"max_new_tokens": 64}, "modal": {"secrets": ["huggingface"]}})).is_ok());
        assert!(matches!(scan_document(&json!({"training_config": {"push_tokens": 1}})), Err(RemoteError::SecretKey(..))));
        assert!(matches!(scan_document(&json!({"slurm": {"max_new_tokens": 1}})), Err(RemoteError::SecretKey(..))));
        assert!(matches!(scan_document(&json!({"slurm": {"secrets": ["x"]}})), Err(RemoteError::SecretKey(..))));
        assert!(!looks_like_secret("/home/pessoa/Documentos/repositorios/kalango-train-worktrees/ciclo/testes/ciclo/recuperacao-treino.jsonl"));
        assert!(!looks_like_secret("LiquidAI/LFM2.5-Embedding-350M"));
        // "pwd" is a password name (DB_PWD) as a key, as a name/value pair and as NAME=value; only bare PWD passes
        let b = Backend::Kuberay { section: map(json!({"image": "x/y:1", "env": {"DB_PWD": "x"}})) };
        assert!(matches!(b.validate(), Err(RemoteError::SecretKey(..))), "DB_PWD como chave");
        let b = Backend::Kuberay { section: map(json!({"image": "x/y:1", "env": [{"name": "DB_PWD", "value": "x"}]})) };
        assert!(matches!(b.validate(), Err(RemoteError::SecretKey(..))), "DB_PWD como name/value");
        let b = Backend::Slurm { section: map(json!({"setup_commands": ["export DB_PWD=x"]})) };
        assert!(matches!(b.validate(), Err(RemoteError::SecretKey(..))), "DB_PWD=valor");
        let b = Backend::Slurm { section: map(json!({"setup_commands": ["cd $PWD", "export PWD=/scratch/job"]})) };
        assert!(b.validate().is_ok(), "PWD, o diretório de trabalho, passa");
    }
}
