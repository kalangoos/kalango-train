//! P6: public-style benchmarks through liquid-finetune's own evaluator (`liquid-finetune eval`, E01/E02), and the
//! `async_eval` section (E12) for the remote files.
//!
//! The standalone evaluation runs a GGUF with the `llama_cpp` backend. The evaluator is isolated like a training run
//! ([`crate::sandbox`]) and so has no socket to talk to a server: it writes each question on its output and this
//! process asks a `llama-server` of its own (on a Unix socket, stopped at the end; never the system's server), which
//! is the only thing an isolated evaluator can ask for. The server itself is llama.cpp reading a GGUF: it runs no
//! Python and is not isolated. Metrics are liquid-finetune's
//! (`short_answer`, `mcq_gen`, `gsm8k`, `bleu`, `rouge_l`); `logprob_zero_shot` needs the `hf` backend (no
//! log-probs in llama.cpp's path there) and the `vllm` backend does not run LFM3, so both are refused here.

use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::env::Tool;
use crate::isolated::{self, Isolated, IsolatedError};
use crate::kept;
use crate::job::to_yaml;
use crate::own::Own;
use crate::run::Leftovers;
use crate::output::{Output, TEXT_MAX};

pub const GENERATION_METRICS: &[&str] = &["short_answer", "mcq_gen", "gsm8k", "bleu", "rouge_l"];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Benchmark {
    pub name: String,
    pub path: PathBuf,
    pub metric: String,
    #[serde(default)]
    pub limit: Option<u32>,
    /// `short_answer` only: `contains` (default) or `any_in_array`.
    #[serde(default)]
    pub match_mode: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalSpec {
    pub name: String,
    /// The GGUF file to evaluate.
    pub gguf: PathBuf,
    pub benchmarks: Vec<Benchmark>,
    pub max_new_tokens: u32,
    pub server_binary: PathBuf,
}

#[derive(Debug, thiserror::Error)]
pub enum BenchError {
    #[error("valor inválido em {0}: {1}")]
    Bad(&'static str, String),
    #[error("a métrica {0} não roda no backend llama_cpp")]
    Metric(String),
    #[error("o arquivo {0} não existe")]
    Missing(PathBuf),
    #[error("{0}")]
    Io(String),
    #[error(transparent)]
    Isolated(#[from] IsolatedError),
    #[error(transparent)]
    Own(#[from] crate::own::OwnError),
    #[error("o llama-server da avaliação não ficou pronto; veja {0}")]
    Server(PathBuf),
    #[error("a avaliação terminou sem o resultado de {0}; veja {1}")]
    Incomplete(String, PathBuf),
    #[error("a avaliação falhou (código {0:?}); veja {1}")]
    Failed(Option<i32>, PathBuf),
}

pub fn validate(s: &EvalSpec) -> Result<(), BenchError> {
    if s.name.is_empty() || !s.name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        return Err(BenchError::Bad("name", s.name.clone()));
    }
    if s.gguf.extension().and_then(|e| e.to_str()) != Some("gguf") || !s.gguf.is_file() {
        return Err(BenchError::Missing(s.gguf.clone()));
    }
    if !s.server_binary.is_file() {
        return Err(BenchError::Missing(s.server_binary.clone()));
    }
    if s.benchmarks.is_empty() {
        return Err(BenchError::Bad("benchmarks", "nenhum".into()));
    }
    if !(1..=4096).contains(&s.max_new_tokens) {
        return Err(BenchError::Bad("max_new_tokens", s.max_new_tokens.to_string()));
    }
    for b in &s.benchmarks {
        if !GENERATION_METRICS.contains(&b.metric.as_str()) {
            return Err(BenchError::Metric(b.metric.clone()));
        }
        if !b.path.is_file() {
            return Err(BenchError::Missing(b.path.clone()));
        }
        if let Some(m) = &b.match_mode {
            if b.metric != "short_answer" || !matches!(m.as_str(), "contains" | "any_in_array") {
                return Err(BenchError::Bad("match_mode", m.clone()));
            }
        }
    }
    Ok(())
}

/// The file `liquid-finetune eval` reads.
pub fn compose(s: &EvalSpec) -> Value {
    let abs = |p: &Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf()).display().to_string();
    let benches: Vec<Value> = s
        .benchmarks
        .iter()
        .map(|b| {
            let mut m = Map::new();
            m.insert("name".into(), json!(b.name));
            m.insert("path".into(), json!(abs(&b.path)));
            m.insert("metric".into(), json!(b.metric));
            if let Some(l) = b.limit {
                m.insert("limit".into(), json!(l));
            }
            if let Some(mm) = &b.match_mode {
                m.insert("match_mode".into(), json!(mm));
            }
            Value::Object(m)
        })
        .collect();
    json!({
        "project_name": s.name,
        "checkpoint": abs(&s.gguf),
        "modality": "text",
        "evals": {"max_new_tokens": s.max_new_tokens, "benchmarks": benches},
        // liquid-finetune starts no server when it is given an address; the launcher never uses this one
        "backend": {"type": "llama_cpp", "base_url": "http://kalango"},
    })
}

#[derive(Clone, Debug, Serialize)]
pub struct EvalOutcome {
    pub metrics: Map<String, Value>,
    pub wall_s: f64,
}

/// Runs liquid-finetune's evaluator, isolated, on the GGUF served by a `llama-server` of this run, in `work`, a new or
/// empty folder.
pub fn run(tool: &Tool, s: &EvalSpec, work: &Path) -> Result<EvalOutcome, BenchError> {
    validate(s)?;
    let io = |e: std::io::Error| BenchError::Io(e.to_string());
    let leftovers = Leftovers(Own::begin(work)?);
    let own = &leftovers.0;
    let (here, work) = (own.here(), own.path());
    let cfg = work.join("avaliacao.yaml");
    let output = own.make("saidas").map_err(io)?.path().to_path_buf();
    let log = work.join("avaliacao.log");
    here.write(Path::new("avaliacao.yaml"), to_yaml(&compose(s)).as_bytes(), 0o600).map_err(io)?;

    let mut policy = isolated::base_policy(tool, work, &own.make(isolated::HOME_DIR).map_err(io)?, &output)?;
    let launcher = isolated::launcher(here)?;
    policy.read.extend([launcher.clone(), cfg.clone()]);
    for b in &s.benchmarks {
        policy.read.push(isolated::real(&b.path)?);
    }
    // the model is on the server: the evaluator only compares texts
    policy.env.insert("CUDA_VISIBLE_DEVICES".into(), String::new());
    let args = [launcher.display().to_string(), "eval".into(), cfg.display().to_string(), output.join("metricas.json").display().to_string()];

    let t = Instant::now();
    let (_server, socket) = serve(tool, s, here)?;
    let logf = here.create(Path::new("avaliacao.log"), 0o600).map_err(io)?;
    // the evaluator shows samples as it goes: only what carries none is written ([`kept`])
    let (prints, err) = std::io::pipe().map_err(io)?;
    let mut child = isolated::start(tool, "avaliação", &policy, &work.join("isolamento.json"), &args, [Stdio::piped(), Stdio::piped(), err.into()])?;
    let (answers, questions, _) = child.pipes();
    let pipes = questions.zip(answers);
    let status = std::thread::scope(|th| {
        let shown = logf.try_clone();
        th.spawn(move || shown.map(|f| kept::pump(prints, f)));
        if let Some((questions, answers)) = pipes {
            let socket = &socket;
            th.spawn(move || answer(questions, answers, socket, logf));
        }
        // ends everything the evaluator started, which closes the pipes and ends the thread
        child.wait()
    });
    let left = isolated::delete_private(own);
    let status = status?;
    left.map_err(BenchError::Io)?;
    if !status.success() {
        return Err(BenchError::Failed(status.code(), log));
    }
    let metrics = metrics_of(&output).map_err(|e| BenchError::Io(format!("metricas.json: {e}")))?;
    // the evaluator goes on when a benchmark fails and only says so in its log
    if let Some(b) = s.benchmarks.iter().find(|b| !metrics.keys().any(|k| k.starts_with(&format!("benchmark/{}/", b.name)))) {
        return Err(BenchError::Incomplete(b.name.clone(), log));
    }
    Ok(EvalOutcome { metrics, wall_s: t.elapsed().as_secs_f64() })
}

/// The evaluator's result, written by an isolated process: names and numbers, nothing else.
fn metrics_of(output: &Path) -> std::io::Result<Map<String, Value>> {
    match Output::open(output)?.json(Path::new("metricas.json"), TEXT_MAX)? {
        Value::Object(m) if m.values().all(Value::is_number) => Ok(m),
        _ => Err(std::io::Error::other("não é uma lista de métricas com números")),
    }
}

/// A `llama-server` for this evaluation, ready to answer, stopped when dropped.
fn serve(tool: &Tool, s: &EvalSpec, here: &Output) -> Result<(Isolated, PathBuf), BenchError> {
    let io = |e: std::io::Error| BenchError::Io(e.to_string());
    let work = here.path();
    let socket = work.join("avaliacao.sock");
    let log = work.join("llama-server.log");
    let out = here.create(Path::new("llama-server.log"), 0o600).map_err(io)?;
    let err = out.try_clone().map_err(io)?;
    let gguf = isolated::real(&s.gguf)?;
    let mut argv: Vec<String> = [&s.server_binary, Path::new("--model"), &gguf, Path::new("--host"), &socket].map(|p| p.display().to_string()).into();
    argv.extend(["--ctx-size", "4096", "--jinja", "--n-gpu-layers", "999", "--parallel", "1"].map(String::from));
    let mut server = Isolated::spawn(tool, "llama-server", &argv, None, [Stdio::null(), out.into(), err.into()])?;
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(300) && matches!(server.try_wait(), Ok(None)) {
        if http(&socket, "GET", "/health", "", Duration::from_secs(5)).is_ok_and(|(status, _)| status == 200) {
            return Ok((server, socket));
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    Err(BenchError::Server(log))
}

/// The largest question taken from the evaluator.
const MAX_QUESTION: u64 = 16 << 20;

/// Until the evaluator closes its side: one question per line, asked to the server's chat and answered in one line. The
/// isolated process chooses only the body of that one call. Other lines (the isolation's own) go to the log as
/// [`kept::Filter`] lets them.
fn answer(questions: impl Read, mut answers: impl Write, socket: &Path, mut log: std::fs::File) {
    let mut from = BufReader::new(questions);
    let mut known = kept::Filter::default();
    loop {
        let mut line = String::new();
        match (&mut from).take(MAX_QUESTION).read_line(&mut line) {
            Ok(n) if n > 0 && line.ends_with('\n') => {}
            _ => return,
        }
        if !line.starts_with('{') {
            let _ = known.line(&line).map(|l| writeln!(log, "{l}"));
            continue;
        }
        let reply = match http(socket, "POST", "/v1/chat/completions", line.trim_end(), Duration::from_secs(600)) {
            Ok((200, body)) => serde_json::from_slice::<Value>(&body).map_or_else(|e| json!({"error": e.to_string()}), |b| json!({"body": b})),
            Ok((status, _)) => json!({"error": format!("o llama-server respondeu {status}")}),
            Err(e) => json!({"error": e.to_string()}),
        };
        if writeln!(answers, "{reply}").and_then(|_| answers.flush()).is_err() {
            return;
        }
    }
}

/// One HTTP/1.0 request on a Unix socket (so the answer is never chunked): status and body.
fn http(socket: &Path, method: &str, path: &str, body: &str, timeout: Duration) -> std::io::Result<(u16, Vec<u8>)> {
    let mut s = UnixStream::connect(socket)?;
    s.set_read_timeout(Some(timeout))?;
    let request = format!("{method} {path} HTTP/1.0\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len());
    s.write_all(request.as_bytes())?;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw)?;
    let bad = || std::io::Error::other("resposta HTTP inválida");
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n").ok_or_else(bad)?;
    let status = std::str::from_utf8(&raw[..split]).ok().and_then(|h| h.split(' ').nth(1)?.parse().ok()).ok_or_else(bad)?;
    Ok((status, raw.split_off(split + 4)))
}

/// E12: the `async_eval` section a SLURM job may carry (`sidecar`: one `sbatch` per checkpoint running vLLM). It is
/// only written into the remote files ([`crate::remote`]); `reserved` (E13) needs vLLM with LFM3 and is refused.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AsyncEval {
    pub vllm_gpus: u32,
    pub time: String,
    #[serde(default)]
    pub partition: Option<String>,
    pub benchmarks: Vec<Benchmark>,
    pub max_new_tokens: u32,
}

impl AsyncEval {
    /// `(evals, async_eval)` sections. Benchmark paths stay as given: they are paths on the cluster.
    pub fn sections(&self) -> Result<(Value, Value), BenchError> {
        if self.vllm_gpus == 0 {
            return Err(BenchError::Bad("vllm_gpus", "0".into()));
        }
        if self.benchmarks.is_empty() {
            return Err(BenchError::Bad("benchmarks", "nenhum".into()));
        }
        for b in &self.benchmarks {
            if !GENERATION_METRICS.contains(&b.metric.as_str()) {
                return Err(BenchError::Metric(b.metric.clone()));
            }
        }
        let benches: Vec<Value> = self
            .benchmarks
            .iter()
            .map(|b| {
                let mut v = json!({"name": b.name, "path": b.path.display().to_string(), "metric": b.metric});
                if let Some(l) = b.limit {
                    v["limit"] = json!(l);
                }
                v
            })
            .collect();
        let mut sbatch = json!({"time": self.time, "extra_args": []});
        if let Some(p) = &self.partition {
            sbatch["partition"] = json!(p);
        }
        Ok((
            json!({"max_new_tokens": self.max_new_tokens, "benchmarks": benches}),
            json!({"mode": "sidecar", "vllm_gpus": self.vllm_gpus, "tensor_parallel_size": 1, "sbatch": sbatch, "on_overlap": "skip", "failure": {"max_consecutive": 3}}),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(d: &Path) -> EvalSpec {
        let g = d.join("m.gguf");
        std::fs::write(&g, b"GGUF").unwrap();
        let b = d.join("b.jsonl");
        std::fs::write(&b, "{}\n").unwrap();
        let srv = d.join("llama-server");
        std::fs::write(&srv, b"").unwrap();
        EvalSpec {
            name: "geral".into(),
            gguf: g,
            benchmarks: vec![Benchmark { name: "geral".into(), path: b, metric: "short_answer".into(), limit: Some(5), match_mode: None }],
            max_new_tokens: 64,
            server_binary: srv,
        }
    }

    #[test]
    fn the_eval_file_and_its_rules() {
        let d = tempfile::tempdir().unwrap();
        let s = spec(d.path());
        validate(&s).unwrap();
        let c = compose(&s);
        assert_eq!(c["backend"]["type"], "llama_cpp");
        assert!(c["backend"].get("server_binary").is_none());
        assert_eq!(c["evals"]["benchmarks"][0]["limit"], 5);
        let mut bad = s.clone();
        bad.benchmarks[0].metric = "logprob_zero_shot".into();
        assert!(matches!(validate(&bad), Err(BenchError::Metric(m)) if m == "logprob_zero_shot"));
        let mut bad = s.clone();
        bad.benchmarks[0].match_mode = Some("regex".into());
        assert!(matches!(validate(&bad), Err(BenchError::Bad("match_mode", _))));
        let a = AsyncEval { vllm_gpus: 1, time: "00:30:00".into(), partition: None, benchmarks: s.benchmarks.clone(), max_new_tokens: 64 };
        let (e, ae) = a.sections().unwrap();
        assert_eq!(ae["mode"], "sidecar");
        assert_eq!(e["benchmarks"][0]["metric"], "short_answer");
    }

    /// The isolated evaluator can only ask the chat: what it writes is a body, never a path or a header.
    #[test]
    fn questions_reach_only_the_chat_of_this_server() {
        let d = tempfile::tempdir().unwrap();
        let socket = d.path().join("s");
        let listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
        let server = std::thread::spawn(move || {
            (0..2)
                .map(|i| {
                    let (mut c, _) = listener.accept().unwrap();
                    let mut buf = [0u8; 4096];
                    let n = c.read(&mut buf).unwrap();
                    let (status, body) = [("200 OK", r#"{"ok": 1}"#), ("500 X", "segredo do servidor")][i];
                    write!(c, "HTTP/1.1 {status}\r\nA: b\r\n\r\n{body}").unwrap();
                    String::from_utf8_lossy(&buf[..n]).into_owned()
                })
                .collect::<Vec<_>>()
        });
        let log = d.path().join("log");
        let mut out = Vec::new();
        let asked = "# isolamento: ativo\nGET /slots HTTP/1.1\n{\"a\": \"GET /props HTTP/1.1\"}\n{\"b\": 2}\n{\"cortada\": ";
        answer(asked.as_bytes(), &mut out, &socket, std::fs::File::create(&log).unwrap());
        let got = server.join().unwrap();
        assert!(got.iter().all(|r| r.starts_with("POST /v1/chat/completions HTTP/1.0\r\n")), "{got:?}");
        assert!(got[0].ends_with("{\"a\": \"GET /props HTTP/1.1\"}"));
        let out = String::from_utf8(out).unwrap();
        assert_eq!(out.lines().collect::<Vec<_>>(), [r#"{"body":{"ok":1}}"#, r#"{"error":"o llama-server respondeu 500"}"#]);
        assert_eq!(std::fs::read_to_string(log).unwrap(), "# isolamento: ativo\n", "the other line may be a sample");
    }

    #[test]
    fn metrics_are_read_from_the_run_and_nowhere_else() {
        let d = tempfile::tempdir().unwrap();
        let (out, file) = (d.path().join("saidas"), d.path().join("saidas/metricas.json"));
        std::fs::create_dir(&out).unwrap();
        std::fs::write(&file, r#"{"benchmark/a/score": 0.5}"#).unwrap();
        assert_eq!(metrics_of(&out).unwrap()["benchmark/a/score"], 0.5);
        for bad in [r#"{"a": "texto"}"#, "[1]", r#"{"a": {"b": 1}}"#] {
            std::fs::write(&file, bad).unwrap();
            assert!(metrics_of(&out).is_err(), "{bad}");
        }
        std::fs::remove_file(&file).unwrap();
        std::fs::write(d.path().join("fora.json"), r#"{"a": 1}"#).unwrap();
        std::os::unix::fs::symlink("../fora.json", &file).unwrap();
        assert!(metrics_of(&out).unwrap_err().to_string().contains("atalho"));
    }
}
