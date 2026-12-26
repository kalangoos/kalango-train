//! A `llama-server` of our own for a candidate (or for the agent's path in a smoke test), on its own Unix socket.
//! The system's model server (`modelo.sock`) is never started, stopped or restarted from here.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use train_eval::frontier::ModelProvenance;
use train_eval::gate::CANCELLED;
use train_eval::local::{Endpoint, chat, model_id};
use train_eval::served::ServedModel;
use train_eval::suite::{Case, score};
use train_runner::isolated::Isolated;
use train_runner::output::{self, Output};

/// The `llama-server` of the system, the one its agent uses. `KALANGO_TRAIN_LLAMA_SERVER` names another, as it must where
/// this is developed outside KalangoOS.
pub fn server_binary() -> PathBuf {
    std::env::var_os("KALANGO_TRAIN_LLAMA_SERVER").map(PathBuf::from).unwrap_or_else(|| "/usr/lib/kalango/llama-server".into())
}

/// In a scope of its own, as a training ([`Isolated`]), with the memory limit and none of this app's environment: ended
/// when dropped, and also when this app ends in any way, so a model never stays in the GPU's memory with nobody to answer.
/// Not in the sandbox, which lets no socket be opened.
pub struct LlamaServer {
    server: Isolated,
    pub socket: PathBuf,
    /// The folder of the socket, and the socket the child made there.
    made: Option<(Output, output::Made)>,
    pub ready_s: f64,
}

/// ": what it said last". The log goes away with its folder, so a path to it would lead nowhere.
fn last_line(log: &Path) -> String {
    let said = train_runner::files::tail(log, 16 << 10);
    let last = said.lines().map(output::clean).rfind(|l| !l.trim().is_empty());
    last.map(|l| format!(": {}", l.trim().chars().take(200).collect::<String>())).unwrap_or_default()
}

impl LlamaServer {
    /// `socket` and `log` are new: what has one of the names stays, and no server starts.
    pub fn start(model: &Path, socket: &Path, log: &Path, timeout: Duration) -> Result<LlamaServer, String> {
        LlamaServer::start_watched(model, socket, log, timeout, &|| true)
    }

    /// [`LlamaServer::start`], given up (the server killed) as soon as `go_on` says no: [`CANCELLED`].
    pub fn start_watched(model: &Path, socket: &Path, log: &Path, timeout: Duration, go_on: &dyn Fn() -> bool) -> Result<LlamaServer, String> {
        LlamaServer::begin(model, None, socket, log, timeout, go_on)
    }

    /// With the file that reads images for `model` (`mmproj`), exported beside it.
    pub fn seeing(model: &Path, eyes: Option<&Path>, socket: &Path, log: &Path, timeout: Duration) -> Result<LlamaServer, String> {
        LlamaServer::begin(model, eyes, socket, log, timeout, &|| true)
    }

    fn begin(model: &Path, eyes: Option<&Path>, socket: &Path, log: &Path, timeout: Duration, go_on: &dyn Fn() -> bool) -> Result<LlamaServer, String> {
        let (folder, name) = output::split(socket).map_err(|e| format!("{}: {e}", socket.display()))?;
        if folder.kind(name).map_err(|e| format!("{}: {e}", socket.display()))?.is_some() {
            return Err(format!("{} já existe, e não é trocado", socket.display()));
        }
        let logf = output::split(log).and_then(|(dir, name)| dir.create(name, 0o600)).map_err(|e| format!("{}: {e}", log.display()))?;
        let err = logf.try_clone().map_err(|e| e.to_string())?;
        let program = server_binary();
        if !program.is_file() {
            return Err(format!("não achei o llama-server em {}", program.display()));
        }
        let mut argv: Vec<String> = [program.as_path(), Path::new("--model"), model, Path::new("--host"), socket].map(|p| p.display().to_string()).into();
        argv.extend(["--jinja", "--ctx-size", "8192", "-ngl", "99", "--parallel", "1"].map(String::from));
        if let Some(e) = eyes {
            argv.extend(["--mmproj".into(), e.display().to_string()]);
        }
        let mut server = Isolated::spawn_alone("llama-server", &argv, [Stdio::null(), logf.into(), err.into()]).map_err(|e| format!("llama-server: {e}"))?;
        let ep = Endpoint::Unix(socket.to_path_buf());
        let t = Instant::now();
        while t.elapsed() < timeout {
            if !go_on() {
                return Err(CANCELLED.into());
            }
            if model_id(&ep).is_some() {
                let made = folder.made(name).ok().map(|m| (folder, m));
                return Ok(LlamaServer { server, socket: socket.to_path_buf(), made, ready_s: t.elapsed().as_secs_f64() });
            }
            if let Ok(Some(st)) = server.try_wait() {
                return Err(format!("llama-server saiu com {st}{}", last_line(log)));
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        Err(format!("llama-server não ficou pronto em {} s{}", timeout.as_secs(), last_line(log)))
    }

    pub fn endpoint(&self) -> Endpoint {
        Endpoint::Unix(self.socket.clone())
    }

    /// The PID of the `llama-server` started here.
    pub fn pid(&self) -> i32 {
        self.server.pid() as i32
    }

    /// This server as the gate sees it ([`ServedModel::own`]): answered by this child, serving exactly `sha256`.
    pub fn served(&self, sha256: &str, recorded: ModelProvenance, pins: &[(&str, &str)]) -> Result<ServedModel, String> {
        ServedModel::own(self.endpoint(), self.pid(), sha256, recorded, pins)
    }
}

/// The system's model, for answers that may go to a cloud judge. The system's server itself never answers them:
/// when the process behind its socket serves a pinned factory file, that same file (as identified: device, inode and
/// bytes) is loaded on a `llama-server` started here in `dir`, a child of this process, without adapters, and only
/// that server answers (checked again by [`ServedModel::own`]: the child, the pinned bytes). When the system serves
/// anything else, it comes back as identified (unknown: never judged in the cloud) and no server is started. The
/// server, when there is one, lives as long as the second value.
pub fn system_model_for_judging(dir: &Path, pins: &[(&str, &str)]) -> Result<(ServedModel, Option<LlamaServer>), String> {
    let sys = ServedModel::system(Endpoint::system_model(), pins);
    let file = match (sys.provenance(), sys.identified()) {
        (ModelProvenance::Factory, Some(id)) => id.clone(),
        _ => return Ok((sys, None)),
    };
    let srv = LlamaServer::start(&file.path, &dir.join("fabrica.sock"), &dir.join("fabrica.log"), Duration::from_secs(600))?;
    let own = srv.served(&file.sha256, ModelProvenance::Factory, pins)?;
    Ok((own, Some(srv)))
}

impl Drop for LlamaServer {
    fn drop(&mut self) {
        let _ = self.server.kill_scope();
        if let Some((folder, socket)) = &self.made {
            let _ = folder.unmake(socket);
        }
    }
}

/// Smoke test of a model file: it loads, and answers the first exact-argument case and the first "never" case of
/// `cases` correctly. `Ok` carries what happened; the caller decides (the promotion requires every case passed).
pub fn smoke(model: &Path, socket: &Path, log: &Path, cases: &[Case]) -> Result<Value, String> {
    smoke_watched(model, socket, log, cases, &|_| true)
}

/// Where a [`smoke_watched`] test is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmokeStep {
    Loading,
    Asking,
}

/// [`smoke`], telling `watch` where it is (again and again while the model loads and answers); `false` stops it:
/// [`CANCELLED`]. Without a case of both kinds there is no test, and that is an error.
pub fn smoke_watched(model: &Path, socket: &Path, log: &Path, cases: &[Case], watch: &dyn Fn(SmokeStep) -> bool) -> Result<Value, String> {
    let first = |cat: &str| cases.iter().find(|c| c.category == cat).ok_or_else(|| format!("a fumaça precisa de um caso {cat}"));
    ask_watched(model, socket, log, &[first("exact_args")?, first("never")?], watch)
}

/// Asks every one of `cases` to `model` on a server of its own and scores the answers, as [`smoke_watched`] tells it.
pub fn ask_watched(model: &Path, socket: &Path, log: &Path, cases: &[&Case], watch: &dyn Fn(SmokeStep) -> bool) -> Result<Value, String> {
    let mut srv = LlamaServer::start_watched(model, socket, log, Duration::from_secs(600), &|| watch(SmokeStep::Loading))?;
    let ep = srv.endpoint();
    let mut out = Vec::new();
    for c in cases {
        let a = std::thread::scope(|s| {
            let answer = s.spawn(|| chat(&ep, &c.messages, &c.tools));
            loop {
                if !watch(SmokeStep::Asking) {
                    // without its server the question ends at once
                    let _ = srv.server.cancel(Duration::ZERO);
                    let _ = answer.join();
                    return Err(CANCELLED.to_owned());
                }
                if answer.is_finished() {
                    return answer.join().unwrap_or_else(|_| Err("a pergunta falhou".into()));
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        })?;
        let r = score(c, &a);
        out.push(json!({"caso": c.id, "categoria": c.category, "passou": r.pass, "resposta": r.answer}));
    }
    Ok(json!({"pronto_em_s": srv.ready_s, "modelo_servido": model_id(&ep), "casos": out}))
}

/// How many cases of an [`ask_watched`] result passed, and how many it had.
pub fn passed(v: &Value) -> (usize, usize) {
    let c = v["casos"].as_array().map(Vec::as_slice).unwrap_or_default();
    (c.iter().filter(|c| c["passou"] == true).count(), c.len())
}

/// Whether every case of a [`smoke`] result passed.
pub fn smoke_passed(v: &Value) -> bool {
    let (ok, of) = passed(v);
    of > 0 && ok == of
}
