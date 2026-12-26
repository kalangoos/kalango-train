//! What every isolated child has in common (a training run, an export, an evaluation): the base of its policy, its
//! temporary HOME, and its end. The child and everything it starts live in one systemd scope of their own, and the end
//! of the child is the end of all of them: they are killed through the scope's cgroup, which a process cannot leave by
//! changing its session or process group.
//!
//! The end of this app is their end too, also when it is killed and can do nothing. The user's systemd sees to it: the
//! scope is bound to a small service of its own ([`watch`]) that ends with this app, and systemd ends the scope with the
//! service however the service ends, killed or stopped included. A guard inside the scope ([`guard`]) does the same
//! sooner and without systemd: it waits on a pipe whose other end only this app has open. This app ends the run if the
//! guard goes. What a machine that lost all of them still has is ended on the next opening ([`end_leftovers`]).
//!
//! No other way of keeping a process exists here: the trainer, the converter, the evaluator, the generator and our own
//! `llama-server`s are all an [`Isolated`], in one table ([`live`]) that closing the window ends ([`stop_all`]).

use std::collections::BTreeMap;
use std::io::{PipeWriter, Read};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::os::unix::process::ExitStatusExt;
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::env::{OFFLINE_ENV, Tool, ToolError, no_hub_kernels};
use crate::installed;
use crate::output::{self, Output};
use crate::own::Own;
use crate::sandbox::{self, Policy};

#[derive(Debug, thiserror::Error)]
pub enum IsolatedError {
    #[error(transparent)]
    Tool(#[from] ToolError),
    #[error(transparent)]
    Broken(#[from] installed::Broken),
    #[error("não dá para isolar o processo, e nada foi executado: {0}")]
    Sandbox(String),
    #[error("não foi possível iniciar o processo: {0}")]
    Spawn(String),
    #[error("o processo terminou, mas deixou outros que não puderam ser encerrados ({0})")]
    Leftover(PathBuf),
    #[error("o programa está fechando: nada mais começa")]
    Closing,
    #[error("E/S em {0}: {1}")]
    Io(PathBuf, String),
}

/// The runner's own Python starter (`launcher.py`), for what liquid-finetune only does through sockets.
pub const LAUNCHER: &str = include_str!("launcher.py");

/// Session variables the child keeps: language, terminal and the GPU driver's. Nothing that says where a service is.
const KEPT_ENV: &[&str] = &[
    "LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE", "LC_NUMERIC", "TZ", "TERM", "USER", "LOGNAME", "CUDA_DEVICE_ORDER",
    "PYTORCH_CUDA_ALLOC_CONF", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES",
];

/// How long systemd may take to make the scope on a busy machine.
const SCOPE_WAIT: Duration = Duration::from_secs(if cfg!(test) { 8 } else { 30 });

/// Name of the units of a run: `<UNIT><PID of this app>-<its start>-<n>`.
const UNIT: &str = "kalango-treino-";

/// Without news of the service for this long, systemd takes it for dead and the run with it.
const WATCHDOG: Duration = Duration::from_secs(if cfg!(test) { 8 } else { 30 });

/// The child's temporary HOME inside its work folder.
pub const HOME_DIR: &str = "casa";

fn io(p: &Path, e: impl std::fmt::Display) -> IsolatedError {
    IsolatedError::Io(p.to_path_buf(), e.to_string())
}

pub fn real(p: &Path) -> Result<PathBuf, IsolatedError> {
    p.canonicalize().map_err(|e| io(p, e))
}

/// Writes the launcher into `work`, to be granted for reading.
pub fn launcher(work: &Output) -> Result<PathBuf, IsolatedError> {
    let p = work.path().join("lancador.py");
    work.write(Path::new("lancador.py"), LAUNCHER.as_bytes(), 0o600).map_err(|e| io(&p, e))?;
    real(&p)
}

/// What a child of ours used in its folder and is not a result: the temporary HOME, the copies of the person's data and
/// the workshop of an export.
const PRIVATE: [&str; 3] = [HOME_DIR, crate::inputs::DATA_DIR, WORKSHOP];

pub const WORKSHOP: &str = ".exportacao";

/// Deletes [`PRIVATE`] from a folder nothing runs in any more. The error is for the person: a copy of her data is left.
pub fn delete_private(work: &Own) -> Result<(), String> {
    let left: Vec<String> = PRIVATE.iter().filter_map(|d| work.delete(d).err()).map(|e| e.to_string()).collect();
    if left.is_empty() {
        return Ok(());
    }
    Err(format!("não deu para apagar tudo o que a execução usou; pode haver uma cópia dos seus dados em {}: {}", work.path().display(), left.join("; ")))
}

fn clean(own: Own) -> Result<(), String> {
    if own.is_passing() { own.end().map_err(|e| e.to_string()) } else { delete_private(&own) }
}

/// On opening: finishes what a run of an app that is gone left undone. `runs` is the folder this app makes its runs in,
/// never one the person chose. Only a run with its record ([`crate::own`]) is touched, and the export inside it. Returns
/// what is still left, for the person: also the old runs without a record, which only she can delete.
pub fn tidy(runs: &Path) -> Vec<String> {
    let mut left = Vec::new();
    let all = Output::open(runs).and_then(|o| o.list(1)).unwrap_or_default();
    for run in all.into_iter().filter(|e| e.kind == output::Kind::Dir).map(|e| runs.join(e.rel)) {
        let state = crate::run::RunState::read(&run);
        for work in [run.clone(), run.join("gguf")] {
            match Own::open(&work) {
                Ok(Some(own)) if !own.working() && !state.as_ref().is_some_and(|s| s.running()) => left.extend(clean(own).err()),
                Ok(Some(_)) | Err(_) => {}
                Ok(None) if state.is_some() && work == run && PRIVATE.iter().any(|d| run.join(d).is_dir() || run.join("gguf").join(d).is_dir()) => left.push(format!(
                    "{} é de uma execução sem registro de quem a criou, e o Kalango Train não apaga nada dela: pode haver ali uma cópia dos seus dados",
                    work.display()
                )),
                Ok(None) => {}
            }
        }
    }
    left
}

/// Whether the process `<pid><sep><start>` says is there still; `None` when that is not what it says.
fn alive_part(s: &str, sep: char) -> Option<bool> {
    let mut parts = s.trim().split(sep);
    let (pid, start) = (parts.next()?.parse().ok()?, parts.next()?.parse::<u64>().ok()?);
    Some(crate::run::start_time(pid) == Some(start))
}

/// On opening, before [`tidy`]: ends the runs of an app of ours that is gone, found by the name of their units.
pub fn end_leftovers() -> Result<(), String> {
    let left = || -> Result<Vec<String>, String> {
        let out = systemctl(&["list-units", "--all", "--plain", "--no-legend", "--no-pager", &format!("{UNIT}*")])?;
        let units = out.lines().filter_map(|l| l.split_whitespace().next());
        Ok(units.filter(|u| u.strip_prefix(UNIT).and_then(|r| alive_part(r, '-')) == Some(false)).map(str::to_owned).collect())
    };
    let gone = left()?;
    if gone.is_empty() {
        return Ok(());
    }
    let names: Vec<&str> = gone.iter().map(String::as_str).collect();
    match systemctl(&[&["stop"], &names[..]].concat()) {
        // one that ended by itself between the list and the stop is "not loaded": what counts is that none is left
        Err(e) if !left()?.is_empty() => Err(format!("uma execução antiga ainda está de pé: {e}")),
        _ => Ok(()),
    }
}

fn systemctl(args: &[&str]) -> Result<String, String> {
    let mut c = Command::new("systemctl");
    crate::env::child_env(&mut c);
    let o = c.arg("--user").args(args).stdin(Stdio::null()).output().map_err(|e| format!("systemctl: {e}"))?;
    if !o.status.success() {
        return Err(format!("systemctl: {}", output::clean(String::from_utf8_lossy(&o.stderr).trim())));
    }
    Ok(String::from_utf8_lossy(&o.stdout).into_owned())
}

/// The policy all children share: the tool to execute; `output` and `home` (a new folder, its temporary HOME) to write; the
/// keys and settings of the person that must stay closed. The caller adds what its job reads.
pub fn base_policy(tool: &Tool, work: &Path, home: &Output, output: &Path) -> Result<Policy, IsolatedError> {
    no_hub_kernels(&tool.repo.join(".venv"))?;
    installed::quick(&tool.repo)?;
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let person = PathBuf::from(var("HOME").ok_or_else(|| IsolatedError::Sandbox("HOME não está definido".into()))?);
    home.new_dir(Path::new("tmp")).map_err(|e| io(home.path(), e))?;
    let home = real(home.path())?;

    let mut execute = vec![real(&tool.repo)?];
    // a Python installed by uv lives outside /usr: <prefix>/bin/python3.12
    let python = real(&tool.python())?;
    if !python.starts_with("/usr") && !python.starts_with(&execute[0]) {
        let prefix = python.parent().and_then(Path::parent).ok_or_else(|| IsolatedError::Sandbox(format!("Python em {}", python.display())))?;
        execute.push(prefix.to_path_buf());
    }

    let mut env: BTreeMap<String, String> = KEPT_ENV.iter().filter_map(|k| Some((k.to_string(), var(k)?))).collect();
    env.extend(OFFLINE_ENV.iter().map(|(k, v)| (k.to_string(), v.to_string())));
    // one GPU: with more than one in sight liquid-finetune leaves the one-process trainer for Ray
    let gpu = var("CUDA_VISIBLE_DEVICES").and_then(|v| v.split(',').next().map(str::to_string)).unwrap_or_else(|| "0".into());
    let h = home.display();
    for (k, v) in [
        ("HOME", h.to_string()),
        ("TMPDIR", format!("{h}/tmp")),
        ("HF_HOME", format!("{h}/hf")),
        ("PATH", format!("{}/.venv/bin:/usr/bin:/bin", tool.repo.display())),
        ("OUTPUT_DIR", output.display().to_string()),
        ("PYTHONNOUSERSITE", "1".into()),
        ("PYTHONDONTWRITEBYTECODE", "1".into()),
        // a pickle loads tensors and plain values, never code, whatever the call says
        ("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "1".into()),
        ("CUDA_VISIBLE_DEVICES", gpu),
    ] {
        env.insert(k.into(), v);
    }

    let mut must_not_read: Vec<PathBuf> = [
        ".ssh", ".config", ".gnupg", ".aws", ".azure", ".kube", ".docker", ".netrc", ".git-credentials", ".password-store", ".pki",
        ".mozilla", ".local/share/keyrings", ".cache/huggingface/token", ".cache/huggingface/stored_tokens",
    ]
    .iter()
    .map(|p| person.join(p))
    .collect();
    must_not_read.extend(["HF_TOKEN_PATH", "XDG_RUNTIME_DIR", "XDG_CONFIG_HOME"].iter().filter_map(|k| var(k).map(PathBuf::from)));
    if let Some(hf) = var("HF_HOME") {
        must_not_read.extend(["token", "stored_tokens"].map(|f| Path::new(&hf).join(f)));
    }
    Ok(Policy {
        version: sandbox::POLICY_VERSION,
        cwd: real(work)?,
        read: Vec::new(),
        execute,
        write: vec![real(output)?, home],
        env,
        must_not_read,
        must_not_open: vec![person.clone(), person.join(".cache"), person.join(".cache/huggingface"), person.join(".local/share")],
        must_not_write: vec![person, "/tmp".into(), "/dev/shm".into(), work.to_path_buf(), tool.repo.clone()],
    })
}

/// How every Python starts: `-I`, so neither the current folder nor the environment says where modules come from, and
/// the two variables this makes it ignore (no `.pyc` written, output not held back).
const PYTHON_FLAGS: [&str; 3] = ["-I", "-B", "-u"];

/// Starts `python args`, named `label` in [`live`], isolated by `policy` (vetted, written to `policy_file` and proved here) in a scope of its own.
/// The only place in the product that starts a Python (`tests/leituras.rs` fails on another one).
pub fn start(
    tool: &Tool,
    label: &str,
    policy: &Policy,
    policy_file: &Path,
    args: &[String],
    stdio: [Stdio; 3],
) -> Result<Isolated, IsolatedError> {
    let args: Vec<String> = PYTHON_FLAGS.iter().map(|f| f.to_string()).chain(args.iter().cloned()).collect();
    start_program(tool, label, policy, policy_file, &tool.python(), &args, stdio)
}

/// [`start`] for a program that is not a Python (`llama-quantize`): the policy must let it be executed.
pub fn start_program(
    tool: &Tool,
    label: &str,
    policy: &Policy,
    policy_file: &Path,
    program: &Path,
    args: &[String],
    stdio: [Stdio; 3],
) -> Result<Isolated, IsolatedError> {
    let helper = sandbox::helper().map_err(IsolatedError::Sandbox)?;
    sandbox::write_policy(policy, policy_file).map_err(IsolatedError::Sandbox)?;
    // asked now so the person reads the reason here, not in a log; the child itself isolates and checks again
    sandbox::check(&helper, policy_file).map_err(IsolatedError::Sandbox)?;
    Isolated::spawn(tool, label, &sandbox::wrap(&helper, policy_file, program, args), Some(&policy.cwd), stdio)
}

/// Leaves a name of its own in the list of processes and ignores the signals that ask a program to end: whoever ends the
/// app by name does not take what ends the run with it.
fn stand_apart(name: &std::ffi::CStr) {
    // SAFETY: plain calls on this process, with a valid C string of less than 16 bytes
    unsafe {
        libc::prctl(libc::PR_SET_NAME, name.as_ptr());
        for s in [libc::SIGTERM, libc::SIGHUP, libc::SIGINT, libc::SIGQUIT] {
            libc::signal(s, libc::SIG_IGN);
        }
    }
}

/// The helper's `watch <pid> <start>`, the service a run is bound to: says it is alive to systemd (`WatchdogSec`) while
/// the app `pid` is, and returns when it is not.
pub fn watch(pid: u32, start: u64) -> Result<(), String> {
    stand_apart(c"vigia-treino");
    // SAFETY: a plain syscall; the descriptor is new and owned from here on
    let app = unsafe {
        match libc::syscall(libc::SYS_pidfd_open, pid, 0) {
            fd if fd >= 0 => std::os::fd::OwnedFd::from_raw_fd(fd as i32),
            _ => return Err(std::io::Error::last_os_error().to_string()),
        }
    };
    if crate::run::start_time(pid) != Some(start) {
        return Err("o app já acabou".into());
    }
    let var = |k: &str| std::env::var(k).map_err(|_| format!("sem {k}: só funciona como serviço do systemd"));
    let wait = var("WATCHDOG_USEC")?.parse::<u64>().map_err(|e| e.to_string())? / 4000;
    let to = var("NOTIFY_SOCKET")?;
    let to = match to.strip_prefix('@') {
        Some(name) => <std::os::unix::net::SocketAddr as std::os::linux::net::SocketAddrExt>::from_abstract_name(name),
        None => std::os::unix::net::SocketAddr::from_pathname(&to),
    }
    .map_err(|e| e.to_string())?;
    let socket = std::os::unix::net::UnixDatagram::unbound().map_err(|e| e.to_string())?;
    let mut say = "READY=1";
    loop {
        socket.send_to_addr(say.as_bytes(), &to).map_err(|e| e.to_string())?;
        say = "WATCHDOG=1";
        if polled(app.as_raw_fd(), libc::POLLIN, wait as i32) {
            return Ok(());
        }
    }
}

/// Whether `fd` had any of `events`, an error or the other end closed, within `wait` milliseconds.
fn polled(fd: i32, events: i16, wait: i32) -> bool {
    let mut p = libc::pollfd { fd, events, revents: 0 };
    // SAFETY: one valid pollfd
    unsafe { libc::poll(&mut p, 1, wait) > 0 }
}

/// The service of [`watch`], started and then ended by this app.
#[derive(Debug)]
struct Watch(String);

impl Watch {
    fn start(helper: &Path) -> Result<Watch, IsolatedError> {
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let me = std::process::id();
        let start = crate::run::start_time(me).unwrap_or(0);
        let unit = format!("{UNIT}{me}-{start}-{}", COUNT.fetch_add(1, Ordering::Relaxed));
        let mut c = Command::new("systemd-run");
        crate::env::child_env(&mut c);
        c.args(["--user", "--quiet", "--collect", "--service-type=notify", &format!("--unit={unit}-vigia")]);
        for p in [&format!("WatchdogSec={}", WATCHDOG.as_secs()), "WatchdogSignal=SIGKILL", "KillSignal=SIGKILL", "NotifyAccess=main"] {
            c.args(["-p", p]);
        }
        let o = c.arg("--").arg(helper).args(["watch", &me.to_string(), &start.to_string()]).stdin(Stdio::null()).output();
        let o = o.map_err(|e| IsolatedError::Spawn(format!("systemd-run: {e}")))?;
        if !o.status.success() {
            let why = output::clean(String::from_utf8_lossy(&o.stderr).trim());
            return Err(IsolatedError::Spawn(format!("o systemd não aceitou vigiar a execução: {why}")));
        }
        Ok(Watch(unit))
    }
}

/// For the person: what ended a run whose watcher went while this app was there. `stalled` is the longest this app went
/// without running.
fn why_unwatched(stalled: Duration) -> String {
    if stalled * 2 >= WATCHDOG {
        return format!(
            "o computador ficou parado por {} s, e o sistema encerrou a execução por não saber se o Kalango Train ainda estava vivo; os dados e o modelo não têm nada de errado",
            stalled.as_secs()
        );
    }
    "o processo que vigia a execução foi encerrado de fora, e o sistema encerrou a execução com ele; os dados e o modelo não têm nada de errado".into()
}

impl Watch {
    /// Whether the service is there. An answer that cannot be had is not a no.
    fn stands(&self) -> bool {
        systemctl(&["show", "--value", "-p", "ActiveState", &format!("{}-vigia.service", self.0)]).map_or(true, |s| ["active", "activating"].contains(&s.trim()))
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        let _ = systemctl(&["stop", "--no-block", &format!("{}-vigia.service", self.0)]);
    }
}

/// The helper's `guard <fd>`, before it becomes the program: leaves a process in this scope that waits for the app's end
/// of the pipe `fd` to close, which happens however the app ends, and then kills the whole scope, itself included. It has
/// a session of its own (a SIGTERM to the run's group is not for it) and is not the program's child, and an isolated
/// program can neither signal it nor look into it.
pub fn guard(fd: i32) -> Result<(), String> {
    let scope = cgroup_of(std::process::id()).filter(|s| is_scope(s)).ok_or("o guarda só trabalha em um escopo do systemd")?;
    let last = || std::io::Error::last_os_error().to_string();
    // SAFETY: fstat into a zeroed buffer, and flags of a descriptor the app passed for this
    unsafe {
        let mut st: libc::stat = std::mem::zeroed();
        if fd < 3 || libc::fstat(fd, &mut st) != 0 || st.st_mode & libc::S_IFMT != libc::S_IFIFO {
            return Err(format!("o descritor {fd} não é o do guarda"));
        }
        // not for the program
        if libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) != 0 {
            return Err(last());
        }
    }
    // SAFETY: this program has one thread, so the children may go on as any program; they never return from here. The
    // pipe becomes descriptor 0 of the second one, which owns it
    unsafe {
        let first = libc::fork();
        if first < 0 {
            return Err(last());
        }
        if first > 0 {
            let mut status = 0;
            return match libc::waitpid(first, &mut status, 0) {
                p if p == first && status == 0 => Ok(()),
                _ => Err("o guarda não começou".into()),
            };
        }
        // the second fork leaves the guard without a parent here: the program never finds a child it did not start
        if libc::setsid() < 0 {
            libc::_exit(1);
        }
        match libc::fork() {
            0 => {}
            p => libc::_exit(i32::from(p < 0)),
        }
        stand_apart(c"guarda-treino");
        // the pipe and nothing else: the run's own pipes must be able to close
        if libc::dup2(fd, 0) == 0 && libc::syscall(libc::SYS_close_range, 1u32, u32::MAX, 0u32) == 0 {
            // nothing is ever written: this comes back when the last copy of the other end is closed
            let _ = std::fs::File::from_raw_fd(0).read_to_end(&mut Vec::new());
        }
        for _ in 0..200 {
            kill_all(&scope);
            std::thread::sleep(Duration::from_millis(50));
        }
        libc::_exit(1);
    }
}

fn is_scope(cgroup: &Path) -> bool {
    cgroup.extension().is_some_and(|e| e == "scope")
}

/// SIGKILL to every process of the scope.
fn kill_all(scope: &Path) {
    let _ = std::fs::write(scope.join("cgroup.kill"), "1");
}

/// The cgroup folder of a process.
pub fn cgroup_of(pid: u32) -> Option<PathBuf> {
    let text = std::fs::read_to_string(format!("/proc/{pid}/cgroup")).ok()?;
    let path = text.lines().find_map(|l| l.strip_prefix("0::"))?;
    let path = path.strip_suffix(" (deleted)").unwrap_or(path);
    Some(Path::new("/sys/fs/cgroup").join(path.trim_start_matches('/')))
}

/// One child that runs: who leads it (until it is collected), where everything it started lives, and what it is.
struct Live {
    leader: Option<u32>,
    scope: PathBuf,
    label: String,
}

static LIVE: Mutex<BTreeMap<u64, Live>> = Mutex::new(BTreeMap::new());
static NEXT: AtomicU64 = AtomicU64::new(1);
static CLOSING: AtomicBool = AtomicBool::new(false);

fn table() -> MutexGuard<'static, BTreeMap<u64, Live>> {
    LIVE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What runs now, in words.
pub fn live() -> Vec<String> {
    table().values().map(|l| l.label.clone()).collect()
}

/// Ends every child: SIGTERM to each, SIGKILL to each whole scope after `grace` or as soon as its leader left. Nothing
/// starts any more.
pub fn stop_all(grace: Duration) {
    CLOSING.store(true, Ordering::SeqCst);
    // signalled under the table's lock: a leader leaves it before its number can be another process's
    table().values().filter_map(|l| l.leader).for_each(terminate);
    let t = Instant::now();
    while t.elapsed() < grace && table().values().any(|l| l.leader.is_some_and(|p| !ended(p))) {
        std::thread::sleep(TICK);
    }
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(5) {
        let left: Vec<PathBuf> = table().values().map(|l| l.scope.clone()).filter(|s| !is_empty(s)).collect();
        if left.is_empty() {
            return;
        }
        left.iter().for_each(|s| kill_all(s));
        std::thread::sleep(Duration::from_millis(5));
    }
}

const TICK: Duration = Duration::from_millis(50);

/// A child in its own systemd scope and process group. However it ends ([`Isolated::wait`], [`Isolated::cancel`],
/// [`stop_all`] or dropped on some failure), every process of the scope ends with it.
#[derive(Debug)]
pub struct Isolated {
    child: Child,
    scope: PathBuf,
    id: u64,
    done: Option<ExitStatus>,
    /// Closed when this app ends: see [`guard`].
    _alive: Arc<PipeWriter>,
    // after the scope is gone (see `drop`), what would end it
    _watch: Option<Watch>,
    /// The longest the app went without running since the start ([`Isolated::guard_the_guard`]).
    stalled_ms: Arc<AtomicU64>,
    ended_by_us: bool,
    lost_watch: Option<String>,
}

impl Isolated {
    /// `argv` in a scope of its own with the memory limit ([`Tool::limited`]), ended with this app ([`watch`], [`guard`]).
    pub fn spawn(tool: &Tool, label: &str, argv: &[String], cwd: Option<&Path>, stdio: [Stdio; 3]) -> Result<Isolated, IsolatedError> {
        if CLOSING.load(Ordering::SeqCst) {
            return Err(IsolatedError::Closing);
        }
        let helper = sandbox::helper().map_err(IsolatedError::Sandbox)?;
        let (theirs, alive) = std::io::pipe().map_err(|e| IsolatedError::Spawn(e.to_string()))?;
        let fd = theirs.as_raw_fd();
        let guarded: Vec<String> = [helper.display().to_string(), "guard".into(), fd.to_string()].into_iter().chain(argv.iter().cloned()).collect();
        let watch = Watch::start(&helper)?;
        let mut cmd = tool.limited(&watch.0, &guarded);
        if let Some(d) = cwd {
            cmd.current_dir(d);
        }
        // SAFETY: between fork and exec only one syscall, on a descriptor open until after the spawn
        unsafe {
            cmd.pre_exec(move || match libc::fcntl(fd, libc::F_SETFD, 0) {
                0 => Ok(()),
                _ => Err(std::io::Error::last_os_error()),
            });
        }
        let run = Isolated::scoped(cmd, label, alive, stdio);
        drop(theirs);
        let mut run = run?;
        run._watch = Some(watch);
        run.guard_the_guard();
        // closed while it was starting: `stop_all` may not have seen it. Dropped here, it ends
        if CLOSING.load(Ordering::SeqCst) { Err(IsolatedError::Closing) } else { Ok(run) }
    }

    /// [`Isolated::spawn`] for a program that has nothing to do with the Python tool (a `llama-server`).
    pub fn spawn_alone(label: &str, argv: &[String], stdio: [Stdio; 3]) -> Result<Isolated, IsolatedError> {
        Isolated::spawn(&Tool::limits_only(), label, argv, None, stdio)
    }

    /// Ends the run when the guard goes while this app lives: the only other end of the pipe is the guard's. It also
    /// notes the longest this app, and so the computer, went without running.
    fn guard_the_guard(&self) {
        let (alive, scope, stalled) = (Arc::downgrade(&self._alive), self.scope.clone(), self.stalled_ms.clone());
        std::thread::spawn(move || {
            let mut last = Instant::now();
            while let Some(pipe) = alive.upgrade() {
                let gone = polled(pipe.as_raw_fd(), 0, 500);
                // also when the guard went with everything else: that is when the computer came back
                stalled.fetch_max(last.elapsed().as_millis() as u64, Ordering::Relaxed);
                last = Instant::now();
                if gone {
                    return kill_all(&scope);
                }
            }
        });
    }

    /// `cmd` must put itself in a new scope; one that does not is killed and refused.
    fn scoped(mut cmd: Command, label: &str, alive: PipeWriter, [stdin, stdout, stderr]: [Stdio; 3]) -> Result<Isolated, IsolatedError> {
        let mine = cgroup_of(std::process::id()).ok_or_else(|| IsolatedError::Spawn("este sistema não usa cgroup v2".into()))?;
        let mut child = cmd
            .stdin(stdin)
            .stdout(stdout)
            .stderr(stderr)
            .process_group(0)
            .spawn()
            .map_err(|e| IsolatedError::Spawn(e.to_string()))?;
        let t = Instant::now();
        // every program in the chain replaces the one before (exec), so the PID is the trainer's and only its cgroup
        // changes. Not waited here: an ended child keeps its entry in /proc, and its cgroup can still be read
        while t.elapsed() < SCOPE_WAIT {
            match cgroup_of(child.id()) {
                Some(scope) if scope != mine && is_scope(&scope) => {
                    let id = NEXT.fetch_add(1, Ordering::Relaxed);
                    table().insert(id, Live { leader: Some(child.id()), scope: scope.clone(), label: label.to_owned() });
                    return Ok(Isolated {
                        child,
                        scope,
                        id,
                        done: None,
                        _alive: Arc::new(alive),
                        _watch: None,
                        stalled_ms: Arc::default(),
                        ended_by_us: false,
                        lost_watch: None,
                    });
                }
                Some(_) if !ended(child.id()) => std::thread::sleep(Duration::from_millis(2)),
                _ => break,
            }
        }
        signal_group(child.id(), libc::SIGKILL);
        let status = child.wait().map(|s| s.to_string()).unwrap_or_default();
        Err(IsolatedError::Spawn(format!("o processo não entrou em um escopo do systemd ({status})")))
    }

    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// The cgroup folder that holds the child and everything it started.
    pub fn scope(&self) -> &Path {
        &self.scope
    }

    /// The ends of the pipes it was started with, once.
    pub fn pipes(&mut self) -> (Option<ChildStdin>, Option<ChildStdout>, Option<ChildStderr>) {
        (self.child.stdin.take(), self.child.stdout.take(), self.child.stderr.take())
    }

    /// Whether the leader left, without collecting it.
    fn left(&self, block: bool) -> std::io::Result<bool> {
        // SAFETY: `info` is a zeroed siginfo_t the kernel fills; the child was not collected (`done` is empty)
        unsafe {
            let mut info: libc::siginfo_t = std::mem::zeroed();
            let how = libc::WEXITED | libc::WNOWAIT | if block { 0 } else { libc::WNOHANG };
            while libc::waitid(libc::P_PID, self.child.id(), &mut info, how) != 0 {
                let e = std::io::Error::last_os_error();
                if e.kind() != std::io::ErrorKind::Interrupted {
                    return Err(e);
                }
            }
            Ok(info.si_pid() != 0)
        }
    }

    /// Collects the leader if it ended. Its number is free only after the table forgot it.
    fn collect(&mut self) {
        if self.done.is_none() {
            let mut t = table();
            if let Ok(Some(s)) = self.child.try_wait() {
                self.done = Some(s);
                if let Some(l) = t.get_mut(&self.id) {
                    l.leader = None;
                }
            }
        }
    }

    /// Whether it ended; if so, whatever it left running is ended too.
    pub fn try_wait(&mut self) -> Result<Option<ExitStatus>, IsolatedError> {
        if self.done.is_none() && !self.left(false).map_err(|e| IsolatedError::Spawn(e.to_string()))? {
            return Ok(None);
        }
        self.wait().map(Some)
    }

    /// Waits for the child and then ends whatever it left running.
    pub fn wait(&mut self) -> Result<ExitStatus, IsolatedError> {
        if self.done.is_none() {
            self.left(true).map_err(|e| IsolatedError::Spawn(e.to_string()))?;
            self.collect();
            let killed = self.done.is_some_and(|s| s.signal() == Some(libc::SIGKILL) || s.code() == Some(128 + libc::SIGKILL));
            let ours = self.ended_by_us || CLOSING.load(Ordering::SeqCst);
            if killed && !ours && self._watch.as_ref().is_some_and(|w| !w.stands()) {
                // the thread that measures it woke up just now, as this one
                std::thread::sleep(Duration::from_secs(1));
                self.lost_watch = Some(why_unwatched(Duration::from_millis(self.stalled_ms.load(Ordering::Relaxed))));
            }
        }
        self.kill_scope()?;
        self.done.ok_or_else(|| IsolatedError::Spawn("o processo não pôde ser recolhido".into()))
    }

    /// Waits while `go_on` says so; `None` when it was cancelled instead.
    pub fn wait_while(&mut self, go_on: &dyn Fn() -> bool, grace: Duration) -> Result<Option<ExitStatus>, IsolatedError> {
        loop {
            if let Some(s) = self.try_wait()? {
                return Ok(Some(s));
            }
            if !go_on() {
                self.cancel(grace)?;
                return Ok(None);
            }
            std::thread::sleep(TICK);
        }
    }

    /// SIGTERM to the group, time to finish, then SIGKILL to the whole scope.
    pub fn cancel(&mut self, grace: Duration) -> Result<(), IsolatedError> {
        self.ended_by_us = true;
        if self.done.is_none() {
            terminate(self.child.id());
            let t = Instant::now();
            while t.elapsed() < grace && !matches!(self.left(false), Ok(true)) {
                std::thread::sleep(TICK);
            }
        }
        self.kill_scope()
    }

    /// After [`Isolated::wait`]: why systemd ended this run with the app alive, when that is what happened.
    pub fn lost_watch(&self) -> Option<&str> {
        self.lost_watch.as_deref()
    }

    /// SIGKILL to every process of the scope, and proof that none is left.
    pub fn kill_scope(&mut self) -> Result<(), IsolatedError> {
        let t = Instant::now();
        loop {
            // the child itself, if it was the one killed, must be collected to leave the cgroup
            self.collect();
            if is_empty(&self.scope) && self.done.is_some() {
                table().remove(&self.id);
                return Ok(());
            }
            kill_all(&self.scope);
            if t.elapsed() > Duration::from_secs(10) {
                return Err(IsolatedError::Leftover(self.scope.clone()));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

impl Drop for Isolated {
    fn drop(&mut self) {
        if self.kill_scope().is_err() {
            // what could not be ended here ends with the pipe: the guard is still there
            table().remove(&self.id);
            let _ = self.child.try_wait();
        }
    }
}

/// Nothing runs in the scope any more: the kernel says so, or its folder is gone (which takes an empty one). Anything
/// that cannot be read is not an answer: something may be left.
fn is_empty(scope: &Path) -> bool {
    match std::fs::read_to_string(scope.join("cgroup.events")) {
        Ok(t) => t.lines().any(|l| l == "populated 0"),
        Err(_) => {
            let gone = std::fs::symlink_metadata(scope).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound);
            // gone from a tree of cgroups that is there, not with the whole tree
            gone && Path::new("/sys/fs/cgroup/cgroup.controllers").is_file()
        }
    }
}

fn terminate(leader: u32) {
    signal_group(leader, libc::SIGTERM);
}

fn signal_group(leader: u32, signal: i32) {
    // SAFETY: a plain syscall on the process group made for a child of ours that was not collected yet
    unsafe { libc::kill(-(leader as i32), signal) };
}

/// The child has ended and waits to be collected.
fn ended(pid: u32) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/stat"))
        .ok()
        .and_then(|s| s[s.rfind(')')? + 2..].chars().next())
        .is_none_or(|state| state == 'Z' || state == 'X')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool() -> Tool {
        Tool { repo: "/r".into(), memory_max: "1G".into(), llama_cpp: None }
    }

    fn null() -> [Stdio; 3] {
        [Stdio::null(), Stdio::null(), Stdio::null()]
    }

    /// A child that leaves its session and process group behind, and writes its PID to `pid`.
    fn runaway(dir: &Path, then: &str) -> (Isolated, u32) {
        let pid = dir.join("pid");
        let script = format!("setsid sh -c 'echo $$ > {0}.novo; mv {0}.novo {0}; exec sleep 300' & while [ ! -e {0} ]; do sleep 0.01; done; {then}", pid.display());
        let run = Isolated::spawn(&tool(), "teste", &["/bin/sh".into(), "-c".into(), script], None, null()).unwrap();
        let t = Instant::now();
        while !pid.exists() {
            assert!(t.elapsed() < Duration::from_secs(20), "o filho não começou");
            std::thread::sleep(Duration::from_millis(10));
        }
        let pid = std::fs::read_to_string(pid).unwrap().trim().parse().unwrap();
        (run, pid)
    }

    fn gone(pid: u32) -> bool {
        (0..200).any(|_| {
            std::thread::sleep(Duration::from_millis(10));
            !Path::new(&format!("/proc/{pid}")).exists() || ended(pid)
        })
    }

    #[test]
    fn nothing_of_the_run_survives_its_end() {
        let d = tempfile::tempdir().unwrap();
        for (case, then) in [("fim", "exit 0"), ("falha", "exit 3"), ("pergunta", "exit 0"), ("espera", "sleep 300"), ("cancelar", "sleep 300"), ("descartar", "sleep 300")] {
            let dir = d.path().join(case);
            std::fs::create_dir(&dir).unwrap();
            let (mut run, pid) = runaway(&dir, then);
            let leader = run.pid();
            assert_ne!(crate::run::pgrp_of(pid), Some(leader as i32), "{case}: o filho ainda está no grupo, o teste não prova nada");
            match case {
                "fim" => assert!(run.wait().unwrap().success()),
                "espera" => assert!(run.wait_while(&|| false, Duration::from_millis(200)).unwrap().is_none()),
                "pergunta" => while run.try_wait().unwrap().is_none() {},
                "falha" => assert_eq!(run.wait().unwrap().code(), Some(3)),
                "cancelar" => run.cancel(Duration::from_millis(300)).unwrap(),
                _ => drop(run),
            }
            assert!(gone(pid), "{case}: o processo {pid} sobreviveu");
            assert!(gone(leader), "{case}: o principal {leader} sobreviveu");
        }
    }

    /// Not a test: the app of the next one, which is killed while it has a run. Does nothing when run with the others.
    #[test]
    fn an_app_that_will_be_killed() {
        let Some(dir) = std::env::var_os("KALANGO_TESTE_APP_MORTO") else { return };
        let (run, _) = runaway(Path::new(&dir), "sleep 300");
        std::fs::write(Path::new(&dir).join("principal"), format!("{}\n", run.pid())).unwrap();
        if std::env::var_os("KALANGO_TESTE_APP_FECHA").is_some() {
            assert_eq!(live(), ["teste"]);
            stop_all(Duration::from_millis(300));
            let late = Isolated::spawn(&tool(), "tarde", &["/bin/true".into()], None, null());
            assert!(matches!(late, Err(IsolatedError::Closing)), "nothing starts once closing");
            drop(run);
            assert!(live().is_empty());
            return;
        }
        std::thread::sleep(Duration::from_secs(60));
        panic!("ninguém matou este processo");
    }

    /// Closing ends every run, the one that left its group too, and starts nothing more.
    #[test]
    fn closing_ends_everything() {
        let d = tempfile::tempdir().unwrap();
        let end = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "isolated::tests::an_app_that_will_be_killed"])
            .env("KALANGO_TESTE_APP_MORTO", d.path())
            .env("KALANGO_TESTE_APP_FECHA", "1")
            .stdout(Stdio::null())
            .status()
            .unwrap();
        assert!(end.success());
        for n in ["principal", "pid"] {
            assert!(gone(std::fs::read_to_string(d.path().join(n)).unwrap().trim().parse().unwrap()), "{n}");
        }
    }

    /// The run ends with the app even when the app has no chance to end it.
    #[test]
    fn nothing_of_the_run_survives_an_app_that_is_killed() {
        let d = tempfile::tempdir().unwrap();
        let mut app = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "isolated::tests::an_app_that_will_be_killed"])
            .env("KALANGO_TESTE_APP_MORTO", d.path())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        let t = Instant::now();
        let read = |n: &str| std::fs::read_to_string(d.path().join(n)).ok().filter(|s| s.ends_with('\n')).and_then(|s| s.trim().parse::<u32>().ok());
        let leader = loop {
            if let Some(p) = read("principal") {
                break p;
            }
            assert!(t.elapsed() < Duration::from_secs(30) && matches!(app.try_wait(), Ok(None)), "a execução não começou");
            std::thread::sleep(Duration::from_millis(10));
        };
        let runaway = read("pid").unwrap();
        // the guard waits for the app's end, and for nothing else
        std::thread::sleep(Duration::from_millis(500));
        assert!(!ended(leader) && !ended(runaway), "a execução acabou com o app vivo");
        app.kill().unwrap();
        app.wait().unwrap();
        assert!(gone(runaway), "o processo {runaway} sobreviveu ao app");
        assert!(gone(leader), "o principal {leader} sobreviveu ao app");
    }

    /// The count of lengths ended by a SIGKILL of the app: its folder goes on opening, unless she put something in it.
    #[test]
    fn a_passing_folder_left_behind_goes_on_opening() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().canonicalize().unwrap();
        for name in ["contagem-1", "contagem-2"] {
            let own = Own::passing(&root.join(name)).unwrap();
            own.make("contagem").unwrap().write(Path::new("tokenizador"), b"x", 0o600).unwrap();
        }
        assert_eq!(tidy(&root), Vec::<String>::new());
        assert!(root.join("contagem-1/contagem").is_dir(), "quem trabalha nela ainda está vivo");
        for name in ["contagem-1", "contagem-2"] {
            let record = root.join(name).join(crate::own::RECORD);
            let text = std::fs::read_to_string(&record).unwrap();
            std::fs::write(&record, text + "processo 999999999 1\n").unwrap();
        }
        std::fs::write(root.join("contagem-2/nota"), "dela").unwrap();
        let said = tidy(&root);
        assert!(!root.join("contagem-1").exists());
        assert!(said.len() == 1 && said[0].contains("contagem-2/nota"), "{said:?}");
        assert_eq!(std::fs::read_to_string(root.join("contagem-2/nota")).unwrap(), "dela");
    }

    /// Processes by the hundred in sessions of their own that ignore every signal they can, and chains that change PID all
    /// the time.
    const STORM: &str = r#"
import os, signal, sys, time
for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGQUIT):
    signal.signal(s, signal.SIG_IGN)
for i in range(60):
    if os.fork() == 0:
        os.setsid(); os.fork(); os.fork(); time.sleep(300); os._exit(0)
for i in range(4):
    if os.fork() == 0:
        os.setsid()
        while True:
            if os.fork():
                os._exit(0)
            time.sleep(0.002)
open(sys.argv[1], "w").close()
time.sleep(300)
"#;

    /// Not a test: the app of the next one. Does nothing when run with the others.
    #[test]
    fn an_app_with_a_storm() {
        let Some(dir) = std::env::var_os("KALANGO_TESTE_TEMPESTADE").map(PathBuf::from) else { return };
        let ready = dir.join("pronta");
        let argv = ["/usr/bin/python3", "-I", "-c", STORM, &ready.display().to_string()].map(String::from);
        let run = Isolated::spawn(&tool(), "teste", &argv, None, null()).unwrap();
        while !ready.exists() {
            std::thread::sleep(Duration::from_millis(10));
        }
        std::fs::write(dir.join("novo"), format!("{}\n{}", run._watch.as_ref().unwrap().0, run.scope().display())).unwrap();
        std::fs::rename(dir.join("novo"), dir.join("unidade")).unwrap();
        std::thread::sleep(Duration::from_secs(60));
    }

    /// Killed together, in any order, or stopped so they cannot see the others go: somebody is always left to end the run,
    /// and it is not one of ours.
    #[test]
    fn nothing_survives_an_app_killed_with_those_who_watch_it() {
        use libc::{SIGKILL, SIGSTOP, SIGTERM};
        for (case, signals) in [
            ("SIGTERM em todos", &[("guarda", SIGTERM), ("vigia", SIGTERM), ("app", SIGTERM)][..]),
            ("SIGKILL no guarda e no app", &[("guarda", SIGKILL), ("app", SIGKILL)]),
            ("SIGKILL no app e no guarda", &[("app", SIGKILL), ("guarda", SIGKILL)]),
            ("guarda parado, app morto", &[("guarda", SIGSTOP), ("app", SIGKILL)]),
            ("SIGKILL nos três", &[("vigia", SIGKILL), ("guarda", SIGKILL), ("app", SIGKILL)]),
            ("os dois parados, app morto", &[("vigia", SIGSTOP), ("guarda", SIGSTOP), ("app", SIGKILL)]),
            ("só o guarda, com o app vivo", &[("guarda", SIGKILL)]),
        ] {
            let d = tempfile::tempdir().unwrap();
            let mut app = Command::new(std::env::current_exe().unwrap());
            app.args(["--exact", "isolated::tests::an_app_with_a_storm"]).env("KALANGO_TESTE_TEMPESTADE", d.path());
            let mut app = app.stdin(Stdio::null()).stdout(Stdio::null()).spawn().unwrap();
            let t = Instant::now();
            let told = loop {
                if let Ok(s) = std::fs::read_to_string(d.path().join("unidade")) {
                    break s;
                }
                assert!(t.elapsed() < Duration::from_secs(30) && matches!(app.try_wait(), Ok(None)), "{case}: a execução não começou");
                std::thread::sleep(Duration::from_millis(10));
            };
            let (unit, scope) = told.split_once('\n').unwrap();
            let scope = Path::new(scope);
            // the trainer says it is ready before all it started is there
            let procs = loop {
                let procs = std::fs::read_to_string(scope.join("cgroup.procs")).unwrap();
                if procs.lines().count() > 200 {
                    break procs;
                }
                assert!(t.elapsed() < Duration::from_secs(60), "{case}: a tempestade não começou");
                std::thread::sleep(Duration::from_millis(10));
            };
            let named = |p: &&str| std::fs::read_to_string(format!("/proc/{p}/comm")).is_ok_and(|c| c == "guarda-treino\n");
            let guard: i32 = procs.lines().find(named).expect("o guarda").parse().unwrap();
            let vigia: i32 = systemctl(&["show", "--value", "-p", "MainPID", &format!("{unit}-vigia")]).unwrap().trim().parse().unwrap();
            assert!(vigia > 0);
            for (who, signal) in signals {
                let pid = match *who {
                    "guarda" => guard,
                    "vigia" => vigia,
                    _ => app.id() as i32,
                };
                // SAFETY: a signal to a process this test started
                unsafe { libc::kill(pid, *signal) };
            }
            let t = Instant::now();
            while !is_empty(scope) && t.elapsed() < Duration::from_secs(60) {
                std::thread::sleep(Duration::from_millis(20));
            }
            let left = std::fs::read_to_string(scope.join("cgroup.procs")).unwrap_or_default().lines().count();
            let alive = matches!(app.try_wait(), Ok(None));
            kill_all(scope);
            let _ = app.kill();
            let _ = app.wait();
            assert_eq!(left, 0, "{case}: {left} processos sobraram");
            assert_eq!(alive, signals.len() == 1, "{case}");
        }
    }

    #[test]
    fn the_runs_of_an_app_that_is_gone_are_ended_on_opening() {
        let mut dead = Command::new("true").spawn().unwrap();
        dead.wait().unwrap();
        let me = std::process::id();
        let start = crate::run::start_time(me).unwrap();
        let unit = |who: String| {
            let unit = format!("{UNIT}{who}");
            let mut c = Command::new("systemd-run");
            c.args(["--user", "--scope", "--quiet", "--collect", &format!("--unit={unit}"), "sleep", "60"]).stdin(Stdio::null());
            let c = c.spawn().unwrap();
            let t = Instant::now();
            while cgroup_of(c.id()).is_none_or(|s| !s.ends_with(format!("{unit}.scope"))) {
                assert!(t.elapsed() < Duration::from_secs(8));
                std::thread::sleep(Duration::from_millis(5));
            }
            c
        };
        let (mut old, mut mine) = (unit(format!("{}-1-0", dead.id())), unit(format!("{me}-{start}-999")));
        end_leftovers().unwrap();
        let (gone, kept) = (gone(old.id()), matches!(mine.try_wait(), Ok(None)));
        let _ = (old.kill(), mine.kill(), old.wait(), mine.wait());
        assert!(gone && kept, "{gone} {kept}");
    }

    /// What a run of an app that is gone left is deleted on the next opening, and nothing of an app that is there.
    #[test]
    fn what_was_left_undone_is_finished_on_opening() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().canonicalize().unwrap();
        let put = |run: &str| {
            let own = Own::begin(&root.join(run)).unwrap();
            own.make("casa").unwrap().sub(Path::new("hf")).unwrap().write(Path::new("texto"), b"dela", 0o600).unwrap();
            own.make("dados").unwrap();
            own.make("saidas").unwrap();
            Own::begin(&root.join(run).join("gguf")).unwrap().make(WORKSHOP).unwrap();
        };
        // the app that worked there last is gone
        let gone = |run: &str| {
            for w in ["", "gguf"] {
                let mut f = std::fs::OpenOptions::new().append(true).open(root.join(run).join(w).join(crate::own::RECORD)).unwrap();
                std::io::Write::write_all(&mut f, b"processo 999999999 1\n").unwrap();
            }
        };
        let cp = |from: &str, to: &str| assert!(Command::new("cp").args(["-a", from, to]).current_dir(&root).status().unwrap().success());
        put("antiga");
        put("viva");
        gone("antiga");
        // a copy with its record, one without, a folder of hers with our names, and hers in the place of ours
        cp("antiga", "copia");
        cp("antiga", "sem-dono");
        for w in ["", "gguf"] {
            std::fs::remove_file(root.join("sem-dono").join(w).join(crate::own::RECORD)).unwrap();
        }
        std::fs::write(root.join("sem-dono/estado.json"), r#"{"name":"t","kind":"sft","epochs":1.0,"train_path":"/x","pid":0,"pid_start":0,"started_ns":1}"#).unwrap();
        std::fs::create_dir_all(root.join("projeto/dados/.exportacao")).unwrap();
        put("trocada");
        gone("trocada");
        std::fs::rename(root.join("trocada/dados"), root.join("guardados")).unwrap();
        std::fs::create_dir(root.join("trocada/dados")).unwrap();
        std::fs::write(root.join("trocada/dados/nota"), "dela").unwrap();

        let said = tidy(&root);
        assert!(said.len() == 2 && said.iter().any(|s| s.contains("sem-dono") && s.contains("sem registro")) && said.iter().any(|s| s.contains("trocada/dados")), "{said:?}");
        let left = |run: &str| -> Vec<String> { Output::open(&root.join(run)).unwrap().list(3).unwrap().into_iter().map(|e| e.rel.display().to_string()).collect() };
        assert_eq!(left("antiga"), ["dono", "gguf", "gguf/dono", "saidas"]);
        let all = ["casa", "casa/hf", "casa/hf/texto", "dados", "dono", "gguf", "gguf/.exportacao", "gguf/dono", "saidas"];
        assert_eq!(left("viva"), all);
        assert_eq!(left("copia"), all);
        assert_eq!(left("sem-dono"), ["casa", "casa/hf", "casa/hf/texto", "dados", "estado.json", "gguf", "gguf/.exportacao", "saidas"]);
        assert_eq!(left("projeto"), ["dados", "dados/.exportacao"]);
        assert_eq!(left("trocada"), ["dados", "dados/nota", "dono", "gguf", "gguf/dono", "saidas"]);
    }

    /// The watcher stopped, as a computer that froze leaves it, and the app alive: systemd ends the run, and it is said why.
    #[test]
    fn a_run_ended_with_its_watcher_says_why() {
        let argv = ["/usr/bin/sleep", "300"].map(String::from);
        let mut run = Isolated::spawn(&tool(), "teste", &argv, None, null()).unwrap();
        let unit = format!("{}-vigia", run._watch.as_ref().unwrap().0);
        let vigia: i32 = systemctl(&["show", "--value", "-p", "MainPID", &unit]).unwrap().trim().parse().unwrap();
        assert!(vigia > 0);
        // SAFETY: a signal to a process this test started
        unsafe { libc::kill(vigia, libc::SIGSTOP) };
        run.stalled_ms.store(100_000, Ordering::Relaxed);
        assert!(!run.wait().unwrap().success());
        assert!(run.lost_watch().is_some_and(|w| w.contains("parado por 100 s")), "{:?}", run.lost_watch());
        assert!(why_unwatched(Duration::from_secs(1)).contains("encerrado de fora"));

        // and not when the person cancels, nor when something else kills it
        for cancel in [true, false] {
            let mut run = Isolated::spawn(&tool(), "teste", &argv, None, null()).unwrap();
            if cancel {
                run.cancel(Duration::ZERO).unwrap();
            } else {
                signal_group(run.child.id(), libc::SIGKILL);
            }
            assert!(!run.wait().unwrap().success());
            assert_eq!(run.lost_watch(), None, "cancelada: {cancel}");
        }
    }

    /// SIGTERM to the run's group, the first step of a cancellation, does not take the guard away.
    #[test]
    fn the_guard_is_not_in_the_group_of_the_run() {
        let d = tempfile::tempdir().unwrap();
        let (mut run, pid) = runaway(d.path(), "sleep 300");
        signal_group(run.pid(), libc::SIGTERM);
        std::thread::sleep(Duration::from_millis(300));
        assert!(!ended(pid));
        // the only thing the end of the app does
        run._alive = Arc::new(std::io::pipe().unwrap().1);
        assert!(gone(pid), "o guarda não estava lá");
    }

    #[test]
    fn a_child_without_a_scope_of_its_own_is_refused() {
        let alive = || std::io::pipe().unwrap().1;
        let mut c = Command::new("sleep");
        c.arg("300");
        assert!(Isolated::scoped(c, "teste", alive(), null()).unwrap_err().to_string().contains("escopo"));
        let mut c = Command::new("sh");
        c.args(["-c", "exit 4"]);
        assert!(Isolated::scoped(c, "teste", alive(), null()).is_err());
    }

    /// Only "populated 0" or a folder that is gone say the scope is empty.
    #[test]
    fn a_scope_that_cannot_be_read_is_not_taken_for_empty() {
        let d = tempfile::tempdir().unwrap();
        let events = d.path().join("cgroup.events");
        assert!(!is_empty(d.path()), "sem o arquivo");
        for (text, empty) in [("populated 1\nfrozen 0\n", false), ("populated 0\nfrozen 0\n", true), ("", false), ("frozen 0\n", false)] {
            std::fs::write(&events, text).unwrap();
            assert_eq!(is_empty(d.path()), empty, "{text:?}");
        }
        std::fs::remove_file(&events).unwrap();
        std::fs::create_dir(&events).unwrap();
        assert!(!is_empty(d.path()), "ilegível");
        assert!(is_empty(&d.path().join("sumiu")));
    }
}
