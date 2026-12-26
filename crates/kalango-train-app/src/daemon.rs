//! The ingestion daemon (`kalango-train daemon`, the `kalango-traind`) seen from the window: whether it answers on
//! the person's socket (`GET /v1/hello`), whether collection is paused (the CLI's pause flag in the data folder),
//! and starting it as the person's own process when it is not running. The window never starts it as root, never
//! through a shell, and never stops it: collection goes on after the window closes (the same as `systemd --user`).

use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use crate::i18n::tr;

/// Environment variable with the `kalango-train` program to start (development and tests).
pub const BIN_ENV: &str = "KALANGO_TRAIN_BIN";
/// The daemon's log, written by a daemon this window started (owner-only).
pub const LOG_FILE: &str = "traind.log";

/// What the window knows about ingestion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DaemonState {
    /// No socket path: `XDG_RUNTIME_DIR` (or `KALANGO_TRAIND_SOCKET`) is not set.
    NoSocketPath,
    /// Nothing answers on the socket.
    Stopped,
    /// It answered `GET /v1/hello`.
    Running,
}

/// Status of collection: the daemon and the pause flag.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Status {
    pub socket: Option<PathBuf>,
    pub state: DaemonState,
    pub paused: bool,
    /// When the receiver was last answering; only when it is stopped, and only when known.
    pub stopped_since: Option<i64>,
}

impl Status {
    /// The person-facing word for the ingestion card ("ok", "pausada", "parada"…).
    pub fn label(&self) -> &'static str {
        match (&self.state, self.paused) {
            (DaemonState::Running, false) => tr("ok"),
            (DaemonState::Running, true) => tr("paused"),
            (DaemonState::Stopped, _) => tr("stopped"),
            (DaemonState::NoSocketPath, _) => tr("unavailable"),
        }
    }
}

/// Asks the daemon `GET /v1/hello` with short timeouts. `Some(paused)` when it answered 200.
pub fn hello(socket: &Path, timeout: Duration) -> Option<bool> {
    let mut s = UnixStream::connect(socket).ok()?;
    s.set_read_timeout(Some(timeout)).ok()?;
    s.set_write_timeout(Some(timeout)).ok()?;
    s.write_all(
        b"GET /v1/hello HTTP/1.1\r\nHost: traind\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
    )
    .ok()?;
    let mut buf = Vec::with_capacity(512);
    let mut chunk = [0u8; 512];
    loop {
        match s.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if buf.len() > 16 * 1024 {
                    return None;
                }
                if let Some(v) = parse_hello(&buf) {
                    return Some(v);
                }
            }
            Err(_) => break,
        }
    }
    parse_hello(&buf)
}

/// `Some(paused)` from a complete `200` response of `/v1/hello`.
pub fn parse_hello(raw: &[u8]) -> Option<bool> {
    let text = std::str::from_utf8(raw).ok()?;
    let (head, body) = text.split_once("\r\n\r\n")?;
    if !head.starts_with("HTTP/1.1 200") {
        return None;
    }
    let v: serde_json::Value = serde_json::from_str(body.trim()).ok()?;
    if v.get("service")?.as_str()? != "kalango-traind" {
        return None;
    }
    v.get("paused")?.as_bool()
}

/// Probes the daemon and reads the pause flag of `data_dir`.
pub fn status(data_dir: &Path) -> Status {
    let socket = train_ingest::server::default_socket_path();
    let paused_flag = train_ingest::pause::is_paused(data_dir);
    let Some(sock) = socket.clone() else {
        return Status {
            socket,
            state: DaemonState::NoSocketPath,
            paused: paused_flag,
            stopped_since: None,
        };
    };
    match hello(&sock, Duration::from_millis(400)) {
        Some(paused) => Status {
            socket,
            state: DaemonState::Running,
            paused: paused || paused_flag,
            stopped_since: None,
        },
        None => Status {
            socket,
            state: DaemonState::Stopped,
            paused: paused_flag,
            stopped_since: train_ingest::alive::last_alive_ns(data_dir, crate::vm::now_ns()),
        },
    }
}

/// Looks for `kalango-train`: `$KALANGO_TRAIN_BIN`, then next to this program, then the directories of `$PATH`.
pub fn find_binary() -> Option<PathBuf> {
    let is_exe = |p: &Path| p.is_file();
    if let Some(p) = std::env::var_os(BIN_ENV)
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
    {
        return is_exe(&p).then_some(p);
    }
    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(Path::to_path_buf))
    {
        let p = dir.join("kalango-train");
        if is_exe(&p) {
            return Some(p);
        }
    }
    std::env::var_os("PATH").and_then(|path| {
        std::env::split_paths(&path)
            .map(|d| d.join("kalango-train"))
            .find(|p| is_exe(p))
    })
}

/// Whether this process runs as root (the window refuses to start the daemon then).
pub fn running_as_root() -> bool {
    // SAFETY: geteuid has no preconditions and cannot fail.
    unsafe { libc::geteuid() == 0 }
}

/// Starts `kalango-train --data-dir <dir> daemon` as the person's own process, detached from the window (its own
/// process group: closing the window or a Ctrl-C in the terminal that opened it does not stop collection). Its
/// output goes to `<data_dir>/traind.log` (0600). Returns once the daemon answers, or the reason it did not.
pub fn start(data_dir: &Path) -> Result<(), String> {
    if running_as_root() {
        return Err(tr(
            "The window does not start the receiver as root: open it as your own user.",
        )
        .into());
    }
    let bin = find_binary().ok_or_else(|| {
        tr("kalango-train was not found next to this program nor in PATH.").to_string()
    })?;
    train_store::paths::ensure_private_dir(data_dir).map_err(|e| e.to_string())?;
    let log_path = data_dir.join(LOG_FILE);
    let log = open_log(&log_path).map_err(|e| format!("{}: {e}", log_path.display()))?;
    let log2 = log.try_clone().map_err(|e| e.to_string())?;
    let mut cmd = Command::new(&bin);
    cmd.arg("--data-dir")
        .arg(data_dir)
        .arg("daemon")
        .stdin(Stdio::null())
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(log2))
        .process_group(0);
    let mut child = cmd.spawn().map_err(|e| format!("{}: {e}", bin.display()))?;
    let socket = train_ingest::server::default_socket_path();
    for _ in 0..40 {
        std::thread::sleep(Duration::from_millis(100));
        if let Ok(Some(code)) = child.try_wait() {
            return Err(format!(
                "{} ({code}); {}",
                tr("The receiver exited right away"),
                tr("see its log")
            ));
        }
        if let Some(s) = &socket {
            if hello(s, Duration::from_millis(300)).is_some() {
                // the daemon outlives the window; reap it in the background if it ever exits while we are open
                std::thread::spawn(move || {
                    let _ = child.wait();
                });
                return Ok(());
            }
        }
    }
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Err(tr("The receiver did not answer within 4 s; see its log.").into())
}

/// Opens the log for appending, owner-only, never through a symbolic link.
fn open_log(p: &Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(p)
}

/// The last `max_lines` lines of the daemon's log (empty when there is none).
pub fn log_tail(data_dir: &Path, max_lines: usize) -> String {
    let Ok(text) = std::fs::read(data_dir.join(LOG_FILE)) else {
        return String::new();
    };
    let tail = if text.len() > 64 * 1024 {
        &text[text.len() - 64 * 1024..]
    } else {
        &text[..]
    };
    let s = String::from_utf8_lossy(tail);
    let lines: Vec<&str> = s.lines().collect();
    lines[lines.len().saturating_sub(max_lines)..].join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hello_is_parsed_only_from_a_200_of_the_daemon() {
        let ok = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 80\r\n\r\n{\"service\":\"kalango-traind\",\"schema_version\":1,\"paused\":true,\"max_body_bytes\":4194304}";
        assert_eq!(parse_hello(ok), Some(true));
        let other = b"HTTP/1.1 200 OK\r\n\r\n{\"service\":\"other\",\"paused\":false}";
        assert_eq!(parse_hello(other), None);
        let err = b"HTTP/1.1 503 Busy\r\n\r\n{}";
        assert_eq!(parse_hello(err), None);
        assert_eq!(parse_hello(b"HTTP/1.1 200 OK\r\n"), None, "incomplete");
    }

    #[test]
    fn a_missing_socket_is_stopped_not_an_error() {
        let d = tempfile::tempdir().unwrap();
        assert_eq!(
            hello(&d.path().join("nada.sock"), Duration::from_millis(50)),
            None
        );
    }

    #[test]
    fn the_log_tail_keeps_the_last_lines() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join(LOG_FILE), "a\nb\nc\nd\n").unwrap();
        assert_eq!(log_tail(d.path(), 2), "c\nd");
        assert_eq!(log_tail(&d.path().join("x"), 2), "");
    }
}
