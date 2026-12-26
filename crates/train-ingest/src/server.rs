//! Receptor HTTP/1.1 sobre socket Unix: `POST /v1/traces` (OTLP protobuf e JSON) e `GET /v1/hello`.
//!
//! Defesas: `SO_PEERCRED`, limite de corpo e de cabeçalhos, limite de conexões, prazos de leitura, sem `chunked`.
//! A fila é limitada e **nunca bloqueia** o produtor (veja [`crate::queue`]).

use crate::alive::Heartbeat;
use train_store::registry::ReportedPrompt;
use crate::normalize::{normalize, NormConfig, NormStats, SCHEMA_VERSION};
use crate::otlp::{
    decode_json, decode_protobuf, ExportTraceServiceRequest, ExportTraceServiceResponse,
};
use crate::pause;
use crate::peer::{current_uid, peer, uid_allowed};
use crate::queue::BoundedQueue;
use prost::Message;
use std::collections::{HashSet, VecDeque};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use train_core::{Score, TraceId};
use train_store::{Emitter, IngestObs};

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub socket_path: PathBuf,
    pub data_dir: PathBuf,
    pub max_body: usize,
    pub max_header: usize,
    pub max_conns: usize,
    /// Capacidade da fila, em spans.
    pub queue_cap: usize,
    pub read_timeout: Duration,
    pub request_deadline: Duration,
    pub allowed_uid: u32,
    pub norm: NormConfig,
}

impl ServerConfig {
    pub fn new(socket_path: PathBuf, data_dir: PathBuf) -> Self {
        Self {
            socket_path,
            data_dir,
            max_body: 4 * 1024 * 1024,
            max_header: 16 * 1024,
            max_conns: 16,
            queue_cap: 8192,
            read_timeout: Duration::from_secs(5),
            request_deadline: Duration::from_secs(30),
            allowed_uid: current_uid(),
            norm: NormConfig::default(),
        }
    }
}

pub struct Job {
    pub items: Vec<IngestObs>,
    pub scores: Vec<Score>,
    pub prompts: Vec<ReportedPrompt>,
    /// The process that sent it, when known.
    pub emitter: Option<Emitter>,
}

/// The traces that already lost a span, so each one is counted once: the person is told about traces, not spans.
/// Only the newest [`Self::CAP`] are remembered.
#[derive(Default)]
struct DroppedTraces {
    seen: HashSet<TraceId>,
    order: VecDeque<TraceId>,
}

impl DroppedTraces {
    const CAP: usize = 16_384;

    /// How many of the traces in `jobs` had not lost anything yet.
    fn add(&mut self, jobs: &[Job]) -> u64 {
        let mut new = 0;
        let mut last = None;
        for id in jobs.iter().flat_map(|j| &j.items).map(|i| i.obs.trace_id) {
            // a batch carries the spans of one trace together
            if last.replace(id) == Some(id) || !self.seen.insert(id) {
                continue;
            }
            new += 1;
            self.order.push_back(id);
            if self.order.len() > Self::CAP {
                if let Some(old) = self.order.pop_front() {
                    self.seen.remove(&old);
                }
            }
        }
        new
    }
}

#[derive(Default)]
pub struct Counters {
    pub received_requests: AtomicU64,
    pub received_spans: AtomicU64,
    pub accepted_spans: AtomicU64,
    pub paused_dropped: AtomicU64,
    pub rejected_requests: AtomicU64,
    pub invalid_spans: AtomicU64,
    pub span_cap_dropped: AtomicU64,
    pub content_stripped: AtomicU64,
    pub secrets_redacted: AtomicU64,
    pub truncated: AtomicU64,
    pub newer_schema: AtomicU64,
    pub unknown_schema: AtomicU64,
    pub dropped_attrs: AtomicU64,
    pub refused_uid: AtomicU64,
    pub refused_conn_cap: AtomicU64,
    pub stored_observations: AtomicU64,
    pub write_errors: AtomicU64,
    /// Spans and scores the base refused, each one alone.
    pub rejected_items: AtomicU64,
    /// Prompt texts that broke the scrubber: not kept.
    pub scrub_failures: AtomicU64,
}

impl Counters {
    pub fn add_norm(&self, s: &NormStats) {
        let r = Ordering::Relaxed;
        self.accepted_spans.fetch_add(s.spans_accepted, r);
        self.invalid_spans.fetch_add(s.invalid_spans, r);
        self.span_cap_dropped.fetch_add(s.span_cap_dropped, r);
        self.content_stripped.fetch_add(s.content_stripped, r);
        self.secrets_redacted.fetch_add(s.secrets_redacted, r);
        self.truncated.fetch_add(s.truncated, r);
        self.newer_schema.fetch_add(s.newer_schema, r);
        self.unknown_schema.fetch_add(s.unknown_schema, r);
        self.dropped_attrs.fetch_add(s.dropped_attrs, r);
    }

    pub fn snapshot(&self) -> Vec<(&'static str, u64)> {
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        vec![
            ("received_requests", g(&self.received_requests)),
            ("received_spans", g(&self.received_spans)),
            ("accepted_spans", g(&self.accepted_spans)),
            ("paused_dropped", g(&self.paused_dropped)),
            ("rejected_requests", g(&self.rejected_requests)),
            ("invalid_spans", g(&self.invalid_spans)),
            ("span_cap_dropped", g(&self.span_cap_dropped)),
            ("content_stripped", g(&self.content_stripped)),
            ("secrets_redacted", g(&self.secrets_redacted)),
            ("truncated", g(&self.truncated)),
            ("newer_schema", g(&self.newer_schema)),
            ("unknown_schema", g(&self.unknown_schema)),
            ("dropped_attrs", g(&self.dropped_attrs)),
            ("refused_uid", g(&self.refused_uid)),
            ("refused_conn_cap", g(&self.refused_conn_cap)),
            ("stored_observations", g(&self.stored_observations)),
            ("write_errors", g(&self.write_errors)),
            ("rejected_items", g(&self.rejected_items)),
            ("scrub_failures", g(&self.scrub_failures)),
        ]
    }
}

pub struct Shared {
    pub cfg: ServerConfig,
    pub queue: BoundedQueue<Job>,
    pub counters: Counters,
    pub active: AtomicUsize,
    pub shutdown: AtomicBool,
    /// Traces that lost one span or more because the queue was full.
    pub dropped_traces: AtomicU64,
    dropped_seen: Mutex<DroppedTraces>,
}

impl Shared {
    pub fn new(cfg: ServerConfig) -> Self {
        let cap = cfg.queue_cap;
        Self {
            cfg,
            queue: BoundedQueue::new(cap),
            counters: Counters::default(),
            active: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            dropped_traces: AtomicU64::new(0),
            dropped_seen: Mutex::default(),
        }
    }
}

// ------------------------------------------------------------------ socket

/// Caminho do socket: `KALANGO_TRAIND_SOCKET` (testes e instalações especiais) ou `$XDG_RUNTIME_DIR/kalango/traind.sock`.
pub fn default_socket_path() -> Option<PathBuf> {
    socket_path_from(|k| std::env::var_os(k))
}

pub fn socket_path_from(get: impl Fn(&str) -> Option<std::ffi::OsString>) -> Option<PathBuf> {
    if let Some(p) = get("KALANGO_TRAIND_SOCKET").filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(p));
    }
    let base = get("XDG_RUNTIME_DIR").filter(|v| !v.is_empty())?; // nunca cai para /tmp
    Some(PathBuf::from(base).join("kalango").join("traind.sock"))
}

/// Pasta do socket: criada com 0700 se não existir. Se existir, tem de ser nossa e sem escrita para outros; a pasta
/// `kalango/` é apertada para 0700, qualquer outra pasta com acesso de grupo/outros é recusada (não mexemos em pastas
/// que não criamos, como o `$HOME`).
fn ensure_socket_dir(dir: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::MetadataExt;
    let other = |m: String| std::io::Error::other(m);
    if !dir.exists() {
        return train_store::paths::ensure_private_dir(dir).map_err(|e| other(e.to_string()));
    }
    let md = std::fs::symlink_metadata(dir)?;
    if md.file_type().is_symlink() || !md.is_dir() || md.uid() != current_uid() {
        return Err(other(format!(
            "pasta do socket insegura: {}",
            dir.display()
        )));
    }
    if md.mode() & 0o077 != 0 {
        if dir.file_name().is_some_and(|n| n == "kalango") {
            return train_store::paths::ensure_private_dir(dir).map_err(|e| other(e.to_string()));
        }
        return Err(other(format!(
            "a pasta do socket precisa ser 0700: {}",
            dir.display()
        )));
    }
    Ok(())
}

pub fn bind_socket(path: &Path) -> std::io::Result<UnixListener> {
    use std::os::unix::fs::{FileTypeExt, PermissionsExt};
    let parent = path
        .parent()
        .ok_or_else(|| std::io::Error::other("caminho do socket sem pasta"))?;
    ensure_socket_dir(parent)?;
    if let Ok(md) = std::fs::symlink_metadata(path) {
        if !md.file_type().is_socket() {
            return Err(std::io::Error::other(format!(
                "{} existe e não é um socket",
                path.display()
            )));
        }
        if UnixStream::connect(path).is_ok() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::AddrInUse,
                "já existe um daemon respondendo neste socket",
            ));
        }
        // SAFETY: only reads this process's user
        if std::os::unix::fs::MetadataExt::uid(&md) != unsafe { libc::geteuid() } {
            return Err(std::io::Error::other(format!("{} é de outro usuário", path.display())));
        }
        std::fs::remove_file(path)?; // socket velho, deste usuário, a que ninguém responde
    }
    let l = UnixListener::bind(path)?;
    // A pasta é 0700 e nossa, então ninguém alcança o socket antes deste chmod.
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    l.set_nonblocking(true)?;
    Ok(l)
}

fn wait_readable(fd: i32, ms: i32) -> bool {
    let mut p = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: `p` é um pollfd válido e `nfds` é 1.
    let n = unsafe { libc::poll(&mut p, 1, ms) };
    n > 0
}

pub fn accept_loop(listener: UnixListener, sh: Arc<Shared>) {
    // this thread answers the socket, so it is the one that says when it was last alive
    let mut heart = Heartbeat::new(&sh.cfg.data_dir);
    while !sh.shutdown.load(Ordering::Relaxed) {
        heart.beat();
        if !wait_readable(listener.as_raw_fd(), 200) {
            continue;
        }
        loop {
            match listener.accept() {
                Ok((stream, _)) => dispatch(stream, &sh),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => {
                    std::thread::sleep(Duration::from_millis(50));
                    break;
                }
            }
        }
    }
    heart.last();
}

fn dispatch(stream: UnixStream, sh: &Arc<Shared>) {
    let _ = stream.set_nonblocking(false);
    let pid = match peer(&stream) {
        Ok((uid, pid)) if uid_allowed(uid, sh.cfg.allowed_uid) => pid,
        _ => {
            sh.counters.refused_uid.fetch_add(1, Ordering::Relaxed);
            return; // fecha sem responder
        }
    };
    if sh.active.fetch_add(1, Ordering::AcqRel) >= sh.cfg.max_conns {
        sh.active.fetch_sub(1, Ordering::AcqRel);
        sh.counters.refused_conn_cap.fetch_add(1, Ordering::Relaxed);
        let mut s = stream;
        let _ = s.set_write_timeout(Some(Duration::from_millis(100)));
        let _ = respond(
            &mut s,
            503,
            "application/json",
            br#"{"error":"too many connections"}"#,
            false,
        );
        return;
    }
    let sh2 = Arc::clone(sh);
    let spawned = std::thread::Builder::new()
        .name("traind-conn".into())
        .stack_size(512 * 1024)
        .spawn(move || {
            struct Guard(Arc<Shared>);
            impl Drop for Guard {
                fn drop(&mut self) {
                    self.0.active.fetch_sub(1, Ordering::AcqRel);
                }
            }
            let _g = Guard(Arc::clone(&sh2));
            handle_connection(stream, &sh2, Emitter::of_pid(pid));
        });
    if spawned.is_err() {
        sh.active.fetch_sub(1, Ordering::AcqRel);
    }
}

// ------------------------------------------------------------------ HTTP

fn reason(code: u16) -> &'static str {
    match code {
        100 => "Continue",
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

fn respond(
    s: &mut UnixStream,
    code: u16,
    ctype: &str,
    body: &[u8],
    keep: bool,
) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 {code} {}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: {}\r\n\r\n",
        reason(code),
        body.len(),
        if keep { "keep-alive" } else { "close" }
    );
    let mut out = Vec::with_capacity(head.len() + body.len());
    out.extend_from_slice(head.as_bytes());
    out.extend_from_slice(body);
    s.write_all(&out)
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

struct Head {
    method: String,
    path: String,
    content_length: Option<usize>,
    content_type: String,
    content_encoding: bool,
    chunked: bool,
    expect_continue: bool,
    close: bool,
}

enum HeadErr {
    Bad,
}

fn parse_head(raw: &[u8]) -> Result<Head, HeadErr> {
    let text = std::str::from_utf8(raw).map_err(|_| HeadErr::Bad)?;
    let mut lines = text.split("\r\n");
    let req = lines.next().ok_or(HeadErr::Bad)?;
    let mut parts = req.split(' ');
    let method = parts.next().ok_or(HeadErr::Bad)?.to_owned();
    let target = parts.next().ok_or(HeadErr::Bad)?;
    let ver = parts.next().ok_or(HeadErr::Bad)?;
    if parts.next().is_some()
        || !(ver == "HTTP/1.1" || ver == "HTTP/1.0")
        || method.is_empty()
        || !target.starts_with('/')
    {
        return Err(HeadErr::Bad);
    }
    let mut h = Head {
        method,
        path: target.split('?').next().unwrap_or("").to_owned(),
        content_length: None,
        content_type: String::new(),
        content_encoding: false,
        chunked: false,
        expect_continue: false,
        close: ver == "HTTP/1.0",
    };
    let mut n = 0;
    for l in lines {
        if l.is_empty() {
            continue;
        }
        n += 1;
        if n > 64 {
            return Err(HeadErr::Bad);
        }
        let (k, v) = l.split_once(':').ok_or(HeadErr::Bad)?;
        let (k, v) = (k.trim().to_ascii_lowercase(), v.trim());
        match k.as_str() {
            "content-length" => {
                let cl: usize = v.parse().map_err(|_| HeadErr::Bad)?;
                if h.content_length.is_some_and(|old| old != cl) {
                    return Err(HeadErr::Bad);
                }
                h.content_length = Some(cl);
            }
            "content-type" => h.content_type = v.to_ascii_lowercase(),
            "content-encoding" => h.content_encoding = !v.eq_ignore_ascii_case("identity"),
            "transfer-encoding" => h.chunked = true,
            "expect" => h.expect_continue = v.eq_ignore_ascii_case("100-continue"),
            "connection" if v.eq_ignore_ascii_case("close") => h.close = true,
            _ => {}
        }
    }
    Ok(h)
}

/// Lê um pedaço. `None` = fim da conexão, erro, desligamento do daemon ou ociosidade acima de `read_timeout`.
fn read_some(s: &mut UnixStream, tmp: &mut [u8], sh: &Shared) -> Option<usize> {
    let idle_since = Instant::now();
    loop {
        match s.read(tmp) {
            Ok(0) => return None,
            Ok(n) => return Some(n),
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock
                        | std::io::ErrorKind::TimedOut
                        | std::io::ErrorKind::Interrupted
                ) =>
            {
                if sh.shutdown.load(Ordering::Relaxed)
                    || idle_since.elapsed() >= sh.cfg.read_timeout
                {
                    return None;
                }
            }
            Err(_) => return None,
        }
    }
}

fn handle_connection(mut s: UnixStream, sh: &Arc<Shared>, emitter: Option<Emitter>) {
    // leituras em fatias curtas: dá para perceber o desligamento e medir o tempo ocioso
    let _ = s.set_read_timeout(Some(Duration::from_millis(200).min(sh.cfg.read_timeout)));
    let _ = s.set_write_timeout(Some(Duration::from_secs(5)));
    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    let mut tmp = [0u8; 16384];
    // Teto de requisições por conexão; a última resposta avisa `Connection: close` (nunca fecha sem aviso).
    const MAX_REQUESTS: usize = 100_000;
    for served in 0..MAX_REQUESTS {
        if sh.shutdown.load(Ordering::Relaxed) {
            return;
        }
        let deadline = Instant::now() + sh.cfg.request_deadline;
        // cabeçalhos
        let hend = loop {
            if let Some(p) = find(&buf, b"\r\n\r\n") {
                break p;
            }
            if buf.len() > sh.cfg.max_header {
                let _ = respond(&mut s, 431, "application/json", b"{}", false);
                return;
            }
            if Instant::now() > deadline {
                return;
            }
            match read_some(&mut s, &mut tmp, sh) {
                Some(n) => buf.extend_from_slice(&tmp[..n]),
                None => return,
            }
        };
        if hend > sh.cfg.max_header {
            let _ = respond(&mut s, 431, "application/json", b"{}", false);
            return;
        }
        let head = match parse_head(&buf[..hend]) {
            Ok(h) => h,
            Err(HeadErr::Bad) => {
                sh.counters
                    .rejected_requests
                    .fetch_add(1, Ordering::Relaxed);
                let _ = respond(
                    &mut s,
                    400,
                    "application/json",
                    br#"{"error":"bad request"}"#,
                    false,
                );
                return;
            }
        };
        let body_start = hend + 4;
        let keep = !head.close && served + 1 < MAX_REQUESTS;

        match (head.method.as_str(), head.path.as_str()) {
            ("GET", "/v1/hello") => {
                let body = format!(
                    r#"{{"service":"kalango-traind","schema_version":{SCHEMA_VERSION},"paused":{},"max_body_bytes":{}}}"#,
                    pause::is_paused(&sh.cfg.data_dir),
                    sh.cfg.max_body
                );
                buf.drain(..body_start);
                if respond(&mut s, 200, "application/json", body.as_bytes(), keep).is_err() || !keep
                {
                    return;
                }
            }
            ("POST", "/v1/traces") => {
                if head.chunked {
                    let _ = respond(
                        &mut s,
                        501,
                        "application/json",
                        br#"{"error":"chunked not supported"}"#,
                        false,
                    );
                    return;
                }
                let Some(len) = head.content_length else {
                    let _ = respond(
                        &mut s,
                        411,
                        "application/json",
                        br#"{"error":"content-length required"}"#,
                        false,
                    );
                    return;
                };
                if len > sh.cfg.max_body {
                    sh.counters
                        .rejected_requests
                        .fetch_add(1, Ordering::Relaxed);
                    let _ = respond(
                        &mut s,
                        413,
                        "application/json",
                        br#"{"error":"body too large"}"#,
                        false,
                    );
                    return;
                }
                let json = head.content_type.starts_with("application/json");
                let proto = head.content_type.starts_with("application/x-protobuf");
                if head.content_encoding || !(json || proto) {
                    sh.counters
                        .rejected_requests
                        .fetch_add(1, Ordering::Relaxed);
                    let _ = respond(
                        &mut s,
                        415,
                        "application/json",
                        br#"{"error":"unsupported media type"}"#,
                        false,
                    );
                    return;
                }
                if head.expect_continue && buf.len() < body_start + len {
                    let _ = s.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
                }
                while buf.len() < body_start + len {
                    if Instant::now() > deadline {
                        return;
                    }
                    match read_some(&mut s, &mut tmp, sh) {
                        Some(n) => buf.extend_from_slice(&tmp[..n]),
                        None => return,
                    }
                }
                let body: Vec<u8> = buf[body_start..body_start + len].to_vec();
                buf.drain(..body_start + len);
                let (code, ctype, resp) = handle_traces(sh, &body, json, emitter);
                if respond(&mut s, code, ctype, &resp, keep).is_err() || !keep {
                    return;
                }
            }
            (_, "/v1/hello" | "/v1/traces") => {
                let _ = respond(&mut s, 405, "application/json", b"{}", false);
                return;
            }
            _ => {
                let _ = respond(&mut s, 404, "application/json", b"{}", false);
                return;
            }
        }
    }
}

fn count_spans(req: &ExportTraceServiceRequest) -> u64 {
    req.resource_spans
        .iter()
        .flat_map(|r| &r.scope_spans)
        .map(|s| s.spans.len() as u64)
        .sum()
}

fn handle_traces(
    sh: &Arc<Shared>,
    body: &[u8],
    json: bool,
    emitter: Option<Emitter>,
) -> (u16, &'static str, Vec<u8>) {
    let c = &sh.counters;
    c.received_requests.fetch_add(1, Ordering::Relaxed);
    let ctype = if json {
        "application/json"
    } else {
        "application/x-protobuf"
    };
    let decoded = if json {
        decode_json(body)
    } else {
        decode_protobuf(body)
    };
    let req = match decoded {
        Ok(r) => r,
        Err(_) => {
            c.rejected_requests.fetch_add(1, Ordering::Relaxed);
            return (
                400,
                "application/json",
                br#"{"error":"malformed body"}"#.to_vec(),
            );
        }
    };
    let n = count_spans(&req);
    c.received_spans.fetch_add(n, Ordering::Relaxed);
    let ok = |json: bool| {
        if json {
            br#"{"partialSuccess":{}}"#.to_vec()
        } else {
            ExportTraceServiceResponse::default().encode_to_vec()
        }
    };
    if pause::is_paused(&sh.cfg.data_dir) {
        c.paused_dropped.fetch_add(n, Ordering::Relaxed);
        return (200, ctype, ok(json));
    }
    let norm = normalize(&req, &sh.cfg.norm);
    c.add_norm(&norm.stats);
    if !(norm.items.is_empty() && norm.scores.is_empty()) {
        let w = norm.items.len().max(1);
        let (_, evicted) = sh.queue.push_evicting(
            Job {
                items: norm.items,
                scores: norm.scores,
                prompts: norm.prompts,
                emitter,
            },
            w,
        );
        if !evicted.is_empty() {
            let new = sh
                .dropped_seen
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .add(&evicted);
            sh.dropped_traces.fetch_add(new, Ordering::Relaxed);
        }
    }
    (200, ctype, ok(json))
}

#[cfg(test)]
mod tests {
    use super::*;
    use train_core::{ObsKind, Observation, SpanId};

    fn job(traces: &[u32]) -> Job {
        let items = traces.iter().map(|n| {
            let mut b = [1u8; 16];
            b[..4].copy_from_slice(&n.to_be_bytes());
            let id = TraceId::from_slice(&b).unwrap();
            let span = SpanId::from_slice(&[1; 8]).unwrap();
            IngestObs {
                obs: Observation::new(id, span, ObsKind::Span, "x"),
                root: None,
            }
        });
        Job {
            items: items.collect(),
            scores: vec![],
            prompts: vec![],
            emitter: None,
        }
    }

    #[test]
    fn a_trace_that_loses_many_spans_is_counted_once() {
        let mut d = DroppedTraces::default();
        assert_eq!(d.add(&[job(&[1, 1, 2, 1]), job(&[2, 3])]), 3);
        assert_eq!(d.add(&[job(&[1, 2, 3])]), 0);
        assert_eq!(d.add(&[job(&[4])]), 1);
        // the memory is bounded: only the newest are kept
        let many: Vec<u32> = (10..10 + DroppedTraces::CAP as u32).collect();
        assert_eq!(d.add(&[job(&many)]), DroppedTraces::CAP as u64);
        assert_eq!(
            (d.seen.len(), d.order.len()),
            (DroppedTraces::CAP, DroppedTraces::CAP)
        );
        assert_eq!(d.add(&[job(&[4])]), 1, "forgotten by now");
    }
}
