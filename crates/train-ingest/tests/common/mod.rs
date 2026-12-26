#![allow(dead_code)]
use prost::Message;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use train_ingest::otlp::*;
use train_ingest::{start, DaemonConfig, Running};

pub fn tid(n: u8) -> Vec<u8> {
    let mut b = vec![0u8; 16];
    b[0] = n;
    b[15] = 9;
    b
}
pub fn sid(n: u8) -> Vec<u8> {
    let mut b = vec![0u8; 8];
    b[0] = n;
    b[7] = 9;
    b
}

pub fn span(
    trace: u8,
    id: u8,
    parent: Option<u8>,
    name: &str,
    start: u64,
    end: u64,
    attrs: Vec<KeyValue>,
) -> Span {
    Span {
        trace_id: tid(trace),
        span_id: sid(id),
        parent_span_id: parent.map(sid).unwrap_or_default(),
        name: name.into(),
        kind: 1,
        start_time_unix_nano: start,
        end_time_unix_nano: end,
        attributes: attrs,
        events: vec![],
        status: None,
    }
}

pub fn event(name: &str, attrs: Vec<KeyValue>) -> SpanEvent {
    SpanEvent {
        time_unix_nano: 1,
        name: name.into(),
        attributes: attrs,
    }
}

pub fn request(res: Vec<KeyValue>, spans: Vec<Span>) -> ExportTraceServiceRequest {
    ExportTraceServiceRequest {
        resource_spans: vec![ResourceSpans {
            resource: Some(Resource { attributes: res }),
            scope_spans: vec![ScopeSpans { spans }],
        }],
    }
}

pub fn res(mode: &str) -> Vec<KeyValue> {
    vec![
        kv_str("service.name", "kalango-agente"),
        kv_int("kalango.schema_version", 1),
        kv_str("kalango.privacy.mode", mode),
    ]
}

pub fn root_span(trace: u8, start: u64) -> Span {
    span(
        trace,
        1,
        None,
        "kalango.turn",
        start,
        start + 2000,
        vec![
            kv_str("kalango.session.id", "s-1"),
            kv_str("kalango.agent.id", "agente"),
        ],
    )
}

pub fn chat_span(trace: u8, id: u8, parent: u8, start: u64) -> Span {
    span(
        trace,
        id,
        Some(parent),
        "chat lfm3",
        start,
        start + 500,
        vec![
            kv_str("gen_ai.operation.name", "chat"),
            kv_str("gen_ai.provider.name", "llama.cpp"),
            kv_str("gen_ai.request.model", "lfm3-1.7b"),
            kv_int("gen_ai.usage.input_tokens", 100),
            kv_int("gen_ai.usage.output_tokens", 20),
        ],
    )
}

pub fn tool_span(trace: u8, id: u8, parent: u8, start: u64, name: &str) -> Span {
    span(
        trace,
        id,
        Some(parent),
        &format!("execute_tool {name}"),
        start,
        start + 100,
        vec![
            kv_str("gen_ai.operation.name", "execute_tool"),
            kv_str("kalango.tool.name", name),
            kv_str("kalango.tool.level", "read"),
            kv_bool("kalango.tool.read_only", true),
            kv_str("kalango.approval", "none"),
            kv_str("kalango.provenance", "tool_local"),
        ],
    )
}

pub fn turn(trace: u8, start: u64) -> ExportTraceServiceRequest {
    request(
        res("metadata"),
        vec![
            root_span(trace, start),
            chat_span(trace, 2, 1, start + 10),
            tool_span(trace, 3, 1, start + 600, "ls"),
        ],
    )
}

pub struct Env {
    pub dir: tempfile::TempDir,
    pub sock: PathBuf,
    pub data: PathBuf,
}

impl Env {
    pub fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("run/kalango/traind.sock");
        let data = dir.path().join("data/kalango/train");
        Env { dir, sock, data }
    }
    pub fn config(&self) -> DaemonConfig {
        let mut c = DaemonConfig::new(self.sock.clone(), self.data.clone());
        c.retention_every = std::time::Duration::ZERO;
        c
    }
    pub fn start(&self) -> Running {
        start(self.config()).expect("daemon sobe")
    }
    pub fn read_store(&self) -> train_store::Store {
        train_store::Store::open_with(
            &self.data,
            train_store::StoreOptions {
                read_only: true,
                ..Default::default()
            },
        )
        .unwrap()
    }
}

pub fn raw_request(
    sock: &Path,
    method: &str,
    path: &str,
    ctype: Option<&str>,
    body: &[u8],
) -> (u16, Vec<u8>) {
    let mut s = UnixStream::connect(sock).unwrap();
    s.set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    let mut head = format!(
        "{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n",
        body.len()
    );
    if let Some(c) = ctype {
        head.push_str(&format!("Content-Type: {c}\r\n"));
    }
    head.push_str("Connection: close\r\n\r\n");
    // o servidor pode responder (503/413) e fechar antes de ler tudo: erro de escrita não importa, a resposta sim
    let _ = s.write_all(head.as_bytes());
    let _ = s.write_all(body);
    read_response(&mut s)
}

pub fn read_response(s: &mut UnixStream) -> (u16, Vec<u8>) {
    let mut out = Vec::new();
    let _ = s.read_to_end(&mut out);
    parse_response(&out)
}

pub fn parse_response(out: &[u8]) -> (u16, Vec<u8>) {
    let text = String::from_utf8_lossy(out);
    let code: u16 = text
        .split(' ')
        .nth(1)
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    let body = out
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|p| out[p + 4..].to_vec())
        .unwrap_or_default();
    (code, body)
}

pub fn post_proto(sock: &Path, req: &ExportTraceServiceRequest) -> u16 {
    raw_request(
        sock,
        "POST",
        "/v1/traces",
        Some("application/x-protobuf"),
        &req.encode_to_vec(),
    )
    .0
}
