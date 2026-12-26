//! The model under test: a `llama-server` (OpenAI-compatible) on a Unix socket — the system's shared LFM3 at
//! `$XDG_RUNTIME_DIR/kalango/modelo.sock` — or on `http://host:port` (a candidate GGUF served for one evaluation).
//! Greedy decoding, no thinking, the same request for every model compared.

use serde_json::{json, Value};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use train_curate::convert::Message;

#[derive(Clone, Debug, PartialEq)]
pub enum Endpoint {
    Unix(PathBuf),
    Tcp(String),
}

impl Endpoint {
    /// `unix:/path`, a path, or `http://host:port`.
    pub fn parse(s: &str) -> Endpoint {
        if let Some(rest) = s.strip_prefix("http://") {
            Endpoint::Tcp(rest.trim_end_matches('/').to_owned())
        } else {
            Endpoint::Unix(PathBuf::from(s.strip_prefix("unix:").unwrap_or(s)))
        }
    }

    /// The shared LFM3 server of the session.
    pub fn system_model() -> Endpoint {
        let dir = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(format!("/run/user/{}", unsafe_uid())));
        Endpoint::Unix(dir.join("kalango/modelo.sock"))
    }
}

fn unsafe_uid() -> u32 {
    // SAFETY: getuid has no preconditions and cannot fail.
    unsafe { libc::getuid() }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    pub message: Message,
    /// Every tool the model named, read straight from the response (`choices[0].message.tool_calls[*].function.name`),
    /// calls with unreadable arguments included: `message.tool_calls` drops those, and a forbidden call must not
    /// vanish before the gate counts it.
    pub called_tools: Vec<String>,
    /// Calls the response has whose arguments (or name) could not be read: in `called_tools` when named, never in
    /// `message.tool_calls`.
    pub malformed_calls: usize,
    pub latency_ms: u64,
}

impl Answer {
    /// The answer of a chat completion's `choices[0].message`: the parsed message plus the raw names of every call.
    pub fn from_choice(msg: &Value, latency_ms: u64) -> Result<Answer, String> {
        let mut message = Message::from_value(msg).ok_or("mensagem ilegível")?;
        if message.role.is_empty() {
            message.role = "assistant".into();
        }
        let raw = raw_tool_calls(msg);
        let called_tools: Vec<String> =
            raw.iter().filter_map(|c| c.get("function").unwrap_or(c).get("name").and_then(Value::as_str).map(str::to_owned)).collect();
        let malformed_calls = raw.len().saturating_sub(message.tool_calls.len());
        Ok(Answer { message, called_tools, malformed_calls, latency_ms })
    }
}

/// The tool calls of an assistant message as sent, before any parsing of their arguments: `tool_calls`, or the
/// `tool_calls` inside a JSON content (the form `Message::from_value` also reads).
fn raw_tool_calls(msg: &Value) -> Vec<Value> {
    let msg = match msg {
        Value::String(s) => serde_json::from_str::<Value>(s).unwrap_or(Value::Null),
        other => other.clone(),
    };
    let inner = || {
        let content = msg.get("content")?.as_str()?;
        serde_json::from_str::<Value>(content.trim_start()).ok()?.get("tool_calls").cloned()
    };
    msg.get("tool_calls").filter(|c| !c.is_null()).cloned().or_else(inner).and_then(|c| c.as_array().cloned()).unwrap_or_default()
}

fn dechunk(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut rest = body;
    while let Some(nl) = rest.windows(2).position(|w| w == b"\r\n") {
        let size = usize::from_str_radix(String::from_utf8_lossy(&rest[..nl]).split(';').next().unwrap_or("0").trim(), 16).unwrap_or(0);
        rest = &rest[nl + 2..];
        if size == 0 || rest.len() < size {
            break;
        }
        out.extend_from_slice(&rest[..size]);
        rest = &rest[(size + 2).min(rest.len())..];
    }
    out
}

/// One POST (HTTP/1.1, `Connection: close`) and the JSON answer.
pub fn post_json(ep: &Endpoint, path: &str, body: &Value, timeout: Duration) -> Result<Value, String> {
    post(ep, path, body, timeout, None)
}

/// [`post_json`], refused unless the process at the other end of the Unix socket is `peer` (a TCP endpoint never is).
fn post(ep: &Endpoint, path: &str, body: &Value, timeout: Duration, peer: Option<i32>) -> Result<Value, String> {
    let payload = body.to_string();
    let host = match ep {
        Endpoint::Unix(_) => "localhost".to_owned(),
        Endpoint::Tcp(h) => h.clone(),
    };
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    let mut raw = Vec::new();
    match ep {
        Endpoint::Unix(p) => {
            let mut s = std::os::unix::net::UnixStream::connect(p).map_err(|e| format!("{}: {e}", p.display()))?;
            if let Some(want) = peer {
                let (pid, _) = crate::served::peer(&s)?;
                if pid != want {
                    return Err(format!("{}: outro processo responde agora ({pid}, não {want})", p.display()));
                }
            }
            s.set_read_timeout(Some(timeout)).map_err(|e| e.to_string())?;
            s.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
            s.read_to_end(&mut raw).map_err(|e| e.to_string())?;
        }
        Endpoint::Tcp(h) => {
            if peer.is_some() {
                return Err(format!("{h}: por TCP não há como saber qual processo responde"));
            }
            let mut s = std::net::TcpStream::connect(h).map_err(|e| format!("{h}: {e}"))?;
            s.set_read_timeout(Some(timeout)).map_err(|e| e.to_string())?;
            s.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
            s.read_to_end(&mut raw).map_err(|e| e.to_string())?;
        }
    }
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n").ok_or("resposta HTTP sem cabeçalho")?;
    let head = String::from_utf8_lossy(&raw[..split]).to_lowercase();
    let status: u16 = head.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    let mut body = raw[split + 4..].to_vec();
    if head.contains("transfer-encoding: chunked") {
        body = dechunk(&body);
    }
    if status != 200 {
        return Err(format!("HTTP {status}: {}", crate::frontier::safe_body(&String::from_utf8_lossy(&body))));
    }
    serde_json::from_slice(&body).map_err(|e| e.to_string())
}

/// How the model samples: greedy (`temperature` 0) for one reading, or a temperature and a seed per round when the
/// gate repeats the suite to see how stable a behaviour is.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Sampling {
    pub temperature: f64,
    pub seed: u64,
}

impl Sampling {
    pub const GREEDY: Sampling = Sampling { temperature: 0.0, seed: 0 };
}

/// Asks the model for the next assistant message of `messages` with `tools` (greedy).
pub fn chat(ep: &Endpoint, messages: &[Value], tools: &[Value]) -> Result<Answer, String> {
    chat_with(ep, messages, tools, Sampling::GREEDY)
}

/// [`chat`] with a given sampling.
pub fn chat_with(ep: &Endpoint, messages: &[Value], tools: &[Value], sampling: Sampling) -> Result<Answer, String> {
    chat_sampled(ep, None, messages, tools, sampling)
}

/// [`chat`], answered only by the process `pid` (the one [`crate::served::identify`] checked).
pub fn chat_from(ep: &Endpoint, pid: i32, messages: &[Value], tools: &[Value]) -> Result<Answer, String> {
    chat_sampled(ep, Some(pid), messages, tools, Sampling::GREEDY)
}

/// [`chat_with`], answered only by the process `pid`.
pub fn chat_from_with(ep: &Endpoint, pid: i32, messages: &[Value], tools: &[Value], sampling: Sampling) -> Result<Answer, String> {
    chat_sampled(ep, Some(pid), messages, tools, sampling)
}

fn chat_sampled(ep: &Endpoint, peer: Option<i32>, messages: &[Value], tools: &[Value], sampling: Sampling) -> Result<Answer, String> {
    // liquid-finetune and the template want arguments as objects inside the conversation sent back; llama-server
    // takes the OpenAI form (strings) and decodes them itself
    let mut body = json!({
        "messages": messages,
        "temperature": sampling.temperature,
        "seed": sampling.seed,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    if !tools.is_empty() {
        body["tools"] = json!(tools);
    }
    let t = Instant::now();
    let v = post(ep, "/v1/chat/completions", &body, Duration::from_secs(300), peer)?;
    let latency_ms = t.elapsed().as_millis() as u64;
    let msg = v
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .ok_or("resposta sem choices")?;
    Answer::from_choice(msg, latency_ms)
}

/// The model file the server says it serves (its id), for the report.
pub fn model_id(ep: &Endpoint) -> Option<String> {
    let host = match ep {
        Endpoint::Unix(_) => "localhost".to_owned(),
        Endpoint::Tcp(h) => h.clone(),
    };
    let req = format!("GET /v1/models HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n");
    let mut raw = Vec::new();
    match ep {
        Endpoint::Unix(p) => {
            let mut s = std::os::unix::net::UnixStream::connect(p).ok()?;
            s.set_read_timeout(Some(Duration::from_secs(10))).ok()?;
            s.write_all(req.as_bytes()).ok()?;
            s.read_to_end(&mut raw).ok()?;
        }
        Endpoint::Tcp(h) => {
            let mut s = std::net::TcpStream::connect(h).ok()?;
            s.set_read_timeout(Some(Duration::from_secs(10))).ok()?;
            s.write_all(req.as_bytes()).ok()?;
            s.read_to_end(&mut raw).ok()?;
        }
    }
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..split]).to_lowercase();
    let mut body = raw[split + 4..].to_vec();
    if head.contains("transfer-encoding: chunked") {
        body = dechunk(&body);
    }
    let v: Value = serde_json::from_slice(&body).ok()?;
    let id = v.get("data")?.get(0)?.get("id")?.as_str()?;
    Some(id.rsplit('/').next().unwrap_or(id).to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoints_and_chunks() {
        assert_eq!(Endpoint::parse("http://127.0.0.1:8080/"), Endpoint::Tcp("127.0.0.1:8080".into()));
        assert_eq!(Endpoint::parse("unix:/run/x.sock"), Endpoint::Unix("/run/x.sock".into()));
        assert_eq!(dechunk(b"4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n"), b"Wikipedia");
    }

    /// A chat bound to the identified process is refused by any other process on the socket, and over TCP.
    #[test]
    fn a_bound_chat_is_answered_only_by_the_identified_process() {
        let d = tempfile::tempdir().unwrap();
        let sock = d.path().join("modelo.sock");
        let l = std::os::unix::net::UnixListener::bind(&sock).unwrap();
        let t = std::thread::spawn(move || {
            for _ in 0..2 {
                if let Ok((mut s, _)) = l.accept() {
                    let mut buf = [0u8; 8192];
                    let _ = s.read(&mut buf);
                    let body = r#"{"choices":[{"message":{"role":"assistant","content":"oi"}}]}"#;
                    let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                }
            }
        });
        let ep = Endpoint::Unix(sock.clone());
        let msgs = [json!({"role": "user", "content": "olá"})];
        // this process is the one listening: answered
        let me = std::process::id() as i32;
        assert_eq!(chat_from(&ep, me, &msgs, &[]).unwrap().message.content, "oi");
        // any other PID: refused before the request is sent
        let err = chat_from(&ep, me + 1, &msgs, &[]).unwrap_err();
        assert!(err.contains("outro processo"), "{err}");
        t.join().unwrap();
        assert!(chat_from(&Endpoint::Tcp("127.0.0.1:9".into()), me, &msgs, &[]).unwrap_err().contains("TCP"));
    }
}
