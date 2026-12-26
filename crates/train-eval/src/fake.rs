//! Test doubles for a local model server: the test process itself listens on the socket (so it is the peer the
//! kernel reports) and maps a GGUF file (so it is the process [`crate::served`] identifies). Nothing here is a
//! model: these tests check who answers and which bytes are served, not what a model says.

use std::fs::File;
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value, json};

/// The tests that map a GGUF into this process run one at a time: the process must map exactly one.
pub(crate) static ONE_MAPPING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A file mapped into this process, as llama.cpp maps its model; unmapped when dropped.
pub(crate) struct Mapped {
    p: *mut libc::c_void,
    len: usize,
}

impl Mapped {
    pub(crate) fn new(path: &Path) -> Mapped {
        let f = File::open(path).unwrap();
        let len = f.metadata().unwrap().len() as usize;
        // SAFETY: maps `len` bytes of a file opened here, read-only and private; unmapped in Drop.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_PRIVATE, f.as_raw_fd(), 0) };
        assert_ne!(p, libc::MAP_FAILED);
        Mapped { p, len }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: `p`/`len` are exactly the mapping made in `new`, unmapped once.
        unsafe { libc::munmap(self.p, self.len) };
    }
}

/// A one-request server in this process: the peer of the socket is this test process.
pub(crate) fn serve_once(sock: &Path, reply: &'static str) -> std::thread::JoinHandle<()> {
    let _ = std::fs::remove_file(sock);
    let l = UnixListener::bind(sock).unwrap();
    std::thread::spawn(move || {
        if let Ok((mut s, _)) = l.accept() {
            let mut buf = [0u8; 1024];
            let _ = s.read(&mut buf);
            let _ = s.write_all(reply.as_bytes());
        }
    })
}

/// The request line and headers, with the whole body read (so the client never writes into a closed socket).
fn read_request(s: &mut UnixStream) -> String {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        if let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..end]).into_owned();
            let len = head
                .to_ascii_lowercase()
                .lines()
                .find_map(|l| l.strip_prefix("content-length:").and_then(|v| v.trim().parse::<usize>().ok()))
                .unwrap_or(0);
            while buf.len() < end + 4 + len {
                match s.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            }
            return head;
        }
        match s.read(&mut chunk) {
            Ok(0) | Err(_) => return String::from_utf8_lossy(&buf).into_owned(),
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
        }
    }
}

/// A server on `sock` answering every request until dropped: `GET /lora-adapters` with an empty list,
/// `GET /v1/models` with `fake.gguf`, and every chat with `reply` (an assistant message). `on_chat` runs before each
/// chat answer with its number (from 1), for tests that change something while the rounds run.
pub(crate) struct FakeModel {
    stop: Arc<AtomicBool>,
    sock: PathBuf,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl FakeModel {
    pub(crate) fn serve(sock: &Path, reply: Value, on_chat: impl Fn(usize) + Send + 'static) -> FakeModel {
        let _ = std::fs::remove_file(sock);
        let l = UnixListener::bind(sock).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let halt = Arc::clone(&stop);
        let thread = std::thread::spawn(move || {
            let mut chats = 0;
            for s in l.incoming() {
                if halt.load(Ordering::SeqCst) {
                    break;
                }
                let Ok(mut s) = s else { continue };
                let head = read_request(&mut s);
                let body = if head.starts_with("GET /lora-adapters") {
                    "[]".to_string()
                } else if head.starts_with("GET /v1/models") {
                    json!({"data": [{"id": "fake.gguf"}]}).to_string()
                } else {
                    chats += 1;
                    on_chat(chats);
                    json!({"choices": [{"message": reply}]}).to_string()
                };
                let _ = write!(
                    s,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        FakeModel { stop, sock: sock.to_path_buf(), thread: Some(thread) }
    }
}

impl Drop for FakeModel {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // wakes the blocked accept so the thread sees the flag
        let _ = UnixStream::connect(&self.sock);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
