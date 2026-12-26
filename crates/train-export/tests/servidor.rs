//! The server of a candidate ([`LlamaServer`]) with an invented `llama-server`: it ends with whoever started it.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use train_export::serve::LlamaServer;

/// Answers what the app asks to know it is ready, and leaves a child in another session.
const SERVER: &str = r#"#!/usr/bin/python3 -I
import json, os, socketserver, subprocess, sys
from http.server import BaseHTTPRequestHandler
child = subprocess.Popen(["/usr/bin/sleep", "300"], start_new_session=True)
class Handler(BaseHTTPRequestHandler):
    def address_string(self):
        return "soquete"
    def do_GET(self):
        body = json.dumps({"data": [{"id": "inventado"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
at = sys.argv[sys.argv.index("--host") + 1]
server = socketserver.UnixStreamServer(at, Handler)
open(at + ".pids", "w").write(f"{os.getpid()} {child.pid}\n")
server.serve_forever()
"#;

/// Not a test: the app of the next one. Does nothing when run with the others.
#[test]
fn an_app_with_a_server() {
    let Some(dir) = std::env::var_os("KALANGO_TESTE_SERVIDOR").map(PathBuf::from) else { return };
    let at = dir.join("s.sock");
    let server = LlamaServer::start(Path::new("/modelo"), &at, &dir.join("log"), Duration::from_secs(30)).unwrap();
    let pids = std::fs::read_to_string(dir.join("s.sock.pids")).unwrap();
    assert_eq!(pids.split(' ').next().unwrap(), server.pid().to_string());
    std::fs::write(dir.join("pronto"), "").unwrap();
    if std::env::var_os("KALANGO_TESTE_SOLTA").is_some() {
        drop(server);
        assert!(!at.exists());
    } else {
        std::thread::sleep(Duration::from_secs(60));
    }
}

#[test]
fn the_server_ends_with_whoever_started_it() {
    for (case, let_go) in [("solto", true), ("app morto", false)] {
        let d = tempfile::tempdir().unwrap();
        let bin = d.path().join("llama-server");
        std::fs::write(&bin, SERVER).unwrap();
        std::fs::set_permissions(&bin, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
        let mut app = Command::new(std::env::current_exe().unwrap());
        app.args(["--exact", "an_app_with_a_server"]).env("KALANGO_TESTE_SERVIDOR", d.path()).env("KALANGO_TRAIN_LLAMA_SERVER", &bin);
        if let_go {
            app.env("KALANGO_TESTE_SOLTA", "1");
        }
        let mut app = app.stdin(Stdio::null()).spawn().unwrap();
        let t = Instant::now();
        while !d.path().join("pronto").exists() {
            assert!(t.elapsed() < Duration::from_secs(40) && matches!(app.try_wait(), Ok(None)), "{case}: o servidor não começou");
            std::thread::sleep(Duration::from_millis(20));
        }
        if !let_go {
            app.kill().unwrap();
        }
        assert_eq!(app.wait().unwrap().success(), let_go, "{case}");
        for pid in std::fs::read_to_string(d.path().join("s.sock.pids")).unwrap().split_whitespace() {
            let t = Instant::now();
            while Path::new("/proc").join(pid).exists() {
                assert!(t.elapsed() < Duration::from_secs(5), "{case}: o processo {pid} sobreviveu");
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }
}
