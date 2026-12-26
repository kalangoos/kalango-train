//! Uma conexão reutilizada por muitas requisições nunca é fechada sem aviso (regressão: o teto antigo de 1000
//! fechava a conexão no meio do uso do emissor).
mod common;
use common::*;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::time::Duration;

#[test]
fn thousands_of_requests_on_one_connection() {
    let env = Env::new();
    let d = env.start();
    let mut s = UnixStream::connect(&env.sock).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut buf = [0u8; 1024];
    for i in 0..3000 {
        s.write_all(b"GET /v1/hello HTTP/1.1\r\nHost: x\r\n\r\n")
            .unwrap_or_else(|e| panic!("escrita {i}: {e}"));
        let n = s
            .read(&mut buf)
            .unwrap_or_else(|e| panic!("leitura {i}: {e}"));
        assert!(buf[..n].starts_with(b"HTTP/1.1 200"), "{i}");
        assert!(
            String::from_utf8_lossy(&buf[..n]).contains("keep-alive"),
            "{i}"
        );
    }
    d.shutdown();
}
