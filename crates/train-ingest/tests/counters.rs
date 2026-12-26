//! D1 (E2E-1): nenhum incremento de contador pode se perder entre o instantâneo e a gravação, nem no desligamento.
mod common;
use common::*;
use prost::Message;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::time::Duration;

fn one_span_request(n: u32) -> Vec<u8> {
    let mut tid = vec![0u8; 16];
    tid[..4].copy_from_slice(&(n + 1).to_be_bytes());
    tid[15] = 9;
    let mut s = span(
        1,
        1,
        None,
        "kalango.turn",
        1000 + u64::from(n),
        2000 + u64::from(n),
        vec![],
    );
    s.trace_id = tid;
    request(res("metadata"), vec![s]).encode_to_vec()
}

#[test]
fn every_answered_post_is_counted_even_with_constant_flushing_and_a_clean_shutdown() {
    const THREADS: u32 = 4;
    const PER_THREAD: u32 = 500;
    let env = Env::new();
    let mut cfg = env.config();
    // grava os contadores o tempo todo: maximiza a janela em que o defeito perdia incrementos
    cfg.counters_flush_every = Duration::from_millis(1);
    let d = train_ingest::start(cfg).unwrap();
    let sock = env.sock.clone();
    let handles: Vec<_> = (0..THREADS)
        .map(|t| {
            let sock = sock.clone();
            std::thread::spawn(move || {
                let mut s = UnixStream::connect(&sock).unwrap();
                s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
                let mut buf = [0u8; 512];
                let mut ok = 0u32;
                for i in 0..PER_THREAD {
                    let body = one_span_request(t * PER_THREAD + i);
                    let head = format!(
                        "POST /v1/traces HTTP/1.1\r\nContent-Type: application/x-protobuf\r\nContent-Length: {}\r\n\r\n",
                        body.len()
                    );
                    s.write_all(head.as_bytes()).unwrap();
                    s.write_all(&body).unwrap();
                    let n = s.read(&mut buf).unwrap();
                    if buf[..n].starts_with(b"HTTP/1.1 200") {
                        ok += 1;
                    }
                }
                ok
            })
        })
        .collect();
    let answered: u32 = handles.into_iter().map(|h| h.join().unwrap()).sum();
    assert_eq!(answered, THREADS * PER_THREAD);
    // desliga em seguida, sem esperar a fila esvaziar: o desligamento limpo grava o que restou e fecha as contas
    d.shutdown();
    let s = env.read_store();
    let n = i64::from(answered);
    assert_eq!(
        s.counter("received_requests").unwrap(),
        n,
        "received_requests"
    );
    assert_eq!(s.counter("received_spans").unwrap(), n, "received_spans");
    assert_eq!(s.counter("accepted_spans").unwrap(), n, "accepted_spans");
    assert_eq!(
        s.counter("stored_observations").unwrap(),
        n,
        "stored_observations"
    );
    assert_eq!(s.totals().unwrap().observations, n, "observações gravadas");
}

#[test]
fn counters_survive_repeated_flushes_without_double_counting() {
    let env = Env::new();
    let mut cfg = env.config();
    cfg.counters_flush_every = Duration::from_millis(1);
    let d = train_ingest::start(cfg).unwrap();
    for i in 0..200 {
        assert_eq!(post_proto_bytes(&env.sock, &one_span_request(i)), 200);
        if i % 50 == 0 {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    // (30 s, not 10: with the whole workspace testing in parallel on a disk under heavy I/O, 200 fsyncs of the
    // counters took longer than 10 s on 2026-12-18; this checks counting, not speed)
    assert!(d.wait_idle(Duration::from_secs(30)));
    std::thread::sleep(Duration::from_millis(50)); // vários ciclos de gravação sem novidade
    d.shutdown();
    let s = env.read_store();
    assert_eq!(s.counter("received_requests").unwrap(), 200);
    assert_eq!(s.counter("accepted_spans").unwrap(), 200);
    assert_eq!(s.counter("stored_observations").unwrap(), 200);
}

fn post_proto_bytes(sock: &std::path::Path, body: &[u8]) -> u16 {
    raw_request(
        sock,
        "POST",
        "/v1/traces",
        Some("application/x-protobuf"),
        body,
    )
    .0
}
