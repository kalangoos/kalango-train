//! Medições (rode em release): `cargo test --release -p train-ingest --test perf -- --ignored --nocapture`.
mod common;
use common::*;
use prost::Message;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};
use train_ingest::otlp::*;

/// `turns` turnos de 5 spans (raiz, 2 chamadas de modelo, 2 ferramentas) por requisição.
fn request_of(first_trace: u32, turns: u32) -> ExportTraceServiceRequest {
    let mut spans = Vec::new();
    for t in 0..turns {
        let n = first_trace + t;
        let mut tid = vec![0u8; 16];
        tid[..4].copy_from_slice(&(n + 1).to_be_bytes());
        tid[15] = 9;
        let start = 1_760_000_000_000_000_000u64 + u64::from(n) * 1_000_000;
        let mk = |id: u8, parent: Option<u8>, name: &str, off: u64, attrs: Vec<KeyValue>| Span {
            trace_id: tid.clone(),
            span_id: sid(id),
            parent_span_id: parent.map(sid).unwrap_or_default(),
            name: name.into(),
            kind: 1,
            start_time_unix_nano: start + off,
            end_time_unix_nano: start + off + 500,
            attributes: attrs,
            events: vec![],
            status: None,
        };
        spans.push(mk(
            1,
            None,
            "kalango.turn",
            0,
            vec![
                kv_str("kalango.session.id", "s"),
                kv_str("kalango.agent.id", "agente"),
            ],
        ));
        for g in 0..2u8 {
            spans.push(mk(
                2 + g,
                Some(1),
                "chat lfm3",
                10 + u64::from(g),
                vec![
                    kv_str("gen_ai.operation.name", "chat"),
                    kv_str("gen_ai.request.model", "lfm3-1.7b"),
                    kv_int("gen_ai.usage.input_tokens", 500),
                    kv_int("gen_ai.usage.output_tokens", 60),
                ],
            ));
        }
        for k in 0..2u8 {
            spans.push(mk(
                4 + k,
                Some(1),
                "execute_tool ls",
                100 + u64::from(k),
                vec![
                    kv_str("gen_ai.operation.name", "execute_tool"),
                    kv_str("kalango.tool.name", "ls"),
                    kv_str("kalango.tool.level", "read"),
                    kv_str("kalango.approval", "none"),
                    kv_str("kalango.provenance", "tool_local"),
                ],
            ));
        }
    }
    request(res("metadata"), spans)
}

fn send_all(sock: &std::path::Path, bodies: &[Vec<u8>]) {
    let mut s = UnixStream::connect(sock).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    let mut buf = [0u8; 512];
    for b in bodies {
        let head = format!("POST /v1/traces HTTP/1.1\r\nContent-Type: application/x-protobuf\r\nContent-Length: {}\r\n\r\n", b.len());
        s.write_all(head.as_bytes()).unwrap();
        s.write_all(b).unwrap();
        let n = s.read(&mut buf).unwrap();
        assert!(buf[..n].starts_with(b"HTTP/1.1 200"));
    }
}

fn run(label: &str, turns_per_req: u32, requests: u32, queue_cap: usize) -> f64 {
    let env = Env::new();
    let mut cfg = env.config();
    cfg.server.queue_cap = queue_cap;
    let d = train_ingest::start(cfg).unwrap();
    let bodies: Vec<Vec<u8>> = (0..requests)
        .map(|r| request_of(r * turns_per_req, turns_per_req).encode_to_vec())
        .collect();
    let obs = u64::from(requests) * u64::from(turns_per_req) * 5;
    let t0 = Instant::now();
    send_all(&env.sock, &bodies);
    let sent = t0.elapsed().as_secs_f64();
    assert!(d.wait_idle(Duration::from_secs(300)));
    let total = t0.elapsed().as_secs_f64();
    let dropped = d.shared().queue.dropped();
    let stored = d
        .shared()
        .counters
        .stored_observations
        .load(std::sync::atomic::Ordering::Relaxed);
    println!(
        "INGEST {label}: {obs} observações enviadas em {sent:.2} s, gravadas até {total:.2} s => {:.0} obs/s (enviadas {:.0} obs/s); gravadas={stored} descartadas pela fila={dropped}",
        stored as f64 / total,
        obs as f64 / sent
    );
    d.shutdown();
    stored as f64 / total
}

#[test]
#[ignore]
fn socket_to_store_throughput() {
    // sem perdas: fila grande, mede o ritmo sustentado do conjunto socket -> normalização -> SQLite
    let big = run(
        "lotes de 20 turnos (100 spans), fila grande",
        20,
        1000,
        10_000_000,
    );
    let small = run(
        "1 turno por requisição (5 spans), fila grande",
        1,
        10_000,
        10_000_000,
    );
    // com a fila padrão (8192 spans) e um produtor que não espera: o que não cabe é descartado e contado
    let _ = run("lotes de 20 turnos, fila padrão (8192)", 20, 1000, 8192);
    assert!(big >= 5000.0, "lotes grandes: {big:.0} obs/s");
    assert!(small >= 5000.0, "requisições pequenas: {small:.0} obs/s");
}

#[test]
#[ignore]
fn single_request_latency_seen_by_the_producer() {
    let env = Env::new();
    let d = env.start();
    let body = request_of(0, 1).encode_to_vec();
    let mut s = UnixStream::connect(&env.sock).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut ms = Vec::new();
    let mut buf = [0u8; 512];
    for i in 0..2000u32 {
        let body = if i == 0 {
            body.clone()
        } else {
            request_of(i, 1).encode_to_vec()
        };
        let t = Instant::now();
        let head = format!("POST /v1/traces HTTP/1.1\r\nContent-Type: application/x-protobuf\r\nContent-Length: {}\r\n\r\n", body.len());
        s.write_all(head.as_bytes()).unwrap();
        s.write_all(&body).unwrap();
        let _ = s.read(&mut buf).unwrap();
        ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "LATÊNCIA do POST visto pelo produtor (5 spans, conexão aberta): mediana {:.3} ms  p99 {:.3} ms  máx {:.3} ms",
        ms[ms.len() / 2],
        ms[(ms.len() as f64 * 0.99) as usize],
        ms[ms.len() - 1]
    );
    assert!(d.wait_idle(Duration::from_secs(30)));
    d.shutdown();
}

/// Every turn sends the text of its prompt (content mode): the same text, as the contract asks.
#[test]
#[ignore = "medição; rode em release"]
fn throughput_with_the_prompt_text_in_every_turn() {
    for with in [false, true] {
        let env = Env::new();
        let mut cfg = env.config();
        cfg.server.queue_cap = 2_000_000;
        let body = "Responda em português, com calma. ".repeat(60);
        let bodies: Vec<Vec<u8>> = (0..1000u32)
            .map(|i| {
                let mut r = request_of(i * 20, 20);
                let rs = &mut r.resource_spans[0];
                rs.resource.as_mut().unwrap().attributes = res("content");
                for s in rs.scope_spans[0].spans.iter_mut().filter(|s| s.span_id == sid(2) && with) {
                    s.attributes.push(kv_str("kalango.prompt.name", "base"));
                    s.attributes.push(kv_int("kalango.prompt.version", 1));
                    s.events.push(event("kalango.prompt.body", vec![kv_str("body", &body)]));
                }
                r.encode_to_vec()
            })
            .collect();
        let d = train_ingest::start(cfg).unwrap();
        let t = Instant::now();
        send_all(&env.sock, &bodies);
        assert!(d.wait_idle(Duration::from_secs(300)));
        println!("PROMPT em cada turno={with}: {:.0} obs/s", 100_000.0 / t.elapsed().as_secs_f64());
        d.shutdown();
    }
}

/// What the retention deletes (zeroing the pages), and, in the same base, the ingestion before it.
#[test]
#[ignore = "medição; rode em release"]
fn retention_deletes_this_many_per_second() {
    let env = Env::new();
    let mut cfg = env.config();
    cfg.server.queue_cap = 2_000_000;
    let bodies: Vec<Vec<u8>> = (0..1000u32).map(|i| request_of(i * 20, 20).encode_to_vec()).collect();
    let d = train_ingest::start(cfg).unwrap();
    send_all(&env.sock, &bodies);
    assert!(d.wait_idle(Duration::from_secs(300)));
    d.shutdown();
    let mut s = train_store::Store::open(&env.data).unwrap();
    let policy = train_store::RetentionPolicy { max_age_days: 1, max_bytes: None };
    let t = Instant::now();
    let r = s.run_retention(&policy, train_core::time::now_ns()).unwrap();
    let left: i64 = s.conn().query_row("SELECT COUNT(*) FROM observations", [], |r| r.get(0)).unwrap();
    assert_eq!(left, 0, "{r:?}");
    println!("RETENCAO 100000 observações: {:.0} obs/s", 100_000.0 / t.elapsed().as_secs_f64());
}

/// What hiding, bringing back and erasing cut turns costs, a batch of the sweep at a time: the ingestion waits for each one.
#[test]
#[ignore = "medição; rode em release"]
fn hiding_and_erasing_cut_turns() {
    use train_store::live::{GRACE_NS, SWEEP_BATCH};
    let d = tempfile::tempdir().unwrap();
    let mut s = train_store::Store::open(&d.path().join("d")).unwrap();
    const TURNS: u32 = 20_000;
    for i in 0..TURNS / 20 {
        let mut r = request_of(i * 20, 20);
        let rs = &mut r.resource_spans[0];
        rs.resource.as_mut().unwrap().attributes = res("content");
        rs.scope_spans[0].spans.retain(|s| !s.parent_span_id.is_empty());
        for s in &mut rs.scope_spans[0].spans {
            s.events = vec![event("gen_ai.user.message", vec![kv_str("content", &"palavras ".repeat(100))])];
        }
        let n = train_ingest::normalize(&r, &train_ingest::NormConfig::default());
        s.ingest(&n.items, &[]).unwrap();
    }
    s.advance_run_clock(Duration::from_secs(2 * 3600));
    let over = s.find_over().unwrap();
    assert_eq!(over.len(), TURNS as usize);
    let mut took: Vec<f64> = Vec::new();
    for b in over.chunks(SWEEP_BATCH) {
        let t = Instant::now();
        s.close_over(b).unwrap();
        took.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let show = |what: &str, v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        println!("{what} {SWEEP_BATCH} turnos de 4 spans: mediana {:.0} ms, pior {:.0} ms", v[v.len() / 2], v[v.len() - 1]);
        v.clear();
    };
    show("ESCONDER", &mut took);
    s.advance_run_clock(Duration::from_nanos(GRACE_NS as u64));
    loop {
        let t = Instant::now();
        if s.erase_held().unwrap() == 0 {
            break;
        }
        took.push(t.elapsed().as_secs_f64() * 1e3);
    }
    show("APAGAR", &mut took);
}
