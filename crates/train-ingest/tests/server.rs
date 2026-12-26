mod common;
use common::*;
use prost::Message;
use std::io::{Read, Write};
use std::os::unix::fs::MetadataExt;
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};
use train_store::TraceFilter;

fn count(env: &Env) -> i64 {
    env.read_store().totals().unwrap().traces
}

#[test]
fn protobuf_and_json_end_to_end_with_private_modes() {
    let env = Env::new();
    let d = env.start();
    assert_eq!(std::fs::metadata(&env.sock).unwrap().mode() & 0o777, 0o600);
    assert_eq!(
        std::fs::metadata(env.sock.parent().unwrap())
            .unwrap()
            .mode()
            & 0o777,
        0o700
    );
    assert_eq!(std::fs::metadata(&env.data).unwrap().mode() & 0o777, 0o700);

    let (code, body) = raw_request(&env.sock, "GET", "/v1/hello", None, b"");
    assert_eq!(code, 200);
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        (
            v["schema_version"].as_i64(),
            v["paused"].as_bool(),
            v["max_body_bytes"].as_i64()
        ),
        (Some(1), Some(false), Some(4194304))
    );

    assert_eq!(post_proto(&env.sock, &turn(1, 1_000_000_000)), 200);
    let json = serde_json::json!({"resourceSpans":[{"resource":{"attributes":[
        {"key":"kalango.schema_version","value":{"intValue":1}}]},
        "scopeSpans":[{"spans":[{"traceId":"02000000000000000000000000000009","spanId":"0200000000000009",
        "name":"kalango.turn","startTimeUnixNano":"5","endTimeUnixNano":"9",
        "attributes":[{"key":"kalango.session.id","value":{"stringValue":"j"}}]}]}]}]});
    let (code, body) = raw_request(
        &env.sock,
        "POST",
        "/v1/traces",
        Some("application/json; charset=utf-8"),
        json.to_string().as_bytes(),
    );
    assert_eq!(
        (code, body.as_slice()),
        (200, &br#"{"partialSuccess":{}}"#[..])
    );
    assert!(d.wait_idle(Duration::from_secs(5)));
    let s = env.read_store();
    let rows = s
        .list_traces(&TraceFilter::default(), 10, None)
        .unwrap()
        .rows;
    assert_eq!(rows.len(), 2);
    let t1 = rows.iter().find(|r| r.start_ns == 1_000_000_000).unwrap();
    assert_eq!((t1.obs_count, t1.tok_in, t1.tok_out), (3, 100, 20));
    assert_eq!(t1.session_id.as_deref(), Some("s-1"));
    assert!(
        s.list_traces(
            &TraceFilter {
                tool: Some("ls".into()),
                ..Default::default()
            },
            10,
            None
        )
        .unwrap()
        .rows
        .len()
            == 1
    );
    d.shutdown();
    assert!(!env.sock.exists(), "o socket some ao encerrar");
    // contadores persistidos
    let s = env.read_store();
    assert_eq!(s.counter("received_requests").unwrap(), 2);
    assert_eq!(s.counter("accepted_spans").unwrap(), 4);
    assert_eq!(s.counter("stored_observations").unwrap(), 4);
}

#[test]
fn keep_alive_serves_many_requests_on_one_connection() {
    let env = Env::new();
    let d = env.start();
    let mut s = UnixStream::connect(&env.sock).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    for i in 0..20u8 {
        let body = turn(i + 1, 1000 + u64::from(i)).encode_to_vec();
        let head = format!("POST /v1/traces HTTP/1.1\r\nContent-Type: application/x-protobuf\r\nContent-Length: {}\r\n\r\n", body.len());
        s.write_all(head.as_bytes()).unwrap();
        s.write_all(&body).unwrap();
        let mut buf = [0u8; 4096];
        let n = s.read(&mut buf).unwrap();
        assert!(buf[..n].starts_with(b"HTTP/1.1 200"), "{i}");
    }
    assert!(d.wait_idle(Duration::from_secs(5)));
    assert_eq!(count(&env), 20);
    d.shutdown();
}

#[test]
fn pause_flag_drops_and_counts_never_stores() {
    let env = Env::new();
    let d = env.start();
    train_ingest::pause::set_paused(&env.data, true).unwrap();
    assert_eq!(post_proto(&env.sock, &turn(1, 100)), 200);
    assert_eq!(post_proto(&env.sock, &turn(2, 200)), 200);
    assert!(d.wait_idle(Duration::from_secs(5)));
    assert_eq!(count(&env), 0);
    assert_eq!(
        d.shared()
            .counters
            .paused_dropped
            .load(std::sync::atomic::Ordering::Relaxed),
        6
    );
    let (_, body) = raw_request(&env.sock, "GET", "/v1/hello", None, b"");
    assert!(String::from_utf8(body).unwrap().contains("\"paused\":true"));
    train_ingest::pause::set_paused(&env.data, false).unwrap();
    assert_eq!(post_proto(&env.sock, &turn(3, 300)), 200);
    assert!(d.wait_idle(Duration::from_secs(5)));
    assert_eq!(count(&env), 1);
    d.shutdown();
    assert_eq!(env.read_store().counter("paused_dropped").unwrap(), 6);
}

#[test]
fn producer_never_blocks_when_the_writer_is_stuck() {
    let env = Env::new();
    let mut cfg = env.config();
    cfg.server.queue_cap = 30;
    let d = train_ingest::start(cfg).unwrap();
    // outro processo segura o bloqueio de escrita do banco: o gravador fica preso
    let blocker = rusqlite::Connection::open(env.data.join("train.db")).unwrap();
    blocker.execute_batch("BEGIN IMMEDIATE").unwrap();
    // espera o gravador começar a ficar preso
    assert_eq!(post_proto(&env.sock, &turn(1, 1)), 200);
    std::thread::sleep(Duration::from_millis(400));
    let t = Instant::now();
    let mut worst = Duration::ZERO;
    for i in 0..200u32 {
        let t0 = Instant::now();
        assert_eq!(
            post_proto(&env.sock, &turn((i % 200) as u8 + 1, 10 + u64::from(i))),
            200
        );
        worst = worst.max(t0.elapsed());
    }
    let total = t.elapsed();
    assert!(
        worst < Duration::from_millis(250),
        "um envio demorou {worst:?}"
    );
    assert!(total < Duration::from_secs(4), "{total:?}");
    assert!(
        d.shared().queue.dropped() > 0,
        "a fila cheia descarta os mais antigos"
    );
    assert!(d.shared().queue.weight() <= 30);
    blocker.execute_batch("ROLLBACK").unwrap();
    assert!(d.wait_idle(Duration::from_secs(30)));
    d.shutdown();
    let s = env.read_store();
    let dropped = s.counter("dropped").unwrap();
    assert!(dropped > 0);
    // each request is a whole turn of 3 spans: the traces are counted too, each once, and in today's count
    let traces = s.counter("dropped_traces").unwrap();
    assert_eq!(traces * 3, dropped);
    let today = train_store::day::local_date(train_core::time::now_ns());
    assert_eq!(s.daily_counter(today, "dropped_traces").unwrap(), traces);
    assert_eq!(s.daily_counter(today, "dropped").unwrap(), dropped);
}

#[test]
fn limits_and_malformed_http_are_refused_not_crashed() {
    let env = Env::new();
    let mut cfg = env.config();
    cfg.server.read_timeout = Duration::from_millis(300);
    let d = train_ingest::start(cfg).unwrap();
    let post =
        |ct: Option<&str>, body: &[u8]| raw_request(&env.sock, "POST", "/v1/traces", ct, body).0;
    // corpo acima do teto: 413 sem ler o corpo
    {
        let mut s = UnixStream::connect(&env.sock).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(b"POST /v1/traces HTTP/1.1\r\nContent-Type: application/x-protobuf\r\nContent-Length: 4194305\r\n\r\n").unwrap();
        assert_eq!(read_response(&mut s).0, 413);
    }
    assert_eq!(post(Some("text/plain"), b"x"), 415);
    assert_eq!(post(None, b"x"), 415);
    assert_eq!(
        post(Some("application/x-protobuf"), b"\xff\xff\xff garbage"),
        400
    );
    assert_eq!(post(Some("application/json"), b"{nope"), 400);
    assert_eq!(post(Some("application/json"), b"[1,2]"), 400);
    assert_eq!(
        raw_request(&env.sock, "GET", "/v1/traces", None, b"").0,
        405
    );
    assert_eq!(raw_request(&env.sock, "POST", "/outro", None, b"").0, 404);
    // chunked não é aceito
    for raw in [
        &b"POST /v1/traces HTTP/1.1\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"[..],
        b"POST /v1/traces HTTP/1.1\r\nContent-Type: application/json\r\n\r\n",
        b"POST /v1/traces HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: 3\r\nContent-Length: 4\r\n\r\nabcd",
        b"POST /v1/traces HTTP/1.1\r\nContent-Length: abc\r\n\r\n",
        b"\x00\x01\x02 garbage\r\n\r\n",
        b"GET\r\n\r\n",
        b"POST /v1/traces HTTP/2\r\n\r\n",
        b"POST /v1/traces HTTP/1.1\r\nsem dois pontos\r\n\r\n",
    ] {
        let mut s = UnixStream::connect(&env.sock).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(raw).unwrap();
        let (code, _) = read_response(&mut s);
        assert!(matches!(code, 400 | 411 | 501), "{:?} -> {code}", String::from_utf8_lossy(raw));
    }
    // cabeçalhos enormes
    {
        let mut s = UnixStream::connect(&env.sock).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut h = b"GET /v1/hello HTTP/1.1\r\nX: ".to_vec();
        h.extend(std::iter::repeat_n(b'a', 40_000));
        let _ = s.write_all(&h);
        assert_eq!(read_response(&mut s).0, 431);
    }
    // conexão que goteja devagar é cortada pelo prazo de leitura
    {
        let mut s = UnixStream::connect(&env.sock).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(b"POST /v1/traces HTT").unwrap();
        let t = Instant::now();
        let mut buf = [0u8; 16];
        assert_eq!(s.read(&mut buf).unwrap_or(0), 0);
        assert!(t.elapsed() < Duration::from_secs(3));
    }
    // o daemon segue vivo e útil
    assert_eq!(post_proto(&env.sock, &turn(1, 1)), 200);
    assert!(d.wait_idle(Duration::from_secs(5)));
    assert_eq!(count(&env), 1);
    d.shutdown();
}

#[test]
fn connection_cap_answers_503() {
    let env = Env::new();
    let mut cfg = env.config();
    cfg.server.max_conns = 2;
    cfg.server.read_timeout = Duration::from_secs(10);
    let d = train_ingest::start(cfg).unwrap();
    let _a = UnixStream::connect(&env.sock).unwrap();
    let _b = UnixStream::connect(&env.sock).unwrap();
    std::thread::sleep(Duration::from_millis(300));
    let (code, _) = raw_request(&env.sock, "GET", "/v1/hello", None, b"");
    assert_eq!(code, 503);
    assert!(
        d.shared()
            .counters
            .refused_conn_cap
            .load(std::sync::atomic::Ordering::Relaxed)
            >= 1
    );
    drop((_a, _b));
    std::thread::sleep(Duration::from_millis(300));
    // o limite não é permanente
    assert_eq!(raw_request(&env.sock, "GET", "/v1/hello", None, b"").0, 200);
    d.shutdown();
}

#[test]
fn other_uid_is_dropped_without_a_response() {
    // Sem root não dá para conectar de outro uid; ajusta o uid permitido para provar que a conferência corta.
    let env = Env::new();
    let mut cfg = env.config();
    cfg.server.allowed_uid = cfg.server.allowed_uid.wrapping_add(1);
    let d = train_ingest::start(cfg).unwrap();
    let mut s = UnixStream::connect(&env.sock).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let _ = s.write_all(b"GET /v1/hello HTTP/1.1\r\n\r\n");
    let mut buf = Vec::new();
    let _ = s.read_to_end(&mut buf);
    assert!(
        buf.is_empty(),
        "não deve haver resposta: {:?}",
        String::from_utf8_lossy(&buf)
    );
    assert!(
        d.shared()
            .counters
            .refused_uid
            .load(std::sync::atomic::Ordering::Relaxed)
            >= 1
    );
    d.shutdown();
}

#[test]
fn socket_lifecycle_stale_live_and_foreign_files() {
    let env = Env::new();
    // arquivo comum no lugar do socket: recusa
    std::fs::create_dir_all(env.sock.parent().unwrap()).unwrap();
    std::fs::write(&env.sock, "x").unwrap();
    assert!(train_ingest::start(env.config()).is_err());
    std::fs::remove_file(&env.sock).unwrap();
    // socket velho sem dono: reaproveitado
    {
        let l = std::os::unix::net::UnixListener::bind(&env.sock).unwrap();
        drop(l);
        assert!(env.sock.exists());
    }
    let d = env.start();
    // segundo daemon no mesmo socket vivo: recusa
    assert!(train_ingest::start(env.config()).is_err());
    assert_eq!(raw_request(&env.sock, "GET", "/v1/hello", None, b"").0, 200);
    d.shutdown();
}

#[test]
fn hostile_valid_looking_bodies_do_not_break_the_daemon() {
    let env = Env::new();
    let d = env.start();
    let mut seed = 0xdead_beef_u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let good = turn(1, 1000).encode_to_vec();
    for i in 0..300 {
        let mut b = good.clone();
        match i % 3 {
            0 => {
                for _ in 0..(1 + next() % 6) {
                    let p = (next() as usize) % b.len();
                    b[p] = next() as u8;
                }
            }
            1 => b.truncate((next() as usize) % b.len()),
            _ => b = (0..(next() % 512)).map(|_| next() as u8).collect(),
        }
        let ct = if i % 2 == 0 {
            "application/x-protobuf"
        } else {
            "application/json"
        };
        let (code, _) = raw_request(&env.sock, "POST", "/v1/traces", Some(ct), &b);
        assert!(code == 200 || code == 400, "{code}");
    }
    // profundidade absurda
    let deep_json = format!("{}{}", "[".repeat(100_000), "]".repeat(100_000));
    assert_eq!(
        raw_request(
            &env.sock,
            "POST",
            "/v1/traces",
            Some("application/json"),
            deep_json.as_bytes()
        )
        .0,
        400
    );
    let deep_obj = format!("{}1{}", "{\"a\":".repeat(50_000), "}".repeat(50_000));
    assert_eq!(
        raw_request(
            &env.sock,
            "POST",
            "/v1/traces",
            Some("application/json"),
            deep_obj.as_bytes()
        )
        .0,
        400
    );
    // ainda funciona
    assert_eq!(post_proto(&env.sock, &turn(9, 5)), 200);
    assert!(d.wait_idle(Duration::from_secs(5)));
    assert!(count(&env) >= 1);
    d.shutdown();
}
