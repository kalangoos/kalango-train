//! Running, interrupted and dropped traces, and the time ingestion stopped, through the real socket and daemon.
mod common;
use common::*;
use std::time::{Duration, Instant};
use train_core::{SpanState, TraceId};
use train_ingest::alive::last_alive_ns;
use train_ingest::otlp::{kv_bool, kv_int, kv_str};
use train_store::{RunState, TraceDetail};

const SOCK_ENV: &str = "KALANGO_TRAIN_TEST_CHILD_SOCKET";

fn detail(env: &Env, t: u8) -> TraceDetail {
    let id = TraceId::from_slice(&tid(t)).unwrap().to_hex();
    env.read_store().get_trace(&id).unwrap().unwrap()
}
/// What the base says, without looking at the process again.
fn stored(env: &Env, t: u8) -> i64 {
    env.read_store()
        .conn()
        .query_row("SELECT run_state FROM traces WHERE id=?1", [tid(t)], |r| {
            r.get(0)
        })
        .unwrap()
}
fn open_turn(t: u8) -> train_ingest::otlp::ExportTraceServiceRequest {
    let mut root = root_span(t, 1_000);
    root.end_time_unix_nano = 0;
    let mut chat = chat_span(t, 2, 1, 1_100);
    chat.end_time_unix_nano = 0;
    request(res("metadata"), vec![root, chat])
}
fn until(what: &str, f: impl Fn() -> bool) {
    let t = Instant::now();
    while !f() {
        assert!(t.elapsed() < Duration::from_secs(10), "{what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

const CHILDREN: u8 = 100;
/// The children with their text in one request, the root in the next, and the process is gone.
fn ended_turn() -> [train_ingest::otlp::ExportTraceServiceRequest; 2] {
    let say = |t: &str| vec![event("gen_ai.user.message", vec![kv_str("content", t)])];
    let children = (2..CHILDREN + 2).map(|n| {
        let mut c = chat_span(1, n, 1, 1_100);
        c.events = say("texto do filho");
        c
    });
    let mut root = root_span(1, 1_000);
    root.events = say("texto da raiz");
    [request(res("content"), children.collect()), request(res("content"), vec![root])]
}
#[test]
fn child_turn() {
    if let Some(sock) = std::env::var_os(SOCK_ENV) {
        for r in ended_turn() {
            assert_eq!(post_proto(sock.as_ref(), &r), 200);
        }
    }
}

/// The process ends right after sending the root: its turn is whole all the same, however often the receiver looks.
#[test]
fn a_turn_whose_process_ends_right_after_the_root_keeps_everything() {
    let mut lost = 0;
    for n in 0..20 {
        let env = Env::new();
        let mut cfg = env.config();
        if n % 2 == 0 {
            cfg.sweep_every = Duration::from_millis(1);
            cfg.sweep_after = Duration::ZERO;
        }
        let d = train_ingest::start(cfg).unwrap();
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "child_turn"])
            .env(SOCK_ENV, &env.sock)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        assert!(d.wait_idle(Duration::from_secs(20)));
        d.shutdown();
        let t = detail(&env, 1);
        assert_eq!((t.row.state, t.observations.len()), (RunState::Done, usize::from(CHILDREN) + 1));
        lost += usize::from(t.observations.iter().any(|o| o.input.is_none()));
    }
    assert_eq!(lost, 0, "of 20 turns");
}

/// Not a test of its own: the process that [`a_turn_whose_process_dies_is_interrupted`] starts to send and die.
#[test]
fn child_sender() {
    if let Some(sock) = std::env::var_os(SOCK_ENV) {
        assert_eq!(post_proto(sock.as_ref(), &open_turn(1)), 200);
    }
}

#[test]
fn an_open_span_is_running_until_its_end_arrives() {
    let env = Env::new();
    let d = env.start();
    assert_eq!(post_proto(&env.sock, &open_turn(1)), 200);
    assert!(d.wait_idle(Duration::from_secs(5)));
    let t = detail(&env, 1);
    assert_eq!((t.row.state, t.row.incomplete), (RunState::Running, false));
    assert!(t.observations.iter().all(|o| o.state == SpanState::Open));

    // JSON without `endTimeUnixNano` is the same thing
    let json = serde_json::json!({"resourceSpans":[{"scopeSpans":[{"spans":[{
        "traceId":"07000000000000000000000000000009","spanId":"0100000000000009",
        "name":"kalango.turn","startTimeUnixNano":"5"}]}]}]});
    let body = json.to_string();
    let (code, _) = raw_request(
        &env.sock,
        "POST",
        "/v1/traces",
        Some("application/json"),
        body.as_bytes(),
    );
    assert_eq!(code, 200);
    assert!(d.wait_idle(Duration::from_secs(5)));
    assert_eq!(detail(&env, 7).row.state, RunState::Running);

    let end = request(
        res("metadata"),
        vec![chat_span(1, 2, 1, 1_100), root_span(1, 1_000)],
    );
    assert_eq!(post_proto(&env.sock, &end), 200);
    assert!(d.wait_idle(Duration::from_secs(5)));
    let t = detail(&env, 1);
    assert_eq!((t.row.state, t.row.obs_count), (RunState::Done, 2));
    d.shutdown();
}

#[test]
fn a_turn_whose_process_dies_is_interrupted() {
    let env = Env::new();
    let mut cfg = env.config();
    cfg.sweep_every = Duration::from_millis(20);
    cfg.sweep_after = Duration::ZERO;
    let d = train_ingest::start(cfg).unwrap();
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "child_sender"])
        .env(SOCK_ENV, &env.sock)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    // the same turn, of a process that lives: this one
    assert_eq!(post_proto(&env.sock, &open_turn(2)), 200);
    until("the dead one is written down as interrupted", || {
        d.is_idle() && stored(&env, 1) == RunState::Interrupted.code()
    });
    assert_eq!(detail(&env, 1).observations[0].state, SpanState::Interrupted);
    assert_eq!(stored(&env, 2), RunState::Running.code());
    d.shutdown();
}

#[test]
fn a_daemon_that_starts_closes_what_died_while_it_was_off() {
    let env = Env::new();
    let mut cfg = env.config();
    // long enough for the first daemon never to sweep what the child sent
    cfg.sweep_every = Duration::from_secs(3600);
    let d = train_ingest::start(cfg.clone()).unwrap();
    assert_eq!(post_proto(&env.sock, &open_turn(2)), 200);
    assert!(d.wait_idle(Duration::from_secs(5)));
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "child_sender"])
        .env(SOCK_ENV, &env.sock)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    assert!(d.wait_idle(Duration::from_secs(5)));
    d.shutdown();
    assert_eq!(stored(&env, 1), RunState::Running.code());
    assert_eq!(
        detail(&env, 1).row.state,
        RunState::Interrupted,
        "the window is right with the daemon off"
    );
    cfg.sweep_every = Duration::from_millis(20);
    cfg.sweep_after = Duration::ZERO;
    let d = train_ingest::start(cfg).unwrap();
    until("closed at the start", || {
        stored(&env, 1) == RunState::Interrupted.code()
    });
    assert_eq!(stored(&env, 2), RunState::Running.code());
    d.shutdown();
}

#[test]
fn the_last_moment_alive_outlives_the_daemon() {
    let env = Env::new();
    let now = train_core::time::now_ns;
    assert_eq!(last_alive_ns(&env.data, now()), None);
    let before = now();
    let d = env.start();
    until("written while it runs, for a crash", || {
        last_alive_ns(&env.data, now()).is_some_and(|t| t >= before)
    });
    std::thread::sleep(Duration::from_millis(30));
    let stop = now();
    d.shutdown();
    let last = last_alive_ns(&env.data, now()).unwrap();
    assert!(last >= stop, "a clean end writes the very last moment");
}

/// The whole path, as an emitter would do it: the root opens with the request's text and, when it ends, a secret had
/// come into the context.
#[test]
fn a_secret_that_comes_up_before_the_end_takes_the_opening_text_back() {
    const MARK: &str = "zqxabacaxi";
    let text = |role: &str| {
        event(
            &format!("gen_ai.{role}.message"),
            vec![kv_str("content", &format!("texto {MARK}")), kv_str("role", role)],
        )
    };
    let version = |open: bool, secret: bool| {
        let mut r = root_span(1, 1_000);
        r.events = vec![text("user"), text("assistant")];
        r.attributes.push(kv_str("langfuse.trace.name", MARK));
        if open {
            r.end_time_unix_nano = 0;
        }
        if secret {
            r.attributes.push(kv_bool("kalango.secret_in_context", true));
        }
        request(res("content"), vec![r])
    };
    // (versions in the order they arrive, is the text kept?)
    for (steps, kept) in [
        ([version(true, false), version(false, true)], false),
        ([version(false, true), version(true, false)], false),
        ([version(true, false), version(false, false)], true),
    ] {
        let env = Env::new();
        let d = env.start();
        for r in &steps {
            assert_eq!(post_proto(&env.sock, r), 200);
            assert!(d.wait_idle(Duration::from_secs(5)));
        }
        let t = detail(&env, 1);
        let s = env.read_store();
        let f = train_store::TraceFilter {
            text: Some(MARK.into()),
            ..Default::default()
        };
        let found = s.list_traces(&f, 5, None).unwrap().rows.len();
        assert_eq!(t.row.state, RunState::Done);
        let o = &t.observations[0];
        let all = format!("{:?} {:?}", t.trace, o);
        assert_eq!((found == 1, all.contains(MARK)), (kept, kept), "{all}");
        let has = |x: &Option<String>| x.is_some();
        assert_eq!(
            [has(&t.trace.input), has(&t.trace.output), has(&o.input), has(&o.output)],
            [kept; 4]
        );
        d.shutdown();
    }
}

/// The prompt's text goes to the registry scrubbed, and only from a call that ended, in content mode, without a secret.
#[test]
fn the_prompt_registry_is_filled_from_the_calls_that_send_the_text() {
    let call = |trace: u8, version: i64, mode: &str, open: bool, secret: bool| {
        let mut c = chat_span(trace, 2, 1, 1_010);
        c.attributes.push(kv_str("kalango.prompt.name", "Sistema"));
        c.attributes.push(kv_int("kalango.prompt.version", version));
        c.events.push(event("kalango.prompt.body", vec![kv_str("body", "Responda a ana@exemplo.com.")]));
        if open {
            c.end_time_unix_nano = 0;
        }
        if secret {
            c.attributes.push(kv_bool("kalango.secret_in_context", true));
        }
        request(res(mode), vec![root_span(trace, 1_000), c])
    };
    let all = [
        call(1, 1, "content", false, false),
        call(2, 2, "metadata", false, false),
        call(3, 3, "content", true, false),
        call(4, 4, "content", false, true),
        call(5, 1, "content", false, false),
    ];
    for (scrub, want) in [
        (Some((|t| t.replace("ana@exemplo.com", "<EMAIL_1>")) as fn(&str) -> String), vec![1]),
        (None, vec![]),
    ] {
        let env = Env::new();
        let mut cfg = env.config();
        cfg.scrub_prompt = scrub;
        let d = train_ingest::start(cfg).unwrap();
        for r in &all {
            assert_eq!(post_proto(&env.sock, r), 200);
        }
        assert!(d.wait_idle(Duration::from_secs(5)));
        let s = env.read_store();
        let mut st = s.conn().prepare("SELECT version, body, origin FROM prompts").unwrap();
        let got: Vec<(i64, String, String)> = st
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(got.iter().map(|g| g.0).collect::<Vec<_>>(), want);
        for g in got {
            assert_eq!((g.1.as_str(), g.2.as_str()), ("Responda a <EMAIL_1>.", "agent"));
        }
        d.shutdown();
    }
}

/// Through the daemon: a call that ended, with its text and the prompt's, and then a root that says a secret was there.
#[test]
fn a_secret_root_takes_back_the_calls_and_the_prompt_text_before_it() {
    const MARK: &str = "zqxabacaxi";
    let mut c = chat_span(1, 2, 1, 1_010);
    c.attributes.push(kv_str("kalango.prompt.name", "Sistema"));
    c.attributes.push(kv_int("kalango.prompt.version", 1));
    c.events.push(event("kalango.prompt.body", vec![kv_str("body", MARK)]));
    c.events.push(event("gen_ai.user.message", vec![kv_str("content", MARK)]));
    let call = request(res("content"), vec![c]);
    for flag in [
        kv_bool("kalango.secret_in_context", true),
        kv_str("kalango.content.omitted", "secret_in_context"),
    ] {
        for root_first in [false, true] {
            let mut r = root_span(1, 1_000);
            r.attributes.push(flag.clone());
            let mut steps = [call.clone(), request(res("content"), vec![r])];
            if root_first {
                steps.reverse();
            }
            let env = Env::new();
            let mut cfg = env.config();
            cfg.scrub_prompt = Some(str::to_owned);
            let d = train_ingest::start(cfg).unwrap();
            let prompts = || -> i64 {
                let s = env.read_store();
                let n = s.conn().query_row("SELECT COUNT(*) FROM prompts", [], |r| r.get(0));
                n.unwrap()
            };
            for (i, r) in steps.iter().enumerate() {
                assert_eq!(post_proto(&env.sock, r), 200);
                assert!(d.wait_idle(Duration::from_secs(5)));
                assert_eq!(prompts(), i64::from(i == 0 && !root_first));
            }
            let t = detail(&env, 1);
            assert!(!format!("{:?} {:?}", t.trace, t.observations).contains(MARK));
            d.shutdown();
        }
    }
}

/// The scrubber breaks on one prompt text: the writer goes on, the call is there, the text is not, and it is counted.
#[test]
fn a_panic_of_the_scrubber_does_not_stop_the_writer() {
    fn breaks(t: &str) -> String {
        assert!(!t.contains("quebra"), "de propósito");
        t.to_owned()
    }
    let env = Env::new();
    let mut cfg = env.config();
    cfg.scrub_prompt = Some(breaks);
    let d = train_ingest::start(cfg).unwrap();
    for (t, body) in [(1u8, "quebra"), (2, "bom")] {
        let mut c = chat_span(t, 2, 1, 1_010);
        c.attributes.push(kv_str("kalango.prompt.name", "Sistema"));
        c.attributes.push(kv_int("kalango.prompt.version", i64::from(t)));
        c.events.push(event("kalango.prompt.body", vec![kv_str("body", body)]));
        let r = request(res("content"), vec![c, root_span(t, 1_000)]);
        assert_eq!(post_proto(&env.sock, &r), 200);
        assert!(d.wait_idle(Duration::from_secs(5)));
        assert_eq!(detail(&env, t).observations.len(), 2);
    }
    d.shutdown();
    let s = env.read_store();
    assert_eq!(s.prompt_texts(10).unwrap(), [("Sistema".to_owned(), 2, "bom".to_owned())]);
    assert!(s.counters().unwrap().contains(&("scrub_failures".to_owned(), 1)));
}

/// Not a test of its own: the process that [`a_panic_does_not_quote_the_text`] starts.
#[test]
fn child_that_panics() {
    if std::env::var_os("KALANGO_TEST_PANIC").is_some() {
        train_ingest::daemon::panics_without_text();
        let _ = std::panic::catch_unwind(|| panic!("zqxabacaxi"));
    }
}

#[test]
fn a_panic_does_not_quote_the_text() {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "child_that_panics", "--nocapture"])
        .env("KALANGO_TEST_PANIC", "1")
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("falha interna em") && !err.contains("zqxabacaxi"), "{err}");
}
