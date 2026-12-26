//! A trace that is still running: how it is stored, read, closed and interrupted; and the counters of each local day.
use train_core::privacy::*;
use train_core::*;
use train_store::interop::{ExportOptions, Format, ImportOptions, ImportTrust};
use std::time::Duration;
use train_store::live::{GRACE_NS, MAX_OPEN_TRACES, SILENCE_ALIVE_NS, SILENCE_ROOT_ENDED_NS, SILENCE_UNKNOWN_NS};
use train_store::*;

const T0: i64 = 1_000_000_000;

fn tid(n: u8) -> TraceId {
    let mut b = [0u8; 16];
    b[0] = n;
    b[15] = 1;
    TraceId::from_slice(&b).unwrap()
}
fn sid(n: u8) -> SpanId {
    let mut b = [0u8; 8];
    b[0] = n;
    b[7] = 1;
    SpanId::from_slice(&b).unwrap()
}

/// `end` = `None`: the span started and did not end.
fn span(t: u8, n: u8, end: Option<i64>) -> IngestObs {
    let kind = if n == 1 {
        ObsKind::Agent
    } else {
        ObsKind::Generation
    };
    let mut o = Observation::new(tid(t), sid(n), kind, format!("s{n}"));
    o.start_ns = T0 + i64::from(n);
    o.end_ns = end.unwrap_or(o.start_ns);
    if end.is_none() {
        o.state = SpanState::Open;
    }
    if n > 1 {
        o.parent_id = Some(sid(1));
    }
    IngestObs {
        obs: o,
        root: (n == 1).then(|| TraceFields {
            name: format!("turn {}", if end.is_some() { "ended" } else { "open" }),
            ..Default::default()
        }),
    }
}

fn open() -> (tempfile::TempDir, Store) {
    let d = tempfile::tempdir().unwrap();
    let s = Store::open(&d.path().join("d")).unwrap();
    (d, s)
}
fn me() -> Option<Emitter> {
    Emitter::of_pid(std::process::id())
}
/// A process that does not exist any more.
fn dead() -> Option<Emitter> {
    let mut c = std::process::Command::new("true").spawn().unwrap();
    let e = Emitter::of_pid(c.id());
    c.wait().unwrap();
    e
}
fn send(s: &mut Store, items: &[IngestObs], who: Option<Emitter>) {
    s.ingest_from(items, &[], &[(items.len(), who)]).unwrap();
}
/// The receiver runs for this long.
fn pass(s: &mut Store, ns: i64) {
    s.advance_run_clock(Duration::from_nanos(ns as u64));
}
/// The grace of everything that was cut until now ends.
fn after_grace(s: &mut Store) {
    pass(s, GRACE_NS + 1);
    s.erase_held().unwrap();
}
fn detail(s: &Store, t: u8) -> TraceDetail {
    s.get_trace(&tid(t).to_hex()).unwrap().unwrap()
}
fn state(s: &Store, t: u8) -> RunState {
    detail(s, t).row.state
}
fn span_state(s: &Store, t: u8, n: u8) -> SpanState {
    let d = detail(s, t);
    d.observations.iter().find(|o| o.id == sid(n)).unwrap().state
}
fn stored_state(s: &Store, t: u8) -> i64 {
    s.conn()
        .query_row(
            "SELECT run_state FROM traces WHERE id=?1",
            [&tid(t).as_bytes()[..]],
            |r| r.get(0),
        )
        .unwrap()
}
fn open_rows(s: &Store) -> i64 {
    s.conn()
        .query_row("SELECT COUNT(*) FROM open_traces", [], |r| r.get(0))
        .unwrap()
}
fn listed(s: &Store, st: RunState) -> Vec<TraceId> {
    let f = TraceFilter {
        state: Some(st),
        ..Default::default()
    };
    let page = s.list_traces(&f, 50, None).unwrap();
    page.rows.iter().map(|r| r.id).collect()
}

#[test]
fn a_turn_goes_from_running_to_done_as_its_spans_end() {
    let (_d, mut s) = open();
    send(&mut s, &[span(1, 1, None), span(1, 2, None)], me());
    assert_eq!(state(&s, 1), RunState::Running);
    assert_eq!(span_state(&s, 1, 2), SpanState::Open);
    assert_eq!(listed(&s, RunState::Running), vec![tid(1)]);

    send(&mut s, &[span(1, 2, Some(T0 + 500))], me());
    assert_eq!(span_state(&s, 1, 2), SpanState::Ended);
    assert_eq!(state(&s, 1), RunState::Running, "the root is still open");

    send(&mut s, &[span(1, 1, Some(T0 + 900))], me());
    let d = detail(&s, 1);
    assert_eq!(d.row.state, RunState::Done);
    assert_eq!((d.row.end_ns, d.row.obs_count), (T0 + 900, 2));
    assert_eq!(d.trace.name, "turn ended");
    assert_eq!(open_rows(&s), 0, "a finished trace keeps no process");
    assert!(listed(&s, RunState::Running).is_empty());
    assert_eq!(listed(&s, RunState::Done), vec![tid(1)]);
}

#[test]
fn a_late_start_does_not_reopen_a_span_that_ended() {
    let (_d, mut s) = open();
    send(&mut s, &[span(1, 1, Some(T0 + 900))], me());
    send(&mut s, &[span(1, 1, None)], me());
    let d = detail(&s, 1);
    assert_eq!(d.row.state, RunState::Done);
    assert_eq!(d.trace.name, "turn ended", "nor brings its older fields back");
    assert_eq!(d.observations[0].end_ns, T0 + 900);
}

#[test]
fn children_without_their_root_are_running_while_the_process_lives() {
    // what the agent sends today: each child when it ends, the root last
    let (_d, mut s) = open();
    send(&mut s, &[span(1, 2, Some(T0 + 500))], me());
    assert_eq!(state(&s, 1), RunState::Running);
    assert_eq!(s.sweep_open().unwrap(), 0);
    send(&mut s, &[span(1, 1, Some(T0 + 900))], me());
    assert_eq!(state(&s, 1), RunState::Done);

    // all in one batch: never running
    send(&mut s, &[span(2, 2, Some(T0 + 500)), span(2, 1, Some(T0 + 900))], me());
    assert_eq!((state(&s, 2), open_rows(&s)), (RunState::Done, 0));
}

#[test]
fn a_trace_whose_process_died_is_interrupted_before_and_after_the_sweep() {
    let (_d, mut s) = open();
    let gone = dead();
    send(&mut s, &[span(1, 1, None), span(1, 2, None)], gone);
    send(&mut s, &[span(2, 1, None)], gone);
    send(&mut s, &[span(3, 1, None)], me());
    // the daemon is off and nothing was swept: the reader sees it all the same
    assert_eq!(stored_state(&s, 1), RunState::Running.code());
    for t in [1, 2] {
        assert_eq!(state(&s, t), RunState::Interrupted);
    }
    assert_eq!(span_state(&s, 1, 2), SpanState::Interrupted);
    assert_eq!(listed(&s, RunState::Running), vec![tid(3)]);

    assert_eq!(s.sweep_open().unwrap(), 2);
    for t in [1, 2] {
        assert_eq!(stored_state(&s, t), RunState::Interrupted.code());
        assert_eq!(state(&s, t), RunState::Interrupted);
    }
    assert_eq!(span_state(&s, 1, 2), SpanState::Interrupted);
    assert_eq!(listed(&s, RunState::Interrupted).len(), 2);
    assert_eq!((state(&s, 3), open_rows(&s)), (RunState::Running, 1));
    assert_eq!(s.sweep_open().unwrap(), 0);

    // what was still in the queue when it died is the truth: the end closes it
    send(&mut s, &[span(1, 2, Some(T0 + 50)), span(1, 1, Some(T0 + 60))], gone);
    assert_eq!(state(&s, 1), RunState::Done);
    assert_eq!(span_state(&s, 1, 2), SpanState::Ended);
}

#[test]
fn an_interrupted_root_is_not_done_when_another_child_arrives() {
    let (_d, mut s) = open();
    let gone = dead();
    send(&mut s, &[span(1, 1, None)], gone);
    s.sweep_open().unwrap();
    send(&mut s, &[span(1, 2, Some(T0 + 50))], gone);
    assert_eq!(state(&s, 1), RunState::Interrupted);
    assert_eq!(stored_state(&s, 1), RunState::Interrupted.code());
}

#[test]
fn silence_closes_what_no_process_can_tell() {
    let (_d, mut s) = open();
    s.ingest(&[span(1, 1, None)], &[]).unwrap(); // unknown process
    send(&mut s, &[span(2, 1, None)], me());
    send(&mut s, &[span(3, 1, Some(T0 + 9)), span(3, 2, None)], me());
    assert_eq!(state(&s, 1), RunState::Running);
    assert_eq!(state(&s, 3), RunState::Running, "a child did not end");
    let minute = 60 * time::NS_PER_SEC;

    // the root ended and the child never did: the turn is done, the child was cut
    pass(&mut s, SILENCE_ROOT_ENDED_NS + minute);
    assert_eq!(s.sweep_open().unwrap(), 1);
    assert_eq!(state(&s, 3), RunState::Done);
    assert_eq!(span_state(&s, 3, 2), SpanState::Interrupted);

    pass(&mut s, SILENCE_UNKNOWN_NS);
    assert_eq!(s.sweep_open().unwrap(), 1);
    assert_eq!(state(&s, 1), RunState::Interrupted);
    assert_eq!(state(&s, 2), RunState::Running, "its process lives");
    pass(&mut s, SILENCE_ALIVE_NS);
    assert_eq!(s.sweep_open().unwrap(), 1);
    assert_eq!(state(&s, 2), RunState::Interrupted);
}

#[test]
fn senders_are_matched_to_their_own_items() {
    let (_d, mut s) = open();
    let items = [span(1, 1, None), span(2, 1, None), span(3, 1, None)];
    // an empty run (a request with scores only) is in the middle
    let senders = [(1, me()), (1, None), (2, dead()), (3, me())];
    s.ingest_from(&items, &[], &senders).unwrap();
    assert_eq!(state(&s, 1), RunState::Running);
    assert_eq!(state(&s, 2), RunState::Interrupted);
    assert_eq!(state(&s, 3), RunState::Running);
}

#[test]
fn who_only_reads_a_base_from_before_updates_it_first() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("d");
    paths::ensure_private_dir(&dir).unwrap();
    let path = dir.join("train.db");
    paths::create_private_file(&path).unwrap();
    {
        let c = rusqlite::Connection::open(&path).unwrap();
        for sql in &schema::MIGRATIONS[..8] {
            c.execute_batch(sql).unwrap();
        }
        c.pragma_update(None, "user_version", 8).unwrap();
        let now = time::now_ns();
        for (t, root, start) in [(1u8, 1, T0), (2, 0, T0), (3, 0, now - 1000)] {
            c.execute(
                "INSERT INTO traces(id,start_ns,end_ns,has_root) VALUES(?1,?2,?2,?3)",
                rusqlite::params![&tid(t).as_bytes()[..], start, root],
            )
            .unwrap();
            c.execute(
                "INSERT INTO observations(trace_tid,id,kind,name,start_ns,end_ns) VALUES(?1,?2,0,'x',?3,?3)",
                rusqlite::params![c.last_insert_rowid(), &sid(1).as_bytes()[..], start],
            )
            .unwrap();
        }
    }
    let opts = StoreOptions { read_only: true, ..Default::default() };
    let s = Store::open_with(&dir, opts).unwrap();
    assert_eq!(s.schema_version().unwrap(), schema::MIGRATIONS.len() as i64);
    assert_eq!(state(&s, 1), RunState::Done);
    assert_eq!(state(&s, 2), RunState::Interrupted);
    assert_eq!(state(&s, 3), RunState::Interrupted, "its process is unknown");
    assert_eq!(s.daily_counter(20261218, "dropped").unwrap(), 0);
    assert!(s.integrity_check().unwrap());
}

#[test]
fn a_file_never_brings_a_running_trace() {
    let (_d, mut s) = open();
    send(&mut s, &[span(1, 1, None), span(1, 2, Some(T0 + 5))], me());
    let export = |fmt| {
        let mut out = Vec::new();
        s.export_to(fmt, &ExportOptions::default(), &mut out).unwrap();
        out
    };
    let jsonl = export(Format::Jsonl);
    assert!(String::from_utf8_lossy(&jsonl).contains("\"state\":\"open\""));
    let langfuse = String::from_utf8(export(Format::Langfuse)).unwrap();
    assert!(
        langfuse.contains("\"endTime\":null") || langfuse.contains("\"endTime\": null"),
        "an open span has no end: {langfuse}"
    );

    let (_d2, mut other) = open();
    let opts = ImportOptions {
        trust: ImportTrust::AsOwn,
    };
    assert_eq!(other.import_bytes(&jsonl, &opts).unwrap().unfinished, 1);
    assert_eq!(state(&other, 1), RunState::Interrupted);
    assert_eq!(span_state(&other, 1, 1), SpanState::Interrupted);
    assert_eq!(span_state(&other, 1, 2), SpanState::Ended);
    assert_eq!(open_rows(&other), 0);
}

#[test]
fn deleting_a_running_trace_forgets_its_process() {
    let (_d, mut s) = open();
    send(&mut s, &[span(1, 1, None)], me());
    let p = RetentionPolicy {
        max_age_days: 1,
        max_bytes: None,
    };
    assert_eq!(s.run_retention(&p, time::now_ns()).unwrap().deleted_by_age, 1);
    assert_eq!(open_rows(&s), 0);
}

#[test]
fn a_day_counts_traces_not_spans_and_drops_stay_in_their_day() {
    let (_d, mut s) = open();
    let today = day::local_day_start(time::now_ns());
    let at = |t: u8, start: i64| {
        [1u8, 2, 3].map(|n| {
            let mut i = span(t, n, Some(start + 10));
            i.obs.start_ns = start;
            i
        })
    };
    s.ingest(&at(1, today), &[]).unwrap(); // the first instant of the day
    s.ingest(&at(2, today + 1), &[]).unwrap();
    s.ingest(&at(3, today - 1), &[]).unwrap(); // the last one of yesterday
    let tomorrow = day::local_day_start(today + 36 * 3600 * time::NS_PER_SEC);
    s.ingest(&at(4, tomorrow), &[]).unwrap();
    assert_eq!(s.traces_in_day(today).unwrap(), 2, "traces, not their 6 spans");
    assert_eq!(s.traces_in_day(tomorrow - 1).unwrap(), 2);
    assert_eq!(s.traces_in_day(today - 1).unwrap(), 1);
    assert_eq!(s.traces_in_day(tomorrow).unwrap(), 1);

    let (d0, d1) = (day::local_date(today - 1), day::local_date(today));
    s.add_daily_counters(d0, &[("dropped_traces", 5)]).unwrap();
    s.add_daily_counters(d1, &[("dropped_traces", 30), ("z", 0)])
        .unwrap();
    s.add_daily_counters(d1, &[("dropped_traces", 1)]).unwrap();
    assert_eq!(s.daily_counter(d1, "dropped_traces").unwrap(), 31);
    assert_eq!(s.daily_counter(d0, "dropped_traces").unwrap(), 5);
    assert_eq!(s.daily_counter(d1, "other").unwrap(), 0);
}

const MARK: &str = "zqxabacaxi";

/// The root (and a child) with text, in content mode.
fn with_text(end: Option<i64>, text: Option<&str>) -> Vec<IngestObs> {
    [span(1, 1, end), span(1, 2, end)]
        .map(|mut i| {
            i.obs.input = text.map(|t| format!("pedido {t}"));
            i.obs.output = text.map(|t| format!("resposta {t}"));
            if let Some(r) = &mut i.root {
                r.input = i.obs.input.clone();
                r.output = i.obs.output.clone();
                r.tags = text.map(str::to_owned).into_iter().collect();
                r.metadata = match text {
                    Some(t) => serde_json::json!({"attrs": {"k": t}}),
                    None => serde_json::Value::Null,
                };
                r.name = format!("turno {}", text.unwrap_or("sem texto"));
            }
            i
        })
        .to_vec()
}
fn found(s: &Store, text: &str) -> usize {
    let f = TraceFilter {
        text: Some(text.into()),
        ..Default::default()
    };
    s.list_traces(&f, 10, None).unwrap().rows.len()
}
/// Is the text anywhere in the bytes of the base, its WAL included?
fn in_files(s: &Store, text: &str) -> Vec<String> {
    let dir = s.path().parent().unwrap();
    let mut hits = Vec::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        let b = std::fs::read(&p).unwrap();
        if b.windows(text.len()).any(|w| w.eq_ignore_ascii_case(text.as_bytes())) {
            hits.push(p.file_name().unwrap().to_string_lossy().into_owned());
        }
    }
    hits
}
fn assert_no_text(s: &Store) {
    let d = detail(s, 1);
    assert_eq!(d.row.state, RunState::Done);
    assert_eq!((&d.trace.input, &d.trace.output), (&None, &None));
    assert!(d.trace.metadata.is_null() && d.trace.tags.is_empty(), "{:?}", d.trace);
    for o in &d.observations {
        assert_eq!((&o.input, &o.output), (&None, &None), "{}", o.name);
    }
    assert_eq!(found(s, MARK), 0);
    let tags: i64 = s
        .conn()
        .query_row("SELECT COUNT(*) FROM trace_tags", [], |r| r.get(0))
        .unwrap();
    assert_eq!(tags, 0);
}

#[test]
fn content_the_closing_version_withholds_is_gone_in_any_order() {
    // open, then closed: in two batches (the daemon's usual case); the start's text was never written
    let (_d, mut s) = open();
    send(&mut s, &with_text(None, Some(MARK)), me());
    assert_eq!((found(&s, MARK), in_files(&s, MARK)), (0, vec![]));
    send(&mut s, &with_text(Some(T0 + 90), None), me());
    assert_no_text(&s);
    assert_eq!(in_files(&s, MARK), Vec::<String>::new());

    // closed first, the open one late: it brings nothing back
    let (_d, mut s) = open();
    send(&mut s, &with_text(Some(T0 + 90), None), me());
    send(&mut s, &with_text(None, Some(MARK)), me());
    assert_no_text(&s);
    assert_eq!(in_files(&s, MARK), Vec::<String>::new());

    // both in one batch, both ways
    for open_first in [true, false] {
        let (_d, mut s) = open();
        let (a, b) = (with_text(None, Some(MARK)), with_text(Some(T0 + 90), None));
        let items = if open_first { [a, b] } else { [b, a] }.concat();
        send(&mut s, &items, me());
        assert_no_text(&s);
    }

    // closed with text, then closed again without any: the last one is what stays
    let (_d, mut s) = open();
    send(&mut s, &with_text(Some(T0 + 90), Some(MARK)), me());
    assert_eq!(found(&s, MARK), 1);
    send(&mut s, &with_text(Some(T0 + 90), None), me());
    assert_no_text(&s);

    // interrupted in between: the end still takes it back, and a late start after it does nothing
    let (_d, mut s) = open();
    send(&mut s, &with_text(None, Some(MARK)), dead());
    s.sweep_open().unwrap();
    assert_eq!(state(&s, 1), RunState::Interrupted);
    send(&mut s, &with_text(Some(T0 + 90), None), me());
    send(&mut s, &with_text(None, Some(MARK)), me());
    assert_no_text(&s);
    assert_eq!(in_files(&s, MARK), Vec::<String>::new());
}

#[test]
fn a_normal_turn_keeps_the_content_of_its_end() {
    for late_open in [false, true] {
        let (_d, mut s) = open();
        let mut steps = [
            with_text(None, Some("zqxrascunho")),
            with_text(Some(T0 + 90), Some("zqxfinal")),
        ];
        if late_open {
            steps.reverse();
        }
        for i in &steps {
            send(&mut s, i, me());
        }
        let d = detail(&s, 1);
        assert_eq!(d.trace.input.as_deref(), Some("pedido zqxfinal"));
        assert_eq!(d.trace.output.as_deref(), Some("resposta zqxfinal"));
        assert_eq!(d.trace.metadata["attrs"]["k"], "zqxfinal");
        assert_eq!(d.trace.tags, ["zqxfinal"]);
        assert_eq!(d.observations[1].input.as_deref(), Some("pedido zqxfinal"));
        assert_eq!((found(&s, "zqxfinal"), found(&s, "zqxrascunho")), (1, 0));
    }
}

#[test]
fn what_retention_deletes_leaves_no_bytes() {
    let (_d, mut s) = open();
    send(&mut s, &with_text(Some(T0 + 90), Some(MARK)), me());
    let mut kept = span(2, 1, Some(T0 + 5));
    kept.obs.start_ns = time::now_ns();
    kept.obs.end_ns = kept.obs.start_ns;
    send(&mut s, &[kept], me());
    let rep = s
        .run_retention(&RetentionPolicy::default(), time::now_ns())
        .unwrap();
    assert_eq!(rep.deleted_by_age, 1);
    assert_eq!(in_files(&s, MARK), Vec::<String>::new());
}

fn open_indexed() -> (tempfile::TempDir, Store) {
    let d = tempfile::tempdir().unwrap();
    let opts = StoreOptions {
        index_content: true,
        ..Default::default()
    };
    let s = Store::open_with(&d.path().join("train"), opts).unwrap();
    (d, s)
}
fn secret(mut i: IngestObs) -> IngestObs {
    i.obs.metadata = serde_json::json!({"secret_in_context": true});
    i
}
fn no_content(s: &Store, t: u8) {
    let d = detail(s, t);
    let all = format!("{:?} {:?}", d.trace, d.observations);
    assert!(!all.contains(MARK), "{all}");
    assert_eq!(found(s, MARK), 0);
    assert_eq!(in_files(s, MARK), Vec::<String>::new());
}

#[test]
fn the_start_of_a_span_brings_only_its_structure() {
    let (_d, mut s) = open_indexed();
    let mut items = with_text(None, Some(MARK));
    for i in &mut items {
        i.obs.status_message = Some(MARK.into());
        i.obs.metadata = serde_json::json!({"attrs": {"nota": MARK, "kalango.model_calls": 2}, "livre": [MARK]});
        i.obs.model = Some("lfm3".into());
    }
    send(&mut s, &items, me());
    let d = detail(&s, 1);
    assert_eq!(d.row.state, RunState::Running);
    assert_eq!(d.trace.name, "invoke_agent", "the title waits for the end too");
    let o = &d.observations[1];
    assert_eq!((o.model.as_deref(), o.start_ns, o.name.as_str()), (Some("lfm3"), items[1].obs.start_ns, "chat lfm3"));
    assert_eq!(o.metadata, serde_json::json!({"attrs": {"kalango.model_calls": 2}}));
    no_content(&s, 1);
}

/// Children that ended, with text, before the root said a secret had been in the context; the same the other way
/// round; and all of it in one batch.
#[test]
fn a_secret_takes_the_content_of_the_whole_turn_in_any_order() {
    let child = || with_text(Some(T0 + 50), Some(MARK)).remove(1);
    let root = || secret(with_text(Some(T0 + 90), None).remove(0));
    let (_d, mut s) = open_indexed();
    send(&mut s, &[child()], me());
    assert!(found(&s, MARK) == 0 && !in_files(&s, MARK).is_empty(), "there, and not read: its root did not come");
    let out = s.ingest_from(&[root()], &[], &[(1, me())]).unwrap();
    assert_eq!(out.withdrawn, 1);
    no_content(&s, 1);
    assert_eq!(detail(&s, 1).observations[1].metadata["content_omitted"], "secret");
    // and whatever comes after, also when the root is sent again without the mark
    let late = |n: u8| {
        let mut i = child();
        i.obs.id = train_core::SpanId::from_slice(&[n; 8]).unwrap();
        i
    };
    send(&mut s, &[late(9)], me());
    send(&mut s, &[with_text(Some(T0 + 95), Some(MARK)).remove(0)], me());
    no_content(&s, 1);

    for items in [vec![root(), child()], vec![child(), root()]] {
        let (_d, mut s) = open_indexed();
        send(&mut s, &items, me());
        no_content(&s, 1);
        let (_d, mut s) = open_indexed();
        for i in &items {
            send(&mut s, std::slice::from_ref(i), me());
        }
        no_content(&s, 1);
    }

    // the very span that had the text comes again, now as a secret: the bytes go too
    let (_d, mut s) = open_indexed();
    send(&mut s, &[child()], me());
    let mut again = secret(child());
    (again.obs.input, again.obs.output) = (None, None);
    send(&mut s, &[again], me());
    no_content(&s, 1);

    // it is a child that had it, the root (with text) came first: a finished turn loses it all the same
    let (_d, mut s) = open_indexed();
    send(&mut s, &with_text(Some(T0 + 90), Some(MARK)), me());
    assert_eq!(found(&s, MARK), 1);
    let mut c = secret(late(9));
    (c.obs.input, c.obs.output) = (None, None);
    send(&mut s, &[c], me());
    no_content(&s, 1);
}

/// A turn of a process that died with its root open: a child had ended, with text, a tag, a comment and a prompt.
fn cut_turn(who: Option<Emitter>) -> (tempfile::TempDir, Store) {
    let (d, mut s) = open_indexed();
    let mut items = with_text(None, None);
    items[1] = with_text(Some(T0 + 50), Some(MARK)).remove(1);
    items[1].obs.status_message = Some(MARK.into());
    send(&mut s, &items, who);
    s.save_reported_prompts(&[reported(1, "p", 1)], &|t| t.to_owned()).unwrap();
    s.add_scores(&[comment(1)]).unwrap();
    (d, s)
}
fn reported(t: u8, name: &str, version: i64) -> train_store::registry::ReportedPrompt {
    train_store::registry::ReportedPrompt {
        trace_id: tid(t), span_id: sid(1),
        name: name.into(),
        version,
        body: format!("modelo {MARK} {version}"),
    }
}
fn comment(t: u8) -> Score {
    Score {
        id: "c".into(),
        trace_id: tid(t),
        observation_id: None,
        name: "n".into(),
        value: ScoreValue::Num(1.0),
        source: ScoreSource::Annotation,
        comment: Some(MARK.into()),
        ts_ns: 1,
    }
}
/// No way of reading gives it: the trace, the list, the search, both exports with content, the prompts.
fn hidden(s: &Store) {
    let d = detail(s, 1);
    let mut all = format!("{d:?} {:?}", s.list_traces(&TraceFilter::default(), 9, None).unwrap());
    for f in [Format::Jsonl, Format::Langfuse] {
        let mut out = Vec::new();
        s.export_to(f, &ExportOptions { include_content: true, ..Default::default() }, &mut out).unwrap();
        all.push_str(&String::from_utf8(out).unwrap());
    }
    assert!(!all.contains(MARK), "{all}");
    assert_eq!(found(s, MARK), 0);
    let f = TraceFilter { tag: Some(MARK.into()), ..Default::default() };
    assert!(s.list_traces(&f, 9, None).unwrap().rows.is_empty());
}

#[test]
fn a_cut_turn_hides_its_content_at_once_and_the_real_end_brings_it_back() {
    let (_d, mut s) = cut_turn(dead());
    hidden(&s); // before the sweep (the daemon may be off) the reading already holds it back
    assert_eq!(s.sweep_open().unwrap(), 1);
    assert_eq!((detail(&s, 1).row.state, detail(&s, 1).observations.len()), (RunState::Interrupted, 2));
    hidden(&s);
    assert!(s.prompt_texts(9).unwrap().is_empty());
    assert!(!in_files(&s, MARK).is_empty(), "hidden, not erased");
    // another child arrives, late: hidden as well, and the grace starts again
    pass(&mut s, GRACE_NS - 5);
    let mut late = with_text(Some(T0 + 60), Some(MARK)).remove(1);
    late.obs.id = sid(9);
    send(&mut s, &[late], dead());
    pass(&mut s, 10);
    assert_eq!(s.erase_held().unwrap(), 0);
    hidden(&s);
    send(&mut s, &[with_text(Some(T0 + 90), Some(MARK)).remove(0)], me());
    let d = detail(&s, 1);
    assert_eq!(d.row.state, RunState::Done);
    for o in &d.observations {
        assert!(o.output.as_deref().is_some_and(|x| x.contains(MARK)), "{o:?}");
    }
    assert_eq!((d.trace.tags.len(), d.scores[0].comment.as_deref()), (1, Some(MARK)));
    assert_eq!((found(&s, MARK), s.prompt_texts(9).unwrap().len()), (1, 1));
    // nothing is waiting any more
    after_grace(&mut s);
    assert_eq!(found(&s, MARK), 1);
}

#[test]
fn after_the_grace_the_content_of_a_cut_turn_is_erased() {
    let (_d, mut s) = cut_turn(dead());
    s.sweep_open().unwrap();
    pass(&mut s, GRACE_NS - 1);
    assert_eq!(s.erase_held().unwrap(), 0);
    pass(&mut s, 1);
    assert_eq!(s.erase_held().unwrap(), 1);
    hidden(&s);
    assert_eq!(in_files(&s, MARK), Vec::<String>::new());
    // the real end arrives too late: it counts, and what is gone is gone
    send(&mut s, &[with_text(Some(T0 + 90), Some("zqxfinal")).remove(0)], me());
    let d = detail(&s, 1);
    assert_eq!((d.row.state, d.trace.output.as_deref()), (RunState::Done, Some("resposta zqxfinal")));
    assert_eq!(d.observations[1].output, None);
    assert_eq!(d.observations[1].metadata["content_omitted"], "interrupted");
}

#[test]
fn a_secret_erases_a_hidden_turn_at_once() {
    let (_d, mut s) = cut_turn(dead());
    s.sweep_open().unwrap();
    let root = secret(with_text(Some(T0 + 90), None).remove(0));
    send(&mut s, &[root], me());
    hidden(&s);
    assert_eq!(in_files(&s, MARK), Vec::<String>::new());
    let waiting: i64 = s.conn().query_row("SELECT COUNT(*) FROM held_traces", [], |r| r.get(0)).unwrap();
    assert_eq!(waiting, 0);
}

/// The grace counts the time the receiver ran, over all its runs; the time it was off does not count.
#[test]
fn the_grace_goes_on_where_the_receiver_stopped() {
    let (d, mut s) = cut_turn(dead());
    s.sweep_open().unwrap();
    pass(&mut s, GRACE_NS / 2 + 1);
    s.save_run_clock().unwrap();
    drop(s);
    let mut s = Store::open_with(&d.path().join("train"), indexed()).unwrap();
    assert_eq!(s.erase_held().unwrap(), 0);
    pass(&mut s, GRACE_NS / 2);
    assert_eq!(s.erase_held().unwrap(), 1);
}

#[test]
fn a_process_that_is_not_the_one_of_the_root_interrupts_nothing() {
    for root_first in [true, false] {
        let (_d, mut s) = open_indexed();
        let mut steps = [(span(1, 1, None), me()), (with_text(Some(T0 + 5), Some(MARK)).remove(1), dead())];
        if !root_first {
            steps.reverse();
        }
        for (i, who) in steps {
            send(&mut s, &[i], who);
        }
        assert_eq!(s.sweep_open().unwrap(), 0);
        assert_eq!((state(&s, 1), found(&s, MARK)), (RunState::Running, 1));
    }
    // the one of a child ended before the root came: the turn may still be going on
    let (_d, mut s) = open();
    send(&mut s, &[with_text(Some(T0 + 5), Some(MARK)).remove(1)], dead());
    assert_eq!((s.sweep_open().unwrap(), state(&s, 1)), (0, RunState::Running));
    // both in one batch
    let (_d, mut s) = open();
    s.ingest_from(&[span(1, 1, None), span(1, 2, None)], &[], &[(1, me()), (2, dead())]).unwrap();
    assert_eq!(s.sweep_open().unwrap(), 0);
    s.ingest_from(&[span(2, 1, None), span(2, 2, None)], &[], &[(1, dead()), (2, me())]).unwrap();
    assert_eq!(s.sweep_open().unwrap(), 1, "the one of the root died");
}

/// Found in one round, closed in a later one: what arrives in between counts.
#[test]
fn a_trace_that_went_on_is_not_closed() {
    let (_d, mut s) = open();
    let gone = dead();
    send(&mut s, &[span(1, 1, None)], gone);
    send(&mut s, &[span(2, 1, None)], gone);
    let over = s.find_over().unwrap();
    assert_eq!(over.len(), 2);
    pass(&mut s, 1);
    send(&mut s, &[span(1, 2, None)], gone);
    assert_eq!(s.close_over(&over).unwrap(), 1);
    assert_eq!((stored_state(&s, 1), stored_state(&s, 2)), (RunState::Running.code(), RunState::Interrupted.code()));
}

#[test]
fn too_many_running_traces_interrupt_the_ones_nobody_answers_for() {
    let (_d, mut s) = open();
    let mk = |n: usize| {
        let mut b = [3u8; 16];
        b[..8].copy_from_slice(&(n as u64).to_be_bytes());
        let mut i = span(1, 1, None);
        i.obs.trace_id = TraceId::from_slice(&b).unwrap();
        i
    };
    let mine: Vec<_> = (0..10).map(mk).collect();
    send(&mut s, &mine, me());
    pass(&mut s, 1);
    let extra: Vec<_> = (10..MAX_OPEN_TRACES + 5).map(mk).collect();
    s.ingest(&extra, &[]).unwrap();
    assert_eq!(s.sweep_open().unwrap(), 5);
    assert_eq!(open_rows(&s), MAX_OPEN_TRACES as i64);
    for i in &mine {
        let d = s.get_trace(&i.obs.trace_id.to_hex()).unwrap().unwrap();
        assert_eq!(d.row.state, RunState::Running, "older, but its process lives");
    }
}

#[test]
fn a_turn_whose_root_ended_keeps_its_content_when_only_a_child_is_cut() {
    let (_d, mut s) = open_indexed();
    let mut items = with_text(Some(T0 + 90), Some(MARK));
    items[1] = with_text(None, None).remove(1);
    send(&mut s, &items, dead());
    s.sweep_open().unwrap();
    assert_eq!((detail(&s, 1).row.state, found(&s, MARK)), (RunState::Done, 1));
}

/// Nobody can read the mark, so it counts: only a plain "no" is a no. The two readings (Rust, and SQL in the bases from
/// before) agree.
#[test]
fn a_mark_is_a_secret_unless_it_says_no() {
    use serde_json::json;
    for (v, yes) in [
        (json!(true), true),
        (json!(1), true),
        (json!("true"), true),
        (json!("TRUE"), true),
        (json!("sim"), true),
        (json!(""), true),
        (json!(null), true),
        (json!([0]), true),
        (json!(false), false),
        (json!(0), false),
        (json!("False"), false),
        (json!(" 0 "), false),
    ] {
        for nested in [false, true] {
            let (_d, mut s) = open();
            let mut items = with_text(Some(T0 + 90), Some(MARK));
            items[1].obs.metadata = match nested {
                true => json!({"attrs": {"kalango.secret_in_context": v}}),
                false => json!({"secret_in_context": v}),
            };
            send(&mut s, &items, me());
            assert_eq!(found(&s, MARK), usize::from(!yes), "{v}");
            let d = tempfile::tempdir().unwrap();
            let dir = d.path().join("train");
            drop(Store::open(&dir).unwrap());
            as_before(&dir, "");
            let c = rusqlite::Connection::open(dir.join("train.db")).unwrap();
            c.execute("INSERT INTO traces(tid,id,name,start_ns,end_ns,has_root) VALUES(1,?1,'x',1,1,1)", [&tid(1).as_bytes()[..]]).unwrap();
            c.execute(
                "INSERT INTO observations(trace_tid,id,kind,name,start_ns,end_ns,metadata) VALUES(1,?1,0,'x',1,1,?2)",
                rusqlite::params![&sid(1).as_bytes()[..], items[1].obs.metadata.to_string()],
            )
            .unwrap();
            drop(c);
            let s = Store::open(&dir).unwrap();
            let held: i64 = s.conn().query_row("SELECT withheld FROM traces", [], |r| r.get(0)).unwrap();
            assert_eq!(held, i64::from(yes), "SQL, {v}");
        }
    }
}

/// Words of the request in every field that holds text: nothing of them stays in a span that did not end, nor in a turn
/// that had a secret.
#[test]
fn every_free_field_follows_the_content() {
    let stuffed = |end: Option<i64>| {
        let mut items = with_text(end, Some(MARK));
        for i in &mut items {
            let o = &mut i.obs;
            o.name = format!("chat sobre {MARK} hoje");
            o.model = Some(format!("/home/{MARK}/lfm3.gguf"));
            o.model_params = Some(serde_json::json!({"stop": MARK, "temperature": 0.1}));
            o.finish_reason = Some(format!("parou em {MARK}"));
            o.tool_name = Some(format!("abrir {MARK}"));
            o.tool_level = Some(MARK.into());
            o.prompt_name = Some(format!("o {MARK}"));
            o.metadata = serde_json::json!({"error_type": format!("a pessoa pediu {MARK}"), "service": format!("s {MARK}")});
            if let Some(r) = &mut i.root {
                r.release = Some(format!("v {MARK}"));
            }
        }
        items
    };
    let (_d, mut s) = open_indexed();
    send(&mut s, &stuffed(None), me());
    no_content(&s, 1);
    let o = &detail(&s, 1).observations[1];
    assert_eq!((o.name.as_str(), o.model.as_deref()), ("chat lfm3.gguf", Some("lfm3.gguf")));
    assert_eq!(o.metadata, serde_json::json!({"error_type": "_OTHER"}));

    // stored with its content, and the secret comes after
    let (_d, mut s) = open_indexed();
    send(&mut s, &stuffed(Some(T0 + 50)), me());
    assert!(!in_files(&s, MARK).is_empty());
    let mut c = secret(span(1, 9, Some(T0 + 60)));
    c.obs.model_params = None;
    send(&mut s, &[c], me());
    no_content(&s, 1);
    let o = &detail(&s, 1).observations[1];
    assert_eq!(o.model_params, Some(serde_json::json!({"temperature": 0.1})));
    assert_eq!(o.finish_reason, None);
}

/// Puts the base back the way the migration before left it (the content comes from what the test writes after).
fn as_before(dir: &std::path::Path, sql: &str) {
    let c = rusqlite::Connection::open(dir.join("train.db")).unwrap();
    c.execute_batch(UNDO_12).unwrap();
    c.execute_batch(
        "PRAGMA foreign_keys=OFF; DROP TABLE prompt_sources; DROP TABLE withheld_items; DROP TABLE receiver_clock; DROP TRIGGER prompts_gone; DROP TRIGGER prompts_back; DROP TABLE held_spans; DROP TABLE held_scores; DROP TABLE held_traces; DROP TABLE import_salt; DROP TABLE open_traces;
         CREATE TABLE open_traces(tid INTEGER PRIMARY KEY REFERENCES traces(tid) ON DELETE CASCADE, pid INTEGER, pid_start INTEGER, seen_ns INTEGER NOT NULL); ALTER TABLE prompts DROP COLUMN typed; ALTER TABLE prompts DROP COLUMN digest; ALTER TABLE traces DROP COLUMN withheld; PRAGMA user_version=10;",
    )
    .unwrap();
    c.execute_batch(sql).unwrap();
}
/// Four turns with text: a cut one, one whose child (not its root) says there was a secret, a clean one, and one still
/// running, whose start had brought text.
fn old_base(dir: &std::path::Path, opts: &StoreOptions) {
    let mut s = Store::open_with(dir, opts.clone()).unwrap();
    for t in 1..=4 {
        let mut v = with_text(Some(T0 + 90), Some(&format!("{MARK}{t}")));
        for i in &mut v {
            i.obs.trace_id = tid(t);
        }
        send(&mut s, &v, me());
    }
    drop(s);
    as_before(
        dir,
        &format!(
            "UPDATE traces SET run_state=2 WHERE tid=1; UPDATE observations SET state=2 WHERE trace_tid=1 AND parent_id IS NULL;
             UPDATE observations SET metadata='{{\"attrs\":{{\"kalango.secret_in_context\":true}}}}'
               WHERE trace_tid=2 AND parent_id IS NOT NULL;
             UPDATE traces SET run_state=1, has_root=0 WHERE tid=4; UPDATE observations SET state=1 WHERE trace_tid=4;
             INSERT INTO open_traces(tid,pid,pid_start,seen_ns) VALUES(4,NULL,NULL,{});
             INSERT INTO prompts(name,version,kind,body,origin) VALUES('Sistema',1,'text','{MARK}prompt','agent');",
            time::now_ns()
        ),
    );
}
fn indexed() -> StoreOptions {
    StoreOptions {
        index_content: true,
        ..Default::default()
    }
}

/// The migration itself clears them: nothing waits for the daemon, the index has nothing left, nor do the bytes.
#[test]
fn traces_from_before_lose_what_they_must_not_keep() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("train");
    old_base(&dir, &indexed());
    let mut s = Store::open_with(&dir, indexed()).unwrap();
    let text = |t: u8| format!("{MARK}{t}");
    for t in [1, 2, 4] {
        let x = detail(&s, t);
        assert!(!format!("{:?} {:?} {:?}", x.trace, x.row, x.observations).contains(&text(t)), "{t}");
        assert_eq!(found(&s, &text(t)), 0, "{t}");
        assert_eq!(x.trace.name, "invoke_agent");
    }
    for t in [2, 4] {
        assert_eq!(in_files(&s, &text(t)), Vec::<String>::new(), "{t}");
    }
    // the one that was cut has the grace of any other
    assert!(!in_files(&s, &text(1)).is_empty());
    after_grace(&mut s);
    assert_eq!(in_files(&s, &text(1)), Vec::<String>::new());
    assert_eq!(found(&s, &format!("{MARK}3")), 1);
    assert!(format!("{:?}", detail(&s, 3).observations).contains(MARK));
    assert_eq!(in_files(&s, &format!("{MARK}prompt")), Vec::<String>::new());
    // the secret one stays so for what still comes
    let mut v = with_text(Some(T0 + 90), Some(&format!("{MARK}2")));
    v.iter_mut().for_each(|i| i.obs.trace_id = tid(2));
    send(&mut s, &v, me());
    assert_eq!(in_files(&s, &format!("{MARK}2")), Vec::<String>::new());
}

/// The window opens the base from before for reading: no way of reading gives what the rule holds back.
#[test]
fn a_reader_of_a_base_from_before_gets_the_same_rule() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("train");
    old_base(&dir, &indexed());
    let s = Store::open_with(&dir, StoreOptions { read_only: true, ..indexed() }).unwrap();
    assert_eq!(s.schema_version().unwrap(), schema::MIGRATIONS.len() as i64);
    let text = |t: u8| format!("{MARK}{t}");
    let list = format!("{:?}", s.list_traces(&TraceFilter::default(), 10, None).unwrap());
    let mut out = Vec::new();
    let o = ExportOptions { include_content: true, ..Default::default() };
    s.export_to(Format::Jsonl, &o, &mut out).unwrap();
    let out = String::from_utf8(out).unwrap();
    for t in [1, 2, 4] {
        let x = detail(&s, t);
        assert!(!format!("{:?} {:?} {:?}", x.trace, x.row, x.observations).contains(&text(t)), "{t}");
        assert!(!out.contains(&text(t)), "export {t}");
    }
    for t in [1, 2] {
        assert!(!list.contains(&text(t)), "list {t}");
        assert_eq!(found(&s, &text(t)), 0, "search {t}");
        let f = TraceFilter { tag: Some(text(t)), ..Default::default() };
        assert!(s.list_traces(&f, 10, None).unwrap().rows.is_empty(), "tag {t}");
    }
    assert!(list.contains(&text(3)) && out.contains(&text(3)) && found(&s, &text(3)) == 1);
    assert!(s.prompt_texts(10).unwrap().is_empty());
}

/// Even when only the span says it and the trace was never marked.
#[test]
fn a_marked_child_is_enough_to_read_nothing() {
    let (_d, mut s) = open();
    send(&mut s, &with_text(Some(T0 + 90), Some(MARK)), me());
    s.conn()
        .execute("UPDATE observations SET metadata='{\"secret_in_context\":true}' WHERE parent_id IS NOT NULL", [])
        .unwrap();
    let x = detail(&s, 1);
    assert!(!format!("{:?} {:?} {:?}", x.trace, x.row, x.observations).contains(MARK));
}

fn item(id: &str, t: u8) -> Item<Approved> {
    struct Same;
    impl Scrubber for Same {
        fn version(&self) -> String {
            "t".into()
        }
        fn detectors(&self) -> Vec<String> {
            vec!["x".into()]
        }
        fn scrub(&self, t: &str) -> (String, u32) {
            (t.to_owned(), 0)
        }
    }
    let meta = ItemMeta {
        id: id.into(),
        source_trace: Some(tid(t)),
        source_obs: None,
        provenance: Provenance::User,
        taint: Taint::NONE,
        split: None,
    };
    let content = ItemContent {
        input: format!("pergunta {MARK}"),
        expected_output: None,
        metadata: serde_json::Value::Null,
    };
    Item::<Candidate>::new(meta, content)
        .scrub(&Same, 1)
        .unwrap()
        .approve(PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::Ui).unwrap(), TaintDecision::Exclude)
        .unwrap()
}

/// What was made from the turn before anyone knew: items, and the comments of its scores.
#[test]
fn a_secret_takes_the_items_and_the_comments_too() {
    let (_d, mut s) = open();
    send(&mut s, &with_text(Some(T0 + 90), None), me());
    let score = |id: &str| Score {
        id: id.into(),
        trace_id: tid(1),
        observation_id: None,
        name: "approval".into(),
        value: ScoreValue::Num(1.0),
        source: ScoreSource::Api,
        comment: Some(format!("sobre {MARK}")),
        ts_ns: T0,
    };
    s.add_scores(&[score("a")]).unwrap();
    let mut versions = Vec::new();
    for name in ["aberto", "selado"] {
        let ds = s.create_dataset(name, DatasetKind::Sft, None).unwrap();
        let v = s.latest_version(ds.id).unwrap().id;
        s.save_approved(v, &item(name, 1)).unwrap();
        versions.push(v);
    }
    s.seal_version(versions[1]).unwrap();
    assert_eq!(s.item_records(versions[1], None).unwrap().len(), 1);

    send(&mut s, &[secret(with_text(Some(T0 + 95), None).remove(0))], me());
    let count: i64 = s.conn().query_row("SELECT COUNT(*) FROM dataset_items", [], |r| r.get(0)).unwrap();
    assert_eq!(count, 1, "only the sealed one is still in the base");
    for v in versions.iter().copied() {
        assert!(s.item_records(v, None).unwrap().is_empty());
        assert!(s.approved_items(v).unwrap().is_empty());
    }
    s.verify_seal(versions[1]).unwrap();
    // they left with a trace of having been there, and nothing of what they said
    for (v, name) in [(versions[0], "aberto"), (versions[1], "selado")] {
        let w = s.withheld_items(v).unwrap();
        assert_eq!(w.len(), 1);
        assert_eq!((w[0].id.as_str(), w[0].status), (name, ItemStatus::Approved));
        assert!(w[0].ts_ns > 0);
    }
    // one that was being made meanwhile, and a late comment
    assert!(s.save_approved(versions[0], &item("tarde", 1)).is_err());
    assert_eq!(s.withheld_items(versions[0]).unwrap().len(), 2);
    let ds = s.create_dataset("novo", DatasetKind::Eval, None).unwrap();
    let v = s.latest_version(ds.id).unwrap().id;
    assert!(s.freeze_version(v, &[item("congelado", 1)]).is_err(), "never sealed without it in silence");
    s.add_scores(&[score("b")]).unwrap();
    let x = detail(&s, 1);
    assert_eq!(x.scores.len(), 2);
    assert!(x.scores.iter().all(|s| s.comment.is_none()));
    let raw: i64 = s
        .conn()
        .query_row("SELECT COUNT(*) FROM scores WHERE comment IS NOT NULL", [], |r| r.get(0))
        .unwrap();
    assert_eq!(raw, 0);
    // without its trace too, one that left cannot come back under its id
    s.conn().execute("DELETE FROM traces", []).unwrap();
    assert!(s.save_approved(versions[0], &item("aberto", 1)).is_err());
    let count: i64 = s.conn().query_row("SELECT COUNT(*) FROM dataset_items", [], |r| r.get(0)).unwrap();
    assert_eq!(count, 1);
}

/// The sessions and users of the bases from before may be words: they become hashes, in the traces, in the list of sessions
/// and in the index, and the turns of one session stay together.
#[test]
fn the_migration_takes_the_words_out_of_the_ids() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("train");
    old_base(&dir, &indexed());
    let c = rusqlite::Connection::open(dir.join("train.db")).unwrap();
    c.execute_batch(
        "UPDATE traces SET session_id='zqxconversa da maria', user_id='zqxmaria souza', agent_id='zqxresumo da maria';
         INSERT INTO sessions VALUES('zqxconversa da maria', 1, 2, 4);",
    )
    .unwrap();
    drop(c);
    let s = Store::open_with(&dir, indexed()).unwrap();
    let ids: Vec<_> = (1..=4).map(|t| detail(&s, t).trace.session_id.unwrap()).collect();
    assert!(ids[0].starts_with("id-") && ids.iter().all(|i| i == &ids[0]));
    assert_eq!(s.list_sessions(9).unwrap().iter().find(|x| x.id == ids[0]).unwrap().trace_count, 4);
    assert!(in_files(&s, "zqxconversa").is_empty() && in_files(&s, "zqxmaria").is_empty());
    assert_eq!(found(&s, "zqxconversa"), 0);
    // the name of the agent stays in the turn that keeps its content, and only there
    let agent = |t: u8| detail(&s, t).trace.agent_id.unwrap();
    assert_eq!(agent(3), "zqxresumo da maria");
    assert!([1, 2, 4].iter().all(|t| agent(*t).starts_with("id-")));
}

/// Takes away what migrations 12 and 13 added, the triggers as they were before them included.
const UNDO_12: &str = "DROP TRIGGER rules_traces_INSERT; DROP TRIGGER rules_traces_UPDATE; DROP TRIGGER rules_observations_INSERT; DROP TRIGGER rules_observations_UPDATE; DROP TRIGGER rules_scores_INSERT; DROP TRIGGER rules_scores_UPDATE; DROP TRIGGER rules_prompts_INSERT; DROP TRIGGER rules_prompts_UPDATE; DROP TRIGGER rules_dataset_items_INSERT; DROP TRIGGER rules_dataset_items_UPDATE; DROP INDEX obs_unsaid; DROP TRIGGER withheld_items_ins; DROP TRIGGER withheld_items_upd; ALTER TABLE withheld_items DROP COLUMN row_hash;
    ALTER TABLE traces DROP COLUMN root_id; ALTER TABLE observations DROP COLUMN outside;
    CREATE TABLE ps AS SELECT DISTINCT tid, name, version, digest FROM prompt_sources; DROP TABLE prompt_sources;
    CREATE TABLE prompt_sources(tid INTEGER NOT NULL REFERENCES traces(tid) ON DELETE CASCADE, name TEXT NOT NULL,
      version INTEGER NOT NULL, digest BLOB NOT NULL, PRIMARY KEY(tid, name, version)) WITHOUT ROWID;
    CREATE INDEX prompt_sources_text ON prompt_sources(name, version);
    INSERT INTO prompt_sources SELECT * FROM ps; DROP TABLE ps;
    DROP TRIGGER dataset_items_sealed_upd; DROP TRIGGER dataset_items_approved_frozen;
    CREATE TRIGGER dataset_items_sealed_upd BEFORE UPDATE ON dataset_items
    WHEN (SELECT sealed FROM dataset_versions WHERE id = OLD.version_id) = 1
    BEGIN SELECT RAISE(ABORT, 'versão selada é imutável'); END;
    CREATE TRIGGER dataset_items_approved_frozen BEFORE UPDATE ON dataset_items
    WHEN OLD.status = 'approved' AND (NEW.status != 'approved' OR NEW.input != OLD.input)
    BEGIN SELECT RAISE(ABORT, 'item aprovado não muda'); END;
    DROP TABLE seal_items; DROP TRIGGER held_prompts_gone; DROP TABLE held_prompts; DROP TABLE chores;";

/// A base as the releases before wrote it, with `secure_delete` off: every line of the text index was written several times,
/// each time with the text. Turn 1 had a secret (its child says so), turn 2 is clean, and others came after. `at` 8: as main
/// left it. `at` 11: migration 11 has already cleared the lines of turn 1.
fn base_with_versions(dir: &std::path::Path, at: usize, others: i64, versions: i64) {
    paths::ensure_private_dir(dir).unwrap();
    let path = dir.join("train.db");
    paths::create_private_file(&path).unwrap();
    let c = rusqlite::Connection::open(&path).unwrap();
    c.execute_batch("PRAGMA auto_vacuum=2; PRAGMA journal_mode=WAL; PRAGMA secure_delete=OFF;").unwrap();
    for sql in &schema::MIGRATIONS[..8] {
        c.execute_batch(sql).unwrap();
    }
    let index = |t: i64, text: &str| {
        c.execute("DELETE FROM trace_fts WHERE rowid=?1", [t]).unwrap();
        c.execute(
            "INSERT INTO trace_fts(rowid,name,session,agent,tags,tools,models,content_text) VALUES(?1,?2,'','','','','',?2)",
            rusqlite::params![t, text],
        )
        .unwrap();
    };
    for t in 1..=2 + others {
        let text = match t {
            1 => format!("pedido {MARK}"),
            2 => "pedido zqxlimpo".to_owned(),
            _ => format!("ruido{t}"),
        };
        let mut id = [0u8; 16];
        id[..8].copy_from_slice(&t.to_be_bytes());
        if t < 3 {
            id = *tid(t as u8).as_bytes();
        }
        c.execute(
            "INSERT INTO traces(tid,id,name,start_ns,end_ns,input,output,tags,has_root,obs_count) VALUES(?1,?2,?3,1,2,?3,?3,'[]',1,2)",
            rusqlite::params![t, &id[..], text],
        )
        .unwrap();
        for n in 1..=2u8 {
            let meta = (t == 1 && n == 2).then_some("{\"attrs\":{\"kalango.secret_in_context\":true}}");
            c.execute(
                "INSERT INTO observations(trace_tid,id,parent_id,kind,name,start_ns,end_ns,input,metadata)
                 VALUES(?1,?2,?3,1,'chat',1,2,?4,?5)",
                rusqlite::params![t, &sid(n).as_bytes()[..], (n == 2).then(|| sid(1).as_bytes().to_vec()), text, meta],
            )
            .unwrap();
        }
        for i in 0..versions {
            index(t, &format!("{text} versao{i}"));
        }
        index(t, &text);
    }
    if at > 8 {
        for sql in &schema::MIGRATIONS[8..at] {
            c.execute_batch(sql).unwrap();
        }
        c.execute_batch(
            "UPDATE traces SET withheld=1, name='invoke_agent', input=NULL, output=NULL WHERE tid=1;
             UPDATE observations SET input=NULL WHERE trace_tid=1;",
        )
        .unwrap();
        index(1, "invoke_agent");
    }
    c.pragma_update(None, "user_version", at as i64).unwrap();
}
fn bytes_have(dir: &std::path::Path, text: &str) -> Vec<String> {
    let mut hits = Vec::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        let b = std::fs::read(&p).unwrap();
        if b.windows(text.len()).any(|w| w.eq_ignore_ascii_case(text.as_bytes())) {
            hits.push(p.file_name().unwrap().to_string_lossy().into_owned());
        }
    }
    hits
}
fn chores(s: &Store) -> i64 {
    s.conn().query_row("SELECT COUNT(*) FROM chores", [], |r| r.get(0)).unwrap()
}

#[test]
fn no_old_version_of_an_index_line_outlives_the_migration() {
    // SQLite merges the segments now and then, and takes the old words out by itself: how many versions leave some is tried
    let mut in_segments = 0;
    for (at, others, versions) in (0..6).flat_map(|v| [(8, 0, v), (8, 30, v), (11, 0, v), (11, 30, v)]).chain([(8, 300, 4), (11, 300, 4)]) {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().join("train");
        base_with_versions(&dir, at, others, versions);
        if at == 11 {
            let c = rusqlite::Connection::open(dir.join("train.db")).unwrap();
            let lines: i64 = c
                .query_row("SELECT COUNT(*) FROM trace_fts WHERE trace_fts MATCH ?1", [MARK], |r| r.get(0))
                .unwrap();
            assert_eq!(lines, 0, "the index does not find it");
            let old: i64 = c
                .query_row("SELECT COUNT(*) FROM trace_fts_data WHERE instr(block, CAST(?1 AS BLOB))", [&MARK[1..]], |r| r.get(0))
                .unwrap();
            in_segments += old;
        }
        assert!(at == 11 || !bytes_have(&dir, MARK).is_empty(), "{at} {others}: the test can see it");
        let s = Store::open_with(&dir, indexed()).unwrap();
        assert_eq!(bytes_have(&dir, MARK), Vec::<String>::new(), "{at} {others}");
        assert_eq!((chores(&s), found(&s, "zqxlimpo"), found(&s, MARK)), (0, 1, 0));
        assert!(s.integrity_check().unwrap());
    }
    assert!(in_segments > 0, "no case left words in an old segment");
}

/// A reader in the way keeps the old pages in the WAL: the base works, and the next try takes them out.
#[test]
fn the_old_pages_leave_the_wal_when_the_reader_goes() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("train");
    base_with_versions(&dir, 11, 5, 4);
    let reader = rusqlite::Connection::open(dir.join("train.db")).unwrap();
    reader.execute_batch("BEGIN; SELECT COUNT(*) FROM traces;").unwrap();
    let _: i64 = reader.query_row("SELECT COUNT(*) FROM traces", [], |r| r.get(0)).unwrap();
    let s = Store::open_with(&dir, indexed()).unwrap();
    assert!(chores(&s) > 0 && !bytes_have(&dir, MARK).is_empty());
    reader.execute_batch("COMMIT").unwrap();
    drop(reader);
    drop(s);
    let s = Store::open_with(&dir, indexed()).unwrap();
    assert_eq!((chores(&s), bytes_have(&dir, MARK)), (0, vec![]));
}

/// Two processes open a base that has to be migrated, or that does not exist yet: both work.
#[test]
fn two_at_once_migrate_once() {
    for round in 0..12 {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().join("train");
        paths::ensure_private_dir(&dir).unwrap();
        let old = round % 3 != 0;
        if old {
            base_with_versions(&dir, if round % 3 == 1 { 8 } else { 11 }, 40, 4);
        }
        let gate = std::sync::Arc::new(std::sync::Barrier::new(3));
        let all: Vec<_> = (0..3)
            .map(|_| {
                let (dir, gate) = (dir.clone(), gate.clone());
                std::thread::spawn(move || {
                    gate.wait();
                    Store::open_with(&dir, indexed()).map(|s| s.schema_version().unwrap())
                })
            })
            .collect();
        for t in all {
            assert_eq!(t.join().unwrap().unwrap(), schema::MIGRATIONS.len() as i64, "round {round}");
        }
        let s = Store::open_with(&dir, indexed()).unwrap();
        assert!(s.integrity_check().unwrap());
        assert_eq!((chores(&s), bytes_have(&dir, MARK)), (0, vec![]), "round {round}");
        assert_eq!(found(&s, "zqxlimpo"), usize::from(old));
    }
}

/// The receiver ran for a month with nothing going on, so nothing was written down; a turn is cut, and the machine loses
/// power before the next minute.
#[test]
fn a_crash_after_hiding_does_not_make_the_grace_longer() {
    for by_ingest in [false, true] {
        let (d, mut s) = cut_turn(dead());
        pass(&mut s, 30 * GRACE_NS);
        s.sweep_open().unwrap();
        if by_ingest {
            pass(&mut s, GRACE_NS / 2);
            // another child starts the grace again
            let mut late = with_text(Some(T0 + 60), Some(MARK)).remove(1);
            late.obs.id = sid(9);
            send(&mut s, &[late], dead());
        }
        drop(s);
        let mut s = Store::open_with(&d.path().join("train"), indexed()).unwrap();
        pass(&mut s, GRACE_NS - 1);
        assert_eq!(s.erase_held().unwrap(), 0);
        pass(&mut s, 1);
        assert_eq!(s.erase_held().unwrap(), 1, "{by_ingest}");
        assert_eq!(in_files(&s, MARK), Vec::<String>::new());
    }
}

/// A base whose clock was behind (the version before wrote it only from time to time): what is written down is the least.
#[test]
fn the_clock_is_never_behind_what_was_hidden() {
    let (d, mut s) = cut_turn(dead());
    pass(&mut s, 30 * GRACE_NS);
    s.sweep_open().unwrap();
    s.conn().execute("UPDATE receiver_clock SET run_ns=5", []).unwrap();
    drop(s);
    let mut s = Store::open_with(&d.path().join("train"), indexed()).unwrap();
    pass(&mut s, GRACE_NS);
    assert_eq!(s.erase_held().unwrap(), 1);
}

fn sealed_with(s: &mut Store, items: &[Item<Approved>]) -> i64 {
    let ds = s.create_dataset("selado", DatasetKind::Eval, None).unwrap();
    let v = s.latest_version(ds.id).unwrap().id;
    s.freeze_version(v, items).unwrap();
    v
}
/// Runs SQL the triggers would refuse, as someone who edits the file would.
fn force(s: &Store, sql: &str) {
    s.conn()
        .execute_batch(&format!(
            "SAVEPOINT x; DROP TRIGGER dataset_items_sealed_upd; DROP TRIGGER dataset_items_approved_frozen; DROP TRIGGER dataset_items_sealed_del; DROP TRIGGER seal_items_upd; {sql}"
        ))
        .unwrap();
}
fn undo(s: &Store) {
    s.conn().execute_batch("ROLLBACK TO x; RELEASE x;").unwrap();
}

/// The text of a secret item leaves a sealed version too; the version still proves the rest, and says it is not whole.
#[test]
fn a_secret_item_leaves_its_sealed_version_empty_and_provable() {
    let (_d, mut s) = open();
    send(&mut s, &with_text(Some(T0 + 90), None), me());
    let mut other = with_text(Some(T0 + 90), None);
    other.iter_mut().for_each(|i| i.obs.trace_id = tid(2));
    send(&mut s, &other, me());
    let mut fine = item("fica", 2).to_record();
    fine.input = "pergunta limpa".into();
    let fine = Item::<Approved>::from_record(fine).unwrap();
    let v = sealed_with(&mut s, &[item("sai", 1), fine]);
    let hash = |s: &Store, id: &str| -> String {
        s.conn().query_row("SELECT row_hash FROM seal_items WHERE item_id=?1", [id], |r| r.get(0)).unwrap()
    };
    let before = hash(&s, "sai");
    assert!(!in_files(&s, MARK).is_empty());
    // nobody erases one whose turn had no secret
    let erase = "UPDATE dataset_items SET input='', expected_output=NULL, metadata=NULL, reject_reason=NULL, scrub_report='{}', approved_by='-'";
    assert!(s.conn().execute(&format!("{erase} WHERE id='fica'"), []).is_err());

    send(&mut s, &[secret(with_text(Some(T0 + 95), None).remove(0))], me());
    assert_eq!(in_files(&s, MARK), Vec::<String>::new());
    let (text, status): (String, String) = s
        .conn()
        .query_row("SELECT input, status FROM dataset_items WHERE id='sai'", [], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap();
    assert_eq!((text.as_str(), status.as_str(), hash(&s, "sai")), ("", "approved", before));
    s.verify_seal(v).unwrap();
    assert_eq!(s.item_records(v, None).unwrap().len(), 1);
    assert_eq!(s.withheld_items(v).unwrap()[0].id, "sai");

    // exactly that, and nothing else
    for sql in [
        "UPDATE dataset_items SET input='outra' WHERE id='sai'",
        "UPDATE dataset_items SET expected_output='outra' WHERE id='sai'",
        "UPDATE dataset_items SET status='rejected' WHERE id='sai'",
        "UPDATE dataset_items SET input='outra' WHERE id='fica'",
        "DELETE FROM dataset_items WHERE id='fica'",
        "INSERT INTO seal_items VALUES(1,'novo','0000000000000000000000000000000000000000000000000000000000000000')",
        "UPDATE seal_items SET row_hash='0000000000000000000000000000000000000000000000000000000000000000'",
        "DELETE FROM seal_items",
    ] {
        assert!(s.conn().execute_batch(sql).is_err(), "{sql}");
    }
    for sql in [
        "UPDATE dataset_items SET input='outra' WHERE id='sai'",
        "UPDATE dataset_items SET metadata='{\"a\":1}' WHERE id='sai'",
        "UPDATE dataset_items SET approved_by='outro' WHERE id='sai'",
        "UPDATE dataset_items SET input='outra' WHERE id='fica'",
        "DELETE FROM dataset_items WHERE id='fica'",
        "DELETE FROM dataset_items WHERE id='sai'",
        "UPDATE dataset_items SET input='', scrub_report='{}', approved_by='-' WHERE id='fica'",
        "DELETE FROM withheld_items",
    ] {
        force(&s, sql);
        assert!(matches!(s.verify_seal(v), Err(StoreError::Tampered(_))), "{sql}");
        undo(&s);
    }
    s.verify_seal(v).unwrap();

    // the trace goes (retention): the item stays out, and cannot come back under its id
    s.conn().execute("DELETE FROM traces WHERE id=?1", [&tid(1).as_bytes()[..]]).unwrap();
    assert_eq!(s.item_records(v, None).unwrap().len(), 1);
    s.verify_seal(v).unwrap();
    let ds = s.create_dataset("novo", DatasetKind::Sft, None).unwrap();
    let open = s.latest_version(ds.id).unwrap().id;
    assert!(s.save_approved(open, &item("sai", 1)).is_err());
}

/// A base of the version before kept the text of the sealed item: migration 12 takes it, and the version still verifies.
#[test]
fn the_migration_erases_the_sealed_items_of_secret_turns() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("train");
    let mut s = Store::open(&dir).unwrap();
    send(&mut s, &with_text(Some(T0 + 90), None), me());
    let v = sealed_with(&mut s, &[item("sai", 1)]);
    let mut torn = item("mexido", 9).to_record();
    torn.input = "pergunta original".into();
    let ds = s.create_dataset("outro", DatasetKind::Eval, None).unwrap();
    let t = s.latest_version(ds.id).unwrap().id;
    s.freeze_version(t, &[Item::<Approved>::from_record(torn).unwrap(), item("sai2", 1)]).unwrap();
    s.conn()
        .execute_batch(&format!(
            "UPDATE traces SET withheld=1;
             {UNDO_12} PRAGMA user_version=11;
             INSERT INTO withheld_items(item_id,version_id,status,ts_ns,reason) VALUES('sai',{v},'approved',5,'secret'),('sai2',{t},'approved',5,'secret');"
        ))
        .unwrap();
    // the trigger of then refused every change
    s.conn()
        .execute_batch(
            "DROP TRIGGER dataset_items_sealed_upd; DROP TRIGGER dataset_items_approved_frozen;
             UPDATE dataset_items SET input='pergunta trocada' WHERE id='mexido';
             CREATE TRIGGER dataset_items_approved_frozen BEFORE UPDATE ON dataset_items BEGIN SELECT 1; END;
             CREATE TRIGGER dataset_items_sealed_upd BEFORE UPDATE ON dataset_items
             WHEN (SELECT sealed FROM dataset_versions WHERE id = OLD.version_id) = 1
             BEGIN SELECT RAISE(ABORT, 'versão selada é imutável'); END;",
        )
        .unwrap();
    drop(s);
    assert!(!bytes_have(&dir, MARK).is_empty());
    let s = Store::open(&dir).unwrap();
    assert_eq!(bytes_have(&dir, MARK), Vec::<String>::new());
    s.verify_seal(v).unwrap();
    assert!(s.item_records(v, None).unwrap().is_empty());
    assert!(matches!(s.verify_seal(t), Err(StoreError::Tampered(_))), "one changed before is still refused");
}

/// A cut turn nobody swept (the receiver is off): the words in the place of names are not a way to find it, nor are they
/// said; the identifiers are.
#[test]
fn an_unswept_cut_turn_is_not_found_by_its_words() {
    let words = format!("abrir {MARK}");
    for (who, hits) in [(me(), 1), (dead(), 0)] {
        let (_d, mut s) = open();
        let mut child = with_text(Some(T0 + 50), None).remove(1);
        child.obs.tool_name = Some(words.clone());
        child.obs.model = Some(words.clone());
        let mut label = with_text(Some(T0 + 50), None).remove(1);
        label.obs.id = sid(7);
        label.obs.tool_name = Some("abrir_arquivo".into());
        send(&mut s, &[span(1, 1, None), child, label], who);
        let score = Score { name: words.clone(), comment: None, ..comment(1) };
        s.add_scores(&[score]).unwrap();
        let n = |f: TraceFilter| s.list_traces(&f, 9, None).unwrap().rows.len();
        assert_eq!(n(TraceFilter { tool: Some(words.clone()), ..Default::default() }), hits);
        assert_eq!(n(TraceFilter { model: Some(words.clone()), ..Default::default() }), hits);
        assert_eq!(n(TraceFilter { min_score: Some((words.clone(), 0.0)), ..Default::default() }), hits);
        assert_eq!(n(TraceFilter { tool: Some("abrir_arquivo".into()), ..Default::default() }), 1);
        // the totals of the filters, and what a query of the app selects
        for by in [GroupBy::Tool, GroupBy::Model] {
            assert!(!format!("{:?}", s.aggregate(by, None, None).unwrap()).contains(MARK));
        }
        let sql = format!(
            "SELECT group_concat({}) FROM observations o JOIN traces t ON t.tid=o.trace_tid",
            s.word_sql("t", "o.tool_name")
        );
        assert_eq!(s.conn().query_row(&sql, [], |r| r.get::<_, String>(0)).unwrap(), "abrir_arquivo");
        // it ended: everything is said
        send(&mut s, &[span(1, 1, Some(T0 + 90))], me());
        assert!(s.conn().query_row(&sql, [], |r| r.get::<_, String>(0)).unwrap().contains(MARK));
        assert!(format!("{:?}", s.aggregate(GroupBy::Tool, None, None).unwrap()).contains(MARK));
    }
}

/// The prompt text of a hidden turn is not in the table everything reads either.
#[test]
fn the_prompt_of_a_hidden_turn_is_out_of_the_table() {
    let body = |s: &Store| -> Option<String> {
        s.conn().query_row("SELECT MAX(body) FROM prompts", [], |r| r.get(0)).unwrap()
    };
    let (_d, mut s) = cut_turn(dead());
    assert!(s.prompt_texts(9).unwrap().is_empty(), "not swept yet");
    s.sweep_open().unwrap();
    assert_eq!(body(&s).as_deref(), Some(""));
    // the same text again, from a turn that ended: it is back; and gone when that one turns out to have a secret
    let mut other = with_text(Some(T0 + 90), None);
    other.iter_mut().for_each(|i| i.obs.trace_id = tid(2));
    send(&mut s, &other, me());
    assert_eq!(s.save_reported_prompts(&[reported(2, "p", 1)], &|t| t.to_owned()).unwrap().failed, 0);
    assert!(body(&s).unwrap().contains(MARK));
    assert_eq!(s.prompt_texts(9).unwrap().len(), 1);
    other[0].obs.metadata = serde_json::json!({"secret_in_context": true});
    send(&mut s, &other[..1], me());
    assert_eq!(body(&s).as_deref(), Some(""));
    // the end of the cut one brings it back
    let root = with_text(Some(T0 + 90), None).remove(0);
    send(&mut s, &[root], me());
    assert!(body(&s).unwrap().contains(MARK));
    assert_eq!(s.prompt_texts(9).unwrap().len(), 1);
    let held: i64 = s.conn().query_row("SELECT COUNT(*) FROM held_prompts", [], |r| r.get(0)).unwrap();
    assert_eq!(held, 0);

    // another turn, still whole, had sent another text under the same number: that does not keep this one
    let (_d, mut s) = cut_turn(dead());
    send(&mut s, &{ other[0].obs.metadata = serde_json::json!({}); other }, me());
    s.conn()
        .execute(
            "INSERT INTO prompt_sources(tid,name,version,digest,span)
               SELECT (SELECT tid FROM traces WHERE id=?1), name, version, x'00', span FROM prompt_sources",
            [&tid(2).as_bytes()[..]],
        )
        .unwrap();
    s.sweep_open().unwrap();
    assert_eq!(body(&s).as_deref(), Some(""));

    let (_d, mut s) = cut_turn(dead());
    s.sweep_open().unwrap();
    after_grace(&mut s);
    assert_eq!((body(&s), in_files(&s, MARK)), (None, vec![]));

    // the config that came with the text: read while the turn keeps its content, gone when that is cut or has a secret
    for cut in [true, false] {
        for typed in [false, true] {
            let (_d, mut s) = open_indexed();
            let mut items = with_text((!cut).then_some(T0 + 90), None);
            items[1] = with_text(Some(T0 + 50), None).remove(1);
            send(&mut s, &items, dead());
            s.save_reported_prompts(&[reported(1, "p", 1)], &|t| t.to_owned()).unwrap();
            s.conn().execute("UPDATE prompts SET config=?1, typed=?2", rusqlite::params![format!("{{\"x\":\"{OTHER}\"}}"), typed]).unwrap();
            let read = |s: &Store| format!("{:?}", s.prompt_texts_with_config(9).unwrap()).contains(OTHER);
            assert_eq!(read(&s), !cut);
            if cut {
                s.sweep_open().unwrap();
            } else {
                send(&mut s, &[secret(items[0].clone())], me());
            }
            assert!(!read(&s));
            s.checkpoint().unwrap();
            assert_eq!(in_files(&s, OTHER), Vec::<String>::new(), "{cut} {typed}");
        }
    }
}

/// The prompts that were hidden before there was a place for them.
#[test]
fn the_migration_hides_the_prompts_of_hidden_turns() {
    let (d, mut s) = cut_turn(dead());
    s.sweep_open().unwrap();
    s.conn()
        .execute_batch(&format!("UPDATE prompts SET body='modelo {MARK} 1'; {UNDO_12} PRAGMA user_version=11;"))
        .unwrap();
    drop(s);
    let mut s = Store::open_with(&d.path().join("train"), indexed()).unwrap();
    let body: String = s.conn().query_row("SELECT body FROM prompts", [], |r| r.get(0)).unwrap();
    assert_eq!(body, "");
    send(&mut s, &[with_text(Some(T0 + 90), None).remove(0)], me());
    assert!(s.prompt_texts(9).unwrap()[0].2.contains(MARK));
}

/// A turn hidden before migration 13 keeps what was left of its 24 h, and one the migration finds cut has them all.
#[test]
fn the_migration_keeps_the_grace_of_a_hidden_turn() {
    for hidden in [true, false] {
        let (d, mut s) = cut_turn(dead());
        pass(&mut s, 500 * GRACE_NS);
        s.sweep_open().unwrap();
        let clock = 500 * GRACE_NS + GRACE_NS / 2;
        let forget = if hidden { "" } else { "DELETE FROM held_traces;" };
        s.conn().execute_batch(&format!("UPDATE receiver_clock SET run_ns={clock}; {forget} {UNDO_12} PRAGMA user_version=11;")).unwrap();
        drop(s);
        let mut s = Store::open_with(&d.path().join("train"), indexed()).unwrap();
        s.erase_held().unwrap();
        let held = |s: &Store| -> i64 { s.conn().query_row("SELECT COUNT(*) FROM held_traces", [], |r| r.get(0)).unwrap() };
        assert_eq!(held(&s), 1);
        pass(&mut s, GRACE_NS / 2 + 60_000_000_000);
        s.erase_held().unwrap();
        assert_eq!(held(&s), i64::from(!hidden));
    }
}

/// Someone opens another root on a turn that has ended, and dies (or goes on): the turn is as it was.
#[test]
fn a_second_root_does_not_undo_a_finished_turn() {
    for who in [dead(), me()] {
        let (_d, mut s) = open_indexed();
        send(&mut s, &with_text(Some(T0 + 90), Some(MARK)), me());
        let whole = |s: &Store| {
            let d = detail(s, 1);
            assert_eq!(d.trace.name, format!("turno {MARK}"));
            assert_eq!(d.trace.output.as_deref(), Some(format!("resposta {MARK}").as_str()));
            assert_eq!(d.trace.tags, vec![MARK.to_owned()]);
            let first = d.observations.iter().find(|o| o.id == sid(2)).unwrap();
            assert!(first.output.as_deref().is_some_and(|x| x.contains(MARK)));
            assert_eq!(found(s, MARK), 1);
            let listed = s.list_traces(&TraceFilter::default(), 9, None).unwrap();
            assert!(listed.rows[0].name.contains(MARK));
        };
        let mut second = span(1, 1, None);
        second.obs.id = sid(8);
        send(&mut s, &[second], who);
        whole(&s);
        s.sweep_open().unwrap();
        whole(&s);
        pass(&mut s, SILENCE_ALIVE_NS + 1);
        s.sweep_open().unwrap();
        assert_eq!(stored_state(&s, 1), RunState::Done.code());
        after_grace(&mut s);
        whole(&s);
    }
    // the other way round nothing changes: the turn's own root, the first, was cut
    let (_d, mut s) = open_indexed();
    let gone = dead();
    send(&mut s, &[span(1, 1, None), with_text(Some(T0 + 50), Some(MARK)).remove(1)], gone);
    let mut second = span(1, 1, None);
    second.obs.id = sid(8);
    send(&mut s, &[second], gone);
    s.sweep_open().unwrap();
    hidden(&s);
}

/// A Langfuse file says it in many places: in the trace or in a span, in the flat key or inside `attributes`.
#[test]
fn a_langfuse_file_with_the_mark_anywhere_comes_without_content() {
    use serde_json::{json, Value};
    let file = |trace: &Value, span: &Value, batch: bool| {
        let body = json!({"id": tid(1).to_hex(), "name": format!("turno {MARK}"), "timestamp": "2026-01-01T00:00:00Z",
            "input": MARK, "output": MARK, "tags": [MARK], "metadata": trace});
        let obs = json!({"id": sid(2).to_hex(), "type": "GENERATION", "name": "c", "startTime": "2026-01-01T00:00:00Z",
            "endTime": "2026-01-01T00:00:01Z", "input": MARK, "metadata": span});
        let doc = if batch {
            let mut o = obs;
            o["traceId"] = json!(tid(1).to_hex());
            // the trace comes again, without the mark
            let mut again = body.clone();
            again["metadata"] = json!({});
            json!({"batch": [{"type": "trace-create", "body": body}, {"type": "generation-create", "body": o},
                             {"type": "trace-create", "body": again}]})
        } else {
            let mut t = body;
            t["observations"] = json!([obs]);
            json!({"traces": [t]})
        };
        doc.to_string().into_bytes()
    };
    let marks = [
        json!({"kalango.secret_in_context": true}),
        json!({"attributes": {"kalango.secret_in_context": true}}),
        json!({"attributes": {"kalango.secret_in_context": "sim"}}),
        json!({"attributes": {"kalango": {"x": 1}, "kalango.content.omitted": "secret_in_context"}}),
        json!({"attributes": [{"key": "kalango.secret_in_context", "value": {"boolValue": true}}]}),
        json!({"resourceAttributes": {"kalango.secret_in_context": 1}}),
        json!("{\"attributes\":{\"kalango.secret_in_context\":true}}"),
        json!({"kalango": {"metadata": {"secret_in_context": true}}}),
    ];
    let fine = [json!({}), json!({"attributes": {"kalango.secret_in_context": false}}), json!({"nota": "secret_in_context"})];
    for trust in [ImportTrust::External, ImportTrust::AsOwn] {
        for batch in [false, true] {
            let import = |trace: &Value, span: &Value| {
                let (d, mut s) = open_indexed();
                let st = s.import_bytes(&file(trace, span, batch), &ImportOptions { trust }).unwrap();
                assert_eq!(st.traces, 1);
                (d, s)
            };
            for m in &marks {
                for (t, o) in [(m, &fine[0]), (&fine[0], m)] {
                    let (_d, s) = import(t, o);
                    assert_eq!(in_files(&s, MARK), Vec::<String>::new(), "{t} {o} {batch}");
                    let held: i64 = s.conn().query_row("SELECT withheld FROM traces", [], |r| r.get(0)).unwrap();
                    assert_eq!(held, 1, "and what comes later too");
                }
            }
            for f in &fine {
                let (_d, s) = import(f, f);
                assert!(!in_files(&s, MARK).is_empty(), "{f} {batch}");
            }
        }
    }
}

/// A random source that gives the same numbers every time.
struct Dice(u64);
impl Dice {
    fn roll(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

/// What the rule says, in the simplest words: the root is the first one that arrived; a span is of the turn when its
/// parents, the ones that are here, lead to it; what is not when the turn is closed is out for good.
#[derive(Default)]
struct Model {
    spans: std::collections::HashMap<u8, (Option<u8>, bool)>,
    root: Option<u8>,
    out: std::collections::HashSet<u8>,
}
impl Model {
    fn arrive(&mut self, n: u8, parent: Option<u8>, ended: bool) {
        let s = self.spans.entry(n).or_insert((parent, false));
        s.1 |= ended;
        if parent.is_none() && self.root.is_none() {
            self.root = Some(n);
        }
    }
    fn ended(&self) -> bool {
        self.root.is_some_and(|r| self.spans[&r].1)
    }
    fn inside(&self, n: u8) -> bool {
        let mut at = n;
        for _ in 0..=self.spans.len() {
            match self.spans.get(&at) {
                Some(_) if self.out.contains(&at) => return false,
                Some(_) if Some(at) == self.root => return true,
                Some((Some(p), _)) => at = *p,
                _ => return false,
            }
        }
        false
    }
    fn close(&mut self) {
        if self.ended() {
            let out: Vec<u8> = self.spans.keys().copied().filter(|n| !self.inside(*n)).collect();
            self.out.extend(out);
        }
    }
    fn says(&self, n: u8) -> bool {
        self.ended() && self.spans[&n].1 && self.inside(n)
    }
}

/// Random trees (with more than one root, lost parents, rings, spans that never end), in a random order, cut in random
/// batches, with the sweep passing at any moment.
#[test]
fn any_order_of_arrival_ends_as_the_rule_says() {
    let word = |n: u8| format!("zqxspan{n}zqx");
    let mut dice = Dice(20261219);
    let (mut kept, mut left) = (0, 0);
    for case in 0..400 {
        let (_d, mut s) = open_indexed();
        refuse(&s);
        let mut m = Model::default();
        let count = 2 + dice.roll(7) as u8;
        // what is sent: the start of some spans, and the end of most
        let mut sent: Vec<(u8, Option<u8>, bool)> = Vec::new();
        for n in 1..=count {
            let parent = match dice.roll(10) {
                0 => None,
                _ if n == 1 => None,
                1 => Some(90),
                2 => Some(1 + dice.roll(u64::from(count)) as u8),
                _ => Some(1 + dice.roll(u64::from(n) - 1) as u8),
            };
            let ends = dice.roll(12) != 0;
            if !ends || dice.roll(3) == 0 {
                sent.push((n, parent, false));
            }
            if ends {
                sent.push((n, parent, true));
            }
        }
        for i in (1..sent.len()).rev() {
            sent.swap(i, dice.roll(i as u64 + 1) as usize);
        }
        let item = |&(n, parent, ended): &(u8, Option<u8>, bool)| {
            let mut i = span(1, if parent.is_none() { 1 } else { 2 }, ended.then_some(T0 + 90));
            (i.obs.id, i.obs.parent_id) = (sid(n), parent.map(sid));
            i.obs.output = Some(word(n));
            if let Some(r) = &mut i.root {
                (r.name, r.output) = (format!("turno {}", word(n)), Some(word(n)));
            }
            i
        };
        let mut at = 0;
        while at < sent.len() {
            let to = (at + 1 + dice.roll(4) as usize).min(sent.len());
            let mut batch: Vec<_> = sent[at..to].iter().map(item).collect();
            if dice.roll(3) == 0 {
                // one the base refuses changes nothing for the others
                let mut bad = item(&(80, Some(1), true));
                bad.obs.usage_in = 666;
                batch.insert(dice.roll(batch.len() as u64 + 1) as usize, bad);
            }
            send(&mut s, &batch, me());
            for &(n, parent, ended) in &sent[at..to] {
                m.arrive(n, parent, ended);
            }
            // meanwhile, only what is known to be of the turn is read
            for o in detail(&s, 1).observations {
                let n = o.id.as_bytes()[0];
                assert!(o.output.is_none() || m.inside(n), "{case}: {n} too early in {sent:?}");
                assert!(m.inside(n) || found(&s, &word(n)) == 0, "{case}: search {n} too early");
            }
            at = to;
            if dice.roll(4) == 0 || at == sent.len() {
                pass(&mut s, SILENCE_ALIVE_NS / 64 + 1);
                if at == sent.len() {
                    pass(&mut s, SILENCE_ALIVE_NS + 1);
                }
                s.sweep_open().unwrap();
                m.close();
            }
        }
        let d = detail(&s, 1);
        let outside = d.observations.iter().filter(|o| m.ended() && !m.inside(o.id.as_bytes()[0])).count();
        assert_eq!(d.outside(), outside, "{case} {sent:?}");
        for n in 1..=count {
            let o = d.observations.iter().find(|o| o.id == sid(n)).unwrap();
            let says = m.says(n);
            assert_eq!(o.output.as_deref() == Some(word(n).as_str()), says, "{case}: span {n} of {sent:?}");
            assert_eq!(found(&s, &word(n)), usize::from(says), "{case}: search {n}");
            if m.ended() && !says {
                assert!(!format!("{d:?}").contains(&word(n)), "{case}: {n}");
                assert_eq!(in_files(&s, &word(n)), Vec::<String>::new(), "{case}: span {n} of {sent:?}");
                left += 1;
            }
            kept += usize::from(says);
        }
        let root = m.root.filter(|_| m.ended());
        assert_eq!(d.trace.output, root.map(word), "{case}");
        assert_eq!(stored_state(&s, 1), if m.ended() { 0 } else { 2 }, "{case}");
    }
    assert!(kept > 500 && left > 150, "{kept} {left}");
}

const OTHER: &str = "zqxescondido";

fn with_id(mut i: IngestObs, n: u8) -> IngestObs {
    i.obs.id = sid(n);
    i
}
/// A finished turn (1, 2) and what is not of it: another root (8, ended), its child (5), and a span (6) whose parent (7)
/// never came.
fn two_roots() -> Vec<IngestObs> {
    let mut items = with_text(Some(T0 + 90), Some(MARK));
    for (n, parent) in [(8, None), (5, Some(8)), (6, Some(7))] {
        let mut i = with_text(Some(T0 + 60), Some(OTHER)).remove(usize::from(parent.is_some()));
        (i.obs.id, i.obs.parent_id) = (sid(n), parent.map(sid));
        i.obs.tool_name = Some(format!("abrir {OTHER}"));
        i.obs.model = Some(format!("o {OTHER}"));
        items.push(i);
    }
    items
}
fn first_is_whole(s: &Store) {
    let d = detail(s, 1);
    assert_eq!((d.trace.name.as_str(), d.trace.tags.as_slice()), (format!("turno {MARK}").as_str(), &[MARK.to_owned()][..]));
    assert_eq!(d.trace.output.as_deref(), Some(format!("resposta {MARK}").as_str()));
    for n in [1, 2] {
        let o = d.observations.iter().find(|o| o.id == sid(n)).unwrap();
        assert!(o.output.as_deref().is_some_and(|x| x.contains(MARK)), "{n}");
    }
    assert_eq!(found(s, MARK), 1);
}
/// No way of reading gives the words of the rest, by whatever name they are asked for.
fn rest_is_gone(s: &Store) {
    let d = detail(s, 1);
    assert_eq!(d.outside(), 3);
    let mut all = format!("{d:?} {:?}", s.list_traces(&TraceFilter::default(), 9, None).unwrap());
    for f in [Format::Jsonl, Format::Langfuse] {
        let mut out = Vec::new();
        s.export_to(f, &ExportOptions { include_content: true, ..Default::default() }, &mut out).unwrap();
        let out = String::from_utf8(out).unwrap();
        assert!(out.contains(MARK));
        all.push_str(&out);
    }
    all.push_str(&format!("{:?} {:?}", s.prompt_texts(9).unwrap(), s.aggregate(GroupBy::Tool, None, None).unwrap()));
    assert!(!all.contains(OTHER), "{all}");
    assert_eq!(found(s, OTHER), 0);
    for f in [
        TraceFilter { tool: Some(format!("abrir {OTHER}")), ..Default::default() },
        TraceFilter { model: Some(format!("o {OTHER}")), ..Default::default() },
        TraceFilter { tag: Some(OTHER.into()), ..Default::default() },
    ] {
        assert!(s.list_traces(&f, 9, None).unwrap().rows.is_empty());
    }
}
fn closed(s: &mut Store) {
    pass(s, SILENCE_ROOT_ENDED_NS + 1);
    s.sweep_open().unwrap();
}

/// The scores and the prompt of a span go with it, those of the turn stay, and a score that comes later is taken the same way.
#[test]
fn what_hangs_from_a_span_outside_the_turn_goes_with_it() {
    let score = |id: &str, span: Option<u8>, text: &str| Score {
        id: id.into(),
        observation_id: span.map(sid),
        comment: Some(text.into()),
        ..comment(1)
    };
    let prompt = |span: u8, version: i64, text: &str| train_store::registry::ReportedPrompt {
        span_id: sid(span),
        body: format!("modelo {text}"),
        ..reported(1, "p", version)
    };
    let (_d, mut s) = open_indexed();
    send(&mut s, &two_roots(), me());
    // the last is of a span nobody has seen
    let scores = [score("a", Some(5), OTHER), score("b", Some(2), MARK), score("c", None, MARK), score("d", Some(6), OTHER), score("e", Some(44), OTHER)];
    s.add_scores(&scores).unwrap();
    s.save_reported_prompts(&[prompt(5, 1, OTHER), prompt(2, 2, MARK), prompt(6, 3, OTHER)], &|t| t.to_owned()).unwrap();
    closed(&mut s);
    let check = |s: &Store| {
        first_is_whole(s);
        rest_is_gone(s);
        let comments: Vec<_> = detail(s, 1).scores.iter().filter_map(|c| c.comment.clone()).collect();
        assert_eq!(comments, [MARK, MARK]);
        assert_eq!(s.prompt_texts(9).unwrap(), [("p".into(), 2, format!("modelo {MARK}"))]);
        assert_eq!(in_files(s, OTHER), Vec::<String>::new());
    };
    check(&s);
    s.add_scores(&scores).unwrap();
    assert_eq!(in_files(&s, OTHER), Vec::<String>::new(), "at the entry, not at the next pass");
    s.save_reported_prompts(&[prompt(6, 3, OTHER)], &|t| t.to_owned()).unwrap();
    assert_eq!(in_files(&s, OTHER), Vec::<String>::new());
    send(&mut s, &two_roots()[2..], me());
    s.checkpoint().unwrap();
    check(&s);
    assert_eq!(stored_state(&s, 1), RunState::Done.code(), "sent again, it is still out");
}

/// While the turn is open its score may come before its span, and keeps its words.
#[test]
fn an_early_score_of_an_open_turn_keeps_its_words() {
    let (_d, mut s) = open_indexed();
    let first = with_text(None, Some(MARK)).remove(0);
    send(&mut s, std::slice::from_ref(&first), me());
    s.add_scores(&[Score { observation_id: Some(sid(2)), ..comment(1) }]).unwrap();
    send(&mut s, &[first], me());
    send(&mut s, &with_text(Some(T0 + 90), Some(MARK)), me());
    closed(&mut s);
    assert_eq!(detail(&s, 1).scores[0].comment, comment(1).comment);

    // the turn ends whole and its span never came: the words go with the batch that ended it
    let (_d, mut s) = open_indexed();
    send(&mut s, &with_text(None, Some(MARK)), me());
    s.add_scores(&[Score { observation_id: Some(sid(44)), comment: Some(OTHER.into()), ..comment(1) }]).unwrap();
    assert!(!in_files(&s, OTHER).is_empty());
    send(&mut s, &with_text(Some(T0 + 90), Some(MARK)), me());
    assert_eq!(stored_state(&s, 1), RunState::Done.code());
    let words: Option<String> = s.conn().query_row("SELECT comment FROM scores", [], |r| r.get(0)).unwrap();
    assert_eq!(words, None);
}

/// The person has the content in the search: also what a command that did not ask for it writes.
#[test]
fn the_search_the_person_chose_holds_for_whoever_opens_the_base() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("train");
    paths::ensure_private_dir(&dir).unwrap();
    for chose in [false, true] {
        std::fs::write(dir.join("config.json"), serde_json::json!({"index_content": chose}).to_string()).unwrap();
        let mut s = Store::open(&dir).unwrap();
        send(&mut s, &with_text(Some(T0 + 90), Some("zqxprocura")), me());
        assert_eq!(found(&s, "resposta zqxprocura"), usize::from(chose));
    }
}

/// The base is full in the middle of a batch: the batch is lost, and no span is blamed for it. What is said of a secret is not.
#[test]
fn a_full_base_is_not_the_fault_of_an_item() {
    let (_d, mut s) = open_indexed();
    send(&mut s, &with_text(Some(T0 + 90), Some(MARK)), me());
    let limit = |s: &Store, n: i64| {
        s.conn().query_row(&format!("PRAGMA max_page_count={n}"), [], |r| r.get::<_, i64>(0)).unwrap();
    };
    limit(&s, 1);
    let mut big = with_text(Some(T0 + 90), Some(OTHER));
    for i in &mut big {
        i.obs.trace_id = tid(2);
    }
    big[1].obs.output = Some("x".repeat(4 << 20));
    assert!(s.ingest(&big, &[]).is_err());
    assert!(s.ingest(&[secret(span(1, 3, Some(T0 + 90))), big[1].clone()], &[]).is_err());
    assert_eq!(s.totals().unwrap().traces, 1);
    limit(&s, 1 << 30);
    s.settle_secrets().unwrap();
    no_content(&s, 1);
    assert_eq!(s.ingest(&big, &[]).unwrap().rejected, 0);
}

/// A span set aside with its cut turn turns out to be of another root: the end of the turn does not bring it back.
#[test]
fn what_was_set_aside_and_is_outside_does_not_come_back() {
    let (_d, mut s) = open_indexed();
    let all = two_roots();
    let mut open = with_text(None, Some(MARK));
    open.push(all[3].clone());
    send(&mut s, &open, dead());
    s.sweep_open().unwrap();
    let held: i64 = s.conn().query_row("SELECT COUNT(*) FROM held_spans WHERE instr(body, ?1)", [OTHER], |r| r.get(0)).unwrap();
    assert_eq!(held, 1);
    send(&mut s, &all[..3], me());
    closed(&mut s);
    let d = detail(&s, 1);
    assert_eq!(d.outside(), 2);
    assert!(format!("{d:?}").contains(MARK));
    assert_eq!(in_files(&s, OTHER), Vec::<String>::new());
}

/// Over, and the receiver is off: what it has not looked at yet is not read either.
#[test]
fn a_closed_turn_nobody_swept_gives_only_what_is_of_it() {
    let (_d, mut s) = open_indexed();
    send(&mut s, &two_roots(), dead());
    s.add_scores(&[Score { observation_id: Some(sid(6)), comment: Some(OTHER.into()), ..comment(1) }]).unwrap();
    pass(&mut s, SILENCE_ROOT_ENDED_NS + 1);
    assert_eq!((stored_state(&s, 1), state(&s, 1)), (RunState::Running.code(), RunState::Done));
    let d = detail(&s, 1);
    assert_eq!(d.outside(), 3);
    assert!(format!("{d:?}").contains(MARK) && !format!("{d:?}").contains(OTHER));
    assert_eq!(found(&s, OTHER), 0);
}

/// A secret anywhere takes the whole trace: said by the turn after the other root came, or by a span of the other.
#[test]
fn a_secret_takes_both_roots() {
    for who in [0, 2, 4] {
        for swept in [false, true] {
            let (_d, mut s) = open_indexed();
            send(&mut s, &two_roots(), me());
            if swept {
                closed(&mut s);
            }
            let mut again = secret(two_roots()[who].clone());
            (again.obs.input, again.obs.output) = (None, None);
            send(&mut s, &[again], me());
            assert_eq!((in_files(&s, MARK), in_files(&s, OTHER)), (vec![], vec![]), "{who} {swept}");
            assert_eq!((found(&s, MARK), found(&s, OTHER)), (0, 0));
            let held: i64 = s.conn().query_row("SELECT withheld FROM traces", [], |r| r.get(0)).unwrap();
            assert_eq!(held, 1);
        }
    }
}

/// Two roots, a parent that is not there, a score of a missing span: under the old rules all of it was of the turn.
#[test]
fn the_migration_takes_nothing_from_a_turn_that_had_finished() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("train");
    paths::ensure_private_dir(&dir).unwrap();
    let path = dir.join("train.db");
    paths::create_private_file(&path).unwrap();
    let c = rusqlite::Connection::open(&path).unwrap();
    for sql in &schema::MIGRATIONS[..8] {
        c.execute_batch(sql).unwrap();
    }
    c.execute_batch(&format!(
        "PRAGMA user_version=8; INSERT INTO traces(tid,id,name,start_ns,end_ns,has_root,output) VALUES(1,x'{}','turno {MARK}',1,9,1,'{MARK}');
         INSERT INTO trace_fts(rowid,name,content_text) VALUES(1,'turno {MARK}','{MARK} {OTHER}');
         INSERT INTO scores(id,tid,obs_id,name,value_num,source,comment) VALUES('s',1,x'{}','n',1,'API','{OTHER}')",
        tid(1).to_hex(),
        sid(44).to_hex()
    ))
    .unwrap();
    // a root and its child; before them, another root with its own; and a chain from a parent that is not there
    for (n, parent, text) in [(8, None, OTHER), (9, Some(8), OTHER), (1, None, MARK), (2, Some(1), MARK), (3, Some(77), OTHER), (4, Some(3), OTHER), (5, Some(4), OTHER)] {
        c.execute(
            "INSERT INTO observations(trace_tid,id,parent_id,kind,name,start_ns,end_ns,output) VALUES(1,?1,?2,1,'n',1,2,?3)",
            rusqlite::params![&sid(n).as_bytes()[..], parent.map(|p: u8| sid(p).as_bytes().to_vec()), text],
        )
        .unwrap();
    }
    drop(c);
    let read = || Store::open_with(&dir, StoreOptions { read_only: true, ..Default::default() }).unwrap();
    let whole = |s: &Store| {
        let d = detail(s, 1);
        assert_eq!((d.outside(), d.observations.len()), (0, 7));
        assert!(d.observations.iter().all(|o| o.output.is_some()));
        assert_eq!(d.scores[0].comment.as_deref(), Some(OTHER), "of a span that is not there");
    };
    // the person had the content in the search, and whoever updates the base did not ask for it
    std::fs::write(dir.join("config.json"), serde_json::json!({"index_content": true}).to_string()).unwrap();
    let s = read();
    whole(&s);
    assert_eq!((found(&s, MARK), found(&s, OTHER)), (1, 1));
    drop(s);
    // something of it comes now, from a live process: that waits and leaves, what was there stays
    let mut s = Store::open_with(&dir, indexed()).unwrap();
    let mut late = with_text(Some(T0 + 60), Some("zqxtarde")).remove(1);
    (late.obs.id, late.obs.parent_id) = (sid(50), Some(sid(51)));
    send(&mut s, &[late], me());
    assert!(!format!("{:?}", detail(&s, 1)).contains("zqxtarde"));
    closed(&mut s);
    let d = detail(&s, 1);
    assert_eq!((d.outside(), d.observations.iter().filter(|o| o.output.is_some()).count()), (1, 7));
    assert_eq!(d.scores[0].comment.as_deref(), Some(OTHER));
    assert_eq!(in_files(&s, "zqxtarde"), Vec::<String>::new());
}

/// A file is complete: every observation at the top counts, and a parent that is not in it loses nothing.
#[test]
fn an_imported_trace_keeps_every_text() {
    for trust in [ImportTrust::External, ImportTrust::AsOwn] {
        for (parent, secret) in [(None, false), (Some("00f067aa0ba902ff"), false), (None, true)] {
            let ob = |id: u8, parent: Option<&str>| {
                serde_json::json!({"id": format!("00f067aa0ba902b{id}"), "type": "GENERATION", "name": "chat", "parentObservationId": parent,
                    "startTime": "2026-01-01T10:00:00Z", "endTime": "2026-01-01T10:00:05Z", "output": format!("{MARK} {id}"),
                    "metadata": {"secret_in_context": secret && id == 3}})
            };
            let file = serde_json::json!({"traces": [{"id": tid(1).to_hex(), "name": "conversa", "timestamp": "2026-01-01T10:00:00Z",
                "observations": [ob(1, parent), ob(2, None), ob(3, parent)],
                "scores": [{"id": "s", "name": "nota", "value": 1.0, "observationId": "00f067aa0ba902fe", "comment": MARK}]}]});
            let (_d, mut s) = open_indexed();
            for _ in 0..2 {
                assert_eq!(s.import_bytes(file.to_string().as_bytes(), &ImportOptions { trust }).unwrap().unfinished, 0);
                pass(&mut s, 30 * GRACE_NS);
                s.sweep_open().unwrap();
                s.erase_held().unwrap();
                let row = s.list_traces(&TraceFilter::default(), 9, None).unwrap().rows.remove(0);
                let d = s.get_trace(&row.id.to_hex()).unwrap().unwrap();
                let texts = d.observations.iter().filter(|o| o.output.is_some()).count();
                assert_eq!((d.row.state, texts, d.outside()), (RunState::Done, if secret { 0 } else { 3 }, 0));
                assert_eq!(d.scores[0].comment.is_some(), !secret);
                assert_eq!(found(&s, MARK), usize::from(!secret));
                assert_eq!(in_files(&s, MARK).is_empty(), secret);
            }
        }
    }
}

/// Sent again with a parent that does not exist, a span of the turn is still of the turn.
#[test]
fn a_span_sent_again_keeps_its_place() {
    let (_d, mut s) = open_indexed();
    let items = with_text(Some(T0 + 90), Some(MARK));
    send(&mut s, &items, me());
    let mut again = items[1].clone();
    again.obs.parent_id = Some(sid(77));
    send(&mut s, &[again], me());
    closed(&mut s);
    let d = detail(&s, 1);
    assert_eq!((d.outside(), d.observations.iter().filter(|o| o.output.is_some()).count()), (0, 2));
}

/// Numbers no call can have are not kept; one that is already in the base does not stop the sums.
#[test]
fn an_absurd_number_stops_nothing() {
    let (_d, mut s) = open();
    for n in [i64::MAX, i64::MIN, -1] {
        for cost in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e300] {
            let mut bad = with_text(Some(T0 + 90), None);
            for i in &mut bad {
                (i.obs.usage_in, i.obs.usage_out, i.obs.cost) = (n, n, cost);
                (i.obs.start_ns, i.obs.end_ns, i.obs.prompt_version) = (n, n, Some(n));
            }
            let scores = [
                Score { value: ScoreValue::Num(cost), ..comment(1) },
                Score { id: "t".into(), ts_ns: -1, ..comment(1) },
                Score { id: "bom".into(), ..comment(1) },
            ];
            let o = s.ingest(&bad, &scores).unwrap();
            assert_eq!((o.observations, o.scores, o.rejected), (2, 1, 2));
        }
    }
    let t = s.totals().unwrap();
    assert_eq!((t.tok_in, t.tok_out, t.cost), (0, 0, 0.0));
    assert!(t.first_ns > Some(0));
    // as main stored it
    send(&mut s, &[span(2, 1, Some(T0 + 90)), span(3, 1, Some(T0 + 90))], me());
    s.conn()
        .execute_batch(&format!("UPDATE observations SET usage_in={0}, start_ns={1}, end_ns={0}; UPDATE traces SET tok_in={0}", i64::MAX, i64::MIN))
        .unwrap();
    assert_eq!(s.totals().unwrap().tok_in, i64::MAX);
    for by in [GroupBy::Model, GroupBy::Tool, GroupBy::Day] {
        s.aggregate(by, None, None).unwrap();
    }
    send(&mut s, &with_text(Some(T0 + 90), None), me());
    detail(&s, 1);
}

/// A process of the version before that is still running does not write by its rules; what one did write is cleaned in the
/// next opening.
#[test]
fn who_does_not_know_the_rules_does_not_write() {
    let (d, mut s) = open_indexed();
    send(&mut s, &with_text(Some(T0 + 90), Some(MARK)), me());
    let old = rusqlite::Connection::open(s.path()).unwrap();
    for sql in [
        "INSERT INTO traces(id,start_ns,end_ns) VALUES(x'00',1,2)",
        "UPDATE traces SET run_state=2",
        "INSERT INTO observations(trace_tid,id,kind,name,start_ns,end_ns) VALUES(1,x'00',1,'n',1,2)",
        "INSERT INTO observations(trace_tid,id,kind,name,start_ns,end_ns) VALUES(1,x'0100000000000001',1,'n',1,2) ON CONFLICT(trace_tid,id) DO UPDATE SET name='x'",
        "UPDATE observations SET input='x'",
        "INSERT INTO scores(id,tid,name,comment) VALUES('x',1,'n','c')",
        "INSERT INTO prompts(name,version,kind,body) VALUES('x',1,'text','c')",
        "UPDATE dataset_items SET input='x'",
    ] {
        let e = old.execute_batch(sql).unwrap_err().to_string();
        assert!(e.contains("reinicie_o_processo_antigo"), "{sql}: {e}");
    }
    let n: i64 = old.query_row("SELECT COUNT(*) FROM observations", [], |r| r.get(0)).unwrap();
    assert_eq!(n, 2, "it can still read");
    drop(old);
    // a base where those triggers were not there yet: a secret, a turn without its end, a finished one with two roots
    for t in [2u8, 3, 4] {
        s.conn()
            .execute(
                "INSERT INTO traces(tid,id,name,start_ns,end_ns,has_root,run_state) VALUES(?1,?2,?3,1,2,?4,?5)",
                rusqlite::params![i64::from(t), &tid(t).as_bytes()[..], format!("turno {OTHER}"), t != 3, if t == 3 { 2 } else { 0 }],
            )
            .unwrap();
        for n in 1..=2u8 {
            let meta = (t == 2 && n == 2).then_some("{\"attrs\":{\"kalango.secret_in_context\":true}}");
            s.conn()
                .execute(
                    "INSERT INTO observations(trace_tid,id,parent_id,kind,name,start_ns,end_ns,output,metadata) VALUES(?1,?2,?3,1,'chat',1,2,?4,?5)",
                    rusqlite::params![i64::from(t), &sid(n).as_bytes()[..], (t == 3).then(|| sid(9).as_bytes().to_vec()), format!("{OTHER} {t}"), meta],
                )
                .unwrap();
        }
    }
    drop(s);
    for _ in 0..2 {
        let s = Store::open_with(&d.path().join("train"), indexed()).unwrap();
        let texts = |t: u8| detail(&s, t).observations.iter().filter(|o| o.output.is_some()).count();
        assert_eq!((texts(1), texts(2), texts(3), texts(4)), (2, 0, 0, 2));
        assert_eq!(detail(&s, 3).row.state, RunState::Interrupted);
        assert_eq!(in_files(&s, &format!("{OTHER} 2")), Vec::<String>::new());
        let left: i64 = s.conn().query_row("SELECT COUNT(*) FROM observations WHERE outside=4", [], |r| r.get(0)).unwrap();
        assert_eq!(left, 0);
        let cut: i64 = s.conn().query_row("SELECT COUNT(*) FROM observations WHERE trace_tid=3 AND output IS NOT NULL", [], |r| r.get(0)).unwrap();
        assert_eq!(cut, 0);
    }
}

/// The clean-up of migration 13 is part of it: if it fails, the base stays at 12.
#[test]
fn a_base_is_not_updated_without_being_cleaned() {
    let (d, mut s) = open_indexed();
    send(&mut s, &with_text(None, Some(MARK)), me());
    s.conn()
        .execute_batch(&format!(
            "{UNDO_12} PRAGMA user_version=11;
             CREATE TRIGGER nada BEFORE UPDATE ON observations BEGIN SELECT RAISE(ABORT, 'nada'); END;"
        ))
        .unwrap();
    drop(s);
    let dir = d.path().join("train");
    let at = || -> i64 {
        rusqlite::Connection::open(dir.join("train.db")).unwrap().query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap()
    };
    assert!(Store::open(&dir).is_err());
    assert_eq!(at(), 12);
}

/// By hand, an item of a sealed version does not leave it as if its turn had had a secret.
#[test]
fn a_sealed_item_taken_by_hand_is_not_a_withheld_one() {
    let (_d, mut s) = open();
    send(&mut s, &with_text(Some(T0 + 90), None), me());
    let v = sealed_with(&mut s, &[item("fica", 1), item("outro", 1)]);
    let note = |hash: &str| format!("INSERT INTO withheld_items(item_id,version_id,status,ts_ns,reason,row_hash) VALUES('fica',{v},'approved',1,'secret',{hash})");
    let real = format!("(SELECT row_hash FROM seal_items WHERE item_id='fica' AND version_id={v})");
    for sql in [note("NULL"), note("'x'"), note(&real)] {
        assert!(s.conn().execute_batch(&sql).is_err(), "{sql}");
    }
    s.verify_seal(v).unwrap();
    // also without the trigger: the hash has to be the one it was frozen with
    s.conn().execute_batch("DROP TRIGGER withheld_items_ins").unwrap();
    s.conn().execute_batch(&note("NULL")).unwrap();
    s.conn()
        .execute_batch("UPDATE dataset_items SET input='', expected_output=NULL, metadata=NULL, reject_reason=NULL, scrub_report='{}', approved_by='-' WHERE id='fica'")
        .unwrap();
    assert!(matches!(s.verify_seal(v), Err(StoreError::Tampered(_))));
    assert!(s.conn().execute_batch(&format!("UPDATE withheld_items SET row_hash={real}")).is_err());
}

/// The id of a score is words, and the trace already has a score whose id is the hash of those words.
#[test]
fn a_score_whose_hidden_id_is_taken_does_not_stop_the_batch() {
    let named = |id: &str, span: Option<u8>| Score { id: id.into(), observation_id: span.map(sid), ..comment(1) };
    let mut salt = None;
    for outside in [true, false] {
        let d = tempfile::tempdir().unwrap();
        let mut s = Store::open_with(&d.path().join("train"), indexed()).unwrap();
        let salted: Vec<u8> = s.conn().query_row("SELECT salt FROM import_salt", [], |r| r.get(0)).unwrap();
        let salt = salt.get_or_insert(salted);
        s.conn().execute("UPDATE import_salt SET salt=?1", [&*salt]).unwrap();
        // what the words become
        send(&mut s, &[secret(span(2, 1, Some(T0 + 90)))], me());
        s.add_scores(&[Score { trace_id: tid(2), ..named("duas palavras", None) }]).unwrap();
        let hash = detail(&s, 2).scores[0].id.clone();
        assert_ne!(hash, "duas palavras");

        if outside {
            send(&mut s, &two_roots()[..2], me());
            send(&mut s, &two_roots()[4..], me());
            s.add_scores(&[named(&hash, None), named("duas palavras", Some(6))]).unwrap();
            closed(&mut s);
            first_is_whole(&s);
        } else {
            send(&mut s, &with_text(None, None), dead());
            s.add_scores(&[named(&hash, None), named("duas palavras", None)]).unwrap();
            s.sweep_open().unwrap();
            hidden(&s);
        }
        let d = detail(&s, 1);
        assert_eq!(d.scores.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(), [hash.as_str()]);
    }
}

/// A score of another source with the same id is refused, and takes nothing of the one that waits with its turn.
#[test]
fn a_refused_score_does_not_touch_the_one_that_waits() {
    let (_d, mut s) = cut_turn(dead());
    let id = "c-1".to_owned();
    s.add_scores(&[Score { id: id.clone(), ..comment(1) }]).unwrap();
    s.sweep_open().unwrap();
    hidden(&s);
    s.add_scores(&[Score { id, source: ScoreSource::Api, comment: Some("outra".into()), ..comment(1) }]).unwrap();
    send(&mut s, &with_text(Some(T0 + 90), Some(MARK)), me());
    let d = detail(&s, 1);
    let c = d.scores.iter().find(|c| c.id == "c-1").unwrap();
    assert_eq!((c.comment.as_deref(), c.source), (Some(MARK), ScoreSource::Annotation));
}

/// What the base refuses is left out alone and counted; a fault of the base itself is still an error.
#[test]
fn a_bad_item_does_not_take_the_batch_with_it() {
    let (d, mut s) = open_indexed();
    s.conn()
        .execute_batch(
            "CREATE TRIGGER ruim BEFORE INSERT ON observations WHEN NEW.name='ruim' BEGIN SELECT RAISE(ABORT,'ruim'); END;
             CREATE TRIGGER nota BEFORE INSERT ON scores WHEN NEW.id='ruim' BEGIN SELECT RAISE(ABORT,'ruim'); END;",
        )
        .unwrap();
    for bad in 0..7usize {
        let t = 10 + bad as u8;
        let mut items: Vec<IngestObs> = (1..=7).map(|n| span(t, n, Some(T0 + 90))).collect();
        items[bad].obs.name = "ruim".into();
        let scores: Vec<Score> = ["a", "ruim", "b"].map(|id| Score { id: id.into(), ..comment(t) }).to_vec();
        // the second half came from another process
        let o = s.ingest_from(&items, &scores, &[(3, me()), (7, dead())]).unwrap();
        assert_eq!((o.observations, o.scores, o.rejected), (6, 2, 2), "{bad}");
        assert_eq!((detail(&s, t).observations.len(), detail(&s, t).scores.len()), (6, 2));
    }
    let dir = s.path().parent().unwrap().to_owned();
    drop(s);
    let mut s = Store::open_with(&dir, StoreOptions { read_only: true, ..indexed() }).unwrap();
    assert!(s.ingest(&[span(1, 1, Some(T0 + 90))], &[]).is_err());
    drop(d);
}

/// The base refuses a span with this number (the name of one of a secret turn is not the one that was sent).
fn refuse(s: &Store) {
    s.conn()
        .execute_batch("CREATE TRIGGER ruim BEFORE INSERT ON observations WHEN NEW.usage_in=666 BEGIN SELECT RAISE(ABORT,'ruim'); END;")
        .unwrap();
}

/// What a span the base refuses says of its turn still counts.
#[test]
fn what_a_refused_span_says_of_its_turn_counts() {
    // the secret is said by the refused one, in any place of the batch, or by another one
    for (bad, says) in [(0usize, 0usize), (3, 3), (6, 6), (0, 6), (6, 0), (2, 5)] {
        let (_d, mut s) = open_indexed();
        send(&mut s, &with_text(Some(T0 + 90), Some(MARK)), me());
        s.save_reported_prompts(&[reported(1, "p", 1)], &|t| t.to_owned()).unwrap();
        let mut items: Vec<IngestObs> = (3..=9).map(|n| with_id(with_text(Some(T0 + 90), Some(MARK)).remove(1), n)).collect();
        refuse(&s);
        items[bad].obs.usage_in = 666;
        items[says] = secret(items[says].clone());
        let o = s.ingest_from(&items, &[comment(1)], &[(7, me())]).unwrap();
        assert_eq!((o.observations, o.rejected), (6, 1));
        s.checkpoint().unwrap();
        assert_eq!(in_files(&s, MARK), Vec::<String>::new(), "{bad} {says}");
        assert!(s.prompt_texts(9).unwrap().is_empty());
    }
    // the only span of the turn there is: what comes after it
    let (_d, mut s) = open_indexed();
    let mut only = secret(with_text(Some(T0 + 90), Some(MARK)).remove(1));
    refuse(&s);
    only.obs.usage_in = 666;
    only.obs.provenance = Provenance::External(ExternalKind::Web);
    assert_eq!(s.ingest(&[only], &[]).unwrap().rejected, 1);
    assert_eq!(stored_state(&s, 1), RunState::Running.code(), "its root may still come");
    send(&mut s, &with_text(Some(T0 + 90), Some(MARK)), me());
    assert_eq!(in_files(&s, MARK), Vec::<String>::new());
    assert!(detail(&s, 1).trace.taint.contains(ExternalKind::Web));
}

/// The root was refused: the second one does not take its place.
#[test]
fn a_refused_root_is_still_the_root() {
    let (_d, mut s) = open_indexed();
    let mut items = two_roots();
    refuse(&s);
    items[0].obs.usage_in = 666;
    assert_eq!(s.ingest(&items, &[]).unwrap().rejected, 1);
    let d = detail(&s, 1);
    assert_eq!(d.outside(), 2);
    assert!(!format!("{d:?}").contains(OTHER));
    items[0].obs.usage_in = 0;
    send(&mut s, &items[..1], me());
    closed(&mut s);
    first_is_whole(&s);
    rest_is_gone(&s);
}

/// The batch could not be written: that a turn had a secret is not lost with it.
#[test]
fn a_lost_batch_still_says_who_had_a_secret() {
    let (_d, mut s) = open_indexed();
    send(&mut s, &with_text(Some(T0 + 90), Some(MARK)), me());
    let other = rusqlite::Connection::open(s.path()).unwrap();
    other.execute_batch("BEGIN IMMEDIATE").unwrap();
    s.conn().busy_timeout(std::time::Duration::ZERO).unwrap();
    let batch = [secret(with_text(Some(T0 + 95), None).remove(0)), secret(span(2, 1, Some(T0 + 90)))];
    assert!(s.ingest(&batch, &[]).is_err());
    other.execute_batch("ROLLBACK").unwrap();
    // any other batch
    send(&mut s, &[span(3, 1, Some(T0 + 90))], me());
    s.checkpoint().unwrap();
    assert_eq!(in_files(&s, MARK), Vec::<String>::new());
    let mut late = with_text(Some(T0 + 90), Some(MARK));
    late.iter_mut().for_each(|i| i.obs.trace_id = tid(2));
    send(&mut s, &late, me());
    assert_eq!(in_files(&s, MARK), Vec::<String>::new());
}

/// Hiding or erasing that fails is no fault of an item: nothing of the batch is written, and the caller knows.
#[test]
fn an_error_while_erasing_is_not_blamed_on_an_item() {
    let (_d, mut s) = open_indexed();
    send(&mut s, &with_text(Some(T0 + 90), Some(MARK)), me());
    s.conn()
        .execute_batch("CREATE TRIGGER falha BEFORE UPDATE OF withheld ON traces WHEN NEW.withheld=1 BEGIN SELECT RAISE(ABORT,'falha'); END;")
        .unwrap();
    let batch = [secret(with_text(Some(T0 + 95), None).remove(0)), span(2, 1, Some(T0 + 90))];
    assert!(s.ingest(&batch, &[]).is_err());
    let traces: i64 = s.conn().query_row("SELECT COUNT(*) FROM traces", [], |r| r.get(0)).unwrap();
    assert_eq!(traces, 1);
    s.conn().execute_batch("DROP TRIGGER falha").unwrap();
    send(&mut s, &batch[1..], me());
    s.checkpoint().unwrap();
    assert_eq!(in_files(&s, MARK), Vec::<String>::new());
}

/// A child that was interrupted does not keep the turn open, for nobody: the turn is done and its scores are decided.
#[test]
fn an_interrupted_child_does_not_keep_the_turn_open() {
    let (_d, mut s) = open_indexed();
    send(&mut s, &with_text(None, None), dead());
    s.sweep_open().unwrap();
    s.add_scores(&[Score { observation_id: Some(sid(44)), comment: Some(OTHER.into()), ..comment(1) }]).unwrap();
    let root = with_text(Some(T0 + 90), None).remove(0);
    send(&mut s, &[root], me());
    assert_eq!(stored_state(&s, 1), RunState::Done.code());
    s.checkpoint().unwrap();
    assert_eq!(in_files(&s, OTHER), Vec::<String>::new());
}

/// Until its parent comes, nobody reads what a span says: not in the trace, the lists, the search, the files, the prompts.
#[test]
fn a_span_that_waits_for_its_parent_is_not_read() {
    for open_root in [false, true] {
        let (_d, mut s) = open_indexed();
        let all = two_roots();
        let mut items = with_text((!open_root).then_some(T0 + 90), Some(MARK));
        items.push(all[4].clone());
        send(&mut s, &items, me());
        s.add_scores(&[Score { observation_id: Some(sid(6)), comment: Some(OTHER.into()), ..comment(1) }]).unwrap();
        let sent = train_store::registry::ReportedPrompt { span_id: sid(6), body: format!("modelo {OTHER}"), ..reported(1, "p", 3) };
        s.save_reported_prompts(&[sent], &|t| t.to_owned()).unwrap();
        // sent again, it still waits
        send(&mut s, &all[4..], me());
        let d = detail(&s, 1);
        assert_eq!((d.observations.len(), d.outside()), (3, 0), "its structure is there");
        let list = s.list_traces(&TraceFilter::default(), 9, None).unwrap();
        let mut seen = format!("{d:?} {list:?} {:?}", s.prompt_texts(9).unwrap());
        for f in [Format::Jsonl, Format::Langfuse] {
            let mut out = Vec::new();
            s.export_to(f, &ExportOptions { include_content: true, ..Default::default() }, &mut out).unwrap();
            seen += &String::from_utf8(out).unwrap();
        }
        assert!(!seen.contains(OTHER), "{seen}");
        assert_eq!(found(&s, OTHER), 0);
        let f = TraceFilter { tool: Some(format!("abrir {OTHER}")), ..Default::default() };
        assert!(s.list_traces(&f, 9, None).unwrap().rows.is_empty());
        let body: i64 = s.conn().query_row("SELECT COUNT(*) FROM prompts WHERE instr(body, ?1)", [OTHER], |r| r.get(0)).unwrap();
        assert_eq!(body, 0);

        // its parent comes, under the root
        let mut parent = with_id(with_text(Some(T0 + 90), Some(MARK)).remove(1), 7);
        parent.obs.parent_id = Some(sid(1));
        let mut rest = with_text(Some(T0 + 90), Some(MARK));
        rest.push(parent);
        send(&mut s, &rest, me());
        let d = detail(&s, 1);
        assert_eq!((d.row.state, d.outside()), (RunState::Done, 0));
        assert!(format!("{:?}", d.observations).contains(OTHER));
        assert_eq!(d.scores[0].comment.as_deref(), Some(OTHER));
        assert_eq!(found(&s, OTHER), 1);
        assert_eq!(s.prompt_texts(9).unwrap().len(), 1);
    }
}

/// A base that cannot be updated is not read as it is.
#[test]
fn a_base_that_cannot_be_updated_is_refused_with_a_clear_message() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("train");
    paths::ensure_private_dir(&dir).unwrap();
    let path = dir.join("train.db");
    paths::create_private_file(&path).unwrap();
    rusqlite::Connection::open(&path).unwrap().pragma_update(None, "user_version", 8).unwrap();
    let e = Store::open_with(&dir, StoreOptions { read_only: true, ..Default::default() }).err().unwrap();
    assert!(e.to_string().starts_with("o banco precisa ser atualizado: abra o Kalango Train"), "{e}");
    let newer = schema::MIGRATIONS.len() as i64 + 1;
    rusqlite::Connection::open(&path).unwrap().pragma_update(None, "user_version", newer).unwrap();
    for read_only in [true, false] {
        let e = Store::open_with(&dir, StoreOptions { read_only, ..Default::default() }).err().unwrap();
        assert!(matches!(e, StoreError::TooNew { .. }), "{e}");
    }
}
