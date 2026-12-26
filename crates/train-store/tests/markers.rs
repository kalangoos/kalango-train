//! Every text field of a trace, a span, a score and a dataset item is filled with words nobody else writes, and then they are
//! looked for: in the files, in every table and in every read. The records are written out field by field, so a new field
//! does not compile until it is filled here.
use serde_json::{json, Value};
use std::time::Duration;
use train_core::privacy::*;
use train_core::*;
use train_store::interop::{ExportOptions, Format};
use train_store::live::GRACE_NS;
use train_store::registry::ReportedPrompt;
use train_store::*;

const WORD: &str = "zqxmarca";

/// Hands out phrases: `zqxmarca7 da pessoa`.
#[derive(Default)]
struct Marks(usize);
impl Marks {
    fn one(&mut self) -> String {
        self.0 += 1;
        format!("{WORD}{} da pessoa", self.0)
    }
    fn some(&mut self) -> Option<String> {
        Some(self.one())
    }
}

fn tid() -> TraceId {
    TraceId::from_slice(&[7; 16]).unwrap()
}
fn sid(n: u8) -> SpanId {
    SpanId::from_slice(&[n; 8]).unwrap()
}

fn metadata(m: &mut Marks) -> Value {
    json!({"error_type": m.one(), "service": m.one(), "flow_id": m.one(), "result_omitted": m.one(), "x": m.one(),
        m.one(): true, "list": [m.one()], "tool_result_ids": [m.one()],
        "attrs": {"kalango.gate": m.one(), "kalango.content.length_bucket": m.one(), m.one(): 1}})
}

fn span(m: &mut Marks, n: u8, kind: ObsKind, state: SpanState) -> Observation {
    Observation {
        id: sid(n),
        trace_id: tid(),
        parent_id: (n > 1).then(|| sid(1)),
        kind,
        name: m.one(),
        start_ns: 1000 + i64::from(n),
        end_ns: 2000,
        model: m.some(),
        model_params: Some(json!({"temperature": 0.5, "stop": m.one(), m.one(): 1})),
        input: m.some(),
        output: m.some(),
        usage_in: 3,
        usage_out: 4,
        cost: 0.5,
        level: Level::Default,
        status_message: m.some(),
        finish_reason: m.some(),
        prompt_name: m.some(),
        prompt_version: Some(1),
        tool_name: m.some(),
        tool_level: m.some(),
        tool_read_only: Some(true),
        approval: Some(Approval::Approved),
        provenance: Provenance::User,
        taint: Taint::NONE,
        metadata: metadata(m),
        tool_call_id: m.some(),
        intro_taint: Taint::NONE,
        state,
    }
}

fn root(m: &mut Marks, state: SpanState) -> IngestObs {
    let obs = span(m, 1, ObsKind::Span, state);
    let fields = TraceFields {
        name: m.one(),
        session_id: m.some(),
        user_id: m.some(),
        agent_id: m.some(),
        tags: vec![m.one()],
        release: m.some(),
        version: m.some(),
        input: m.some(),
        output: m.some(),
        metadata: metadata(m),
    };
    IngestObs { obs, root: Some(fields) }
}

fn children(m: &mut Marks) -> Vec<IngestObs> {
    [(2, ObsKind::Generation), (3, ObsKind::Tool), (4, ObsKind::Event), (5, ObsKind::Agent)]
        .map(|(n, kind)| IngestObs { obs: span(m, n, kind, SpanState::Ended), root: None })
        .into()
}

fn scores(m: &mut Marks) -> Vec<Score> {
    [ScoreValue::Cat(m.one()), ScoreValue::Num(0.5), ScoreValue::Bool(true)]
        .map(|value| Score {
            id: m.one(),
            trace_id: tid(),
            observation_id: Some(sid(2)),
            name: m.one(),
            value,
            source: ScoreSource::Signal,
            comment: m.some(),
            ts_ns: 5,
        })
        .into()
}

fn secret(mut i: IngestObs) -> IngestObs {
    i.obs.metadata["secret_in_context"] = json!(true);
    i
}

fn open() -> (tempfile::TempDir, Store) {
    let d = tempfile::tempdir().unwrap();
    let o = StoreOptions { index_content: true, ..Default::default() };
    let s = Store::open_with(&d.path().join("t"), o).unwrap();
    (d, s)
}

fn export(s: &Store, fmt: Format, include_content: bool) -> String {
    let mut out = Vec::new();
    let o = ExportOptions { include_content, ..Default::default() };
    s.export_to(fmt, &o, &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

/// What every read says, and that no filter or search by any of the phrases finds the trace.
fn assert_not_read(s: &Store, last: usize) {
    let mut said = String::new();
    let mut add = |what: &str, text: String| {
        let at = text.find(WORD).unwrap_or(0);
        assert!(!text.contains(WORD), "{what}: {}", text.chars().skip(at.saturating_sub(120)).take(200).collect::<String>());
        said.push_str(&text);
    };
    let all = |f: TraceFilter| s.list_traces(&f, 10, None).unwrap().rows;
    add("list", format!("{:?}", all(TraceFilter::default())));
    add("trace", format!("{:?}", s.get_trace(&tid().to_hex()).unwrap().unwrap()));
    add("sessions", format!("{:?}", s.list_sessions(10).unwrap()));
    add("prompts", format!("{:?}", s.prompt_texts(10).unwrap()));
    for by in [GroupBy::Model, GroupBy::Tool, GroupBy::Day] {
        add("aggregate", format!("{:?}", s.aggregate(by, None, None).unwrap()));
    }
    for fmt in [Format::Jsonl, Format::Langfuse] {
        for content in [false, true] {
            add("export", export(s, fmt, content));
        }
    }
    assert!(said.contains(&tid().to_hex()), "the structure is still there");
    for n in 1..=last {
        let v = Some(format!("{WORD}{n} da pessoa"));
        let d = TraceFilter::default;
        for f in [
            TraceFilter { text: v.clone(), ..d() },
            TraceFilter { text: Some(format!("{WORD}{n}")), ..d() },
            TraceFilter { tag: v.clone(), ..d() },
            TraceFilter { tool: v.clone(), ..d() },
            TraceFilter { model: v.clone(), ..d() },
            TraceFilter { session: v.clone(), ..d() },
            TraceFilter { agent: v.clone(), ..d() },
            TraceFilter { min_score: Some((v.clone().unwrap(), 0.0)), ..d() },
        ] {
            assert!(all(f.clone()).is_empty(), "{f:?}");
        }
    }
}

/// Every text of every table but `except`: what any query, also one nobody wrote yet, can find.
fn assert_not_in_tables(s: &Store, except: &[&str]) {
    let c = s.conn();
    let mut q = c.prepare("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'trace_fts_%'").unwrap();
    let tables: Vec<String> = q.query_map([], |r| r.get(0)).unwrap().collect::<std::result::Result<_, _>>().unwrap();
    assert!(tables.len() > 15);
    for t in tables.iter().filter(|t| !except.contains(&t.as_str())) {
        let mut q = c.prepare(&format!("SELECT * FROM {t}")).unwrap();
        let cols = q.column_count();
        let mut rows = q.query([]).unwrap();
        while let Some(r) = rows.next().unwrap() {
            for i in 0..cols {
                let v = format!("{:?}", r.get_ref(i).unwrap());
                let text = r.get_ref(i).unwrap().as_bytes_or_null().ok().flatten().map(String::from_utf8_lossy);
                assert!(!text.is_some_and(|x| x.contains(WORD)), "{t}, column {i}: {v}");
            }
        }
    }
}

fn assert_not_in_files(d: &tempfile::TempDir, s: &Store) {
    s.checkpoint().unwrap();
    for f in std::fs::read_dir(d.path().join("t")).unwrap() {
        let p = f.unwrap().path();
        let b = std::fs::read(&p).unwrap();
        let at = b.windows(WORD.len()).position(|w| w == WORD.as_bytes());
        assert!(at.is_none(), "{p:?}: {}", String::from_utf8_lossy(&b[at.unwrap()..][..60]));
    }
}

fn prompt(m: &mut Marks) -> ReportedPrompt {
    ReportedPrompt { trace_id: tid(), span_id: sid(1), name: m.one(), version: 1, body: m.one() }
}

#[test]
fn a_secret_leaves_no_word_of_the_turn_in_any_order() {
    for order in 0..3 {
        let (d, mut s) = open();
        let mut m = Marks::default();
        let (kids, marks) = (children(&mut m), scores(&mut m));
        let root = secret(root(&mut m, SpanState::Ended));
        let p = prompt(&mut m);
        match order {
            // the secret comes last, first, or with everything
            0 => {
                s.ingest(&kids, &marks).unwrap();
                s.save_reported_prompts(&[p], &|t| t.to_owned()).unwrap();
                s.ingest(&[root], &[]).unwrap();
            }
            1 => {
                s.ingest(&[root], &[]).unwrap();
                s.ingest(&kids, &marks).unwrap();
                s.save_reported_prompts(&[p], &|t| t.to_owned()).unwrap();
            }
            _ => {
                s.ingest(&[kids, vec![root]].concat(), &marks).unwrap();
                s.save_reported_prompts(&[p], &|t| t.to_owned()).unwrap();
            }
        }
        assert_not_read(&s, m.0);
        assert_not_in_tables(&s, &[]);
        assert_not_in_files(&d, &s);
    }
}

/// The session and the user are only ever ids; the agent may be a name the person gave, readable while the turn's content is.
#[test]
fn the_ids_of_a_turn_without_a_secret_hold_no_words_either() {
    use train_store::ids::is_hash;
    let ids = |s: &Store| {
        let t = s.get_trace(&tid().to_hex()).unwrap().unwrap().trace;
        [t.session_id, t.user_id, t.agent_id].map(|x| is_hash(&x.unwrap()))
    };
    let (d, mut s) = open();
    s.ingest(&[root(&mut Marks::default(), SpanState::Open)], &[]).unwrap();
    assert_eq!(ids(&s), [true, true, true], "it has not ended");
    assert_not_in_tables(&s, &[]);
    assert_not_in_files(&d, &s);
    let (d, mut s) = open();
    let mut m = Marks::default();
    s.ingest(&[root(&mut m, SpanState::Ended)], &[]).unwrap();
    assert_eq!(ids(&s), [true, true, false]);
    s.ingest(&[secret(children(&mut m).remove(0))], &[]).unwrap();
    assert_eq!(ids(&s), [true, true, true]);
    assert_not_read(&s, m.0);
    assert_not_in_tables(&s, &[]);
    assert_not_in_files(&d, &s);
}

#[test]
fn a_cut_turn_is_hidden_from_every_read_and_then_gone() {
    let (d, mut s) = open();
    let mut m = Marks::default();
    let dead = Some(Emitter { pid: 1, start: 0 });
    let first = [vec![root(&mut m, SpanState::Open)], children(&mut m)].concat();
    let n = first.len();
    s.ingest_from(&first, &scores(&mut m), &[(n, dead)]).unwrap();
    s.save_reported_prompts(&[prompt(&mut m)], &|t| t.to_owned()).unwrap();
    assert_eq!(s.sweep_open().unwrap(), 1);
    let held = ["held_spans", "held_scores", "held_prompts", "prompts", "prompt_sources"];
    assert_not_read(&s, m.0);
    assert_not_in_tables(&s, &held);
    // more of it arrives while it is hidden
    let mut late = children(&mut m).remove(0);
    late.obs.id = sid(9);
    let mut mark = scores(&mut m).remove(0);
    mark.observation_id = None;
    s.ingest(&[late], &[mark]).unwrap();
    assert_not_read(&s, m.0);
    assert_not_in_tables(&s, &held);
    // and it goes on: a new step starts, next to one that ended
    let mut steps = children(&mut m);
    (steps[0].obs.id, steps[0].obs.state, steps[1].obs.id) = (sid(10), SpanState::Open, sid(11));
    s.ingest(&steps[..2], &[]).unwrap();
    assert_eq!(s.get_trace(&tid().to_hex()).unwrap().unwrap().row.state, RunState::Running);
    assert_not_read(&s, m.0);
    assert_not_in_tables(&s, &held);
    s.sweep_open().unwrap();
    s.advance_run_clock(Duration::from_nanos(GRACE_NS as u64 * 2));
    s.sweep_open().unwrap();
    s.advance_run_clock(Duration::from_nanos(GRACE_NS as u64 + 1));
    assert_eq!(s.erase_held().unwrap(), 1);
    assert_not_read(&s, m.0);
    assert_not_in_tables(&s, &[]);
    assert_not_in_files(&d, &s);
}

/// Hidden and brought back, a turn is what it would be without the cut, down to the last field.
#[test]
fn the_real_end_brings_every_field_back() {
    let seen = |cut: bool| {
        let (_d, mut s) = open();
        let mut m = Marks::default();
        let first = [vec![root(&mut m, SpanState::Open)], children(&mut m)].concat();
        let who = cut.then_some(Emitter { pid: 1, start: 0 });
        s.ingest_from(&first, &scores(&mut m), &[(first.len(), who)]).unwrap();
        s.save_reported_prompts(&[prompt(&mut m)], &|t| t.to_owned()).unwrap();
        assert_eq!(s.sweep_open().unwrap(), usize::from(cut));
        // one span is sent again and one score is given again while it is hidden: the new ones count
        let mut again = children(&mut m).remove(1);
        again.obs.output = None;
        let mut score = scores(&mut Marks(first_score_mark())).remove(0);
        score.comment = None;
        s.ingest(&[again], &[score]).unwrap();
        s.ingest(&[root(&mut m, SpanState::Ended)], &[]).unwrap();
        let d = s.get_trace(&tid().to_hex()).unwrap().unwrap();
        assert_eq!(d.row.state, RunState::Done);
        assert!(d.observations.iter().all(|o| o.input.is_some()));
        let left: i64 = s
            .conn()
            .query_row("SELECT (SELECT COUNT(*) FROM held_spans)+(SELECT COUNT(*) FROM held_scores)", [], |r| r.get(0))
            .unwrap();
        assert_eq!(left, 0);
        let found = |f: TraceFilter| s.list_traces(&f, 9, None).unwrap().rows.len();
        assert_eq!(found(TraceFilter { tool: d.observations[1].tool_name.clone(), ..Default::default() }), 1);
        let json = |v: Value| serde_json::to_string_pretty(&v).unwrap();
        (
            json(json!([d, s.prompt_texts(9).unwrap(), s.aggregate(GroupBy::Model, None, None).unwrap()])),
            export(&s, Format::Jsonl, true),
        )
    };
    // the hash of the session has the key of each base
    let same = |t: String| {
        let mut t = t;
        while let Some(i) = t.find("\"id-") {
            t.replace_range(i..i + 21, "\"ID\"");
        }
        t
    };
    let (a, b) = (seen(false), seen(true));
    assert_eq!(same(a.0), same(b.0));
    assert_eq!(same(a.1), same(b.1));
}

/// The marks used before the first score in [`the_real_end_brings_every_field_back`].
fn first_score_mark() -> usize {
    let mut m = Marks::default();
    root(&mut m, SpanState::Open);
    children(&mut m);
    m.0
}

#[test]
fn no_word_leaves_in_an_export_without_content() {
    struct Same(Vec<String>);
    impl Scrubber for Same {
        fn version(&self) -> String {
            self.0[0].clone()
        }
        fn detectors(&self) -> Vec<String> {
            vec![self.0[1].clone()]
        }
        fn scrub(&self, t: &str) -> (String, u32) {
            (t.to_owned(), 0)
        }
    }
    let (_d, mut s) = open();
    let mut m = Marks::default();
    let items = [children(&mut m), vec![root(&mut m, SpanState::Ended)]].concat();
    s.ingest(&items, &scores(&mut m)).unwrap();
    let ds = s.create_dataset(&m.one(), DatasetKind::Sft, Some(&m.one())).unwrap();
    let v = s.latest_version(ds.id).unwrap();
    let item = Item::<Candidate>::new(
        ItemMeta {
            id: m.one(),
            source_trace: Some(tid()),
            source_obs: Some(sid(2)),
            provenance: Provenance::User,
            taint: Taint::NONE,
            split: m.some(),
        },
        ItemContent {
            input: "pergunta aprovada".into(),
            expected_output: Some("resposta aprovada".into()),
            metadata: metadata(&mut m),
        },
    )
    .scrub(&Same(vec![m.one(), m.one()]), 1)
    .unwrap()
    .approve(
        PersonApproval::for_tests(&m.one(), 1, ApprovalOrigin::Ui).unwrap(),
        TaintDecision::Exclude,
    )
    .unwrap();
    s.save_approved(v.id, &item).unwrap();
    for fmt in [Format::Jsonl, Format::Langfuse] {
        let t = export(&s, fmt, false);
        let at = t.find(WORD);
        assert!(at.is_none(), "{fmt:?}: {}", &t[at.unwrap().saturating_sub(60)..][..120]);
        assert!(t.contains("pergunta aprovada") && t.contains("resposta aprovada") && t.contains("dataset-1"));
        // the test does see what it looks for
        assert!(export(&s, fmt, true).contains(WORD));
    }
}
