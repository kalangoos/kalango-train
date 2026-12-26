//! The prompt versions and the scores given by hand. Invented data.

use train_core::{ObsKind, Observation, ScoreSource, ScoreValue, SpanId, TraceId};
use train_store::registry::{Refused, ReportedPrompt, ScoreKind};
use train_store::{IngestObs, RetentionPolicy, Store, StoreError, TraceFields};

const T0: i64 = 1_760_000_000_000_000_000;

fn open() -> (tempfile::TempDir, Store) {
    let d = tempfile::tempdir().unwrap();
    let s = Store::open(&d.path().join("train")).unwrap();
    (d, s)
}
fn tid(n: u8) -> TraceId {
    TraceId::from_slice(&[n; 16]).unwrap()
}
/// A call of the agent with the prompt it used.
fn call(s: &mut Store, n: u8, name: &str, version: i64) {
    let id = SpanId::from_slice(&[n; 8]).unwrap();
    let mut obs = Observation::new(tid(n), id, ObsKind::Generation, "chat");
    (obs.start_ns, obs.end_ns) = (T0, T0 + 10);
    obs.prompt_name = Some(name.into());
    obs.prompt_version = Some(version);
    let root = Some(TraceFields::default());
    s.ingest(&[IngestObs { obs, root }], &[]).unwrap();
}
fn report(s: &mut Store, name: &str, version: i64, body: &str) -> usize {
    report_from(s, version as u8, name, version, body)
}
fn report_from(s: &mut Store, turn: u8, name: &str, version: i64, body: &str) -> usize {
    let p = ReportedPrompt { trace_id: tid(turn), span_id: SpanId::from_slice(&[turn; 8]).unwrap(), name: name.into(), version, body: body.into() };
    s.save_reported_prompts(&[p], &scrub).unwrap().new
}
/// Stands in for the scrubber of `train-curate`, which is above this crate.
fn scrub(t: &str) -> String {
    t.replace("ana@exemplo.com", "<EMAIL_1>")
}
fn versions(s: &Store) -> Vec<(i64, String, String)> {
    let mut st = s
        .conn()
        .prepare("SELECT version, body, origin FROM prompts ORDER BY name, version")
        .unwrap();
    let r = st.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).unwrap();
    r.map(|x| x.unwrap()).collect()
}
fn v(n: i64, body: &str, origin: &str) -> (i64, String, String) {
    (n, body.into(), origin.into())
}
fn why<T: std::fmt::Debug>(r: train_store::Result<T>) -> Refused {
    match r.unwrap_err() {
        StoreError::Refused(x) => x,
        other => panic!("{other}"),
    }
}

#[test]
fn a_new_version_is_a_draft_scrubbed_and_numbered_after_the_agents() {
    let (_d, mut s) = open();
    call(&mut s, 7, "Sistema", 7);
    assert_eq!(report(&mut s, "Sistema", 7, "Você ajuda ana@exemplo.com."), 1);
    assert_eq!(report(&mut s, "Sistema", 7, "outro texto"), 0, "a version's text does not change");
    let got = s.save_prompt_version(" Sistema ", "Você ajuda.\nPeça a ana@exemplo.com.", &scrub);
    assert_eq!(got.unwrap(), ("Sistema".to_owned(), 8));
    assert_eq!(
        versions(&s),
        [
            v(7, "Você ajuda <EMAIL_1>.", "agent"),
            v(8, "Você ajuda.\nPeça a <EMAIL_1>.", "person")
        ]
    );
    // a name only the calls know, without any text kept
    call(&mut s, 2, "Ferramentas", 4);
    assert_eq!(s.save_prompt_version("Ferramentas", "ls", &scrub).unwrap().1, 5);
    // and a new one
    let new = s.save_prompt_version("Para  ana@exemplo.com", "x", &scrub).unwrap();
    assert_eq!(new, ("Para <EMAIL_1>".to_owned(), 1));

    assert_eq!(why(s.save_prompt_version("Sistema", " \n", &scrub)), Refused::EmptyText);
    assert_eq!(why(s.save_prompt_version(" ", "x", &scrub)), Refused::Name);
    assert_eq!(why(s.save_prompt_version("Sistema", "Você ajuda ana@exemplo.com.", &scrub)), Refused::SameText);
    assert_eq!(why(s.save_prompt_version("Sistema", &"x".repeat(70_000), &scrub)), Refused::LongText);
}

#[test]
fn a_draft_never_passes_for_the_version_the_agent_uses() {
    let (_d, mut s) = open();
    call(&mut s, 7, "Sistema", 7);
    s.save_prompt_version("Sistema", "rascunho", &scrub).unwrap();
    // the agent comes out with its own 8, without saying the text
    call(&mut s, 2, "Sistema", 8);
    assert_eq!(versions(&s), [v(9, "rascunho", "person")]);
    // now with a text, over the number the draft has
    call(&mut s, 9, "Sistema", 9);
    report(&mut s, "Sistema", 9, "do agente");
    assert_eq!(versions(&s), [v(9, "do agente", "agent"), v(10, "rascunho", "person")]);
    // the agent took the draft up: one version, the agent's
    call(&mut s, 10, "Sistema", 10);
    report(&mut s, "Sistema", 10, "rascunho");
    assert_eq!(versions(&s), [v(9, "do agente", "agent"), v(10, "rascunho", "agent")]);
}

#[test]
fn the_agents_texts_leave_with_their_traces_and_the_drafts_stay() {
    let (_d, mut s) = open();
    call(&mut s, 7, "Sistema", 7);
    report(&mut s, "Sistema", 7, "do agente");
    s.save_prompt_version("Sistema", "rascunho", &scrub).unwrap();
    let keep = RetentionPolicy { max_age_days: 30, max_bytes: None };
    s.run_retention(&keep, T0 + 1000).unwrap();
    assert_eq!(versions(&s).len(), 2, "its trace is still here");
    s.run_retention(&keep, i64::MAX).unwrap();
    assert_eq!(versions(&s), [v(8, "rascunho", "person")]);
}

#[test]
fn a_score_is_defined_given_replaced_and_taken_back() {
    let (_d, mut s) = open();
    call(&mut s, 7, "Sistema", 7);
    let num = ScoreKind::Num { min: 0.0, max: 5.0 };
    s.create_score_def("  clareza ", num.clone(), &scrub).unwrap();
    let cats = ["bom", " ruim", "bom", ""].map(String::from).to_vec();
    s.create_score_def("tom", ScoreKind::Cat(cats), &scrub).unwrap();
    s.create_score_def("correto", ScoreKind::Bool, &scrub).unwrap();
    let defs = s.score_defs().unwrap();
    assert_eq!(defs.iter().map(|d| d.name.as_str()).collect::<Vec<_>>(), ["clareza", "correto", "tom"]);
    assert_eq!(defs[2].kind, ScoreKind::Cat(vec!["bom".into(), "ruim".into()]));

    let mut create = |n: &str, k: ScoreKind| why(s.create_score_def(n, k, &scrub));
    assert_eq!(create("Clareza", ScoreKind::Bool), Refused::Taken);
    assert_eq!(create("Approval", ScoreKind::Bool), Refused::Reserved);
    assert_eq!(create(" ", ScoreKind::Bool), Refused::Name);
    assert_eq!(create("a", ScoreKind::Num { min: 1.0, max: 1.0 }), Refused::Range);
    assert_eq!(create("a", ScoreKind::Num { min: 0.0, max: f64::NAN }), Refused::Range);
    assert_eq!(create("a", ScoreKind::Cat(vec!["um".into(), "um ".into()])), Refused::Categories);

    let scores = |s: &Store| {
        let t = s.get_trace(&tid(7).to_hex()).unwrap().unwrap();
        t.scores.into_iter().map(|x| (x.name, x.value, x.source)).collect::<Vec<_>>()
    };
    let by_hand = |n: &str, v: ScoreValue| (n.to_owned(), v, ScoreSource::Annotation);
    s.give_score(&tid(7), "clareza", Some(&ScoreValue::Num(4.0))).unwrap();
    s.give_score(&tid(7), "clareza", Some(&ScoreValue::Num(2.5))).unwrap();
    assert_eq!(scores(&s), [by_hand("clareza", ScoreValue::Num(2.5))]);
    s.give_score(&tid(7), "tom", Some(&ScoreValue::Cat("ruim".into()))).unwrap();
    s.give_score(&tid(7), "clareza", None).unwrap();
    assert_eq!(scores(&s), [by_hand("tom", ScoreValue::Cat("ruim".into()))]);

    for (name, bad) in [
        ("clareza", ScoreValue::Num(5.1)),
        ("clareza", ScoreValue::Num(f64::NAN)),
        ("clareza", ScoreValue::Bool(true)),
        ("tom", ScoreValue::Cat("outro".into())),
    ] {
        assert_eq!(why(s.give_score(&tid(7), name, Some(&bad))), Refused::Value);
    }
    let yes = ScoreValue::Bool(true);
    assert_eq!(why(s.give_score(&tid(99), "correto", Some(&yes))), Refused::Gone);
    assert_eq!(why(s.give_score(&tid(7), "approval", Some(&yes))), Refused::Gone);
}

/// Half an e-mail at a cut is not one any scrubber knows: the text is scrubbed whole or refused whole.
#[test]
fn a_prompt_text_past_the_limit_is_refused_whole() {
    use train_store::registry::MAX_PROMPT;
    let (_d, mut s) = open();
    call(&mut s, 7, "Sistema", 7);
    for item in ["ana@exemplo.com", "+55 11 98765-4321"] {
        // the limit falls in the middle of the item
        let body = format!("{}{item} e mais", "x ".repeat((MAX_PROMPT - item.len() / 2) / 2));
        assert_eq!(report(&mut s, "Sistema", 7, &body), 0);
        assert_eq!(why(s.save_prompt_version("Sistema", &body, &scrub)), Refused::LongText);
    }
    assert!(versions(&s).is_empty());
    // one that only passes the limit once it is clean
    let grows = |t: &str| t.replace('x', "<EMAIL_1>");
    let p = ReportedPrompt { trace_id: tid(7), span_id: SpanId::from_slice(&[7; 8]).unwrap(), name: "Sistema".into(), version: 7, body: "x".repeat(MAX_PROMPT / 2) };
    assert_eq!(s.save_reported_prompts(&[p], &grows).unwrap().new, 0);
    assert!(versions(&s).is_empty());
    // the last one that fits: scrubbed to its end
    let body = format!("{}ana@exemplo.com", "x".repeat(MAX_PROMPT - 15));
    assert_eq!(body.len(), MAX_PROMPT);
    assert_eq!(report(&mut s, "Sistema", 7, &body), 1);
    let kept = versions(&s).remove(0).1;
    assert!(kept.ends_with("x<EMAIL_1>") && !kept.contains("ana@"));
}

#[test]
fn the_id_of_a_score_by_hand_says_nothing_and_old_ones_are_rewritten() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("train");
    let mut s = Store::open(&dir).unwrap();
    call(&mut s, 7, "Sistema", 7);
    s.create_score_def("cliente-sigiloso", ScoreKind::Bool, &scrub).unwrap();
    s.give_score(&tid(7), "cliente-sigiloso", Some(&ScoreValue::Bool(true))).unwrap();
    let id = |s: &Store| s.get_trace(&tid(7).to_hex()).unwrap().unwrap().scores[0].id.clone();
    let def = s.score_defs().unwrap()[0].id;
    assert_eq!(id(&s), format!("person-{def}"));
    drop(s);

    // the base as the migration before left it
    let c = rusqlite::Connection::open(dir.join("train.db")).unwrap();
    c.execute_batch(
        "DROP TRIGGER dataset_items_sealed_upd; DROP TRIGGER dataset_items_approved_frozen;
         CREATE TRIGGER dataset_items_sealed_upd BEFORE UPDATE ON dataset_items BEGIN SELECT 1; END;
         CREATE TRIGGER dataset_items_approved_frozen BEFORE UPDATE ON dataset_items BEGIN SELECT 1; END;
         DROP TABLE seal_items; DROP TABLE chores; DROP TRIGGER held_prompts_gone; DROP TABLE held_prompts; 
         DROP TABLE prompt_sources; DROP TABLE withheld_items; DROP TABLE receiver_clock; DROP TRIGGER prompts_gone; DROP TRIGGER prompts_back; DROP TABLE held_spans; DROP TABLE held_scores; DROP TABLE held_traces; DROP TABLE import_salt;
         ALTER TABLE prompts DROP COLUMN typed; ALTER TABLE prompts DROP COLUMN digest; ALTER TABLE traces DROP COLUMN withheld;
         DROP TRIGGER rules_traces_INSERT; DROP TRIGGER rules_traces_UPDATE; DROP TRIGGER rules_observations_INSERT; DROP TRIGGER rules_observations_UPDATE; DROP TRIGGER rules_scores_INSERT; DROP TRIGGER rules_scores_UPDATE; DROP TRIGGER rules_prompts_INSERT; DROP TRIGGER rules_prompts_UPDATE; DROP TRIGGER rules_dataset_items_INSERT; DROP TRIGGER rules_dataset_items_UPDATE; DROP INDEX obs_unsaid;
         UPDATE scores SET id='person-' || name;
         ALTER TABLE traces DROP COLUMN root_id; ALTER TABLE observations DROP COLUMN outside;
         CREATE TABLE d(name TEXT PRIMARY KEY COLLATE NOCASE, kind TEXT NOT NULL, min REAL, max REAL,
                        categories TEXT NOT NULL DEFAULT '[]') WITHOUT ROWID;
         INSERT INTO d SELECT name,kind,min,max,categories FROM score_defs;
         DROP TABLE score_defs; ALTER TABLE d RENAME TO score_defs; PRAGMA user_version=10;",
    )
    .unwrap();
    drop(c);
    let mut s = Store::open(&dir).unwrap();
    assert_eq!(id(&s), format!("person-{}", s.score_defs().unwrap()[0].id));
    s.give_score(&tid(7), "cliente-sigiloso", Some(&ScoreValue::Bool(false))).unwrap();
    let t = s.get_trace(&tid(7).to_hex()).unwrap().unwrap();
    assert_eq!(t.scores.len(), 1, "the old score is the same one");
}

#[test]
fn an_export_without_content_says_nothing_of_the_persons_scores() {
    use train_store::interop::{ExportOptions, Format};
    let (_d, mut s) = open();
    call(&mut s, 7, "Sistema", 7);
    s.create_score_def("cliente-sigiloso", ScoreKind::Cat(vec!["zqxbom".into(), "zqxruim".into()]), &scrub).unwrap();
    s.give_score(&tid(7), "cliente-sigiloso", Some(&ScoreValue::Cat("zqxruim".into()))).unwrap();
    // ids of others: free text under a known name, and one a tool made
    let score = |id: &str, name: &str| train_core::Score {
        id: id.into(),
        trace_id: tid(7),
        observation_id: None,
        name: name.into(),
        value: ScoreValue::Num(1.0),
        source: ScoreSource::Api,
        comment: Some("zqxcomentario".into()),
        ts_ns: T0,
    };
    let made = format!("sig-{}-approval", tid(7).to_hex());
    s.add_scores(&[score("zqxjoao-aprovou", "approval"), score(&made, "approval"), score("zqxid", "zqxnome")])
        .unwrap();
    for format in [Format::Jsonl, Format::Langfuse] {
        let mut out = Vec::new();
        let o = ExportOptions { include_content: false, ..Default::default() };
        s.export_to(format, &o, &mut out).unwrap();
        let t = String::from_utf8(out).unwrap();
        assert!(!t.contains("zqx") && !t.contains("sigiloso") && !t.contains("person-"), "{t}");
        assert!(t.contains(&made) && t.contains("score-1") && t.contains("score-3"), "{t}");
    }
}

/// A name everyone knows does not vouch for the other fields of the score.
#[test]
fn a_known_score_name_carries_no_free_text_out() {
    use train_store::interop::{ExportOptions, Format};
    for id in ["zqx joao aprovou/ontem", "zqxjoao-aprovou", &"zqx".repeat(60)] {
        for source in [ScoreSource::Api, ScoreSource::Imported, ScoreSource::Annotation] {
            let (_d, mut s) = open();
            call(&mut s, 7, "Sistema", 7);
            s.add_scores(&[train_core::Score {
                id: id.into(),
                trace_id: tid(7),
                observation_id: None,
                name: "approval".into(),
                value: ScoreValue::Cat("zqxvalor livre".into()),
                source,
                comment: Some("zqxcomentario".into()),
                ts_ns: T0,
            }])
            .unwrap();
            for format in [Format::Jsonl, Format::Langfuse] {
                let mut out = Vec::new();
                let o = ExportOptions { include_content: false, ..Default::default() };
                s.export_to(format, &o, &mut out).unwrap();
                let t = String::from_utf8(out).unwrap();
                assert!(t.contains("approval") && t.contains("score-1") && !t.contains("zqx"), "{t}");
            }
        }
    }
}

/// The same prompt, name and version, in a turn with a secret and in clean ones: only who sent that very text vouches.
#[test]
fn a_clean_turn_vouches_only_for_the_text_it_sent() {
    for (sent, stays) in [(None, false), (Some("outro texto"), false), (Some("texto do turno"), true)] {
        let (_d, mut s) = open();
        call(&mut s, 1, "Sistema", 7);
        call(&mut s, 2, "Sistema", 7);
        assert_eq!(report_from(&mut s, 1, "Sistema", 7, "texto do turno"), 1);
        if let Some(t) = sent {
            assert_eq!(report_from(&mut s, 2, "Sistema", 7, t), 0, "the first text stays");
        }
        secret(&mut s, 1);
        assert_eq!(!versions(&s).is_empty(), stays, "{sent:?}");
        assert_eq!(!s.prompt_texts(10).unwrap().is_empty(), stays);
        // the last one that vouched goes too
        secret(&mut s, 2);
        assert!(versions(&s).is_empty());
    }
}

#[test]
fn a_text_that_breaks_the_scrubber_is_counted_and_not_kept() {
    let (_d, mut s) = open();
    call(&mut s, 7, "Sistema", 7);
    call(&mut s, 8, "Sistema", 8);
    let p = |v: u8, body: &str| ReportedPrompt { trace_id: tid(v), span_id: SpanId::from_slice(&[v; 8]).unwrap(), name: "Sistema".into(), version: v.into(), body: body.into() };
    let breaks = |t: &str| if t.contains("quebra") { panic!("de propósito") } else { t.to_owned() };
    let out = s.save_reported_prompts(&[p(7, "quebra"), p(8, "bom")], &breaks).unwrap();
    assert_eq!((out.new, out.failed), (1, 1));
    assert_eq!(versions(&s), [v(8, "bom", "agent")]);
}

/// A span that says the turn had a secret.
fn secret(s: &mut Store, n: u8) {
    let mut obs = Observation::new(tid(n), SpanId::from_slice(&[99; 8]).unwrap(), ObsKind::Span, "s");
    (obs.start_ns, obs.end_ns) = (T0, T0 + 10);
    obs.metadata = serde_json::json!({"secret_in_context": true});
    s.ingest(&[IngestObs { obs, root: None }], &[]).unwrap();
}

/// The person typed the text and the agent took it up: the copy the secret turn sent goes, the person's draft stays.
#[test]
fn the_persons_draft_survives_the_secret_turn_that_used_it() {
    let (_d, mut s) = open();
    call(&mut s, 1, "Sistema", 1);
    s.save_prompt_version("Sistema", "meu rascunho", &scrub).unwrap();
    assert_eq!(versions(&s), [v(2, "meu rascunho", "person")]);
    call(&mut s, 2, "Sistema", 2);
    report_from(&mut s, 2, "Sistema", 2, "meu rascunho");
    assert_eq!(versions(&s), [v(2, "meu rascunho", "agent")]);
    secret(&mut s, 2);
    // back to a draft, off the number the agent used
    assert_eq!(versions(&s), [v(3, "meu rascunho", "person")]);
    assert_eq!(s.prompt_texts(10).unwrap().len(), 1);

    // retention takes the turns away: the same
    call(&mut s, 4, "Sistema", 4);
    report_from(&mut s, 4, "Sistema", 4, "meu rascunho");
    assert_eq!(versions(&s), [v(4, "meu rascunho", "agent")]);
    s.run_retention(&RetentionPolicy { max_age_days: 30, max_bytes: None }, i64::MAX).unwrap();
    let left = versions(&s);
    assert_eq!((left.len(), left[0].1.as_str(), left[0].2.as_str()), (1, "meu rascunho", "person"));
}

/// An agent that gives every turn a new version does not fill the registry: the oldest go.
#[test]
fn the_agent_keeps_a_limited_number_of_versions() {
    use train_store::registry::{ReportedPrompt, MAX_REPORTED_VERSIONS};
    let d = tempfile::tempdir().unwrap();
    let mut s = Store::open(&d.path().join("d")).unwrap();
    let id = TraceId::from_slice(&[1; 16]).unwrap();
    let mut o = Observation::new(id, SpanId::from_slice(&[1; 8]).unwrap(), ObsKind::Span, "kalango.turn");
    o.end_ns = 1;
    s.ingest(&[IngestObs { obs: o, root: Some(TraceFields::default()) }], &[]).unwrap();
    s.save_prompt_version("p", "o rascunho", &|t| t.to_owned()).unwrap();
    let many: Vec<_> = (10..MAX_REPORTED_VERSIONS + 15)
        .map(|version| ReportedPrompt {
            trace_id: id, span_id: SpanId::from_slice(&[1; 8]).unwrap(),
            name: "p".into(),
            version,
            body: format!("texto {version}"),
        })
        .collect();
    s.save_reported_prompts(&many, &|t| t.to_owned()).unwrap();
    let kept = s.prompt_texts(1000).unwrap();
    assert_eq!(kept.len() as i64, MAX_REPORTED_VERSIONS + 1);
    assert_eq!(kept[0].1, MAX_REPORTED_VERSIONS + 14, "the newest stays");
    assert!(kept.iter().any(|p| p.2 == "o rascunho"), "and the person's draft");
    assert!(!kept.iter().any(|p| p.1 == 10));
}

/// A version that left the registry takes with it the turns that sent it: another text under the same number is not theirs.
#[test]
fn an_old_turn_does_not_vouch_for_another_text_under_the_same_number() {
    use train_store::registry::{ReportedPrompt, MAX_REPORTED_VERSIONS};
    let d = tempfile::tempdir().unwrap();
    let mut s = Store::open(&d.path().join("d")).unwrap();
    let id = |n: u8| TraceId::from_slice(&[n; 16]).unwrap();
    let turn = |n: u8, secret: bool| {
        let mut o = Observation::new(id(n), SpanId::from_slice(&[n; 8]).unwrap(), ObsKind::Span, "kalango.turn");
        o.end_ns = 1;
        o.metadata = serde_json::json!({"secret_in_context": secret});
        IngestObs { obs: o, root: Some(TraceFields::default()) }
    };
    let sent = |n: u8, version: i64, body: &str| ReportedPrompt { trace_id: id(n), span_id: SpanId::from_slice(&[n; 8]).unwrap(), name: "p".into(), version, body: body.into() };
    s.ingest(&[turn(1, false), turn(2, false)], &[]).unwrap();
    s.save_reported_prompts(&[sent(1, 1, "primeiro")], &|t| t.to_owned()).unwrap();
    let many: Vec<_> = (2..MAX_REPORTED_VERSIONS + 2).map(|v| sent(2, v, "outro")).collect();
    s.save_reported_prompts(&many, &|t| t.to_owned()).unwrap();
    let v1 = |s: &Store| s.prompt_texts(1000).unwrap().into_iter().find(|p| p.1 == 1).map(|p| p.2);
    assert_eq!(v1(&s), None, "the oldest left");
    s.save_reported_prompts(&[sent(2, 1, "com a senha")], &|t| t.to_owned()).unwrap();
    assert_eq!(v1(&s).as_deref(), Some("com a senha"));
    s.ingest(&[turn(2, true)], &[]).unwrap();
    assert_eq!(v1(&s), None, "only the turn with the secret had sent it");
    // and a turn vouches for the very text it sent, not for whatever is there
    s.save_reported_prompts(&[sent(1, 1, "primeiro")], &|t| t.to_owned()).unwrap();
    assert_eq!(v1(&s).as_deref(), Some("primeiro"));
    s.conn().execute("UPDATE prompts SET body='trocado', digest=x'00' WHERE version=1", []).unwrap();
    assert_eq!(v1(&s), None);
}
