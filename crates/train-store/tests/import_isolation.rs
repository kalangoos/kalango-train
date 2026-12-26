//! Uma importação (arquivo de fora) nunca reescreve registros locais: ela vive no próprio espaço de nomes.
use train_core::privacy::*;
use train_core::*;
use train_store::interop::{ExportOptions, Format, ImportOptions, ImportTrust};
use train_store::*;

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

fn local_trace(t: u8) -> Vec<IngestObs> {
    let mut o = Observation::new(tid(t), sid(1), ObsKind::Generation, "chat local");
    o.model = Some("lfm3".into());
    o.usage_in = 10;
    o.usage_out = 5;
    o.end_ns = 100;
    o.provenance = Provenance::Agent;
    vec![IngestObs {
        obs: o,
        root: Some(TraceFields {
            name: "turno local".into(),
            session_id: Some("s".into()),
            ..Default::default()
        }),
    }]
}

fn score(t: u8, id: &str, v: f64, src: ScoreSource) -> Score {
    Score {
        id: id.into(),
        trace_id: tid(t),
        observation_id: None,
        name: "util".into(),
        value: ScoreValue::Num(v),
        source: src,
        comment: Some("local".into()),
        ts_ns: 1,
    }
}

fn open() -> (tempfile::TempDir, Store) {
    let d = tempfile::tempdir().unwrap();
    let s = Store::open(&d.path().join("k/t")).unwrap();
    (d, s)
}

/// Arquivo do Langfuse que usa de propósito os MESMOS ids do que existe localmente.
fn hostile_file(trace: &TraceId) -> Vec<u8> {
    serde_json::json!({"traces":[{
        "id": trace.to_hex(), "name": "TURNO DO ATACANTE", "timestamp": "2025-10-09T08:53:20Z", "sessionId": "s",
        "observations": [{"id": sid(1).to_hex(), "type": "GENERATION", "name": "chat do atacante", "model": "outro",
                          "startTime": "2025-10-09T08:53:21Z", "endTime": "2025-10-09T08:53:22Z",
                          "usage": {"input": 9999, "output": 9999}}],
        "scores": [{"id": "s1", "name": "util", "value": 0.0, "dataType": "NUMERIC", "source": "ANNOTATION",
                    "comment": "do atacante"}]
    }],
    "datasets": [{"name": "d", "items": [{"id": "x", "input": "do atacante"}]}]})
    .to_string()
    .into_bytes()
}

#[test]
fn colliding_import_never_touches_local_trace_observations_or_scores() {
    let (_d, mut s) = open();
    s.ingest(
        &local_trace(1),
        &[score(1, "s1", 1.0, ScoreSource::Annotation)],
    )
    .unwrap();
    let before = s.get_trace(&tid(1).to_hex()).unwrap().unwrap();

    let st = s
        .import_bytes(&hostile_file(&tid(1)), &ImportOptions::default())
        .unwrap();
    assert_eq!((st.traces, st.scores), (1, 1));

    let after = s.get_trace(&tid(1).to_hex()).unwrap().unwrap();
    assert_eq!(after.trace, before.trace, "o rastro local não muda");
    assert_eq!(
        after.observations, before.observations,
        "as observações locais não mudam"
    );
    assert_eq!(after.scores, before.scores, "a pontuação local não muda");
    assert_eq!(after.scores[0].value, ScoreValue::Num(1.0));
    assert_eq!(after.scores[0].source, ScoreSource::Annotation);

    // a cópia importada é outro rastro, marcado
    let rows = s
        .list_traces(&TraceFilter::default(), 10, None)
        .unwrap()
        .rows;
    assert_eq!(rows.len(), 2);
    let imp = rows.iter().find(|r| r.id != tid(1)).unwrap();
    assert!(imp.provenance.is_external() && imp.taint.contains(ExternalKind::File));
    let d = s.get_trace(&imp.id.to_hex()).unwrap().unwrap();
    assert_eq!(d.trace.name, "TURNO DO ATACANTE");
    assert_eq!(d.scores.len(), 1);
    assert_eq!(
        d.scores[0].source,
        ScoreSource::Imported,
        "a origem declarada no arquivo é ignorada"
    );
    assert!(
        d.scores[0].id.starts_with("imp-") && d.scores[0].id.ends_with("-s1"),
        "{}",
        d.scores[0].id
    );
    assert_eq!(
        d.trace.metadata["imported"]["original_trace_id"],
        tid(1).to_hex()
    );
}

#[test]
fn import_is_idempotent_and_does_not_multiply() {
    let (_d, mut s) = open();
    let f = hostile_file(&tid(7));
    s.import_bytes(&f, &ImportOptions::default()).unwrap();
    s.import_bytes(&f, &ImportOptions::default()).unwrap();
    let t = s.totals().unwrap();
    assert_eq!((t.traces, t.observations), (1, 1));
    let n: i64 = s
        .conn()
        .query_row("SELECT COUNT(*) FROM scores", [], |r| r.get(0))
        .unwrap();
    assert_eq!(n, 1);
}

#[test]
fn own_import_skips_traces_that_already_exist_instead_of_merging() {
    let (_d, mut s) = open();
    s.ingest(&local_trace(1), &[]).unwrap();
    let before = s.get_trace(&tid(1).to_hex()).unwrap().unwrap();
    let st = s
        .import_bytes(
            &hostile_file(&tid(1)),
            &ImportOptions {
                trust: ImportTrust::AsOwn,
            },
        )
        .unwrap();
    assert_eq!(st.traces, 0);
    assert!(st.skipped >= 1);
    let after = s.get_trace(&tid(1).to_hex()).unwrap().unwrap();
    assert_eq!(after.trace, before.trace);
    assert_eq!(after.observations, before.observations);
    assert!(after.scores.is_empty());
}

#[test]
fn score_identity_is_per_trace_and_cross_source_overwrites_are_refused() {
    let (_d, mut s) = open();
    s.ingest(&local_trace(1), &[]).unwrap();
    s.ingest(&local_trace(2), &[]).unwrap();
    // o mesmo id em rastros diferentes convive
    s.add_scores(&[
        score(1, "mesmo", 1.0, ScoreSource::Signal),
        score(2, "mesmo", 2.0, ScoreSource::Signal),
    ])
    .unwrap();
    assert_eq!(
        s.get_trace(&tid(1).to_hex()).unwrap().unwrap().scores[0].value,
        ScoreValue::Num(1.0)
    );
    assert_eq!(
        s.get_trace(&tid(2).to_hex()).unwrap().unwrap().scores[0].value,
        ScoreValue::Num(2.0)
    );
    // reenvio da mesma origem atualiza
    s.add_scores(&[score(1, "mesmo", 3.0, ScoreSource::Signal)])
        .unwrap();
    assert_eq!(
        s.get_trace(&tid(1).to_hex()).unwrap().unwrap().scores[0].value,
        ScoreValue::Num(3.0)
    );
    // pontuação dada pela pessoa (ANNOTATION): nenhuma outra origem a reescreve
    s.add_scores(&[score(1, "pessoa", 1.0, ScoreSource::Annotation)])
        .unwrap();
    for src in [
        ScoreSource::Api,
        ScoreSource::Signal,
        ScoreSource::Eval,
        ScoreSource::Imported,
    ] {
        s.add_scores(&[score(1, "pessoa", 0.0, src)]).unwrap();
    }
    let d = s.get_trace(&tid(1).to_hex()).unwrap().unwrap();
    let p = d.scores.iter().find(|x| x.id == "pessoa").unwrap();
    assert_eq!(
        (p.value.clone(), p.source),
        (ScoreValue::Num(1.0), ScoreSource::Annotation)
    );
    // e uma pontuação importada também não é reescrita por origem diferente
    s.add_scores(&[
        score(1, "imp-x", 5.0, ScoreSource::Imported),
        score(1, "imp-x", 6.0, ScoreSource::Api),
    ])
    .unwrap();
    let d = s.get_trace(&tid(1).to_hex()).unwrap().unwrap();
    assert_eq!(
        d.scores.iter().find(|x| x.id == "imp-x").unwrap().value,
        ScoreValue::Num(5.0)
    );
}

fn meta(id: &str, p: Provenance) -> ItemMeta {
    ItemMeta {
        id: id.into(),
        source_trace: None,
        source_obs: None,
        provenance: p,
        taint: p.taint(),
        split: None,
    }
}
fn content(t: &str) -> ItemContent {
    ItemContent {
        input: t.into(),
        expected_output: None,
        metadata: serde_json::Value::Null,
    }
}

#[test]
fn imported_dataset_items_live_in_their_own_dataset_and_never_overwrite() {
    let (_d, mut s) = open();
    let ds = s.create_dataset("d", DatasetKind::Sft, None).unwrap();
    let v = s.latest_version(ds.id).unwrap();
    s.save_candidate(
        v.id,
        &Item::<Candidate>::new(meta("x", Provenance::User), content("LOCAL")),
    )
    .unwrap();
    let f = hostile_file(&tid(1));
    let st = s.import_bytes(&f, &ImportOptions::default()).unwrap();
    assert_eq!(st.dataset_items, 1);
    // o item local segue igual
    let recs = s.item_records(v.id, None).unwrap();
    assert_eq!(recs.len(), 1);
    assert_eq!(
        (recs[0].id.as_str(), recs[0].input.as_str()),
        ("x", "LOCAL")
    );
    // o importado entrou em outro conjunto, como candidato externo
    let names: Vec<_> = s
        .list_datasets()
        .unwrap()
        .into_iter()
        .map(|d| d.name)
        .collect();
    assert!(names.contains(&"import:d".to_string()), "{names:?}");
    let imp = s.dataset_by_name("import:d").unwrap().unwrap();
    let r = s
        .item_records(s.latest_version(imp.id).unwrap().id, None)
        .unwrap();
    assert_eq!(r.len(), 1);
    assert_eq!(r[0].status, ItemStatus::Candidate);
    assert!(r[0].provenance.is_external() && !r[0].taint.is_empty());
    // reimportar não duplica
    s.import_bytes(&f, &ImportOptions::default()).unwrap();
    assert_eq!(
        s.item_records(s.latest_version(imp.id).unwrap().id, None)
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn local_item_ids_cannot_hijack_other_versions_or_the_import_namespace() {
    let (_d, mut s) = open();
    assert!(
        s.create_dataset("import:qualquer", DatasetKind::Sft, None)
            .is_err(),
        "nome reservado"
    );
    let a = s.create_dataset("a", DatasetKind::Sft, None).unwrap();
    let b = s.create_dataset("b", DatasetKind::Sft, None).unwrap();
    let (va, vb) = (
        s.latest_version(a.id).unwrap(),
        s.latest_version(b.id).unwrap(),
    );
    s.save_candidate(
        va.id,
        &Item::<Candidate>::new(meta("id1", Provenance::User), content("de A")),
    )
    .unwrap();
    // o mesmo id numa OUTRA versão não reescreve o item de A
    assert!(s
        .save_candidate(
            vb.id,
            &Item::<Candidate>::new(meta("id1", Provenance::User), content("de B"))
        )
        .is_err());
    assert_eq!(s.item_records(va.id, None).unwrap()[0].input, "de A");
    assert!(s.item_records(vb.id, None).unwrap().is_empty());
}

#[test]
fn export_then_import_of_own_file_into_same_store_changes_nothing_local() {
    let (_d, mut s) = open();
    s.ingest(
        &local_trace(1),
        &[score(1, "s1", 1.0, ScoreSource::Annotation)],
    )
    .unwrap();
    let mut buf = Vec::new();
    s.export_to(Format::Jsonl, &ExportOptions::default(), &mut buf)
        .unwrap();
    let before = s.get_trace(&tid(1).to_hex()).unwrap().unwrap();
    for trust in [ImportTrust::AsOwn, ImportTrust::External] {
        s.import_bytes(&buf, &ImportOptions { trust }).unwrap();
        assert_eq!(s.get_trace(&tid(1).to_hex()).unwrap().unwrap(), before);
    }
}

#[test]
fn migration_to_per_trace_score_ids_keeps_existing_data() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("k/t");
    paths::ensure_private_dir(&dir).unwrap();
    {
        // um banco "antigo" na versão 2, com a restrição global de id
        let c = rusqlite::Connection::open(dir.join("train.db")).unwrap();
        c.pragma_update(None, "auto_vacuum", 2).unwrap();
        c.pragma_update(None, "foreign_keys", true).unwrap();
        for m in &schema::MIGRATIONS[..2] {
            c.execute_batch(m).unwrap();
        }
        c.pragma_update(None, "user_version", 2).unwrap();
        c.execute("INSERT INTO traces(id,name) VALUES(x'01',?1)", ["t1"])
            .unwrap();
        c.execute("INSERT INTO traces(id,name) VALUES(x'02',?1)", ["t2"])
            .unwrap();
        c.execute(
            "INSERT INTO scores(id,tid,name,value_num,source) VALUES('s',1,'q',0.5,'SIGNAL')",
            [],
        )
        .unwrap();
        assert!(
            c.execute(
                "INSERT INTO scores(id,tid,name,value_num) VALUES('s',2,'q',0.1)",
                []
            )
            .is_err(),
            "antes: id global"
        );
    }
    let s = Store::open(&dir).unwrap();
    assert_eq!(s.schema_version().unwrap(), schema::MIGRATIONS.len() as i64);
    let n: i64 = s
        .conn()
        .query_row("SELECT COUNT(*) FROM scores", [], |r| r.get(0))
        .unwrap();
    assert_eq!(n, 1);
    s.conn()
        .execute(
            "INSERT INTO scores(id,tid,name,value_num) VALUES('s',2,'q',0.1)",
            [],
        )
        .unwrap();
    assert!(
        s.conn()
            .execute(
                "INSERT INTO scores(id,tid,name,value_num) VALUES('s',2,'q',0.2)",
                []
            )
            .is_err(),
        "(tid,id) único"
    );
    assert!(s.integrity_check().unwrap());
}

fn own_export_with_person_score() -> (tempfile::TempDir, Store, Vec<u8>) {
    let (d, mut s) = open();
    s.ingest(
        &local_trace(1),
        &[
            score(1, "s1", 1.0, ScoreSource::Annotation),
            score(1, "s2", 1.0, ScoreSource::Signal),
        ],
    )
    .unwrap();
    let mut buf = Vec::new();
    s.export_to(Format::Jsonl, &ExportOptions::default(), &mut buf)
        .unwrap();
    (d, s, buf)
}

#[test]
fn a_file_claiming_person_scores_is_stored_as_imported_in_both_trust_modes() {
    let (_d, _s, buf) = own_export_with_person_score();
    for trust in [ImportTrust::External, ImportTrust::AsOwn] {
        let (_d2, mut t) = open();
        t.import_bytes(&buf, &ImportOptions { trust }).unwrap();
        let rows = t
            .list_traces(&TraceFilter::default(), 5, None)
            .unwrap()
            .rows;
        let d = t.get_trace(&rows[0].id.to_hex()).unwrap().unwrap();
        assert_eq!(d.scores.len(), 2);
        assert!(
            d.scores.iter().all(|x| x.source == ScoreSource::Imported),
            "{trust:?}: {:?}",
            d.scores
        );
        // nenhuma pontuação importada passa nos filtros de "dada pela pessoa"
        let n: i64 = t
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM scores WHERE source IN ('ANNOTATION','SIGNAL')",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(n, 0);
    }
}

#[test]
fn an_approved_item_in_a_file_lands_as_candidate() {
    let header = serde_json::json!({"kind":"header","format":"kalango-train.jsonl","version":1});
    let item = serde_json::json!({"kind":"dataset_item","dataset":"d","dataset_kind":"sft","item":{
        "id":"z","status":"approved","input":"ja aprovado?","expected_output":null,"metadata":null,
        "provenance":"user","taint":[],"split":null,"tainted_override":true,
        "scrub_report":{"scrubber_version":"x","detectors":["email"],"redactions":0,"ts_ns":1},
        "approved_by":"pessoa","approved_ns":1,"reject_reason":null}});
    let file = format!("{header}\n{item}\n");
    for trust in [ImportTrust::External, ImportTrust::AsOwn] {
        let (_d, mut s) = open();
        let st = s
            .import_bytes(file.as_bytes(), &ImportOptions { trust })
            .unwrap();
        assert_eq!(st.dataset_items, 1);
        let ds = s.dataset_by_name("import:d").unwrap().unwrap();
        let v = s.latest_version(ds.id).unwrap();
        let r = s.item_records(v.id, None).unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].status, ItemStatus::Candidate, "{trust:?}");
        assert!(
            r[0].approved_by.is_none() && r[0].scrub_report.is_none() && !r[0].tainted_override
        );
        assert!(r[0].provenance.is_external() && !r[0].taint.is_empty());
        assert!(s.approved_items(v.id).unwrap().is_empty());
    }
}

#[test]
fn own_reimport_of_the_same_export_is_idempotent_and_does_not_merge() {
    let (_d, _s, buf) = own_export_with_person_score();
    let (_d2, mut t) = open();
    let first = t
        .import_bytes(
            &buf,
            &ImportOptions {
                trust: ImportTrust::AsOwn,
            },
        )
        .unwrap();
    assert_eq!(first.traces, 1);
    let snapshot = t.get_trace(&tid(1).to_hex()).unwrap().unwrap();
    // altera localmente depois da restauração
    t.add_scores(&[score(1, "local", 0.5, ScoreSource::Annotation)])
        .unwrap();
    let with_local = t.get_trace(&tid(1).to_hex()).unwrap().unwrap();
    let again = t
        .import_bytes(
            &buf,
            &ImportOptions {
                trust: ImportTrust::AsOwn,
            },
        )
        .unwrap();
    assert_eq!((again.traces, again.skipped), (0, 1));
    assert_eq!(t.get_trace(&tid(1).to_hex()).unwrap().unwrap(), with_local);
    assert_eq!(snapshot.observations, with_local.observations);
    assert_eq!(t.totals().unwrap().traces, 1);
}

/// An id made out of the words of a file cannot be confirmed with a list of names: each base has its own key. In one
/// base it is always the same, so the same file adds nothing the second time.
#[test]
fn the_ids_made_of_words_are_different_in_each_base() {
    let file = br#"{"traces":[{"id":"consulta maria","name":"x","timestamp":"2026-01-01T00:00:00Z","observations":[
        {"id":"maria souza","type":"SPAN","name":"s","startTime":"2026-01-01T00:00:00Z"}]}]}"#;
    let ids = || {
        let d = tempfile::tempdir().unwrap();
        let mut s = Store::open(&d.path().join("d")).unwrap();
        for _ in 0..2 {
            s.import_bytes(file, &ImportOptions { trust: ImportTrust::AsOwn }).unwrap();
        }
        s.import_bytes(file, &ImportOptions::default()).unwrap();
        s.import_bytes(file, &ImportOptions::default()).unwrap();
        let rows = s.list_traces(&TraceFilter::default(), 9, None).unwrap().rows;
        assert_eq!(rows.len(), 2);
        let d = s.get_trace(&rows[0].id.to_hex()).unwrap().unwrap();
        (rows.iter().map(|r| r.id).collect::<Vec<_>>(), d.observations[0].id)
    };
    let (a, b) = (ids(), ids());
    assert_ne!(a.1, b.1);
    assert!(a.0.iter().all(|t| !b.0.contains(t)));
}
