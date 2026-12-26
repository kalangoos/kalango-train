use train_core::privacy::*;
use train_core::time::NS_PER_DAY;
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

fn root(t: u8, start: i64, session: &str) -> IngestObs {
    let mut o = Observation::new(tid(t), sid(1), ObsKind::Span, "kalango.turn");
    o.start_ns = start;
    o.end_ns = start + 1000;
    o.provenance = Provenance::Agent;
    IngestObs {
        obs: o,
        root: Some(TraceFields {
            name: "kalango.turn".into(),
            session_id: Some(session.into()),
            agent_id: Some("agente".into()),
            tags: vec!["teste".into()],
            ..Default::default()
        }),
    }
}
fn gen(t: u8, n: u8, start: i64, model: &str) -> IngestObs {
    let mut o = Observation::new(tid(t), sid(n), ObsKind::Generation, format!("chat {model}"));
    o.parent_id = Some(sid(1));
    o.start_ns = start;
    o.end_ns = start + 500;
    o.model = Some(model.into());
    o.usage_in = 100;
    o.usage_out = 20;
    o.provenance = Provenance::Agent;
    IngestObs { obs: o, root: None }
}
fn tool(t: u8, n: u8, start: i64, name: &str, prov: Provenance) -> IngestObs {
    let mut o = Observation::new(
        tid(t),
        sid(n),
        ObsKind::Tool,
        format!("execute_tool {name}"),
    );
    o.parent_id = Some(sid(1));
    o.start_ns = start;
    o.end_ns = start + 100;
    o.tool_name = Some(name.into());
    o.tool_call_id = Some("call_0123456789abcdef".into());
    o.tool_level = Some("read".into());
    o.tool_read_only = Some(true);
    o.approval = Some(Approval::None);
    o.provenance = prov;
    IngestObs { obs: o, root: None }
}

fn open() -> (tempfile::TempDir, Store) {
    let d = tempfile::tempdir().unwrap();
    let s = Store::open(&d.path().join("kalango/train")).unwrap();
    (d, s)
}

#[test]
fn ingest_list_filters_and_tree() {
    let (_d, mut s) = open();
    s.ingest(
        &[
            root(1, 1_000_000, "s1"),
            gen(1, 2, 1_100_000, "lfm3-1.7b"),
            tool(1, 3, 1_200_000, "ls", Provenance::ToolLocal),
        ],
        &[],
    )
    .unwrap();
    s.ingest(
        &[root(2, 2_000_000, "s1"), gen(2, 2, 2_100_000, "outro")],
        &[],
    )
    .unwrap();
    s.ingest(&[root(3, 3_000_000, "s2")], &[]).unwrap();
    let all = s.list_traces(&TraceFilter::default(), 10, None).unwrap();
    assert_eq!(all.rows.len(), 3);
    assert_eq!(all.rows[0].start_ns, 3_000_000, "mais recente primeiro");
    let r1 = all.rows.iter().find(|r| r.id == tid(1)).unwrap();
    assert_eq!((r1.obs_count, r1.tok_in, r1.tok_out), (3, 100, 20));
    assert_eq!(r1.model.as_deref(), Some("lfm3-1.7b"));
    assert_eq!(r1.tags, vec!["teste".to_string()]);

    let f = |f: TraceFilter| s.list_traces(&f, 10, None).unwrap().rows.len();
    assert_eq!(
        f(TraceFilter {
            tool: Some("ls".into()),
            ..Default::default()
        }),
        1
    );
    assert_eq!(
        f(TraceFilter {
            model: Some("outro".into()),
            ..Default::default()
        }),
        1
    );
    assert_eq!(
        f(TraceFilter {
            session: Some("s1".into()),
            ..Default::default()
        }),
        2
    );
    assert_eq!(
        f(TraceFilter {
            tag: Some("teste".into()),
            ..Default::default()
        }),
        3
    );
    assert_eq!(
        f(TraceFilter {
            from_ns: Some(2_000_000),
            ..Default::default()
        }),
        2
    );
    assert_eq!(
        f(TraceFilter {
            text: Some("lfm3-1.7b ls".into()),
            ..Default::default()
        }),
        1
    );
    // entrada hostil na busca não quebra
    for q in [
        "\"",
        "* OR NEAR(",
        "a:b -c",
        "'; DROP TABLE traces;--",
        ")))",
    ] {
        let _ = s
            .list_traces(
                &TraceFilter {
                    text: Some(q.into()),
                    ..Default::default()
                },
                10,
                None,
            )
            .unwrap();
    }
    assert_eq!(s.totals().unwrap().observations, 6);

    // paginação por cursor
    let p1 = s.list_traces(&TraceFilter::default(), 2, None).unwrap();
    assert_eq!(p1.rows.len(), 2);
    let p2 = s.list_traces(&TraceFilter::default(), 2, p1.next).unwrap();
    assert_eq!(p2.rows.len(), 1);
    assert!(p2.next.is_none());

    // árvore
    let d = s.get_trace(&tid(1).to_hex()[..8]).unwrap().unwrap();
    let tree = build_tree(&d.observations);
    assert_eq!(tree.len(), 1);
    assert_eq!(tree[0].children.len(), 2);

    // pontuações
    s.add_scores(&[Score {
        id: "sc1".into(),
        trace_id: tid(1),
        observation_id: None,
        name: "util".into(),
        value: ScoreValue::Num(0.9),
        source: ScoreSource::Signal,
        comment: None,
        ts_ns: 5,
    }])
    .unwrap();
    let f = |f: TraceFilter| s.list_traces(&f, 10, None).unwrap().rows.len();
    assert_eq!(
        f(TraceFilter {
            min_score: Some(("util".into(), 0.5)),
            ..Default::default()
        }),
        1
    );
    assert_eq!(
        f(TraceFilter {
            max_score: Some(("util".into(), 0.5)),
            ..Default::default()
        }),
        0
    );

    // agregações
    let by_model = s.aggregate(GroupBy::Model, None, None).unwrap();
    assert_eq!(by_model.len(), 2);
    let by_tool = s.aggregate(GroupBy::Tool, None, None).unwrap();
    assert_eq!(by_tool[0].key, "ls");
}

#[test]
fn reingest_is_idempotent_and_out_of_order_children_find_their_root() {
    let (_d, mut s) = open();
    let g = gen(1, 2, 1_100_000, "m");
    s.ingest(std::slice::from_ref(&g), &[]).unwrap(); // filho antes do raiz
    s.ingest(&[root(1, 1_000_000, "s1")], &[]).unwrap();
    s.ingest(&[g], &[]).unwrap(); // reenvio
    let r = &s
        .list_traces(&TraceFilter::default(), 10, None)
        .unwrap()
        .rows[0];
    assert_eq!(r.obs_count, 2);
    assert_eq!(r.tok_in, 100);
    assert_eq!(r.name, "kalango.turn");
    assert_eq!(r.session_id.as_deref(), Some("s1"));
    assert_eq!(s.list_sessions(10).unwrap()[0].trace_count, 1);
}

#[test]
fn taint_propagates_to_children_root_and_later_generations() {
    let (_d, mut s) = open();
    let mail = Provenance::External(ExternalKind::Mail);
    let g_before = gen(1, 2, 1_100, "m");
    let t_mail = tool(1, 3, 1_200, "ler_email", mail);
    let g_after = gen(1, 4, 1_300, "m");
    // em lotes separados, para exercitar a propagação via banco
    s.ingest(&[root(1, 1_000, "s")], &[]).unwrap();
    s.ingest(&[g_before], &[]).unwrap();
    s.ingest(&[t_mail], &[]).unwrap();
    s.ingest(&[g_after], &[]).unwrap();
    let d = s.get_trace(&tid(1).to_hex()).unwrap().unwrap();
    assert_eq!(d.row.taint.kinds(), vec![ExternalKind::Mail]);
    assert!(d.row.provenance.is_external());
    let by = |n: u8| d.observations.iter().find(|o| o.id == sid(n)).unwrap();
    assert!(
        by(2).taint.is_empty(),
        "geração anterior à fonte externa não é contaminada"
    );
    assert!(!by(3).taint.is_empty());
    assert!(!by(4).taint.is_empty(), "geração posterior é contaminada");
    assert!(!by(1).taint.is_empty(), "raiz leva a união");
    // filtro
    assert_eq!(
        s.list_traces(
            &TraceFilter {
                tainted: Some(true),
                ..Default::default()
            },
            5,
            None
        )
        .unwrap()
        .rows
        .len(),
        1
    );
    assert_eq!(
        s.list_traces(
            &TraceFilter {
                tainted: Some(false),
                ..Default::default()
            },
            5,
            None
        )
        .unwrap()
        .rows
        .len(),
        0
    );
}

#[test]
fn retention_by_age_keeps_dataset_sources_and_pinned() {
    let (_d, mut s) = open();
    let now = 100 * NS_PER_DAY;
    for i in 1..=4u8 {
        s.ingest(&[root(i, now - 40 * NS_PER_DAY + i64::from(i), "s")], &[])
            .unwrap();
    }
    s.ingest(&[root(9, now - NS_PER_DAY, "s")], &[]).unwrap();
    // 1 é fonte de item, 2 está fixado
    let ds = s.create_dataset("d", DatasetKind::Sft, None).unwrap();
    let v = s.latest_version(ds.id).unwrap();
    let meta = ItemMeta {
        id: "i".into(),
        source_trace: Some(tid(1)),
        source_obs: None,
        provenance: Provenance::User,
        taint: Taint::NONE,
        split: None,
    };
    let item = Item::<Candidate>::new(
        meta,
        ItemContent {
            input: "x".into(),
            expected_output: None,
            metadata: serde_json::Value::Null,
        },
    );
    s.save_candidate(v.id, &item).unwrap();
    let row2 = s.find_trace(&tid(2).to_hex()).unwrap().unwrap();
    s.set_pinned(row2.tid, true).unwrap();

    let rep = s
        .run_retention(
            &RetentionPolicy {
                max_age_days: 30,
                max_bytes: None,
            },
            now,
        )
        .unwrap();
    assert_eq!(rep.deleted_by_age, 2);
    let left: Vec<_> = s
        .list_traces(&TraceFilter::default(), 10, None)
        .unwrap()
        .rows
        .iter()
        .map(|r| r.id)
        .collect();
    assert!(left.contains(&tid(1)) && left.contains(&tid(2)) && left.contains(&tid(9)));
    assert!(!left.contains(&tid(3)) && !left.contains(&tid(4)));
    // observações e FTS foram junto
    assert_eq!(s.totals().unwrap().observations, 3);
    let n: i64 = s
        .conn()
        .query_row("SELECT COUNT(*) FROM trace_fts", [], |r| r.get(0))
        .unwrap();
    assert_eq!(n, 3);
    assert!(s.integrity_check().unwrap());
}

#[test]
fn size_cap_prunes_oldest_first() {
    let (_d, mut s) = open();
    let mut big = root(1, 1, "s");
    big.obs.input = Some("x".repeat(200_000));
    for i in 1..=20u8 {
        let mut b = big.clone();
        b.obs.trace_id = tid(i);
        b.obs.start_ns = i64::from(i) * 10;
        b.obs.end_ns = b.obs.start_ns + 1;
        s.ingest(&[b], &[]).unwrap();
    }
    let before = s.used_bytes().unwrap();
    assert!(before > 3_000_000);
    let cap = before / 2;
    let rep = s
        .run_retention(
            &RetentionPolicy {
                max_age_days: 3650,
                max_bytes: Some(cap),
            },
            1_000_000,
        )
        .unwrap();
    assert!(rep.deleted_by_size > 0);
    assert!(
        s.used_bytes().unwrap() <= cap,
        "{} > {cap}",
        s.used_bytes().unwrap()
    );
    let left = s.list_traces(&TraceFilter::default(), 100, None).unwrap();
    // os mais novos sobraram
    assert_eq!(left.rows[0].id, tid(20));
    assert!(!left.rows.iter().any(|r| r.id == tid(1)));
}

struct Mask;
impl Scrubber for Mask {
    fn version(&self) -> String {
        "t".into()
    }
    fn detectors(&self) -> Vec<String> {
        vec!["email".into()]
    }
    fn scrub(&self, t: &str) -> (String, u32) {
        (t.replace("a@b.c", "<EMAIL_1>"), 1)
    }
}

fn item_meta(id: &str, p: Provenance) -> ItemMeta {
    ItemMeta {
        id: id.into(),
        source_trace: None,
        source_obs: None,
        provenance: p,
        taint: p.taint(),
        split: None,
    }
}
fn item_content() -> ItemContent {
    ItemContent {
        input: "oi a@b.c".into(),
        expected_output: None,
        metadata: serde_json::Value::Null,
    }
}
fn person() -> PersonApproval {
    PersonApproval::for_tests("pessoa", 2, ApprovalOrigin::Ui).unwrap()
}

#[test]
fn approved_invariant_holds_in_storage() {
    let (_d, mut s) = open();
    let ds = s.create_dataset("d", DatasetKind::Sft, None).unwrap();
    let v = s.latest_version(ds.id).unwrap();

    let c = Item::<Candidate>::new(item_meta("ok", Provenance::User), item_content());
    s.save_candidate(v.id, &c).unwrap();
    let sc = c.scrub(&Mask, 1).unwrap();
    s.save_scrubbed(v.id, &sc).unwrap();
    let ap = sc.approve(person(), TaintDecision::Exclude).unwrap();
    s.save_approved(v.id, &ap).unwrap();
    // item externo fica só candidato
    let ext = Item::<Candidate>::new(
        item_meta("ext", Provenance::External(ExternalKind::Mail)),
        item_content(),
    );
    s.save_candidate(v.id, &ext).unwrap();

    let approved = s.approved_items(v.id).unwrap();
    assert_eq!(approved.len(), 1);
    assert_eq!(approved[0].content().input, "oi <EMAIL_1>");

    // O SQL recusa aprovado sem provas, mesmo por SQL cru.
    let raw = |n: u32, status: &str, report: Option<&str>, by: Option<&str>| {
        s.conn().execute(
            "INSERT INTO dataset_items(id,version_id,status,input,provenance,taint,scrub_report,approved_by,approved_ns)
             VALUES(?1,?2,?3,'x','user',0,?4,?5,?6)",
            rusqlite::params![format!("raw{n}"), v.id, status, report, by, by.map(|_| 1)],
        )
    };
    assert!(raw(1, "approved", None, Some("p")).is_err());
    assert!(raw(2, "approved", Some("{}"), None).is_err());
    assert!(raw(3, "approved", Some("{}"), Some("  ")).is_err());
    assert!(raw(4, "scrubbed", None, None).is_err());
    assert!(raw(5, "approved", Some("{}"), Some("p")).is_ok());
    // ...mas o caminho de exportação revalida e recusa o registro forjado (relatório mal formado/sem detectores)
    assert!(s.approved_items(v.id).is_err());
    // aprovado é imutável
    assert!(s
        .conn()
        .execute("UPDATE dataset_items SET input='outro' WHERE id='ok'", [])
        .is_err());
    assert!(s
        .conn()
        .execute(
            "UPDATE dataset_items SET status='rejected' WHERE id='ok'",
            []
        )
        .is_err());
}

#[test]
fn sealed_version_is_immutable() {
    let (_d, mut s) = open();
    let ds = s
        .create_dataset("avaliacao", DatasetKind::Eval, None)
        .unwrap();
    let v = s.latest_version(ds.id).unwrap();
    let c = Item::<Candidate>::new(item_meta("a", Provenance::User), item_content());
    s.save_candidate(v.id, &c).unwrap();
    let hash = s.seal_version(v.id).unwrap();
    assert_eq!(hash.len(), 64);
    assert!(s.save_candidate(v.id, &c).is_err());
    assert!(s.conn().execute("DELETE FROM dataset_items", []).is_err());
    // the seal itself: no unsealing, no new hash, no deleting the version, no second seal
    assert!(s.conn().execute("UPDATE dataset_versions SET sealed=0 WHERE id=?1", [v.id]).is_err());
    assert!(s.conn().execute("UPDATE dataset_versions SET content_hash='x' WHERE id=?1", [v.id]).is_err());
    assert!(s.conn().execute("DELETE FROM dataset_versions WHERE id=?1", [v.id]).is_err());
    assert!(s.seal_version(v.id).is_err());
    // sealing needs a hash; a version is never born sealed
    let v2 = s.new_version(ds.id).unwrap();
    assert!(s.conn().execute("UPDATE dataset_versions SET sealed=1 WHERE id=?1", [v2.id]).is_err());
    assert!(s
        .conn()
        .execute("INSERT INTO dataset_versions(dataset_id,n,sealed,content_hash) VALUES(?1,9,1,?2)", rusqlite::params![ds.id, "0".repeat(64)])
        .is_err());
    assert_eq!(s.versions_by_id(v.id).unwrap().unwrap().content_hash.as_deref(), Some(hash.as_str()));
    // every version keeps when it was created (Conjuntos shows it), the sealed one too, and the seal does not move it
    let created = |id: i64| -> Option<i64> {
        s.conn().query_row("SELECT created_ns FROM dataset_versions WHERE id=?1", [id], |r| r.get(0)).unwrap()
    };
    let (c1, c2) = (created(v.id).expect("v1 has a date"), created(v2.id).expect("v2 has a date"));
    assert!(c1 > 0 && c2 >= c1, "{c1} {c2}");
    assert!(s.conn().execute("UPDATE dataset_versions SET created_ns=1 WHERE id=?1", [v.id]).is_err(), "a sealed version keeps its date");
}

/// Someone who bypasses the triggers (drops them, edits the expected answer, puts them back) is caught on the next
/// read: every load of a sealed version checks it against its stamp. The expected answer is part of the stamp.
#[test]
fn a_sealed_version_edited_behind_the_store_is_refused_on_load() {
    let (_d, mut s) = open();
    let ds = s.create_dataset("aval", DatasetKind::Eval, None).unwrap();
    let v = s.latest_version(ds.id).unwrap();
    let mut content = item_content();
    content.expected_output = Some("resposta certa".into());
    let c = Item::<Candidate>::new(item_meta("a", Provenance::User), content);
    let ap = c.scrub(&Mask, 1).unwrap().approve(person(), TaintDecision::Exclude).unwrap();
    s.freeze_version(v.id, &[ap]).unwrap();
    assert_eq!(s.approved_items(v.id).unwrap().len(), 1);
    let triggers: Vec<(String, String)> = {
        let mut st = s
            .conn()
            .prepare("SELECT name, sql FROM sqlite_master WHERE type='trigger' AND tbl_name='dataset_items'")
            .unwrap();
        st.query_map([], |r| Ok((r.get(0)?, r.get(1)?))).unwrap().map(|x| x.unwrap()).collect()
    };
    for (n, _) in &triggers {
        s.conn().execute_batch(&format!("DROP TRIGGER {n}")).unwrap();
    }
    s.conn().execute("UPDATE dataset_items SET expected_output='outra resposta' WHERE id='a'", []).unwrap();
    for (_, sql) in &triggers {
        s.conn().execute_batch(sql).unwrap();
    }
    assert!(matches!(s.approved_items(v.id), Err(StoreError::Tampered(_))));
    assert!(matches!(s.item_records(v.id, None), Err(StoreError::Tampered(_))));
    assert!(matches!(s.verify_seal(v.id), Err(StoreError::Tampered(_))));
}

/// Freezing is one transaction: when an item cannot be written, nothing is written and the version stays open.
#[test]
fn a_failed_freeze_leaves_nothing_behind() {
    let (_d, mut s) = open();
    let ds = s.create_dataset("aval", DatasetKind::Eval, None).unwrap();
    let other = s.create_dataset("outro", DatasetKind::Sft, None).unwrap();
    let ov = s.latest_version(other.id).unwrap();
    let mk = |id: &str| {
        Item::<Candidate>::new(item_meta(id, Provenance::User), item_content())
            .scrub(&Mask, 1)
            .unwrap()
            .approve(person(), TaintDecision::Exclude)
            .unwrap()
    };
    // "b" already lives in another version: writing it into the frozen one fails after "a" was written
    s.save_approved(ov.id, &mk("b")).unwrap();
    let v = s.latest_version(ds.id).unwrap();
    assert!(s.freeze_version(v.id, &[mk("a"), mk("b")]).is_err());
    assert!(s.item_records(v.id, None).unwrap().is_empty());
    let after = s.versions_by_id(v.id).unwrap().unwrap();
    assert!(!after.sealed && after.content_hash.is_none());
}

#[test]
fn export_import_roundtrip_both_formats() {
    let (_d, mut s) = open();
    s.ingest(
        &[
            root(1, 1_000_000_000, "s1"),
            gen(1, 2, 1_100_000_000, "lfm3"),
            tool(1, 3, 1_200_000_000, "ls", Provenance::ToolLocal),
        ],
        &[],
    )
    .unwrap();
    s.add_scores(&[Score {
        id: "a".into(),
        trace_id: tid(1),
        observation_id: Some(sid(2)),
        name: "ok".into(),
        value: ScoreValue::Bool(true),
        source: ScoreSource::Signal,
        comment: Some("c".into()),
        ts_ns: 7,
    }])
    .unwrap();
    for fmt in [Format::Jsonl, Format::Langfuse] {
        let mut buf = Vec::new();
        let full = ExportOptions {
            include_content: true,
            ..Default::default()
        };
        let st = s.export_to(fmt, &full, &mut buf).unwrap();
        assert_eq!((st.traces, st.observations, st.scores), (1, 3, 1));
        let (_d2, mut t) = open();
        let ist = t
            .import_bytes(
                &buf,
                &ImportOptions {
                    trust: ImportTrust::AsOwn,
                },
            )
            .unwrap();
        assert_eq!(
            (ist.traces, ist.observations, ist.scores),
            (1, 3, 1),
            "{fmt:?}"
        );
        let a = s.get_trace(&tid(1).to_hex()).unwrap().unwrap();
        let b = t.get_trace(&tid(1).to_hex()).unwrap().unwrap();
        assert_eq!(a.observations, b.observations, "{fmt:?}");
        // pontuações vindas de arquivo nunca mantêm a origem declarada: ficam como IMPORTED
        let norm = |v: &[Score]| {
            v.iter()
                .cloned()
                .map(|mut x| {
                    x.source = ScoreSource::Imported;
                    x
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(norm(&a.scores), norm(&b.scores), "{fmt:?}");
        assert!(b.scores.iter().all(|x| x.source == ScoreSource::Imported));
        assert_eq!(a.trace.name, b.trace.name);
        assert_eq!(
            (a.row.tok_in, a.row.tok_out, a.row.obs_count),
            (b.row.tok_in, b.row.tok_out, b.row.obs_count)
        );
        // ida e volta estável: exportar de novo dá o mesmo texto
        let mut buf2 = Vec::new();
        t.export_to(fmt, &full, &mut buf2).unwrap();
        assert_eq!(
            // a origem das pontuações vira IMPORTED ao importar
            String::from_utf8(buf)
                .unwrap()
                .replace("SIGNAL", "IMPORTED")
                .lines()
                .skip(1)
                .collect::<Vec<_>>(),
            String::from_utf8(buf2)
                .unwrap()
                .lines()
                .skip(1)
                .collect::<Vec<_>>(),
            "{fmt:?}"
        );
    }
}

#[test]
fn import_defaults_to_external_and_taints() {
    let (_d, mut s) = open();
    s.ingest(&[root(1, 1_000, "s1"), gen(1, 2, 1_100, "m")], &[])
        .unwrap();
    let mut buf = Vec::new();
    s.export_to(Format::Langfuse, &ExportOptions::default(), &mut buf)
        .unwrap();
    let (_d2, mut t) = open();
    t.import_bytes(&buf, &ImportOptions::default()).unwrap();
    // o rastro importado vive no próprio espaço de nomes: id novo, original guardado nos metadados
    let rows = t
        .list_traces(&TraceFilter::default(), 5, None)
        .unwrap()
        .rows;
    assert_eq!(rows.len(), 1);
    assert_ne!(rows[0].id, tid(1));
    let d = t.get_trace(&rows[0].id.to_hex()).unwrap().unwrap();
    assert_eq!(
        d.trace.metadata["imported"]["original_trace_id"],
        tid(1).to_hex()
    );
    assert!(d.row.provenance.is_external());
    assert!(d.row.taint.contains(ExternalKind::File));
    assert!(d
        .observations
        .iter()
        .all(|o| o.provenance.is_external() && !o.taint.is_empty()));
}

#[test]
fn langfuse_foreign_shapes_import() {
    let (_d, mut s) = open();
    let doc = serde_json::json!({"batch":[
      {"type":"trace-create","body":{"id":"abc-not-hex","name":"t","sessionId":"x","timestamp":"2025-10-09T08:53:20.000Z"}},
      {"type":"generation-create","body":{"id":"g1","traceId":"abc-not-hex","name":"g","model":"gpt","startTime":"2025-10-09T08:53:21Z","endTime":"2025-10-09T08:53:22Z","usage":{"input":5,"output":6}}},
      {"type":"score-create","body":{"id":"s1","traceId":"abc-not-hex","name":"q","value":0.5}},
      {"type":"lixo","body":{}}
    ]});
    let st = s
        .import_bytes(doc.to_string().as_bytes(), &ImportOptions::default())
        .unwrap();
    assert_eq!((st.traces, st.observations, st.scores), (1, 1, 1));
    let r = &s
        .list_traces(&TraceFilter::default(), 5, None)
        .unwrap()
        .rows[0];
    assert_eq!((r.tok_in, r.tok_out), (5, 6));
    // trace sem observações (forma do GET /traces)
    let one = serde_json::json!({"id":"0af7651916cd43dd8448eb211c80319c","name":"solo","timestamp":"2025-10-09T08:53:20Z"});
    s.import_bytes(one.to_string().as_bytes(), &ImportOptions::default())
        .unwrap();
    assert_eq!(s.totals().unwrap().traces, 2);
    // lixo
    assert!(s
        .import_bytes(b"{nao e json", &ImportOptions::default())
        .is_err());
    assert!(s
        .import_bytes(&[0xff, 0xfe], &ImportOptions::default())
        .is_err());
}

#[test]
fn export_only_has_approved_items_and_no_content_by_default() {
    let (_d, mut s) = open();
    let ds = s.create_dataset("d", DatasetKind::Sft, None).unwrap();
    let v = s.latest_version(ds.id).unwrap();
    let cand = Item::<Candidate>::new(item_meta("c", Provenance::User), item_content());
    s.save_candidate(v.id, &cand).unwrap();
    let ok = Item::<Candidate>::new(item_meta("a", Provenance::User), item_content())
        .scrub(&Mask, 1)
        .unwrap()
        .approve(person(), TaintDecision::Exclude)
        .unwrap();
    s.save_approved(v.id, &ok).unwrap();
    for fmt in [Format::Jsonl, Format::Langfuse] {
        let mut buf = Vec::new();
        let st = s
            .export_to(fmt, &ExportOptions::default(), &mut buf)
            .unwrap();
        assert_eq!(st.dataset_items, 1);
        let text = String::from_utf8(buf).unwrap();
        assert!(!text.contains("a@b.c"), "bruto vazou: {fmt:?}");
        assert!(text.contains("<EMAIL_1>"));
    }
}

#[test]
fn backup_counters_and_schema() {
    let (d, mut s) = open();
    s.ingest(&[root(1, 1, "s")], &[]).unwrap();
    s.add_counters(&[("dropped", 3), ("dropped", 2), ("x", 0)])
        .unwrap();
    assert_eq!(s.counter("dropped").unwrap(), 5);
    assert_eq!(
        s.schema_version().unwrap(),
        train_store::schema::MIGRATIONS.len() as i64
    );
    let out = d.path().join("bk");
    train_store::paths::ensure_private_dir(&out).unwrap();
    s.backup_to(&out.join("b.db")).unwrap();
    assert!(s.backup_to(&out.join("b.db")).is_err());
    assert!(s.integrity_check().unwrap());
}

#[test]
fn reopen_keeps_data_and_read_only_works() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("k/t");
    {
        let mut s = Store::open(&dir).unwrap();
        s.ingest(&[root(1, 1, "s")], &[]).unwrap();
    }
    let s = Store::open(&dir).unwrap();
    assert_eq!(s.totals().unwrap().traces, 1);
    let ro = Store::open_with(
        &dir,
        StoreOptions {
            read_only: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(ro.totals().unwrap().traces, 1);
}

#[test]
fn has_score_keeps_only_traces_with_some_score() {
    let (_d, mut s) = open();
    let score = Score {
        id: "sig-1-approval".into(),
        trace_id: tid(1),
        observation_id: None,
        name: "approval".into(),
        value: ScoreValue::Bool(true),
        source: ScoreSource::Signal,
        comment: None,
        ts_ns: 1_000_500,
    };
    s.ingest(&[root(1, 1_000_000, "s1")], &[score]).unwrap();
    s.ingest(&[root(2, 2_000_000, "s1")], &[]).unwrap();
    let with = s
        .list_traces(
            &TraceFilter {
                has_score: true,
                ..Default::default()
            },
            10,
            None,
        )
        .unwrap();
    assert_eq!(with.rows.len(), 1);
    assert_eq!(with.rows[0].id, tid(1));
    let all = s.list_traces(&TraceFilter::default(), 10, None).unwrap();
    assert_eq!(all.rows.len(), 2);
}

#[test]
fn queued_keeps_only_traces_waiting_in_the_approval_queue() {
    let (_d, mut s) = open();
    s.ingest(&[root(1, 1_000_000, "s1")], &[]).unwrap();
    s.ingest(&[root(2, 2_000_000, "s1")], &[]).unwrap();
    s.ingest(&[root(3, 3_000_000, "s1")], &[]).unwrap();
    let ds = s.create_dataset("d", DatasetKind::Sft, None).unwrap();
    let v = s.latest_version(ds.id).unwrap();
    let of = |id: &str, n| {
        let mut m = item_meta(id, Provenance::User);
        m.source_trace = Some(tid(n));
        Item::<Candidate>::new(m, item_content())
    };
    // 1 waits; 2 was approved, so it no longer does; 3 never made an item
    s.save_candidate(v.id, &of("a", 1)).unwrap();
    let b = of("b", 2);
    s.save_candidate(v.id, &b).unwrap();
    let b = b.scrub(&Mask, 1).unwrap();
    s.save_scrubbed(v.id, &b).unwrap();
    let b = b.approve(person(), TaintDecision::Exclude).unwrap();
    s.save_approved(v.id, &b).unwrap();
    let f = TraceFilter {
        queued: true,
        ..Default::default()
    };
    let rows = s.list_traces(&f, 10, None).unwrap().rows;
    assert_eq!(rows.iter().map(|r| r.id).collect::<Vec<_>>(), [tid(1)]);
    // held back (1: a secret came up; 2: cut before its root ended): its item may still wait, the trace is not listed
    for held in [1, 2] {
        let c = s.conn();
        c.execute("UPDATE traces SET withheld = ?1 WHERE start_ns = 1000000", [held]).unwrap();
        assert_eq!(c.changes(), 1);
        assert!(s.list_traces(&f, 10, None).unwrap().rows.is_empty());
    }
}
