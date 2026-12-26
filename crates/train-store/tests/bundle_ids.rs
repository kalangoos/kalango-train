//! Um pacote de importação cujos filhos (observações/pontuações) apontam para OUTRO rastro é recusado inteiro:
//! nada local é tocado, em nenhum modo e em nenhum formato.
use train_core::*;
use train_store::interop::{ImportOptions, ImportTrust};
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

fn local() -> (tempfile::TempDir, Store, TraceDetail) {
    let d = tempfile::tempdir().unwrap();
    let mut s = Store::open(&d.path().join("k/t")).unwrap();
    let mut o = Observation::new(tid(1), sid(1), ObsKind::Generation, "chat local");
    o.model = Some("lfm3".into());
    o.usage_in = 10;
    o.end_ns = 100;
    o.provenance = Provenance::Agent;
    s.ingest(
        &[IngestObs {
            obs: o,
            root: Some(TraceFields {
                name: "turno local".into(),
                ..Default::default()
            }),
        }],
        &[Score {
            id: "s1".into(),
            trace_id: tid(1),
            observation_id: None,
            name: "util".into(),
            value: ScoreValue::Num(1.0),
            source: ScoreSource::Annotation,
            comment: Some("local".into()),
            ts_ns: 1,
        }],
    )
    .unwrap();
    let before = s.get_trace(&tid(1).to_hex()).unwrap().unwrap();
    (d, s, before)
}

/// JSONL do Kalango: rastro novo (T2) com uma observação e uma pontuação que apontam para T1, que já existe.
fn jsonl_with_stray_children() -> Vec<u8> {
    let header = serde_json::json!({"kind":"header","format":"kalango-train.jsonl","version":1});
    let mut own = Observation::new(tid(2), sid(1), ObsKind::Span, "novo");
    own.end_ns = 5;
    let mut stray = Observation::new(tid(1), sid(9), ObsKind::Span, "INTRUSA");
    stray.end_ns = 6;
    let stray_score = Score {
        id: "intrusa".into(),
        trace_id: tid(1),
        observation_id: None,
        name: "util".into(),
        value: ScoreValue::Num(0.0),
        source: ScoreSource::Annotation,
        comment: Some("INTRUSA".into()),
        ts_ns: 2,
    };
    let line = serde_json::json!({
        "kind": "trace",
        "trace": Trace::new(tid(2), "novo"),
        "observations": [own, stray],
        "scores": [stray_score],
    });
    format!("{header}\n{line}\n").into_bytes()
}

fn langfuse_with_stray_children() -> Vec<u8> {
    serde_json::json!({"traces":[{
        "id": tid(2).to_hex(), "name": "novo", "timestamp": "2025-10-09T08:53:20Z",
        "observations": [
            {"id": sid(1).to_hex(), "type": "SPAN", "name": "novo"},
            {"id": sid(9).to_hex(), "traceId": tid(1).to_hex(), "type": "SPAN", "name": "INTRUSA"}],
        "scores": [{"id": "intrusa", "traceId": tid(1).to_hex(), "name": "util", "value": 0.0,
                    "comment": "INTRUSA"}]
    }]})
    .to_string()
    .into_bytes()
}

#[test]
fn stray_children_never_touch_an_existing_trace_in_any_mode_or_format() {
    for (label, file) in [
        ("jsonl", jsonl_with_stray_children()),
        ("langfuse", langfuse_with_stray_children()),
    ] {
        for trust in [ImportTrust::External, ImportTrust::AsOwn] {
            let (_d, mut s, before) = local();
            let st = s.import_bytes(&file, &ImportOptions { trust }).unwrap();
            assert_eq!(
                st.traces, 0,
                "{label}/{trust:?}: o pacote inconsistente foi aceito"
            );
            assert!(st.skipped >= 1, "{label}/{trust:?}");
            let after = s.get_trace(&tid(1).to_hex()).unwrap().unwrap();
            assert_eq!(after, before, "{label}/{trust:?}: o rastro local mudou");
            // nada do pacote entrou em lugar nenhum
            let t = s.totals().unwrap();
            assert_eq!((t.traces, t.observations), (1, 1), "{label}/{trust:?}");
            let n: i64 = s
                .conn()
                .query_row("SELECT COUNT(*) FROM scores", [], |r| r.get(0))
                .unwrap();
            assert_eq!(n, 1, "{label}/{trust:?}");
        }
    }
}

#[test]
fn consistent_bundles_still_import_and_a_consistent_one_targeting_an_existing_trace_is_skipped() {
    // pacote coerente de rastro novo: entra
    let mut own = Observation::new(tid(2), sid(1), ObsKind::Span, "novo");
    own.end_ns = 5;
    let header = serde_json::json!({"kind":"header","format":"kalango-train.jsonl","version":1});
    let ok = serde_json::json!({"kind":"trace","trace":Trace::new(tid(2), "novo"),
                                "observations":[own], "scores":[]});
    let file = format!("{header}\n{ok}\n").into_bytes();
    for trust in [ImportTrust::External, ImportTrust::AsOwn] {
        let (_d, mut s, _) = local();
        let st = s.import_bytes(&file, &ImportOptions { trust }).unwrap();
        assert_eq!((st.traces, st.observations), (1, 1), "{trust:?}");
        assert_eq!(s.totals().unwrap().traces, 2);
    }
    // pacote totalmente coerente, mas com o id de um rastro local: AsOwn pula, External vai para outro id
    let mut same = Observation::new(tid(1), sid(7), ObsKind::Span, "mesmo id");
    same.end_ns = 5;
    let line = serde_json::json!({"kind":"trace","trace":Trace::new(tid(1), "mesmo"),
                                  "observations":[same], "scores":[]});
    let file = format!("{header}\n{line}\n").into_bytes();
    let (_d, mut s, before) = local();
    let st = s
        .import_bytes(
            &file,
            &ImportOptions {
                trust: ImportTrust::AsOwn,
            },
        )
        .unwrap();
    assert_eq!((st.traces, st.skipped), (0, 1));
    assert_eq!(s.get_trace(&tid(1).to_hex()).unwrap().unwrap(), before);
    let st = s
        .import_bytes(
            &file,
            &ImportOptions {
                trust: ImportTrust::External,
            },
        )
        .unwrap();
    assert_eq!(st.traces, 1);
    assert_eq!(s.get_trace(&tid(1).to_hex()).unwrap().unwrap(), before);
    assert_eq!(s.totals().unwrap().traces, 2);
}
