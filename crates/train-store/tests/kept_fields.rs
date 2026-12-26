//! Todo campo que a exportação sem conteúdo mantém passa pelo seu validador na importação E na exportação:
//! sentinelas plantadas (com espaços, então inválidas para o formato) nunca chegam ao banco nem ao arquivo exportado.
use serde_json::{json, Value};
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

/// Sentinelas em campos MANTIDOS pela exportação sem conteúdo (todas inválidas para o validador do campo).
const KEPT: &[&str] = &[
    "SENT SESSION",
    "SENT AGENT",
    "SENT MODEL",
    "SENT TOOL",
    "SENT LEVEL",
    "SENT FINISH",
    "SENT CALLID",
    "SENT RESULT ID",
    "SENT LEN",
    "SENT BUCKET",
    "SENT PARAM",
    "SENT SCORE ID",
];
/// Sentinelas em campos de texto livre (nunca exportados sem conteúdo).
const FREE: &[&str] = &[
    "SENT TRACE NAME",
    "SENT OBS NAME",
    "SENT STATUS",
    "SENT USER",
    "SENT TAG",
    "SENT RELEASE",
    "SENT INPUT",
    "SENT OUTPUT",
    "SENT PROMPT",
    "SENT FREE META",
    "SENT SCORE NAME",
    "SENT COMMENT",
    "SENT CATEGORY",
];

fn planted_jsonl() -> Vec<u8> {
    let mut tr = Trace::new(tid(2), "SENT TRACE NAME");
    tr.session_id = Some("SENT SESSION".into());
    tr.agent_id = Some("SENT AGENT".into());
    tr.user_id = Some("SENT USER".into());
    tr.tags = vec!["SENT TAG".into()];
    tr.release = Some("SENT RELEASE".into());
    tr.input = Some("SENT INPUT".into());
    tr.output = Some("SENT OUTPUT".into());
    tr.end_ns = 10;

    let mut root = Observation::new(tid(2), sid(1), ObsKind::Span, "SENT OBS NAME");
    root.end_ns = 10;
    let mut call = Observation::new(tid(2), sid(2), ObsKind::Generation, "SENT OBS NAME");
    call.parent_id = Some(sid(1));
    call.model = Some("SENT MODEL".into());
    call.finish_reason = Some("SENT FINISH".into());
    call.model_params = Some(json!({"temperature": 0.5, "nota": "SENT PARAM"}));
    call.status_message = Some("SENT STATUS".into());
    call.prompt_name = Some("SENT PROMPT".into());
    call.input = Some("SENT INPUT".into());
    call.output = Some("SENT OUTPUT".into());
    call.usage_in = 11;
    call.end_ns = 20;
    call.metadata = json!({
        "tool_result_ids": ["SENT RESULT ID", "call_0123456789abcdef"],
        "attrs": {"kalango.output.length": "SENT LEN", "kalango.content.length": 7,
                  "kalango.output.length_bucket": "SENT BUCKET", "kalango.input.length_bucket": "<1KiB"},
        "livre": "SENT FREE META"
    });
    let mut tool = Observation::new(tid(2), sid(3), ObsKind::Tool, "SENT OBS NAME");
    tool.parent_id = Some(sid(1));
    tool.tool_name = Some("SENT TOOL".into());
    tool.tool_level = Some("SENT LEVEL".into());
    tool.tool_call_id = Some("SENT CALLID".into());
    tool.end_ns = 30;
    let mut tool_ok = Observation::new(tid(2), sid(4), ObsKind::Tool, "x");
    tool_ok.parent_id = Some(sid(1));
    tool_ok.tool_name = Some("arquivos.ler".into());
    tool_ok.tool_level = Some("usuario".into());
    tool_ok.tool_call_id = Some("call_0123456789abcdef".into());
    tool_ok.end_ns = 31;

    let scores = vec![
        Score {
            id: "SENT SCORE ID".into(),
            trace_id: tid(2),
            observation_id: None,
            name: "SENT SCORE NAME".into(),
            value: ScoreValue::Cat("SENT CATEGORY".into()),
            source: ScoreSource::Annotation,
            comment: Some("SENT COMMENT".into()),
            ts_ns: 1,
        },
        Score {
            id: "ok-1".into(),
            trace_id: tid(2),
            observation_id: None,
            name: "thumbs".into(),
            value: ScoreValue::Num(0.75),
            source: ScoreSource::Annotation,
            comment: None,
            ts_ns: 2,
        },
    ];
    let header = json!({"kind":"header","format":"kalango-train.jsonl","version":1});
    let line = json!({"kind":"trace","trace":tr,"observations":[root, call, tool, tool_ok],"scores":scores});
    format!("{header}\n{line}\n").into_bytes()
}

fn open() -> (tempfile::TempDir, Store) {
    let d = tempfile::tempdir().unwrap();
    let s = Store::open(&d.path().join("k/t")).unwrap();
    (d, s)
}

fn export(s: &Store, fmt: Format) -> String {
    let mut buf = Vec::new();
    s.export_to(fmt, &ExportOptions::default(), &mut buf)
        .unwrap();
    String::from_utf8(buf).unwrap()
}

fn assert_clean(text: &str, sentinels: &[&str], what: &str) {
    for sent in sentinels {
        assert!(!text.contains(sent), "{what}: vazou {sent:?}");
    }
}

/// Texto de todas as colunas dos campos mantidos, no banco.
fn kept_columns(s: &Store) -> String {
    let c = s.conn();
    let mut out = String::new();
    let mut q = |sql: &str| {
        let mut st = c.prepare(sql).unwrap();
        let n = st.column_count();
        let mut rows = st.query([]).unwrap();
        while let Some(r) = rows.next().unwrap() {
            for i in 0..n {
                if let Ok(v) = r.get::<_, Option<String>>(i) {
                    out.push_str(&v.unwrap_or_default());
                }
                out.push('|');
            }
        }
    };
    q("SELECT session_id, agent_id FROM traces");
    q("SELECT model, tool_name, tool_level, finish_reason, tool_call_id, model_params FROM observations");
    q("SELECT id FROM scores");
    out
}

#[test]
fn import_discards_invalid_kept_fields_and_the_content_free_export_leaks_nothing() {
    for trust in [ImportTrust::External, ImportTrust::AsOwn] {
        let (_d, mut s) = open();
        let st = s
            .import_bytes(&planted_jsonl(), &ImportOptions { trust })
            .unwrap();
        assert_eq!(st.traces, 1, "{trust:?}");
        assert!(
            st.sanitized >= 10,
            "{trust:?}: só {} valores descartados",
            st.sanitized
        );

        // 1. no banco: nenhum campo mantido guarda sentinela
        assert_clean(
            &kept_columns(&s),
            KEPT,
            &format!("{trust:?}: colunas mantidas"),
        );
        let d = s
            .get_trace(
                &s.list_traces(&TraceFilter::default(), 5, None)
                    .unwrap()
                    .rows[0]
                    .id
                    .to_hex(),
            )
            .unwrap()
            .unwrap();
        let meta_text = serde_json::to_string(
            &d.observations
                .iter()
                .map(|o| &o.metadata)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        for sent in ["SENT RESULT ID", "SENT LEN", "SENT BUCKET"] {
            assert!(
                !meta_text.contains(sent),
                "{trust:?}: {sent} ficou nos metadados"
            );
        }
        // o que é válido sobrevive, e o texto livre importado continua só como dado importado (não é campo mantido)
        assert!(
            meta_text.contains("call_0123456789abcdef")
                && meta_text.contains("<1KiB")
                && meta_text.contains("\"kalango.content.length\":7")
        );
        assert!(d
            .observations
            .iter()
            .any(|o| o.tool_call_id.as_deref() == Some("call_0123456789abcdef")));
        assert!(d
            .observations
            .iter()
            .any(|o| o.tool_name.as_deref() == Some("arquivos.ler")));

        // 2. exportação sem conteúdo, nos dois formatos: nenhuma sentinela, de campo mantido ou livre
        for fmt in [Format::Jsonl, Format::Langfuse] {
            let text = export(&s, fmt);
            assert_clean(&text, KEPT, &format!("{trust:?}/{fmt:?}: campos mantidos"));
            assert_clean(&text, FREE, &format!("{trust:?}/{fmt:?}: texto livre"));
            assert!(
                text.contains("call_0123456789abcdef") && text.contains("tool-1") && !text.contains("arquivos.ler"),
                "{fmt:?}"
            );
            assert!(text.contains("0.75"), "{fmt:?}");
        }
    }
}

#[test]
fn the_export_validates_again_even_when_the_database_was_tampered_with() {
    let (_d, mut s) = open();
    // dado limpo, gravado pelo caminho normal
    let file = serde_json::to_vec(&json!({"traces":[{"id": tid(3).to_hex(), "name":"t", "sessionId":"s-1",
        "observations":[{"id": sid(2).to_hex(), "type":"GENERATION","name":"c","model":"lfm3"},
                        {"id": sid(3).to_hex(), "type":"TOOL","name":"x","metadata":{"kalango":{"tool_name":"ls","tool_call_id":"call_0123456789abcdef"}}}],
        "scores":[{"id":"ok","name":"thumbs","value":1}]}]}))
    .unwrap();
    s.import_bytes(
        &file,
        &ImportOptions {
            trust: ImportTrust::AsOwn,
        },
    )
    .unwrap();
    assert_clean(&export(&s, Format::Jsonl), KEPT, "antes de adulterar");
    // adultera o banco por SQL cru, contornando a importação
    let c = s.conn();
    c.execute(
        "UPDATE traces SET session_id='SENT SESSION', agent_id='SENT AGENT'",
        [],
    )
    .unwrap();
    c.execute(
        "UPDATE observations SET model='SENT MODEL', tool_name='SENT TOOL', tool_level='SENT LEVEL',
           finish_reason='SENT FINISH', tool_call_id='SENT CALLID', model_params='{\"nota\":\"SENT PARAM\",\"t\":0.5}',
           metadata='{\"tool_result_ids\":[\"SENT RESULT ID\"],\"attrs\":{\"kalango.output.length\":\"SENT LEN\",
                      \"kalango.output.length_bucket\":\"SENT BUCKET\"},\"livre\":\"SENT FREE META\"}'",
        [],
    )
    .unwrap();
    c.execute(
        "UPDATE scores SET id='SENT SCORE ID', name='SENT SCORE NAME', comment='SENT COMMENT'",
        [],
    )
    .unwrap();
    for fmt in [Format::Jsonl, Format::Langfuse] {
        let text = export(&s, fmt);
        assert_clean(
            &text,
            KEPT,
            &format!("{fmt:?}: banco adulterado, campos mantidos"),
        );
        assert_clean(
            &text,
            FREE,
            &format!("{fmt:?}: banco adulterado, texto livre"),
        );
    }
}

#[test]
fn the_langfuse_import_path_is_validated_too() {
    let (_d, mut s) = open();
    let file = serde_json::to_vec(&json!({"traces":[{
        "id": tid(4).to_hex(), "name": "SENT TRACE NAME", "sessionId": "SENT SESSION", "userId": "SENT USER",
        "tags": ["SENT TAG"], "release": "SENT RELEASE",
        "metadata": {"kalango": {"agent_id": "SENT AGENT"}},
        "observations": [
            {"id": sid(2).to_hex(), "type": "GENERATION", "name": "SENT OBS NAME", "model": "SENT MODEL",
             "modelParameters": {"nota": "SENT PARAM", "t": 0.2}, "statusMessage": "SENT STATUS",
             "input": "SENT INPUT", "output": "SENT OUTPUT",
             "metadata": {"tool_result_ids": ["SENT RESULT ID"], "livre": "SENT FREE META"}},
            {"id": sid(3).to_hex(), "type": "TOOL", "name": "x",
             "metadata": {"kalango": {"tool_name": "SENT TOOL", "tool_level": "SENT LEVEL",
                                      "tool_call_id": "SENT CALLID", "finish_reason": "SENT FINISH"}}}],
        "scores": [{"id": "SENT SCORE ID", "name": "SENT SCORE NAME", "value": 1.0, "comment": "SENT COMMENT"}]
    }]}))
    .unwrap();
    for trust in [ImportTrust::External, ImportTrust::AsOwn] {
        let (_d2, mut t) = open();
        let st = t.import_bytes(&file, &ImportOptions { trust }).unwrap();
        assert!(st.sanitized >= 6, "{trust:?}: {}", st.sanitized);
        assert_clean(&kept_columns(&t), KEPT, &format!("{trust:?}: colunas"));
        for fmt in [Format::Jsonl, Format::Langfuse] {
            let text = export(&t, fmt);
            assert_clean(&text, KEPT, &format!("{trust:?}/{fmt:?}"));
            assert_clean(&text, FREE, &format!("{trust:?}/{fmt:?}"));
        }
    }
    let _ = &mut s;
}

/// What says nothing of anyone goes out as it is; the names someone chose go out as a number.
#[test]
fn known_values_go_out_untouched_and_names_as_numbers() {
    let (_d, mut s) = open();
    let mut o = Observation::new(tid(5), sid(1), ObsKind::Tool, "execute_tool ls");
    o.tool_name = Some("ls".into());
    o.tool_level = Some("observar".into());
    o.tool_call_id = Some("call_0123456789abcdef".into());
    o.model = Some("LiquidAI/lfm3-1.7b_q8.gguf".into());
    o.finish_reason = Some("tool_calls".into());
    o.model_params = Some(json!({"temperature": 0.7}));
    o.metadata = json!({"tool_result_ids": ["call_aaaaaaaaaaaaaaaa"],
                        "attrs": {"kalango.output.length": 345, "kalango.output.length_bucket": ">=64KiB"}});
    o.end_ns = 5;
    s.ingest(
        &[IngestObs {
            obs: o.clone(),
            root: Some(TraceFields {
                name: "t".into(),
                session_id: Some("sessao-1".into()),
                agent_id: Some("agente".into()),
                ..Default::default()
            }),
        }],
        &[],
    )
    .unwrap();
    for fmt in [Format::Jsonl, Format::Langfuse] {
        let text = export(&s, fmt);
        for must in [
            "execute_tool tool-1",
            "observar",
            "call_0123456789abcdef",
            "LiquidAI/lfm3-1.7b_q8.gguf",
            "tool_calls",
            "call_aaaaaaaaaaaaaaaa",
            ">=64KiB",
            "345",
            "session-1",
            "agent-1",
        ] {
            assert!(text.contains(must), "{fmt:?}: faltou {must}");
        }
        for never in ["\"ls\"", "sessao-1", "\"agente\""] {
            assert!(!text.contains(never), "{fmt:?}: {never}");
        }
    }
    let _: Value = Value::Null;
}
