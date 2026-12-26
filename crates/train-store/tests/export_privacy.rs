//! A exportação sem conteúdo é uma lista de permissão: nenhum texto livre sai, em nenhum dos dois formatos.
use train_core::privacy::*;
use train_core::*;
use train_store::interop::{ExportOptions, Format};
use train_store::*;

fn tid() -> TraceId {
    TraceId::from_slice(&[7; 16]).unwrap()
}
fn sid(n: u8) -> SpanId {
    SpanId::from_slice(&[n; 8]).unwrap()
}

const SENTINELS: &[&str] = &[
    "SENT-TRACE-NAME",
    "SENT-USER",
    "SENT-TAG",
    "SENT-RELEASE",
    "SENT-VERSION",
    "SENT-TRACE-IN",
    "SENT-TRACE-OUT",
    "SENT-TRACE-META",
    "SENT-OBS-NAME",
    "SENT-OBS-IN",
    "SENT-OBS-OUT",
    "SENT-STATUS",
    "SENT-FINISH",
    "SENT-PROMPT",
    "SENT-OBS-META",
    "SENT-PARAM",
    "SENT-LEVEL",
    "SENT-SCORE-NAME",
    "SENT-COMMENT",
    "SENT-CATEGORY",
    "SENT-ITEM-META",
    "SENT-TOOLLEVEL",
];

fn planted() -> (tempfile::TempDir, Store) {
    let d = tempfile::tempdir().unwrap();
    let mut s = Store::open(&d.path().join("k/t")).unwrap();
    let mut root = Observation::new(tid(), sid(1), ObsKind::Span, "SENT-OBS-NAME-root");
    root.end_ns = 10;
    root.provenance = Provenance::Agent;
    root.status_message = Some("SENT-STATUS-root".into());
    root.metadata = serde_json::json!({"x": "SENT-OBS-META"});
    let mut chat = Observation::new(tid(), sid(2), ObsKind::Generation, "SENT-OBS-NAME-chat");
    chat.parent_id = Some(sid(1));
    chat.model = Some("lfm3".into());
    chat.usage_in = 11;
    chat.usage_out = 7;
    chat.input = Some("SENT-OBS-IN".into());
    chat.output = Some("SENT-OBS-OUT".into());
    chat.finish_reason = Some("SENT-FINISH".into());
    chat.prompt_name = Some("SENT-PROMPT".into());
    chat.model_params = Some(serde_json::json!({"temperature": 0.5, "nota": "SENT-PARAM"}));
    chat.status_message = Some("SENT-STATUS-chat".into());
    chat.provenance = Provenance::Agent;
    chat.end_ns = 20;
    let mut tool = Observation::new(tid(), sid(3), ObsKind::Tool, "SENT-OBS-NAME-tool");
    tool.parent_id = Some(sid(1));
    tool.tool_name = Some("ls".into());
    tool.tool_level = Some("SENT-TOOLLEVEL".into());
    tool.approval = Some(Approval::Approved);
    tool.provenance = Provenance::ToolLocal;
    tool.end_ns = 30;
    let fields = TraceFields {
        name: "SENT-TRACE-NAME".into(),
        session_id: Some("sessao-1".into()),
        user_id: Some("SENT-USER".into()),
        agent_id: Some("agente".into()),
        tags: vec!["SENT-TAG".into()],
        release: Some("SENT-RELEASE".into()),
        version: Some("SENT-VERSION".into()),
        input: Some("SENT-TRACE-IN".into()),
        output: Some("SENT-TRACE-OUT".into()),
        metadata: serde_json::json!({"k": "SENT-TRACE-META"}),
    };
    s.ingest(
        &[
            IngestObs {
                obs: root,
                root: Some(fields),
            },
            IngestObs {
                obs: chat,
                root: None,
            },
            IngestObs {
                obs: tool,
                root: None,
            },
        ],
        &[
            Score {
                id: "a".into(),
                trace_id: tid(),
                observation_id: None,
                name: "SENT-SCORE-NAME".into(),
                value: ScoreValue::Num(0.75),
                source: ScoreSource::Signal,
                comment: Some("SENT-COMMENT".into()),
                ts_ns: 5,
            },
            Score {
                id: "b".into(),
                trace_id: tid(),
                observation_id: Some(sid(3)),
                name: "tool_approval".into(),
                value: ScoreValue::Cat("SENT-CATEGORY".into()),
                source: ScoreSource::Signal,
                comment: None,
                ts_ns: 6,
            },
        ],
    )
    .unwrap();
    // um item aprovado com metadados de texto livre (o scrub só trata entrada/saída esperada)
    let ds = s
        .create_dataset("conjunto", DatasetKind::Sft, None)
        .unwrap();
    let v = s.latest_version(ds.id).unwrap();
    struct M;
    impl Scrubber for M {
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
    let item = Item::<Candidate>::new(
        ItemMeta {
            id: "i".into(),
            source_trace: None,
            source_obs: None,
            provenance: Provenance::User,
            taint: Taint::NONE,
            split: None,
        },
        ItemContent {
            input: "entrada limpa".into(),
            expected_output: None,
            metadata: serde_json::json!({"m": "SENT-ITEM-META"}),
        },
    )
    .scrub(&M, 1)
    .unwrap()
    .approve(
        PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::Ui).unwrap(),
        TaintDecision::Exclude,
    )
    .unwrap();
    s.save_approved(v.id, &item).unwrap();
    (d, s)
}

#[test]
fn export_without_content_contains_no_planted_free_text_in_either_format() {
    let (_d, s) = planted();
    for fmt in [Format::Jsonl, Format::Langfuse] {
        let mut buf = Vec::new();
        s.export_to(fmt, &ExportOptions::default(), &mut buf)
            .unwrap();
        let text = String::from_utf8(buf).unwrap();
        for sentinel in SENTINELS {
            assert!(!text.contains(sentinel), "{fmt:?}: vazou {sentinel}");
        }
        // o que a lista de permissão mantém continua lá
        assert!(text.contains(&tid().to_hex()));
        assert!(text.contains("lfm3") && text.contains("execute_tool tool-1"));
        assert!(
            text.contains("entrada limpa"),
            "item aprovado e limpo continua exportável"
        );
        assert!(text.contains("0.75"));
        assert!(!text.contains("SENT-TOOLLEVEL"));
        assert!(text.contains("\"temperature\""));
    }
    // sanidade: com conteúdo, os marcadores existem (o teste enxerga o que procura)
    let mut buf = Vec::new();
    s.export_to(
        Format::Jsonl,
        &ExportOptions {
            include_content: true,
            ..Default::default()
        },
        &mut buf,
    )
    .unwrap();
    let text = String::from_utf8(buf).unwrap();
    assert!(text.contains("SENT-OBS-IN") && text.contains("SENT-STATUS-chat"));
}
