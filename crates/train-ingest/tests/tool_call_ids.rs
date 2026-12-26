//! Id (alias) da chamada de ferramenta e a ligação resultado -> span da ferramenta; taint introduzido pela raiz.
mod common;
use common::*;
use serde_json::Value;
use train_core::*;
use train_ingest::normalize::{normalize, NormConfig};
use train_ingest::otlp::*;
use train_store::{Store, TraceFilter};

const A: &str = "call_0123456789abcdef";
const B: &str = "call_fedcba9876543210";

fn norm(req: &ExportTraceServiceRequest) -> train_ingest::Normalized {
    normalize(req, &NormConfig::default())
}

fn tool_with_id(n: u8, start: u64, name: &str, id: &str) -> Span {
    let mut t = tool_span(1, n, 1, start, name);
    t.attributes.push(kv_str("gen_ai.tool.call.id", id));
    t
}

fn tool_result_msg(id: &str, body: &str) -> SpanEvent {
    event(
        "gen_ai.tool.message",
        vec![kv_str("content", body), kv_str("kalango.tool.call.id", id)],
    )
}

// ---------------------------------------------------------------- aceitação do id

#[test]
fn valid_ids_are_stored_on_the_tool_observation_from_either_key() {
    for id in [
        A,
        B,
        "toolu_01A",
        "abc-123",
        "a.b:c_d",
        "12345678901234567890",
    ] {
        assert!(is_tool_call_id(id), "{id}");
        for key in ["gen_ai.tool.call.id", "kalango.tool.call.id"] {
            let mut t = tool_span(1, 3, 1, 700, "ler");
            t.attributes.push(kv_str(key, id));
            let n = norm(&request(res("metadata"), vec![root_span(1, 50), t]));
            assert_eq!(
                n.items[1].obs.tool_call_id.as_deref(),
                Some(id),
                "{key}={id}"
            );
            assert_eq!(n.stats.dropped_attrs, 0, "{key}={id}");
            // o id é campo próprio, não metadado solto
            assert!(n.items[1].obs.metadata.get("attrs").is_none(), "{key}={id}");
        }
    }
    // se vierem os dois, vale o de `gen_ai`
    let mut t = tool_span(1, 3, 1, 700, "ler");
    t.attributes.push(kv_str("gen_ai.tool.call.id", A));
    t.attributes.push(kv_str("kalango.tool.call.id", B));
    let n = norm(&request(res("metadata"), vec![root_span(1, 50), t]));
    assert_eq!(n.items[1].obs.tool_call_id.as_deref(), Some(A));
}

#[test]
fn other_id_shapes_are_dropped_and_counted() {
    let long_raw = "x".repeat(21);
    let cases: Vec<String> = vec![
        "call_0123456789ABCDEF".into(),              // hex maiúsculo
        "call_0123456789abcde".into(), // 15 hex e total de 20: passa como id curto? não, ver abaixo
        "call_0123456789abcdef0".into(), // 17 hex
        long_raw.clone(),              // 21 caracteres que não são o alias
        "sk-proj-abcdefghijklmnopqrstuvwxyz".into(), // cru e longo (parece credencial)
        "tem espaço".into(),
        "barra/proibida".into(),
        String::new(),
    ];
    for id in cases {
        let ok = is_tool_call_id(&id);
        let mut t = tool_span(1, 3, 1, 700, "ler");
        t.attributes.push(kv_str("gen_ai.tool.call.id", &id));
        let n = norm(&request(res("metadata"), vec![root_span(1, 50), t]));
        if ok {
            // `call_0123456789abcde` (20 caracteres) é um id curto válido
            assert_eq!(n.items[1].obs.tool_call_id.as_deref(), Some(id.as_str()));
        } else {
            assert_eq!(n.items[1].obs.tool_call_id, None, "{id:?}");
            assert_eq!(n.stats.dropped_attrs, 1, "{id:?}");
            assert!(!format!("{:?}", n.items).contains(&id) || id.is_empty() || id == "tem espaço");
        }
    }
    assert!(!is_tool_call_id(&long_raw));
    assert!(!is_tool_call_id("sk-proj-abcdefghijklmnopqrstuvwxyz"));
    assert!(!is_tool_call_id("call_0123456789ABCDEF"));
    assert!(
        is_tool_call_id("call_0123456789abcde"),
        "20 caracteres: id curto"
    );
}

// ---------------------------------------------------------------- ids de resultado na entrada da chamada de modelo

fn model_call_with_results(ids: &[&str]) -> Span {
    let mut chat = chat_span(1, 2, 1, 900);
    let mut ev = vec![event(
        "gen_ai.user.message",
        vec![kv_str("content", "pedido")],
    )];
    for (i, id) in ids.iter().enumerate() {
        ev.push(event(
            "gen_ai.assistant.message",
            vec![kv_str("content", &format!("chamo {i}"))],
        ));
        ev.push(tool_result_msg(id, &format!("resultado {i}")));
    }
    chat.events = ev;
    chat
}

#[test]
fn result_ids_are_kept_as_labels_in_metadata_mode_and_in_the_message_in_content_mode() {
    let chat = model_call_with_results(&[A, B, A]);
    // modo só metadados: o texto some, os ids (rótulos, sem repetição e em ordem) ficam
    let n = norm(&request(
        res("metadata"),
        vec![root_span(1, 50), chat.clone()],
    ));
    let o = &n.items[1].obs;
    assert!(o.input.is_none());
    assert_eq!(o.metadata["tool_result_ids"], serde_json::json!([A, B]));
    assert!(!format!("{:?}", n.items).contains("resultado 0"));
    // modo conteúdo: a mensagem de ferramenta carrega o id
    let n = norm(&request(
        res("content"),
        vec![root_span(1, 50), chat.clone()],
    ));
    let input: Value = serde_json::from_str(n.items[1].obs.input.as_deref().unwrap()).unwrap();
    let tools: Vec<&Value> = input
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["role"] == "tool")
        .collect();
    assert_eq!(tools.len(), 3);
    assert_eq!(tools[0]["tool_call_id"], A);
    assert_eq!(tools[1]["tool_call_id"], B);
    // modo none: nada além do esqueleto (o rótulo é descartado e contado)
    let n = norm(&request(res("none"), vec![root_span(1, 50), chat]));
    assert!(n.items[1].obs.metadata.get("tool_result_ids").is_none());
    assert!(n.stats.dropped_attrs >= 1);
    // id inválido numa mensagem de ferramenta: descartado e contado, nunca guardado
    let bad = model_call_with_results(&["id longo demais e com espaços", A]);
    let n = norm(&request(res("metadata"), vec![root_span(1, 50), bad]));
    assert_eq!(
        n.items[1].obs.metadata["tool_result_ids"],
        serde_json::json!([A])
    );
    assert_eq!(n.stats.dropped_attrs, 1);
    assert!(!format!("{:?}", n.items).contains("espaços"));
}

fn store_of(req: &ExportTraceServiceRequest) -> (tempfile::TempDir, Store) {
    let n = norm(req);
    let d = tempfile::tempdir().unwrap();
    let mut s = Store::open(&d.path().join("k/t")).unwrap();
    s.ingest(&n.items, &n.scores).unwrap();
    (d, s)
}

#[test]
fn results_are_linked_to_their_tool_spans_in_every_mode_and_arrival_order() {
    let tools = [
        tool_with_id(3, 700, "arquivos.ler", A),
        tool_with_id(4, 800, "arquivos.listar", B),
    ];
    let chat = model_call_with_results(&[A, B, "call_aaaaaaaaaaaaaaaa"]); // o 3º não tem span
    for mode in ["content", "metadata"] {
        // a chamada de modelo chega ANTES das ferramentas e da raiz: a ligação é feita na leitura
        let (_d, mut s) = store_of(&request(res(mode), vec![chat.clone()]));
        let n = norm(&request(res(mode), tools.to_vec()));
        s.ingest(&n.items, &n.scores).unwrap();
        let n = norm(&request(res(mode), vec![root_span(1, 50)]));
        s.ingest(&n.items, &n.scores).unwrap();
        let tid = s
            .list_traces(&TraceFilter::default(), 5, None)
            .unwrap()
            .rows[0]
            .id;
        let d = s.get_trace(&tid.to_hex()).unwrap().unwrap();
        assert_eq!(d.tool_links.len(), 2, "{mode}: {:?}", d.tool_links);
        let la = d.tool_links.iter().find(|l| l.call_id == A).unwrap();
        assert_eq!(la.tool_name.as_deref(), Some("arquivos.ler"));
        assert!(la.consumer_name.starts_with("chat lfm3"), "{}", la.consumer_name);
        let tool_a = d
            .observations
            .iter()
            .find(|o| o.tool_call_id.as_deref() == Some(A))
            .unwrap();
        assert_eq!(la.tool_span, tool_a.id);
        let lb = d.tool_links.iter().find(|l| l.call_id == B).unwrap();
        assert_eq!(lb.tool_name.as_deref(), Some("arquivos.listar"));
        assert!(d
            .tool_links
            .iter()
            .all(|l| l.call_id != "call_aaaaaaaaaaaaaaaa"));
    }
}

#[test]
fn a_tool_id_is_only_linked_inside_its_own_trace() {
    // o mesmo id em outro rastro não liga (pareamento só dentro do rastro)
    let mut other_chat = model_call_with_results(&[A]);
    other_chat.trace_id = tid(2);
    other_chat.parent_span_id = sid(1);
    let mut other_root = root_span(2, 50);
    other_root.trace_id = tid(2);
    let (_d, s) = store_of(&request(
        res("metadata"),
        vec![
            root_span(1, 50),
            tool_with_id(3, 700, "ler", A),
            other_root,
            other_chat,
        ],
    ));
    for row in s
        .list_traces(&TraceFilter::default(), 5, None)
        .unwrap()
        .rows
    {
        let d = s.get_trace(&row.id.to_hex()).unwrap().unwrap();
        assert!(d.tool_links.is_empty(), "{:?}", d.tool_links);
    }
}

// ---------------------------------------------------------------- taint que a própria raiz introduz

#[test]
fn the_root_introduces_taint_through_its_own_provenance_and_its_input_messages() {
    // procedência externa da própria raiz
    let mut root = root_span(1, 50);
    root.attributes
        .push(kv_str("kalango.provenance", "external:web"));
    let n = norm(&request(
        res("metadata"),
        vec![root, chat_span(1, 2, 1, 100)],
    ));
    assert_eq!(n.items[0].obs.intro_taint.kinds(), vec![ExternalKind::Web]);
    assert!(
        n.items[1].obs.intro_taint.is_empty(),
        "só a raiz tem intro_taint"
    );

    // mensagem de entrada da raiz de origem externa: vale mesmo com o texto não guardado (modo só metadados)
    for mode in ["metadata", "content"] {
        let mut root = root_span(1, 50);
        root.events = vec![event(
            "gen_ai.user.message",
            vec![
                kv_str("content", "pedido colado de um e-mail"),
                kv_str("kalango.provenance", "external:mail"),
            ],
        )];
        let n = norm(&request(res(mode), vec![root]));
        let o = &n.items[0].obs;
        assert_eq!(o.intro_taint.kinds(), vec![ExternalKind::Mail], "{mode}");
        assert!(
            o.taint.contains(ExternalKind::Mail),
            "{mode}: o resumo também leva"
        );
        if mode == "metadata" {
            assert!(!format!("{:?}", n.items).contains("pedido colado"));
        }
    }

    // só a união declarada do turno (kalango.taint): resumo, sem introdução
    let mut root = root_span(1, 50);
    root.attributes
        .push(kv_strs("kalango.taint", &["external:file"]));
    let n = norm(&request(res("metadata"), vec![root]));
    assert!(n.items[0].obs.intro_taint.is_empty());
    assert_eq!(n.items[0].obs.taint.kinds(), vec![ExternalKind::File]);
}

#[test]
fn root_introduced_taint_reaches_every_model_call_and_a_later_tool_result_only_the_later_ones() {
    // pedido externo na raiz + ferramenta externa mais tarde
    let mut root = root_span(1, 50);
    root.events = vec![event(
        "gen_ai.user.message",
        vec![
            kv_str("content", "x"),
            kv_str("kalango.provenance", "external:web"),
        ],
    )];
    root.attributes
        .push(kv_strs("kalango.taint", &["external:web", "external:file"]));
    let mut read = tool_with_id(3, 700, "arquivos.ler", A);
    read.attributes.retain(|k| k.key != "kalango.provenance");
    read.attributes
        .push(kv_str("kalango.provenance", "external:file"));
    read.attributes
        .push(kv_strs("kalango.taint", &["external:file"]));
    let mut after = chat_span(1, 5, 1, 900);
    after
        .attributes
        .push(kv_strs("kalango.taint", &["external:file"]));
    let spans = [
        chat_span(1, 2, 1, 100),
        tool_span(1, 4, 1, 300, "listar"),
        read,
        after,
        root,
    ];
    for split in [1usize, 2, 5] {
        let d = tempfile::tempdir().unwrap();
        let mut s = Store::open(&d.path().join("k/t")).unwrap();
        for chunk in spans.chunks(split) {
            let n = norm(&request(res("content"), chunk.to_vec()));
            s.ingest(&n.items, &n.scores).unwrap();
        }
        let tid = s
            .list_traces(&TraceFilter::default(), 5, None)
            .unwrap()
            .rows[0]
            .id;
        let d = s.get_trace(&tid.to_hex()).unwrap().unwrap();
        let by = |id: u8| {
            d.observations
                .iter()
                .find(|o| o.id.as_bytes()[0] == id)
                .unwrap()
        };
        let web = Taint::of(ExternalKind::Web);
        let web_file = web.union(Taint::of(ExternalKind::File));
        assert_eq!(
            by(2).taint,
            web,
            "split {split}: a 1ª chamada leva o que a raiz introduziu, e só isso"
        );
        assert_eq!(
            by(4).taint,
            web,
            "split {split}: a ferramenta local leva o que a raiz introduziu"
        );
        assert_eq!(
            by(5).taint,
            web_file,
            "split {split}: a chamada posterior leva também o arquivo"
        );
        assert_eq!(
            by(1).taint,
            web_file,
            "split {split}: o resumo da raiz é a união do turno"
        );
    }
}

// ---------------------------------------------------------------- external:paste

#[test]
fn pasted_text_in_the_request_introduces_taint_like_any_external_kind() {
    // na raiz (procedência do span) e na mensagem de entrada do usuário, também no modo só metadados
    for (mode, on_event) in [("metadata", false), ("metadata", true), ("content", true)] {
        let mut root = root_span(1, 50);
        if on_event {
            root.events = vec![event(
                "gen_ai.user.message",
                vec![
                    kv_str("content", "texto colado de uma página"),
                    kv_str("kalango.provenance", "external:paste"),
                ],
            )];
        } else {
            root.attributes
                .push(kv_str("kalango.provenance", "external:paste"));
        }
        let n = norm(&request(res(mode), vec![root, chat_span(1, 2, 1, 100)]));
        let r = &n.items[0].obs;
        assert_eq!(
            r.intro_taint.kinds(),
            vec![ExternalKind::Paste],
            "{mode}/{on_event}"
        );
        if on_event {
            // a etiqueta da mensagem também entra no resumo; a procedência do span entra no resumo ao gravar
            assert!(r.taint.contains(ExternalKind::Paste));
        }
        if !on_event {
            assert_eq!(r.provenance.to_string(), "external:paste");
        }
        if mode == "metadata" {
            assert!(!format!("{:?}", n.items).contains("texto colado"));
        }
    }
    // lista declarada
    let mut chat = chat_span(1, 2, 1, 100);
    chat.attributes
        .push(kv_strs("kalango.taint", &["external:paste"]));
    let n = norm(&request(res("metadata"), vec![root_span(1, 50), chat]));
    assert_eq!(n.items[1].obs.taint.kinds(), vec![ExternalKind::Paste]);
}

#[test]
fn paste_taint_reaches_every_model_call_and_keeps_the_trace_out_of_curation_by_default() {
    use train_core::privacy::*;
    let mut root = root_span(1, 50);
    root.attributes
        .push(kv_str("kalango.provenance", "external:paste"));
    let d = tempfile::tempdir().unwrap();
    let mut s = Store::open(&d.path().join("k/t")).unwrap();
    let spans = [
        chat_span(1, 2, 1, 100),
        tool_span(1, 3, 1, 300, "listar"),
        chat_span(1, 4, 1, 900),
        root,
    ];
    for chunk in spans.chunks(2) {
        let n = norm(&request(res("metadata"), chunk.to_vec()));
        s.ingest(&n.items, &n.scores).unwrap();
    }
    let row = &s
        .list_traces(
            &TraceFilter {
                tainted: Some(true),
                ..Default::default()
            },
            5,
            None,
        )
        .unwrap()
        .rows[0];
    assert!(row.taint.contains(ExternalKind::Paste));
    assert_eq!(row.provenance.to_string(), "external:paste");
    let det = s.get_trace(&row.id.to_hex()).unwrap().unwrap();
    for o in det.observations.iter().filter(|o| o.parent_id.is_some()) {
        assert!(o.taint.contains(ExternalKind::Paste), "{}", o.name);
    }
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

    // um item de conjunto de dados vindo de texto colado não é aprovado sem decisão explícita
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
    let p = Provenance::External(ExternalKind::Paste);
    let meta = ItemMeta {
        id: "i".into(),
        source_trace: None,
        source_obs: None,
        provenance: p,
        taint: p.taint(),
        split: None,
    };
    let item = Item::<Candidate>::new(
        meta,
        ItemContent {
            input: "x".into(),
            expected_output: None,
            metadata: serde_json::Value::Null,
        },
    )
    .scrub(&M, 1)
    .unwrap();
    let who = || PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::Ui).unwrap();
    assert_eq!(
        item.check_approvable(TaintDecision::Exclude),
        Err(ApproveError::Tainted)
    );
    assert!(item
        .approve(who(), TaintDecision::IncludeExplicitly)
        .is_ok());
}
