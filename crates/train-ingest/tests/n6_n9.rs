//! E2E-3: `kalango.tool.call.ids` no span (forma do emissor), `kalango.paste.ranges` e eventos só de rótulo.
mod common;
use common::*;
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

/// Chamada de modelo como o emissor manda no modo só metadados: sem eventos, ids no atributo do span.
fn model_call_with_ids_attr(ids: &[&str]) -> Span {
    let mut c = chat_span(1, 2, 1, 900);
    c.attributes.push(kv_strs("kalango.tool.call.ids", ids));
    c
}

#[test]
fn tool_call_ids_attribute_links_results_in_every_mode_with_nothing_dropped() {
    let tools = [
        tool_with_id(3, 700, "arquivos.ler", A),
        tool_with_id(4, 800, "arquivos.listar", B),
    ];
    for mode in ["metadata", "content"] {
        let mut spans = vec![root_span(1, 50), model_call_with_ids_attr(&[A, B, A])];
        spans.extend(tools.iter().cloned());
        let n = norm(&request(res(mode), spans));
        assert_eq!(n.stats.dropped_attrs, 0, "{mode}");
        assert_eq!(
            n.items[1].obs.metadata["tool_result_ids"],
            serde_json::json!([A, B]),
            "{mode}"
        );
        let d = tempfile::tempdir().unwrap();
        let mut s = Store::open(&d.path().join("k/t")).unwrap();
        s.ingest(&n.items, &n.scores).unwrap();
        let tid = s
            .list_traces(&TraceFilter::default(), 5, None)
            .unwrap()
            .rows[0]
            .id;
        let det = s.get_trace(&tid.to_hex()).unwrap().unwrap();
        assert_eq!(det.tool_links.len(), 2, "{mode}");
        assert!(det
            .tool_links
            .iter()
            .any(|l| l.call_id == A && l.tool_name.as_deref() == Some("arquivos.ler")));
    }
}

#[test]
fn ids_attribute_and_event_labels_combine_without_duplicates_and_bad_ids_are_dropped() {
    let mut c = model_call_with_ids_attr(&[A, "id cru com espaço", B]);
    c.events = vec![event(
        "gen_ai.tool.message",
        vec![kv_str("kalango.tool.call.id", B)],
    )];
    let n = norm(&request(res("metadata"), vec![root_span(1, 50), c]));
    assert_eq!(
        n.items[1].obs.metadata["tool_result_ids"],
        serde_json::json!([A, B])
    );
    assert_eq!(n.stats.dropped_attrs, 1);
    // modo none: descartado e contado; mais de 64: o excedente é descartado e contado
    let n = norm(&request(
        res("none"),
        vec![root_span(1, 50), model_call_with_ids_attr(&[A])],
    ));
    assert!(n.items[1].obs.metadata.get("tool_result_ids").is_none());
    assert_eq!(n.stats.dropped_attrs, 1);
    let many: Vec<String> = (0..70).map(|i| format!("call_{i:016x}")).collect();
    let refs: Vec<&str> = many.iter().map(String::as_str).collect();
    let n = norm(&request(
        res("metadata"),
        vec![root_span(1, 50), model_call_with_ids_attr(&refs)],
    ));
    assert_eq!(
        n.items[1].obs.metadata["tool_result_ids"]
            .as_array()
            .unwrap()
            .len(),
        64
    );
    assert!(n.stats.dropped_attrs >= 1);
    // o atributo com uma forma que não é lista
    let mut c = chat_span(1, 2, 1, 900);
    c.attributes.push(kv_str("kalango.tool.call.ids", A));
    let n = norm(&request(res("metadata"), vec![root_span(1, 50), c]));
    assert!(n.items[1].obs.metadata.get("tool_result_ids").is_none());
    assert_eq!(n.stats.dropped_attrs, 1);
}

// ---------------------------------------------------------------- N7

#[test]
fn paste_ranges_are_stored_from_the_root_and_from_the_user_message() {
    // forma do emissor: texto JSON `[[s,e],…]`
    let mut root = root_span(1, 50);
    root.attributes
        .push(kv_str("kalango.paste.ranges", "[[0,12],[30,40]]"));
    let n = norm(&request(
        res("metadata"),
        vec![root, chat_span(1, 2, 1, 100)],
    ));
    assert_eq!(n.stats.dropped_attrs, 0);
    assert_eq!(
        n.items[0].obs.metadata["paste_ranges"],
        serde_json::json!([[0, 12], [30, 40]])
    );
    assert_eq!(
        n.items[0].root.as_ref().unwrap().metadata["paste_ranges"],
        serde_json::json!([[0, 12], [30, 40]])
    );
    // no evento da mensagem do usuário (modo conteúdo), validando contra o tamanho do texto
    let mut root = root_span(1, 50);
    root.events = vec![event(
        "gen_ai.user.message",
        vec![
            kv_str("content", "0123456789"),
            kv_str("kalango.provenance", "external:paste"),
            kv_str("kalango.paste.ranges", "[[2,10]]"),
        ],
    )];
    let n = norm(&request(res("content"), vec![root]));
    assert_eq!(n.stats.dropped_attrs, 0);
    assert_eq!(
        n.items[0].obs.metadata["paste_ranges"],
        serde_json::json!([[2, 10]])
    );
    // o valor guardado é só posição, nunca conteúdo
    assert!(!n.items[0].obs.metadata.to_string().contains("0123456789"));
}

#[test]
fn invalid_paste_ranges_are_dropped_and_counted() {
    let cases = [
        "[[0,5],[3]]",
        "[[5,2]]",
        "[[-1,2]]",
        "[[0,\"x\"]]",
        "texto livre SEGREDO",
        "{\"a\":1}",
        "[[0,1],[2,3],[4,5]",
    ];
    for bad in cases {
        let mut root = root_span(1, 50);
        root.attributes.push(kv_str("kalango.paste.ranges", bad));
        let n = norm(&request(res("metadata"), vec![root]));
        assert_eq!(n.stats.dropped_attrs, 1, "{bad}");
        assert!(
            n.items[0].obs.metadata.get("paste_ranges").is_none(),
            "{bad}"
        );
        assert!(!format!("{:?}", n.items).contains("SEGREDO"));
    }
    // além do texto (quando o tamanho é conhecido), pares demais e modo none
    let mut root = root_span(1, 50);
    root.events = vec![event(
        "gen_ai.user.message",
        vec![
            kv_str("content", "curto"),
            kv_str("kalango.paste.ranges", "[[0,6]]"),
        ],
    )];
    let n = norm(&request(res("content"), vec![root]));
    assert_eq!(n.stats.dropped_attrs, 1);
    let many = format!(
        "[{}]",
        (0..65)
            .map(|i| format!("[{i},{}]", i + 1))
            .collect::<Vec<_>>()
            .join(",")
    );
    let mut root = root_span(1, 50);
    root.attributes.push(kv_str("kalango.paste.ranges", &many));
    assert_eq!(
        norm(&request(res("metadata"), vec![root]))
            .stats
            .dropped_attrs,
        1
    );
    let mut root = root_span(1, 50);
    root.attributes
        .push(kv_str("kalango.paste.ranges", "[[0,1]]"));
    let n = norm(&request(res("none"), vec![root]));
    assert_eq!(n.stats.dropped_attrs, 1);
}

// ---------------------------------------------------------------- N9

#[test]
fn a_label_only_tool_message_event_is_not_counted_as_stripped_content() {
    let mut c = chat_span(1, 2, 1, 900);
    c.events = vec![event(
        "gen_ai.tool.message",
        vec![kv_str("kalango.tool.call.id", A)],
    )];
    let n = norm(&request(res("metadata"), vec![root_span(1, 50), c.clone()]));
    assert_eq!(n.stats.content_stripped, 0);
    assert_eq!(
        n.items[1].obs.metadata["tool_result_ids"],
        serde_json::json!([A])
    );
    // com texto de verdade num modo sem conteúdo, continua contando
    c.events = vec![event(
        "gen_ai.tool.message",
        vec![
            kv_str("kalango.tool.call.id", A),
            kv_str("content", "texto"),
        ],
    )];
    let n = norm(&request(res("metadata"), vec![root_span(1, 50), c]));
    assert_eq!(n.stats.content_stripped, 1);
    assert!(!format!("{:?}", n.items).contains("texto"));
}

/// The limit of events is for what is stored: a message from outside is known as such wherever it comes.
#[test]
fn an_external_message_past_the_event_limit_still_marks_the_span() {
    let cfg = NormConfig::default();
    let mut c = chat_span(1, 2, 1, 900);
    let event = |from: &str| {
        let mut e = c.events.first().cloned().unwrap_or_default();
        e.name = "gen_ai.user.message".into();
        e.attributes = vec![kv_str("kalango.provenance", from)];
        e
    };
    let mut events = vec![event("user"); cfg.max_events];
    events.push(event("external:web"));
    c.events = events;
    let n = norm(&request(res("metadata"), vec![root_span(1, 50), c]));
    assert!(n.items[1].obs.taint.contains(train_core::provenance::ExternalKind::Web), "{:?}", n.items[1].obs.taint);
}
