//! Defeitos achados no primeiro teste de ponta a ponta (docs/E2E-1.md): D2, D3, D4, D5 e D9.
mod common;
use common::*;
use serde_json::Value;
use train_core::*;
use train_ingest::normalize::{normalize, NormConfig};
use train_ingest::otlp::*;

fn norm(req: &ExportTraceServiceRequest) -> train_ingest::Normalized {
    normalize(req, &NormConfig::default())
}

fn roles(text: &str) -> Vec<(String, String)> {
    let v: Value = serde_json::from_str(text).unwrap();
    v.as_array()
        .unwrap()
        .iter()
        .map(|m| {
            (
                m["role"].as_str().unwrap_or("?").to_owned(),
                m["content"]
                    .as_str()
                    .or_else(|| m["message"].as_str())
                    .unwrap_or("")
                    .to_owned(),
            )
        })
        .collect()
}

// ---------------------------------------------------------------- D2

/// Ordem de eventos da 4ª chamada do cenário 1 do E2E-1 (conteúdo inventado).
fn multi_turn_call() -> Span {
    let msg = |name: &str, c: &str| event(name, vec![kv_str("content", c)]);
    let mut chat = chat_span(1, 2, 1, 100);
    chat.events = vec![
        msg("gen_ai.system.message", "sistema"),
        msg("gen_ai.user.message", "pergunta"),
        msg("gen_ai.assistant.message", "a1"),
        msg("gen_ai.tool.message", "t1"),
        msg("gen_ai.assistant.message", "a2"),
        msg("gen_ai.tool.message", "t2"),
        msg("gen_ai.assistant.message", "a3"),
        msg("gen_ai.tool.message", "t3"),
        event(
            "gen_ai.choice",
            vec![
                kv_int("index", 0),
                kv_str("finish_reason", "stop"),
                kv_str("message", "resposta final"),
            ],
        ),
    ];
    chat
}

#[test]
fn assistant_history_on_a_model_call_is_input_and_only_the_choice_is_output() {
    let n = norm(&request(
        res("content"),
        vec![root_span(1, 50), multi_turn_call()],
    ));
    let o = &n.items[1].obs;
    let input = roles(o.input.as_deref().unwrap());
    let got: Vec<(&str, &str)> = input
        .iter()
        .map(|(r, c)| (r.as_str(), c.as_str()))
        .collect();
    assert_eq!(
        got,
        vec![
            ("system", "sistema"),
            ("user", "pergunta"),
            ("assistant", "a1"),
            ("tool", "t1"),
            ("assistant", "a2"),
            ("tool", "t2"),
            ("assistant", "a3"),
            ("tool", "t3"),
        ],
        "o histórico entra na ordem em que foi enviado"
    );
    let output = roles(o.output.as_deref().unwrap());
    assert_eq!(
        output.len(),
        1,
        "só a escolha do modelo é saída: {output:?}"
    );
    assert_eq!(output[0].1, "resposta final");
}

#[test]
fn on_the_root_the_assistant_message_is_still_the_final_answer() {
    let mut root = root_span(1, 50);
    root.events = vec![
        event("gen_ai.user.message", vec![kv_str("content", "pedido")]),
        event(
            "gen_ai.assistant.message",
            vec![kv_str("content", "resposta ao usuário")],
        ),
    ];
    let n = norm(&request(
        res("content"),
        vec![root, chat_span(1, 2, 1, 100)],
    ));
    let tf = n.items[0].root.as_ref().unwrap();
    assert!(tf.input.as_deref().unwrap().contains("pedido"));
    let out = roles(tf.output.as_deref().unwrap());
    assert_eq!(
        out,
        vec![("assistant".to_owned(), "resposta ao usuário".to_owned())]
    );
    assert!(!tf.input.as_deref().unwrap().contains("resposta ao usuário"));
}

// ---------------------------------------------------------------- D3

#[test]
fn bare_external_provenance_is_external_unknown_not_external_tool() {
    let mut t = tool_span(1, 3, 1, 700, "arquivos.ler");
    t.attributes.retain(|k| k.key != "kalango.provenance");
    t.attributes.push(kv_str("kalango.provenance", "external"));
    let n = norm(&request(res("metadata"), vec![root_span(1, 50), t]));
    let o = &n.items[1].obs;
    assert_eq!(o.provenance, Provenance::External(ExternalKind::Unknown));
    assert_eq!(o.provenance.to_string(), "external:unknown");
    assert!(
        !o.taint.contains(ExternalKind::Tool),
        "nunca `external:tool`"
    );
}

#[test]
fn bare_external_ends_up_as_external_unknown_in_the_store_and_stays_out_of_curation() {
    use train_store::{Store, TraceFilter};
    let bare = |extra: Option<KeyValue>| {
        let mut t = tool_span(1, 3, 1, 700, "x");
        t.attributes.retain(|k| k.key != "kalango.provenance");
        t.attributes.push(kv_str("kalango.provenance", "external"));
        t.attributes.extend(extra);
        let n = norm(&request(res("metadata"), vec![root_span(1, 50), t]));
        let d = tempfile::tempdir().unwrap();
        let mut s = Store::open(&d.path().join("k/t")).unwrap();
        s.ingest(&n.items, &n.scores).unwrap();
        let rows = s
            .list_traces(
                &TraceFilter {
                    tainted: Some(true),
                    ..Default::default()
                },
                5,
                None,
            )
            .unwrap()
            .rows;
        (d, rows)
    };
    // sem lista específica: `external:unknown` (ainda excluído da curadoria por padrão)
    let (_d, rows) = bare(None);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].provenance.to_string(), "external:unknown");
    assert_eq!(rows[0].taint.kinds(), vec![ExternalKind::Unknown]);
    // com a lista do emissor, o tipo declarado manda: nada de `tool` nem de `unknown` espúrios
    let (_d, rows) = bare(Some(kv_strs("kalango.taint", &["external:file"])));
    assert_eq!(rows[0].taint.kinds(), vec![ExternalKind::File]);
    assert_eq!(
        rows[0].provenance.to_string(),
        "external:unknown",
        "a pior procedência segue a do emissor"
    );
}

// ---------------------------------------------------------------- D4

#[test]
fn output_length_and_bucket_attributes_are_allowed_with_fixed_bucket_values() {
    let mut chat = chat_span(1, 2, 1, 100);
    chat.attributes.push(kv_int("kalango.output.length", 345));
    chat.attributes.push(kv_int("kalango.content.length", 10));
    chat.attributes
        .push(kv_str("kalango.output.length_bucket", "<1KiB"));
    chat.attributes
        .push(kv_str("kalango.content.length_bucket", ">=64KiB"));
    let n = norm(&request(res("metadata"), vec![root_span(1, 50), chat]));
    assert_eq!(n.stats.dropped_attrs, 0);
    let a = &n.items[1].obs.metadata["attrs"];
    assert_eq!(a["kalango.output.length"], 345);
    assert_eq!(a["kalango.content.length"], 10);
    assert_eq!(a["kalango.output.length_bucket"], "<1KiB");
    assert_eq!(a["kalango.content.length_bucket"], ">=64KiB");
}

#[test]
fn bucket_values_outside_the_fixed_set_and_negative_lengths_are_dropped() {
    let mut chat = chat_span(1, 2, 1, 100);
    chat.attributes
        .push(kv_str("kalango.output.length_bucket", "SEGREDO-EM-BUCKET"));
    chat.attributes
        .push(kv_str("kalango.content.length_bucket", "<64 e mais texto"));
    chat.attributes.push(kv_int("kalango.output.length", -5));
    chat.attributes
        .push(kv_str("kalango.input.length", "texto-livre"));
    let n = norm(&request(res("metadata"), vec![root_span(1, 50), chat]));
    assert!(
        n.items[1].obs.metadata.get("attrs").is_none(),
        "{}",
        n.items[1].obs.metadata
    );
    assert_eq!(n.stats.dropped_attrs, 4);
    assert!(!format!("{:?}", n.items).contains("SEGREDO-EM-BUCKET"));
}

// ---------------------------------------------------------------- D5

#[test]
fn tool_level_is_stored_raw_and_read_only_is_kept_separately() {
    for level in ["observar", "usuario", "sistema", "total", "read", "write"] {
        let mut t = tool_span(1, 3, 1, 700, "arquivos.ler");
        t.attributes.retain(|k| k.key != "kalango.tool.level");
        t.attributes.push(kv_str("kalango.tool.level", level));
        let n = norm(&request(res("metadata"), vec![root_span(1, 50), t]));
        let o = &n.items[1].obs;
        assert_eq!(
            o.tool_level.as_deref(),
            Some(level),
            "o nível do agente não é traduzido"
        );
        assert_eq!(o.tool_read_only, Some(true));
        assert!(o.metadata.get("agent_level").is_none());
        // read/write vem de read_only, nunca do nível
        assert_eq!(o.access(), Some("read"));
    }
    let mut w = tool_span(1, 3, 1, 700, "salvar");
    w.attributes.retain(|k| k.key != "kalango.tool.read_only");
    w.attributes.push(kv_bool("kalango.tool.read_only", false));
    let n = norm(&request(res("metadata"), vec![root_span(1, 50), w]));
    assert_eq!(n.items[1].obs.access(), Some("write"));
}

// ---------------------------------------------------------------- D9

#[test]
fn args_omitted_is_read_from_the_event_as_well_as_the_span() {
    for mode in ["content", "metadata", "none"] {
        let mut t = tool_span(1, 3, 1, 700, "cofre");
        t.events = vec![event(
            "kalango.tool.args",
            vec![
                kv_str("kalango.tool.args_omitted", "secret"),
                kv_str("body", "NAO-GUARDAR-ARGS"),
            ],
        )];
        let n = norm(&request(res(mode), vec![root_span(1, 50), t]));
        let o = &n.items[1].obs;
        assert!(
            !format!("{:?}", n.items).contains("NAO-GUARDAR-ARGS") || mode == "content",
            "{mode}"
        );
        if mode == "none" {
            assert!(o.metadata.get("attrs").is_none());
        } else {
            assert_eq!(
                o.metadata["attrs"]["kalango.tool.args_omitted"], "secret",
                "{mode}"
            );
        }
    }
    // no span continua valendo
    let mut t = tool_span(1, 3, 1, 700, "cofre");
    t.attributes
        .push(kv_str("kalango.tool.args_omitted", "secret"));
    let n = norm(&request(res("metadata"), vec![root_span(1, 50), t]));
    assert_eq!(
        n.items[1].obs.metadata["attrs"]["kalango.tool.args_omitted"],
        "secret"
    );
}

#[test]
fn each_of_the_four_producer_buckets_is_accepted_and_nothing_else() {
    for label in ["<64", "<1KiB", "<64KiB", ">=64KiB"] {
        for key in [
            "kalango.output.length_bucket",
            "kalango.content.length_bucket",
            "kalango.input.length_bucket",
        ] {
            let mut chat = chat_span(1, 2, 1, 100);
            chat.attributes.push(kv_str(key, label));
            let n = norm(&request(res("metadata"), vec![root_span(1, 50), chat]));
            assert_eq!(n.stats.dropped_attrs, 0, "{key}={label}");
            assert_eq!(
                n.items[1].obs.metadata["attrs"][key], label,
                "{key}={label}"
            );
        }
    }
    // rótulos desconhecidos (inclusive os de um esquema antigo) são descartados e contados
    for unknown in [
        "<128", "<1kib", ">=64kib", "0", "1-255", "65536+", "", " <64", "<64 ", "SEGREDO",
    ] {
        let mut chat = chat_span(1, 2, 1, 100);
        chat.attributes
            .push(kv_str("kalango.output.length_bucket", unknown));
        let n = norm(&request(res("metadata"), vec![root_span(1, 50), chat]));
        assert_eq!(n.stats.dropped_attrs, 1, "{unknown:?} devia ser descartado");
        assert!(
            n.items[1].obs.metadata.get("attrs").is_none(),
            "{unknown:?}"
        );
    }
    // o conjunto exportado é exatamente este
    assert_eq!(
        train_ingest::normalize::LENGTH_BUCKETS,
        ["<64", "<1KiB", "<64KiB", ">=64KiB"]
    );
}

// ---------------------------------------------------------------- N3 (E2E-2)

#[test]
fn omitted_final_redactions_and_stopped_are_allowed_with_the_producers_exact_values() {
    for omitted in ["final_pass", "secret_in_context"] {
        let mut chat = chat_span(1, 2, 1, 100);
        chat.attributes
            .push(kv_str("kalango.content.omitted", omitted));
        chat.attributes.push(kv_int("kalango.redactions.final", 3));
        let mut root = root_span(1, 50);
        root.attributes.push(kv_bool("kalango.stopped", true));
        let n = norm(&request(res("metadata"), vec![root, chat]));
        assert_eq!(n.stats.dropped_attrs, 0, "{omitted}");
        let a = &n.items[1].obs.metadata["attrs"];
        assert_eq!(a["kalango.content.omitted"], omitted);
        assert_eq!(a["kalango.redactions.final"], 3);
        assert_eq!(n.items[0].obs.metadata["attrs"]["kalango.stopped"], true);
        // a raiz também leva no resumo do rastro
        assert_eq!(
            n.items[0].root.as_ref().unwrap().metadata["attrs"]["kalango.stopped"],
            true
        );
    }
}

#[test]
fn other_values_of_those_three_keys_are_dropped_and_counted() {
    let mut chat = chat_span(1, 2, 1, 100);
    // `secret` e `metadata` foram palpites do contrato: o emissor manda `secret_in_context`
    for (k, v) in [
        ("kalango.content.omitted", "secret"),
        ("kalango.content.omitted", "metadata"),
    ] {
        let mut c = chat.clone();
        c.attributes.push(kv_str(k, v));
        let n = norm(&request(res("metadata"), vec![root_span(1, 50), c]));
        assert_eq!(n.stats.dropped_attrs, 1, "{v}");
        assert!(n.items[1].obs.metadata.get("attrs").is_none(), "{v}");
    }
    chat.attributes
        .push(kv_bool("kalango.content.omitted", true));
    chat.attributes.push(kv_int("kalango.redactions.final", -1));
    let mut root = root_span(1, 50);
    root.attributes
        .push(kv_str("kalango.stopped", "SEGREDO-EM-STOPPED"));
    let n = norm(&request(res("metadata"), vec![root, chat]));
    // as chaves são distintas por span: 2 na chamada de modelo, 1 na raiz
    assert_eq!(n.stats.dropped_attrs, 3);
    assert!(!format!("{:?}", n.items).contains("SEGREDO-EM-STOPPED"));
}
