mod common;
use common::*;
use train_core::*;
use train_ingest::normalize::{normalize, NormConfig};
use train_ingest::otlp::*;

fn norm(req: &ExportTraceServiceRequest) -> train_ingest::Normalized {
    normalize(req, &NormConfig::default())
}

#[test]
fn maps_genai_and_kalango_attributes() {
    let mut chat = chat_span(1, 2, 1, 100);
    chat.attributes
        .push(kv_strs("gen_ai.response.finish_reasons", &["stop"]));
    chat.attributes
        .push(kv_str("kalango.prompt.name", "sistema"));
    chat.attributes.push(kv_int("kalango.prompt.version", 3));
    let mut tool = tool_span(1, 3, 1, 700, "apagar");
    tool.attributes.retain(|k| k.key != "kalango.approval");
    tool.attributes.push(kv_str("kalango.approval", "denied"));
    tool.attributes
        .push(kv_str("kalango.tool.level", "dangerous"));
    tool.status = Some(Status {
        message: "negado".into(),
        code: 2,
    });
    let mut root = root_span(1, 50);
    root.attributes.push(kv_strs("kalango.tags", &["a", "b"]));
    root.attributes.push(kv_str("kalango.flow.id", "fluxo-7"));
    root.attributes
        .push(kv_str("kalango.user.signal", "thumbs_up"));
    let n = norm(&request(res("metadata"), vec![root, chat, tool]));
    assert_eq!(n.stats.spans_accepted, 3);
    assert_eq!(n.stats.unknown_schema, 0);
    let by = |i: usize| &n.items[i];
    let r = by(0);
    let tf = r.root.as_ref().unwrap();
    assert_eq!(tf.session_id.as_deref(), Some("s-1"));
    assert_eq!(tf.agent_id.as_deref(), Some("agente"));
    assert_eq!(tf.tags, vec!["a", "b"]);
    assert_eq!(tf.metadata["flow_id"], "fluxo-7");
    let c = &by(1).obs;
    assert_eq!(c.kind, ObsKind::Generation);
    assert_eq!((c.usage_in, c.usage_out), (100, 20));
    assert_eq!(c.model.as_deref(), Some("lfm3-1.7b"));
    assert_eq!(c.finish_reason.as_deref(), Some("stop"));
    assert_eq!(
        (c.prompt_name.as_deref(), c.prompt_version),
        (Some("sistema"), Some(3))
    );
    assert_eq!(c.provenance, Provenance::Agent);
    let t = &by(2).obs;
    assert_eq!(t.kind, ObsKind::Tool);
    assert_eq!(t.approval, Some(Approval::Denied));
    assert_eq!(t.level, Level::Error);
    assert_eq!(t.tool_level.as_deref(), Some("dangerous"));
    assert_eq!(t.tool_read_only, Some(true));
    // sinais: aprovação negada, erro da ferramenta, polegar do usuário
    let names: Vec<_> = n
        .scores
        .iter()
        .map(|s| (s.name.as_str(), s.value.clone()))
        .collect();
    assert!(names.contains(&("tool_approval", ScoreValue::Bool(false))));
    assert!(names.contains(&("tool_error", ScoreValue::Bool(true))));
    assert!(names.contains(&("thumbs", ScoreValue::Bool(true))));
    assert!(n.scores.iter().all(|s| s.source == ScoreSource::Signal));
}

#[test]
fn legacy_gen_ai_system_and_token_names_are_accepted() {
    let mut s = span(
        1,
        2,
        Some(1),
        "chat x",
        1,
        2,
        vec![
            kv_str("gen_ai.system", "llama.cpp"),
            kv_str("gen_ai.request.model", "m"),
            kv_int("gen_ai.usage.prompt_tokens", 7),
            kv_int("gen_ai.usage.completion_tokens", 8),
        ],
    );
    s.attributes
        .push(kv_str("gen_ai.operation.name", "text_completion"));
    let n = norm(&request(res("none"), vec![s]));
    let o = &n.items[0].obs;
    assert_eq!(
        (o.kind, o.usage_in, o.usage_out),
        (ObsKind::Generation, 7, 8)
    );
}

#[test]
fn content_only_in_content_mode_and_both_message_forms() {
    let mut chat = chat_span(1, 2, 1, 100);
    chat.events = vec![
        event(
            "gen_ai.user.message",
            vec![
                kv_str("content", "quero listar"),
                kv_str("kalango.provenance", "user"),
            ],
        ),
        event(
            "gen_ai.choice",
            vec![
                kv_int("index", 0),
                kv_str("finish_reason", "stop"),
                kv_str("message", "claro"),
            ],
        ),
    ];
    chat.attributes
        .push(kv_str("gen_ai.input.messages", "[{\"role\":\"user\"}]"));
    let mk = |mode: &str| request(res(mode), vec![root_span(1, 50), chat.clone()]);

    for mode in ["none", "metadata", "bogus"] {
        let n = norm(&mk(mode));
        let o = &n.items[1].obs;
        assert!(o.input.is_none() && o.output.is_none(), "{mode}");
        assert_eq!(n.stats.content_stripped, 1, "{mode}");
        assert!(
            !format!("{:?}", n.items).contains("quero listar"),
            "{mode}: o conteúdo vazou"
        );
    }
    let n = norm(&mk("content"));
    let o = &n.items[1].obs;
    assert!(o.input.as_deref().unwrap().contains("quero listar"));
    assert!(o.input.as_deref().unwrap().contains("[{\\\"role\\\""));
    assert!(o.output.as_deref().unwrap().contains("claro"));
    assert_eq!(n.stats.content_stripped, 0);
    // modo no próprio span vence o do recurso
    let mut c2 = chat.clone();
    c2.attributes.push(kv_str("kalango.privacy.mode", "none"));
    let n = norm(&request(res("content"), vec![root_span(1, 50), c2]));
    assert!(n.items[1].obs.input.is_none());
}

#[test]
fn secret_tool_results_and_secrets_are_never_stored() {
    let mut t = tool_span(1, 3, 1, 700, "cofre");
    t.attributes
        .push(kv_bool("kalango.tool.result_secret", true));
    t.events = vec![
        event(
            "kalango.tool.args",
            vec![kv_str("body", "{\"token\":\"abcdefghijklmnop1234\"}")],
        ),
        event(
            "kalango.tool.result",
            vec![kv_str("body", "SEGREDO-NAO-GUARDAR")],
        ),
    ];
    let n = norm(&request(res("content"), vec![root_span(1, 50), t]));
    let o = &n.items[1].obs;
    assert!(
        o.output.is_none() && o.input.is_none(),
        "span secreto não guarda conteúdo nenhum"
    );
    assert_eq!(o.metadata["result_omitted"], "secret");
    assert!(!format!("{:?}", n.items).contains("SEGREDO-NAO-GUARDAR"));
    // em span comum, segredos no argumento são redigidos
    let mut t = tool_span(1, 3, 1, 700, "x");
    t.events = vec![event(
        "kalango.tool.args",
        vec![kv_str(
            "body",
            "{\"token\":\"abcdefghijklmnop1234\",\"k\":\"sk-abcdefghijklmnopqrstuvwxyz\"}",
        )],
    )];
    let n = norm(&request(res("content"), vec![root_span(1, 50), t]));
    let args = n.items[1].obs.input.as_deref().unwrap();
    assert!(
        !args.contains("abcdefghijklmnop1234") && !args.contains("sk-abcdef"),
        "{args}"
    );
    assert!(args.contains("[REDACTED]"));
    assert!(n.stats.secrets_redacted >= 2);
}

#[test]
fn oversized_strings_are_truncated() {
    let big = "x".repeat(200_000);
    let mut t = tool_span(1, 3, 1, 700, "ler");
    t.events = vec![event("kalango.tool.result", vec![kv_str("body", &big)])];
    let n = norm(&request(res("content"), vec![root_span(1, 50), t]));
    let out = n.items[1].obs.output.as_deref().unwrap();
    assert!(out.len() <= 64 * 1024 + 32 && out.ends_with("[truncated]"));
    assert_eq!(n.stats.truncated, 1);
    // truncamento em fronteira de caractere
    let multi = "é".repeat(100_000);
    let mut t = tool_span(1, 3, 1, 700, "ler");
    t.events = vec![event("kalango.tool.result", vec![kv_str("body", &multi)])];
    let n = norm(&request(res("content"), vec![root_span(1, 50), t]));
    assert!(n.items[1]
        .obs
        .output
        .as_deref()
        .unwrap()
        .ends_with("[truncated]"));
}

#[test]
fn taint_declared_and_from_external_provenance() {
    let mut t = tool_span(1, 3, 1, 700, "ler_email");
    t.attributes.retain(|k| k.key != "kalango.provenance");
    t.attributes
        .push(kv_str("kalango.provenance", "external:mail"));
    let mut chat = chat_span(1, 4, 1, 800);
    chat.attributes.push(kv_strs(
        "kalango.taint",
        &["external:mail", "web", "inventado"],
    ));
    let n = norm(&request(res("metadata"), vec![root_span(1, 50), t, chat]));
    assert_eq!(
        n.items[1].obs.provenance,
        Provenance::External(ExternalKind::Mail)
    );
    assert_eq!(
        n.items[2].obs.taint.kinds(),
        vec![ExternalKind::Mail, ExternalKind::Web]
    );
    // sem provenance numa ferramenta: desconhecida, nunca "own"
    let mut t = tool_span(1, 3, 1, 700, "x");
    t.attributes.retain(|k| k.key != "kalango.provenance");
    let n = norm(&request(res("metadata"), vec![t]));
    assert_eq!(n.items[0].obs.provenance, Provenance::Unknown);
}

#[test]
fn ids_limits_schema_and_foreign_attributes() {
    let mut bad_trace = root_span(1, 1);
    bad_trace.trace_id = vec![0; 16];
    let mut short_span = root_span(2, 1);
    short_span.span_id = vec![1, 2, 3];
    let mut cyc = root_span(3, 1);
    cyc.parent_span_id = cyc.span_id.clone();
    let mut inverted = root_span(4, 100);
    inverted.end_time_unix_nano = 5;
    let mut foreign = root_span(5, 100);
    foreign.attributes.push(kv_str("http.method", "POST"));
    foreign.attributes.push(kv_str("password", "naoentra"));
    foreign
        .attributes
        .push(kv_str("kalango.novo", "preservado"));
    let n = norm(&request(
        vec![
            kv_str("service.name", "x"),
            kv_int("kalango.schema_version", 2),
        ],
        vec![bad_trace, short_span, cyc, inverted, foreign],
    ));
    assert_eq!(n.stats.invalid_spans, 2);
    assert_eq!(n.items.len(), 3);
    assert_eq!(n.stats.newer_schema, 5);
    assert!(
        n.items[0].obs.parent_id.is_none(),
        "pai igual ao próprio id vira raiz"
    );
    assert!(n.items[1].obs.end_ns >= n.items[1].obs.start_ns);
    let md = n.items[2].obs.metadata.to_string();
    assert!(
        !md.contains("kalango.novo") && !md.contains("http.method") && !md.contains("naoentra"),
        "{md}"
    );
    assert_eq!(n.stats.dropped_attrs, 3);
    // sem a versão do esquema
    let n = norm(&request(vec![], vec![root_span(1, 1)]));
    assert_eq!(n.stats.unknown_schema, 1);
    // teto de spans por requisição
    let spans: Vec<_> = (0..10).map(|i| root_span(1, i)).collect();
    let cfg = NormConfig {
        max_spans: 4,
        ..Default::default()
    };
    let n = normalize(&request(res("none"), spans), &cfg);
    assert_eq!((n.items.len(), n.stats.span_cap_dropped), (4, 6));
    // teto de atributos e eventos
    let attrs: Vec<_> = (0..500)
        .map(|i| kv_str(&format!("kalango.k{i}"), "v"))
        .collect();
    let n = norm(&request(
        res("none"),
        vec![span(1, 1, None, "r", 1, 2, attrs)],
    ));
    assert!(
        n.items[0].obs.metadata.get("attrs").is_none(),
        "chaves desconhecidas nunca viram metadado"
    );
    assert_eq!(
        n.stats.dropped_attrs, 500,
        "as 128 primeiras são descartadas por desconhecidas, as 372 restantes pelo teto"
    );
}

#[test]
fn json_form_matches_protobuf_form() {
    let r = turn(1, 1_000_000);
    let from_pb = decode_protobuf(&r.encode_to_vec_pub()).unwrap();
    assert_eq!(from_pb, r);
    let json = serde_json::json!({"resourceSpans":[{"resource":{"attributes":[
        {"key":"service.name","value":{"stringValue":"kalango-agente"}},
        {"key":"kalango.schema_version","value":{"intValue":"1"}}]},
      "scopeSpans":[{"spans":[{
        "traceId":"01000000000000000000000000000009","spanId":"0100000000000009","name":"chat x","kind":"SPAN_KIND_CLIENT",
        "startTimeUnixNano":"100","endTimeUnixNano":300,
        "attributes":[{"key":"gen_ai.request.model","value":{"stringValue":"m"}},
                      {"key":"gen_ai.usage.input_tokens","value":{"intValue":"11"}},
                      {"key":"kalango.taint","value":{"arrayValue":{"values":[{"stringValue":"external:web"}]}}}],
        "status":{"code":"STATUS_CODE_ERROR","message":"falhou"}}]}]}]});
    let req = decode_json(json.to_string().as_bytes()).unwrap();
    let n = norm(&req);
    let o = &n.items[0].obs;
    assert_eq!(
        (o.usage_in, o.kind, o.level),
        (11, ObsKind::Generation, Level::Error)
    );
    assert_eq!(o.taint.kinds(), vec![ExternalKind::Web]);
    assert_eq!(o.end_ns - o.start_ns, 200);
}

trait EncodePub {
    fn encode_to_vec_pub(&self) -> Vec<u8>;
}
impl EncodePub for ExportTraceServiceRequest {
    fn encode_to_vec_pub(&self) -> Vec<u8> {
        use prost::Message;
        self.encode_to_vec()
    }
}
