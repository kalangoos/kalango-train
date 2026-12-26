//! Defesa em profundidade do receptor: conteúdo só no modo `content`, nunca em span secreto; metadados por lista de
//! permissão, curtos; chaves desconhecidas descartadas e contadas.
mod common;
use common::*;
use rusqlite::types::ValueRef;
use train_ingest::normalize::{normalize, NormConfig};
use train_ingest::otlp::*;
use train_store::Store;

/// Tudo o que as tabelas guardam, como texto, para procurar marcadores.
fn dump(s: &Store) -> String {
    let mut out = String::new();
    for table in [
        "traces",
        "observations",
        "scores",
        "trace_tags",
        "trace_tools",
        "sessions",
        "trace_fts_content",
    ] {
        let Ok(mut st) = s.conn().prepare(&format!("SELECT * FROM {table}")) else {
            continue;
        };
        let n = st.column_count();
        let mut rows = st.query([]).unwrap();
        while let Some(r) = rows.next().unwrap() {
            for i in 0..n {
                match r.get_ref(i).unwrap() {
                    ValueRef::Text(t) => out.push_str(&String::from_utf8_lossy(t)),
                    ValueRef::Blob(b) => out.push_str(&String::from_utf8_lossy(b)),
                    ValueRef::Integer(v) => out.push_str(&v.to_string()),
                    _ => {}
                }
                out.push('|');
            }
            out.push('\n');
        }
    }
    out
}

fn store_with(
    req: &ExportTraceServiceRequest,
) -> (tempfile::TempDir, Store, train_ingest::Normalized) {
    let d = tempfile::tempdir().unwrap();
    let mut s = Store::open(&d.path().join("k/t")).unwrap();
    let n = normalize(req, &NormConfig::default());
    s.ingest(&n.items, &n.scores).unwrap();
    (d, s, n)
}

const CONTENT_KEYS: &[&str] = &[
    "gen_ai.system_instructions",
    "gen_ai.tool.call.arguments",
    "gen_ai.tool.call.result",
    "gen_ai.prompt",
    "gen_ai.prompt.0.content",
    "gen_ai.completion",
    "gen_ai.completion.0.text",
    "gen_ai.input.messages",
    "gen_ai.output.messages",
    "gen_ai.request.messages",
    "my.custom.content",
    "my.custom.text",
    "my.custom.arguments",
    "my.custom.result",
    "my.custom.body",
    "exception.message",
    "http.request.body",
];

const UNKNOWN_KEYS: &[&str] = &[
    "kalango.free_text",
    "kalango.note",
    "kalango.anything",
    "foo",
    "gen_ai.whatever",
    "x.y.z",
];

fn spy_span(kind_tool: bool) -> Span {
    let mut s = if kind_tool {
        tool_span(1, 3, 1, 700, "ler")
    } else {
        chat_span(1, 2, 1, 100)
    };
    for (i, k) in CONTENT_KEYS.iter().chain(UNKNOWN_KEYS).enumerate() {
        s.attributes
            .push(kv_str(k, &format!("MARCADOR-{i}-SEGREDO-DE-CONTEUDO")));
    }
    s.events = vec![
        event(
            "gen_ai.system.message",
            vec![kv_str("content", "MARCADOR-EV-SYS")],
        ),
        event(
            "gen_ai.user.message",
            vec![kv_str("content", "MARCADOR-EV-USER")],
        ),
        event(
            "gen_ai.assistant.message",
            vec![kv_str("content", "MARCADOR-EV-ASSIST")],
        ),
        event(
            "gen_ai.tool.message",
            vec![kv_str("content", "MARCADOR-EV-TOOL")],
        ),
        event(
            "gen_ai.choice",
            vec![kv_str("message", "MARCADOR-EV-CHOICE")],
        ),
        event(
            "kalango.tool.args",
            vec![kv_str("body", "MARCADOR-EV-ARGS")],
        ),
        event(
            "kalango.tool.result",
            vec![kv_str("body", "MARCADOR-EV-RESULT")],
        ),
    ];
    s.status = Some(Status {
        message: "MARCADOR-STATUS".into(),
        code: 2,
    });
    s
}

#[test]
fn no_content_bearing_key_survives_under_metadata_or_none() {
    for mode in ["metadata", "none", "valor-desconhecido"] {
        let mut root = root_span(1, 50);
        root.attributes
            .push(kv_str("gen_ai.system_instructions", "MARCADOR-ROOT"));
        let req = request(res(mode), vec![root, spy_span(false), spy_span(true)]);
        let (_d, s, n) = store_with(&req);
        let all = dump(&s);
        assert!(
            !all.contains("MARCADOR"),
            "{mode}: conteúdo vazou:\n{}",
            all.lines().find(|l| l.contains("MARCADOR")).unwrap_or("")
        );
        assert_eq!(n.stats.content_stripped, 3, "{mode}");
        assert!(
            n.stats.dropped_attrs >= UNKNOWN_KEYS.len() as u64 * 2 || mode == "none",
            "{mode}: {}",
            n.stats.dropped_attrs
        );
    }
}

#[test]
fn none_mode_keeps_only_the_skeleton() {
    let mut root = root_span(1, 50);
    root.attributes.push(kv_strs("kalango.tags", &["etiqueta"]));
    root.attributes.push(kv_str("kalango.flow.id", "fluxo"));
    root.attributes.push(kv_int("kalango.redactions", 4));
    root.attributes
        .push(kv_str("kalango.prompt.name", "sistema"));
    let mut chat = chat_span(1, 2, 1, 100);
    chat.status = Some(Status {
        message: "MARCADOR-STATUS".into(),
        code: 2,
    });
    chat.attributes.push(kv_str("kalango.gate", "porta"));
    let req = request(res("none"), vec![root, chat]);
    let (_d, s, _n) = store_with(&req);
    let d = s.get_trace(&tid_hex(1)).unwrap().unwrap();
    assert!(d.trace.tags.is_empty());
    assert!(d.trace.metadata.get("flow_id").is_none() && d.trace.metadata.get("attrs").is_none());
    for o in &d.observations {
        assert!(
            o.input.is_none()
                && o.output.is_none()
                && o.status_message.is_none()
                && o.prompt_name.is_none()
        );
        assert!(o.metadata.get("attrs").is_none());
    }
    // a estrutura continua: ids, nomes, tempos, tokens
    let chat = d.observations.iter().find(|o| o.model.is_some()).unwrap();
    assert_eq!((chat.usage_in, chat.usage_out), (100, 20));
}

fn tid_hex(n: u8) -> String {
    train_core::TraceId::from_slice(&tid(n)).unwrap().to_hex()
}

#[test]
fn unknown_keys_are_dropped_and_counted_not_stored() {
    let mut s = chat_span(1, 2, 1, 100);
    s.attributes.push(kv_str("kalango.gate", "porta-1"));
    for k in UNKNOWN_KEYS {
        s.attributes.push(kv_str(k, "VALOR-LIVRE"));
    }
    s.attributes
        .push(kv_str("kalango.gates", "nao-e-lista-mas-e-curto"));
    let req = request(res("metadata"), vec![root_span(1, 50), s]);
    let (_d, store, n) = store_with(&req);
    assert_eq!(n.stats.dropped_attrs, UNKNOWN_KEYS.len() as u64);
    let all = dump(&store);
    assert!(!all.contains("VALOR-LIVRE"));
    assert!(all.contains("porta-1"), "chave permitida é guardada");
    // o contador chega ao banco via daemon (nome `dropped_attrs`)
    let env = Env::new();
    let d = env.start();
    let mut sp = chat_span(1, 2, 1, 100);
    sp.attributes.push(kv_str("kalango.invented", "x"));
    assert_eq!(
        post_proto(
            &env.sock,
            &request(res("metadata"), vec![root_span(1, 50), sp])
        ),
        200
    );
    assert!(d.wait_idle(std::time::Duration::from_secs(5)));
    d.shutdown();
    assert_eq!(env.read_store().counter("dropped_attrs").unwrap(), 1);
}

#[test]
fn secret_spans_drop_every_content_form_even_in_content_mode() {
    // ferramenta com resultado secreto: nem argumentos, nem resultado, nem atributos de conteúdo
    let mut t = spy_span(true);
    t.attributes
        .push(kv_bool("kalango.tool.result_secret", true));
    // chamada de modelo em contexto com segredo
    let mut c = spy_span(false);
    c.attributes
        .push(kv_bool("kalango.secret_in_context", true));
    let req = request(res("content"), vec![root_span(1, 50), t, c]);
    let (_d, s, n) = store_with(&req);
    let all = dump(&s);
    assert!(
        !all.contains("MARCADOR-EV"),
        "evento de conteúdo guardado em span secreto"
    );
    assert!(
        !all.contains("SEGREDO-DE-CONTEUDO"),
        "atributo de conteúdo guardado em span secreto"
    );
    let d = s.get_trace(&tid_hex(1)).unwrap().unwrap();
    for o in d.observations.iter().filter(|o| o.parent_id.is_some()) {
        assert!(o.input.is_none() && o.output.is_none());
        assert_eq!(o.metadata["content_omitted"], "secret");
    }
    assert_eq!(n.stats.content_stripped, 2);
}

#[test]
fn content_mode_still_stores_content_for_ordinary_spans_including_new_attribute_forms() {
    let mut t = tool_span(1, 3, 1, 700, "ler");
    t.attributes
        .push(kv_str("gen_ai.tool.call.arguments", "{\"p\":1}"));
    t.attributes
        .push(kv_str("gen_ai.tool.call.result", "RESULTADO-NORMAL"));
    let mut c = chat_span(1, 2, 1, 100);
    c.attributes
        .push(kv_str("gen_ai.system_instructions", "SISTEMA-NORMAL"));
    let req = request(res("content"), vec![root_span(1, 50), t, c]);
    let (_d, s, _n) = store_with(&req);
    let d = s.get_trace(&tid_hex(1)).unwrap().unwrap();
    let tool = d
        .observations
        .iter()
        .find(|o| o.tool_name.is_some())
        .unwrap();
    assert_eq!(
        (tool.input.as_deref(), tool.output.as_deref()),
        (Some("{\"p\":1}"), Some("RESULTADO-NORMAL"))
    );
    let chat = d.observations.iter().find(|o| o.model.is_some()).unwrap();
    assert!(chat.input.as_deref().unwrap().contains("SISTEMA-NORMAL"));
}

#[test]
fn allowed_scalars_are_capped_at_256_bytes() {
    let big = "g".repeat(10_000);
    let mut t = tool_span(1, 3, 1, 700, &big);
    t.attributes.push(kv_str("kalango.gate", &big));
    t.attributes.push(kv_str("kalango.block.rule", &big));
    t.attributes
        .push(kv_strs("kalango.gates", &[&big, "curto"]));
    t.attributes.push(kv_str("kalango.event.name", &big));
    t.status = Some(Status {
        message: big.clone(),
        code: 2,
    });
    let mut root = root_span(1, 50);
    root.attributes.push(kv_str("kalango.session.id", &big));
    root.attributes.push(kv_str("kalango.agent.id", &big));
    root.attributes.push(kv_str("kalango.flow.id", &big));
    root.attributes.push(kv_strs("kalango.tags", &[&big]));
    root.attributes.push(kv_str("kalango.gate", &big));
    let req = request(res("content"), vec![root, t]);
    let (_d, s, n) = store_with(&req);
    assert!(n.stats.truncated >= 8);
    let d = s.get_trace(&tid_hex(1)).unwrap().unwrap();
    let max_run = |text: &str| text.split(|c| c != 'g').map(str::len).max().unwrap_or(0);
    let all = dump(&s);
    assert!(
        max_run(&all) <= 256,
        "uma sequência de {} bytes passou do teto",
        max_run(&all)
    );
    let tool = d
        .observations
        .iter()
        .find(|o| o.tool_name.is_some())
        .unwrap();
    assert!(tool.tool_name.as_deref().unwrap().len() <= 260);
    assert!(tool.status_message.as_deref().unwrap().len() <= 260);
    assert!(
        tool.metadata["attrs"]["kalango.gate"]
            .as_str()
            .unwrap()
            .len()
            <= 260
    );
    assert_eq!(tool.metadata["attrs"]["kalango.gates"][1], "curto");
}

#[test]
fn non_scalar_values_for_allowed_keys_are_dropped() {
    let mut s = chat_span(1, 2, 1, 100);
    // lista de listas / objeto em chave permitida: não é escalar
    s.attributes.push(KeyValue {
        key: "kalango.gate".into(),
        value: Some(AnyValue {
            value: Some(any_value::Value::KvlistValue(KeyValueList {
                values: vec![kv_str("a", "CONTEUDO-ESCONDIDO")],
            })),
        }),
    });
    let req = request(res("metadata"), vec![root_span(1, 50), s]);
    let (_d, store, n) = store_with(&req);
    assert!(!dump(&store).contains("CONTEUDO-ESCONDIDO"));
    assert_eq!(n.stats.dropped_attrs, 1);
}

/// Too many attributes, too many spans, in the resource or in an event: the mark is found all the same, and so is the
/// mode without content.
#[test]
fn the_mark_of_a_secret_is_read_past_every_limit() {
    use train_ingest::normalize::{normalize, NormConfig};
    let filler = |n: usize| (0..n).map(|i| kv_str(&format!("kalango.x{i}"), "a")).collect::<Vec<_>>();
    let mark = || kv_bool("kalango.secret_in_context", true);
    let marked = |r: &train_ingest::otlp::ExportTraceServiceRequest| {
        let n = normalize(r, &NormConfig::default());
        n.items.iter().filter(|i| i.obs.metadata["secret_in_context"] == true).count()
    };
    // after the last attribute that is kept
    let mut s = root_span(1, 1_000);
    s.attributes = filler(500);
    s.attributes.push(mark());
    assert_eq!(marked(&request(res("content"), vec![s])), 1);
    // in any type; what cannot be read counts as a yes
    let unreadable = train_ingest::otlp::KeyValue { value: None, ..mark() };
    for (kv, n) in [
        (kv_int("kalango.secret_in_context", 1), 1),
        (kv_str("kalango.secret_in_context", "TRUE"), 1),
        (unreadable, 1),
        (kv_int("kalango.secret_in_context", 0), 0),
        (kv_bool("kalango.secret_in_context", false), 0),
    ] {
        let mut s = root_span(1, 1_000);
        s.attributes.push(kv.clone());
        assert_eq!(marked(&request(res("content"), vec![s])), n, "{kv:?}");
    }
    // in an event, past the events that are read
    let mut s = root_span(1, 1_000);
    s.events = (0..100).map(|_| event("x", filler(1))).collect();
    s.events.push(event("x", vec![mark()]));
    assert_eq!(marked(&request(res("content"), vec![s])), 1);
    // in the resource: every span
    let mut r = request(res("content"), vec![root_span(1, 1_000), chat_span(1, 2, 1, 1_100)]);
    r.resource_spans[0].resource.as_mut().unwrap().attributes.push(mark());
    assert_eq!(marked(&r), 2);
    // in the first span past the limit of one request
    let mut spans: Vec<_> = (0..NormConfig::default().max_spans).map(|_| chat_span(1, 2, 1, 1_100)).collect();
    let mut last = root_span(1, 1_000);
    last.attributes.push(mark());
    spans.push(last);
    assert_eq!(marked(&request(res("content"), spans)), 1);
    // a privacy mode past the limit is the one that counts
    let mut s = root_span(1, 1_000);
    s.attributes = filler(500);
    s.attributes.push(kv_str("kalango.privacy.mode", "none"));
    s.events = vec![event("gen_ai.user.message", vec![kv_str("content", "texto")])];
    let n = normalize(&request(res("content"), vec![s]), &NormConfig::default());
    assert_eq!(n.items[0].obs.input, None);
}

/// A session is an id in every mode; an agent may have the name of a flow, which only content mode keeps. Where words may
/// not stay there is a hash with the key of the base, the same for the same words.
#[test]
fn words_in_the_place_of_an_id_become_a_hash() {
    let d = tempfile::tempdir().unwrap();
    let ids = Store::open(&d.path().join("d")).unwrap().ids().unwrap();
    let root = |mode: &str, ids| {
        let mut s = root_span(1, 1_000);
        s.attributes.retain(|a| !matches!(a.key.as_str(), "kalango.session.id" | "kalango.agent.id"));
        s.attributes.push(kv_str("kalango.session.id", "consulta da maria"));
        s.attributes.push(kv_str("kalango.agent.id", "Resumo da maria"));
        let n = normalize(&request(res(mode), vec![s]), &NormConfig { ids, ..Default::default() });
        let r = n.items[0].root.clone().unwrap();
        (r.session_id, r.agent_id)
    };
    let (session, agent) = root("metadata", Some(ids));
    assert_eq!(session.as_deref(), Some(ids.label("consulta da maria").as_str()));
    assert!(agent.as_deref().unwrap().starts_with("id-") && agent != session);
    assert_eq!(root("content", Some(ids)), (session, Some("Resumo da maria".into())));
    assert_eq!(root("metadata", None), (None, None));
    assert_eq!(ids.label("conv-1"), "conv-1");
}
