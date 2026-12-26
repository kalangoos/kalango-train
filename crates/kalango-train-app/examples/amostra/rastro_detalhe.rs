//! Design scenarios of an opened trace: invented content that reproduces the design's example for Rastro (detail, in
//! progress, large content).
//!
//! The opened trace is "enviar_email · relatório de gastos" (14:32:08 with the design's clock, 3,8 s, 1 240 tokens,
//! session `41c2`, `LFM3-1.7B`), with the fixed id [`TRACE_ID`] (`tr_9c1f…e204` in the inspector). Its call tree is the
//! design's: `agent.run` › `plan · generation`, `buscar_arquivo`, `compose · generation`, `enviar_email` (approved by
//! the person), `answer · generation`. The scenarios, each one the list of `rastros` (whose rows include [`turns`])
//! with this trace in the state its screen shows:
//! - `rastro-detalhe`: the whole trace (page `rastro:9c1f3a7b5d0e4c8f9a2b6d1e0f73e204`);
//! - `rastro-em-andamento`: the trace still running: the root and the final answer started and have no end yet
//!   (`docs/INGEST.md` §2), the four calls before it ended;
//! - `rastro-conteudo-grande`: the trace whole, the e-mail tool's result holding 48 213 characters.
//!
//! The scores the design shows besides the person's approval (no undo, valid call format, quality) are written into
//! the store by `examples/curadoria/rastro_detalhe.rs` for these names. Every text and address here is invented.

use serde_json::{json, Value};

use crate::sample::{ev, i, list, msg, request, s, Turn, MS, SEC};

/// The opened trace (the inspector shows `tr_9c1f…e204`).
pub const TRACE_ID: &str = "9c1f3a7b5d0e4c8f9a2b6d1e0f73e204";

/// The scenarios of this module (`scripts/telas.json`).
const NAMES: [&str; 4] = [
    "rastro-detalhe",
    "rastro-detalhe-pontuar",
    "rastro-em-andamento",
    "rastro-conteudo-grande",
];

/// What state the opened trace is in.
#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Whole,
    Running,
    LargeResult,
}

/// The requests for scenario `name`, or `None` when the name is not one of this module's.
pub fn scenario(name: &str, now_ns: i64) -> Option<Vec<Value>> {
    if !NAMES.contains(&name) {
        return None;
    }
    let state = match name {
        "rastro-em-andamento" => State::Running,
        "rastro-conteudo-grande" => State::LargeResult,
        _ => State::Whole,
    };
    // the list beside the opened trace is the one of `rastros`; without it (that front not written yet) the trace alone
    let mut reqs: Vec<Value> = super::rastros::scenario("rastros", now_ns)
        .unwrap_or_default()
        .into_iter()
        .filter(|r| !has_trace(r, TRACE_ID))
        .collect();
    // the design's list beside the opened trace has eight rows of today: the list's ninth happened three days
    // earlier here (the store keeps its 1 284 traces)
    for r in &mut reqs {
        if spans_mut(r)
            .iter()
            .any(|sp| sp["name"].as_str() == Some(LIST_ONLY_ROW))
        {
            for sp in spans_mut(r) {
                move_back(sp, 3 * 24 * 3600 * SEC);
            }
        }
    }
    reqs.push(trace(now_ns, state));
    Some(reqs)
}

/// The row of the trace list's design that the detail's design does not show.
const LIST_ONLY_ROW: &str = "buscar_arquivo · fatura";

/// Every span of request `r`.
fn spans_mut(r: &mut Value) -> Vec<&mut Value> {
    let mut out = Vec::new();
    for rs in r["resourceSpans"].as_array_mut().into_iter().flatten() {
        for ss in rs["scopeSpans"].as_array_mut().into_iter().flatten() {
            out.extend(ss["spans"].as_array_mut().into_iter().flatten());
        }
    }
    out
}

/// Moves span `sp` (and its events) `by` nanoseconds earlier.
fn move_back(sp: &mut Value, by: i64) {
    let shift = |v: &mut Value| {
        if let Some(n) = v.as_str().and_then(|t| t.parse::<i64>().ok()) {
            *v = json!((n - by).to_string());
        } else if let Some(n) = v.as_i64() {
            *v = json!(n - by);
        }
    };
    shift(&mut sp["startTimeUnixNano"]);
    shift(&mut sp["endTimeUnixNano"]);
    for e in sp["events"].as_array_mut().into_iter().flatten() {
        shift(&mut e["timeUnixNano"]);
    }
}

/// The traces the detail golds open (the list of `rastros` includes them as its rows; that module must not make them
/// again): one OTLP/JSON request per trace.
pub fn turns(now_ns: i64) -> Vec<Value> {
    vec![trace(now_ns, State::Whole)]
}

/// Whether request `r` carries spans of trace `id`.
fn has_trace(r: &Value, id: &str) -> bool {
    r["resourceSpans"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|rs| rs["scopeSpans"].as_array().into_iter().flatten())
        .flat_map(|ss| ss["spans"].as_array().into_iter().flatten())
        .any(|sp| sp["traceId"].as_str() == Some(id))
}

fn span_id(k: u32) -> String {
    format!("9c1f00{k:02x}e204a0b1")
}

#[allow(clippy::too_many_arguments)]
fn span(
    t: &mut Turn,
    k: u32,
    parent: Option<u32>,
    name: &str,
    from_ms: i64,
    to_ms: i64,
    attrs: Vec<Value>,
    events: Vec<Value>,
) {
    let mut sp = json!({
        "traceId": TRACE_ID,
        "spanId": span_id(k),
        "name": name,
        "kind": 1,
        "startTimeUnixNano": (t.start + from_ms * MS).to_string(),
        "endTimeUnixNano": (t.start + to_ms * MS).to_string(),
        "attributes": attrs,
        "events": events,
    });
    if let Some(p) = parent {
        sp["parentSpanId"] = json!(span_id(p));
    }
    t.spans.push(sp);
}

/// A model call of the turn (`plan`, `compose`, `answer`), with the design's model name.
#[allow(clippy::too_many_arguments)]
fn generation(
    t: &mut Turn,
    k: u32,
    step: &str,
    from_ms: i64,
    to_ms: i64,
    tin: i64,
    tout: i64,
    prompt: (&str, i64),
    events: Vec<Value>,
) {
    let attrs = vec![
        s("gen_ai.operation.name", "chat"),
        s("gen_ai.provider.name", "llama.cpp"),
        s("gen_ai.request.model", "LFM3-1.7B"),
        i("gen_ai.usage.input_tokens", tin),
        i("gen_ai.usage.output_tokens", tout),
        list(
            "gen_ai.response.finish_reasons",
            &[if step == "answer" {
                "stop"
            } else {
                "tool_calls"
            }],
        ),
        s("kalango.prompt.name", prompt.0),
        i("kalango.prompt.version", prompt.1),
        s("kalango.provenance", "agent"),
    ];
    span(
        t,
        k,
        Some(1),
        &format!("{step} · generation"),
        from_ms,
        to_ms,
        attrs,
        events,
    );
}

/// A tool call of the turn (no access mark: the design's tree reads `ferramenta` and `ferramenta · aprovação`).
#[allow(clippy::too_many_arguments)]
fn tool(
    t: &mut Turn,
    k: u32,
    name: &str,
    from_ms: i64,
    to_ms: i64,
    approval: &str,
    extra: Vec<Value>,
    args: &str,
    result: &str,
) {
    let mut attrs = vec![
        s("gen_ai.operation.name", "execute_tool"),
        s("gen_ai.tool.name", name),
        s("kalango.tool.name", name),
        s("kalango.approval", approval),
        s("kalango.provenance", "tool_local"),
        s("gen_ai.tool.call.id", &format!("call_9c1f{k:04x}")),
    ];
    attrs.extend(extra);
    let events = vec![
        ev("kalango.tool.args", t.at(from_ms), vec![s("body", args)]),
        ev("kalango.tool.result", t.at(to_ms), vec![s("body", result)]),
    ];
    span(t, k, Some(1), name, from_ms, to_ms, attrs, events);
}

/// The design's long result: invented filler text of exactly 48 213 characters.
fn large_result() -> String {
    const LOREM: &str = "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut \
                         labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco \
                         laboris nisi ut aliquip ex ea commodo consequat. ";
    LOREM.chars().cycle().take(48_213).collect()
}

/// The trace "enviar_email · relatório de gastos" in `state`, as one request.
fn trace(now_ns: i64, state: State) -> Value {
    // 14:32:08 with the design's clock (14:40:00)
    let mut t = Turn::new(0, now_ns - (7 * 60 + 52) * SEC, "content", "41c2");
    let ask = "Envie o relatório de gastos para a equipe.";
    let events = vec![
        msg("gen_ai.system.message", t.at(0), "Você é o assistente do KalangoOS.", "agent"),
        msg("gen_ai.user.message", t.at(1), ask, "user"),
        ev(
            "gen_ai.choice",
            t.at(1100),
            vec![
                i("index", 0),
                s("finish_reason", "tool_calls"),
                s(
                    "message",
                    "{\"role\":\"assistant\",\"content\":\"Vou procurar o relatório.\",\"tool_calls\":[{\"name\":\"buscar_arquivo\"}]}",
                ),
            ],
        ),
    ];
    generation(&mut t, 2, "plan", 0, 1100, 380, 32, ("sistema", 7), events);
    tool(
        &mut t,
        3,
        "buscar_arquivo",
        1100,
        1400,
        "none",
        vec![],
        "{\"padrão\": \"gastos-2026*\"}",
        "{\"arquivos\": [\"gastos-2026.ods\"]}",
    );
    let events = vec![
        msg("gen_ai.user.message", t.at(1400), ask, "user"),
        ev(
            "gen_ai.choice",
            t.at(2300),
            vec![
                i("index", 0),
                s("finish_reason", "tool_calls"),
                s(
                    "message",
                    "{\"role\":\"assistant\",\"content\":\"Achei o arquivo; vou enviar.\",\"tool_calls\":[{\"name\":\"enviar_email\"}]}",
                ),
            ],
        ),
    ];
    generation(
        &mut t,
        4,
        "compose",
        1400,
        2300,
        250,
        38,
        ("ferramentas", 4),
        events,
    );
    let result = match state {
        State::LargeResult => large_result(),
        _ => "{\"ok\": true, \"id\": \"msg-0192\"}".to_owned(),
    };
    tool(
        &mut t,
        5,
        "enviar_email",
        2300,
        3500,
        "approved",
        // the person approved it at 14:32:10
        vec![i("kalango.approval.latency_ms", 600)],
        "{\"para\": \"equipe@exemplo.test\", \"assunto\": \"Relatório de gastos\", \"anexo\": \"gastos-2026.ods\"}",
        &result,
    );
    let running = state == State::Running;
    let mut events = vec![
        msg("gen_ai.user.message", t.at(3500), ask, "user"),
        ev(
            "gen_ai.choice",
            t.at(3800),
            vec![
                i("index", 0),
                s("finish_reason", "stop"),
                s(
                    "message",
                    "{\"role\":\"assistant\",\"content\":\"Enviei o relatório de gastos para a equipe.\"}",
                ),
            ],
        ),
    ];
    if running {
        events.truncate(1); // the answer is not there yet, nor its tokens
    }
    let (tokens_in, tokens_out) = if running { (0, 0) } else { (112, 28) };
    generation(
        &mut t,
        6,
        "answer",
        3500,
        3800,
        tokens_in,
        tokens_out,
        ("sistema", 7),
        events,
    );
    // the root, sent last: the turn's title for people (`langfuse.trace.name`), the person's approval, and the usage of
    // the agent's own routing (the 400 tokens the calls below do not account for)
    let mut root_attrs = vec![
        s("kalango.session.id", "41c2"),
        s("kalango.privacy.mode", "content"),
        s("kalango.release", "kalango-assist-v2"),
        s("kalango.provenance", "user"),
        s("kalango.user.signal", "approve"),
        s("langfuse.trace.name", "enviar_email · relatório de gastos"),
        i("gen_ai.usage.input_tokens", 400),
    ];
    let mut root_events = vec![
        msg("gen_ai.user.message", t.at(0), ask, "user"),
        msg(
            "gen_ai.assistant.message",
            t.at(3800),
            "Enviei o relatório de gastos para a equipe.",
            "agent",
        ),
    ];
    if running {
        root_attrs.retain(|a| a["key"] != "kalango.user.signal");
        root_events.truncate(1);
    }
    span(
        &mut t,
        1,
        None,
        "agent.run",
        0,
        3800,
        root_attrs,
        root_events,
    );
    if running {
        // started, no end: the answer and the root, the last two
        for sp in t.spans.iter_mut().rev().take(2) {
            sp["endTimeUnixNano"] = json!("0");
        }
    }
    request(&t, "kalango-agente")
}
