//! OTLP -> modelo do armazém. Implementa o contrato de `docs/INGEST.md` (convenções GenAI + `kalango.*`).
//!
//! Nunca entra em pânico com entrada hostil: tudo que é inválido é descartado e contado.

use crate::otlp::{any_value::Value as V, AnyValue, ExportTraceServiceRequest, KeyValue, Span};
use crate::redact::redact_secrets;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use train_store::registry::ReportedPrompt;
use train_core::is_tool_call_id;
use train_core::time::clamp_u64;
use train_core::{
    Approval, Level, ObsKind, Observation, Provenance, Score, ScoreSource, ScoreValue, SpanId,
    SpanState,
    Taint, TraceId,
};
use train_store::{validate, IngestObs, TraceFields};

pub const SCHEMA_VERSION: i64 = 1;
/// The end of a text that was cut.
pub const SUFFIX: &str = "…[truncated]";
const ALLOWED_PREFIXES: &[&str] = &[
    "gen_ai.",
    "kalango.",
    "service.",
    "error.",
    "http.",
    "server.",
    "exception.",
];

#[derive(Clone, Debug)]
pub struct NormConfig {
    pub max_spans: usize,
    pub max_attrs: usize,
    pub max_events: usize,
    pub max_str: usize,
    /// Makes an id out of words, where the words may not be kept. Without it they are left out.
    pub ids: Option<train_store::ids::Ids>,
}

impl Default for NormConfig {
    fn default() -> Self {
        Self {
            max_spans: 2000,
            max_attrs: 128,
            max_events: 64,
            max_str: 64 * 1024,
            ids: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NormStats {
    pub spans_seen: u64,
    pub spans_accepted: u64,
    pub invalid_spans: u64,
    pub span_cap_dropped: u64,
    pub content_stripped: u64,
    pub secrets_redacted: u64,
    pub truncated: u64,
    pub newer_schema: u64,
    pub unknown_schema: u64,
    pub dropped_attrs: u64,
}

impl NormStats {
    pub fn merge(&mut self, o: &NormStats) {
        self.spans_seen += o.spans_seen;
        self.spans_accepted += o.spans_accepted;
        self.invalid_spans += o.invalid_spans;
        self.span_cap_dropped += o.span_cap_dropped;
        self.content_stripped += o.content_stripped;
        self.secrets_redacted += o.secrets_redacted;
        self.truncated += o.truncated;
        self.newer_schema += o.newer_schema;
        self.unknown_schema += o.unknown_schema;
        self.dropped_attrs += o.dropped_attrs;
    }
}

#[derive(Clone, Debug, Default)]
pub struct Normalized {
    pub items: Vec<IngestObs>,
    pub scores: Vec<Score>,
    /// The texts of the prompt versions the calls used, when the agent sent them.
    pub prompts: Vec<ReportedPrompt>,
    pub stats: NormStats,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Privacy {
    None,
    Metadata,
    Content,
}

impl Privacy {
    fn parse(s: &str) -> Self {
        match s {
            "content" => Self::Content,
            "none" => Self::None,
            _ => Self::Metadata,
        }
    }
}

#[derive(Clone, Debug)]
enum Av {
    S(String),
    I(i64),
    B(bool),
    D(f64),
    J(Value),
}

fn any_to_json(v: &AnyValue, depth: usize) -> Value {
    if depth > 6 {
        return Value::String("[too deep]".into());
    }
    match &v.value {
        None => Value::Null,
        Some(V::StringValue(s)) => Value::String(s.clone()),
        Some(V::BoolValue(b)) => Value::Bool(*b),
        Some(V::IntValue(i)) => json!(i),
        Some(V::DoubleValue(d)) => {
            serde_json::Number::from_f64(*d).map_or(Value::Null, Value::Number)
        }
        Some(V::ArrayValue(a)) => Value::Array(
            a.values
                .iter()
                .take(256)
                .map(|x| any_to_json(x, depth + 1))
                .collect(),
        ),
        Some(V::KvlistValue(l)) => {
            let mut m = Map::new();
            for kv in l.values.iter().take(256) {
                if let Some(x) = &kv.value {
                    m.insert(kv.key.clone(), any_to_json(x, depth + 1));
                }
            }
            Value::Object(m)
        }
        Some(V::BytesValue(b)) => Value::String(format!("[{} bytes]", b.len())),
    }
}

fn to_av(v: &AnyValue) -> Option<Av> {
    Some(match v.value.as_ref()? {
        V::StringValue(s) => Av::S(s.clone()),
        V::BoolValue(b) => Av::B(*b),
        V::IntValue(i) => Av::I(*i),
        V::DoubleValue(d) => Av::D(*d),
        _ => Av::J(any_to_json(v, 0)),
    })
}

/// Says that a secret was in the model's context.
const SECRET_KEY: &str = "kalango.secret_in_context";
const OMITTED_KEY: &str = "kalango.content.omitted";
const RESULT_SECRET_KEY: &str = "kalango.tool.result_secret";

/// The attributes that protect something. They are read before any other, so a span with too many attributes does not
/// lose them to the limit.
const GUARDS: &[&str] = &[
    SECRET_KEY,
    OMITTED_KEY,
    RESULT_SECRET_KEY,
    "kalango.privacy.mode",
    "kalango.provenance",
    "kalango.taint",
];

/// `true` when `key` is there, in any of `kvs`, and does not plainly say "no": a value nobody can read is a yes. All the
/// attributes are looked at, whatever the limits.
fn flagged(kvs: &[KeyValue], key: &str) -> bool {
    kvs.iter().filter(|kv| kv.key == key).any(|kv| {
        match kv.value.as_ref().and_then(|v| v.value.as_ref()) {
            Some(V::BoolValue(b)) => *b,
            Some(V::IntValue(i)) => *i != 0,
            Some(V::StringValue(s)) => validate::says_secret(&Value::String(s.clone())),
            _ => true,
        }
    })
}

/// These attributes say that a secret was in the model's context.
fn secret_mark(kvs: &[KeyValue]) -> bool {
    flagged(kvs, SECRET_KEY)
        || kvs.iter().filter(|kv| kv.key == OMITTED_KEY).any(|kv| {
            match kv.value.as_ref().and_then(|v| v.value.as_ref()) {
                Some(V::StringValue(s)) => s.trim().eq_ignore_ascii_case("secret_in_context"),
                _ => true,
            }
        })
}

/// The same for a whole span, its events included.
fn span_is_secret(sp: &Span) -> bool {
    secret_mark(&sp.attributes) || sp.events.iter().any(|e| secret_mark(&e.attributes))
}

struct Attrs(HashMap<String, Av>);

impl Attrs {
    fn build(kvs: &[KeyValue], max: usize, filter: bool) -> Self {
        let mut m = HashMap::new();
        let guard = |kv: &&KeyValue| GUARDS.contains(&kv.key.as_str());
        let rest = kvs.iter().filter(|kv| !guard(kv));
        for kv in kvs.iter().filter(guard).chain(rest).take(max) {
            if filter && !ALLOWED_PREFIXES.iter().any(|p| kv.key.starts_with(p)) {
                continue;
            }
            if let Some(a) = kv.value.as_ref().and_then(to_av) {
                m.insert(kv.key.clone(), a);
            }
        }
        Attrs(m)
    }
    fn s(&self, k: &str) -> Option<String> {
        match self.0.get(k)? {
            Av::S(s) => Some(s.clone()),
            Av::J(Value::String(s)) => Some(s.clone()),
            Av::J(v) => serde_json::to_string(v).ok(),
            Av::I(i) => Some(i.to_string()),
            Av::D(d) => Some(d.to_string()),
            Av::B(b) => Some(b.to_string()),
        }
    }
    fn i(&self, k: &str) -> Option<i64> {
        match self.0.get(k)? {
            Av::I(i) => Some(*i),
            Av::D(d) if d.is_finite() => Some(*d as i64),
            Av::S(s) => s.parse().ok(),
            _ => None,
        }
    }
    fn f(&self, k: &str) -> Option<f64> {
        match self.0.get(k)? {
            Av::D(d) if d.is_finite() => Some(*d),
            Av::I(i) => Some(*i as f64),
            Av::S(s) => s.parse().ok().filter(|f: &f64| f.is_finite()),
            _ => None,
        }
    }
    fn b(&self, k: &str) -> Option<bool> {
        match self.0.get(k)? {
            Av::B(b) => Some(*b),
            Av::S(s) => s.parse().ok(),
            _ => None,
        }
    }
    fn list(&self, k: &str) -> Vec<String> {
        match self.0.get(k) {
            Some(Av::J(Value::Array(a))) => a
                .iter()
                .filter_map(|x| x.as_str().map(str::to_owned))
                .collect(),
            Some(Av::S(s)) => {
                if let Ok(Value::Array(a)) = serde_json::from_str::<Value>(s) {
                    a.iter()
                        .filter_map(|x| x.as_str().map(str::to_owned))
                        .collect()
                } else {
                    vec![s.clone()]
                }
            }
            _ => vec![],
        }
    }
}

struct Ctx<'a> {
    cfg: &'a NormConfig,
    stats: NormStats,
    prompts: Vec<ReportedPrompt>,
}

impl Ctx<'_> {
    /// Trunca, redige segredos e conta.
    fn clean(&mut self, s: &str) -> String {
        // Primeiro redige o texto INTEIRO (um segredo cortado na fronteira deixaria de ser reconhecido),
        // depois trunca o resultado já redigido.
        let mut t = match redact_secrets(s) {
            Some((r, n)) => {
                self.stats.secrets_redacted += u64::from(n);
                r
            }
            None => s.to_owned(),
        };
        if t.len() > self.cfg.max_str {
            self.stats.truncated += 1;
            let mut cut = self.cfg.max_str;
            while !t.is_char_boundary(cut) {
                cut -= 1;
            }
            t.truncate(cut);
            t.push_str(SUFFIX);
        }
        t
    }

    /// Valor curto de metadado (nome, id, etiqueta): redigido e com no máximo 256 bytes, para que uma chave
    /// permitida não sirva de contrabando de conteúdo.
    fn short(&mut self, s: &str) -> String {
        const MAX: usize = 256;
        let mut t = match redact_secrets(s) {
            Some((r, n)) => {
                self.stats.secrets_redacted += u64::from(n);
                r
            }
            None => s.to_owned(),
        };
        if t.len() > MAX {
            self.stats.truncated += 1;
            let mut cut = MAX;
            while !t.is_char_boundary(cut) {
                cut -= 1;
            }
            t.truncate(cut);
            t.push('…');
        }
        t
    }

    /// Como `clean`, mas debitando do orçamento de conteúdo do span (256 KiB).
    fn content(&mut self, budget: &mut usize, s: &str) -> String {
        let t = self.clean(s);
        if t.len() <= *budget {
            *budget -= t.len();
            return t;
        }
        self.stats.truncated += 1;
        let mut cut = *budget;
        while !t.is_char_boundary(cut) {
            cut -= 1;
        }
        *budget = 0;
        format!("{}{SUFFIX}", &t[..cut])
    }
}

fn kind_of(name: &str, a: &Attrs) -> ObsKind {
    match a.s("gen_ai.operation.name").as_deref() {
        Some("chat" | "text_completion" | "generate_content" | "embeddings") => ObsKind::Generation,
        Some("execute_tool") => ObsKind::Tool,
        Some("invoke_agent" | "create_agent") => ObsKind::Agent,
        _ => {
            if a.0.contains_key("kalango.event.name") {
                ObsKind::Event
            } else if a.0.contains_key("gen_ai.request.model") {
                ObsKind::Generation
            } else if name.starts_with("execute_tool ") || a.0.contains_key("kalango.tool.name") {
                ObsKind::Tool
            } else {
                ObsKind::Span
            }
        }
    }
}

/// Teto de conteúdo por span (soma de entradas e saídas), além do teto por string.
const MAX_CONTENT_PER_SPAN: usize = 256 * 1024;

const MSG_EVENTS: &[(&str, &str)] = &[
    ("gen_ai.system.message", "system"),
    ("gen_ai.user.message", "user"),
    ("gen_ai.assistant.message", "assistant"),
    ("gen_ai.tool.message", "tool"),
];

/// Chaves cujo valor pode ser guardado como metadado (escalares curtos). Qualquer outra é descartada e contada.
const ALLOWED_EXTRA: &[&str] = &[
    "kalango.gate",
    "kalango.gates",
    "kalango.flow.draft",
    "kalango.redactions",
    "kalango.model_calls",
    "kalango.tool_calls",
    "kalango.input.omitted_messages",
    "kalango.block.rule",
    "kalango.event.name",
    "kalango.secret_in_context",
    "kalango.tool.args_omitted",
    "kalango.content.length",
    "kalango.output.length",
    "kalango.input.length",
    "kalango.content.length_bucket",
    "kalango.output.length_bucket",
    "kalango.input.length_bucket",
    "kalango.approval.latency_ms",
    "kalango.content.omitted",
    "kalango.redactions.final",
    "kalango.stopped",
];

/// Chaves lidas para campos tipados (ou ignoradas de propósito); nunca vão para `metadata.attrs`.
const CONSUMED: &[&str] = &[
    "gen_ai.operation.name",
    "gen_ai.provider.name",
    "gen_ai.system",
    "gen_ai.request.model",
    "gen_ai.response.model",
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.output_tokens",
    "gen_ai.usage.prompt_tokens",
    "gen_ai.usage.completion_tokens",
    "gen_ai.response.finish_reasons",
    "gen_ai.request.temperature",
    "gen_ai.request.top_p",
    "gen_ai.request.max_tokens",
    "gen_ai.tool.name",
    "kalango.tool.name",
    "kalango.tool.level",
    "kalango.tool.read_only",
    "kalango.approval",
    "kalango.approval.auto",
    "gen_ai.tool.call.id",
    "kalango.tool.call.id",
    "kalango.tool.call.ids",
    "kalango.paste.ranges",
    "kalango.tool.result_secret",
    "kalango.provenance",
    "kalango.taint",
    "kalango.level",
    "kalango.cost.usd",
    "kalango.prompt.name",
    "kalango.prompt.version",
    "kalango.privacy.mode",
    "kalango.session.id",
    "kalango.agent.id",
    "kalango.flow.id",
    "kalango.turn.index",
    "kalango.release",
    "kalango.tags",
    "kalango.user.signal",
    "langfuse.trace.name",
    "kalango.truncated",
    "kalango.undo",
    "kalango.schema_version",
    "error.type",
];

/// Atributos que carregam conteúdo (texto de pessoas/modelos/ferramentas), em qualquer convenção.
fn is_content_key(k: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "gen_ai.prompt",
        "gen_ai.completion",
        "gen_ai.system_instructions",
        "gen_ai.tool.call.arguments",
        "gen_ai.tool.call.result",
        "gen_ai.input.",
        "gen_ai.output.",
        "gen_ai.content",
        "gen_ai.request.messages",
        "gen_ai.response.messages",
    ];
    const SUFFIXES: &[&str] = &[
        ".content",
        ".text",
        ".arguments",
        ".args",
        ".result",
        ".body",
        ".message",
        ".messages",
        ".prompt",
        ".completion",
        ".output",
        ".input",
    ];
    PREFIXES.iter().any(|p| k.starts_with(p)) || SUFFIXES.iter().any(|s| k.ends_with(s))
}

pub use train_core::LENGTH_BUCKETS;

/// Valores de `kalango.content.omitted` que o emissor manda: a passada final tirou o conteúdo do span
/// (`final_pass`) ou o modelo viu um segredo no contexto e só metadados saem (`secret_in_context`).
pub const CONTENT_OMITTED: &[&str] = &["final_pass", "secret_in_context"];

/// Teto de trechos colados guardados por rastro.
const MAX_PASTE_RANGES: usize = 64;

/// `kalango.paste.ranges`: lista de pares `[início, fim]` de inteiros (o emissor manda como texto JSON ou como lista).
/// Só posições no pedido, nunca conteúdo. Inválido (forma errada, negativo, início > fim, fim além do texto quando o
/// tamanho é conhecido, mais de 64 pares) = `None` (descartado e contado).
fn parse_paste_ranges(v: &Av, text_len: Option<usize>) -> Option<Vec<[i64; 2]>> {
    let parsed: Value = match v {
        Av::S(s) if s.len() <= 4096 => serde_json::from_str(s).ok()?,
        Av::J(j) => j.clone(),
        _ => return None,
    };
    let arr = parsed.as_array()?;
    if arr.len() > MAX_PASTE_RANGES {
        return None;
    }
    let mut out = Vec::with_capacity(arr.len());
    for pair in arr {
        let p = pair.as_array().filter(|p| p.len() == 2)?;
        let (a, b) = (p[0].as_i64()?, p[1].as_i64()?);
        if a < 0 || b < a || text_len.is_some_and(|n| b as usize > n) {
            return None;
        }
        out.push([a, b]);
    }
    Some(out)
}

/// Valor permitido de um metadado: escalar, ou lista curta de strings; strings com no máximo 256 bytes.
/// Comprimentos (`*.length`) são inteiros não negativos e faixas (`*.length_bucket`) vêm do conjunto fixo.
fn sanitize_extra(cx: &mut Ctx<'_>, key: &str, v: &Av) -> Option<Value> {
    // Valores exatos que o emissor manda (traces.rs do kalango-agente); qualquer outro é descartado e contado.
    match key {
        "kalango.content.omitted" => {
            return match v {
                Av::S(s) if CONTENT_OMITTED.contains(&s.as_str()) => Some(json!(s)),
                _ => None,
            }
        }
        "kalango.redactions.final" => {
            return match v {
                Av::I(i) if *i >= 0 => Some(json!(i)),
                _ => None,
            }
        }
        "kalango.stopped" => {
            return match v {
                Av::B(b) => Some(json!(b)),
                _ => None,
            }
        }
        _ => {}
    }
    if key.ends_with(".length_bucket") {
        return match v {
            Av::S(s) if LENGTH_BUCKETS.contains(&s.as_str()) => Some(json!(s)),
            _ => None,
        };
    }
    if key.ends_with(".length") {
        return match v {
            Av::I(i) if *i >= 0 => Some(json!(i)),
            _ => None,
        };
    }
    Some(match v {
        Av::B(b) => json!(b),
        Av::I(i) => json!(i),
        Av::D(d) if d.is_finite() => json!(d),
        Av::D(_) => return None,
        Av::S(s) => json!(cx.short(s)),
        Av::J(Value::Array(a)) => {
            let mut out = Vec::new();
            for x in a.iter().take(32) {
                out.push(json!(cx.short(x.as_str()?)));
            }
            Value::Array(out)
        }
        Av::J(_) => return None,
    })
}

pub fn normalize(req: &ExportTraceServiceRequest, cfg: &NormConfig) -> Normalized {
    let mut cx = Ctx {
        cfg,
        stats: NormStats::default(),
        prompts: Vec::new(),
    };
    let mut out = Normalized::default();
    let mut remaining = cfg.max_spans;
    for rs in &req.resource_spans {
        let res_attrs = Attrs::build(
            rs.resource.as_ref().map_or(&[][..], |r| &r.attributes),
            cfg.max_attrs,
            true,
        );
        let res_secret = rs.resource.as_ref().is_some_and(|r| secret_mark(&r.attributes));
        let schema = res_attrs.i("kalango.schema_version");
        let res_privacy = res_attrs
            .s("kalango.privacy.mode")
            .map(|s| Privacy::parse(&s));
        let service = res_attrs.s("service.name").map(|s| cx.short(&s));
        let service_version = res_attrs.s("service.version").map(|s| cx.short(&s));
        for ss in &rs.scope_spans {
            for sp in &ss.spans {
                cx.stats.spans_seen += 1;
                let secret = res_secret || span_is_secret(sp);
                // one that brings the mark of a secret is never dropped: the content of its turn depends on it
                if remaining == 0 && !secret {
                    cx.stats.span_cap_dropped += 1;
                    continue;
                }
                match schema {
                    None => cx.stats.unknown_schema += 1,
                    Some(v) if v > SCHEMA_VERSION => cx.stats.newer_schema += 1,
                    _ => {}
                }
                let Some((item, scores)) = span(
                    &mut cx,
                    sp,
                    secret,
                    res_privacy,
                    service.as_deref(),
                    service_version.as_deref(),
                    schema,
                ) else {
                    cx.stats.invalid_spans += 1;
                    continue;
                };
                remaining = remaining.saturating_sub(1);
                cx.stats.spans_accepted += 1;
                out.items.push(item);
                out.scores.extend(scores);
            }
        }
    }
    out.stats = cx.stats;
    out.prompts = cx.prompts;
    out
}

fn span(
    cx: &mut Ctx<'_>,
    sp: &Span,
    secret_ctx: bool,
    res_privacy: Option<Privacy>,
    service: Option<&str>,
    service_version: Option<&str>,
    schema: Option<i64>,
) -> Option<(IngestObs, Vec<Score>)> {
    let trace_id = TraceId::from_slice(&sp.trace_id)?;
    let span_id = SpanId::from_slice(&sp.span_id)?;
    let parent = SpanId::from_slice(&sp.parent_span_id).filter(|p| *p != span_id);
    let cfg = cx.cfg;
    let a = Attrs::build(&sp.attributes, cfg.max_attrs, false);
    cx.stats.dropped_attrs += sp.attributes.len().saturating_sub(cfg.max_attrs) as u64;
    // no start or no end (absent or 0 in OTLP): the span is still open; its end comes later, same span id, with both
    let open = sp.end_time_unix_nano == 0 || sp.start_time_unix_nano == 0;
    let start = match (clamp_u64(sp.start_time_unix_nano), clamp_u64(sp.end_time_unix_nano)) {
        (0, 0) => train_core::time::now_ns(),
        (0, end) => end,
        (start, _) => start,
    };
    let end = clamp_u64(sp.end_time_unix_nano).max(start);
    let kind = kind_of(&sp.name, &a);

    let privacy = a
        .s("kalango.privacy.mode")
        .map(|s| Privacy::parse(&s))
        .or(res_privacy)
        .unwrap_or(Privacy::Metadata);
    let none_mode = privacy == Privacy::None;
    let result_secret = flagged(&sp.attributes, RESULT_SECRET_KEY);
    let secret = result_secret || secret_ctx;
    // conteúdo só no modo `content` e nunca em span marcado como secreto
    let content_ok = privacy == Privacy::Content && !secret;

    let name = cx.short(&sp.name);
    let mut o = Observation::new(trace_id, span_id, kind, name);
    o.parent_id = parent;
    o.start_ns = start;
    o.end_ns = end;
    if open {
        o.state = SpanState::Open;
    }
    o.model = a
        .s("gen_ai.request.model")
        .or_else(|| a.s("gen_ai.response.model"))
        .map(|m| cx.short(&m));
    o.usage_in = a
        .i("gen_ai.usage.input_tokens")
        .or_else(|| a.i("gen_ai.usage.prompt_tokens"))
        .unwrap_or(0)
        .max(0);
    o.usage_out = a
        .i("gen_ai.usage.output_tokens")
        .or_else(|| a.i("gen_ai.usage.completion_tokens"))
        .unwrap_or(0)
        .max(0);
    o.cost = a.f("kalango.cost.usd").filter(|c| *c >= 0.0).unwrap_or(0.0);
    let reasons = a.list("gen_ai.response.finish_reasons");
    if !reasons.is_empty() {
        o.finish_reason = Some(cx.short(&reasons.join(",")));
    }
    let mut params = Map::new();
    for (k, out_k) in [
        ("gen_ai.request.temperature", "temperature"),
        ("gen_ai.request.top_p", "top_p"),
        ("gen_ai.request.max_tokens", "max_tokens"),
    ] {
        if let Some(f) = a.f(k) {
            params.insert(out_k.into(), json!(f));
        }
    }
    if !params.is_empty() {
        o.model_params = Some(Value::Object(params));
    }
    if !none_mode {
        o.prompt_name = a.s("kalango.prompt.name").map(|s| cx.short(&s));
        o.prompt_version = a.i("kalango.prompt.version");
    }

    // ferramenta
    o.tool_name = a
        .s("kalango.tool.name")
        .or_else(|| a.s("gen_ai.tool.name"))
        .map(|s| cx.short(&s));
    // o nível do agente (observar/usuario/sistema/total) fica como veio; "read"/"write" se deriva de `tool_read_only`
    o.tool_level = a.s("kalango.tool.level").map(|s| cx.short(&s));
    o.tool_read_only = a.b("kalango.tool.read_only");
    // id (alias) da chamada de ferramenta: `call_` + 16 hex ou id curto; qualquer outra forma é descartada e contada
    for key in ["gen_ai.tool.call.id", "kalango.tool.call.id"] {
        if let Some(v) = a.s(key) {
            if is_tool_call_id(&v) {
                o.tool_call_id.get_or_insert(v);
            } else {
                cx.stats.dropped_attrs += 1;
            }
        }
    }
    o.approval = a.s("kalango.approval").and_then(|s| Approval::parse(&s));

    // nível
    o.level = a
        .s("kalango.level")
        .map(|s| Level::parse(&s))
        .unwrap_or(Level::Default);
    if let Some(st) = &sp.status {
        if st.code == 2 {
            o.level = Level::Error;
        }
        // texto livre: só no modo `content` (e fora de span secreto), curto e redigido
        if !st.message.is_empty() && content_ok {
            o.status_message = Some(cx.short(&st.message));
        }
    }

    // procedência e taint
    o.provenance = match a
        .s("kalango.provenance")
        .and_then(|s| s.parse::<Provenance>().ok())
    {
        Some(p) => p,
        None => match kind {
            ObsKind::Tool => Provenance::Unknown,
            _ => Provenance::Agent,
        },
    };
    let declared = a.list("kalango.taint");
    o.taint = Taint::from_tags(declared.iter().map(String::as_str));

    // metadados: só o que está na lista de permissão, com valores curtos
    let mut meta = Map::new();
    if let Some(sn) = service {
        meta.insert("service".into(), json!(sn));
    }
    if let Some(v) = a.s("error.type") {
        meta.insert("error_type".into(), json!(cx.short(&v)));
    }
    if a.b("kalango.truncated").unwrap_or(false) {
        meta.insert("producer_truncated".into(), json!(true));
    }
    if result_secret {
        meta.insert("result_omitted".into(), json!("secret"));
    }
    if secret_ctx {
        // the store holds back the content of the whole turn
        meta.insert("secret_in_context".into(), json!(true));
    }
    if secret {
        meta.insert("content_omitted".into(), json!("secret"));
    }
    if a.b("kalango.approval.auto").unwrap_or(false) {
        meta.insert("approval_auto".into(), json!(true));
    }
    let mut extra = Map::new();
    let mut stripped = false;
    let mut keys: Vec<&String> =
        a.0.keys()
            .filter(|k| !CONSUMED.contains(&k.as_str()))
            .collect();
    keys.sort();
    for k in keys {
        let key = k.as_str();
        if is_content_key(key) {
            // tratado adiante (modo `content`) ou removido
            if !content_ok {
                stripped = true;
            }
            continue;
        }
        if none_mode {
            cx.stats.dropped_attrs += 1; // modo `none`: nada além do esqueleto
            continue;
        }
        if ALLOWED_EXTRA.contains(&key) {
            match a.0.get(k).and_then(|v| sanitize_extra(cx, key, v)) {
                Some(v) => {
                    extra.insert(k.clone(), v);
                }
                None => cx.stats.dropped_attrs += 1,
            }
        } else {
            cx.stats.dropped_attrs += 1;
        }
    }
    // Rótulos dos eventos de mensagem (não são conteúdo): ids de resultado de ferramenta e procedência externa.
    let mut result_ids: Vec<String> = Vec::new();
    let mut event_taint = Taint::NONE;
    // `kalango.tool.call.ids` no próprio span (o modo só metadados não manda eventos): lista de aliases validados
    if let Some(av) = a.0.get("kalango.tool.call.ids") {
        let items: Vec<&Value> = match av {
            Av::J(Value::Array(arr)) => arr.iter().collect(),
            _ => Vec::new(),
        };
        if none_mode || !matches!(av, Av::J(Value::Array(_))) {
            cx.stats.dropped_attrs += 1;
        } else {
            for v in items.iter().take(MAX_PASTE_RANGES) {
                match v.as_str().filter(|x| is_tool_call_id(x)) {
                    Some(id) => {
                        if !result_ids.iter().any(|r| r == id) {
                            result_ids.push(id.to_owned());
                        }
                    }
                    None => cx.stats.dropped_attrs += 1,
                }
            }
            if items.len() > MAX_PASTE_RANGES {
                cx.stats.dropped_attrs += 1;
            }
        }
    }
    // intervalos colados: do raiz ou do evento da mensagem do usuário; o tamanho do texto, quando o evento o traz
    let mut paste: Option<Vec<[i64; 2]>> = None;
    let user_text_len: Option<usize> = sp
        .events
        .iter()
        .find(|e| e.name == "gen_ai.user.message")
        .and_then(|e| Attrs::build(&e.attributes, cfg.max_attrs, false).s("content"))
        .map(|c| c.chars().count());
    if let Some(av) = a.0.get("kalango.paste.ranges") {
        match parse_paste_ranges(av, user_text_len) {
            Some(r) if !none_mode => paste = Some(r),
            _ => cx.stats.dropped_attrs += 1,
        }
    }
    for ev in sp.events.iter().take(cfg.max_events) {
        let ea = Attrs::build(&ev.attributes, cfg.max_attrs, false);
        if let Some(v) = ea.s("kalango.tool.args_omitted") {
            if none_mode {
                cx.stats.dropped_attrs += 1;
            } else {
                extra.insert("kalango.tool.args_omitted".into(), json!(cx.short(&v)));
            }
        }
        if ev.name == "gen_ai.user.message" && paste.is_none() {
            if let Some(av) = ea.0.get("kalango.paste.ranges") {
                let len = ea.s("content").map(|c| c.chars().count());
                match parse_paste_ranges(av, len) {
                    Some(r) if !none_mode => paste = Some(r),
                    _ => cx.stats.dropped_attrs += 1,
                }
            }
        }
        if ev.name == "gen_ai.tool.message" {
            if let Some(id) = ea.s("kalango.tool.call.id") {
                if !is_tool_call_id(&id) || none_mode {
                    cx.stats.dropped_attrs += 1;
                } else if result_ids.len() < 64 && !result_ids.contains(&id) {
                    result_ids.push(id);
                }
            }
        }
    }
    // where a message came from is read in every event: the limit above is for what is stored, not for what protects
    for ev in sp.events.iter().filter(|ev| MSG_EVENTS.iter().any(|(n, _)| *n == ev.name)) {
        for kv in ev.attributes.iter().filter(|kv| kv.key == "kalango.provenance") {
            if let Some(V::StringValue(p)) = kv.value.as_ref().and_then(|v| v.value.as_ref()) {
                if let Ok(pv) = p.parse::<Provenance>() {
                    event_taint = event_taint.union(pv.taint());
                }
            }
        }
    }
    if !result_ids.is_empty() {
        result_ids.truncate(64);
        meta.insert("tool_result_ids".into(), json!(result_ids));
    }
    if let Some(r) = &paste {
        meta.insert("paste_ranges".into(), json!(r));
    }
    // uma mensagem externa na entrada contamina a observação, mesmo quando o texto não é guardado
    o.taint = o.taint.union(event_taint);
    if parent.is_none() {
        // raiz: o que ela mesma introduz (procedência dela e das mensagens dela) desce para os filhos
        o.intro_taint = o.provenance.taint().union(event_taint);
    }
    let root_extra = extra.clone();
    if !extra.is_empty() {
        meta.insert("attrs".into(), Value::Object(extra));
    }

    // conteúdo: eventos e atributos de conteúdo só no modo `content` e fora de span secreto
    let mut budget = MAX_CONTENT_PER_SPAN;
    let mut inputs: Vec<Value> = Vec::new();
    let mut outputs: Vec<Value> = Vec::new();
    let mut tool_in: Option<String> = None;
    let mut tool_out: Option<String> = None;
    for ev in sp.events.iter().take(cfg.max_events) {
        let ea = Attrs::build(&ev.attributes, cfg.max_attrs, false);
        let is_msg = MSG_EVENTS.iter().find(|(n, _)| *n == ev.name);
        let is_choice = ev.name == "gen_ai.choice";
        let is_targs = ev.name == "kalango.tool.args";
        let is_tres = ev.name == "kalango.tool.result";
        let is_prompt = ev.name == "kalango.prompt.body";
        if !(is_msg.is_some() || is_choice || is_targs || is_tres || is_prompt) {
            continue;
        }
        if !content_ok {
            // um evento só de rótulos (por exemplo `gen_ai.tool.message` com `kalango.tool.call.id`) não tem texto
            // para remover: não conta como conteúdo removido
            let has_text = ["content", "body", "message"]
                .iter()
                .any(|k| ea.0.contains_key(*k));
            if has_text {
                stripped = true;
            }
            continue;
        }
        if is_prompt {
            // only from a span that ended: an open one may still turn out to have a secret
            if let (false, Some(name), Some(version), Some(body)) =
                (open, &o.prompt_name, o.prompt_version, ea.s("body"))
            {
                // whole: it is scrubbed before anything measures or cuts it, and refused if it is too long
                let name = name.clone();
                cx.prompts.push(ReportedPrompt { trace_id, span_id: o.id, name, version, body });
            }
        } else if let Some((_, role)) = is_msg {
            let content = ea.s("content").unwrap_or_default();
            let mut m = Map::new();
            m.insert(
                "role".into(),
                json!(cx.short(&ea.s("role").unwrap_or_else(|| (*role).to_owned()))),
            );
            m.insert("content".into(), json!(cx.content(&mut budget, &content)));
            if let Some(id) = ea.s("kalango.tool.call.id").filter(|v| is_tool_call_id(v)) {
                m.insert("tool_call_id".into(), json!(id));
            }
            if let Some(p) = ea.s("kalango.provenance") {
                m.insert("provenance".into(), json!(cx.short(&p)));
                // um bloco externo no contexto contamina a observação (defesa em profundidade)
                if let Ok(pv) = p.parse::<Provenance>() {
                    o.taint = o.taint.union(pv.taint());
                }
            }
            // Só na raiz o `assistant.message` é a resposta final do turno. Numa chamada de modelo (ou em qualquer
            // span filho) ele é histórico da conversa, ou seja, ENTRADA, na ordem em que foi enviado; a saída
            // da chamada é o `gen_ai.choice`.
            if *role == "assistant" && parent.is_none() {
                outputs.push(Value::Object(m));
            } else {
                inputs.push(Value::Object(m));
            }
        } else if is_choice {
            let mut m = Map::new();
            if let Some(i) = ea.i("index") {
                m.insert("index".into(), json!(i));
            }
            if let Some(f) = ea.s("finish_reason") {
                m.insert("finish_reason".into(), json!(cx.short(&f)));
            }
            m.insert(
                "message".into(),
                json!(cx.content(&mut budget, &ea.s("message").unwrap_or_default())),
            );
            outputs.push(Value::Object(m));
        } else if is_targs {
            tool_in = ea.s("body").map(|b| cx.content(&mut budget, &b));
        } else if is_tres {
            tool_out = ea.s("body").map(|b| cx.content(&mut budget, &b));
        }
    }
    // formas por atributo (convenções GenAI mais novas)
    for (k, which) in [
        ("gen_ai.input.messages", 0),
        ("gen_ai.system_instructions", 0),
        ("gen_ai.output.messages", 1),
        ("gen_ai.tool.call.arguments", 2),
        ("gen_ai.tool.call.result", 3),
    ] {
        let Some(text) = a.s(k) else { continue };
        if !content_ok {
            stripped = true;
            continue;
        }
        let t = cx.content(&mut budget, &text);
        match which {
            0 => inputs.push(Value::String(t)),
            1 => outputs.push(Value::String(t)),
            2 => tool_in = Some(t),
            _ => tool_out = Some(t),
        }
    }
    if stripped {
        cx.stats.content_stripped += 1;
    }
    if content_ok {
        if !inputs.is_empty() {
            o.input = Some(Value::Array(inputs).to_string());
        }
        if !outputs.is_empty() {
            o.output = Some(Value::Array(outputs).to_string());
        }
        if tool_in.is_some() {
            o.input = tool_in;
        }
        if tool_out.is_some() {
            o.output = tool_out;
        }
    }
    if !meta.is_empty() {
        o.metadata = Value::Object(meta);
    }
    // where the content may not be, no other free text may take its place: words of closed lists, and identifiers
    let keeps_text = content_ok && !open;
    if !keeps_text {
        validate::only_labels(&mut o);
    }

    // raiz
    let mut scores = Vec::new();
    let root = if parent.is_none() {
        let mut tags: Vec<String> = if none_mode {
            vec![]
        } else {
            a.list("kalango.tags")
                .into_iter()
                .take(32)
                .map(|t| cx.short(&t))
                .filter(|t| keeps_text || validate::is_label(t))
                .collect()
        };
        tags.dedup();
        let mut tmeta = Map::new();
        if let Some(sn) = service {
            tmeta.insert("service".into(), json!(sn));
        }
        if !none_mode {
            if let Some(f) = a.s("kalango.flow.id") {
                tmeta.insert("flow_id".into(), json!(cx.short(&f)));
            }
        }
        if let Some(i) = a.i("kalango.turn.index") {
            tmeta.insert("turn_index".into(), json!(i));
        }
        tmeta.insert(
            "privacy_mode".into(),
            json!(match privacy {
                Privacy::None => "none",
                Privacy::Metadata => "metadata",
                Privacy::Content => "content",
            }),
        );
        if let Some(v) = schema {
            tmeta.insert("schema_version".into(), json!(v));
        }
        if !root_extra.is_empty() {
            tmeta.insert("attrs".into(), Value::Object(root_extra));
        }
        if let Some(r) = &paste {
            tmeta.insert("paste_ranges".into(), json!(r));
        }
        if !keeps_text {
            validate::label_metadata(&mut tmeta);
        }
        // the turn's title for people (Langfuse's `langfuse.trace.name`), apart from the root span's own name; it can
        // carry words of the request, so only content mode keeps it
        let title = a
            .s("langfuse.trace.name")
            .filter(|t| keeps_text && !t.trim().is_empty())
            .map(|t| cx.short(&t));
        // an agent may be called by the name the person gave a flow: words, which only content mode keeps
        let mut id = |key: &str, words: bool| {
            let v = cx.short(&a.s(key)?);
            if words || validate::is_label(&v) {
                return Some(v);
            }
            cfg.ids.map(|ids| ids.label(&v))
        };
        let tf = TraceFields {
            name: title.unwrap_or_else(|| o.name.clone()),
            session_id: id("kalango.session.id", false),
            user_id: None,
            agent_id: id("kalango.agent.id", keeps_text),
            tags,
            release: a
                .s("kalango.release")
                .or_else(|| service_version.map(str::to_owned))
                .map(|s| cx.short(&s))
                .filter(|s| keeps_text || validate::is_label(s)),
            version: None,
            input: o.input.clone(),
            output: o.output.clone(),
            metadata: Value::Object(tmeta),
        };
        if let Some(sig) = a.s("kalango.user.signal") {
            let (name, val) = match sig.as_str() {
                "approve" => ("approval", true),
                "deny" => ("approval", false),
                "undo" => ("undo", true),
                "thumbs_up" => ("thumbs", true),
                "thumbs_down" => ("thumbs", false),
                "edited" => ("edited", true),
                _ => ("", false),
            };
            if !name.is_empty() {
                scores.push(Score {
                    id: format!("sig-{}-{name}", trace_id.to_hex()),
                    trace_id,
                    observation_id: None,
                    name: name.into(),
                    value: ScoreValue::Bool(val),
                    source: ScoreSource::Signal,
                    comment: None,
                    ts_ns: end,
                });
            }
        }
        Some(tf)
    } else {
        None
    };

    // sinais automáticos da ferramenta
    if kind == ObsKind::Tool {
        let sig = |name: &str, v: bool, prefix: &str| Score {
            id: format!("{prefix}-{}-{}", trace_id.to_hex(), span_id.to_hex()),
            trace_id,
            observation_id: Some(span_id),
            name: name.into(),
            value: ScoreValue::Bool(v),
            source: ScoreSource::Signal,
            comment: None,
            ts_ns: end,
        };
        match o.approval {
            Some(Approval::Approved) => scores.push(sig("tool_approval", true, "appr")),
            Some(Approval::Denied) => scores.push(sig("tool_approval", false, "appr")),
            _ => {}
        }
        if o.level == Level::Error {
            scores.push(sig("tool_error", true, "err"));
        }
        if a.b("kalango.undo").unwrap_or(false) {
            scores.push(sig("undo", true, "undo"));
        }
    }
    Some((IngestObs { obs: o, root }, scores))
}
