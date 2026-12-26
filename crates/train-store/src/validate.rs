//! Validadores **únicos** dos campos que a exportação sem conteúdo mantém (ids, nomes de modelo e de ferramenta,
//! níveis, rótulos de tamanho…). São aplicados nos DOIS caminhos: na importação de arquivos (nada de fora grava texto
//! livre nesses campos) e na exportação (defesa em profundidade: mesmo um banco adulterado não vaza por eles).
//!
//! Regra: um campo mantido ou passa pelo seu validador ou é descartado (e contado). Um validador de charset limita
//! formato e tamanho; ele não impede que alguém escreva um id "bonito" de até 64 caracteres, por isso só campos que são
//! de fato identificadores entram nessa lista.

use serde_json::{Map, Value};
use train_core::{is_tool_call_id, ObsKind, Observation, Score, Trace, LENGTH_BUCKETS};

/// Níveis de ferramenta aceitos (os crus do agente e os nomes do contrato).
pub const TOOL_LEVELS: &[&str] = &[
    "observar",
    "usuario",
    "sistema",
    "total",
    "read",
    "write",
    "system",
    "dangerous",
];
pub const FINISH_REASONS: &[&str] = &["stop", "length", "tool_calls", "content_filter", "error"];
/// The only values of `error.type` kept where content is not; any other becomes OpenTelemetry's [`OTHER_ERROR`].
pub const ERROR_TYPES: &[&str] = &[
    "model_error",
    "tool_error",
    "timeout",
    "cancelled",
    "interrupted",
    "denied",
    "blocked",
    "not_found",
    "permission_denied",
    "invalid_arguments",
    "rate_limited",
    "connection_error",
    "context_length",
    "out_of_memory",
    OTHER_ERROR,
];
pub const OTHER_ERROR: &str = "_OTHER";
/// The operations a span is named after (OpenTelemetry GenAI, and the root of the contract).
pub const OPERATIONS: &[&str] = &[
    ROOT_NAME,
    "chat",
    "text_completion",
    "generate_content",
    "embeddings",
    "execute_tool",
    "invoke_agent",
    "create_agent",
];
pub const ROOT_NAME: &str = "kalango.turn";
/// Pontuações que o próprio sistema gera (nomes fixos); outro nome vira `score` na exportação sem conteúdo.
pub const KNOWN_SCORE_NAMES: &[&str] = &[
    "tool_approval",
    "tool_error",
    "undo",
    "approval",
    "thumbs",
    "edited",
];

const LENGTH_KEYS: [&str; 3] = [
    "kalango.content.length",
    "kalango.output.length",
    "kalango.input.length",
];
const BUCKET_KEYS: [&str; 3] = [
    "kalango.content.length_bucket",
    "kalango.output.length_bucket",
    "kalango.input.length_bucket",
];

fn shaped(s: &str, max: usize, extra: &[u8]) -> bool {
    !s.is_empty()
        && s.len() <= max
        && s.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(b, b'_' | b'.' | b':' | b'-')
                || extra.contains(&b)
        })
}

/// Id de sessão/agente: `[A-Za-z0-9_.:-]`, 1 a 64 caracteres.
pub fn is_label(s: &str) -> bool {
    shaped(s, 64, &[])
}
/// Nome de ferramenta: igual a [`is_label`].
pub fn is_tool_name(s: &str) -> bool {
    shaped(s, 64, &[])
}
/// Nome de modelo: `[A-Za-z0-9_.:/+@-]`, 1 a 128 caracteres.
pub fn is_model_name(s: &str) -> bool {
    shaped(s, 128, b"/+@")
}
/// Id de pontuação: como [`is_label`], até 96 caracteres (cabe o prefixo `imp-<id>-` de uma importação).
/// An id the receiver or a tool made, with no words in it: `sig-<trace>-<known name>`, `appr-`/`err-`/`undo-` and the
/// ids of the span, or a UUID; each with or without the prefix of an import.
pub fn is_machine_score_id(s: &str) -> bool {
    let hex = |p: &str| !p.is_empty() && p.bytes().all(|b| b.is_ascii_hexdigit());
    let mut p: Vec<&str> = s.split('-').collect();
    while p.len() > 2 && p[0] == "imp" && p[1].len() == 16 && hex(p[1]) {
        p.drain(..2);
    }
    match p[..] {
        ["sig", trace, name] => trace.len() == 32 && hex(trace) && KNOWN_SCORE_NAMES.contains(&name),
        ["appr" | "err" | "undo", trace, span] => {
            trace.len() == 32 && hex(trace) && span.len() == 16 && hex(span)
        }
        _ => p.concat().len() == 32 && p.iter().all(|x| hex(x)),
    }
}

pub fn is_score_id(s: &str) -> bool {
    shaped(s, 96, &[])
}

/// The name of a span without words of the request: an operation of [`OPERATIONS`], alone or followed by the model or the
/// tool the span itself names; anything else becomes the fixed name of its kind.
pub fn fixed_name(o: &Observation) -> String {
    let target = match o.kind {
        ObsKind::Generation => o.model.as_deref(),
        ObsKind::Tool => o.tool_name.as_deref(),
        _ => None,
    };
    let op = o.name.split(' ').next().unwrap_or("");
    let op = match o.kind {
        _ if OPERATIONS.contains(&op) => op,
        ObsKind::Generation => "chat",
        ObsKind::Tool => "execute_tool",
        ObsKind::Agent => "invoke_agent",
        ObsKind::Event => "event",
        ObsKind::Span if o.parent_id.is_none() => ROOT_NAME,
        ObsKind::Span => "span",
    };
    match target {
        Some(t) => format!("{op} {t}"),
        None => op.to_owned(),
    }
}

/// The name of a model without the folders in front of it: a path says who the person is.
pub(crate) fn model_label(m: &str) -> Option<String> {
    let base = m.rsplit(['/', '\\']).next().unwrap_or(m);
    is_label(base).then(|| base.to_owned())
}

/// What a span may say where its content may not be: fixed words from closed lists, and identifiers by their shape (no
/// spaces, no slashes, no `@`, 64 characters). Every other text goes. Used for the spans of the modes without content, the
/// open ones and those of a trace that is held back.
pub fn only_labels(o: &mut Observation) {
    o.status_message = None;
    o.model = o.model.as_deref().and_then(model_label);
    for f in [&mut o.tool_name, &mut o.prompt_name] {
        f.take_if(|v| !is_label(v));
    }
    o.tool_level.take_if(|v| !TOOL_LEVELS.contains(&v.as_str()));
    o.tool_call_id.take_if(|v| !is_tool_call_id(v));
    o.finish_reason.take_if(|v| !FINISH_REASONS.contains(&v.as_str()));
    if let Some(p) = &mut o.model_params {
        match p.as_object_mut() {
            Some(m) => m.retain(|k, v| is_label(k) && v.is_number()),
            None => o.model_params = None,
        }
    }
    if let Some(m) = o.metadata.as_object_mut() {
        label_metadata(m);
    }
    o.name = fixed_name(o);
}

/// The same for the metadata of a span or of a trace.
pub fn label_metadata(m: &mut Map<String, Value>) {
    // the keys of an imported file are text too
    m.retain(|k, v| is_label(k) && match v {
        Value::String(s) if k == "error_type" => {
            if !ERROR_TYPES.contains(&s.as_str()) {
                *s = OTHER_ERROR.into();
            }
            true
        }
        Value::Object(inner) if k == "attrs" => {
            inner.retain(|k, v| is_label(k) && label_value(k, v));
            !inner.is_empty()
        }
        _ => label_value(k, v),
    });
}

fn label_value(key: &str, v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(_) | Value::Number(_) => true,
        Value::String(s) if key.ends_with(".length_bucket") => LENGTH_BUCKETS.contains(&s.as_str()),
        Value::String(s) => is_label(s),
        // lists of labels, of numbers, and the pairs of `paste_ranges`
        Value::Array(a) => a.iter().all(|x| !x.is_object() && label_value("", x)),
        Value::Object(_) => false,
    }
}

/// `kalango.secret_in_context`, as it may come: only what plainly says "no" is a no. A value nobody can read counts as a
/// secret.
pub fn says_secret(v: &Value) -> bool {
    match v {
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_i64() != Some(0),
        Value::String(s) => !matches!(s.trim().to_ascii_lowercase().as_str(), "false" | "0"),
        _ => true,
    }
}

/// A model the content-free export may name: every piece of its name is in a closed vocabulary (the LFM3 family, the
/// embedding models that go with it, sizes and quantizations).
pub fn is_known_model(m: &str) -> bool {
    const WORDS: &[&str] = &[
        "liquidai", "lfm3", "lfm2", "vl", "audio", "omni", "embedding", "colbert", "instruct", "base", "gguf", "f16", "bf16",
        "q4", "q5", "q6", "q8", "k", "m", "s", "0",
    ];
    // the sizes the family comes in; any other number could say something
    const SIZES: &[&str] = &["1.7b", "2b", "350m", "700m", "1.2b", "2.6b"];
    let m = m.to_ascii_lowercase().replace("lfm2.5", "lfm2");
    let name = m.strip_prefix("liquidai/").unwrap_or(&m);
    let mut pieces = name.strip_suffix(".gguf").unwrap_or(name).split(['-', '_', ':']);
    matches!(pieces.next(), Some("lfm3" | "lfm2")) && pieces.all(|p| SIZES.contains(&p) || WORDS.contains(&p))
}

fn fnv(data: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in data {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Os metadados que a exportação sem conteúdo mantém, **validados**: `tool_result_ids` (ids de chamada de ferramenta)
/// e, em `attrs`, os comprimentos (inteiros não negativos) e as faixas de tamanho (conjunto fixo). O resto é descartado.
/// Devolve `(metadados, quantos valores inválidos foram descartados)`.
pub fn validated_metadata(meta: &Value) -> (Value, u32) {
    let mut bad = 0u32;
    let mut out = Map::new();
    if let Some(arr) = meta.get("tool_result_ids").and_then(Value::as_array) {
        let ok: Vec<Value> = arr
            .iter()
            .filter(|v| v.as_str().is_some_and(is_tool_call_id))
            .take(64)
            .cloned()
            .collect();
        bad += (arr.len() - ok.len().min(arr.len())) as u32;
        if !ok.is_empty() {
            out.insert("tool_result_ids".into(), Value::Array(ok));
        }
    } else if meta.get("tool_result_ids").is_some() {
        bad += 1; // não é uma lista
    }
    if let Some(attrs) = meta.get("attrs").and_then(Value::as_object) {
        let mut kept = Map::new();
        for k in LENGTH_KEYS {
            if let Some(v) = attrs.get(k) {
                match v.as_i64().filter(|n| *n >= 0) {
                    Some(n) => {
                        kept.insert(k.into(), Value::from(n));
                    }
                    None => bad += 1,
                }
            }
        }
        for k in BUCKET_KEYS {
            if let Some(v) = attrs.get(k) {
                match v.as_str().filter(|s| LENGTH_BUCKETS.contains(s)) {
                    Some(s) => {
                        kept.insert(k.into(), Value::from(s));
                    }
                    None => bad += 1,
                }
            }
        }
        if !kept.is_empty() {
            out.insert("attrs".into(), Value::Object(kept));
        }
    }
    (
        if out.is_empty() {
            Value::Null
        } else {
            Value::Object(out)
        },
        bad,
    )
}

/// Na importação: reescreve **no lugar** só as chaves de metadados que a exportação mantém (substitui pelos valores
/// validados, remove as inválidas), preservando o resto do objeto. Devolve quantos valores inválidos foram descartados.
pub fn scrub_kept_metadata(meta: &mut Value) -> u32 {
    let Some(obj) = meta.as_object_mut() else {
        return 0;
    };
    let (valid, bad) = validated_metadata(&Value::Object(obj.clone()));
    obj.remove("tool_result_ids");
    if let Some(attrs) = obj.get_mut("attrs").and_then(Value::as_object_mut) {
        for k in LENGTH_KEYS.iter().chain(BUCKET_KEYS.iter()) {
            attrs.remove(*k);
        }
        if attrs.is_empty() {
            obj.remove("attrs");
        }
    }
    if let Some(v) = valid.get("tool_result_ids") {
        obj.insert("tool_result_ids".into(), v.clone());
    }
    if let Some(vattrs) = valid.get("attrs").and_then(Value::as_object) {
        let slot = obj
            .entry("attrs")
            .or_insert_with(|| Value::Object(Map::new()));
        if let Some(m) = slot.as_object_mut() {
            for (k, v) in vattrs {
                m.insert(k.clone(), v.clone());
            }
        }
    }
    bad
}

fn drop_unless(field: &mut Option<String>, ok: impl Fn(&str) -> bool, bad: &mut u32) {
    if field.as_deref().is_some_and(|v| !ok(v)) {
        *field = None;
        *bad += 1;
    }
}

/// Valida os campos de identificação do rastro que a exportação sem conteúdo mantém.
pub fn sanitize_trace(t: &mut Trace) -> u32 {
    let mut bad = 0;
    drop_unless(&mut t.session_id, is_label, &mut bad);
    drop_unless(&mut t.agent_id, is_label, &mut bad);
    bad
}

/// Valida os campos da observação que a exportação sem conteúdo mantém. Inválido = descartado (e contado).
pub fn sanitize_observation(o: &mut Observation) -> u32 {
    let mut bad = 0;
    drop_unless(&mut o.model, is_model_name, &mut bad);
    drop_unless(&mut o.tool_name, is_tool_name, &mut bad);
    drop_unless(&mut o.tool_level, |v| TOOL_LEVELS.contains(&v), &mut bad);
    drop_unless(
        &mut o.finish_reason,
        |v| FINISH_REASONS.contains(&v),
        &mut bad,
    );
    drop_unless(&mut o.tool_call_id, is_tool_call_id, &mut bad);
    // só parâmetros numéricos
    match o.model_params.take() {
        Some(Value::Object(m)) => {
            let total = m.len();
            let m: Map<String, Value> = m.into_iter().filter(|(_, v)| v.is_number()).collect();
            bad += (total - m.len()) as u32;
            o.model_params = (!m.is_empty()).then_some(Value::Object(m));
        }
        Some(_) => bad += 1,
        None => {}
    }
    bad += scrub_kept_metadata(&mut o.metadata);
    bad
}

/// Valida o id da pontuação (inválido vira um id derivado por hash, para não perder a identidade).
pub fn sanitize_score(s: &mut Score) -> u32 {
    if is_score_id(&s.id) {
        0
    } else {
        s.id = format!("h{:016x}", fnv(s.id.as_bytes()));
        1
    }
}

/// More than this is no count of one call: it is not kept (a sum of them would pass what a number holds).
pub const MAX_TOKENS: i64 = 1_000_000_000;
pub const MAX_COST: f64 = 1e9;
pub const MAX_SCORE: f64 = 1e12;
/// The year 2100, in ns.
pub const MAX_TIME_NS: i64 = 4_102_444_800_000_000_000;

fn count(v: i64) -> i64 {
    if (0..=MAX_TOKENS).contains(&v) { v } else { 0 }
}

/// Every number of a span within what it can be. An absurd one counts as not said.
pub(crate) fn numbers(o: &mut Observation) {
    let time = |v: i64| (0..=MAX_TIME_NS).contains(&v).then_some(v);
    o.usage_in = count(o.usage_in);
    o.usage_out = count(o.usage_out);
    if !(0.0..=MAX_COST).contains(&o.cost) {
        o.cost = 0.0;
    }
    let start = time(o.start_ns).or(time(o.end_ns)).unwrap_or_else(train_core::time::now_ns);
    o.end_ns = time(o.end_ns).unwrap_or(start);
    o.start_ns = start;
    o.prompt_version = o.prompt_version.filter(|v| (0..=crate::registry::MAX_VERSION).contains(v));
}

pub(crate) fn fine_numbers(o: &Observation) -> bool {
    (0..=MAX_TOKENS).contains(&o.usage_in)
        && (0..=MAX_TOKENS).contains(&o.usage_out)
        && (0.0..=MAX_COST).contains(&o.cost)
        && (0..=MAX_TIME_NS).contains(&o.start_ns)
        && (0..=MAX_TIME_NS).contains(&o.end_ns)
        && o.prompt_version.is_none_or(|v| (0..=crate::registry::MAX_VERSION).contains(&v))
}

/// A score with another value says nothing: it is refused.
pub(crate) fn fine_score(s: &train_core::Score) -> bool {
    let value = match s.value {
        train_core::ScoreValue::Num(v) => (-MAX_SCORE..=MAX_SCORE).contains(&v),
        _ => true,
    };
    value && (0..=MAX_TIME_NS).contains(&s.ts_ns)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn id_and_name_shapes() {
        for ok in ["s-1", "agente", "a.b:c_d", &"x".repeat(64)] {
            assert!(is_label(ok) && is_tool_name(ok), "{ok}");
        }
        for bad in [
            "",
            "tem espaço",
            "com/barra",
            "acentuação",
            &"x".repeat(65),
            "a\nb",
            "a;b",
        ] {
            assert!(!is_label(bad) && !is_tool_name(bad), "{bad:?}");
        }
        for ok in [
            "lfm3-1.7b",
            "org/modelo-q8_0.gguf",
            "m+x@1",
            &"m".repeat(128),
        ] {
            assert!(is_model_name(ok), "{ok}");
        }
        for bad in ["", "modelo com espaço", &"m".repeat(129), "m\"x", "m,n"] {
            assert!(!is_model_name(bad), "{bad:?}");
        }
        assert!(is_score_id(&"s".repeat(96)) && !is_score_id(&"s".repeat(97)));
    }

    #[test]
    fn validated_metadata_keeps_only_valid_labels_and_counts_the_rest() {
        let m = json!({
            "tool_result_ids": ["call_0123456789abcdef", "SEGREDO COM ESPAÇO", 7],
            "attrs": {"kalango.output.length": 12, "kalango.content.length": -1,
                      "kalango.output.length_bucket": "<1KiB", "kalango.input.length_bucket": "texto livre",
                      "kalango.gate": "fica fora"},
            "livre": "texto livre"
        });
        let (v, bad) = validated_metadata(&m);
        assert_eq!(bad, 4);
        assert_eq!(
            v,
            json!({"tool_result_ids": ["call_0123456789abcdef"],
                   "attrs": {"kalango.output.length": 12, "kalango.output.length_bucket": "<1KiB"}})
        );
        assert_eq!(validated_metadata(&json!({"tool_result_ids": "x"})).1, 1);
        assert_eq!(validated_metadata(&Value::Null), (Value::Null, 0));
        // `scrub_kept_metadata` preserva o resto e troca só o que a exportação mantém
        let mut m2 = m.clone();
        assert_eq!(scrub_kept_metadata(&mut m2), 4);
        assert_eq!(m2["livre"], "texto livre");
        assert_eq!(m2["attrs"]["kalango.gate"], "fica fora");
        assert_eq!(m2["tool_result_ids"], json!(["call_0123456789abcdef"]));
        assert!(m2["attrs"].get("kalango.content.length").is_none());
    }
}
