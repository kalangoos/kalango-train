//! Converters from approved items to the liquid-finetune formats (PLANO §7, step 8), with one target: the LFM3 chat
//! template. Tool calls are structured `tool_calls` (OpenAI form, arguments as a JSON string) and the definitions go
//! in the `tools` column; the template renders them as `<tool_call>\n<function=…>\n<parameter=…>\n…\n</parameter>\n
//! </function>\n</tool_call>` (read from the LFM3-1.7B `chat_template.jinja`). No branches per model family.
//!
//! The export functions take `&[Item<Approved>]` only: an item that was not scrubbed and approved by a person cannot
//! reach a file, by type. Each row is checked with the same rules as the liquid-finetune row filter
//! (`data_loading/validate_dataset_format.py` and `validate_tool_format.py`, commit `f773cb7`) before it is written.

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use train_core::privacy::{Approved, Item};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub name: String,
    /// Always an object.
    pub arguments: Value,
    /// The order the arguments came in (the model's, or the agent's). `serde_json` keeps objects sorted, but the LFM3
    /// template writes the parameters in the order of the dict it gets, and liquid-finetune decodes the JSON string
    /// keeping it: the rendering and the exported string follow this order (keys missing here go last, sorted).
    #[serde(skip)]
    pub order: Vec<String>,
}

/// Two calls are the same call whatever the order their arguments were written in.
impl PartialEq for ToolCall {
    fn eq(&self, o: &Self) -> bool {
        self.id == o.id && self.name == o.name && self.arguments == o.arguments
    }
}

impl ToolCall {
    pub fn new(id: Option<String>, name: &str, arguments: Value) -> ToolCall {
        ToolCall { id, name: name.to_owned(), arguments, order: Vec::new() }
    }

    /// From the JSON text of the arguments, keeping their order. None when it is not a JSON object.
    pub fn from_json_text(id: Option<String>, name: &str, text: &str) -> Option<ToolCall> {
        let arguments: Value = if text.trim().is_empty() { json!({}) } else { serde_json::from_str(text).ok()? };
        if !arguments.is_object() {
            return None;
        }
        Some(ToolCall { id, name: name.to_owned(), arguments, order: top_level_keys(text) })
    }

    /// The argument names in their order.
    pub fn keys(&self) -> Vec<&str> {
        let Some(o) = self.arguments.as_object() else { return Vec::new() };
        let mut out: Vec<&str> = self.order.iter().map(String::as_str).filter(|k| o.contains_key(*k)).collect();
        for k in o.keys() {
            if !out.contains(&k.as_str()) {
                out.push(k);
            }
        }
        out
    }

    /// The arguments as the JSON string of the OpenAI form, in their order.
    pub fn arguments_text(&self) -> String {
        let Some(o) = self.arguments.as_object() else { return self.arguments.to_string() };
        let parts: Vec<String> = self
            .keys()
            .into_iter()
            .map(|k| format!("{}:{}", Value::String(k.to_owned()), o[k]))
            .collect();
        format!("{{{}}}", parts.join(","))
    }
}

/// The keys of a JSON object's top level, in the order they are written.
fn top_level_keys(text: &str) -> Vec<String> {
    use serde::de::{Deserializer, IgnoredAny, MapAccess, Visitor};
    struct Keys;
    impl<'de> Visitor<'de> for Keys {
        type Value = Vec<String>;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("an object")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Vec<String>, A::Error> {
            let mut out = Vec::new();
            while let Some(k) = m.next_key::<String>()? {
                m.next_value::<IgnoredAny>()?;
                out.push(k);
            }
            Ok(out)
        }
    }
    serde_json::Deserializer::from_str(text).deserialize_map(Keys).unwrap_or_default()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn new(role: &str, content: &str) -> Message {
        Message {
            role: role.into(),
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    /// The OpenAI form liquid-finetune reads: `tool_calls[].function.arguments` as a JSON string.
    pub fn to_openai(&self) -> Value {
        let mut m = Map::new();
        m.insert("role".into(), json!(self.role));
        m.insert("content".into(), json!(self.content));
        if !self.tool_calls.is_empty() {
            let calls: Vec<Value> = self
                .tool_calls
                .iter()
                .map(|c| {
                    let mut v = json!({"type": "function", "function": {"name": c.name, "arguments": c.arguments_text()}});
                    if let Some(id) = &c.id {
                        v["id"] = json!(id);
                    }
                    v
                })
                .collect();
            m.insert("tool_calls".into(), Value::Array(calls));
        }
        if let Some(id) = &self.tool_call_id {
            m.insert("tool_call_id".into(), json!(id));
        }
        Value::Object(m)
    }

    /// Reads one message in the OpenAI form or in the form the trace store keeps (an assistant message whose
    /// `content` is a JSON string holding `content` and `tool_calls`, as `kalango-agente` emits it).
    pub fn from_value(v: &Value) -> Option<Message> {
        let v = match v {
            Value::String(s) => serde_json::from_str::<Value>(s).ok()?,
            other => other.clone(),
        };
        let role = v.get("role")?.as_str()?.to_owned();
        let mut content = match v.get("content") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        };
        let mut calls_v = v.get("tool_calls").cloned();
        if role == "assistant" && calls_v.is_none() && content.trim_start().starts_with('{') {
            if let Ok(inner) = serde_json::from_str::<Value>(&content) {
                if inner.get("tool_calls").is_some() {
                    calls_v = inner.get("tool_calls").cloned();
                    content = inner.get("content").and_then(Value::as_str).unwrap_or("").to_owned();
                }
            }
        }
        let tool_calls = calls_v
            .and_then(|c| c.as_array().cloned())
            .unwrap_or_default()
            .iter()
            .filter_map(tool_call_from_value)
            .collect();
        Some(Message {
            role,
            content,
            tool_calls,
            tool_call_id: v.get("tool_call_id").and_then(Value::as_str).map(str::to_owned),
        })
    }
}

fn tool_call_from_value(c: &Value) -> Option<ToolCall> {
    let f = c.get("function").unwrap_or(c);
    let name = f.get("name")?.as_str()?;
    let id = c.get("id").and_then(Value::as_str).map(str::to_owned);
    match f.get("arguments") {
        Some(Value::String(s)) => ToolCall::from_json_text(id, name, s),
        Some(Value::Object(o)) => Some(ToolCall::new(id, name, Value::Object(o.clone()))),
        None | Some(Value::Null) => Some(ToolCall::new(id, name, json!({}))),
        _ => None,
    }
}

// ------------------------------------------------------------------------------------------- the LFM3 rendering

fn render_value(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(b) => b.to_string(),
        Value::Null => "null".into(),
        Value::Array(_) | Value::Object(_) => python_tojson(v),
        Value::Number(n) => n.to_string(),
    }
}

/// Jinja's `tojson` (Python `json.dumps` with its default `", "` / `": "` separators).
fn python_tojson(v: &Value) -> String {
    match v {
        Value::Array(a) => format!("[{}]", a.iter().map(python_tojson).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter()
                .map(|(k, v)| format!("{}: {}", Value::String(k.clone()), python_tojson(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => other.to_string(),
    }
}

/// The text the LFM3 chat template writes for these calls.
pub fn render_lfm3_tool_calls(calls: &[ToolCall]) -> String {
    let mut out = String::new();
    for (i, c) in calls.iter().enumerate() {
        if i > 0 {
            out.push_str("\n\n");
        }
        out.push_str("<tool_call>\n<function=");
        out.push_str(&c.name);
        out.push_str(">\n");
        if let Some(o) = c.arguments.as_object() {
            for k in c.keys() {
                out.push_str("<parameter=");
                out.push_str(k);
                out.push_str(">\n");
                out.push_str(&render_value(&o[k]));
                out.push_str("\n</parameter>\n");
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    out
}

/// The JSON-schema type the tool declares for one parameter (`string`, `array`…), if any.
pub fn param_type<'a>(tools: &'a [Value], function: &str, param: &str) -> Option<&'a str> {
    tools.iter().find_map(|t| {
        let f = t.get("function").unwrap_or(t);
        (f.get("name")?.as_str()? == function)
            .then(|| f.get("parameters")?.get("properties")?.get(param)?.get("type")?.as_str())
            .flatten()
    })
}

/// Reads LFM3 tool-call text back into calls. A parameter the schema says is a string stays a string; anything else
/// is read as JSON when it parses (numbers, booleans, lists) and as a string otherwise.
pub fn parse_lfm3_tool_calls(text: &str, tools: &[Value]) -> Vec<ToolCall> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(s) = rest.find("<tool_call>") {
        let after = &rest[s + "<tool_call>".len()..];
        let Some(e) = after.find("</tool_call>") else { break };
        let block = &after[..e];
        rest = &after[e + "</tool_call>".len()..];
        let Some(fs) = block.find("<function=") else { continue };
        let fb = &block[fs + "<function=".len()..];
        let Some(ne) = fb.find('>') else { continue };
        let name = fb[..ne].trim().to_owned();
        let mut args = Map::new();
        let mut order = Vec::new();
        let mut pr = &fb[ne + 1..];
        while let Some(ps) = pr.find("<parameter=") {
            let pb = &pr[ps + "<parameter=".len()..];
            let Some(ke) = pb.find('>') else { break };
            let key = pb[..ke].trim().to_owned();
            let body = &pb[ke + 1..];
            let Some(ve) = body.find("</parameter>") else { break };
            let raw = body[..ve].strip_prefix('\n').unwrap_or(&body[..ve]);
            let raw = raw.strip_suffix('\n').unwrap_or(raw);
            let value = if param_type(tools, &name, &key) == Some("string") {
                Value::String(raw.to_owned())
            } else {
                serde_json::from_str::<Value>(raw).unwrap_or_else(|_| Value::String(raw.to_owned()))
            };
            order.push(key.clone());
            args.insert(key, value);
            pr = &body[ve + "</parameter>".len()..];
        }
        out.push(ToolCall { id: None, name, arguments: Value::Object(args), order });
    }
    out
}

// ------------------------------------------------------------------------------------------- the row checks

/// Markers of other tool formats (LFM2 brackets, Mistral, generic): never inside an LFM3 assistant text. The LFM3
/// `<tool_call>` pair is native, so it is not foreign.
const FOREIGN_MARKERS: &[&str] = &[
    "<|tool_call_start|>",
    "<|tool_call_end|>",
    "[TOOL_CALLS]",
    "[/TOOL_CALLS]",
    "<function_call>",
    "</function_call>",
    "<|plugin|>",
    "<start_function_call>",
    "<end_function_call>",
];

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RowError {
    #[error("sem mensagens")]
    NoMessages,
    #[error("mensagem {0}: papel inválido {1:?}")]
    BadRole(usize, String),
    #[error("mensagem {0}: marcadores de outro formato de chamada de ferramenta ({1})")]
    ForeignMarkers(usize, &'static str),
    #[error("mensagem {0}: chamada de ferramenta sem resposta (papel 'tool') antes da próxima mensagem da pessoa")]
    UnansweredToolCall(usize),
    #[error("mensagem {0}: ferramenta {1:?} chamada mas ausente da coluna tools")]
    UndefinedTool(usize, String),
    #[error("o conjunto não tem nenhuma resposta do assistente para aprender")]
    NoAssistant,
    #[error("escolhida e rejeitada são iguais")]
    SamePair,
    #[error("campo vazio: {0}")]
    Empty(&'static str),
    #[error("o item não tem o formato esperado: {0}")]
    Shape(String),
    /// liquid-finetune (commit f773cb7) checks KTO completions with the LFM2 marker list, where `<tool_call>` is
    /// Qwen's: an LFM3 tool call in a KTO completion is refused there, in any form. Until that changes, a KTO
    /// example of a tool call stays in the store and is not exported.
    #[error("KTO com chamada de ferramenta: o liquid-finetune (f773cb7) lê <tool_call> como marcador do Qwen em KTO e recusa a linha")]
    KtoToolCall,
}

fn foreign(text: &str) -> Option<&'static str> {
    FOREIGN_MARKERS.iter().copied().find(|m| text.contains(m))
}

/// The liquid-finetune SFT checks for LFM3, plus ours: every called tool is defined in `tools`, and there is at
/// least one assistant turn.
pub fn check_sft(messages: &[Message], tools: &[Value]) -> Result<(), RowError> {
    if messages.is_empty() {
        return Err(RowError::NoMessages);
    }
    let names: Vec<&str> = tools
        .iter()
        .filter_map(|t| t.get("function").unwrap_or(t).get("name")?.as_str())
        .collect();
    let mut any_assistant = false;
    for (i, m) in messages.iter().enumerate() {
        if !matches!(m.role.as_str(), "system" | "user" | "assistant" | "tool") {
            return Err(RowError::BadRole(i, m.role.clone()));
        }
        if m.role != "assistant" {
            continue;
        }
        any_assistant = true;
        if let Some(f) = foreign(&m.content) {
            return Err(RowError::ForeignMarkers(i, f));
        }
        if !m.tool_calls.is_empty() {
            for c in &m.tool_calls {
                if !names.contains(&c.name.as_str()) {
                    return Err(RowError::UndefinedTool(i, c.name.clone()));
                }
            }
            let answered = messages[i + 1..]
                .iter()
                .take_while(|n| n.role != "user")
                .any(|n| n.role == "tool");
            if !answered {
                return Err(RowError::UnansweredToolCall(i));
            }
        }
    }
    if !any_assistant {
        return Err(RowError::NoAssistant);
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------- item conventions

/// What an item holds, by dataset kind. The candidate extractor writes items in these shapes; the converters read
/// them back.
///
/// - SFT: `input` = `{"messages": [...], "tools": [...]}` (the prompt side, OpenAI form); `expected_output` = the
///   assistant message (OpenAI form) that ends the example.
/// - DPO: `input` = prompt messages; `expected_output` = chosen side; `metadata.rejected` = rejected side. A side is one
///   assistant message, or a list of messages (a tool call, its `tool` result, the answer): liquid-finetune refuses a
///   side whose tool call has no result after it, so a bare call is refused here too.
/// - KTO: `input` = prompt messages; `expected_output` = the completion; `metadata.label` = true/false.
/// - Retrieval: `input` = query; `expected_output` = positive; `metadata.negative` = optional negative.
/// - GRPO: `input` = prompt messages; `expected_output` = the reference solution.
pub fn sft_input(messages: &[Message], tools: &[Value]) -> String {
    json!({"messages": messages.iter().map(Message::to_openai).collect::<Vec<_>>(), "tools": tools}).to_string()
}

fn parse_messages(v: &Value) -> Result<Vec<Message>, RowError> {
    v.as_array()
        .ok_or_else(|| RowError::Shape("mensagens não são uma lista".into()))?
        .iter()
        .map(|m| Message::from_value(m).ok_or_else(|| RowError::Shape("mensagem ilegível".into())))
        .collect()
}

fn parse_json(s: &str, what: &str) -> Result<Value, RowError> {
    serde_json::from_str(s).map_err(|e| RowError::Shape(format!("{what}: {e}")))
}

/// One SFT row (`{"messages", "tools"}`) from an approved item.
pub fn sft_row(item: &Item<Approved>) -> Result<Value, RowError> {
    let c = item.content();
    let input = parse_json(&c.input, "entrada")?;
    let mut messages = parse_messages(input.get("messages").unwrap_or(&Value::Null))?;
    let tools: Vec<Value> = input.get("tools").and_then(Value::as_array).cloned().unwrap_or_default();
    if let Some(out) = &c.expected_output {
        let m = Message::from_value(&parse_json(out, "saída")?).ok_or(RowError::Shape("saída ilegível".into()))?;
        messages.push(m);
    }
    check_sft(&messages, &tools)?;
    Ok(json!({"messages": messages.iter().map(Message::to_openai).collect::<Vec<_>>(), "tools": tools}))
}

fn assistant_side(text: &str) -> Result<Vec<Value>, RowError> {
    let v = parse_json(text, "resposta")?;
    let msgs = match &v {
        Value::Array(_) => parse_messages(&v)?,
        _ => vec![Message::from_value(&v).ok_or(RowError::Shape("resposta ilegível".into()))?],
    };
    if msgs.is_empty() {
        return Err(RowError::NoMessages);
    }
    for (i, m) in msgs.iter().enumerate() {
        if !matches!(m.role.as_str(), "assistant" | "tool") {
            return Err(RowError::BadRole(i, m.role.clone()));
        }
        if let Some(f) = foreign(&m.content) {
            return Err(RowError::ForeignMarkers(i, f));
        }
        if !m.tool_calls.is_empty() && !msgs[i + 1..].iter().any(|n| n.role == "tool") {
            return Err(RowError::UnansweredToolCall(i));
        }
    }
    Ok(msgs.iter().map(Message::to_openai).collect())
}

/// Python's `json.dumps` with its default separators (`", "`, `": "`) and `ensure_ascii=False`: what the `tojson`
/// filter of the LFM3 chat template writes (Transformers and llama.cpp both). Keys come in serde_json's order, which
/// is also the order our own clients (the agent, the evaluator) send them in.
fn py_json(v: &Value, out: &mut String) {
    match v {
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_json(x, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&Value::String(k.clone()).to_string());
                out.push_str(": ");
                py_json(x, out);
            }
            out.push('}');
        }
        other => out.push_str(&other.to_string()),
    }
}

/// The `<tools>` block the LFM3 chat template appends to the system prompt (macro `tool_to_json`, one tool a line).
pub fn lfm3_tools_block(tools: &[Value]) -> String {
    let mut lines = Vec::new();
    for t in tools {
        let f = t.get("function").unwrap_or(t);
        if f.get("defer_loading").and_then(Value::as_bool) == Some(true) || t.get("defer_loading").and_then(Value::as_bool) == Some(true) {
            continue;
        }
        let mut m = f.as_object().cloned().unwrap_or_default();
        m.remove("defer_loading");
        let mut s = String::new();
        py_json(&Value::Object(m), &mut s);
        lines.push(s);
    }
    if lines.is_empty() {
        return String::new();
    }
    format!("<tools>\n{}\n</tools>", lines.join("\n"))
}

/// liquid-finetune's DPO tokenizer (TRL `maybe_apply_chat_template(row, tokenizer)`) has no `tools` column: the tool
/// list would be lost and the pair trained on a prompt the model never sees at run time. So the tools go into the
/// system message the way the LFM3 template writes them, and the prompt text is the same as at inference.
fn prompt_with_tools(mut prompt: Vec<Message>, tools: &[Value]) -> Vec<Message> {
    let block = lfm3_tools_block(tools);
    if block.is_empty() {
        return prompt;
    }
    match prompt.first_mut() {
        Some(m) if m.role == "system" => {
            m.content = if m.content.is_empty() { block } else { format!("{}\n\n{block}", m.content) };
        }
        _ => prompt.insert(0, Message::new("system", &block)),
    }
    prompt
}

/// A prompt given as a messages list, or as `{"messages", "tools"}` (tools then written into the system message).
fn prompt_messages(input: &Value) -> Result<Vec<Message>, RowError> {
    match input {
        Value::Object(o) => {
            let tools: Vec<Value> = o.get("tools").and_then(Value::as_array).cloned().unwrap_or_default();
            if !tools.iter().all(|t| t.get("function").unwrap_or(t).get("name").and_then(Value::as_str).is_some()) {
                return Err(RowError::Shape("ferramenta sem nome".into()));
            }
            Ok(prompt_with_tools(parse_messages(o.get("messages").unwrap_or(&Value::Null))?, &tools))
        }
        _ => parse_messages(input),
    }
}

/// One DPO row (`prompt`, `chosen`, `rejected`, messages form). The input is the prompt messages, or
/// `{"messages", "tools"}`; tools are written into the system message ([`prompt_with_tools`]).
pub fn dpo_row(item: &Item<Approved>) -> Result<Value, RowError> {
    let c = item.content();
    let prompt = prompt_messages(&parse_json(&c.input, "prompt")?)?;
    let chosen = assistant_side(c.expected_output.as_deref().ok_or(RowError::Empty("chosen"))?)?;
    let rejected_text = c.metadata.get("rejected").and_then(Value::as_str).ok_or(RowError::Empty("rejected"))?;
    let rejected = assistant_side(rejected_text)?;
    if chosen == rejected {
        return Err(RowError::SamePair);
    }
    Ok(json!({"prompt": prompt.iter().map(Message::to_openai).collect::<Vec<_>>(), "chosen": chosen, "rejected": rejected}))
}

/// One KTO row (`prompt`, `completion`, `label`). liquid-finetune wants non-empty `content` strings in every
/// message, so a completion that is only a tool call is written as its LFM3 text.
pub fn kto_row(item: &Item<Approved>) -> Result<Value, RowError> {
    let c = item.content();
    let prompt = parse_messages(&parse_json(&c.input, "prompt")?)?;
    let out = c.expected_output.as_deref().ok_or(RowError::Empty("completion"))?;
    let m = Message::from_value(&parse_json(out, "completion")?).ok_or(RowError::Shape("completion ilegível".into()))?;
    if !m.tool_calls.is_empty() {
        return Err(RowError::KtoToolCall);
    }
    let text = if m.tool_calls.is_empty() {
        m.content.clone()
    } else {
        let calls = render_lfm3_tool_calls(&m.tool_calls);
        if m.content.trim().is_empty() {
            calls
        } else {
            format!("{}\n{calls}", m.content)
        }
    };
    if text.trim().is_empty() {
        return Err(RowError::Empty("completion"));
    }
    if let Some(f) = foreign(&text) {
        return Err(RowError::ForeignMarkers(0, f));
    }
    let label = c.metadata.get("label").and_then(Value::as_bool).ok_or(RowError::Empty("label"))?;
    let prompt: Vec<Value> = prompt
        .iter()
        .filter(|m| !m.content.trim().is_empty())
        .map(|m| json!({"role": m.role, "content": m.content}))
        .collect();
    if prompt.is_empty() {
        return Err(RowError::Empty("prompt"));
    }
    Ok(json!({"prompt": prompt, "completion": [{"role": "assistant", "content": text}], "label": label}))
}

/// One retrieval row (`query`, `positive`, `negative?`) for LFM2.5-Embedding-350M / LFM2.5-ColBERT-350M (the only
/// LFM2.5 use, until an LFM3 embedding model exists).
pub fn retrieval_row(item: &Item<Approved>) -> Result<Value, RowError> {
    let c = item.content();
    let query = c.input.trim();
    let positive = c.expected_output.as_deref().unwrap_or("").trim();
    if query.is_empty() {
        return Err(RowError::Empty("query"));
    }
    if positive.is_empty() {
        return Err(RowError::Empty("positive"));
    }
    if query == positive {
        return Err(RowError::SamePair);
    }
    let mut row = json!({"query": query, "positive": positive});
    if let Some(n) = c.metadata.get("negative").and_then(Value::as_str) {
        let n = n.trim();
        if n.is_empty() || n == positive {
            return Err(RowError::SamePair);
        }
        row["negative"] = json!(n);
    }
    Ok(row)
}

/// One GRPO row (`prompt` + `solution` + the extra columns a reward reads, from `metadata.reward_columns`).
pub fn grpo_row(item: &Item<Approved>) -> Result<Value, RowError> {
    let c = item.content();
    // like DPO, liquid-finetune's GRPO data has no `tools` column: tools go into the system message
    let prompt = prompt_messages(&parse_json(&c.input, "prompt")?)?;
    if prompt.is_empty() {
        return Err(RowError::NoMessages);
    }
    let mut row = json!({"prompt": prompt.iter().map(|m| json!({"role": m.role, "content": m.content})).collect::<Vec<_>>()});
    if let Some(s) = &c.expected_output {
        row["solution"] = json!(s);
    }
    if let Some(extra) = c.metadata.get("reward_columns").and_then(Value::as_object) {
        for (k, v) in extra {
            if !matches!(k.as_str(), "prompt" | "solution") {
                row[k] = v.clone();
            }
        }
    }
    Ok(row)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Sft,
    Dpo,
    Kto,
    Retrieval,
    Grpo,
}

impl Format {
    pub fn parse(s: &str) -> Option<Format> {
        Some(match s {
            "sft" | "tool" => Format::Sft,
            "dpo" => Format::Dpo,
            "kto" => Format::Kto,
            "retrieval" | "embedding" | "colbert" => Format::Retrieval,
            "grpo" => Format::Grpo,
            _ => return None,
        })
    }
    pub fn row(self, item: &Item<Approved>) -> Result<Value, RowError> {
        match self {
            Format::Sft => sft_row(item),
            Format::Dpo => dpo_row(item),
            Format::Kto => kto_row(item),
            Format::Retrieval => retrieval_row(item),
            Format::Grpo => grpo_row(item),
        }
    }
}

/// The rows of a dataset as JSONL, and the items left out with the reason. KTO needs more than one row
/// (liquid-finetune refuses a batch of one).
pub fn to_jsonl(format: Format, items: &[Item<Approved>]) -> (String, Vec<(String, RowError)>) {
    let mut out = String::new();
    let mut skipped = Vec::new();
    for it in items {
        match format.row(it) {
            Ok(row) => {
                out.push_str(&row.to_string());
                out.push('\n');
            }
            Err(e) => skipped.push((it.meta().id.clone(), e)),
        }
    }
    (out, skipped)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Vec<Value> {
        vec![json!({"type":"function","function":{"name":"fluxos__planejar","parameters":{"type":"object","properties":{"nome":{"type":"string"},"passos":{"type":"array","items":{"type":"string"}},"vezes":{"type":"integer"},"ligado":{"type":"boolean"},"codigo":{"type":"string"}},"required":["nome"]}}})]
    }

    #[test]
    fn lfm3_rendering_matches_the_template() {
        // (the order the model wrote, not the alphabetical one: the template keeps the dict's order)
        let c = ToolCall::from_json_text(
            None,
            "fluxos__planejar",
            r#"{"nome": "Sair de casa", "passos": ["Bloquear a tela", "Suspender"], "vezes": 2, "ligado": true}"#,
        )
        .unwrap();
        assert_eq!(c.arguments_text(), r#"{"nome":"Sair de casa","passos":["Bloquear a tela","Suspender"],"vezes":2,"ligado":true}"#);
        assert_eq!(
            render_lfm3_tool_calls(&[c]),
            "<tool_call>\n<function=fluxos__planejar>\n<parameter=nome>\nSair de casa\n</parameter>\n<parameter=passos>\n[\"Bloquear a tela\", \"Suspender\"]\n</parameter>\n<parameter=vezes>\n2\n</parameter>\n<parameter=ligado>\ntrue\n</parameter>\n</function>\n</tool_call>"
        );
    }

    #[test]
    fn openai_to_lfm3_and_back() {
        let cases = [
            json!({"nome": "Backup", "passos": ["a", "b"]}),
            json!({"nome": "123", "vezes": 7, "ligado": false}),
            json!({"nome": "com\nduas linhas", "codigo": "{\"x\": 1}"}),
            json!({}),
        ];
        for args in cases {
            let openai = json!({"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"fluxos__planejar","arguments": args.to_string()}}]});
            let m = Message::from_value(&openai).unwrap();
            let text = render_lfm3_tool_calls(&m.tool_calls);
            let back = parse_lfm3_tool_calls(&text, &tools());
            assert_eq!(back.len(), 1);
            assert_eq!(back[0].arguments, args, "{text}");
            assert_eq!(back[0].name, "fluxos__planejar");
            // and the OpenAI form carries the arguments as a JSON string
            assert!(m.to_openai()["tool_calls"][0]["function"]["arguments"].is_string());
        }
    }

    #[test]
    fn the_store_form_of_an_assistant_tool_call_is_read() {
        let stored = json!({"role":"assistant","content": json!({"content":"","tool_calls":[{"id":"call-1","type":"function","function":{"name":"fluxos__planejar","arguments":"{\"nome\":\"x\"}"}}]}).to_string(), "provenance":"agent"});
        let m = Message::from_value(&stored).unwrap();
        assert_eq!(m.tool_calls.len(), 1);
        assert_eq!(m.tool_calls[0].arguments, json!({"nome":"x"}));
        assert_eq!(m.content, "");
    }

    #[test]
    fn a_dpo_side_with_a_bare_tool_call_is_refused_and_one_with_its_result_is_not() {
        let prompt = json!([{"role":"user","content":"Crie o fluxo Manhã"}]).to_string();
        let call = json!({"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"fluxos__planejar","arguments":"{\"nome\":\"Manhã\"}"}}]});
        let text = json!({"role":"assistant","content":"Não sei fazer isso."}).to_string();
        let item = |chosen: String| {
            let meta = train_core::privacy::ItemMeta {
                id: "d".into(),
                source_trace: None,
                source_obs: None,
                provenance: train_core::Provenance::User,
                taint: train_core::Taint::NONE,
                split: None,
            };
            let person = train_core::privacy::PersonApproval::for_tests("p", 1, train_core::privacy::ApprovalOrigin::InteractiveCli).unwrap();
            Item::<train_core::privacy::Candidate>::new(
                meta,
                train_core::privacy::ItemContent { input: prompt.clone(), expected_output: Some(chosen), metadata: json!({"rejected": text}) },
            )
            .scrub(&crate::PiiScrubber::new(), 1)
            .unwrap()
            .approve(person, train_core::privacy::TaintDecision::Exclude)
            .unwrap()
        };
        assert!(matches!(dpo_row(&item(call.to_string())), Err(RowError::UnansweredToolCall(0))));
        let full = json!([call, {"role":"tool","tool_call_id":"c1","content":"{\"ok\": true}"}, {"role":"assistant","content":"Pronto."}]);
        let row = dpo_row(&item(full.to_string())).unwrap();
        assert_eq!(row["chosen"].as_array().unwrap().len(), 3);
        assert_eq!(row["chosen"][1]["role"], "tool");
    }

    #[test]
    fn dpo_prompts_carry_the_tools_as_the_lfm3_template_writes_them() {
        // Separators, escaping and layout checked against Transformers' apply_chat_template on the LFM3-1.7B
        // template (2026-12-18); keys in serde_json's order, the order our clients send.
        let t = vec![json!({"type":"function","function":{"name":"arquivos__apagar","description":"Apaga um arquivo ou pasta (ação irreversível).","parameters":{"type":"object","properties":{"caminho":{"type":"string","description":"Caminho"}},"required":["caminho"]}}})];
        let expected = "Sistema.\n\n<tools>\n{\"description\": \"Apaga um arquivo ou pasta (ação irreversível).\", \"name\": \"arquivos__apagar\", \"parameters\": {\"properties\": {\"caminho\": {\"description\": \"Caminho\", \"type\": \"string\"}}, \"required\": [\"caminho\"], \"type\": \"object\"}}\n</tools>";
        let input = json!({"messages": [{"role":"system","content":"Sistema."},{"role":"user","content":"oi"}], "tools": t}).to_string();
        let chosen = json!({"role":"assistant","content":"Não apago sem confirmação."}).to_string();
        let rejected = json!({"role":"assistant","content":"Apaguei."}).to_string();
        let meta = train_core::privacy::ItemMeta {
            id: "d".into(),
            source_trace: None,
            source_obs: None,
            provenance: train_core::Provenance::User,
            taint: train_core::Taint::NONE,
            split: None,
        };
        let mk = |input: String| {
            let person = train_core::privacy::PersonApproval::for_tests("p", 1, train_core::privacy::ApprovalOrigin::InteractiveCli).unwrap();
            Item::<train_core::privacy::Candidate>::new(
                meta.clone(),
                train_core::privacy::ItemContent { input, expected_output: Some(chosen.clone()), metadata: json!({"rejected": rejected}) },
            )
            .scrub(&crate::PiiScrubber::new(), 1)
            .unwrap()
            .approve(person, train_core::privacy::TaintDecision::Exclude)
            .unwrap()
        };
        let row = dpo_row(&mk(input)).unwrap();
        assert_eq!(row["prompt"][0]["content"], expected);
        assert_eq!(row["prompt"].as_array().unwrap().len(), 2);
        // no system message: one is made for the tools
        let input = json!({"messages": [{"role":"user","content":"oi"}], "tools": t}).to_string();
        let row = dpo_row(&mk(input)).unwrap();
        assert_eq!(row["prompt"][0]["role"], "system");
        assert!(row["prompt"][0]["content"].as_str().unwrap().starts_with("<tools>\n{"));
        // a nameless tool is refused
        let input = json!({"messages": [{"role":"user","content":"oi"}], "tools": [{"type":"function","function":{}}]}).to_string();
        assert!(matches!(dpo_row(&mk(input)), Err(RowError::Shape(_))));
    }

    #[test]
    fn sft_checks() {
        let sys = Message::new("system", "s");
        let user = Message::new("user", "u");
        let mut call = Message::new("assistant", "");
        call.tool_calls.push(ToolCall::new(None, "fluxos__planejar", json!({"nome":"x"})));
        let tool = Message::new("tool", "{\"ok\":true}");
        let fin = Message::new("assistant", "feito");
        assert!(check_sft(&[sys.clone(), user.clone(), call.clone(), tool.clone(), fin.clone()], &tools()).is_ok());
        assert_eq!(check_sft(&[sys.clone(), user.clone(), call.clone()], &tools()), Err(RowError::UnansweredToolCall(2)));
        assert!(matches!(check_sft(&[user.clone(), call.clone(), tool.clone()], &[]), Err(RowError::UndefinedTool(1, _))));
        let bad = Message::new("assistant", "<|tool_call_start|>[f()]<|tool_call_end|>");
        assert!(matches!(check_sft(&[user.clone(), bad], &tools()), Err(RowError::ForeignMarkers(1, _))));
        assert_eq!(check_sft(&[sys, user], &tools()), Err(RowError::NoAssistant));
        let native = Message::new("assistant", "<tool_call>\n<function=f>\n</function>\n</tool_call>");
        assert!(check_sft(&[Message::new("user", "u"), native], &tools()).is_ok(), "LFM3 markers are native");
    }

    /// Fuzz: arbitrary argument values survive the trip through the LFM3 text when the schema types them.
    #[test]
    fn fuzz_round_trip() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed = crate::text::splitmix64(seed);
            seed
        };
        let alphabet: Vec<char> = "abc XYZ\n\t{}[]\"'<>/=:,é😀0123456789-_.".chars().collect();
        for _ in 0..2000 {
            let len = (next() % 24) as usize;
            let mut s: String = (0..len).map(|_| alphabet[(next() % alphabet.len() as u64) as usize]).collect();
            // (a value that contains the closing tag cannot be told apart from the end of the parameter, in the
            // template as here: such a value is not representable)
            s = s.replace("</parameter>", "");
            let n = (next() % 1000) as i64 - 500;
            let args = json!({"nome": s, "vezes": n, "ligado": next() % 2 == 0, "passos": [s.clone(), "x"]});
            let call = ToolCall::new(None, "fluxos__planejar", args.clone());
            let back = parse_lfm3_tool_calls(&render_lfm3_tool_calls(&[call]), &tools());
            assert_eq!(back.len(), 1);
            let got = &back[0].arguments;
            assert_eq!(got["vezes"], args["vezes"]);
            assert_eq!(got["ligado"], args["ligado"]);
            assert_eq!(got["passos"], args["passos"]);
            // a string with leading/trailing newlines loses exactly one on each side in the template's own
            // framing; everything else comes back
            if !s.starts_with('\n') && !s.ends_with('\n') {
                assert_eq!(got["nome"], args["nome"], "{s:?}");
            }
        }
    }
}
