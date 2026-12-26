//! Candidates from traces (PLANO §7, step 1): rules over traces, observations and scores, respecting provenance.
//!
//! - **SFT (approved tool calls)**: a turn that ended well — no error, no "undo", no denied tool — becomes one
//!   conversation: the input of the turn's last model call (system prompt, the person's request, the earlier tool
//!   calls and their results) and the answer it gave.
//! - **KTO (approvals and refusals)**: each tool call the person approved (`label: true`) or denied (`false`), with
//!   the conversation up to it as the prompt.
//!
//! A candidate is never written to the store raw: the pipeline scrubs it in memory first (see [`crate::pipeline`]).

use crate::convert::{sft_input, Message, ToolCall};
use serde_json::{json, Value};
use train_core::privacy::{Candidate, Item, ItemContent, ItemMeta};
use train_core::{Approval, Level, ObsKind, Observation, Score, ScoreSource, ScoreValue, Taint};
use train_store::rules::{CollectionRules, Excluded, Verdict};
use train_store::TraceDetail;

/// The person's signals on a trace. Any source can make curation stricter, only the receiver's own (`SIGNAL`) can make it
/// looser: an approval in a file proves nothing, a "no" in a file is respected.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Signals {
    pub approval: Option<bool>,
    pub undo: bool,
    pub thumbs: Option<bool>,
    pub edited: bool,
}

/// The answer a score gives; `None` when it is in words nobody here knows.
fn answer(sc: &Score) -> Option<bool> {
    match &sc.value {
        ScoreValue::Bool(b) => Some(*b),
        ScoreValue::Num(n) => Some(*n > 0.0),
        ScoreValue::Cat(t) => match t.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Some(true),
            "false" | "0" | "no" => Some(false),
            _ => None,
        },
    }
}

/// `Some(false)` when any of the scores called `name` is not a clear yes, whoever wrote it; `Some(true)` only with a yes of
/// the receiver's own.
fn decision<'a>(scores: impl Iterator<Item = &'a Score>, name: &str) -> Option<bool> {
    let mut said = None;
    for sc in scores.filter(|s| s.name == name) {
        if answer(sc) != Some(true) {
            return Some(false);
        }
        if sc.source == ScoreSource::Signal {
            said = Some(true);
        }
    }
    said
}

impl Signals {
    pub fn of(detail: &TraceDetail) -> Signals {
        // what takes a turn out counts from every source, also when the value cannot be read
        let any = |name: &str| detail.scores.iter().any(|s| s.name == name && answer(s) != Some(false));
        Signals {
            approval: decision(detail.scores.iter(), "approval"),
            undo: any("undo"),
            thumbs: decision(detail.scores.iter(), "thumbs"),
            edited: any("edited"),
        }
    }
}

/// What the person decided on a tool call. The span alone can deny; to approve, the receiver must have seen it too.
fn tool_decision(detail: &TraceDetail, t: &Observation) -> Option<bool> {
    if t.approval == Some(Approval::Denied) {
        return Some(false);
    }
    let said = decision(detail.scores.iter().filter(|s| s.observation_id == Some(t.id)), "tool_approval");
    match said {
        Some(true) if t.approval != Some(Approval::Approved) => None,
        _ => said,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Skip {
    Rule(Excluded),
    Error,
    Undone,
    DeniedTool,
    NoContent,
    Incomplete,
}

#[derive(Default)]
pub struct Extracted {
    pub sft: Vec<Item<Candidate>>,
    pub kto: Vec<Item<Candidate>>,
    pub skipped: Vec<Skip>,
}

/// Messages of a model call's input as the store keeps them (a JSON list of messages or of strings holding them).
pub fn input_messages(o: &Observation) -> Vec<Message> {
    let Some(text) = &o.input else { return Vec::new() };
    let Ok(v) = serde_json::from_str::<Value>(text) else { return Vec::new() };
    let mut out = Vec::new();
    for e in v.as_array().cloned().unwrap_or_default() {
        match &e {
            Value::String(s) => match serde_json::from_str::<Value>(s) {
                Ok(Value::Array(a)) => out.extend(a.iter().filter_map(Message::from_value)),
                Ok(inner) => out.extend(Message::from_value(&inner)),
                Err(_) => {}
            },
            other => out.extend(Message::from_value(other)),
        }
    }
    out
}

/// The assistant message a model call answered with (`gen_ai.choice` or `gen_ai.output.messages`).
pub fn output_message(o: &Observation) -> Option<Message> {
    let v: Value = serde_json::from_str(o.output.as_ref()?).ok()?;
    let first = v.as_array()?.first()?.clone();
    let msg = match first.get("message") {
        Some(m) => m.clone(),
        None => first,
    };
    let mut m = Message::from_value(&msg)?;
    if m.role.is_empty() {
        m.role = "assistant".into();
    }
    Some(m)
}

/// Minimal definitions for tools the catalog does not know: the argument names and their JSON types, so the
/// template still lists the tool. Items that needed this are marked (`tools_inferred`) and score lower.
fn inferred_tool(call: &ToolCall) -> Value {
    let props: serde_json::Map<String, Value> = call
        .arguments
        .as_object()
        .map(|o| {
            o.iter()
                .map(|(k, v)| {
                    let t = match v {
                        Value::String(_) => "string",
                        Value::Bool(_) => "boolean",
                        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
                        Value::Number(_) => "number",
                        Value::Array(_) => "array",
                        Value::Object(_) => "object",
                        Value::Null => "string",
                    };
                    (k.clone(), json!({"type": t}))
                })
                .collect()
        })
        .unwrap_or_default();
    json!({"type": "function", "function": {"name": call.name, "description": "", "parameters": {"type": "object", "properties": props}}})
}

fn tool_name_of(t: &Value) -> Option<&str> {
    t.get("function").unwrap_or(t).get("name")?.as_str()
}

/// The `tools` column for these messages: the catalog's definitions of the called tools (all of the catalog when it
/// is small), and inferred ones for the rest.
pub fn tools_for(messages: &[Message], catalog: &[Value]) -> (Vec<Value>, Vec<String>) {
    let mut tools: Vec<Value> = Vec::new();
    let mut inferred = Vec::new();
    for c in messages.iter().flat_map(|m| &m.tool_calls) {
        if tools.iter().any(|t| tool_name_of(t) == Some(c.name.as_str())) {
            continue;
        }
        match catalog.iter().find(|t| tool_name_of(t) == Some(c.name.as_str())) {
            Some(t) => tools.push(t.clone()),
            None => {
                inferred.push(c.name.clone());
                tools.push(inferred_tool(c));
            }
        }
    }
    (tools, inferred)
}

fn item_id(prefix: &str, detail: &TraceDetail, o: &Observation) -> String {
    format!("{prefix}-{}-{}", detail.trace.id.to_hex(), o.id.to_hex())
}

fn base_metadata(kind: &str, detail: &TraceDetail, signals: &Signals) -> serde_json::Map<String, Value> {
    let mut m = serde_json::Map::new();
    m.insert("kind".into(), json!(kind));
    if let Some(s) = &detail.trace.session_id {
        m.insert("session_id".into(), json!(s));
    }
    m.insert("trace_name".into(), json!(detail.trace.name));
    m.insert("signals".into(), serde_json::to_value(signals).unwrap_or(Value::Null));
    m
}

/// The candidates of one trace under the person's collection rules. `catalog` is the list of tool definitions
/// (OpenAI form) the agent offers.
pub fn extract(detail: &TraceDetail, rules: &CollectionRules, catalog: &[Value]) -> Extracted {
    let mut out = Extracted::default();
    let signals = Signals::of(detail);
    let taint = detail
        .observations
        .iter()
        .fold(detail.trace.taint, |t, o| t.union(o.taint));
    if let Verdict::Exclude(why) = rules.verdict(detail.trace.provenance, taint, signals.edited) {
        out.skipped.push(Skip::Rule(why));
        return out;
    }
    // without its root, still running, or cut in the middle: what the agent did is not all here
    if detail.row.incomplete || detail.row.state != train_store::RunState::Done {
        out.skipped.push(Skip::Incomplete);
        return out;
    }
    let mut gens: Vec<&Observation> = detail
        .observations
        .iter()
        .filter(|o| o.kind == ObsKind::Generation)
        .collect();
    gens.sort_by_key(|o| (o.start_ns, o.end_ns));
    let tools_by_call: Vec<&Observation> = detail
        .observations
        .iter()
        .filter(|o| o.kind == ObsKind::Tool)
        .collect();
    let meta = |id: String, o: &Observation, t: Taint| ItemMeta {
        id,
        source_trace: Some(detail.trace.id),
        source_obs: Some(o.id),
        provenance: detail.trace.provenance,
        taint: t,
        split: None,
    };

    // KTO: every tool call the person decided on
    if rules.candidates.approvals_and_refusals {
        for t in &tools_by_call {
            let Some(label) = tool_decision(detail, t) else { continue };
            // the model call that asked for it: the latest one that started before the tool
            let Some(g) = gens.iter().rev().find(|g| g.start_ns <= t.start_ns) else { continue };
            let Some(ans) = output_message(g) else { continue };
            if ans.tool_calls.is_empty() {
                continue;
            }
            let prompt = input_messages(g);
            if prompt.is_empty() {
                continue;
            }
            let mut md = base_metadata("kto", detail, &signals);
            md.insert("label".into(), json!(label));
            md.insert("tool".into(), json!(t.tool_name));
            let content = ItemContent {
                input: Value::Array(prompt.iter().map(Message::to_openai).collect()).to_string(),
                expected_output: Some(ans.to_openai().to_string()),
                metadata: Value::Object(md),
            };
            out.kto.push(Item::new(meta(item_id("kto", detail, t), t, taint), content));
        }
    }

    if !rules.candidates.approved_tool_calls {
        return out;
    }
    if detail.row.err_count > 0 || detail.observations.iter().any(|o| o.level == Level::Error) {
        out.skipped.push(Skip::Error);
        return out;
    }
    if signals.undo || signals.approval == Some(false) || signals.thumbs == Some(false) {
        out.skipped.push(Skip::Undone);
        return out;
    }
    let denied = detail.scores.iter().any(|s| s.name == "tool_approval" && answer(s) != Some(true));
    if denied || tools_by_call.iter().any(|t| t.approval == Some(Approval::Denied)) {
        out.skipped.push(Skip::DeniedTool);
        return out;
    }
    let Some(last) = gens.iter().rev().find(|g| g.input.is_some() && g.output.is_some()) else {
        out.skipped.push(Skip::NoContent);
        return out;
    };
    let messages = input_messages(last);
    let Some(answer) = output_message(last) else {
        out.skipped.push(Skip::NoContent);
        return out;
    };
    if messages.iter().all(|m| m.role != "user") || (answer.content.trim().is_empty() && answer.tool_calls.is_empty()) {
        out.skipped.push(Skip::NoContent);
        return out;
    }
    let mut all = messages.clone();
    all.push(answer.clone());
    let (tools, inferred) = tools_for(&all, catalog);
    let mut md = base_metadata("sft", detail, &signals);
    md.insert("tools_inferred".into(), json!(inferred));
    md.insert(
        "tool_calls".into(),
        json!(all.iter().map(|m| m.tool_calls.len()).sum::<usize>()),
    );
    let content = ItemContent {
        input: sft_input(&messages, &tools),
        expected_output: Some(answer.to_openai().to_string()),
        metadata: Value::Object(md),
    };
    out.sft.push(Item::new(meta(item_id("sft", detail, last), last, taint), content));
    out
}
