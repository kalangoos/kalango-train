//! Quality (PLANO §7, step 4): a 0–1 score from signals. It only **orders** the review queue; it never approves.

use crate::candidates::Signals;
use crate::convert::{check_sft, Message};
use serde_json::Value;
use train_core::privacy::ItemContent;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Quality {
    pub score: f64,
    /// What moved the score, for the queue's "why this order" line.
    pub reasons: Vec<String>,
}

fn parse_sft(c: &ItemContent) -> Option<(Vec<Message>, Vec<Value>)> {
    let input: Value = serde_json::from_str(&c.input).ok()?;
    let mut msgs: Vec<Message> = input.get("messages")?.as_array()?.iter().filter_map(Message::from_value).collect();
    let tools = input.get("tools").and_then(Value::as_array).cloned().unwrap_or_default();
    if let Some(o) = &c.expected_output {
        msgs.push(Message::from_value(&serde_json::from_str(o).ok()?)?);
    }
    Some((msgs, tools))
}

/// Arguments that follow the declared schema: required keys present, no unknown keys, types match.
pub fn args_follow_schema(args: &Value, schema: &Value) -> bool {
    let Some(o) = args.as_object() else { return false };
    let props = schema.get("properties").and_then(Value::as_object);
    if let Some(req) = schema.get("required").and_then(Value::as_array) {
        if req.iter().filter_map(Value::as_str).any(|k| !o.contains_key(k)) {
            return false;
        }
    }
    let Some(props) = props else { return true };
    o.iter().all(|(k, v)| match props.get(k) {
        None => false,
        Some(p) => match p.get("type").and_then(Value::as_str) {
            Some("string") => v.is_string(),
            Some("integer") => v.is_i64() || v.is_u64(),
            Some("number") => v.is_number(),
            Some("boolean") => v.is_boolean(),
            Some("array") => v.is_array(),
            Some("object") => v.is_object(),
            _ => true,
        },
    })
}

pub fn score(content: &ItemContent) -> Quality {
    let mut s: f64 = 0.5;
    let mut reasons = Vec::new();
    let md = &content.metadata;
    let signals: Signals = md
        .get("signals")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();
    let mut add = |d: f64, why: &str| {
        s += d;
        reasons.push(format!("{}{d:.2} {why}", if d >= 0.0 { "+" } else { "" }));
    };
    match signals.approval {
        Some(true) => add(0.2, "aprovado pela pessoa"),
        Some(false) => add(-0.4, "negado pela pessoa"),
        None => {}
    }
    match signals.thumbs {
        Some(true) => add(0.2, "polegar para cima"),
        Some(false) => add(-0.4, "polegar para baixo"),
        None => {}
    }
    if signals.undo {
        add(-0.5, "desfeito");
    }
    if md.get("kind").and_then(Value::as_str) == Some("sft") {
        match parse_sft(content) {
            Some((msgs, tools)) => {
                if check_sft(&msgs, &tools).is_ok() {
                    add(0.1, "formato LFM3 válido");
                } else {
                    add(-0.3, "formato inválido");
                }
                let calls: Vec<_> = msgs.iter().flat_map(|m| &m.tool_calls).collect();
                if !calls.is_empty() {
                    let ok = calls.iter().all(|c| {
                        tools
                            .iter()
                            .find(|t| t.get("function").unwrap_or(t).get("name").and_then(Value::as_str) == Some(&c.name))
                            .and_then(|t| t.get("function").unwrap_or(t).get("parameters"))
                            .is_some_and(|p| args_follow_schema(&c.arguments, p))
                    });
                    if ok {
                        add(0.1, "argumentos seguem o esquema");
                    } else {
                        add(-0.2, "argumentos fora do esquema");
                    }
                }
                let answer_len = msgs.last().map(|m| m.content.chars().count()).unwrap_or(0);
                if answer_len > 4000 {
                    add(-0.1, "resposta longa demais");
                }
            }
            None => add(-0.3, "formato ilegível"),
        }
        if md.get("tools_inferred").and_then(Value::as_array).is_some_and(|a| !a.is_empty()) {
            add(-0.1, "definição de ferramenta deduzida");
        }
    }
    Quality {
        score: s.clamp(0.0, 1.0),
        reasons,
    }
}
