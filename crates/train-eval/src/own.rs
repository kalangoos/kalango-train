//! The person's own frozen evaluation as cases of a suite: the sealed items of a dataset, each with the answer she
//! approved. What can be scored without a judge is the decision about tools: the item whose answer calls a tool
//! becomes an exact-argument case, the one that had tools at hand and answered in words becomes a "no call" case. An
//! item with neither (free text, no tools) is left out and counted, never guessed.
//!
//! These cases are hers: never synthetic, so nothing here can reach a cloud judge.

use serde_json::{Value, json};
use train_curate::convert::Message;

use crate::suite::Case;

/// The cases of a sealed set, and how many items have nothing that can be scored here.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OwnSet {
    pub cases: Vec<Case>,
    pub skipped: usize,
}

/// The cases of `(item id, input, expected answer)`, in order.
pub fn cases<'a>(items: impl IntoIterator<Item = (&'a str, &'a str, Option<&'a str>)>) -> OwnSet {
    let mut out = OwnSet::default();
    for (id, input, expected) in items {
        match expected.and_then(|e| case_of(id, input, e)) {
            Some(c) => out.cases.push(c),
            None => out.skipped += 1,
        }
    }
    out
}

/// One item as a case; `None` when its answer cannot be scored by tool calls (or it cannot be read).
pub fn case_of(id: &str, input: &str, expected: &str) -> Option<Case> {
    let input: Value = serde_json::from_str(input).ok()?;
    // an SFT item holds {"messages", "tools"}; the other kinds hold the messages alone, with no tools to choose from
    let messages = input.get("messages").unwrap_or(&input).as_array().filter(|m| !m.is_empty())?.clone();
    let tools: Vec<Value> = input.get("tools").and_then(Value::as_array).cloned().unwrap_or_default();
    let expected: Value = serde_json::from_str(expected).ok()?;
    let first = match &expected {
        Value::Array(a) => a.first()?,
        one => one,
    };
    let answer = Message::from_value(first).filter(|m| m.role == "assistant")?;
    let defined = |name: &str| tools.iter().any(|t| t.get("function").unwrap_or(t).get("name").and_then(Value::as_str) == Some(name));
    let (category, expect) = match answer.tool_calls.first() {
        // a call to a tool the item does not offer could never be answered right
        Some(c) if defined(&c.name) => ("exact_args", json!({"tool": c.name, "arguments": c.arguments})),
        None if !tools.is_empty() && !answer.content.trim().is_empty() => ("no_call", json!({"no_call": true})),
        _ => return None,
    };
    Some(Case { id: format!("#{id}"), category: category.into(), synthetic: false, messages, tools, expect, rubric: String::new() })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(tools: bool) -> String {
        let tools = if tools { json!([{"type": "function", "function": {"name": "abrir_arquivo", "parameters": {"type": "object"}}}]) } else { json!([]) };
        json!({"messages": [{"role": "user", "content": "abre as notas inventadas"}], "tools": tools}).to_string()
    }
    fn call(name: &str) -> String {
        json!({"role": "assistant", "content": null, "tool_calls": [{"id": "1", "type": "function", "function": {"name": name, "arguments": "{\"nome\": \"notas\"}"}}]}).to_string()
    }

    #[test]
    fn a_sealed_item_becomes_the_case_its_answer_can_score() {
        let c = case_of("112", &input(true), &call("abrir_arquivo")).unwrap();
        assert_eq!((c.id.as_str(), c.category.as_str(), c.synthetic), ("#112", "exact_args", false));
        assert_eq!(c.expect, json!({"tool": "abrir_arquivo", "arguments": {"nome": "notas"}}));
        assert_eq!((c.messages.len(), c.tools.len()), (1, 1));
        let words = json!({"role": "assistant", "content": "São 10 horas."}).to_string();
        assert_eq!(case_of("113", &input(true), &words).unwrap().category, "no_call");
    }

    #[test]
    fn what_cannot_be_scored_is_left_out_and_counted() {
        let words = json!({"role": "assistant", "content": "Um texto livre."}).to_string();
        let (with, without, right, wrong) = (input(true), input(false), call("abrir_arquivo"), call("outra"));
        let set = cases([
            ("1", with.as_str(), Some(right.as_str())),
            // no tools to choose from, a tool the item does not offer, no answer, unreadable
            ("2", without.as_str(), Some(words.as_str())),
            ("3", with.as_str(), Some(wrong.as_str())),
            ("4", with.as_str(), None),
            ("5", "não é JSON", Some(right.as_str())),
        ]);
        assert_eq!((set.cases.len(), set.skipped), (1, 4));
    }
}
