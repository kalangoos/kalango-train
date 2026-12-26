//! Distillation: a frontier model (the teacher) answers synthetic prompts, and each answer becomes an SFT candidate
//! that goes through the same path as everything else: scrub, review queue, a person's approval.
//!
//! - Only synthetic prompts leave the machine: the prompts come from a pinned repository file
//!   ([`crate::frontier::load_cloud_suite`]) and every request passes `guard_outbound`, as for the judge.
//! - A prompt that is also in an evaluation suite is dropped: teaching the answers of the test would contaminate it.
//! - The teacher's answer is not the person's own content: the item is marked external (`External(Unknown)`), so it
//!   never goes in a batch approval and the person must include it explicitly, one by one.
//! - A tool call needs its result in an SFT row (liquid-finetune refuses it otherwise). The tool never ran, so the
//!   result is a fixed synthetic `{"ok": true}`, said so in the item's metadata.
//! - No key: nothing runs, and the outcome says so loudly. Never an empty success.

use serde_json::json;
use train_core::privacy::{Candidate, Item, ItemContent, ItemMeta};
use train_core::provenance::{ExternalKind, Provenance, Taint};
use train_curate::convert::{Message, sft_input};

use crate::frontier::{FrontierError, Keys, SyntheticCase};
use crate::suite::Case;

#[derive(Debug)]
pub enum DistillOutcome {
    Skipped { reason: String },
    Done { provider: String, model_id: String, items: Vec<Item<Candidate>>, dropped_as_eval: Vec<String>, failures: Vec<(String, String)> },
}

fn user_texts(c: &Case) -> Vec<String> {
    c.messages.iter().filter(|m| m["role"] == "user").filter_map(|m| m["content"].as_str().map(|s| s.trim().to_lowercase())).collect()
}

/// The SFT candidate for one teacher answer (see the module notes).
pub fn candidate_from_teacher(case: &Case, answer: &Message, provider: &str, model_id: &str) -> Item<Candidate> {
    let mut msgs: Vec<Message> = case.messages.iter().filter_map(Message::from_value).collect();
    let synthetic_result = !answer.tool_calls.is_empty();
    let (input, expected) = if synthetic_result {
        msgs.push(answer.clone());
        for c in &answer.tool_calls {
            let mut t = Message::new("tool", r#"{"ok": true}"#);
            t.tool_call_id = c.id.clone();
            msgs.push(t);
        }
        (sft_input(&msgs, &case.tools), None)
    } else {
        (sft_input(&msgs, &case.tools), Some(answer.to_openai().to_string()))
    };
    let meta = ItemMeta {
        // one id per answer (teacher model + content): a new answer never takes the place of a reviewed one
        id: format!(
            "destilado-{}-{}",
            case.id,
            &train_curate::text::sha256_hex(format!("{provider}\n{model_id}\n{}\n{}", input, expected.as_deref().unwrap_or("")).as_bytes())[..16]
        ),
        source_trace: None,
        source_obs: None,
        provenance: Provenance::External(ExternalKind::Unknown),
        taint: Taint::NONE,
        split: None,
    };
    let metadata = json!({
        "kind": "sft",
        "teacher": {"provider": provider, "model_id": model_id},
        "prompt_case": case.id,
        "tool_result": if synthetic_result { "sintético: a ferramenta não rodou" } else { "nenhum" },
    });
    Item::new(meta, ItemContent { input, expected_output: expected, metadata })
}

/// Asks the first provider with a key to answer each prompt.
pub fn distill(keys: Result<Keys, FrontierError>, prompts: &[SyntheticCase], eval_suites: &[Case]) -> DistillOutcome {
    let keys = match keys {
        Ok(k) => k,
        Err(e) => return DistillOutcome::Skipped { reason: format!("PULADO: {e}") },
    };
    let Some(p) = keys.available().first().copied() else {
        let reason = "PULADO (SEM CHAVE): nenhuma chave em ~/.config/kalango/fronteira.env; a destilação NÃO rodou".to_string();
        eprintln!("{reason}");
        return DistillOutcome::Skipped { reason };
    };
    let client = match keys.client(p) {
        Ok(c) => c,
        Err(e) => return DistillOutcome::Skipped { reason: e.to_string() },
    };
    let eval: std::collections::BTreeSet<String> = eval_suites.iter().flat_map(user_texts).collect();
    let (mut items, mut dropped, mut failures, mut model_id) = (Vec::new(), Vec::new(), Vec::new(), String::new());
    for sc in prompts {
        let case = sc.case();
        if user_texts(case).iter().any(|u| eval.contains(u)) {
            dropped.push(case.id.clone());
            continue;
        }
        match client.teach(sc) {
            Ok((msg, m)) => {
                items.push(candidate_from_teacher(case, &msg, p.name(), &m));
                model_id = m;
            }
            Err(e) => failures.push((case.id.clone(), e.to_string())),
        }
    }
    DistillOutcome::Done { provider: p.name().to_string(), model_id, items, dropped_as_eval: dropped, failures }
}

/// Reads a prompts file (the suite format; `expect` and `rubric` may be empty). Only a pinned repository file.
pub fn load_prompts(path: &std::path::Path) -> Result<Vec<SyntheticCase>, FrontierError> {
    crate::frontier::load_cloud_suite(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use train_core::privacy::{ApprovalOrigin, PersonApproval, TaintDecision};
    use train_curate::convert::{ToolCall, sft_row};

    fn case(id: &str, user: &str) -> Case {
        Case {
            id: id.into(),
            category: "exact_args".into(),
            synthetic: true,
            messages: vec![json!({"role":"system","content":"Você é o assistente."}), json!({"role":"user","content": user})],
            tools: vec![json!({"type":"function","function":{"name":"apps__abrir","parameters":{"type":"object","properties":{"nome":{"type":"string"}},"required":["nome"]}}})],
            expect: Value::Null,
            rubric: String::new(),
        }
    }

    fn approve(item: Item<Candidate>) -> Item<train_core::privacy::Approved> {
        let who = PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::InteractiveCli).unwrap();
        item.scrub(&train_curate::PiiScrubber::new(), 1).unwrap().approve(who, TaintDecision::IncludeExplicitly).unwrap()
    }

    #[test]
    fn a_teacher_tool_call_becomes_an_sft_row_with_a_synthetic_result_and_is_external() {
        let c = case("p1", "Abre a Calculadora.");
        let mut m = Message::new("assistant", "");
        m.tool_calls.push(ToolCall::new(None, "apps__abrir", json!({"nome": "Calculadora"})));
        let item = candidate_from_teacher(&c, &m, "anthropic", "claude-x");
        assert!(item.meta().is_tainted(), "teacher output is not the person's own content");
        let approved = approve(item);
        assert_eq!(approved.content().metadata["teacher"]["model_id"], "claude-x");
        let row = sft_row(&approved).unwrap();
        let msgs = row["messages"].as_array().unwrap();
        assert_eq!(msgs.last().unwrap()["role"], "tool");
        assert_eq!(msgs[msgs.len() - 2]["tool_calls"][0]["function"]["name"], "apps__abrir");
    }

    #[test]
    fn a_teacher_text_answer_is_the_expected_output() {
        let c = case("p2", "Bom dia!");
        let item = candidate_from_teacher(&c, &Message::new("assistant", "Bom dia! Em que posso ajudar?"), "openai", "gpt-x");
        let row = sft_row(&approve(item)).unwrap();
        assert_eq!(row["messages"].as_array().unwrap().last().unwrap()["content"], "Bom dia! Em que posso ajudar?");
    }

    #[test]
    fn without_keys_distillation_is_skipped_loudly_and_never_empty_success() {
        match distill(Ok(Keys::default()), &load_prompts(&crate::suites_dir().join("destilacao-1.jsonl")).unwrap(), &[]) {
            DistillOutcome::Skipped { reason } => assert!(reason.contains("PULADO (SEM CHAVE)")),
            other => panic!("{other:?}"),
        }
    }
}
