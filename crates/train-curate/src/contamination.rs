//! Contamination (PLANO §7, step 7): a training item that overlaps a frozen evaluation set leaves training and is
//! listed. Checks, strongest first: same session or same source trace, same normalized text, shared 13-gram ratio,
//! MinHash similarity. Run again before every training consent.
//!
//! Only what the person and the assistant said counts (the system prompt and the tool definitions are the same in
//! every conversation and would make everything look contaminated).

use crate::convert::{render_lfm3_tool_calls, Message};
use crate::text::{exact_key, ngram_hashes, MinHash};
use serde_json::Value;
use std::collections::HashMap;
use train_core::privacy::ItemRecord;

pub const NGRAM: usize = 13;
/// Fraction of an item's 13-grams found in the evaluation set from which it is contaminated.
pub const NGRAM_RATIO: f64 = 0.1;
pub const MINHASH_SIMILARITY: f64 = 0.8;

/// The comparable text of an item: the user and assistant turns (tool calls in their LFM3 text), or input and
/// expected output for the other kinds.
pub fn comparable_text(input: &str, expected: Option<&str>) -> String {
    fn push_msg(parts: &mut Vec<String>, m: &Message) {
        if m.role == "user" || m.role == "assistant" {
            if !m.content.trim().is_empty() {
                parts.push(m.content.clone());
            }
            if !m.tool_calls.is_empty() {
                parts.push(render_lfm3_tool_calls(&m.tool_calls));
            }
        }
    }
    let mut parts: Vec<String> = Vec::new();
    let parsed: Option<Value> = serde_json::from_str(input).ok();
    let msgs = parsed.as_ref().and_then(|v| match v {
        Value::Object(o) => o.get("messages").and_then(Value::as_array),
        Value::Array(a) => Some(a),
        _ => None,
    });
    match msgs {
        Some(list) => list.iter().filter_map(Message::from_value).for_each(|m| push_msg(&mut parts, &m)),
        None => parts.push(input.to_owned()),
    }
    if let Some(e) = expected {
        match serde_json::from_str::<Value>(e).ok().as_ref().and_then(Message::from_value) {
            Some(m) => push_msg(&mut parts, &m),
            None => parts.push(e.to_owned()),
        }
    }
    parts.join("\n")
}

pub fn record_text(r: &ItemRecord) -> String {
    comparable_text(&r.input, r.expected_output.as_deref())
}

fn origin_keys(r: &ItemRecord) -> Vec<String> {
    let mut k = Vec::new();
    if let Some(s) = r.metadata.get("session_id").and_then(Value::as_str) {
        k.push(format!("s:{s}"));
    }
    if let Some(t) = r.source_trace {
        k.push(format!("t:{}", t.to_hex()));
    }
    k
}

/// Where `r` came from, as hashes: enough to know the same conversation again, and nothing to read.
pub fn origin_hashes(r: &ItemRecord) -> Vec<String> {
    use sha2::{Digest, Sha256};
    origin_keys(r).iter().map(|k| Sha256::digest(k.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()).collect()
}

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub enum Reason {
    SameOrigin,
    SameText,
    NGrams(f64),
    Similar(f64),
}

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Hit {
    pub item: String,
    /// The frozen item it repeats; for shared 13-grams, the one it shares the most of them with.
    pub eval_item: Option<String>,
    pub reason: Reason,
    /// How many different 13-grams it shares with the frozen evaluation (shared 13-grams only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shared_grams: Option<usize>,
}

/// The frozen evaluation sets, indexed.
#[derive(Default)]
pub struct EvalIndex {
    origins: HashMap<String, String>,
    exact: HashMap<u64, String>,
    /// Each 13-gram with the frozen items (their index in `sigs`) that hold it.
    grams: HashMap<u64, Vec<u32>>,
    bands: HashMap<(usize, u64), Vec<usize>>,
    sigs: Vec<(String, MinHash)>,
}

impl EvalIndex {
    pub fn new(eval: &[ItemRecord]) -> EvalIndex {
        let mut ix = EvalIndex::default();
        for r in eval {
            ix.add(&r.id, &record_text(r), &origin_keys(r));
        }
        ix
    }

    /// Adds a public evaluation text (no origin).
    pub fn add_text(&mut self, id: &str, text: &str) {
        self.add(id, text, &[]);
    }

    fn add(&mut self, id: &str, text: &str, origins: &[String]) {
        for o in origins {
            self.origins.entry(o.clone()).or_insert_with(|| id.to_owned());
        }
        self.exact.entry(exact_key(text)).or_insert_with(|| id.to_owned());
        let idx = self.sigs.len();
        for g in ngram_hashes(text, NGRAM) {
            self.grams.entry(g).or_default().push(idx as u32);
        }
        let mh = MinHash::of(text);
        for (b, h) in mh.bands().into_iter().enumerate() {
            self.bands.entry((b, h)).or_default().push(idx);
        }
        self.sigs.push((id.to_owned(), mh));
    }

    pub fn is_empty(&self) -> bool {
        self.sigs.is_empty()
    }

    pub fn check(&self, r: &ItemRecord) -> Option<Hit> {
        let hit = |eval_item: Option<String>, reason| Some(Hit { item: r.id.clone(), eval_item, reason, shared_grams: None });
        for o in origin_keys(r) {
            if let Some(e) = self.origins.get(&o) {
                return hit(Some(e.clone()), Reason::SameOrigin);
            }
        }
        let text = record_text(r);
        if let Some(e) = self.exact.get(&exact_key(&text)) {
            return hit(Some(e.clone()), Reason::SameText);
        }
        let grams = ngram_hashes(&text, NGRAM);
        // (texts shorter than one 13-gram are covered by the exact and MinHash checks)
        if grams.len() > 1 {
            // the 13-grams are distinct: count them, and how many each frozen item holds
            let mut per_item: HashMap<u32, usize> = HashMap::new();
            let mut shared = 0;
            for owners in grams.iter().filter_map(|g| self.grams.get(g)) {
                shared += 1;
                for &o in owners {
                    *per_item.entry(o).or_default() += 1;
                }
            }
            let ratio = shared as f64 / grams.len() as f64;
            if ratio >= NGRAM_RATIO {
                // the frozen item holding the most of them (the first indexed on a tie)
                let best = per_item.into_iter().max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0))).map(|(i, _)| self.sigs[i as usize].0.clone());
                return Some(Hit { item: r.id.clone(), eval_item: best, reason: Reason::NGrams(ratio), shared_grams: Some(shared) });
            }
        }
        let mh = MinHash::of(&text);
        let mut best: Option<(f64, usize)> = None;
        for (b, h) in mh.bands().into_iter().enumerate() {
            for &j in self.bands.get(&(b, h)).map(Vec::as_slice).unwrap_or(&[]) {
                let s = mh.similarity(&self.sigs[j].1);
                if s >= MINHASH_SIMILARITY && best.is_none_or(|(x, _)| s > x) {
                    best = Some((s, j));
                }
            }
        }
        best.and_then(|(s, j)| hit(Some(self.sigs[j].0.clone()), Reason::Similar(s)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use train_core::privacy::ItemStatus;
    use train_core::{Provenance, Taint};

    fn rec(id: &str, session: &str, user: &str, answer: &str) -> ItemRecord {
        ItemRecord {
            id: id.into(),
            status: ItemStatus::Approved,
            input: json!({"messages": [{"role":"system","content":"Você é o assistente do KalangoOS e responde sempre em português do Brasil com cuidado e precisão em cada pedido."},{"role":"user","content": user}], "tools": []}).to_string(),
            expected_output: Some(json!({"role":"assistant","content": answer}).to_string()),
            metadata: json!({"session_id": session}),
            source_trace: None,
            source_obs: None,
            provenance: Provenance::User,
            taint: Taint::NONE,
            split: None,
            scrub_report: None,
            approved_by: None,
            approved_ns: None,
            tainted_override: false,
            reject_reason: None,
        }
    }

    /// A training item that copies a long stretch of one frozen item names that item and how many 13-grams it
    /// shares, so the screen shows "13-gram ×n" and "frozen #n" without recounting.
    #[test]
    fn shared_grams_name_the_frozen_item_and_the_count() {
        let long = "crie um fluxo que toda segunda-feira às nove horas abre o e-mail, a agenda e a lista de tarefas da semana";
        let eval = vec![
            rec("e1", "s-eval-1", "qual é o tamanho da pasta Vídeos", "A pasta Vídeos ocupa 12 GB."),
            rec("e2", "s-eval-2", long, "Criei o fluxo Segunda produtiva."),
        ];
        let ix = EvalIndex::new(&eval);
        let t = rec("t1", "s9", &format!("por favor, {long} e também toca música"), "Feito.");
        let h = ix.check(&t).unwrap();
        assert!(matches!(h.reason, Reason::NGrams(_)), "{h:?}");
        assert_eq!(h.eval_item.as_deref(), Some("e2"));
        let mine: std::collections::HashSet<u64> = ngram_hashes(&record_text(&t), NGRAM).into_iter().collect();
        let theirs: std::collections::HashSet<u64> = ngram_hashes(&record_text(&eval[1]), NGRAM).into_iter().collect();
        assert_eq!(h.shared_grams, Some(mine.intersection(&theirs).count()));
        assert!(h.shared_grams.unwrap() > 1);
        // the other reasons carry no count
        assert_eq!(ix.check(&rec("t2", "s-eval-1", "outra coisa", "ok")).unwrap().shared_grams, None);
    }

    #[test]
    fn planted_cases_are_found_and_clean_ones_pass() {
        let eval = vec![
            rec("e1", "s-eval-1", "crie um fluxo que toda segunda-feira às nove horas abre o e-mail, a agenda e a lista de tarefas da semana", "Criei o fluxo Segunda produtiva."),
            rec("e2", "s-eval-2", "qual é o tamanho da pasta Vídeos", "A pasta Vídeos ocupa 12 GB."),
        ];
        let ix = EvalIndex::new(&eval);
        // same session as an eval item
        assert_eq!(ix.check(&rec("t1", "s-eval-2", "outra coisa qualquer", "ok")).unwrap().reason, Reason::SameOrigin);
        // same text, other spacing and case
        assert_eq!(ix.check(&rec("t2", "s9", "Qual é o tamanho da pasta  vídeos?", "a pasta vídeos ocupa 12 GB")).unwrap().reason, Reason::SameText);
        // a long request copied inside another one
        let planted = "por favor, crie um fluxo que toda segunda-feira às nove horas abre o e-mail, a agenda e a lista de tarefas da semana e também toca música";
        assert!(matches!(ix.check(&rec("t3", "s10", planted, "Feito.")).unwrap().reason, Reason::NGrams(_) | Reason::Similar(_)));
        // clean: shares only the system prompt, which does not count
        assert_eq!(ix.check(&rec("t4", "s11", "abra o aplicativo de música", "Abri a Música.")), None);
    }
}
