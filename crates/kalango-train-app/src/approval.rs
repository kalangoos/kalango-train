//! What the approval queue reads and does: the turns of an item (the original of the trace beside the cleaned text, the
//! personal data marked in both), the edit of an answer, the batch behind an explicit filter and its mandatory sample,
//! taking an approval back, trying a broken cleaning again, and deleting a dataset. Every approval asks for the person's
//! password proof; outside content never enters a batch.

use std::path::Path;

use train_core::person::PasswordProof;
use train_core::privacy::ItemContent;
use train_curate::convert::{parse_lfm3_tool_calls, render_lfm3_tool_calls, Message};
use train_curate::queue::{BatchFilter, Entry};
use train_curate::PiiScrubber;
use train_store::config::Config;
use train_store::Store;

use crate::actions::{person, Outcome};
use crate::data::PendingItem;
use crate::i18n::{tr, trf};
use crate::vm::thousands;

/// The set the DPO pairs of the person's edits go to ("proposals you edited").
const PAIRS: &str = "preferencias";

/// A turn of a conversation, its text cut in plain runs (`false`) and personal data or its markers (`true`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Turn {
    pub role: String,
    pub runs: Vec<(bool, String)>,
}

/// The messages of an item, whatever its kind keeps in `input` ({"messages": […]}, a list, or plain text), and its answer.
fn messages(input: &str, output: Option<&str>) -> Vec<(String, String)> {
    let show = |m: &Message| {
        let mut t = m.content.trim().to_owned();
        if !m.tool_calls.is_empty() {
            if !t.is_empty() {
                t.push('\n');
            }
            t.push_str(&render_lfm3_tool_calls(&m.tool_calls));
        }
        (m.role.clone(), t)
    };
    let parsed: Option<serde_json::Value> = serde_json::from_str(input).ok();
    let list = parsed.as_ref().and_then(|v| v.get("messages").unwrap_or(v).as_array());
    let mut out: Vec<(String, String)> = match list {
        Some(l) => l.iter().filter_map(Message::from_value).filter(|m| m.role != "system").map(|m| show(&m)).collect(),
        None => vec![("user".into(), input.to_owned())],
    };
    if let Some(text) = output {
        out.push(match message_of(text) {
            Some(m) => show(&m),
            None => ("assistant".into(), text.to_owned()),
        });
    }
    out.retain(|(_, t)| !t.is_empty());
    out
}

fn message_of(text: &str) -> Option<Message> {
    let v: serde_json::Value = serde_json::from_str(text).ok()?;
    v.is_object().then(|| Message::from_value(&v)).flatten()
}

/// Cuts `text` at `spans`. A span inside a path takes the whole path, so "/home/<USER>/Documents/x.ods" reads as one.
fn cut(text: &str, spans: &[(usize, usize)]) -> Vec<(bool, String)> {
    let ends = |c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '(' | ')' | '[' | ']' | ',' | '=');
    let mut wide: Vec<(usize, usize)> = Vec::new();
    for &(mut a, mut b) in spans {
        if text[..a].ends_with('/') || text[b..].starts_with('/') {
            a = text[..a].char_indices().rev().take_while(|(_, c)| !ends(*c)).last().map_or(a, |(i, _)| i);
            b += text[b..].chars().take_while(|c| !ends(*c)).map(char::len_utf8).sum::<usize>();
        }
        match wide.last_mut() {
            Some(last) if a < last.1 => last.1 = last.1.max(b),
            _ => wide.push((a, b)),
        }
    }
    let (mut out, mut at) = (Vec::new(), 0);
    for (a, b) in wide {
        if at < a {
            out.push((false, text[at..a].to_owned()));
        }
        out.push((true, text[a..b].to_owned()));
        at = b;
    }
    if at < text.len() {
        out.push((false, text[at..].to_owned()));
    }
    out
}

/// The cleaned turns: the markers that took the place of what was found.
pub fn clean_turns(i: &PendingItem) -> Vec<Turn> {
    messages(&i.input, i.output.as_deref())
        .into_iter()
        .map(|(role, text)| {
            let mut at = 0;
            let mut spans = Vec::new();
            for (marker, piece) in crate::vm::marker_runs(&text) {
                if marker {
                    spans.push((at, at + piece.len()));
                }
                at += piece.len();
            }
            Turn { role, runs: cut(&text, &spans) }
        })
        .collect()
}

/// The turns as they are in the trace, with what the cleaning finds in them. Only read, never kept. `None`: the trace is
/// not here any more.
pub fn original_turns(dir: &Path, id: &str) -> Result<Option<Vec<Turn>>, String> {
    let mut o = Config::load(dir).store_options();
    o.read_only = true;
    let s = Store::open_with(dir, o).map_err(|e| e.to_string())?;
    let Some((_, r)) = s.item_record(id).map_err(|e| e.to_string())? else { return Ok(None) };
    let Some(trace) = r.source_trace else { return Ok(None) };
    let raw = train_curate::pipeline::original(&s, id, trace).map_err(|e| e.to_string())?;
    let Some(raw) = raw else { return Ok(None) };
    let scrubber = PiiScrubber::new().with_system_identity();
    let turns = messages(&raw.raw().input, raw.raw().expected_output.as_deref())
        .into_iter()
        .map(|(role, text)| {
            // a text that breaks the detector is shown whole, without marks
            let hits = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| scrubber.detect(&text))).unwrap_or_default();
            let mut spans: Vec<(usize, usize)> = hits.iter().map(|h| (h.start, h.end)).collect();
            spans.sort_unstable();
            Turn { role, runs: cut(&text, &spans) }
        })
        .collect();
    Ok(Some(turns))
}

/// The answer of an item as the person edits it: its text, with the tool calls in the model's own form.
pub fn answer_text(i: &PendingItem) -> String {
    messages("", i.output.as_deref()).pop().map(|(_, t)| t).unwrap_or_default()
}

/// The edited text back as the answer the item keeps. A broken tool call is refused: training would learn it.
pub fn answer_from(text: &str, was: Option<&str>) -> Result<String, String> {
    let text = text.trim();
    if text.is_empty() {
        return Err(tr("The text is empty.").into());
    }
    if was.is_some_and(|w| message_of(w).is_none()) {
        return Ok(text.to_owned());
    }
    let (start, end) = ("<tool_call>", "</tool_call>");
    let mut m = Message::new("assistant", text);
    if let Some(at) = text.find(start) {
        let calls = if text.ends_with(end) { parse_lfm3_tool_calls(&text[at..], &[]) } else { Vec::new() };
        if calls.is_empty() {
            return Err(tr("The tool call is not valid: keep it whole, between <tool_call> and </tool_call>.").into());
        }
        m = Message::new("assistant", text[..at].trim_end());
        m.tool_calls = calls;
    }
    Ok(m.to_openai().to_string())
}

fn open(dir: &Path) -> Result<Store, String> {
    Store::open_with(dir, Config::load(dir).store_options()).map_err(|e| e.to_string())
}

/// Saves the person's edit: the new text is cleaned again and the item goes on waiting. With the rule "proposals you
/// edited" on, the pair (the edit beats the original) also enters the queue of its own dataset.
pub fn edit(dir: &Path, id: &str, text: &str) -> Outcome {
    use train_core::DatasetKind;
    let mut s = open(dir)?;
    let e = |e: train_store::StoreError| e.to_string();
    let (_, r) = s.item_record(id).map_err(e)?.ok_or_else(|| tr("This item is not here anymore.").to_owned())?;
    let output = answer_from(text, r.expected_output.as_deref())?;
    let is_pair = r.metadata["kind"] == "dpo";
    let pairs = if Config::load(dir).collection.candidates.edited_answers && !is_pair {
        let d = match s.dataset_by_name(PAIRS).map_err(e)? {
            Some(d) => d,
            None => s.create_dataset(PAIRS, DatasetKind::Dpo, None).map_err(e)?,
        };
        let v = s.latest_version(d.id).map_err(e)?;
        (!v.sealed && d.kind == DatasetKind::Dpo).then_some(v.id)
    } else {
        None
    };
    let mut metadata = r.metadata.clone();
    if let Some(m) = metadata.as_object_mut() {
        m.insert("edited_here".into(), true.into());
    }
    let scrubber = PiiScrubber::new().with_system_identity();
    let content = ItemContent { input: r.input, expected_output: Some(output), metadata };
    let pair = train_curate::queue::edit(&mut s, id, content, &scrubber, pairs).map_err(|e| e.to_string())?;
    Ok(if pair.is_some() {
        tr("Text saved and cleaned again. The pair (yours beats the original) is in the queue too.").into()
    } else {
        tr("Text saved and cleaned again.").into()
    })
}

/// Tries again an item whose cleaning broke.
pub fn retry(dir: &Path, id: &str) -> Outcome {
    let rules = Config::load(dir).collection;
    let scrubber = PiiScrubber::new().with_system_identity();
    let clean = |c| train_curate::pipeline::scrub_candidate(c, &scrubber);
    let done = train_curate::pipeline::retry_failed(&mut open(dir)?, id, &rules, &clean).map_err(|e| e.to_string())?;
    if done {
        Ok(tr("Cleaned: the item can be reviewed now.").into())
    } else {
        Err(tr("The cleaning broke on this item again.").into())
    }
}

/// Undoes the approval the person has just given.
pub fn take_back(dir: &Path, id: &str) -> Outcome {
    open(dir)?.take_back(id).map_err(|e| e.to_string())?;
    Ok(tr("Approval undone: the item is back in the queue.").into())
}

/// The filter of the queue's chips.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Filter {
    pub local: bool,
    pub min_quality: f64,
    pub kind: Option<String>,
}

impl Filter {
    pub fn takes(&self, i: &PendingItem) -> bool {
        (!self.local || !i.tainted)
            && (i.failed || i.quality.unwrap_or(0.0) >= self.min_quality)
            && self.kind.as_deref().is_none_or(|k| i.kind.as_deref() == Some(k))
    }

    fn of_batch(&self, dataset: &str) -> BatchFilter {
        BatchFilter {
            description: format!("{dataset} · local · sem desfazer · Q >= {:.2}", self.min_quality),
            min_quality: self.min_quality,
            kind: self.kind.clone(),
        }
    }
}

/// The batch as the person is about to confirm it: what the filter takes and the items they have to open first.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Batch {
    pub dataset: String,
    pub filter: Filter,
    pub matched: usize,
    pub sample: Vec<String>,
    pub seen: Vec<String>,
}

impl Batch {
    pub fn reviewed(&self) -> usize {
        self.sample.iter().filter(|i| self.seen.contains(i)).count()
    }

    pub fn next(&self) -> Option<&String> {
        self.sample.iter().find(|i| !self.seen.contains(i))
    }
}

fn matching(s: &Store, dataset: &str, f: &BatchFilter) -> Result<(i64, Vec<Entry>), String> {
    let d = s
        .dataset_by_name(dataset)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| tr("This dataset no longer exists.").to_owned())?;
    let v = s.latest_version(d.id).map_err(|e| e.to_string())?.id;
    let all = train_curate::queue::pending(s, v).map_err(|e| e.to_string())?;
    Ok((v, all.into_iter().filter(|e| f.takes(e)).collect()))
}

/// Reads what a batch of `dataset` would take now. What the person already opened of its sample stays opened.
pub fn plan_batch(dir: &Path, dataset: &str, filter: Filter, seen: Vec<String>) -> Result<Batch, String> {
    let (_, matched) = matching(&open(dir)?, dataset, &filter.of_batch(dataset))?;
    Ok(Batch {
        dataset: dataset.to_owned(),
        filter,
        matched: matched.len(),
        sample: train_curate::queue::draw_sample(&matched),
        seen,
    })
}

/// Approves the batch the person saw. If what the filter takes changed since, it is refused and asked again.
pub fn approve_batch(dir: &Path, b: &Batch, proof: &PasswordProof) -> Outcome {
    let who = person(proof)?;
    let mut s = open(dir)?;
    let f = b.filter.of_batch(&b.dataset);
    let (v, matched) = matching(&s, &b.dataset, &f)?;
    if matched.len() != b.matched || train_curate::queue::draw_sample(&matched) != b.sample {
        return Err(tr("The queue changed since you opened this batch. Open it again.").into());
    }
    let n = train_curate::queue::approve_batch(&mut s, v, &f, &b.seen, &who).map_err(|e| e.to_string())?;
    Ok(trf("{n} items approved.", &[("n", thousands(n as i64))]))
}

/// Deletes a dataset and its items. The traces stay; so do the models trained with it.
pub fn delete_dataset(dir: &Path, name: &str) -> Outcome {
    let n = open(dir)?.delete_dataset(name).map_err(|e| e.to_string())?;
    Ok(trf("“{name}” deleted, with {n} items.", &[("name", name.to_owned()), ("n", thousands(n as i64))]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_is_marked_whole_and_the_rest_stays_plain() {
        let t = "Vou anexar /home/<USER>/Documentos/g.ods ao e-mail <EMAIL_1>.";
        let i = PendingItem { input: t.into(), ..Default::default() };
        let runs = &clean_turns(&i)[0].runs;
        let marked: Vec<&str> = runs.iter().filter(|r| r.0).map(|r| r.1.as_str()).collect();
        assert_eq!(marked, ["/home/<USER>/Documentos/g.ods", "<EMAIL_1>"]);
        assert_eq!(runs.iter().map(|r| r.1.as_str()).collect::<String>(), t, "nothing is lost");
    }

    #[test]
    fn an_edited_answer_keeps_its_tool_call_and_a_broken_one_is_refused() {
        let was = r#"{"role":"assistant","content":"Vou enviar"}"#;
        let text = "Vou enviar.\n<tool_call>\n<function=enviar_email>\n<parameter=para>\n<EMAIL_1>\n</parameter>\n</function>\n</tool_call>";
        let m = message_of(&answer_from(text, Some(was)).unwrap()).unwrap();
        assert_eq!((m.content.as_str(), m.tool_calls[0].name.as_str()), ("Vou enviar.", "enviar_email"));
        assert!(answer_from("<tool_call>\n<function=enviar_email>", Some(was)).is_err());
        assert!(answer_from("  ", Some(was)).is_err());
    }

    #[test]
    fn the_chips_filter_the_queue_and_a_broken_item_is_always_seen() {
        let f = Filter { local: true, min_quality: 0.6, kind: None };
        let i = PendingItem { quality: Some(0.7), ..Default::default() };
        assert!(f.takes(&i));
        assert!(!f.takes(&PendingItem { tainted: true, ..i.clone() }));
        assert!(!f.takes(&PendingItem { quality: Some(0.5), ..i.clone() }));
        assert!(f.takes(&PendingItem { quality: None, failed: true, ..i }));
    }
}
