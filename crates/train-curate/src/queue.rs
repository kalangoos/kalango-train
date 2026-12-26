//! The review queue (PLANO §7, step 5): the person sees the clean text (and, beside it, the original from the trace
//! store), the provenance and the signals, and approves, rejects or edits. Only the approve action makes an item
//! `approved`, and only with a [`PersonApproval`] — which only the window or the interactive command line create.
//!
//! Batch approval exists only for an explicit filter, after the person opened a mandatory sample of what it matches,
//! and never for an item with outside content (those are approved one by one, with the risk warning).

use crate::pipeline::scrub_failed;
use crate::scrub::PiiScrubber;
use serde_json::Value;
use train_core::privacy::{
    Candidate, Item, ItemContent, ItemRecord, ItemStatus, PersonApproval, Scrubbed, TaintDecision,
};
use train_core::time::now_ns;
use train_store::{Store, StoreError};

#[derive(Debug, thiserror::Error)]
pub enum QueueError {
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error("o item {0:?} não existe")]
    NotFound(String),
    #[error("o item {0:?} não está esperando revisão (estado {1:?})")]
    NotWaiting(String, ItemStatus),
    #[error(transparent)]
    Restore(#[from] train_core::privacy::RestoreError),
    #[error(transparent)]
    Approve(#[from] train_core::privacy::ApproveError),
    #[error(transparent)]
    Scrub(#[from] train_core::privacy::ScrubError),
    #[error("aprovação em lote precisa de um filtro explícito")]
    NoFilter,
    #[error("aprovação em lote: abra pelo menos {needed} itens da amostra antes (abertos: {seen})")]
    SampleNotReviewed { needed: usize, seen: usize },
    #[error("o motivo da rejeição não pode ser vazio")]
    NoReason,
}

/// One line of the queue.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub record: ItemRecord,
    pub quality: f64,
    pub quality_reasons: Vec<String>,
    /// Outside content: never in a batch, never by an agent; approving it needs the explicit risk decision.
    pub tainted: bool,
}

fn quality(r: &ItemRecord) -> (f64, Vec<String>) {
    let q = r.metadata.get("quality").and_then(Value::as_f64).unwrap_or(0.0);
    let why = r
        .metadata
        .get("quality_reasons")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect())
        .unwrap_or_default();
    (q, why)
}

/// What waits for the person in a version, best first.
pub fn pending(store: &Store, version: i64) -> Result<Vec<Entry>, QueueError> {
    let mut out: Vec<Entry> = store
        .item_records(version, Some(ItemStatus::Scrubbed))?
        .into_iter()
        .map(|r| {
            let (quality, quality_reasons) = quality(&r);
            let tainted = !r.taint.is_empty() || r.provenance.is_external();
            Entry { record: r, quality, quality_reasons, tainted }
        })
        .collect();
    out.sort_by(|a, b| b.quality.partial_cmp(&a.quality).unwrap_or(std::cmp::Ordering::Equal).then(a.record.id.cmp(&b.record.id)));
    Ok(out)
}

fn waiting(store: &Store, id: &str) -> Result<(i64, Item<Scrubbed>), QueueError> {
    let (v, r) = store.item_record(id)?.ok_or_else(|| QueueError::NotFound(id.into()))?;
    if r.status != ItemStatus::Scrubbed {
        return Err(QueueError::NotWaiting(id.into(), r.status));
    }
    Ok((v, Item::<Scrubbed>::from_record(r)?))
}

/// The person approves one item.
pub fn approve(store: &mut Store, id: &str, by: PersonApproval, taint: TaintDecision) -> Result<(), QueueError> {
    let (v, item) = waiting(store, id)?;
    let a = item.approve(by, taint)?;
    store.save_approved(v, &a)?;
    Ok(())
}

/// The person rejects one item, saying why.
pub fn reject(store: &mut Store, id: &str, reason: &str) -> Result<(), QueueError> {
    if reason.trim().is_empty() {
        return Err(QueueError::NoReason);
    }
    if let Some((v, r)) = store.item_record(id)? {
        // one whose cleaning broke holds no text: it can only be tried again or rejected
        if r.status == ItemStatus::Candidate && scrub_failed(&r.metadata) {
            store.save_rejected(v, &Item::<Candidate>::from_record(r)?.reject(reason))?;
            return Ok(());
        }
    }
    let (v, item) = waiting(store, id)?;
    store.save_rejected(v, &item.reject(reason))?;
    Ok(())
}

/// The person edits the answer of an item. The new text is scrubbed again and the item keeps waiting for approval.
/// When `dpo_version` is given and the answer changed, the pair (chosen = the edit, rejected = what the model
/// proposed) also enters that version's queue as a DPO item (PLANO §7: "a pessoa editou a proposta").
pub fn edit(
    store: &mut Store,
    id: &str,
    content: ItemContent,
    scrubber: &PiiScrubber,
    dpo_version: Option<i64>,
) -> Result<Option<String>, QueueError> {
    let (v, item) = waiting(store, id)?;
    let meta = item.meta().clone();
    let (edited, before) = item.edit(scrubber, content, now_ns())?;
    store.save_scrubbed(v, &edited)?;
    let (Some(dv), Some(chosen), Some(rejected)) = (dpo_version, edited.content().expected_output.clone(), before.expected_output) else {
        return Ok(None);
    };
    // a second edit: what the model proposed is in the pair of the first one, not in the text just replaced
    let pair_id = format!("dpo-{id}");
    let first = match store.item_record(&pair_id)? {
        Some((_, r)) => r.metadata.get("rejected").and_then(Value::as_str).map(str::to_owned),
        None => None,
    };
    let again = first.is_some();
    let rejected = first.unwrap_or(rejected);
    if chosen == rejected {
        // back to what the model wrote: the pair would teach the edit she gave up on
        if again && waiting(store, &pair_id).is_ok() {
            reject(store, &pair_id, "a edição foi desfeita")?;
        }
        return Ok(None);
    }
    // the prompt side: the SFT input's messages
    let prompt = serde_json::from_str::<Value>(&edited.content().input)
        .ok()
        .and_then(|v| v.get("messages").cloned())
        .unwrap_or(Value::Array(vec![]));
    let mut md = serde_json::Map::new();
    md.insert("kind".into(), "dpo".into());
    md.insert("rejected".into(), Value::String(rejected));
    md.insert("from_item".into(), Value::String(id.to_owned()));
    if let Some(s) = edited.content().metadata.get("session_id") {
        md.insert("session_id".into(), s.clone());
    }
    let mut dmeta = meta;
    dmeta.id = pair_id.clone();
    dmeta.split = None;
    let pair = Item::new(
        dmeta,
        ItemContent { input: prompt.to_string(), expected_output: Some(chosen), metadata: Value::Object(md) },
    )
    .scrub(scrubber, now_ns())?;
    store.save_scrubbed(dv, &pair)?;
    Ok(Some(pair_id))
}

/// An explicit filter for a batch approval.
#[derive(Clone, Debug, Default)]
pub struct BatchFilter {
    /// What the person chose, in words (kept in the approval record's reason).
    pub description: String,
    pub min_quality: f64,
    pub kind: Option<String>,
}

impl BatchFilter {
    /// Whether the filter takes this waiting item. One with outside content is never taken, nor one the person undid.
    pub fn takes(&self, e: &Entry) -> bool {
        let m = &e.record.metadata;
        !e.tainted
            && m["signals"]["undo"] != true
            && e.quality >= self.min_quality
            && self.kind.as_deref().is_none_or(|k| m["kind"].as_str() == Some(k))
    }
}

/// How many items of a batch the person must open first: 10 % of it, at least 10 (or all, when fewer).
pub fn sample_size(matched: usize) -> usize {
    matched.min(10.max(matched.div_ceil(10)))
}

/// The items of the batch the person has to open: drawn from everything the filter takes, not the best ones first. The
/// draw follows from the ids, so asking again gives the same ones.
pub fn draw_sample(matched: &[Entry]) -> Vec<String> {
    use sha2::{Digest, Sha256};
    let mut ids: Vec<(Vec<u8>, String)> =
        matched.iter().map(|e| (Sha256::digest(e.record.id.as_bytes()).to_vec(), e.record.id.clone())).collect();
    ids.sort();
    ids.truncate(sample_size(matched.len()));
    ids.into_iter().map(|(_, id)| id).collect()
}

/// Approves every untainted waiting item the filter matches, once the person opened the sample. Returns how many
/// were approved; tainted items are left in the queue.
pub fn approve_batch(
    store: &mut Store,
    version: i64,
    filter: &BatchFilter,
    opened: &[String],
    by: &PersonApproval,
) -> Result<usize, QueueError> {
    if filter.description.trim().is_empty() {
        return Err(QueueError::NoFilter);
    }
    let matched: Vec<Entry> = pending(store, version)?.into_iter().filter(|e| filter.takes(e)).collect();
    let needed = sample_size(matched.len());
    let seen = draw_sample(&matched).iter().filter(|id| opened.contains(id)).count();
    if seen < needed {
        return Err(QueueError::SampleNotReviewed { needed, seen });
    }
    let mut n = 0;
    for e in matched {
        approve(store, &e.record.id, by.same_person(now_ns()), TaintDecision::Exclude)?;
        n += 1;
    }
    Ok(n)
}
