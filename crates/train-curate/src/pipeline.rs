//! The curation run: traces → candidates → scrub (in memory: the raw text never lands in a dataset) → quality →
//! dedup → `Scrubbed` in the review queue (or `Rejected` as a duplicate). Nothing here can approve.

use crate::candidates::{extract, Skip};
use crate::contamination::{comparable_text, record_text};
use crate::dedup::{self, Entry};
use crate::quality;
use crate::scrub::PiiScrubber;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use train_core::privacy::{Candidate, Item, ItemContent, ItemMeta, ItemStatus, Scrubbed};
use train_core::time::now_ns;
use train_core::TraceId;
use train_store::rules::CollectionRules;
use train_store::{Store, TraceFilter};

#[derive(Clone, Debug, Default)]
pub struct Options {
    pub rules: CollectionRules,
    /// Tool definitions (OpenAI form) the agent offers.
    pub catalog: Vec<Value>,
    pub filter: TraceFilter,
    /// At most this many traces per run (0 = all).
    pub max_traces: usize,
}

#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct Report {
    pub traces: usize,
    pub candidates: usize,
    pub already_present: usize,
    pub queued: usize,
    /// duplicates and items under the minimum quality
    pub rejected: usize,
    pub redactions: u64,
    pub skipped: BTreeMap<String, usize>,
}

fn skip_name(s: &Skip) -> String {
    match s {
        Skip::Rule(e) => format!("regra:{e:?}").to_lowercase(),
        Skip::Error => "erro".into(),
        Skip::Undone => "desfeito".into(),
        Skip::DeniedTool => "ferramenta_negada".into(),
        Skip::NoContent => "sem_conteudo".into(),
        Skip::Incomplete => "incompleto".into(),
    }
}

/// Scrubs a candidate and writes its quality into the metadata before the scrub (the score reads only signals and
/// structure, never personal text).
pub fn scrub_candidate(c: Item<Candidate>, scrubber: &PiiScrubber) -> Item<Scrubbed> {
    let q = quality::score(c.raw());
    let mut raw = c.raw().clone();
    if let Value::Object(m) = &mut raw.metadata {
        m.insert("quality".into(), json!(q.score));
        m.insert("quality_reasons".into(), json!(q.reasons));
    }
    let meta = c.meta().clone();
    Item::<Candidate>::new(meta, raw)
        .scrub(scrubber, now_ns())
        .expect("the PII scrubber always declares its detectors")
}

/// The mark of an item whose cleaning broke. It keeps no text: only where it came from, so the person can see that it
/// exists, try the cleaning again or reject it.
pub const SCRUB_FAILED: &str = "scrub_failed";

pub fn scrub_failed(metadata: &Value) -> bool {
    metadata.get(SCRUB_FAILED).and_then(Value::as_bool) == Some(true)
}

fn failed_mark(meta: ItemMeta, kind: &Value) -> Item<Candidate> {
    let metadata = json!({ SCRUB_FAILED: true, "kind": kind });
    Item::new(meta, ItemContent { input: String::new(), expected_output: None, metadata })
}

/// The candidate an item was made from, read again from its trace: what the review shows beside the cleaned text. It is
/// never written anywhere. `None` when the trace is gone (retention) or withheld.
pub fn original(store: &Store, id: &str, trace: TraceId) -> train_store::Result<Option<Item<Candidate>>> {
    let Some(detail) = store.get_trace(&trace.to_hex())? else { return Ok(None) };
    // the item is already in the queue: the rules of today do not decide whether it can be read
    let mut rules = CollectionRules::default();
    rules.include.user = true;
    rules.include.system = true;
    rules.include.edited = true;
    rules.include.external = true;
    // the rule is on only with who turned it on; these rules are never saved
    rules.external_allowed_by = Some(train_store::rules::Allowed { by: "original".into(), ts_ns: 0 });
    rules.candidates.approved_tool_calls = true;
    rules.candidates.approvals_and_refusals = true;
    let ex = extract(&detail, &rules, &[]);
    Ok(ex.sft.into_iter().chain(ex.kto).find(|c| c.meta().id == id))
}

/// Cleans again an item whose cleaning broke. It joins the queue like any other (duplicates and low quality are set
/// aside), or stays as it was and says so (`false`).
pub fn retry_failed(
    store: &mut Store,
    id: &str,
    rules: &CollectionRules,
    clean: &dyn Fn(Item<Candidate>) -> Item<Scrubbed>,
) -> train_store::Result<bool> {
    let invalid = |m: String| train_store::StoreError::Invalid(m);
    let (version, r) = store.item_record(id)?.ok_or_else(|| invalid(format!("o item {id:?} não existe")))?;
    if r.status != ItemStatus::Candidate || !scrub_failed(&r.metadata) {
        return Err(invalid(format!("o item {id:?} não está com a limpeza falha")));
    }
    let raw = match r.source_trace {
        Some(t) => original(store, id, t)?,
        None => None,
    };
    let raw = raw.ok_or_else(|| invalid("o rastro deste item não está mais aqui: só dá para rejeitar".into()))?;
    let kto = raw.raw().metadata["kind"] == "kto";
    let Ok(s) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| clean(raw))) else {
        return Ok(false);
    };
    let floor = if kto { 0.0 } else { rules.thresholds.quality };
    enqueue(store, version, vec![s], rules.thresholds.duplicate, floor)?;
    Ok(true)
}

fn quality_of(s: &Item<Scrubbed>) -> f64 {
    s.content().metadata.get("quality").and_then(Value::as_f64).unwrap_or(0.0)
}

/// Writes scrubbed items into `version`: duplicates (of each other or of what the version already holds) are
/// rejected with the id they repeat, items under the person's minimum quality are rejected with their score; the
/// rest wait in the queue. Returns (queued, rejected).
pub fn enqueue(
    store: &mut Store,
    version: i64,
    items: Vec<Item<Scrubbed>>,
    threshold: f64,
    min_quality: f64,
) -> train_store::Result<(usize, usize)> {
    let existing: Vec<Entry> = store
        .item_records(version, None)?
        .iter()
        .filter(|r| r.status != ItemStatus::Rejected && r.status != ItemStatus::Candidate)
        .map(|r| Entry { id: r.id.clone(), text: record_text(r), quality: 1.0 })
        .collect();
    let incoming: Vec<Entry> = items
        .iter()
        .map(|s| Entry {
            id: s.meta().id.clone(),
            text: comparable_text(&s.content().input, s.content().expected_output.as_deref()),
            quality: quality_of(s),
        })
        .collect();
    let (dups, nearest) = dedup::find_with_nearest(&existing, &incoming, threshold);
    let dups: std::collections::HashMap<String, dedup::Duplicate> = dups.into_iter().map(|d| (d.id.clone(), d)).collect();
    let nearest: std::collections::HashMap<String, f64> = nearest.into_iter().map(|d| (d.id, d.similarity)).collect();
    let (mut queued, mut duplicates) = (0, 0);
    for mut s in items {
        match dups.get(&s.meta().id) {
            Some(d) => {
                let r = s.reject(&format!("duplicado de {} (semelhança {:.2})", d.of, d.similarity));
                store.save_rejected(version, &r)?;
                duplicates += 1;
            }
            None if quality_of(&s) < min_quality => {
                let q = quality_of(&s);
                store.save_rejected(version, &s.reject(&format!("qualidade {q:.2} abaixo do mínimo {min_quality:.2}")))?;
                duplicates += 1;
            }
            None => {
                // what stays keeps how close its nearest compared item was ("parecida 0,94" in Conjuntos)
                if let Some(sim) = nearest.get(&s.meta().id) {
                    s.set_measure("duplicate_similarity", (sim * 100.0).round() / 100.0);
                }
                store.save_scrubbed(version, &s)?;
                queued += 1;
            }
        }
    }
    Ok((queued, duplicates))
}

/// One curation run over the store's traces. SFT candidates go to `sft_version`, KTO ones to `kto_version` (when
/// given). Traces that already produced an item are passed over.
pub fn curate(
    store: &mut Store,
    sft_version: i64,
    kto_version: Option<i64>,
    scrubber: &PiiScrubber,
    opts: &Options,
) -> train_store::Result<Report> {
    curate_with(store, sft_version, kto_version, &|c| scrub_candidate(c, scrubber), opts)
}

/// [`curate`] with the cleaning step given (a test breaks it on purpose).
#[doc(hidden)]
pub fn curate_with(
    store: &mut Store,
    sft_version: i64,
    kto_version: Option<i64>,
    clean: &dyn Fn(Item<Candidate>) -> Item<Scrubbed>,
    opts: &Options,
) -> train_store::Result<Report> {
    let mut report = Report::default();
    let mut sft: Vec<Item<Scrubbed>> = Vec::new();
    let mut kto: Vec<Item<Scrubbed>> = Vec::new();
    let mut cursor = None;
    'pages: loop {
        let page = store.list_traces(&opts.filter, 500, cursor)?;
        for row in &page.rows {
            if opts.max_traces > 0 && report.traces >= opts.max_traces {
                break 'pages;
            }
            report.traces += 1;
            let Some(detail) = store.get_trace(&row.id.to_hex())? else { continue };
            let ex = extract(&detail, &opts.rules, &opts.catalog);
            for s in &ex.skipped {
                *report.skipped.entry(skip_name(s)).or_default() += 1;
            }
            for (list, out, version) in [(ex.sft, &mut sft, Some(sft_version)), (ex.kto, &mut kto, kto_version)] {
                for c in list {
                    report.candidates += 1;
                    if let Some(o) = c.meta().source_obs {
                        if store.has_item_from(o)? {
                            report.already_present += 1;
                            continue;
                        }
                    }
                    // a text that breaks the scrubber leaves only its own item out of the queue: its mark, without the
                    // text, tells the person
                    let (meta, kind) = (c.meta().clone(), c.raw().metadata["kind"].clone());
                    let Ok(s) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| clean(c))) else {
                        *report.skipped.entry("limpeza_falhou".into()).or_default() += 1;
                        if let Some(v) = version {
                            store.save_candidate_new(v, &failed_mark(meta, &kind))?;
                        }
                        continue;
                    };
                    report.redactions += s.report().redactions as u64;
                    out.push(s);
                }
            }
        }
        match page.next {
            Some(c) => cursor = Some(c),
            None => break,
        }
    }
    let t = opts.rules.thresholds;
    let (q, d) = enqueue(store, sft_version, sft, t.duplicate, t.quality)?;
    report.queued += q;
    report.rejected += d;
    if let Some(v) = kto_version {
        // (a denial is a useful negative example: KTO items are not held to the quality floor)
        let (q, d) = enqueue(store, v, kto, t.duplicate, 0.0)?;
        report.queued += q;
        report.rejected += d;
    }
    Ok(report)
}
