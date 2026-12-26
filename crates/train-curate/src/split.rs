//! Splits and the frozen evaluation set (PLANO §7, step 6).
//!
//! - Train / validation / eval by a **stable hash of the session** (a conversation is never split across sides; the
//!   same session lands on the same side forever).
//! - The frozen evaluation set: the approved `eval` items are copied once into a version of an evaluation dataset,
//!   which is then **sealed** with the hash of its content. A sealed version is immutable (SQL triggers); changing
//!   the evaluation means freezing a *new* version. Training never sees a sealed item (see [`crate::export`]).

use crate::text::unit_interval;
use serde_json::Value;
use train_core::privacy::{Approved, Item, ItemRecord, ItemStatus};
use train_core::DatasetKind;
use train_store::{Store, StoreError};

/// Salt of the split hash. Changing it moves every session: never do it for an existing store.
pub const SPLIT_SALT: &str = "kalango-train-split-1";

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fractions {
    pub validation: f64,
    pub eval: f64,
}

impl Default for Fractions {
    fn default() -> Self {
        Fractions { validation: 0.1, eval: 0.1 }
    }
}

/// The key a split is decided by: the session, else the source trace, else the item.
pub fn split_key(r: &ItemRecord) -> String {
    if let Some(s) = r.metadata.get("session_id").and_then(Value::as_str) {
        return format!("s:{s}");
    }
    if let Some(t) = r.source_trace {
        return format!("t:{}", t.to_hex());
    }
    format!("i:{}", r.id)
}

pub fn split_of(key: &str, f: Fractions) -> &'static str {
    let u = unit_interval(key, SPLIT_SALT);
    if u < f.eval {
        "eval"
    } else if u < f.eval + f.validation {
        "validation"
    } else {
        "train"
    }
}

/// Assigns a split to every item of a version that is not rejected. Returns (train, validation, eval) counts.
pub fn assign(store: &mut Store, version: i64, f: Fractions) -> Result<(usize, usize, usize), StoreError> {
    let mut counts = (0, 0, 0);
    for r in store.item_records(version, None)? {
        if r.status == ItemStatus::Rejected {
            continue;
        }
        let s = split_of(&split_key(&r), f);
        match s {
            "train" => counts.0 += 1,
            "validation" => counts.1 += 1,
            _ => counts.2 += 1,
        }
        if r.split.as_deref() != Some(s) {
            store.set_split(&r.id, Some(s))?;
        }
    }
    Ok(counts)
}

/// The hash a sealed version is stamped with ([`train_store::items::seal_hash`]: every field of every item, the
/// expected answer included), for items not yet in the store.
pub fn content_hash(items: &[Item<Approved>]) -> String {
    train_store::items::seal_hash(&items.iter().map(|i| i.to_record()).collect::<Vec<_>>())
}

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Frozen {
    pub dataset_id: i64,
    pub version_id: i64,
    pub version_n: i64,
    pub items: usize,
    pub content_hash: String,
}

/// Freezes the approved `eval` items of `source_version` into a new sealed version of the dataset `eval_name`
/// (created as an evaluation dataset if missing). Refuses when there is nothing to freeze.
pub fn freeze_eval(store: &mut Store, source_version: i64, eval_name: &str) -> Result<Frozen, StoreError> {
    let items: Vec<Item<Approved>> = store
        .approved_items(source_version)?
        .into_iter()
        .filter(|i| i.meta().split.as_deref() == Some("eval"))
        .collect();
    if items.is_empty() {
        return Err(StoreError::Invalid(
            "nenhum item aprovado na divisão de avaliação: nada para congelar".into(),
        ));
    }
    let ds = match store.dataset_by_name(eval_name)? {
        Some(d) => d,
        None => store.create_dataset(eval_name, DatasetKind::Eval, Some("avaliação congelada de uso próprio"))?,
    };
    // the first version is reused only while it is empty and open; otherwise a new one
    let latest = store.latest_version(ds.id)?;
    let version = if !latest.sealed && store.item_records(latest.id, None)?.is_empty() {
        latest
    } else {
        store.new_version(ds.id)?
    };
    let copies: Vec<Item<Approved>> = items
        .iter()
        .map(|i| i.copy_as(&format!("{eval_name}-v{}-{}", version.n, i.meta().id), Some("eval".into())))
        .collect();
    // one transaction: the items and the seal, or nothing
    let hash = store.freeze_version(version.id, &copies)?;
    Ok(Frozen {
        dataset_id: ds.id,
        version_id: version.id,
        version_n: version.n,
        items: copies.len(),
        content_hash: hash,
    })
}

/// Every item of every sealed version (what training must never see).
pub fn sealed_records(store: &Store) -> Result<Vec<ItemRecord>, StoreError> {
    let mut out = Vec::new();
    for v in store.sealed_versions()? {
        out.extend(store.item_records(v, None)?);
    }
    Ok(out)
}

/// Checks a sealed version still matches its stamp, that the stamp is the one the caller knew, and that it is whole: one
/// whose items were withheld is not the set that was frozen any more.
pub fn verify_sealed(store: &Store, version_id: i64, expected: &str) -> Result<bool, StoreError> {
    match store.verify_seal(version_id) {
        Ok(()) => {}
        Err(StoreError::Tampered(_)) => return Ok(false),
        Err(e) => return Err(e),
    }
    if !store.withheld_items(version_id)?.is_empty() {
        return Ok(false);
    }
    let stamp = store.versions_by_id(version_id)?.and_then(|v| v.content_hash);
    Ok(stamp.as_deref() == Some(expected))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_is_stable_and_follows_the_fractions() {
        let f = Fractions::default();
        let mut c = [0usize; 3];
        for i in 0..10_000 {
            let s = split_of(&format!("s:sessao-{i}"), f);
            assert_eq!(s, split_of(&format!("s:sessao-{i}"), f));
            c[match s { "train" => 0, "validation" => 1, _ => 2 }] += 1;
        }
        assert!((7_700..8_300).contains(&c[0]), "{c:?}");
        assert!((800..1_200).contains(&c[1]), "{c:?}");
        assert!((800..1_200).contains(&c[2]), "{c:?}");
    }
}
