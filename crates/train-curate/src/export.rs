//! Writing a training set: only approved items (by type), the training and validation splits apart, never an item
//! of a sealed evaluation version, and never one the contamination check flags (run again on every export).
//! Files are created private (0600) in a folder that is the person's own (`train_store::paths`).

use crate::contamination::{EvalIndex, Hit};
use crate::convert::{to_jsonl, Format, RowError};
use crate::split::sealed_records;
use std::io::Write;
use std::path::Path;
use train_core::privacy::{Approved, Item};
use train_store::paths::create_private_output;
use train_store::{Store, StoreError};

#[derive(Debug, Default, serde::Serialize)]
pub struct ExportReport {
    pub train: usize,
    pub validation: usize,
    /// approved items without a split yet (not exported: run the split first)
    pub unsplit: usize,
    /// eval-split items (they go to the frozen set, never here)
    pub eval: usize,
    pub contaminated: Vec<Hit>,
    /// Items that left this version because their turn had a secret, and those that left the frozen evaluation it is
    /// checked against.
    pub withheld: usize,
    pub frozen_withheld: usize,
    pub invalid: Vec<(String, String)>,
    /// The conversations the items that may be trained on came from ([`ExportCard::origins`]).
    #[serde(skip)]
    pub origins: std::collections::BTreeSet<String>,
}

/// Train items, validation items, and the report of what was held back.
pub type TrainingItems = (Vec<Item<Approved>>, Vec<Item<Approved>>, ExportReport);

/// The approved items of `version` that may be trained on, by split, and the report of what was held back.
pub fn training_items(store: &Store, version: i64) -> Result<TrainingItems, StoreError> {
    let sealed: std::collections::HashSet<i64> = store.sealed_versions()?.into_iter().collect();
    if sealed.contains(&version) {
        let gone = store.withheld_items(version)?.len();
        let mut why = "uma versão selada é de avaliação: não se treina com ela".to_owned();
        if gone > 0 {
            why.push_str(&format!("; e ela não está completa: {gone} itens saíram por causa de um segredo"));
        }
        return Err(StoreError::Invalid(why));
    }
    let ix = EvalIndex::new(&sealed_records(store)?);
    let records = store.item_records(version, Some(train_core::privacy::ItemStatus::Approved))?;
    let mut report = ExportReport {
        withheld: store.withheld_items(version)?.len(),
        ..Default::default()
    };
    for v in &sealed {
        report.frozen_withheld += store.withheld_items(*v)?.len();
    }
    let (mut train, mut validation) = (Vec::new(), Vec::new());
    for (item, rec) in store.approved_items(version)?.into_iter().zip(records) {
        debug_assert_eq!(item.meta().id, rec.id);
        match item.meta().split.as_deref() {
            Some("train") | Some("validation") => {}
            Some("eval") => {
                report.eval += 1;
                continue;
            }
            _ => {
                report.unsplit += 1;
                continue;
            }
        }
        if let Some(hit) = ix.check(&rec) {
            report.contaminated.push(hit);
            continue;
        }
        report.origins.extend(crate::contamination::origin_hashes(&rec));
        if item.meta().split.as_deref() == Some("train") {
            train.push(item);
        } else {
            validation.push(item);
        }
    }
    Ok((train, validation, report))
}

fn write_file(path: &Path, body: &str) -> Result<(), StoreError> {
    let mut f = create_private_output(path)?;
    f.write_all(body.as_bytes())?;
    f.sync_all()?;
    Ok(())
}

/// What an export writes next to its files (`conjunto.json`, the training runner's `DATA_CARD`): the dataset and the
/// version it came from. A training run copies it into its state, so each run keeps which version it used.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExportCard {
    pub dataset: String,
    pub kind: String,
    pub version: i64,
    pub version_id: i64,
    pub train: usize,
    pub validation: usize,
    pub exported_ns: i64,
    /// The conversations the items came from, as hashes ([`crate::contamination::origin_hashes`]).
    #[serde(default)]
    pub origins: Vec<String>,
}

/// The card's file name (the same name the training runner reads).
pub const CARD_FILE: &str = "conjunto.json";

/// Writes `train.jsonl` and `validation.jsonl` in `dir` in the given format, and the card of where they came from.
pub fn export(store: &Store, version: i64, format: Format, dir: &Path) -> Result<ExportReport, StoreError> {
    let (train, validation, mut report) = training_items(store, version)?;
    let (t, bad_t) = to_jsonl(format, &train);
    let (v, bad_v) = to_jsonl(format, &validation);
    let note = |list: Vec<(String, RowError)>| list.into_iter().map(|(id, e)| (id, e.to_string()));
    report.invalid.extend(note(bad_t));
    report.invalid.extend(note(bad_v));
    report.train = t.lines().count();
    report.validation = v.lines().count();
    if format == Format::Kto && report.train < 2 {
        return Err(StoreError::Invalid("KTO precisa de mais de um item no treino (lote > 1)".into()));
    }
    if report.train == 0 {
        return Err(StoreError::Invalid("nenhum item aprovado para treino nesta versão".into()));
    }
    write_file(&dir.join("train.jsonl"), &t)?;
    if report.validation > 0 {
        write_file(&dir.join("validation.jsonl"), &v)?;
    }
    let ver = store.versions_by_id(version)?.ok_or_else(|| StoreError::Invalid(format!("a versão {version} não existe")))?;
    let ds = store.list_datasets()?.into_iter().find(|d| d.id == ver.dataset_id);
    let card = ExportCard {
        dataset: ds.as_ref().map(|d| d.name.clone()).unwrap_or_default(),
        kind: ds.as_ref().map(|d| d.kind.as_str().to_owned()).unwrap_or_default(),
        version: ver.n,
        version_id: version,
        train: report.train,
        validation: report.validation,
        exported_ns: train_core::time::now_ns(),
        origins: std::mem::take(&mut report.origins).into_iter().collect(),
    };
    write_file(&dir.join(CARD_FILE), &serde_json::to_string_pretty(&card).unwrap_or_default())?;
    Ok(report)
}
