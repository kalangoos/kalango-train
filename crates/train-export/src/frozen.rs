//! The person's frozen evaluation, as the gate takes it: only a version the store sealed, whose seal was checked when
//! it was read, and never a file someone names. Nobody else can make a [`FrozenSet`].
//!
//! One whose item was withdrawn because its turn had a secret is not what was frozen any more: it opens for nobody, and
//! what was measured with it stops counting ([`standing`]).
//!
//! A frozen set the candidate trained on measures nothing: [`FrozenSet::clean_of`] compares its items with the rows
//! the candidate was trained on (the files the person consented to, found again by their SHA-256), and what cannot be
//! compared is refused.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use train_core::privacy::ItemRecord;
use train_curate::contamination::{EvalIndex, comparable_text, origin_hashes, record_text};
use train_curate::split::verify_sealed;
use train_curate::text::exact_key;
use train_eval::own;
use train_eval::suite::Case;
use train_runner::consent::sha256_file;
use train_runner::files;
use train_store::{Store, config::Config};

use crate::registry::Entry;

#[derive(Debug, thiserror::Error)]
pub enum FrozenError {
    #[error(
        "não há avaliação de uso próprio congelada, e sem ela nada é promovido. Para criar uma: na janela, em Conjuntos, sele a divisão de avaliação; ou `kalango-train curadoria dividir` e `kalango-train curadoria congelar`"
    )]
    None,
    #[error("nenhum dos {0} itens congelados pode ser pontuado aqui: conta o item cuja resposta chama uma ferramenta, ou que tinha ferramentas e respondeu em palavras")]
    Nothing(usize),
    #[error("a avaliação congelada {0} mudou ou não está mais selada: avalie de novo")]
    Changed(String),
    #[error("a avaliação congelada {set} perdeu {n} item(ns), retirado(s) por conter segredo, e não serve mais: sele uma nova versão")]
    Withheld { set: String, n: usize },
    #[error("não se sabe com que dados o candidato treinou ({0}): não dá para conferir que a avaliação congelada ficou de fora")]
    Unknown(String),
    #[error("{hits} de {rows} exemplos com que o candidato treinou repetem itens da avaliação congelada {set}: ela não mede este modelo")]
    Contaminated { hits: usize, rows: usize, set: String },
    #[error("{0}")]
    Store(String),
}

/// The training database in `data_dir`, for reading; `None` when nothing was collected yet.
pub fn open_store(data_dir: &Path) -> Result<Option<Store>, String> {
    if !data_dir.join("train.db").exists() {
        return Ok(None);
    }
    let mut o = Config::load(data_dir).store_options();
    o.read_only = true;
    Store::open_with(data_dir, o).map(Some).map_err(|e| e.to_string())
}

/// A sealed evaluation of the person's, read with its seal checked.
#[derive(Clone, Debug)]
pub struct FrozenSet {
    data_dir: PathBuf,
    version_id: i64,
    name: String,
    version: i64,
    hash: String,
    records: Vec<ItemRecord>,
    cases: Vec<Case>,
}

impl FrozenSet {
    /// The newest one.
    pub fn newest(data_dir: &Path) -> Result<FrozenSet, FrozenError> {
        let s = open_store(data_dir).map_err(FrozenError::Store)?.ok_or(FrozenError::None)?;
        let id = s.sealed_versions().map_err(|e| FrozenError::Store(e.to_string()))?.last().copied().ok_or(FrozenError::None)?;
        FrozenSet::read(&s, data_dir, id)
    }

    /// The sealed version `version_id`.
    pub fn load(data_dir: &Path, version_id: i64) -> Result<FrozenSet, FrozenError> {
        let s = open_store(data_dir).map_err(FrozenError::Store)?.ok_or(FrozenError::None)?;
        FrozenSet::read(&s, data_dir, version_id)
    }

    fn read(s: &Store, data_dir: &Path, version_id: i64) -> Result<FrozenSet, FrozenError> {
        let store = |e: train_store::StoreError| FrozenError::Store(e.to_string());
        let v = s.versions_by_id(version_id).map_err(store)?.ok_or(FrozenError::None)?;
        let names = s.list_datasets().map_err(store)?;
        let name = names.into_iter().find(|d| d.id == v.dataset_id).map(|d| d.name).unwrap_or_default();
        let label = format!("{name} v{}", v.n);
        // an open version is nobody's frozen set, whatever it is called
        let hash = v.content_hash.filter(|_| v.sealed).ok_or_else(|| FrozenError::Changed(label.clone()))?;
        let gone = s.withheld_items(version_id).map_err(store)?.len();
        if gone > 0 {
            return Err(FrozenError::Withheld { set: label, n: gone });
        }
        // the seal, the stamp, and that it is whole: the one rule of what a sealed version is worth
        if !verify_sealed(s, version_id, &hash).map_err(store)? {
            return Err(FrozenError::Changed(label));
        }
        let records = s.item_records(version_id, None).map_err(store)?;
        let own = own::cases(records.iter().map(|i| (i.id.as_str(), i.input.as_str(), i.expected_output.as_deref())));
        if own.cases.is_empty() {
            return Err(FrozenError::Nothing(own.skipped));
        }
        Ok(FrozenSet { data_dir: data_dir.to_path_buf(), version_id, name, version: v.n, hash, records, cases: own.cases })
    }

    pub fn label(&self) -> String {
        format!("{} v{}", self.name, self.version)
    }
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn version(&self) -> i64 {
        self.version
    }
    pub fn version_id(&self) -> i64 {
        self.version_id
    }
    /// The stamp of its content, which a result measured with it keeps ([`standing`]).
    pub fn hash(&self) -> &str {
        &self.hash
    }
    pub fn cases(&self) -> &[Case] {
        &self.cases
    }

    /// Still sealed, with the same content, in the store as it is now.
    pub fn still_sealed(&self) -> Result<(), FrozenError> {
        match FrozenSet::load(&self.data_dir, self.version_id) {
            Ok(now) if now.hash == self.hash => Ok(()),
            Err(e @ FrozenError::Withheld { .. }) => Err(e),
            _ => Err(FrozenError::Changed(self.label())),
        }
    }

    /// None of its items is in what `candidate` was trained on: the same text, most of the same words, or the same
    /// conversation.
    pub fn clean_of(&self, candidate: &Entry) -> Result<(), FrozenError> {
        if candidate.data.is_empty() {
            return Err(FrozenError::Unknown(candidate.id.clone()));
        }
        let index = EvalIndex::new(&self.records);
        // a row has no id and no origin of its own: only its text is compared
        let mut like = self.records[0].clone();
        (like.metadata, like.source_trace, like.source_obs) = (Value::Null, None, None);
        let (mut rows, mut hits, mut trained) = (0, HashSet::new(), HashSet::new());
        for f in &candidate.data {
            let found = f.paths.iter().find(|p| sha256_file(p).is_ok_and(|s| s == f.sha256));
            let path = found.ok_or_else(|| FrozenError::Unknown(f.paths.first().map(|p| p.display().to_string()).unwrap_or_default()))?;
            let text = files::text(path, files::LARGE).map_err(|e| FrozenError::Unknown(format!("{}: {e}", path.display())))?;
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                let row: Value = serde_json::from_str(line).map_err(|e| FrozenError::Unknown(format!("{}: {e}", path.display())))?;
                for (input, expected) in texts(&row) {
                    trained.insert(exact_key(&comparable_text(&input, expected.as_deref())));
                    (like.input, like.expected_output) = (input, expected);
                    if index.check(&like).is_some() {
                        hits.insert(rows);
                    }
                }
                rows += 1;
            }
        }
        // the dataset's own items still know the conversation they came from; a version that cannot be read says nothing,
        // and nothing said is not "clean"
        if !candidate.versions.is_empty() {
            let s = open_store(&self.data_dir).map_err(FrozenError::Store)?.ok_or(FrozenError::None)?;
            for v in &candidate.versions {
                let unread = |why: String| FrozenError::Unknown(format!("versão {v} do conjunto: {why}"));
                if s.versions_by_id(*v).map_err(|e| unread(e.to_string()))?.is_none() {
                    return Err(unread("não existe mais".into()));
                }
                if candidate.origins.is_empty() && !s.withheld_items(*v).map_err(|e| unread(e.to_string()))?.is_empty() {
                    return Err(unread("um item saiu dela, e a exportação não anotou de que conversa ele veio".into()));
                }
                let items = s.item_records(*v, None).map_err(|e| unread(e.to_string()))?;
                for (i, item) in items.iter().enumerate() {
                    if trained.contains(&exact_key(&record_text(item))) && index.check(item).is_some() {
                        hits.insert(rows + i);
                    }
                }
            }
        }
        // an item withdrawn since has no text and no origin there any more: what was written down of it when it was
        // exported still names its conversation
        let mine: HashSet<String> = self.records.iter().flat_map(origin_hashes).collect();
        hits.extend(candidate.origins.iter().enumerate().filter(|(_, o)| mine.contains(*o)).map(|(i, _)| usize::MAX - i));
        match hits.len() {
            0 => Ok(()),
            n => Err(FrozenError::Contaminated { hits: n.min(rows), rows, set: self.label() }),
        }
    }
}

/// What became of the frozen set a result was measured with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Standing {
    /// The very set it was: the result counts.
    Whole,
    /// Items were withdrawn because their turns had a secret.
    Withheld(usize),
    /// Another content, not sealed any more, gone, or a result that does not say which set it was.
    Changed,
}

impl Standing {
    pub fn counts(self) -> bool {
        self == Standing::Whole
    }
}

/// Whether what was measured with the sealed version `version_id` stamped `hash` still counts.
pub fn standing(s: &Store, version_id: i64, hash: &str) -> Result<Standing, String> {
    let gone = s.withheld_items(version_id).map_err(|e| e.to_string())?.len();
    if gone > 0 {
        return Ok(Standing::Withheld(gone));
    }
    let whole = !hash.is_empty() && s.versions_by_id(version_id).map_err(|e| e.to_string())?.is_some_and(|v| v.sealed);
    Ok(if whole && verify_sealed(s, version_id, hash).map_err(|e| e.to_string())? { Standing::Whole } else { Standing::Changed })
}

/// The cases the sealed version still has, to show beside a result what was asked: a withdrawn item is not among them.
pub fn readable_cases(s: &Store, version_id: i64) -> Result<Vec<Case>, String> {
    let records = s.item_records(version_id, None).map_err(|e| e.to_string())?;
    Ok(own::cases(records.iter().map(|i| (i.id.as_str(), i.input.as_str(), i.expected_output.as_deref()))).cases)
}

/// What a training row says, as the contamination check reads an item (its input and its answer): the conversation, the
/// prompt with each of its answers, or every text it holds.
fn texts(row: &Value) -> Vec<(String, Option<String>)> {
    if let Some(m) = row.get("messages") {
        return vec![(json!({"messages": m}).to_string(), None)];
    }
    let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
    if let Some(p) = row.get("prompt").filter(|p| p.is_array()) {
        let answers: Vec<&Value> = ["chosen", "rejected", "completion"].iter().filter_map(|k| row.get(*k)).filter(|v| v.is_array()).collect();
        let solution = row.get("solution").and_then(Value::as_str).map(str::to_owned);
        if answers.is_empty() {
            return vec![(p.to_string(), solution)];
        }
        return answers.into_iter().map(|a| (Value::Array(list(p).into_iter().chain(list(a)).collect()).to_string(), None)).collect();
    }
    let strings: Vec<&str> = row.as_object().into_iter().flat_map(|o| o.values()).filter_map(Value::as_str).collect();
    vec![(strings.join("\n"), None)]
}
