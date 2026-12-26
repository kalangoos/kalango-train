//! Máquina de estados de privacidade dos itens de conjunto de dados.
//!
//! ```text
//!  Candidate ──scrub──► Scrubbed ──approve(PersonApproval)──► Approved
//!      │                    │
//!      └────reject────────► Rejected
//! ```
//!
//! **Invariante**: um [`Item<Approved>`] só existe se passou por [`Item::<Candidate>::scrub`] **e** recebeu uma
//! [`PersonApproval`] explícita. Isso é imposto pelo sistema de tipos: os campos de `Item` e dos estados são
//! privados a este módulo, `Approved` não tem construtor público, `PersonApproval` não implementa
//! `Default`/`Deserialize`/`Clone`, e `approve` só existe em `Item<Scrubbed>`. O único outro caminho para um
//! `Item<Approved>` é [`Item::from_record`] (leitura do armazém), que **revalida** as provas (relatório de limpeza,
//! aprovador, hora; e a decisão explícita sobre taint) e é espelhado por `CHECK`s no SQL.
//!
//! Limite honesto: o tipo garante o *caminho*, não a *qualidade* do `Scrubber` nem que quem chama
//! um token de [`PersonApproval`] venha de fato de uma pessoa. Por isso o token não tem construtor público comum: só
//! existem `from_ui_click` (recurso `person-ui`, que só o app liga, e só com a prova da senha de login digitada há
//! poucos minutos) e `from_interactive_cli` (recurso `person-cli`, que só a CLI liga, depois de conferir uma sessão
//! interativa real e a senha), além de `for_tests` (recurso `test-person`: em `[dev-dependencies]`, ou no recurso
//! `test-person` do app, que só o arnês de captura liga). O teste `approval_features_stay_where_they_belong` confere os
//! `Cargo.toml` do workspace.
//!
//! O que não compila (testado como doctest):
//!
//! ```compile_fail
//! use train_core::privacy::*;
//! // Candidate não tem `approve`.
//! fn f(c: Item<Candidate>, a: PersonApproval) { let _ = c.approve(a, TaintDecision::Exclude); }
//! ```
//!
//! ```compile_fail
//! use train_core::privacy::*;
//! // Approved não pode ser construído por fora do módulo.
//! fn f(m: ItemMeta) { let _ = Item { meta: m, state: Approved {} }; }
//! ```
//!
//! ```compile_fail
//! use train_core::privacy::*;
//! // PersonApproval não se obtém por Default.
//! let _ = PersonApproval::default();
//! ```

use crate::{ids::*, provenance::*, time::Nanos};
use serde::{Deserialize, Serialize};
use std::fmt;

mod sealed {
    pub trait Sealed {}
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ItemStatus {
    Candidate,
    Scrubbed,
    Approved,
    Rejected,
}

impl ItemStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Candidate => "candidate",
            Self::Scrubbed => "scrubbed",
            Self::Approved => "approved",
            Self::Rejected => "rejected",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "candidate" => Self::Candidate,
            "scrubbed" => Self::Scrubbed,
            "approved" => Self::Approved,
            "rejected" => Self::Rejected,
            _ => return None,
        })
    }
}

pub trait ItemState: sealed::Sealed {
    const STATUS: ItemStatus;
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ItemContent {
    pub input: String,
    pub expected_output: Option<String>,
    pub metadata: serde_json::Value,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ItemMeta {
    pub id: String,
    pub source_trace: Option<TraceId>,
    pub source_obs: Option<SpanId>,
    pub provenance: Provenance,
    pub taint: Taint,
    pub split: Option<String>,
}

impl ItemMeta {
    pub fn is_tainted(&self) -> bool {
        !self.taint.is_empty() || self.provenance.is_external()
    }
}

/// Relatório do passo de limpeza. Obrigatório para sair de `Candidate`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScrubReport {
    pub scrubber_version: String,
    pub detectors: Vec<String>,
    pub redactions: u32,
    pub ts_ns: Nanos,
}

/// Quem implementa a limpeza (o crate `train-curate`, na P2). Devolve o texto limpo e quantas trocas fez.
pub trait Scrubber {
    fn version(&self) -> String;
    /// Nomes dos detectores executados; vazio é recusado (um "limpador" que não detecta nada não limpa).
    fn detectors(&self) -> Vec<String>;
    fn scrub(&self, text: &str) -> (String, u32);
    /// Scrubs every text of one item together, so the same value gets the same marker in all of them (the e-mail in
    /// the question and in the answer both become `<EMAIL_1>`). The default scrubs them one by one.
    fn scrub_many(&self, texts: &[&str]) -> (Vec<String>, u32) {
        let mut n = 0;
        let out = texts
            .iter()
            .map(|t| {
                let (c, k) = self.scrub(t);
                n += k;
                c
            })
            .collect();
        (out, n)
    }
}

/// The string leaves of a JSON value, in a fixed order (depth first, object keys in their order).
fn json_strings(v: &serde_json::Value, out: &mut Vec<String>) {
    match v {
        serde_json::Value::String(s) => out.push(s.clone()),
        serde_json::Value::Array(a) => a.iter().for_each(|x| json_strings(x, out)),
        serde_json::Value::Object(m) => m.values().for_each(|x| json_strings(x, out)),
        _ => {}
    }
}

/// Puts `texts` back into the string leaves of `v`, in the order [`json_strings`] read them.
fn json_replace(v: &mut serde_json::Value, texts: &mut impl Iterator<Item = String>) {
    match v {
        serde_json::Value::String(s) => {
            if let Some(t) = texts.next() {
                *s = t;
            }
        }
        serde_json::Value::Array(a) => a.iter_mut().for_each(|x| json_replace(x, texts)),
        serde_json::Value::Object(m) => m.values_mut().for_each(|x| json_replace(x, texts)),
        _ => {}
    }
}

/// Scrubs input, expected output and every string inside the metadata (a DPO item keeps its rejected answer there,
/// a retrieval item its negative document) as one item.
fn scrub_content(scrubber: &dyn Scrubber, raw: ItemContent) -> (ItemContent, u32) {
    let mut texts = vec![raw.input];
    let has_expected = raw.expected_output.is_some();
    if let Some(e) = raw.expected_output {
        texts.push(e);
    }
    json_strings(&raw.metadata, &mut texts);
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let (clean, n) = scrubber.scrub_many(&refs);
    let mut it = clean.into_iter();
    let input = it.next().unwrap_or_default();
    let expected_output = if has_expected { it.next() } else { None };
    let mut metadata = raw.metadata;
    json_replace(&mut metadata, &mut it);
    (
        ItemContent {
            input,
            expected_output,
            metadata,
        },
        n,
    )
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum ScrubError {
    #[error("o limpador não declarou nenhum detector")]
    NoDetectors,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ApprovalOrigin {
    Ui,
    InteractiveCli,
}

/// Ação explícita de uma pessoa. Sem `Default`, `Clone`, `Deserialize`, e sem construtor público fora dos recursos
/// `person-ui` (app), `person-cli` (CLI) e `test-person` (testes); ver o topo do módulo.
#[derive(Debug)]
pub struct PersonApproval {
    approver: String,
    ts_ns: Nanos,
    origin: ApprovalOrigin,
}

impl PersonApproval {
    /// O clique da pessoa na janela do app (só com o recurso `person-ui`), com a prova de que ela digitou a senha de
    /// login há pouco ([`crate::person::PasswordProof`], válida por alguns minutos): um programa que clica na janela
    /// não sabe a senha. O aprovador é o dono da senha.
    #[cfg(feature = "person-ui")]
    pub fn from_ui_click(proof: &crate::person::PasswordProof, ts_ns: Nanos) -> Result<Self, ApproveError> {
        if !proof.fresh() {
            return Err(ApproveError::PasswordNeeded);
        }
        Self::new(proof.user(), ts_ns, ApprovalOrigin::Ui)
    }

    /// A confirmação digitada numa sessão interativa real (só com o recurso `person-cli`; quem chama confere a
    /// sessão antes).
    #[cfg(feature = "person-cli")]
    pub fn from_interactive_cli(approver: &str, ts_ns: Nanos) -> Result<Self, ApproveError> {
        Self::new(approver, ts_ns, ApprovalOrigin::InteractiveCli)
    }

    /// Só para testes (recurso `test-person`, ligado apenas em `[dev-dependencies]`).
    #[cfg(any(test, feature = "test-person"))]
    pub fn for_tests(approver: &str, ts_ns: Nanos, origin: ApprovalOrigin) -> Result<Self, ApproveError> {
        Self::new(approver, ts_ns, origin)
    }

    /// The same person's approval for another item of a batch they approved once (the batch path needs one token
    /// per item; a token only comes from an existing one).
    pub fn same_person(&self, ts_ns: Nanos) -> PersonApproval {
        PersonApproval { approver: self.approver.clone(), ts_ns, origin: self.origin }
    }

    #[cfg_attr(not(any(test, feature = "test-person", feature = "person-ui", feature = "person-cli")), allow(dead_code))]
    fn new(
        approver: &str,
        ts_ns: Nanos,
        origin: ApprovalOrigin,
    ) -> Result<Self, ApproveError> {
        if approver.trim().is_empty() {
            return Err(ApproveError::EmptyApprover);
        }
        Ok(Self {
            approver: approver.to_owned(),
            ts_ns,
            origin,
        })
    }

    pub fn approver(&self) -> &str {
        &self.approver
    }

    pub fn ts_ns(&self) -> Nanos {
        self.ts_ns
    }

    pub fn origin(&self) -> ApprovalOrigin {
        self.origin
    }
}

/// Decisão sobre itens com conteúdo externo. O padrão é excluir.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TaintDecision {
    Exclude,
    /// A pessoa viu o aviso de risco de injeção de instruções e incluiu mesmo assim.
    IncludeExplicitly,
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum ApproveError {
    #[error("o aprovador não pode ser vazio")]
    EmptyApprover,
    #[error("o item tem conteúdo externo (taint); incluí-lo exige a decisão explícita da pessoa")]
    Tainted,
    #[error("a senha de login da pessoa não foi dada ou passou do prazo: digite de novo")]
    PasswordNeeded,
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum RestoreError {
    #[error("estado esperado {expected:?}, registro está {found:?}")]
    WrongState {
        expected: ItemStatus,
        found: ItemStatus,
    },
    #[error("registro aprovado sem prova: {0}")]
    MissingProof(&'static str),
}

// Estados. Campos privados: não se constroem fora deste módulo.
pub struct Candidate {
    raw: ItemContent,
}
pub struct Scrubbed {
    clean: ItemContent,
    report: ScrubReport,
}
pub struct Approved {
    clean: ItemContent,
    report: ScrubReport,
    approved_by: String,
    approved_ns: Nanos,
    tainted_override: bool,
}
pub struct Rejected {
    reason: String,
    /// Texto limpo se a rejeição veio depois da limpeza; o bruto nunca é guardado aqui.
    clean: Option<ItemContent>,
    report: Option<ScrubReport>,
}

macro_rules! state {
    ($t:ident, $s:ident) => {
        impl sealed::Sealed for $t {}
        impl ItemState for $t {
            const STATUS: ItemStatus = ItemStatus::$s;
        }
    };
}
state!(Candidate, Candidate);
state!(Scrubbed, Scrubbed);
state!(Approved, Approved);
state!(Rejected, Rejected);

pub struct Item<S: ItemState> {
    meta: ItemMeta,
    state: S,
}

impl<S: ItemState> Item<S> {
    pub fn meta(&self) -> &ItemMeta {
        &self.meta
    }
    pub fn status(&self) -> ItemStatus {
        S::STATUS
    }
}

impl<S: ItemState> Item<S> {
    /// The split (`train`, `validation`, `eval`) this item belongs to. Splitting changes no content and no proof.
    pub fn set_split(&mut self, split: Option<String>) {
        self.meta.split = split;
    }
}

impl<S: ItemState> fmt::Debug for Item<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Nunca imprime conteúdo.
        write!(f, "Item({}, {:?})", self.meta.id, S::STATUS)
    }
}

impl Item<Candidate> {
    pub fn new(meta: ItemMeta, raw: ItemContent) -> Self {
        Item {
            meta,
            state: Candidate { raw },
        }
    }
    /// O original (bruto): só para a tela de revisão lado a lado. Nunca vai para exportação.
    pub fn raw(&self) -> &ItemContent {
        &self.state.raw
    }
    /// Passo obrigatório de limpeza: o bruto é descartado do item.
    pub fn scrub(
        self,
        scrubber: &dyn Scrubber,
        ts_ns: Nanos,
    ) -> Result<Item<Scrubbed>, ScrubError> {
        let detectors = scrubber.detectors();
        if detectors.is_empty() {
            return Err(ScrubError::NoDetectors);
        }
        let (clean, redactions) = scrub_content(scrubber, self.state.raw);
        let report = ScrubReport {
            scrubber_version: scrubber.version(),
            detectors,
            redactions,
            ts_ns,
        };
        Ok(Item {
            meta: self.meta,
            state: Scrubbed { clean, report },
        })
    }
    pub fn reject(self, reason: &str) -> Item<Rejected> {
        Item {
            meta: self.meta,
            state: Rejected {
                reason: reason.to_owned(),
                clean: None,
                report: None,
            },
        }
    }
}

impl Item<Scrubbed> {
    pub fn content(&self) -> &ItemContent {
        &self.state.clean
    }
    /// A number the curation measured about the cleaned item (the similarity to its closest neighbour) written into
    /// its metadata. Only a fixed key and a number: no text can enter the item after the scrub this way.
    pub fn set_measure(&mut self, key: &'static str, value: f64) {
        if let (serde_json::Value::Object(m), Some(n)) = (&mut self.state.clean.metadata, serde_json::Number::from_f64(value)) {
            m.insert(key.to_owned(), serde_json::Value::Number(n));
        }
    }
    pub fn report(&self) -> &ScrubReport {
        &self.state.report
    }
    pub fn check_approvable(&self, taint: TaintDecision) -> Result<(), ApproveError> {
        if self.meta.is_tainted() && taint != TaintDecision::IncludeExplicitly {
            return Err(ApproveError::Tainted);
        }
        Ok(())
    }
    /// A única transição que produz `Approved`.
    pub fn approve(
        self,
        by: PersonApproval,
        taint: TaintDecision,
    ) -> Result<Item<Approved>, ApproveError> {
        self.check_approvable(taint)?;
        let tainted_override = self.meta.is_tainted();
        let _ = by.origin;
        Ok(Item {
            meta: self.meta,
            state: Approved {
                clean: self.state.clean,
                report: self.state.report,
                approved_by: by.approver,
                approved_ns: by.ts_ns,
                tainted_override,
            },
        })
    }
    /// The person edited the clean text in the review queue. The edit is scrubbed again (a person can paste an
    /// address in), the item stays `Scrubbed` (it still needs the approval) and the report counts both passes.
    /// Returns the item and the text it had before (the rejected side of a DPO pair).
    pub fn edit(
        self,
        scrubber: &dyn Scrubber,
        content: ItemContent,
        ts_ns: Nanos,
    ) -> Result<(Item<Scrubbed>, ItemContent), ScrubError> {
        let detectors = scrubber.detectors();
        if detectors.is_empty() {
            return Err(ScrubError::NoDetectors);
        }
        let (clean, n) = scrub_content(scrubber, content);
        let before = self.state.clean;
        let report = ScrubReport {
            scrubber_version: scrubber.version(),
            detectors,
            redactions: self.state.report.redactions + n,
            ts_ns,
        };
        Ok((
            Item {
                meta: self.meta,
                state: Scrubbed { clean, report },
            },
            before,
        ))
    }
    pub fn reject(self, reason: &str) -> Item<Rejected> {
        Item {
            meta: self.meta,
            state: Rejected {
                reason: reason.to_owned(),
                clean: Some(self.state.clean),
                report: Some(self.state.report),
            },
        }
    }
}

impl Item<Approved> {
    pub fn content(&self) -> &ItemContent {
        &self.state.clean
    }
    pub fn report(&self) -> &ScrubReport {
        &self.state.report
    }
    pub fn approved_by(&self) -> &str {
        &self.state.approved_by
    }
    pub fn approved_ns(&self) -> Nanos {
        self.state.approved_ns
    }
    /// The same approved item under another id (freezing an evaluation set copies items into a sealed version): the
    /// content, the scrub report and the approval travel with it unchanged.
    pub fn copy_as(&self, id: &str, split: Option<String>) -> Item<Approved> {
        let mut meta = self.meta.clone();
        meta.id = id.to_owned();
        meta.split = split;
        Item {
            meta,
            state: Approved {
                clean: self.state.clean.clone(),
                report: self.state.report.clone(),
                approved_by: self.state.approved_by.clone(),
                approved_ns: self.state.approved_ns,
                tainted_override: self.state.tainted_override,
            },
        }
    }
}

impl Item<Rejected> {
    pub fn reason(&self) -> &str {
        &self.state.reason
    }
}

/// Forma plana para o armazém e para a interface. **Não** é prova de nada: para voltar a um `Item<S>` tipado,
/// passe por [`Item::from_record`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ItemRecord {
    pub id: String,
    pub status: ItemStatus,
    /// Bruto se `Candidate`; limpo nos demais estados.
    pub input: String,
    pub expected_output: Option<String>,
    pub metadata: serde_json::Value,
    pub source_trace: Option<TraceId>,
    pub source_obs: Option<SpanId>,
    pub provenance: Provenance,
    pub taint: Taint,
    pub split: Option<String>,
    pub scrub_report: Option<ScrubReport>,
    pub approved_by: Option<String>,
    pub approved_ns: Option<Nanos>,
    pub tainted_override: bool,
    pub reject_reason: Option<String>,
}

impl<S: ItemState> Item<S> {
    fn base_record(&self, content: ItemContent) -> ItemRecord {
        ItemRecord {
            id: self.meta.id.clone(),
            status: S::STATUS,
            input: content.input,
            expected_output: content.expected_output,
            metadata: content.metadata,
            source_trace: self.meta.source_trace,
            source_obs: self.meta.source_obs,
            provenance: self.meta.provenance,
            taint: self.meta.taint,
            split: self.meta.split.clone(),
            scrub_report: None,
            approved_by: None,
            approved_ns: None,
            tainted_override: false,
            reject_reason: None,
        }
    }
}

impl Item<Candidate> {
    pub fn to_record(&self) -> ItemRecord {
        self.base_record(self.state.raw.clone())
    }
}
impl Item<Scrubbed> {
    pub fn to_record(&self) -> ItemRecord {
        let mut r = self.base_record(self.state.clean.clone());
        r.scrub_report = Some(self.state.report.clone());
        r
    }
}
impl Item<Approved> {
    pub fn to_record(&self) -> ItemRecord {
        let mut r = self.base_record(self.state.clean.clone());
        r.scrub_report = Some(self.state.report.clone());
        r.approved_by = Some(self.state.approved_by.clone());
        r.approved_ns = Some(self.state.approved_ns);
        r.tainted_override = self.state.tainted_override;
        r
    }
}
impl Item<Rejected> {
    pub fn to_record(&self) -> ItemRecord {
        let content = self.state.clean.clone().unwrap_or(ItemContent {
            input: String::new(),
            expected_output: None,
            metadata: serde_json::Value::Null,
        });
        let mut r = self.base_record(content);
        r.scrub_report = self.state.report.clone();
        r.reject_reason = Some(self.state.reason.clone());
        r
    }
}

fn meta_of(r: &ItemRecord) -> ItemMeta {
    ItemMeta {
        id: r.id.clone(),
        source_trace: r.source_trace,
        source_obs: r.source_obs,
        provenance: r.provenance,
        taint: r.taint,
        split: r.split.clone(),
    }
}

fn check_status(r: &ItemRecord, expected: ItemStatus) -> Result<(), RestoreError> {
    if r.status == expected {
        Ok(())
    } else {
        Err(RestoreError::WrongState {
            expected,
            found: r.status,
        })
    }
}

impl Item<Candidate> {
    pub fn from_record(r: ItemRecord) -> Result<Self, RestoreError> {
        check_status(&r, ItemStatus::Candidate)?;
        Ok(Item {
            meta: meta_of(&r),
            state: Candidate {
                raw: ItemContent {
                    input: r.input,
                    expected_output: r.expected_output,
                    metadata: r.metadata,
                },
            },
        })
    }
}

impl Item<Scrubbed> {
    pub fn from_record(r: ItemRecord) -> Result<Self, RestoreError> {
        check_status(&r, ItemStatus::Scrubbed)?;
        let report = r
            .scrub_report
            .clone()
            .ok_or(RestoreError::MissingProof("relatório de limpeza"))?;
        Ok(Item {
            meta: meta_of(&r),
            state: Scrubbed {
                clean: ItemContent {
                    input: r.input,
                    expected_output: r.expected_output,
                    metadata: r.metadata,
                },
                report,
            },
        })
    }
}

impl Item<Approved> {
    /// Revalida todas as provas; é a fronteira de confiança com o armazém.
    pub fn from_record(r: ItemRecord) -> Result<Self, RestoreError> {
        check_status(&r, ItemStatus::Approved)?;
        let report = r
            .scrub_report
            .clone()
            .ok_or(RestoreError::MissingProof("relatório de limpeza"))?;
        if report.detectors.is_empty() {
            return Err(RestoreError::MissingProof("detectores do limpador"));
        }
        let approved_by = r
            .approved_by
            .clone()
            .filter(|s| !s.trim().is_empty())
            .ok_or(RestoreError::MissingProof("aprovador"))?;
        let approved_ns = r
            .approved_ns
            .ok_or(RestoreError::MissingProof("hora da aprovação"))?;
        let meta = meta_of(&r);
        if meta.is_tainted() && !r.tainted_override {
            return Err(RestoreError::MissingProof("decisão explícita sobre taint"));
        }
        Ok(Item {
            meta,
            state: Approved {
                clean: ItemContent {
                    input: r.input,
                    expected_output: r.expected_output,
                    metadata: r.metadata,
                },
                report,
                approved_by,
                approved_ns,
                tainted_override: r.tainted_override,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Mask;
    impl Scrubber for Mask {
        fn version(&self) -> String {
            "teste-1".into()
        }
        fn detectors(&self) -> Vec<String> {
            vec!["email".into()]
        }
        fn scrub(&self, t: &str) -> (String, u32) {
            let n = t.matches("fulano@exemplo.com").count() as u32;
            (t.replace("fulano@exemplo.com", "<EMAIL_1>"), n)
        }
    }
    struct Nothing;
    impl Scrubber for Nothing {
        fn version(&self) -> String {
            "x".into()
        }
        fn detectors(&self) -> Vec<String> {
            vec![]
        }
        fn scrub(&self, t: &str) -> (String, u32) {
            (t.into(), 0)
        }
    }

    fn meta(p: Provenance, taint: Taint) -> ItemMeta {
        ItemMeta {
            id: "i1".into(),
            source_trace: None,
            source_obs: None,
            provenance: p,
            taint,
            split: None,
        }
    }
    fn content() -> ItemContent {
        ItemContent {
            input: "escreva para fulano@exemplo.com".into(),
            expected_output: Some("ok fulano@exemplo.com".into()),
            metadata: serde_json::Value::Null,
        }
    }
    fn person() -> PersonApproval {
        PersonApproval::for_tests("pessoa", 5, ApprovalOrigin::Ui).unwrap()
    }

    #[test]
    fn happy_path_scrubs_and_approves() {
        let c = Item::<Candidate>::new(meta(Provenance::User, Taint::NONE), content());
        let s = c.scrub(&Mask, 1).unwrap();
        assert_eq!(s.content().input, "escreva para <EMAIL_1>");
        assert_eq!(s.report().redactions, 2);
        let a = s.approve(person(), TaintDecision::Exclude).unwrap();
        assert_eq!(a.status(), ItemStatus::Approved);
        assert_eq!(a.approved_by(), "pessoa");
        assert!(!a.content().input.contains('@'));
        // O registro aprovado volta a ser Approved e nunca contém o bruto.
        let rec = a.to_record();
        assert!(Item::<Approved>::from_record(rec).is_ok());
    }

    #[test]
    fn scrubber_without_detectors_is_refused() {
        let c = Item::<Candidate>::new(meta(Provenance::User, Taint::NONE), content());
        assert_eq!(c.scrub(&Nothing, 1).unwrap_err(), ScrubError::NoDetectors);
    }

    #[test]
    fn approval_features_stay_where_they_belong() {
        // who may mint a PersonApproval is decided by Cargo features; check every manifest of the workspace
        let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let mut seen = 0;
        for e in std::fs::read_dir(crates).unwrap() {
            let dir = e.unwrap().path();
            let Ok(text) = std::fs::read_to_string(dir.join("Cargo.toml")) else { continue };
            let name = dir.file_name().unwrap().to_str().unwrap().to_owned();
            let mut section = String::new();
            for line in text.lines() {
                let t = line.trim();
                if t.starts_with('[') {
                    section = t.to_owned();
                    continue;
                }
                if !t.starts_with("train-core") {
                    continue;
                }
                seen += 1;
                let normal = section == "[dependencies]" || section.starts_with("[target");
                if t.contains("test-person") {
                    assert!(!normal, "{name}: test-person só em [dev-dependencies]");
                }
                if t.contains("person-ui") {
                    assert!(normal && name == "kalango-train-app", "{name}: person-ui só no app");
                }
                if t.contains("person-cli") {
                    assert!(normal && name == "train-cli", "{name}: person-cli só na CLI");
                }
            }
            // a crate's own feature may pass test-person on only in the app, as its own off-by-default `test-person`
            // (the capture harness builds with it; the production binary never does)
            if let Some(features) = text.split("[features]").nth(1) {
                let features = features.split("\n[").next().unwrap_or_default();
                for line in features.lines().map(str::trim) {
                    if line.contains("train-core/test-person") {
                        assert!(name == "kalango-train-app" && line.starts_with("test-person"), "{name}: {line}");
                    }
                    if line.starts_with("default") {
                        assert!(!line.contains("test-"), "{name}: um recurso de teste no padrão: {line}");
                    }
                }
            }
        }
        assert!(seen >= 6, "manifestos não encontrados ({seen})");
    }

    #[test]
    fn empty_approver_refused() {
        assert_eq!(
            PersonApproval::for_tests("  ", 1, ApprovalOrigin::Ui).unwrap_err(),
            ApproveError::EmptyApprover
        );
    }

    #[test]
    fn tainted_needs_explicit_decision() {
        for meta in [
            meta(Provenance::External(ExternalKind::Mail), Taint::NONE),
            meta(Provenance::Agent, Taint::of(ExternalKind::Web)),
        ] {
            let s = Item::<Candidate>::new(meta.clone(), content())
                .scrub(&Mask, 1)
                .unwrap();
            assert_eq!(
                s.check_approvable(TaintDecision::Exclude),
                Err(ApproveError::Tainted)
            );
            assert_eq!(
                s.approve(person(), TaintDecision::Exclude).unwrap_err(),
                ApproveError::Tainted
            );
            let s = Item::<Candidate>::new(meta, content())
                .scrub(&Mask, 1)
                .unwrap();
            let a = s
                .approve(person(), TaintDecision::IncludeExplicitly)
                .unwrap();
            assert!(a.to_record().tainted_override);
        }
    }

    #[test]
    fn forged_records_cannot_become_approved() {
        let c = Item::<Candidate>::new(meta(Provenance::User, Taint::NONE), content());
        let mut forged = c.to_record();
        forged.status = ItemStatus::Approved;
        // sem relatório, sem aprovador, sem hora: cada prova faltante é recusada
        assert!(matches!(
            Item::<Approved>::from_record(forged.clone()),
            Err(RestoreError::MissingProof(_))
        ));
        forged.scrub_report = Some(ScrubReport {
            scrubber_version: "x".into(),
            detectors: vec![],
            redactions: 0,
            ts_ns: 0,
        });
        assert!(Item::<Approved>::from_record(forged.clone()).is_err());
        forged.scrub_report.as_mut().unwrap().detectors = vec!["email".into()];
        assert!(Item::<Approved>::from_record(forged.clone()).is_err()); // sem aprovador
        forged.approved_by = Some("".into());
        forged.approved_ns = Some(1);
        assert!(Item::<Approved>::from_record(forged.clone()).is_err()); // aprovador vazio
        forged.approved_by = Some("pessoa".into());
        assert!(Item::<Approved>::from_record(forged.clone()).is_ok());
        // taint sem decisão explícita
        forged.taint = Taint::of(ExternalKind::Mail);
        assert!(Item::<Approved>::from_record(forged.clone()).is_err());
        forged.tainted_override = true;
        assert!(Item::<Approved>::from_record(forged).is_ok());
        // estado errado
        let c = Item::<Candidate>::new(meta(Provenance::User, Taint::NONE), content());
        assert!(matches!(
            Item::<Scrubbed>::from_record(c.to_record()),
            Err(RestoreError::WrongState { .. })
        ));
    }

    #[test]
    fn metadata_strings_are_scrubbed_with_the_item() {
        let raw = ItemContent {
            input: "a".into(),
            expected_output: None,
            metadata: serde_json::json!({"rejected": "fale com fulano@exemplo.com", "n": 3, "l": ["fulano@exemplo.com"]}),
        };
        let s = Item::<Candidate>::new(meta(Provenance::User, Taint::NONE), raw).scrub(&Mask, 1).unwrap();
        assert_eq!(s.content().metadata["rejected"], "fale com <EMAIL_1>");
        assert_eq!(s.content().metadata["l"][0], "<EMAIL_1>");
        assert_eq!(s.content().metadata["n"], 3);
        assert_eq!(s.report().redactions, 2);
    }

    #[test]
    fn an_edit_is_scrubbed_again_and_stays_waiting_for_the_person() {
        let s = Item::<Candidate>::new(meta(Provenance::User, Taint::NONE), content()).scrub(&Mask, 1).unwrap();
        let edited = ItemContent {
            input: s.content().input.clone(),
            expected_output: Some("melhor: fulano@exemplo.com".into()),
            metadata: serde_json::Value::Null,
        };
        let (s, before) = s.edit(&Mask, edited, 2).unwrap();
        assert_eq!(s.status(), ItemStatus::Scrubbed);
        assert_eq!(s.content().expected_output.as_deref(), Some("melhor: <EMAIL_1>"));
        assert_eq!(before.expected_output.as_deref(), Some("ok <EMAIL_1>"));
        assert_eq!(s.report().redactions, 3);
        let a = s.approve(person(), TaintDecision::Exclude).unwrap();
        let copy = a.copy_as("i2", Some("eval".into()));
        assert_eq!(copy.meta().id, "i2");
        assert_eq!(copy.approved_by(), "pessoa");
        assert!(Item::<Approved>::from_record(copy.to_record()).is_ok());
    }

    #[test]
    fn rejected_never_keeps_raw() {
        let c = Item::<Candidate>::new(meta(Provenance::User, Taint::NONE), content());
        let r = c.reject("ruim");
        assert_eq!(r.to_record().input, "");
        assert_eq!(r.reason(), "ruim");
    }

    #[test]
    fn debug_never_prints_content() {
        let c = Item::<Candidate>::new(meta(Provenance::User, Taint::NONE), content());
        assert!(!format!("{c:?}").contains("exemplo"));
    }

    // Propriedade: para entradas variadas, o item aprovado nunca contém o padrão detectado.
    #[test]
    fn property_approved_contains_no_detected_pattern() {
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..500 {
            let mut text = String::new();
            for _ in 0..(next() % 8) {
                match next() % 3 {
                    0 => text.push_str("fulano@exemplo.com"),
                    1 => text.push_str(" palavra "),
                    _ => text.push((b'a' + (next() % 26) as u8) as char),
                }
            }
            let c = ItemContent {
                input: text,
                expected_output: None,
                metadata: serde_json::Value::Null,
            };
            let a = Item::<Candidate>::new(meta(Provenance::User, Taint::NONE), c)
                .scrub(&Mask, 1)
                .unwrap()
                .approve(person(), TaintDecision::Exclude)
                .unwrap();
            assert!(!a.content().input.contains("fulano@exemplo.com"));
        }
    }
}
