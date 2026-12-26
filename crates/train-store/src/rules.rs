//! Regras de coleta: quais procedências viram candidatos, o que vira candidato e os limiares. Vivem em `config.json`
//! (campo `collection`), junto da retenção, e **só a pessoa as escreve**: a única porta de escrita é
//! [`crate::config::Config::save`], que exige uma [`PersonApproval`]. Ligar "conteúdo de fora" grava quem ligou e
//! quando; um `config.json` com `external: true` sem esse registro é lido como desligado (conservador: quem só
//! editou o arquivo não liga conteúdo de fora). Mesmo ligado, o item de fora continua exigindo a decisão explícita
//! (`TaintDecision::IncludeExplicitly`) na hora de aprovar: a regra só o deixa virar candidato.

use serde::{Deserialize, Serialize};
use train_core::privacy::PersonApproval;
use train_core::Provenance;
use train_core::Taint;

/// Quais procedências entram. `user` = conversa direta com a pessoa; `system` = o agente e as ferramentas locais do
/// próprio sistema; `edited` = respostas que a pessoa editou; `external` = e-mail, web, arquivos de terceiros.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Include {
    pub user: bool,
    pub system: bool,
    pub edited: bool,
    pub external: bool,
}

impl Default for Include {
    fn default() -> Self {
        Include {
            user: true,
            system: true,
            edited: true,
            external: false,
        }
    }
}

/// O que vira candidato.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CandidateKinds {
    pub approved_tool_calls: bool,
    pub edited_answers: bool,
    pub approvals_and_refusals: bool,
}

impl Default for CandidateKinds {
    fn default() -> Self {
        CandidateKinds {
            approved_tool_calls: true,
            edited_answers: true,
            approvals_and_refusals: false,
        }
    }
}

/// Limiares de 0 a 1.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Thresholds {
    /// Similaridade a partir da qual um candidato é tratado como duplicata.
    pub duplicate: f64,
    /// Qualidade mínima para entrar na fila.
    pub quality: f64,
}

impl Default for Thresholds {
    fn default() -> Self {
        Thresholds {
            duplicate: 0.92,
            quality: 0.60,
        }
    }
}

/// Quem ligou "conteúdo de fora", e quando.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Allowed {
    pub by: String,
    pub ts_ns: i64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CollectionRules {
    pub include: Include,
    pub candidates: CandidateKinds,
    pub thresholds: Thresholds,
    pub external_allowed_by: Option<Allowed>,
}

/// Por que um item não entra.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Excluded {
    /// Conteúdo de fora (ou de origem desconhecida) com a regra desligada.
    External,
    UserOff,
    SystemOff,
    EditedOff,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Include,
    Exclude(Excluded),
}

impl CollectionRules {
    /// O que se aceita de um arquivo: `external` sem registro de quem ligou vira desligado, limiares fora de 0..1 (ou
    /// NaN) voltam ao padrão.
    pub fn sanitized(mut self) -> Self {
        if self.include.external && self.external_allowed_by.is_none() {
            self.include.external = false;
        }
        if !self.include.external {
            self.external_allowed_by = None;
        }
        let d = Thresholds::default();
        let ok = |v: f64| (0.0..=1.0).contains(&v);
        if !ok(self.thresholds.duplicate) {
            self.thresholds.duplicate = d.duplicate;
        }
        if !ok(self.thresholds.quality) {
            self.thresholds.quality = d.quality;
        }
        self
    }

    /// Liga ou desliga conteúdo de fora. Só com uma ação explícita da pessoa (o registro de quem e quando vai junto).
    pub fn set_external(&mut self, on: bool, who: &PersonApproval) {
        self.include.external = on;
        self.external_allowed_by = on.then(|| Allowed {
            by: who.approver().to_owned(),
            ts_ns: who.ts_ns(),
        });
    }

    /// Uma procedência entra como candidato? Conteúdo de fora (taint ou procedência externa) e origem desconhecida só
    /// entram com a regra ligada; `edited` diz que a pessoa editou a resposta.
    pub fn verdict(&self, provenance: Provenance, taint: Taint, edited: bool) -> Verdict {
        let outside = !taint.is_empty() || provenance.is_external() || provenance == Provenance::Unknown;
        if outside {
            return if self.include.external && self.external_allowed_by.is_some() {
                Verdict::Include
            } else {
                Verdict::Exclude(Excluded::External)
            };
        }
        if edited && !self.include.edited {
            return Verdict::Exclude(Excluded::EditedOff);
        }
        match provenance {
            Provenance::User if !self.include.user => Verdict::Exclude(Excluded::UserOff),
            Provenance::Agent | Provenance::ToolLocal if !self.include.system => {
                Verdict::Exclude(Excluded::SystemOff)
            }
            _ => Verdict::Include,
        }
    }
}
