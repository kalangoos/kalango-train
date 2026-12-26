//! `config.json` na pasta de dados (opcional): retenção e indexação de conteúdo.

use crate::rules::{CandidateKinds, CollectionRules, Include};
use crate::{RetentionPolicy, StoreOptions};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::ErrorKind;
use std::path::Path;
use train_core::privacy::PersonApproval;

struct Unreadable;

fn kept(n: u32) -> String {
    format!("config-antigo-{n}.json")
}

/// Onde o modelo tem um objeto, o arquivo também tem um. O que falta ou sobra não conta.
fn same_shape(given: &Value, model: &Value) -> bool {
    let Value::Object(model) = model else {
        return true;
    };
    let Value::Object(given) = given else {
        return false;
    };
    model
        .iter()
        .all(|(key, m)| given.get(key).is_none_or(|g| same_shape(g, m)))
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub retention: RetentionPolicy,
    /// Indexa entradas/saídas no FTS (desligado por padrão).
    pub index_content: bool,
    /// Regras de coleta (quais procedências viram candidatos); só a pessoa as escreve.
    pub collection: CollectionRules,
    /// Como o treino vai usar a GPU e a rede (Ajustes › GPU e recursos, Privacidade e rede).
    pub training: TrainingPolicy,
}

/// As escolhas da pessoa para o treino (fase P3). Hoje o compositor e a fila da janela leem só `vram_cap_percent`; o
/// resto ainda não tem efeito. Os padrões são os do desenho.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainingPolicy {
    /// Ceder a GPU a jogos e vídeo: o treino pausa e retoma sozinho.
    pub yield_gpu: bool,
    /// Minutos de ociosidade antes de retomar.
    pub idle_minutes: u32,
    /// Só treinar ligado na tomada.
    pub only_on_ac: bool,
    /// Teto de VRAM, em % da memória livre (10 a 100).
    pub vram_cap_percent: u32,
    /// Mandar as curvas para rastreadores externos (Trackio, W&B).
    pub external_tracking: bool,
    /// Baixar modelos e conjuntos do Hugging Face, um a um, com consentimento.
    pub downloads_with_consent: bool,
}

impl Default for TrainingPolicy {
    fn default() -> Self {
        Self {
            yield_gpu: true,
            idle_minutes: 3,
            only_on_ac: true,
            vram_cap_percent: 90,
            external_tracking: false,
            downloads_with_consent: true,
        }
    }
}

impl Config {
    /// Ausente = padrões; presente e ilegível = [`Config::strict`]. Nunca falha: a coleta não pode parar por causa de um
    /// arquivo de configuração.
    pub fn load(dir: &Path) -> Self {
        Self::read(dir).unwrap_or_else(|_| Self::strict())
    }

    /// Há um `config.json`, e o que a pessoa escolheu nele não se sabe.
    pub fn unreadable(dir: &Path) -> bool {
        Self::read(dir).is_err()
    }

    fn read(dir: &Path) -> Result<Self, Unreadable> {
        let path = dir.join("config.json");
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            // um link para lugar nenhum também dá "não existe", mas alguma coisa está lá
            Err(e) if e.kind() == ErrorKind::NotFound && path.symlink_metadata().is_err() => {
                return Ok(Self::default())
            }
            Err(_) => return Err(Unreadable),
        };
        let mut c: Config = serde_json::from_slice(&bytes).map_err(|_| Unreadable)?;
        // o serde aceita uma lista no lugar de um objeto: `[]` viraria os padrões sem ninguém saber
        let given = serde_json::from_slice(&bytes).map_err(|_| Unreadable)?;
        let model = serde_json::to_value(Self::default()).map_err(|_| Unreadable)?;
        if !same_shape(&given, &model) {
            return Err(Unreadable);
        }
        c.collection = c.collection.sanitized();
        Ok(c)
    }

    /// O que vale enquanto o arquivo não pode ser lido: onde o ajuste protege a pessoa, o valor mais fechado, porque ela
    /// pode ter fechado o que o padrão abre. A retenção mostra os padrões, mas não apaga ([`crate::Store::run_retention_of`]).
    pub fn strict() -> Self {
        Self {
            index_content: false,
            collection: CollectionRules {
                include: Include {
                    user: false,
                    system: false,
                    edited: false,
                    external: false,
                },
                candidates: CandidateKinds {
                    approved_tool_calls: false,
                    edited_answers: false,
                    approvals_and_refusals: false,
                },
                external_allowed_by: None,
                ..CollectionRules::default()
            },
            training: TrainingPolicy {
                yield_gpu: true,
                only_on_ac: true,
                external_tracking: false,
                downloads_with_consent: false,
                ..TrainingPolicy::default()
            },
            ..Self::default()
        }
    }

    /// O nome com que o arquivo ilegível fica guardado quando a pessoa salvar: o primeiro livre.
    pub fn kept_name(dir: &Path) -> String {
        (1u32..)
            .map(kept)
            .find(|n| dir.join(n).symlink_metadata().is_err())
            .unwrap_or_default()
    }

    /// Guarda o arquivo ilegível ao lado, sem nunca passar por cima de outro: o link falha se o nome já existe.
    fn keep_unreadable(dir: &Path) -> std::io::Result<()> {
        for n in 1u32.. {
            match std::fs::hard_link(dir.join("config.json"), dir.join(kept(n))) {
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
                end => return end,
            }
        }
        Ok(())
    }

    pub fn store_options(&self) -> StoreOptions {
        StoreOptions {
            index_content: self.index_content,
            read_only: false,
        }
    }

    /// Grava a configuração. Só a pessoa escreve (retenção, regras de coleta): sem uma ação explícita dela não há
    /// como chamar. A gravação é atômica e o arquivo é 0600. Um arquivo ilegível é guardado antes, e sem isso nada é
    /// gravado: pode ser a única cópia do que ela escolheu.
    pub fn save(&self, dir: &Path, _by: &PersonApproval) -> crate::Result<()> {
        use std::io::Write;
        let p = dir.join("config.json");
        let text = serde_json::to_string_pretty(self)?;
        // um nome que ninguém tinha: nada é apagado para abrir lugar
        let tmp = dir.join(format!("config.json.tmp-{}-{}", std::process::id(), train_core::time::now_ns()));
        let mut f = crate::paths::create_private_output(&tmp)?;
        let done = f.write_all(text.as_bytes()).and_then(|_| f.sync_all()).map_err(crate::StoreError::from).and_then(|_| {
            if Self::unreadable(dir) {
                Self::keep_unreadable(dir)?;
            }
            Ok(std::fs::rename(&tmp, &p)?)
        });
        if done.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        done
    }
}
