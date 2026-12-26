//! Modelo de dados dos rastros (seção 4 do plano), no vocabulário do Langfuse.

use crate::{ids::*, provenance::*, time::Nanos};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize, Hash)]
#[serde(rename_all = "UPPERCASE")]
pub enum ObsKind {
    Span,
    Generation,
    Event,
    Tool,
    Agent,
}

impl ObsKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Span => "SPAN",
            Self::Generation => "GENERATION",
            Self::Event => "EVENT",
            Self::Tool => "TOOL",
            Self::Agent => "AGENT",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "SPAN" => Self::Span,
            "GENERATION" => Self::Generation,
            "EVENT" => Self::Event,
            "TOOL" => Self::Tool,
            "AGENT" => Self::Agent,
            _ => return None,
        })
    }
    pub fn code(self) -> i64 {
        self as i64
    }
    pub fn from_code(c: i64) -> Self {
        match c {
            1 => Self::Generation,
            2 => Self::Event,
            3 => Self::Tool,
            4 => Self::Agent,
            _ => Self::Span,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize, Hash)]
#[serde(rename_all = "UPPERCASE")]
pub enum Level {
    Default,
    Warning,
    Error,
}

impl Level {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Default => "DEFAULT",
            Self::Warning => "WARNING",
            Self::Error => "ERROR",
        }
    }
    pub fn parse(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "warning" | "warn" => Self::Warning,
            "error" | "err" => Self::Error,
            _ => Self::Default,
        }
    }
    pub fn code(self) -> i64 {
        self as i64
    }
    pub fn from_code(c: i64) -> Self {
        match c {
            1 => Self::Warning,
            2 => Self::Error,
            _ => Self::Default,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Approval {
    None,
    Asked,
    Approved,
    Denied,
}

impl Approval {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Asked => "asked",
            Self::Approved => "approved",
            Self::Denied => "denied",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "none" => Self::None,
            "asked" => Self::Asked,
            "approved" => Self::Approved,
            "denied" => Self::Denied,
            _ => return None,
        })
    }
}

/// Where a span is. A span that started and has no end yet has `end_ns == start_ns`: read this, not the zero duration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpanState {
    #[default]
    Ended,
    Open,
    /// It started and will never end: its process ended (or went silent) first.
    Interrupted,
}

impl SpanState {
    pub fn code(self) -> i64 {
        match self {
            Self::Ended => 0,
            Self::Open => 1,
            Self::Interrupted => 2,
        }
    }
    pub fn from_code(c: i64) -> Self {
        match c {
            1 => Self::Open,
            2 => Self::Interrupted,
            _ => Self::Ended,
        }
    }
    pub fn is_ended(&self) -> bool {
        *self == Self::Ended
    }
}

/// Uma observação (span, geração, evento ou chamada de ferramenta) de um rastro.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Observation {
    pub id: SpanId,
    pub trace_id: TraceId,
    pub parent_id: Option<SpanId>,
    pub kind: ObsKind,
    pub name: String,
    pub start_ns: Nanos,
    pub end_ns: Nanos,
    pub model: Option<String>,
    pub model_params: Option<serde_json::Value>,
    pub input: Option<String>,
    pub output: Option<String>,
    pub usage_in: i64,
    pub usage_out: i64,
    pub cost: f64,
    pub level: Level,
    pub status_message: Option<String>,
    pub finish_reason: Option<String>,
    pub prompt_name: Option<String>,
    pub prompt_version: Option<i64>,
    pub tool_name: Option<String>,
    pub tool_level: Option<String>,
    pub tool_read_only: Option<bool>,
    pub approval: Option<Approval>,
    pub provenance: Provenance,
    pub taint: Taint,
    pub metadata: serde_json::Value,
    /// Id (alias) da chamada de ferramenta, para ligar o resultado na entrada de uma chamada de modelo ao span da
    /// ferramenta. Só ids que passam em [`is_tool_call_id`].
    #[serde(default)]
    pub tool_call_id: Option<String>,
    /// Só na raiz: o taint que a PRÓPRIA raiz introduz (procedência dela e das mensagens de entrada dela, por
    /// exemplo um pedido colado de uma página web). Vale para todo filho que começa nela ou depois. `taint` na raiz é
    /// o resumo (a união declarada do turno) e **não** desce para os filhos.
    #[serde(default)]
    pub intro_taint: Taint,
    /// Finished spans (nearly all) leave it out of the JSON.
    #[serde(default, skip_serializing_if = "SpanState::is_ended")]
    pub state: SpanState,
}

/// Faixas de tamanho aceitas em `*.length_bucket`: exatamente as quatro que o emissor (rastros-train) manda. Fica no
/// núcleo porque a ingestão e a exportação validam contra o mesmo conjunto.
pub const LENGTH_BUCKETS: &[&str] = &["<64", "<1KiB", "<64KiB", ">=64KiB"];

/// Um id de chamada de ferramenta aceito: o alias do emissor `call_` + 16 hex minúsculos, ou um id curto
/// (até 20 caracteres de `[A-Za-z0-9_.:-]`). Ids crus longos (parecem credenciais) não passam.
pub fn is_tool_call_id(s: &str) -> bool {
    let alias = s.strip_prefix("call_").is_some_and(|h| {
        h.len() == 16
            && h.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    });
    let short = !s.is_empty()
        && s.len() <= 20
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'-'));
    alias || short
}

impl Observation {
    pub fn new(trace_id: TraceId, id: SpanId, kind: ObsKind, name: impl Into<String>) -> Self {
        Self {
            id,
            trace_id,
            parent_id: None,
            kind,
            name: name.into(),
            start_ns: 0,
            end_ns: 0,
            model: None,
            model_params: None,
            input: None,
            output: None,
            usage_in: 0,
            usage_out: 0,
            cost: 0.0,
            level: Level::Default,
            status_message: None,
            finish_reason: None,
            prompt_name: None,
            prompt_version: None,
            tool_name: None,
            tool_level: None,
            tool_read_only: None,
            approval: None,
            provenance: Provenance::Unknown,
            taint: Taint::NONE,
            metadata: serde_json::Value::Null,
            tool_call_id: None,
            intro_taint: Taint::NONE,
            state: SpanState::Ended,
        }
    }
    /// `read`/`write`, **derivado de `tool_read_only`** (nunca do nível do agente, que é outra coisa).
    pub fn access(&self) -> Option<&'static str> {
        self.tool_read_only
            .map(|ro| if ro { "read" } else { "write" })
    }
    pub fn duration_ns(&self) -> i64 {
        self.end_ns.saturating_sub(self.start_ns).max(0)
    }
}

/// Um rastro = um turno do agente (span raiz e descendentes).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Trace {
    pub id: TraceId,
    pub name: String,
    pub session_id: Option<String>,
    pub user_id: Option<String>,
    pub agent_id: Option<String>,
    pub start_ns: Nanos,
    pub end_ns: Nanos,
    pub input: Option<String>,
    pub output: Option<String>,
    pub metadata: serde_json::Value,
    pub tags: Vec<String>,
    pub provenance: Provenance,
    pub taint: Taint,
    pub release: Option<String>,
    pub version: Option<String>,
}

impl Trace {
    pub fn new(id: TraceId, name: impl Into<String>) -> Self {
        Self {
            id,
            name: name.into(),
            session_id: None,
            user_id: None,
            agent_id: None,
            start_ns: 0,
            end_ns: 0,
            input: None,
            output: None,
            metadata: serde_json::Value::Null,
            tags: Vec::new(),
            provenance: Provenance::Unknown,
            taint: Taint::NONE,
            release: None,
            version: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ScoreValue {
    Num(f64),
    Bool(bool),
    Cat(String),
}

impl ScoreValue {
    /// Valor numérico usado nos filtros (bool = 0/1, categórico = None).
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(v) => Some(*v),
            Self::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            Self::Cat(_) => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ScoreSource {
    Api,
    Eval,
    Annotation,
    Signal,
    /// Veio de um arquivo importado: nunca é confundida com pontuação da pessoa.
    Imported,
}

impl ScoreSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Api => "API",
            Self::Eval => "EVAL",
            Self::Annotation => "ANNOTATION",
            Self::Signal => "SIGNAL",
            Self::Imported => "IMPORTED",
        }
    }
    pub fn parse(s: &str) -> Self {
        match s {
            "EVAL" => Self::Eval,
            "ANNOTATION" => Self::Annotation,
            "SIGNAL" => Self::Signal,
            "IMPORTED" => Self::Imported,
            _ => Self::Api,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Score {
    pub id: String,
    pub trace_id: TraceId,
    pub observation_id: Option<SpanId>,
    pub name: String,
    pub value: ScoreValue,
    pub source: ScoreSource,
    pub comment: Option<String>,
    pub ts_ns: Nanos,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Session {
    pub id: String,
    pub first_ns: Nanos,
    pub last_ns: Nanos,
    pub trace_count: i64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetKind {
    Sft,
    Dpo,
    Kto,
    Tool,
    Retrieval,
    Grpo,
    Eval,
}

impl DatasetKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sft => "sft",
            Self::Dpo => "dpo",
            Self::Kto => "kto",
            Self::Tool => "tool",
            Self::Retrieval => "retrieval",
            Self::Grpo => "grpo",
            Self::Eval => "eval",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "sft" => Self::Sft,
            "dpo" => Self::Dpo,
            "kto" => Self::Kto,
            "tool" => Self::Tool,
            "retrieval" => Self::Retrieval,
            "grpo" => Self::Grpo,
            "eval" => Self::Eval,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Dataset {
    pub id: i64,
    pub name: String,
    pub kind: DatasetKind,
    pub description: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DatasetVersion {
    pub id: i64,
    pub dataset_id: i64,
    pub n: i64,
    pub content_hash: Option<String>,
    pub sealed: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptType {
    Text,
    Chat,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Prompt {
    pub name: String,
    pub version: i64,
    pub kind: PromptType,
    pub body: String,
    pub labels: Vec<String>,
    pub config: serde_json::Value,
}
