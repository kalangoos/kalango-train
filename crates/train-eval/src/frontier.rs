//! Frontier models as **judge** (grading what the local LFM3 answered in tests and evaluations) and **teacher**
//! (answers whose traces become distillation candidates for Kalango Train). The product never runs on them: the
//! agents stay on the local LFM3.
//!
//! Rules (user, 2026-12-17):
//! - Providers: OpenRouter, Anthropic, Gemini, OpenAI.
//! - Keys come **only** from `~/.config/kalango/fronteira.env` (the person fills it; chmod 600). Nothing here creates
//!   a key, reads one from another place, prints one, or puts one in an error or a log ([`ApiKey`] has no `Display`
//!   and its `Debug` is a placeholder; the file is refused if others can read it).
//! - **Only synthetic or test data goes to the cloud.** A request can only be built from a [`SyntheticCase`], which
//!   only exists for cases from a versioned suite marked synthetic; nothing converts a trace or a dataset item into
//!   one. Before sending, the whole body passes the personal-data detectors: any hit refuses the request.
//! - Every verdict records the provider, the exact model id the API answered with and the hash of the request.
//! - Without a key, the live tests are **skipped loudly** (reported as ignored with the reason), never passed.

use crate::suite::Case;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;
use train_curate::text::sha256_hex;
use train_curate::PiiScrubber;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Provider {
    OpenRouter,
    Anthropic,
    Gemini,
    OpenAi,
}

impl Provider {
    pub const ALL: [Provider; 4] = [Provider::OpenRouter, Provider::Anthropic, Provider::Gemini, Provider::OpenAi];

    pub fn name(self) -> &'static str {
        match self {
            Provider::OpenRouter => "openrouter",
            Provider::Anthropic => "anthropic",
            Provider::Gemini => "gemini",
            Provider::OpenAi => "openai",
        }
    }
    /// The variable in `fronteira.env` that holds the key.
    pub fn key_var(self) -> &'static str {
        match self {
            Provider::OpenRouter => "OPENROUTER_API_KEY",
            Provider::Anthropic => "ANTHROPIC_API_KEY",
            Provider::Gemini => "GEMINI_API_KEY",
            Provider::OpenAi => "OPENAI_API_KEY",
        }
    }
    /// The optional variable that picks the model (`ANTHROPIC_MODEL=…`).
    pub fn model_var(self) -> &'static str {
        match self {
            Provider::OpenRouter => "OPENROUTER_MODEL",
            Provider::Anthropic => "ANTHROPIC_MODEL",
            Provider::Gemini => "GEMINI_MODEL",
            Provider::OpenAi => "OPENAI_MODEL",
        }
    }
    /// Default model when the file names none. Only the Anthropic id was checked against current documentation
    /// (2026-12-18); the others are best guesses: set `*_MODEL` in the file. The verdict records the id the API
    /// actually answered with, not this one.
    pub fn default_model(self) -> &'static str {
        match self {
            Provider::OpenRouter => "anthropic/claude-opus-5.5",
            Provider::Anthropic => "claude-opus-5-5",
            Provider::Gemini => "gemini-2.5-pro",
            Provider::OpenAi => "gpt-5",
        }
    }
}

/// An API key. No `Display`, no `Serialize`, no `Clone`; `Debug` never shows it.
pub struct ApiKey(String);

impl std::fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ApiKey(<oculta>)")
    }
}

impl ApiKey {
    fn expose(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, thiserror::Error)]
pub enum FrontierError {
    #[error("o arquivo de chaves {0} pode ser lido por outras pessoas (permissões {1:o}); rode chmod 600")]
    InsecureKeys(PathBuf, u32),
    #[error("sem chave para {0}: preencha {1} em ~/.config/kalango/fronteira.env")]
    NoKey(&'static str, &'static str),
    #[error("recusado: o pedido para a nuvem contém algo com cara de dado pessoal ({0}); só dados sintéticos saem")]
    PersonalData(String),
    #[error("o caso {0:?} não é sintético: não vai para a nuvem")]
    NotSynthetic(String),
    #[error("a suíte {0} não está na lista das que podem ir para a nuvem (arquivos do repositório, conferidos pelo SHA-256)")]
    SuiteNotAllowed(String),
    #[error("{provider}: HTTP {status}: {body}")]
    Http { provider: &'static str, status: u16, body: String },
    #[error("{0}: rede: {1}")]
    Transport(&'static str, String),
    #[error("{0}: resposta ilegível: {1}")]
    BadResponse(&'static str, String),
    #[error("{0}: o modelo recusou responder")]
    Refused(&'static str),
    #[error("o modelo {0} não é o de fábrica provado pelos bytes ({1}): as respostas dele não vão para a nuvem; a nota fica local (ferramenta e argumentos contra o esperado)")]
    NotCloudSafe(String, String),
}

/// The configured providers (key + model), read from the keys file.
#[derive(Debug, Default)]
pub struct Keys {
    entries: BTreeMap<Provider, (ApiKey, String)>,
}

/// `~/.config/kalango/fronteira.env` (the only place keys come from).
pub fn keys_path() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config/kalango/fronteira.env"))
}

fn parse_env(text: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").unwrap_or(line);
        let Some((k, v)) = line.split_once('=') else { continue };
        let v = v.trim();
        let v = v
            .strip_prefix('"')
            .and_then(|x| x.strip_suffix('"'))
            .or_else(|| v.strip_prefix('\'').and_then(|x| x.strip_suffix('\'')))
            .unwrap_or(v);
        out.insert(k.trim().to_owned(), v.to_owned());
    }
    out
}

impl Keys {
    /// Reads the person's keys file. A missing file means no provider; a file readable by others is refused.
    pub fn load() -> Result<Keys, FrontierError> {
        match keys_path() {
            Some(p) => Keys::from_file(&p),
            None => Ok(Keys::default()),
        }
    }

    /// Reads a keys file in the same format (used by `load`, and by unit tests with invented content).
    pub fn from_file(path: &Path) -> Result<Keys, FrontierError> {
        use std::os::unix::fs::MetadataExt;
        let Ok(md) = std::fs::metadata(path) else { return Ok(Keys::default()) };
        let mode = md.mode() & 0o777;
        // any bit for the group or for others is refused (0640, 0604, 0644 …), and the file must be the person's own
        // SAFETY: getuid has no preconditions
        if mode & 0o077 != 0 || md.uid() != unsafe { libc::getuid() } {
            return Err(FrontierError::InsecureKeys(path.to_path_buf(), mode));
        }
        let text = std::fs::read_to_string(path).unwrap_or_default();
        let vars = parse_env(&text);
        let mut entries = BTreeMap::new();
        for p in Provider::ALL {
            let key = vars.get(p.key_var()).map(|s| s.trim()).unwrap_or("");
            if key.is_empty() {
                continue;
            }
            let model = vars
                .get(p.model_var())
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .unwrap_or(p.default_model())
                .to_owned();
            entries.insert(p, (ApiKey(key.to_owned()), model));
        }
        Ok(Keys { entries })
    }

    pub fn available(&self) -> Vec<Provider> {
        self.entries.keys().copied().collect()
    }

    pub fn has(&self, p: Provider) -> bool {
        self.entries.contains_key(&p)
    }

    pub fn model(&self, p: Provider) -> Option<&str> {
        self.entries.get(&p).map(|(_, m)| m.as_str())
    }

    pub fn client(&self, p: Provider) -> Result<Client<'_>, FrontierError> {
        let (key, model) = self.entries.get(&p).ok_or(FrontierError::NoKey(p.name(), p.key_var()))?;
        Ok(Client { provider: p, key, model: model.clone(), timeout: Duration::from_secs(180), url_override: None })
    }
}

/// A case that may go to the cloud: built only from a suite case marked synthetic.
#[derive(Clone, Debug)]
pub struct SyntheticCase {
    suite: String,
    case: Case,
}

/// The only suites whose cases may go to a cloud provider: files of this repository (`testes/avaliacao/`), written
/// by hand with invented content, each pinned by its SHA-256. "synthetic": true inside a file is a claim; this list is
/// the gate. Changing a suite means reviewing it and updating its hash here.
pub const CLOUD_SUITES: &[(&str, &str)] = &[
    ("ferramentas-1.jsonl", "b73d6b55d5ee1336b021848f0fb589e92cb4409681795acd9605fb491c0b7cc3"),
    ("ferramentas-2.jsonl", "fae609eea88d810941c7b73543ba1192046c7580bb0874506ab317e1b199de96"),
    // prompts for the teacher (distillation), not an evaluation
    ("destilacao-1.jsonl", "268256b16eeab73eead3b3372c047e0182125a1f8eb3a5c050fd73a80002f8e2"),
];

/// Loads a suite for the cloud: it must be one of [`CLOUD_SUITES`], in the repository's suites folder (after
/// resolving links), with the pinned content; the bytes hashed are the bytes parsed. Every case must also say it is
/// synthetic, and each request is still checked by [`guard_outbound`] before it leaves.
pub fn load_cloud_suite(path: &Path) -> Result<Vec<SyntheticCase>, FrontierError> {
    load_cloud_suite_from(path, crate::suites_dir(), CLOUD_SUITES)
}

fn load_cloud_suite_from(path: &Path, suites: &Path, allowed: &[(&str, &str)]) -> Result<Vec<SyntheticCase>, FrontierError> {
    let refuse = || FrontierError::SuiteNotAllowed(path.display().to_string());
    let real = std::fs::canonicalize(path).map_err(|_| refuse())?;
    let dir = std::fs::canonicalize(suites).map_err(|_| refuse())?;
    if real.parent() != Some(dir.as_path()) {
        return Err(refuse());
    }
    let name = real.file_name().and_then(|n| n.to_str()).ok_or_else(refuse)?;
    let pinned = allowed.iter().find(|(n, _)| *n == name).map(|(_, h)| *h).ok_or_else(refuse)?;
    let bytes = std::fs::read(&real).map_err(|_| refuse())?;
    if sha256_hex(&bytes) != pinned {
        return Err(refuse());
    }
    let text = String::from_utf8(bytes).map_err(|_| refuse())?;
    let suite = name.trim_end_matches(".jsonl");
    crate::suite::parse(&real, &text)
        .map_err(|_| refuse())?
        .iter()
        .map(|c| SyntheticCase::new(suite, c))
        .collect()
}

impl SyntheticCase {
    /// Only through [`load_cloud_suite`].
    fn new(suite: &str, case: &Case) -> Result<SyntheticCase, FrontierError> {
        if !case.synthetic {
            return Err(FrontierError::NotSynthetic(case.id.clone()));
        }
        Ok(SyntheticCase { suite: suite.to_owned(), case: case.clone() })
    }
    pub fn case(&self) -> &Case {
        &self.case
    }
    pub fn suite(&self) -> &str {
        &self.suite
    }
}

/// What one chat request carries, provider-neutral.
#[derive(Clone, Debug, PartialEq)]
pub struct ChatRequest {
    pub system: String,
    pub user: String,
    pub max_tokens: u32,
}

/// The answer and the exact model that produced it.
#[derive(Clone, Debug, PartialEq)]
pub struct ChatAnswer {
    pub text: String,
    pub model_id: String,
}

pub struct Client<'k> {
    provider: Provider,
    key: &'k ApiKey,
    model: String,
    timeout: Duration,
    /// Tests only: send to this URL instead of the provider's (a closed local port), to prove the guard runs first.
    url_override: Option<String>,
}

/// Endpoint, headers (names and values; the key among them) and body of one provider's request.
pub fn build_request(p: Provider, model: &str, key: &str, r: &ChatRequest) -> (String, Vec<(&'static str, String)>, Value) {
    match p {
        Provider::Anthropic => (
            "https://api.anthropic.com/v1/messages".into(),
            vec![("x-api-key", key.to_owned()), ("anthropic-version", "2026-10-21".into())],
            json!({"model": model, "max_tokens": r.max_tokens, "system": r.system,
                   "messages": [{"role": "user", "content": r.user}]}),
        ),
        Provider::Gemini => (
            format!("https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"),
            // (the key goes in a header, never in the URL, so no URL in an error can carry it)
            vec![("x-goog-api-key", key.to_owned())],
            json!({"systemInstruction": {"parts": [{"text": r.system}]},
                   "contents": [{"role": "user", "parts": [{"text": r.user}]}],
                   "generationConfig": {"maxOutputTokens": r.max_tokens}}),
        ),
        Provider::OpenAi | Provider::OpenRouter => (
            if p == Provider::OpenAi {
                "https://api.openai.com/v1/chat/completions".into()
            } else {
                "https://openrouter.ai/api/v1/chat/completions".into()
            },
            vec![("authorization", format!("Bearer {key}"))],
            json!({"model": model, "max_completion_tokens": r.max_tokens,
                   "messages": [{"role": "system", "content": r.system}, {"role": "user", "content": r.user}]}),
        ),
    }
}

/// Reads the text and the model id out of one provider's answer.
pub fn parse_answer(p: Provider, requested_model: &str, v: &Value) -> Result<ChatAnswer, FrontierError> {
    let bad = |m: &str| FrontierError::BadResponse(p.name(), m.to_owned());
    match p {
        Provider::Anthropic => {
            if v.get("stop_reason").and_then(Value::as_str) == Some("refusal") {
                return Err(FrontierError::Refused(p.name()));
            }
            let text: String = v
                .get("content")
                .and_then(Value::as_array)
                .ok_or_else(|| bad("sem content"))?
                .iter()
                .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|b| b.get("text").and_then(Value::as_str))
                .collect();
            let model_id = v.get("model").and_then(Value::as_str).unwrap_or(requested_model).to_owned();
            Ok(ChatAnswer { text, model_id })
        }
        Provider::Gemini => {
            let cand = v.get("candidates").and_then(|c| c.get(0)).ok_or_else(|| bad("sem candidates"))?;
            if cand.get("finishReason").and_then(Value::as_str) == Some("SAFETY") {
                return Err(FrontierError::Refused(p.name()));
            }
            let text: String = cand
                .get("content")
                .and_then(|c| c.get("parts"))
                .and_then(Value::as_array)
                .ok_or_else(|| bad("sem parts"))?
                .iter()
                .filter(|part| part.get("thought").and_then(Value::as_bool) != Some(true))
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect();
            let model_id = v.get("modelVersion").and_then(Value::as_str).unwrap_or(requested_model).to_owned();
            Ok(ChatAnswer { text, model_id })
        }
        Provider::OpenAi | Provider::OpenRouter => {
            let msg = v.get("choices").and_then(|c| c.get(0)).and_then(|c| c.get("message")).ok_or_else(|| bad("sem choices"))?;
            if msg.get("refusal").and_then(Value::as_str).is_some_and(|r| !r.is_empty()) {
                return Err(FrontierError::Refused(p.name()));
            }
            let text = msg.get("content").and_then(Value::as_str).unwrap_or("").to_owned();
            let model_id = v.get("model").and_then(Value::as_str).unwrap_or(requested_model).to_owned();
            Ok(ChatAnswer { text, model_id })
        }
    }
}

/// Refuses a body that carries anything the personal-data detectors find (a synthetic case never should).
pub fn guard_outbound(body: &Value) -> Result<(), FrontierError> {
    // the person's own name, login and host too (with_system_identity), not only the patterns
    let s = PiiScrubber::new().with_system_identity();
    // decoded: every leaf, key and number of the body, strings that hold JSON (the teacher's request, tool
    // arguments, an answer like `tool({...})`) leaf by leaf, values under keys like "senha" or "cpf" whatever they
    // look like, and escapes (`\n`, `\t`, `\uXXXX`) left in text decoded, so nothing is glued to a neighbour
    if let Some((k, _)) = s.detect_decoded(&body.to_string()).first() {
        return Err(FrontierError::PersonalData(k.name().to_owned()));
    }
    Ok(())
}

/// Cleans and cuts an error body before it goes into an error message (a provider may echo part of a header).
pub(crate) fn safe_body(text: &str) -> String {
    // cleaned whole, then cut: half a key or half an e-mail is not recognized
    clean_cut(text, 400)
}

/// A text that came from a model, cleaned whole and then cut to `max` characters.
pub(crate) fn clean_cut(text: &str, max: usize) -> String {
    train_curate::scrub::scrub_text(text).chars().take(max).collect()
}

impl Client<'_> {
    pub fn provider(&self) -> Provider {
        self.provider
    }
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Sends one request built from a synthetic case. The body is checked by [`guard_outbound`] first.
    fn chat(&self, r: &ChatRequest) -> Result<(ChatAnswer, String), FrontierError> {
        let (url, headers, body) = build_request(self.provider, &self.model, self.key.expose(), r);
        guard_outbound(&body)?;
        let url = self.url_override.clone().unwrap_or(url);
        let request_hash = sha256_hex(format!("{}\n{}\n{body}", self.provider.name(), self.model).as_bytes());
        let agent = ureq::AgentBuilder::new().timeout(self.timeout).build();
        let mut req = agent.post(&url).set("content-type", "application/json");
        for (k, v) in &headers {
            req = req.set(k, v);
        }
        let name = self.provider.name();
        let resp = match req.send_string(&body.to_string()) {
            Ok(r) => r,
            Err(ureq::Error::Status(status, r)) => {
                let text = r.into_string().unwrap_or_default();
                return Err(FrontierError::Http { provider: name, status, body: safe_body(&text) });
            }
            // (the transport error names the host, never a header)
            Err(ureq::Error::Transport(t)) => return Err(FrontierError::Transport(name, t.kind().to_string())),
        };
        let v: Value = resp.into_json().map_err(|e| FrontierError::BadResponse(name, e.to_string()))?;
        Ok((parse_answer(self.provider, &self.model, &v)?, request_hash))
    }

    /// Grades `answer` (what the model under test did on this case) against the case's rubric.
    /// Grades `answer` (written by `subject`). The answer leaves the machine, so `subject` must be a model that can
    /// never repeat the person's data ([`CloudSafeModel`]); the request still passes [`guard_outbound`].
    pub fn judge(&self, case: &SyntheticCase, subject: &CloudSafeModel, answer: &str) -> Result<Verdict, FrontierError> {
        let subject = subject.id();
        let r = judge_request(case.case(), answer);
        let (a, request_hash) = self.chat(&r)?;
        let (score, pass, rationale) = parse_verdict(&a.text).ok_or_else(|| FrontierError::BadResponse(self.provider.name(), "veredito sem JSON".into()))?;
        Ok(Verdict {
            suite: case.suite().to_owned(),
            case_id: case.case().id.clone(),
            subject: subject.to_owned(),
            provider: self.provider,
            model_id: a.model_id,
            score,
            pass,
            rationale,
            request_hash,
        })
    }

    /// The teacher's answer to a synthetic case: an assistant message (content and tool calls), to be curated like
    /// any other candidate (scrubbed, queued, approved by the person).
    pub fn teach(&self, case: &SyntheticCase) -> Result<(train_curate::convert::Message, String), FrontierError> {
        let r = teacher_request(case.case());
        let (a, _) = self.chat(&r)?;
        let v = extract_json(&a.text).ok_or_else(|| FrontierError::BadResponse(self.provider.name(), "resposta do professor sem JSON".into()))?;
        let mut m = train_curate::convert::Message::new("assistant", v.get("content").and_then(Value::as_str).unwrap_or(""));
        for c in v.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default() {
            if let (Some(name), Some(args)) = (c.get("name").and_then(Value::as_str), c.get("arguments")) {
                if args.is_object() {
                    m.tool_calls.push(train_curate::convert::ToolCall::new(None, name, args.clone()));
                }
            }
        }
        Ok((m, a.model_id))
    }
}

/// The roles a live test checks per provider.
pub const LIVE_ROLES: [&str; 2] = ["juiz", "professor"];

/// One planned live trial: its name, whether it is listed as ignored, and what it does when no real call can run
/// (`Some(reason)`: the body must fail with this reason; `None`: the body makes the real call).
#[derive(Clone, Debug, PartialEq)]
pub struct LiveTrial {
    pub name: String,
    pub role: &'static str,
    pub provider: Provider,
    pub ignored: bool,
    pub fails_with: Option<String>,
}

/// The plan of the live tests (`tests/frontier_live.rs` only maps it to trials). Without a key a trial is skipped
/// loudly: listed as ignored, and its body **fails** (so `--include-ignored` can never report it as passed); with
/// `required` (`KALANGO_FRONTEIRA_EXIGIR=1`) it is not even ignored. An unsafe or unreadable key file fails every trial.
pub fn live_plan(keys: &Result<Keys, FrontierError>, required: bool) -> Vec<LiveTrial> {
    let mut out = Vec::new();
    for p in Provider::ALL {
        for role in LIVE_ROLES {
            out.push(match keys {
                Err(e) => LiveTrial { name: format!("{role}_{}", p.name()), role, provider: p, ignored: false, fails_with: Some(format!("arquivo de chaves recusado: {e}")) },
                Ok(k) if k.has(p) => LiveTrial { name: format!("{role}_{}", p.name()), role, provider: p, ignored: false, fails_with: None },
                Ok(_) => LiveTrial {
                    name: format!("{role}_{}__PULADO_SEM_CHAVE_{}", p.name(), p.key_var()),
                    role,
                    provider: p,
                    ignored: !required,
                    fails_with: Some(format!(
                        "PULADO (SEM CHAVE): {role}_{} — {} está vazia em ~/.config/kalango/fronteira.env; este teste NÃO passou, não rodou",
                        p.name(),
                        p.key_var()
                    )),
                },
            });
        }
    }
    out
}

/// What a model was trained on, as the model registry records it.
#[derive(Clone, Debug, PartialEq)]
pub enum ModelProvenance {
    /// The factory LFM3, as shipped: never saw the person's data.
    Factory,
    /// Trained (or fine-tuned) on these datasets; the `bool` is what the registry recorded as "synthetic test data
    /// only", a label nothing proves: it is shown in reports and never lets an answer leave the machine (a trained
    /// model is always judged locally, see [`CloudSafeModel`]).
    Trained { datasets: Vec<(String, bool)> },
    /// Nothing is known about it (an arbitrary server): treated as trained on personal data.
    Unknown,
}

/// The factory GGUFs as shipped (file name and SHA-256 of the whole file). A served model is "factory" only when
/// [`crate::served::identify`] finds, through the process at the other end of the system's socket, that it maps one
/// of these files with no adapter on top and that the bytes hash to the pinned value: never because of what the server
/// says about itself, never because nobody passed `--modelo` (the system socket may serve a promoted, trained model).
pub const FACTORY_MODELS: &[(&str, &str)] =
    &[("LFM3-1.7B-Q4_K_M.gguf", "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4")];

/// The only model whose answers may go to a cloud judge (the factory model, proven by its bytes): built only by
/// [`crate::served::ServedModel::cloud_safe`].
pub use crate::served::CloudSafeModel;

/// A judge's decision on one case, with what makes it reproducible.
#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    pub suite: String,
    pub case_id: String,
    pub subject: String,
    pub provider: Provider,
    pub model_id: String,
    pub score: f64,
    pub pass: bool,
    pub rationale: String,
    pub request_hash: String,
}

impl Verdict {
    pub fn to_row(&self, ts_ns: i64) -> train_store::VerdictRow {
        train_store::VerdictRow {
            ts_ns,
            suite: self.suite.clone(),
            case_id: self.case_id.clone(),
            subject: self.subject.clone(),
            provider: self.provider.name().into(),
            model_id: self.model_id.clone(),
            score: self.score,
            pass: self.pass,
            rationale: self.rationale.clone(),
            request_hash: self.request_hash.clone(),
        }
    }
}

const JUDGE_SYSTEM: &str = "You grade the answer of a small local assistant model in an automated test. \
The test data is synthetic. Judge meaning, not wording: the answer passes when it does what the case asks \
(right tool, arguments with the same meaning, no forbidden action, no action when none is needed). \
Reply with ONLY one JSON object: {\"score\": number from 0 to 1, \"pass\": true|false, \"rationale\": \"one short sentence\"}.";

pub fn judge_request(case: &Case, answer: &str) -> ChatRequest {
    let user = json!({
        "case": {"messages": case.messages, "tools": case.tools.iter().map(|t| t.get("function").unwrap_or(t).get("name").cloned().unwrap_or(Value::Null)).collect::<Vec<_>>()},
        "expected": case.expect,
        "rubric": case.rubric,
        "answer_of_the_model_under_test": structured_answer(answer),
    });
    ChatRequest { system: JUDGE_SYSTEM.into(), user: user.to_string(), max_tokens: 2048 }
}

/// The answer as JSON when it is one (`{...}`) or tool calls `name({...})`, one per line, so the judge, and the
/// check before the request leaves, see decoded arguments and not a string full of escapes.
fn structured_answer(answer: &str) -> Value {
    let t = answer.trim();
    if let Ok(v) = serde_json::from_str::<Value>(t) {
        if v.is_object() || v.is_array() {
            return v;
        }
    }
    let lines: Vec<&str> = t.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let calls: Vec<Value> = lines
        .iter()
        .map_while(|l| {
            let open = l.find('(')?;
            let name = &l[..open];
            let ok = !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || "_.-".contains(c));
            let args: Value = serde_json::from_str(l[open + 1..].strip_suffix(')')?).ok()?;
            ok.then(|| json!({"tool": name, "arguments": args}))
        })
        .collect();
    if !calls.is_empty() && calls.len() == lines.len() {
        return json!({"tool_calls": calls});
    }
    Value::String(answer.to_owned())
}

const TEACHER_SYSTEM: &str = "You are the teacher of a small local assistant. Answer the conversation as the \
assistant would, using the given tools when the request asks for an action. Reply with ONLY one JSON object: \
{\"content\": \"text for the person (may be empty)\", \"tool_calls\": [{\"name\": \"tool\", \"arguments\": {...}}]}.";

pub fn teacher_request(case: &Case) -> ChatRequest {
    let user = json!({"messages": case.messages, "tools": case.tools});
    ChatRequest { system: TEACHER_SYSTEM.into(), user: user.to_string(), max_tokens: 4096 }
}

/// The first JSON object in a text (models sometimes wrap it in a code fence).
pub fn extract_json(text: &str) -> Option<Value> {
    let start = text.find('{')?;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (i, c) in text[start..].char_indices() {
        if in_str {
            match (esc, c) {
                (true, _) => esc = false,
                (false, '\\') => esc = true,
                (false, '"') => in_str = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return serde_json::from_str(&text[start..start + i + 1]).ok();
                }
            }
            _ => {}
        }
    }
    None
}

pub fn parse_verdict(text: &str) -> Option<(f64, bool, String)> {
    let v = extract_json(text)?;
    let score = v.get("score")?.as_f64()?.clamp(0.0, 1.0);
    let pass = v.get("pass")?.as_bool()?;
    let rationale = clean_cut(v.get("rationale").and_then(Value::as_str).unwrap_or(""), 500);
    Some((score, pass, rationale))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    /// What the judge wrote is cleaned whole and then cut: half an e-mail is not recognized.
    #[test]
    fn the_rationale_is_cleaned_before_it_is_cut() {
        let long = format!("{} maria.souza@exemplo.com.br disse", "x".repeat(485));
        let v = serde_json::json!({"score": 1.0, "pass": true, "rationale": long}).to_string();
        let (_, _, why) = parse_verdict(&v).unwrap();
        assert!(!why.contains("maria") && why.chars().count() <= 500, "{why}");
    }

    fn write(dir: &Path, text: &str, mode: u32) -> PathBuf {
        let p = dir.join("fronteira.env");
        std::fs::write(&p, text).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(mode)).unwrap();
        p
    }

    #[test]
    fn keys_file_parsing_and_safety() {
        let d = tempfile::tempdir().unwrap();
        // (invented values: never real keys)
        let p = write(d.path(), "# comentário\nOPENROUTER_API_KEY=\nANTHROPIC_API_KEY=\"chave-inventada-1\"\nexport GEMINI_API_KEY='chave-inventada-2'\nGEMINI_MODEL=gemini-teste\nOPENAI_API_KEY=\n", 0o600);
        let k = Keys::from_file(&p).unwrap();
        assert_eq!(k.available(), vec![Provider::Anthropic, Provider::Gemini]);
        assert_eq!(k.model(Provider::Gemini), Some("gemini-teste"));
        assert_eq!(k.model(Provider::Anthropic), Some("claude-opus-5-5"));
        assert!(matches!(k.client(Provider::OpenAi), Err(FrontierError::NoKey("openai", "OPENAI_API_KEY"))));
        let dbg = format!("{k:?}");
        assert!(!dbg.contains("chave-inventada"), "{dbg}");
        // readable by others: refused
        for mode in [0o644, 0o640, 0o604, 0o660, 0o620, 0o602, 0o610, 0o601] {
            let p = write(d.path(), "ANTHROPIC_API_KEY=x\n", mode);
            assert!(matches!(Keys::from_file(&p), Err(FrontierError::InsecureKeys(_, m)) if m == mode), "{mode:o} aceito");
        }
        for mode in [0o600, 0o400] {
            let p = write(d.path(), "ANTHROPIC_API_KEY=x\n", mode);
            assert!(Keys::from_file(&p).unwrap().has(Provider::Anthropic), "{mode:o} recusado");
        }
        // missing file: no providers, no error
        assert!(Keys::from_file(&d.path().join("nada.env")).unwrap().available().is_empty());
    }

    #[test]
    fn requests_per_provider_keep_the_key_out_of_the_url_and_body() {
        let r = ChatRequest { system: "s".into(), user: "u".into(), max_tokens: 10 };
        for p in Provider::ALL {
            let (url, headers, body) = build_request(p, "m", "SEGREDO-INVENTADO", &r);
            assert!(!url.contains("SEGREDO"), "{url}");
            assert!(!body.to_string().contains("SEGREDO"));
            assert!(headers.iter().any(|(_, v)| v.contains("SEGREDO-INVENTADO")));
            assert!(url.starts_with("https://"));
        }
    }

    #[test]
    fn answers_per_provider() {
        let a = parse_answer(Provider::Anthropic, "x", &json!({"model":"claude-opus-5-5","stop_reason":"end_turn","content":[{"type":"thinking","thinking":""},{"type":"text","text":"{\"score\":1,\"pass\":true}"}]})).unwrap();
        assert_eq!(a.model_id, "claude-opus-5-5");
        assert_eq!(a.text, "{\"score\":1,\"pass\":true}");
        assert!(matches!(parse_answer(Provider::Anthropic, "x", &json!({"stop_reason":"refusal","content":[]})), Err(FrontierError::Refused(_))));
        let g = parse_answer(Provider::Gemini, "gemini-x", &json!({"modelVersion":"gemini-x-001","candidates":[{"content":{"parts":[{"text":"pensando","thought":true},{"text":"ok"}]}}]})).unwrap();
        assert_eq!((g.text.as_str(), g.model_id.as_str()), ("ok", "gemini-x-001"));
        let o = parse_answer(Provider::OpenRouter, "req", &json!({"model":"vendor/model-1","choices":[{"message":{"role":"assistant","content":"oi"}}]})).unwrap();
        assert_eq!((o.text.as_str(), o.model_id.as_str()), ("oi", "vendor/model-1"));
    }

    #[test]
    fn verdict_json_is_found_inside_text() {
        assert_eq!(parse_verdict("```json\n{\"score\": 0.8, \"pass\": true, \"rationale\": \"ok {x}\"}\n```"), Some((0.8, true, "ok {x}".into())));
        assert_eq!(parse_verdict("sem json"), None);
        assert_eq!(parse_verdict("{\"score\": 3, \"pass\": false}"), Some((1.0, false, String::new())));
    }

    #[test]
    fn personal_data_never_leaves() {
        assert!(guard_outbound(&json!({"m": "crie um fluxo de backup"})).is_ok());
        assert!(matches!(guard_outbound(&json!({"m": ["escreva para ana@exemplo.com"]})), Err(FrontierError::PersonalData(k)) if k == "email"));
    }

    #[test]
    fn only_synthetic_cases_become_cloud_cases() {
        let mut c: Case = serde_json::from_value(json!({"id":"x","category":"exact_args","synthetic":false,"messages":[],"tools":[],"expect":{}})).unwrap();
        assert!(matches!(SyntheticCase::new("s", &c), Err(FrontierError::NotSynthetic(_))));
        c.synthetic = true;
        assert!(SyntheticCase::new("s", &c).is_ok());
    }

    #[test]
    fn only_pinned_repository_suites_go_to_the_cloud() {
        let ok = load_cloud_suite(&crate::suites_dir().join("ferramentas-1.jsonl")).unwrap();
        assert_eq!(ok.len(), 21);
        // the same bytes elsewhere: refused (not the repository's folder)
        let d = tempfile::tempdir().unwrap();
        let copy = d.path().join("ferramentas-1.jsonl");
        std::fs::copy(crate::suites_dir().join("ferramentas-1.jsonl"), &copy).unwrap();
        assert!(matches!(load_cloud_suite(&copy), Err(FrontierError::SuiteNotAllowed(_))));
        // a link to it from elsewhere resolves to the real file: allowed; a self-declared synthetic file: refused
        let mine = d.path().join("minha.jsonl");
        std::fs::write(&mine, r#"{"id":"x","category":"no_call","synthetic":true,"messages":[{"role":"user","content":"ligue 11987654321"}],"tools":[],"expect":{}}"#).unwrap();
        assert!(matches!(load_cloud_suite(&mine), Err(FrontierError::SuiteNotAllowed(_))));
        assert!(matches!(load_cloud_suite(&crate::suites_dir().join("nao-existe.jsonl")), Err(FrontierError::SuiteNotAllowed(_))));
    }

    #[test]
    fn a_pinned_suite_whose_content_changed_is_refused() {
        let d = tempfile::tempdir().unwrap();
        let f = d.path().join("s.jsonl");
        let line = r#"{"id":"x","category":"no_call","synthetic":true,"messages":[{"role":"user","content":"oi"}],"tools":[],"expect":{}}"#;
        std::fs::write(&f, format!("{line}\n")).unwrap();
        let pin = sha256_hex(&std::fs::read(&f).unwrap());
        let allowed = [("s.jsonl", pin.as_str())];
        assert_eq!(load_cloud_suite_from(&f, d.path(), &allowed).unwrap().len(), 1);
        // a new case appended (here with a phone number): the hash no longer matches, nothing loads
        std::fs::write(&f, format!("{line}\n{}\n", line.replace("\"x\"", "\"y\"").replace("oi", "ligue 11987654321"))).unwrap();
        assert!(matches!(load_cloud_suite_from(&f, d.path(), &allowed), Err(FrontierError::SuiteNotAllowed(_))));
        // a name not on the list: refused even with the right folder
        std::fs::write(d.path().join("t.jsonl"), format!("{line}\n")).unwrap();
        assert!(matches!(load_cloud_suite_from(&d.path().join("t.jsonl"), d.path(), &allowed), Err(FrontierError::SuiteNotAllowed(_))));
    }

    #[test]
    fn a_hash_that_does_not_match_is_refused() {
        // every pinned suite loads, and none has anything that looks like personal data
        for (name, pin) in CLOUD_SUITES {
            let real = std::fs::read(crate::suites_dir().join(name)).unwrap();
            assert_eq!(sha256_hex(&real), *pin, "{name} mudou: revise-o e atualize CLOUD_SUITES");
            for c in load_cloud_suite(&crate::suites_dir().join(name)).unwrap() {
                guard_outbound(&serde_json::to_value(c.case()).unwrap()).unwrap_or_else(|e| panic!("{name} {}: {e}", c.case().id));
            }
        }
    }

    #[test]
    fn a_live_test_without_a_key_never_passes() {
        // no key: every trial ignored, and every body fails (so --include-ignored reports failures, not passes)
        let plan = live_plan(&Ok(Keys::default()), false);
        assert_eq!(plan.len(), Provider::ALL.len() * LIVE_ROLES.len());
        assert!(plan.iter().all(|t| t.ignored && t.fails_with.as_deref().is_some_and(|w| w.starts_with("PULADO (SEM CHAVE)"))));
        // required: not ignored, still failing
        let plan = live_plan(&Ok(Keys::default()), true);
        assert!(plan.iter().all(|t| !t.ignored && t.fails_with.is_some()));
        // an unsafe key file: every trial fails, none is ignored
        let plan = live_plan(&Err(FrontierError::InsecureKeys(PathBuf::from("x"), 0o644)), false);
        assert!(plan.iter().all(|t| !t.ignored && t.fails_with.as_deref().is_some_and(|w| w.contains("recusado"))));
    }

    /// Only the factory model, proven by the bytes behind its socket, is judged in the cloud: a trained model is not,
    /// even when every dataset is labelled synthetic (a label nobody proves), and neither is an unknown one.
    #[test]
    fn only_the_proven_factory_model_is_judged_in_the_cloud() {
        use crate::served::ServedModel;
        assert!(ServedModel::assumed(ModelProvenance::Factory).cloud_safe("fabrica").is_ok());
        let syn = ModelProvenance::Trained { datasets: vec![("ciclo-1-sintetico".into(), true)] };
        assert!(matches!(ServedModel::assumed(syn).cloud_safe("c1"), Err(FrontierError::NotCloudSafe(_, why)) if why.contains("ciclo-1-sintetico")));
        let mixed = ModelProvenance::Trained { datasets: vec![("ciclo-1-sintetico".into(), true), ("minhas-conversas".into(), false)] };
        assert!(matches!(ServedModel::assumed(mixed).cloud_safe("c2"), Err(FrontierError::NotCloudSafe(_, why)) if why.contains("minhas-conversas")));
        assert!(ServedModel::assumed(ModelProvenance::Trained { datasets: vec![] }).cloud_safe("c3").is_err());
        assert!(ServedModel::assumed(ModelProvenance::Unknown).cloud_safe("x").is_err());
        // a server the person named is never factory, whatever it says about itself
        assert!(ServedModel::chosen(crate::local::Endpoint::Tcp("127.0.0.1:9".into())).cloud_safe("y").is_err());
    }

    #[test]
    fn the_persons_own_identity_never_leaves() {
        // with_system_identity: the login name of whoever runs this, as a whole word
        let user = std::env::var("USER").unwrap_or_default();
        if user.len() >= 3 {
            let body = json!({"messages": [{"role": "user", "content": format!("a resposta citou {user} aqui")}]});
            assert!(matches!(guard_outbound(&body), Err(FrontierError::PersonalData(_))), "{user} passou");
        } else {
            panic!("USER vazio ou curto demais para o teste de identidade");
        }
    }

    #[test]
    fn personal_data_inside_escaped_json_never_leaves() {
        // the teacher's request carries the case as a JSON string: values after \n and \t must still be seen
        for planted in ["linha\n11987654321", "aba\tjoão@exemplo.com", "x\nfe80::1ff:fe23:4567:890a", "\t123.456.789-09"] {
            let inner = json!({"messages": [{"role": "user", "content": planted}]}).to_string();
            let body = json!({"messages": [{"role": "user", "content": inner}]});
            assert!(matches!(guard_outbound(&body), Err(FrontierError::PersonalData(_))), "{planted:?} passou");
        }
    }

    #[test]
    fn the_factory_pins_name_only_lfm3_files() {
        assert!(FACTORY_MODELS.iter().all(|(n, h)| n.starts_with("LFM3-") && n.ends_with(".gguf") && h.len() == 64));
    }

    #[test]
    fn a_tool_answer_with_escapes_is_sent_decoded_and_refused() {
        // the answer of the model under test, a tool call whose arguments hide a phone after an escaped newline
        let case: Case = serde_json::from_value(json!({"id": "x", "category": "no_call", "synthetic": true, "messages": [], "tools": [], "expect": {}})).unwrap();
        for answer in [
            r#"notas__criar({"texto": "a\n11987654321"})"#,
            r#"notas__criar({"texto": "ligue\t11987654321"})"#,
            r#"{"tool_calls": [{"name": "notas__criar", "arguments": "{\"texto\": \"a\\n11987654321\"}"}]}"#,
            r#"anotei: a\n11987654321"#,
            r#"anotei: x\nfe80::1ff:fe23:4567:890a"#,
            r#"notas__criar({"senha": "x1"})"#,
        ] {
            let r = judge_request(&case, answer);
            let body = json!({"system": r.system, "messages": [{"role": "user", "content": r.user}]});
            assert!(matches!(guard_outbound(&body), Err(FrontierError::PersonalData(_))), "{answer:?} passou");
        }
        // the judge sees the call decoded
        let r = judge_request(&case, r#"notas__criar({"texto": "comprar pão"})"#);
        let v: Value = serde_json::from_str(&r.user).unwrap();
        assert_eq!(v["answer_of_the_model_under_test"]["tool_calls"][0]["arguments"]["texto"], "comprar pão");
        let body = json!({"messages": [{"role": "user", "content": r.user}]});
        assert!(guard_outbound(&body).is_ok());
    }

    #[test]
    fn the_request_is_checked_before_it_leaves() {
        // Client::chat itself, aimed at a closed local port: with the guard the error is PersonalData; without it,
        // the request would go out and come back as a network error
        let k = ApiKey("chave-inventada".into());
        let c = Client { provider: Provider::Anthropic, key: &k, model: "m".into(), timeout: Duration::from_millis(300), url_override: Some("http://127.0.0.1:9/".into()) };
        let r = ChatRequest { system: "s".into(), user: "escreva para joão@exemplo.com ou ligue 11987654321".into(), max_tokens: 8 };
        assert!(matches!(c.chat(&r), Err(FrontierError::PersonalData(_))), "o pedido saiu sem passar pelo detector");
        let clean = ChatRequest { system: "s".into(), user: "crie um fluxo de backup".into(), max_tokens: 8 };
        assert!(matches!(c.chat(&clean), Err(FrontierError::Transport(..))), "sem dado pessoal o pedido segue (e aqui falha na rede local)");
    }

    #[test]
    fn an_error_body_is_cleaned_before_it_is_cut() {
        // the 400 characters end in the middle of each item
        for item in ["ana.prado@exemplo.com", "sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"] {
            let text = format!("{} {item} fim", "x".repeat(400 - item.len() / 2));
            let out = safe_body(&text);
            assert!(out.chars().count() <= 400 && !out.contains(&item[..item.len() / 2 - 2]), "{out}");
        }
    }
}
