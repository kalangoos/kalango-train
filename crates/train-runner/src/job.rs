//! The training job: what the person composes, the rules liquid-finetune would refuse (checked here first, in the
//! person's language) and the job file it reads.
//!
//! The file is written in YAML's block style with every string as a JSON string literal (a valid YAML double-quoted
//! scalar), so no value can be read back as something else (`no` as false, `1e-4` as a string, a colon starting a map).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// The job types of liquid-finetune (PLANO §11.1). MoE has no LFM3 model: kept so the screen can show it disabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Sft,
    Dpo,
    Kto,
    Embedding,
    Colbert,
    VlmSft,
    VlmDpo,
    Grpo,
    VlmGrpo,
    MoeSft,
    MoeDpo,
}

impl Kind {
    pub fn training_type(self) -> &'static str {
        match self {
            Kind::Sft => "sft",
            Kind::Dpo => "dpo",
            Kind::Kto => "kto",
            Kind::Embedding => "embedding",
            Kind::Colbert => "colbert",
            Kind::VlmSft => "vlm_sft",
            Kind::VlmDpo => "vlm_dpo",
            Kind::Grpo => "grpo",
            Kind::VlmGrpo => "vlm_grpo",
            Kind::MoeSft => "moe_sft",
            Kind::MoeDpo => "moe_dpo",
        }
    }

    /// `dataset.type` (the MoE types read the dense formats).
    pub fn dataset_type(self) -> &'static str {
        match self {
            Kind::MoeSft => "sft",
            Kind::MoeDpo => "dpo",
            k => k.training_type(),
        }
    }

    /// The `DEFAULT_*` table liquid-finetune fills the rest from (`config/parser.py`, TRAINING_TYPE_TO_CONFIG).
    pub fn defaults(self) -> &'static str {
        match self {
            Kind::Sft => "DEFAULT_SFT",
            Kind::Dpo => "DEFAULT_DPO",
            Kind::Kto => "DEFAULT_KTO",
            Kind::Embedding => "DEFAULT_EMBEDDING",
            Kind::Colbert => "DEFAULT_COLBERT",
            Kind::VlmSft => "DEFAULT_VLM_SFT",
            Kind::VlmDpo => "DEFAULT_VLM_DPO",
            Kind::Grpo => "DEFAULT_GRPO",
            Kind::VlmGrpo => "DEFAULT_VLM_GRPO",
            Kind::MoeSft => "MOE_SFT",
            Kind::MoeDpo => "MOE_DPO",
        }
    }

    pub fn is_retrieval(self) -> bool {
        matches!(self, Kind::Embedding | Kind::Colbert)
    }

    pub fn is_vision(self) -> bool {
        matches!(self, Kind::VlmSft | Kind::VlmDpo | Kind::VlmGrpo)
    }

    /// liquid-finetune runs these in one process (`distribution/local_trainer.py`, `_LOCAL_TYPES`); KTO, embedding
    /// and ColBERT it only runs through Ray, so here they run by `launcher.py`, also in one process.
    pub fn local_trainer(self) -> bool {
        !matches!(self, Kind::Kto | Kind::Embedding | Kind::Colbert)
    }
}

/// LoRA adapter (`peft_config`). `lfm3()` is DEFAULT_LORA (r 8, alpha 16, dropout 0.1) with the module names that
/// exist in LFM3 (DEFAULT_LORA's `self_attn.out_proj` does not; FUMACA-1 checked every name in the safetensors header).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lora {
    pub r: u32,
    pub alpha: u32,
    pub dropout: f64,
    pub target_modules: Vec<String>,
}

pub const LFM3_LORA_MODULES: &[&str] = &[
    "feed_forward.w1",
    "feed_forward.w2",
    "feed_forward.w3",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "self_attn.gate_proj",
    "conv.in_proj",
    "conv.out_proj",
];

impl Lora {
    pub fn lfm3() -> Lora {
        Lora { r: 8, alpha: 16, dropout: 0.1, target_modules: LFM3_LORA_MODULES.iter().map(|s| s.to_string()).collect() }
    }
}

/// Quantization-aware training profiles (PLANO §11.2). Only the first four can be checked on this machine; the
/// others are accepted by liquid-finetune but their target format or hardware is not here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Qat {
    GgufQ4_0,
    GgufQ8_0,
    NoiseQ4,
    NoiseQ8,
    MlxQ4,
    MlxQ8,
    VllmFp8,
    VllmMxfp4,
    VllmMxfp8,
    VllmNvfp4,
}

impl Qat {
    pub fn name(self) -> &'static str {
        match self {
            Qat::GgufQ4_0 => "gguf_q4_0",
            Qat::GgufQ8_0 => "gguf_q8_0",
            Qat::NoiseQ4 => "noise_q4",
            Qat::NoiseQ8 => "noise_q8",
            Qat::MlxQ4 => "mlx_q4",
            Qat::MlxQ8 => "mlx_q8",
            Qat::VllmFp8 => "vllm_fp8",
            Qat::VllmMxfp4 => "vllm_mxfp4",
            Qat::VllmMxfp8 => "vllm_mxfp8",
            Qat::VllmNvfp4 => "vllm_nvfp4",
        }
    }

    /// Why a profile cannot be checked on this machine (RTX 3090, llama.cpp), or None when it can.
    pub fn not_here(self) -> Option<&'static str> {
        match self {
            Qat::GgufQ4_0 | Qat::GgufQ8_0 | Qat::NoiseQ4 | Qat::NoiseQ8 => None,
            Qat::MlxQ4 | Qat::MlxQ8 => Some("o formato MLX é do macOS; não há onde carregar o resultado aqui"),
            Qat::VllmFp8 => Some("a RTX 3090 (Ampere) não tem FP8 em hardware, e o vLLM público não roda LFM3"),
            Qat::VllmMxfp4 | Qat::VllmMxfp8 => Some("depende do vLLM, que não roda LFM3"),
            Qat::VllmNvfp4 => Some("exige uma GPU Blackwell"),
        }
    }

    /// The GGUF type the exported model must use so the training matched it (X06 adds `--token-embedding-type F16`).
    pub fn gguf_quant(self) -> Option<&'static str> {
        match self {
            Qat::GgufQ4_0 => Some("Q4_0"),
            Qat::GgufQ8_0 => Some("Q8_0"),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JobSpec {
    /// `project_name`: letters, digits, `_` and `-` (liquid-finetune uses it in paths).
    pub name: String,
    pub kind: Kind,
    /// A Hugging Face id (read offline from the cache) or a local model folder (e.g. the merged SFT model a DPO
    /// stage continues from).
    pub base_model: String,
    pub train_path: PathBuf,
    pub val_path: Option<PathBuf>,
    pub epochs: f64,
    pub batch: u32,
    pub grad_accum: u32,
    pub learning_rate: f64,
    pub max_length: u32,
    pub lora: Option<Lora>,
    /// DPO/KTO `beta`.
    pub beta: Option<f64>,
    pub seed: u64,
    pub qat: Option<Qat>,
    /// More `training_config` keys (advanced screen). The composer's own keys win over these.
    #[serde(default)]
    pub extra: Map<String, Value>,
    /// GRPO reward functions (`rewards.funcs` + `rewards.weights`); required for GRPO, refused elsewhere.
    #[serde(default)]
    pub rewards: Vec<Reward>,
    /// Goes on from where a run of ours stopped ([`crate::checkpoint`]). Only [`crate::consent::ConsentedJob::resuming`]
    /// accepts it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<CheckpointRef>,
}

/// A checkpoint by the run that wrote it and its step. Never a path: the folder is found among our runs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointRef {
    /// The run's folder name.
    pub run: String,
    pub step: u64,
}

/// What `extra` may carry: knobs of the training itself. Everything else is refused, so a job file cannot name a path,
/// a checkpoint, a place to send data to, or code to trust.
const EXTRA_KEYS: &[&str] = &[
    "adam_beta1", "adam_beta2", "adam_epsilon", "aux_loss_coef", "beta", "desirable_weight", "do_image_splitting",
    "epsilon", "eval_on_start", "eval_steps", "expert_parallel_size", "freeze_vision_encoder",
    "generation_batch_size", "label_smoothing", "label_smoothing_factor", "loss", "loss_type", "lr_scheduler_type",
    "mask_truncated_completions", "max_completion_length", "max_grad_norm", "max_image_tokens", "max_steps",
    "min_image_tokens", "min_p", "neftune_noise_alpha", "num_generations", "optim", "precompute_ref_log_probs",
    "repetition_penalty", "scale_rewards", "temperature", "top_k", "top_p", "undesirable_weight", "warmup_ratio",
    "weight_decay", "z_loss_coef",
];

/// How many checkpoints a run keeps: the last one and, if it is stopped while writing the next, the one before.
pub const CHECKPOINTS_KEPT: u32 = 2;

/// One GRPO reward: a Python file with a `fn(completions, **kwargs) -> list[float]` run by liquid-finetune (the
/// tool's process, never ours).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Reward {
    pub file: PathBuf,
    pub function: String,
    pub weight: f64,
}

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum JobError {
    #[error("nome do trabalho inválido {0:?}: use só letras, números, _ e -")]
    BadName(String),
    #[error("{0} não tem suporte nesta versão: {1}")]
    Unsupported(&'static str, &'static str),
    #[error("modelo base {0:?} fora da família permitida para {1}: {2}")]
    WrongFamily(String, &'static str, &'static str),
    #[error("valor inválido em {0}: {1}")]
    Bad(&'static str, String),
    #[error("QAT {0}: {1}")]
    Qat(&'static str, &'static str),
    #[error("o arquivo de dados {0} não existe")]
    MissingData(PathBuf),
    #[error("os dados mudaram depois do consentimento: {0}")]
    DataChanged(PathBuf),
    #[error("o ponto de retomada não foi aceito: {0}")]
    Checkpoint(String),
    #[error("não foi possível ler {0}: {1}")]
    Io(PathBuf, String),
}

/// Model family of a base: from the id, or from `config.json` of a local folder.
pub fn family(base_model: &str) -> String {
    let p = Path::new(base_model);
    if p.is_dir() {
        let v: Option<Value> = crate::output::Output::open(p).and_then(|o| o.json(Path::new("config.json"), crate::output::TEXT_MAX)).ok();
        return v.and_then(|v| v["model_type"].as_str().map(str::to_lowercase)).unwrap_or_default();
    }
    base_model.rsplit('/').next().unwrap_or(base_model).to_lowercase()
}

fn lfm3_family(base: &str) -> bool {
    let f = family(base);
    f.starts_with("lfm3")
}

fn retrieval_family(kind: Kind, base: &str) -> bool {
    let f = family(base);
    match kind {
        Kind::Embedding => f.starts_with("lfm2.5-embedding") || f == "lfm2" && Path::new(base).is_dir(),
        Kind::Colbert => f.starts_with("lfm2.5-colbert") || f == "lfm2" && Path::new(base).is_dir(),
        _ => false,
    }
}

/// `training_config` keys that are never an extra setting: what [`compose`] writes itself, and what decides which
/// files a run loads or writes and who it talks to. A checkpoint is code when loaded; a tracker sends data out.
pub const RESERVED: &[&str] = &[
    "extends",
    "base",
    "num_train_epochs",
    "per_device_train_batch_size",
    "per_device_eval_batch_size",
    "gradient_accumulation_steps",
    "learning_rate",
    "max_length",
    "seed",
    "bf16",
    "logging_steps",
    "save_strategy",
    "save_steps",
    "save_total_limit",
    "eval_strategy",
    "gradient_checkpointing",
    "assistant_only_loss",
    "use_vllm",
    "qat",
    "output_dir",
    "resume_from_checkpoint",
    "adapter_path",
    "chat_template",
    "chat_template_path",
    "tracker",
    "report_to",
    "wandb_logging",
    "trackio_space_id",
    "push_to_hub",
    "hub_model_id",
    "hub_token",
    "hub_strategy",
    "deepspeed",
    "fsdp",
    "log_completions",
    "num_completions_to_print",
    "log_unique_prompts",
    "generate_during_eval",
    "logging_dir",
];

pub fn validate(s: &JobSpec) -> Result<(), JobError> {
    if s.name.is_empty() || !s.name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        return Err(JobError::BadName(s.name.clone()));
    }
    if matches!(s.kind, Kind::MoeSft | Kind::MoeDpo) {
        return Err(JobError::Unsupported(s.kind.training_type(), "não existe modelo MoE da família LFM3"));
    }
    if s.kind.is_retrieval() {
        if !retrieval_family(s.kind, &s.base_model) {
            return Err(JobError::WrongFamily(
                s.base_model.clone(),
                s.kind.training_type(),
                "recuperação usa só LFM2.5-Embedding-350M ou LFM2.5-ColBERT-350M (até existir um LFM3 de recuperação)",
            ));
        }
        if s.lora.is_some() {
            return Err(JobError::Bad("peft_config", "o liquid-finetune não aplica LoRA em embedding/ColBERT".into()));
        }
        if s.grad_accum != 1 {
            return Err(JobError::Bad("gradient_accumulation_steps", "embedding e ColBERT não acumulam gradiente".into()));
        }
    } else if !lfm3_family(&s.base_model) {
        return Err(JobError::WrongFamily(s.base_model.clone(), s.kind.training_type(), "só a família LFM3"));
    }
    if s.kind.is_vision() && !family(&s.base_model).contains("vl") && !Path::new(&s.base_model).is_dir() {
        return Err(JobError::WrongFamily(s.base_model.clone(), s.kind.training_type(), "visão usa o LFM3-VL"));
    }
    if !(s.epochs.is_finite() && s.epochs > 0.0) {
        return Err(JobError::Bad("num_train_epochs", s.epochs.to_string()));
    }
    if !(s.learning_rate > 0.0 && s.learning_rate < 1.0) {
        return Err(JobError::Bad("learning_rate", s.learning_rate.to_string()));
    }
    if s.batch == 0 || s.grad_accum == 0 {
        return Err(JobError::Bad("per_device_train_batch_size", "lote e acumulação começam em 1".into()));
    }
    if s.kind == Kind::Kto && s.batch < 2 {
        return Err(JobError::Bad("per_device_train_batch_size", "KTO precisa de lote maior que 1".into()));
    }
    if s.max_length < 64 {
        return Err(JobError::Bad("max_length", s.max_length.to_string()));
    }
    if let Some(b) = s.beta.filter(|b| !(b.is_finite() && *b > 0.0)) {
        return Err(JobError::Bad("beta", b.to_string()));
    }
    if let Some(q) = s.qat {
        if s.kind.is_retrieval() || s.kind == Kind::Kto {
            return Err(JobError::Qat(q.name(), "QAT vale para SFT, DPO e GRPO (densos e de visão)"));
        }
        if let Some(why) = q.not_here() {
            return Err(JobError::Qat(q.name(), why));
        }
    }
    if matches!(s.kind, Kind::Grpo | Kind::VlmGrpo) && s.extra.get("use_vllm").and_then(Value::as_bool) == Some(true) {
        return Err(JobError::Bad("use_vllm", "o vLLM público não roda LFM3: a geração do GRPO fica no Transformers".into()));
    }
    if let Some(k) = RESERVED.iter().find(|k| s.extra.contains_key(**k)) {
        return Err(JobError::Bad(k, "esta chave não é um ajuste extra: quem a define é o Kalango Train".into()));
    }
    for (k, v) in &s.extra {
        // what a retrieval model reads before each text: two short plain texts, nothing else
        if k == "prompts" && s.kind.is_retrieval() {
            let fine = |(part, text): (&String, &Value)| {
                matches!(part.as_str(), "query" | "positive") && text.as_str().is_some_and(|t| t.len() <= 200 && !t.contains(char::is_control))
            };
            if v.as_object().is_some_and(|m| m.iter().all(fine)) {
                continue;
            }
            return Err(JobError::Bad("extra", format!("{k} = {v}")));
        }
        if !EXTRA_KEYS.contains(&k.as_str()) {
            return Err(JobError::Bad("extra", format!("{k:?} não é aceita; as aceitas são {}", EXTRA_KEYS.join(", "))));
        }
        // a word at most (the name of a schedule): never a path, an address or a nested section
        let plain = match v {
            Value::Bool(_) | Value::Number(_) => true,
            Value::String(t) => !t.is_empty() && t.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'),
            _ => false,
        };
        if !plain {
            return Err(JobError::Bad("extra", format!("{k} = {v}")));
        }
    }
    if let Some(n) = s.extra.get("eval_steps") {
        if s.val_path.is_none() {
            return Err(JobError::Bad("eval_steps", "não há conjunto de validação para medir durante o treino".into()));
        }
        if n.as_u64().is_none_or(|n| n == 0) {
            return Err(JobError::Bad("eval_steps", n.to_string()));
        }
    }
    let grpo = matches!(s.kind, Kind::Grpo | Kind::VlmGrpo);
    if grpo && s.rewards.is_empty() {
        return Err(JobError::Bad("rewards", "o GRPO precisa de pelo menos uma função de recompensa".into()));
    }
    if !grpo && !s.rewards.is_empty() {
        return Err(JobError::Bad("rewards", "recompensas só valem para GRPO".into()));
    }
    for r in &s.rewards {
        if !r.file.is_file() {
            return Err(JobError::MissingData(r.file.clone()));
        }
        let ident = !r.function.is_empty() && r.function.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') && !r.function.starts_with(|c: char| c.is_ascii_digit());
        if !ident || r.file.extension().and_then(|e| e.to_str()) != Some("py") || r.file.to_string_lossy().contains("::") {
            return Err(JobError::Bad("rewards", format!("{}::{}", r.file.display(), r.function)));
        }
        if !(r.weight.is_finite() && r.weight > 0.0) {
            return Err(JobError::Bad("rewards.weight", r.weight.to_string()));
        }
    }
    if !s.train_path.is_file() {
        return Err(JobError::MissingData(s.train_path.clone()));
    }
    if let Some(v) = s.val_path.as_ref().filter(|v| !v.is_file()) {
        return Err(JobError::MissingData(v.clone()));
    }
    Ok(())
}

/// The job file liquid-finetune reads (`liquid-finetune <file>`). Paths are made absolute.
fn lcm(a: u64, b: u64) -> u64 {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    a.checked_div(x).map_or(0, |q| q * b)
}

pub fn compose(s: &JobSpec) -> Value {
    let abs = |p: &Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf()).display().to_string();
    let mut dataset = Map::new();
    dataset.insert("type".into(), json!(s.kind.dataset_type()));
    dataset.insert("train_path".into(), json!(abs(&s.train_path)));
    if let Some(v) = &s.val_path {
        dataset.insert("val_path".into(), json!(abs(v)));
    }

    let mut tc = s.extra.clone();
    // the warm-up is the only value of the composer's own that `extra` may change
    let warmup = s.extra.get("warmup_ratio").cloned().unwrap_or(json!(0.1));
    let mut put = |k: &str, v: Value| {
        tc.insert(k.to_string(), v);
    };
    put("extends", json!(s.kind.defaults()));
    put("num_train_epochs", json!(s.epochs));
    put("per_device_train_batch_size", json!(s.batch));
    put("per_device_eval_batch_size", json!(s.batch));
    put("gradient_accumulation_steps", json!(s.grad_accum));
    put("learning_rate", json!(s.learning_rate));
    if !s.kind.is_retrieval() {
        // retrieval reads the model's own max_seq_length
        put("max_length", json!(s.max_length));
    }
    put("bf16", json!(true));
    put("logging_steps", json!(1));
    // the run's numbers come from the last trainer_state.json: a run cut by max_steps saves at its last step
    match s.extra.get("max_steps").and_then(Value::as_u64).filter(|n| *n > 0) {
        Some(n) => {
            put("save_strategy", json!("steps"));
            put("save_steps", json!(n));
        }
        None => put("save_strategy", json!("epoch")),
    }
    // and, by the clock, `launcher.py` asks for more of them
    put("save_total_limit", json!(CHECKPOINTS_KEPT));
    // the validation set is measured at each epoch, or every `eval_steps` (an extra setting)
    let every = if s.extra.contains_key("eval_steps") { "steps" } else { "epoch" };
    put("eval_strategy", json!(if s.val_path.is_some() { every } else { "no" }));
    put("seed", json!(s.seed));
    // trackers send data out: never from here (B11)
    put("tracker", json!("none"));
    match s.kind {
        Kind::Sft | Kind::VlmSft => {
            put("warmup_ratio", warmup.clone());
            put("gradient_checkpointing", json!(true));
            if s.kind == Kind::Sft {
                // the LFM3 chat template marks assistant turns with {% generation %}
                put("assistant_only_loss", json!(true));
            }
        }
        Kind::Dpo | Kind::VlmDpo | Kind::Kto => {
            put("gradient_checkpointing", json!(true));
            put("warmup_ratio", warmup.clone());
            if let Some(b) = s.beta {
                put("beta", json!(b));
            }
        }
        Kind::Grpo | Kind::VlmGrpo => {
            put("use_vllm", json!(false));
            // on by default in liquid-finetune: TRL would print the prompts and the answers and save them all
            put("log_completions", json!(false));
            put("gradient_checkpointing", json!(true));
            // TRL generates `num_generations` completions per prompt, in batches of `generation_batch_size`, which
            // must be a multiple of it and of the per-device batch. With the batch fitted to the free GPU (3, say)
            // and 4 generations the default (batch x accumulation) is not: the smallest common multiple is.
            let g = s.extra.get("num_generations").and_then(Value::as_u64).unwrap_or(8);
            let per_step = u64::from(s.batch) * u64::from(s.grad_accum);
            if g > 0 && per_step % g != 0 && !s.extra.contains_key("generation_batch_size") {
                put("generation_batch_size", json!(lcm(u64::from(s.batch), g)));
            }
        }
        Kind::Embedding | Kind::Colbert | Kind::MoeSft | Kind::MoeDpo => {}
    }
    if let Some(q) = s.qat {
        put("qat", json!({ "type": q.name() }));
    }

    let mut root = Map::new();
    root.insert("project_name".into(), json!(s.name));
    root.insert("model_name".into(), json!(if Path::new(&s.base_model).is_dir() { abs(Path::new(&s.base_model)) } else { s.base_model.clone() }));
    root.insert("training_type".into(), json!(s.kind.training_type()));
    root.insert("dataset".into(), Value::Object(dataset));
    root.insert("training_config".into(), Value::Object(tc));
    if !s.rewards.is_empty() {
        let funcs: Vec<String> = s.rewards.iter().map(|r| format!("{}::{}", abs(&r.file), r.function)).collect();
        let weights: Vec<f64> = s.rewards.iter().map(|r| r.weight).collect();
        root.insert("rewards".into(), json!({ "funcs": funcs, "weights": weights }));
    }
    if s.lora.is_none() {
        root.insert("peft_config".into(), json!({ "use_peft": false }));
    }
    if let Some(l) = &s.lora {
        root.insert(
            "peft_config".into(),
            json!({
                "extends": "DEFAULT_LORA",
                "use_peft": true,
                "r": l.r,
                "lora_alpha": l.alpha,
                "lora_dropout": l.dropout,
                "target_modules": l.target_modules,
            }),
        );
    }
    Value::Object(root)
}

/// Block-style YAML with JSON scalars. Keys keep insertion order (serde_json's map is a BTreeMap here, so keys come
/// out sorted, which also makes the file stable for the golden test).
pub fn to_yaml(v: &Value) -> String {
    let mut out = String::new();
    emit(v, 0, &mut out);
    out
}

fn scalar(v: &Value) -> String {
    match v {
        Value::String(s) => serde_json::to_string(s).unwrap_or_default(),
        Value::Null => "null".into(),
        other => other.to_string(),
    }
}

fn emit(v: &Value, indent: usize, out: &mut String) {
    let pad = " ".repeat(indent);
    match v {
        Value::Object(m) => {
            for (k, val) in m {
                let key = serde_json::to_string(k).unwrap_or_default();
                match val {
                    Value::Object(inner) if !inner.is_empty() => {
                        out.push_str(&format!("{pad}{key}:\n"));
                        emit(val, indent + 2, out);
                    }
                    Value::Array(items) if !items.is_empty() => {
                        out.push_str(&format!("{pad}{key}:\n"));
                        emit(val, indent + 2, out);
                    }
                    Value::Object(_) => out.push_str(&format!("{pad}{key}: {{}}\n")),
                    Value::Array(_) => out.push_str(&format!("{pad}{key}: []\n")),
                    _ => out.push_str(&format!("{pad}{key}: {}\n", scalar(val))),
                }
            }
        }
        Value::Array(items) => {
            for it in items {
                match it {
                    Value::Object(_) | Value::Array(_) => {
                        // nested collections inside lists: flow style (JSON is valid YAML flow)
                        out.push_str(&format!("{pad}- {it}\n"));
                    }
                    _ => out.push_str(&format!("{pad}- {}\n", scalar(it))),
                }
            }
        }
        other => out.push_str(&format!("{pad}{}\n", scalar(other))),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn spec(dir: &Path) -> JobSpec {
        let train = dir.join("treino.jsonl");
        std::fs::write(&train, "{}\n").unwrap();
        JobSpec {
            name: "ciclo_1".into(),
            kind: Kind::Sft,
            base_model: "LiquidAI/LFM3-1.7B".into(),
            train_path: train,
            val_path: None,
            epochs: 2.0,
            batch: 4,
            grad_accum: 1,
            learning_rate: 2e-4,
            max_length: 1024,
            lora: Some(Lora::lfm3()),
            beta: None,
            seed: 42,
            qat: None,
            extra: Map::new(),
            rewards: Vec::new(),
            checkpoint: None,
        }
    }

    /// The job file is a JSON somebody else may have written: `extra` takes only the knobs of the list, with plain
    /// values, and the checkpoint is a run and a step, never a path.
    #[test]
    fn extra_and_the_checkpoint_never_carry_a_path_or_a_switch_to_trust_code() {
        let d = tempfile::tempdir().unwrap();
        let with = |k: &str, v: Value| {
            let mut s = spec(d.path());
            s.extra.insert(k.into(), v);
            validate(&s)
        };
        for k in [
            "resume_from_checkpoint", "trust_remote_code", "output_dir", "report_to", "tracker", "push_to_hub", "hub_token", "hub_model_id",
            "adapter_path", "chat_template_path", "save_total_limit", "save_strategy", "deepspeed", "qualquer_outra",
        ] {
            assert!(matches!(with(k, json!(true)), Err(JobError::Bad(w, m)) if w == k || w == "extra" && m.contains(k)), "{k}");
        }
        for v in [json!("/tmp/x"), json!("https://x"), json!(""), json!({"a": 1}), json!(["a"]), Value::Null] {
            assert!(matches!(with("lr_scheduler_type", v.clone()), Err(JobError::Bad("extra", _))), "{v}");
        }
        with("lr_scheduler_type", json!("cosine")).unwrap();
        with("max_steps", json!(3)).unwrap();
        assert_eq!(compose(&spec(d.path()))["training_config"]["save_total_limit"], json!(2));

        let mut v = serde_json::to_value(spec(d.path())).unwrap();
        v["checkpoint"] = json!({"run": "sft-x", "step": 10});
        assert_eq!(serde_json::from_value::<JobSpec>(v.clone()).unwrap().checkpoint, Some(CheckpointRef { run: "sft-x".into(), step: 10 }));
        for bad in [json!("/tmp/checkpoint-10"), json!({"path": "/tmp/x"}), json!({"run": "x", "step": 1, "path": "/tmp/x"})] {
            v["checkpoint"] = bad;
            assert!(serde_json::from_value::<JobSpec>(v.clone()).is_err());
        }
        // a job written before this field existed
        v.as_object_mut().unwrap().remove("checkpoint");
        assert_eq!(serde_json::from_value::<JobSpec>(v).unwrap().checkpoint, None);
    }

    /// What decides where a run loads from, writes or talks to never comes in as an extra setting.
    #[test]
    fn an_extra_setting_never_takes_a_key_of_ours() {
        let d = tempfile::tempdir().unwrap();
        for k in RESERVED {
            let mut s = spec(d.path());
            s.extra.insert((*k).into(), json!("/x"));
            assert!(matches!(validate(&s), Err(JobError::Bad(key, _)) if key == *k), "{k}");
        }
        // and the list holds every key the composer writes, but the warm-up
        let s = spec(d.path());
        let written = compose(&s);
        for k in written["training_config"].as_object().unwrap().keys().filter(|k| *k != "warmup_ratio") {
            assert!(RESERVED.contains(&k.as_str()), "{k}");
        }
    }

    /// Measuring during the training: every so many steps, and only with something to measure.
    #[test]
    fn the_validation_set_is_measured_every_so_many_steps_when_asked() {
        let d = tempfile::tempdir().unwrap();
        let mut s = spec(d.path());
        s.val_path = Some(s.train_path.clone());
        assert_eq!(compose(&s)["training_config"]["eval_strategy"], "epoch");
        s.extra.insert("eval_steps".into(), json!(20));
        validate(&s).unwrap();
        let c = compose(&s);
        assert_eq!((&c["training_config"]["eval_strategy"], &c["training_config"]["eval_steps"]), (&json!("steps"), &json!(20)));
        s.val_path = None;
        assert!(matches!(validate(&s), Err(JobError::Bad("eval_steps", _))));
    }

    /// The composer's warm-up is a default: the person's own value stays.
    #[test]
    fn the_warm_up_is_the_persons_when_she_gives_one() {
        let d = tempfile::tempdir().unwrap();
        let mut s = spec(d.path());
        assert_eq!(compose(&s)["training_config"]["warmup_ratio"], json!(0.1));
        s.extra.insert("warmup_ratio".into(), json!(0.03));
        assert_eq!(compose(&s)["training_config"]["warmup_ratio"], json!(0.03));
        assert_eq!(validate(&s), Ok(()));
    }

    #[test]
    fn the_sft_lora_job_matches_the_fumaca_file_key_for_key() {
        let d = tempfile::tempdir().unwrap();
        let s = spec(d.path());
        validate(&s).unwrap();
        let c = compose(&s);
        assert_eq!(c["training_type"], "sft");
        assert_eq!(c["training_config"]["extends"], "DEFAULT_SFT");
        assert_eq!(c["training_config"]["assistant_only_loss"], true);
        assert_eq!(c["training_config"]["tracker"], "none");
        assert_eq!(c["peft_config"]["target_modules"].as_array().unwrap().len(), 10);
        assert!(!c["peft_config"]["target_modules"].as_array().unwrap().contains(&json!("self_attn.out_proj")));
        let y = to_yaml(&c);
        assert!(y.contains("\"training_type\": \"sft\"\n"), "{y}");
        assert!(y.contains("  \"learning_rate\": 0.0002\n"), "{y}");
        assert!(y.contains("    - \"conv.out_proj\"\n"), "{y}");
    }

    #[test]
    fn yaml_strings_never_change_type() {
        let y = to_yaml(&json!({"a": "no", "b": "1e-4", "c": "x: y", "d": [], "e": {}}));
        assert_eq!(y, "\"a\": \"no\"\n\"b\": \"1e-4\"\n\"c\": \"x: y\"\n\"d\": []\n\"e\": {}\n");
    }

    #[test]
    fn the_rules_refuse_what_liquid_finetune_would_refuse_or_we_do_not_allow() {
        let d = tempfile::tempdir().unwrap();
        let ok = spec(d.path());
        let with = |f: &dyn Fn(&mut JobSpec)| {
            let mut s = ok.clone();
            f(&mut s);
            validate(&s)
        };
        assert!(matches!(with(&|s| s.name = "a b".into()), Err(JobError::BadName(_))));
        assert!(matches!(with(&|s| s.kind = Kind::MoeSft), Err(JobError::Unsupported(..))));
        assert!(matches!(with(&|s| s.base_model = "LiquidAI/LFM2.5-1.2B-Instruct".into()), Err(JobError::WrongFamily(..))));
        assert!(matches!(with(&|s| s.base_model = "Qwen/Qwen3-1.7B".into()), Err(JobError::WrongFamily(..))));
        assert!(matches!(
            with(&|s| {
                s.kind = Kind::Embedding;
                s.base_model = "LiquidAI/LFM3-1.7B".into();
            }),
            Err(JobError::WrongFamily(..))
        ));
        assert!(matches!(
            with(&|s| {
                s.kind = Kind::Embedding;
                s.base_model = "LiquidAI/LFM2.5-Embedding-350M".into();
            }),
            Err(JobError::Bad("peft_config", _))
        ));
        assert!(with(&|s| {
            s.kind = Kind::Embedding;
            s.base_model = "LiquidAI/LFM2.5-Embedding-350M".into();
            s.lora = None;
        })
        .is_ok());
        assert!(matches!(
            with(&|s| {
                s.kind = Kind::Kto;
                s.batch = 1;
            }),
            Err(JobError::Bad("per_device_train_batch_size", _))
        ));
        assert!(matches!(with(&|s| s.qat = Some(Qat::VllmFp8)), Err(JobError::Qat("vllm_fp8", _))));
        assert!(with(&|s| s.qat = Some(Qat::GgufQ4_0)).is_ok());
        assert!(matches!(
            with(&|s| {
                s.kind = Kind::Grpo;
                s.extra.insert("use_vllm".into(), json!(true));
            }),
            Err(JobError::Bad("use_vllm", _))
        ));
        assert!(matches!(with(&|s| s.train_path = "/nao/existe.jsonl".into()), Err(JobError::MissingData(_))));
        let reward = d.path().join("recompensa.py");
        std::fs::write(&reward, "def r(completions, **kw):\n    return [0.0 for _ in completions]\n").unwrap();
        let r = |f: &str, w: f64| Reward { file: reward.clone(), function: f.into(), weight: w };
        assert!(matches!(with(&|s| s.kind = Kind::Grpo), Err(JobError::Bad("rewards", _))));
        assert!(matches!(with(&|s| s.rewards = vec![r("r", 1.0)]), Err(JobError::Bad("rewards", _))));
        assert!(matches!(
            with(&|s| {
                s.kind = Kind::Grpo;
                s.rewards = vec![r("os.system", 1.0)];
            }),
            Err(JobError::Bad("rewards", _))
        ));
        assert!(matches!(
            with(&|s| {
                s.kind = Kind::Grpo;
                s.rewards = vec![r("r", 0.0)];
            }),
            Err(JobError::Bad("rewards.weight", _))
        ));
        let mut g = ok.clone();
        g.kind = Kind::Grpo;
        g.rewards = vec![r("r", 2.0)];
        validate(&g).unwrap();
        let c = compose(&g);
        assert_eq!(c["rewards"]["funcs"][0], json!(format!("{}::r", reward.display())));
        assert_eq!(c["rewards"]["weights"], json!([2.0]));
        assert_eq!(c["training_config"]["use_vllm"], json!(false));
        let mut e = ok.clone();
        e.kind = Kind::Embedding;
        e.base_model = "LiquidAI/LFM2.5-Embedding-350M".into();
        e.lora = None;
        let c = compose(&e);
        assert_eq!(c["peft_config"], json!({"use_peft": false}));
        assert!(c["training_config"].get("max_length").is_none());
        assert_eq!(c["training_config"]["save_strategy"], json!("epoch"));
        g.extra.insert("max_steps".into(), json!(12));
        validate(&g).unwrap();
        let c = compose(&g);
        assert_eq!((&c["training_config"]["save_strategy"], &c["training_config"]["save_steps"]), (&json!("steps"), &json!(12)));
    }

    #[test]
    fn a_local_merged_model_is_recognised_by_its_config() {
        let d = tempfile::tempdir().unwrap();
        let m = d.path().join("modelo");
        std::fs::create_dir(&m).unwrap();
        std::fs::write(m.join("config.json"), r#"{"model_type": "lfm3"}"#).unwrap();
        let mut s = spec(d.path());
        s.kind = Kind::Dpo;
        s.base_model = m.display().to_string();
        s.beta = Some(0.1);
        validate(&s).unwrap();
        assert_eq!(compose(&s)["model_name"], json!(m.display().to_string()));
        assert_eq!(compose(&s)["training_config"]["beta"], json!(0.1));
    }

    /// The trainer prints and saves what the model answered unless it is told not to, and no extra setting turns it on.
    #[test]
    fn a_grpo_job_says_no_to_logging_its_completions() {
        let d = tempfile::tempdir().unwrap();
        let mut s = spec(d.path());
        for kind in [Kind::Grpo, Kind::VlmGrpo] {
            s.kind = kind;
            let yaml = to_yaml(&compose(&s));
            assert!(yaml.lines().any(|l| l.trim().replace('"', "") == "log_completions: false"), "{yaml}");
        }
        assert!(["log_completions", "num_completions_to_print", "generate_during_eval"].iter().all(|k| RESERVED.contains(k)));
    }

    #[test]
    fn grpo_generation_batches_fit_any_fitted_batch() {
        let mut s = JobSpec {
            name: "g".into(),
            kind: Kind::Grpo,
            base_model: "LiquidAI/LFM3-1.7B".into(),
            train_path: "/d/train.jsonl".into(),
            val_path: None,
            epochs: 1.0,
            batch: 3,
            grad_accum: 1,
            learning_rate: 5e-6,
            max_length: 512,
            lora: Some(Lora::lfm3()),
            beta: None,
            seed: 1,
            qat: None,
            extra: Default::default(),
            rewards: Vec::new(),
            checkpoint: None,
        };
        s.extra.insert("num_generations".into(), json!(4));
        assert_eq!(compose(&s)["training_config"]["generation_batch_size"], json!(12));
        s.batch = 4;
        assert!(compose(&s)["training_config"].get("generation_batch_size").is_none());
        s.batch = 2;
        s.grad_accum = 2;
        assert!(compose(&s)["training_config"].get("generation_batch_size").is_none());
        assert_eq!(lcm(6, 4), 12);
    }
}
