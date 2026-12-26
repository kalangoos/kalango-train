//! Treino › Compor without its widgets: what the person picked (type, base model, exported dataset, settings, adapter,
//! extra keys), turned into the runner's `JobSpec`, with everything that stops it or that she should know. The rules
//! are the runner's (`train_runner::job::validate` has the last word); here they are said in her language, next to the
//! machine's facts: what is installed, how much GPU and disk is free, and whether the export still is the approved
//! version.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use train_core::privacy::PersonApproval;
use train_curate::convert::{to_jsonl, Format};
use train_runner::checkpoint::{self, Found};
use train_runner::code::{self, hub_cache};
use train_runner::consent::{ConsentedJob, HubFiles};
use train_runner::env::ToolError;
use train_runner::inputs::{consented_images, Images};
use train_runner::gpu::{self, GpuState};
use train_runner::job::{self, JobSpec, Kind, Lora, Qat};
use train_runner::run;
use train_store::config::Config;
use train_store::Store;

use crate::cycle::{self, ExportRow, Paths};
use crate::i18n::{tr, trf};
use crate::monitor;
use crate::rewards::RewardRow;
use crate::vm::{thousands, Tone};

// ------------------------------------------------------------------------------------------------------------- types

/// The tiles of "Job type", in the design's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Trainer {
    Sft,
    SftLora,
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
    MoeSftEp,
    Qat,
    Evaluation,
}

impl Trainer {
    pub const ALL: [Trainer; 15] = [
        Trainer::Sft,
        Trainer::SftLora,
        Trainer::Dpo,
        Trainer::Kto,
        Trainer::Embedding,
        Trainer::Colbert,
        Trainer::VlmSft,
        Trainer::VlmDpo,
        Trainer::Grpo,
        Trainer::VlmGrpo,
        Trainer::MoeSft,
        Trainer::MoeDpo,
        Trainer::MoeSftEp,
        Trainer::Qat,
        Trainer::Evaluation,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Trainer::Sft => "SFT",
            Trainer::SftLora => "SFT + LoRA",
            Trainer::Dpo => "DPO",
            Trainer::Kto => "KTO",
            Trainer::Embedding => "Embedding",
            Trainer::Colbert => "ColBERT",
            Trainer::VlmSft => "VLM SFT",
            Trainer::VlmDpo => "VLM DPO",
            Trainer::Grpo => "GRPO",
            Trainer::VlmGrpo => "VLM GRPO",
            Trainer::MoeSft => "MoE SFT",
            Trainer::MoeDpo => "MoE DPO",
            Trainer::MoeSftEp => "MoE SFT · EP",
            Trainer::Qat => tr("QAT (option)"),
            Trainer::Evaluation => tr("Evaluation"),
        }
    }

    pub fn kind(self) -> Kind {
        match self {
            Trainer::Sft | Trainer::SftLora | Trainer::Qat | Trainer::Evaluation => Kind::Sft,
            Trainer::Dpo => Kind::Dpo,
            Trainer::Kto => Kind::Kto,
            Trainer::Embedding => Kind::Embedding,
            Trainer::Colbert => Kind::Colbert,
            Trainer::VlmSft => Kind::VlmSft,
            Trainer::VlmDpo => Kind::VlmDpo,
            Trainer::Grpo => Kind::Grpo,
            Trainer::VlmGrpo => Kind::VlmGrpo,
            Trainer::MoeSft | Trainer::MoeSftEp => Kind::MoeSft,
            Trainer::MoeDpo => Kind::MoeDpo,
        }
    }

    /// The key of the tile (widget names, captures).
    pub fn key(self) -> &'static str {
        match self {
            Trainer::SftLora => "sft_lora",
            Trainer::MoeSftEp => "moe_sft_ep",
            Trainer::Qat => "qat",
            Trainer::Evaluation => "evaluation",
            t => t.kind().training_type(),
        }
    }

    pub fn from_key(k: &str) -> Option<Trainer> {
        Trainer::ALL.into_iter().find(|t| t.key() == k)
    }

    /// Why this type cannot train on this computer now; `None` when it can. The configuration can always be written.
    pub fn not_here(self) -> Option<String> {
        let k = self.kind();
        if matches!(k, Kind::MoeSft | Kind::MoeDpo) {
            return Some(tr("There is no MoE model in the LFM3 family.").into());
        }
        if k.is_vision() {
            return Some(tr("It trains on images, and datasets here hold only text.").into());
        }
        None
    }

    /// What its dataset has to be.
    fn format(self) -> Option<Format> {
        Some(match self.kind() {
            Kind::Sft | Kind::MoeSft => Format::Sft,
            Kind::Dpo | Kind::MoeDpo => Format::Dpo,
            Kind::Kto => Format::Kto,
            Kind::Grpo => Format::Grpo,
            Kind::Embedding | Kind::Colbert => Format::Retrieval,
            Kind::VlmSft | Kind::VlmDpo | Kind::VlmGrpo => return None,
        })
    }

    /// The export can train this type.
    pub fn takes(self, x: &ExportRow) -> bool {
        self.format().is_some_and(|f| x.format() == Some(f))
    }
}

// ---------------------------------------------------------------------------------------------------------- settings

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ty {
    Int(i64, i64),
    Num(f64, f64),
    Bool,
    One(&'static [&'static str]),
    Text,
}

/// A setting of the simple form.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Field {
    pub key: &'static str,
    pub ty: Ty,
    pub default: &'static str,
}

const fn field(key: &'static str, ty: Ty, default: &'static str) -> Field {
    Field { key, ty, default }
}

const LR: Ty = Ty::Num(1e-9, 0.1);
const BATCH: Ty = Ty::Int(1, 64);
const EPOCHS: Ty = Ty::Num(0.01, 100.0);
const LENGTH: Ty = Ty::Int(64, 32_768);
const SCHEDULERS: Ty = Ty::One(&["linear", "cosine", "constant", "constant_with_warmup"]);
const WARMUP: Ty = Ty::Num(0.0, 0.9);

impl Field {
    /// The name the person reads: plain words where there are some, the training tool's own key otherwise.
    pub fn name(&self) -> &'static str {
        match self.key {
            "num_train_epochs" => tr("Epochs"),
            "per_device_train_batch_size" => tr("Batch per device"),
            "learning_rate" => tr("Learning rate"),
            "max_length" => tr("Max. length"),
            "lr_scheduler_type" => tr("Scheduler"),
            "warmup_ratio" => tr("Warmup"),
            k => k,
        }
    }
}

/// The simple form of a type, six settings as drawn. Only keys the pinned training tool (TRL 1.9) takes: a key it
/// would drop in silence is not offered.
pub fn fields(t: Trainer) -> Vec<Field> {
    let epochs = |d| field("num_train_epochs", EPOCHS, d);
    let batch = |d| field("per_device_train_batch_size", BATCH, d);
    let lr = |d| field("learning_rate", LR, d);
    let length = |d| field("max_length", LENGTH, d);
    match t {
        Trainer::Sft => {
            vec![epochs("1"), batch("4"), lr("2e-5"), length("512"), field("lr_scheduler_type", SCHEDULERS, "linear"), field("warmup_ratio", WARMUP, "0.1")]
        }
        Trainer::SftLora | Trainer::Qat | Trainer::Evaluation => {
            vec![epochs("1"), batch("8"), lr("2e-4"), length("512"), field("lr_scheduler_type", SCHEDULERS, "linear"), field("warmup_ratio", WARMUP, "0.1")]
        }
        Trainer::Dpo => vec![
            field("beta", Ty::Num(1e-4, 10.0), "0.1"),
            field("loss_type", Ty::One(&["sigmoid", "hinge", "ipo"]), "sigmoid"),
            lr("1e-6"),
            epochs("1"),
            batch("4"),
            length("1024"),
        ],
        Trainer::Kto => vec![
            field("desirable_weight", Ty::Num(0.01, 100.0), "1.0"),
            field("undesirable_weight", Ty::Num(0.01, 100.0), "1.0"),
            field("beta", Ty::Num(1e-4, 10.0), "0.1"),
            length("2048"),
            batch("4"),
            lr("1e-6"),
        ],
        Trainer::Grpo | Trainer::VlmGrpo => vec![
            field("num_generations", Ty::Int(2, 16), "4"),
            field("max_completion_length", Ty::Int(8, 4096), "160"),
            field("beta", Ty::Num(0.0, 10.0), "0.0"),
            field("epsilon", Ty::Num(0.001, 1.0), "0.2"),
            field("loss_type", Ty::One(&["dapo", "grpo", "bnpo"]), "dapo"),
            batch("4"),
        ],
        Trainer::Embedding => vec![
            field("loss", Ty::One(&["multiple_negatives_ranking", "cached_multiple_negatives_ranking"]), "multiple_negatives_ranking"),
            field("prompts.query", Ty::Text, "query: "),
            field("prompts.positive", Ty::Text, "document: "),
            batch("16"),
            lr("2e-5"),
            epochs("3"),
        ],
        Trainer::Colbert => {
            vec![field("loss", Ty::One(&["contrastive", "cached_contrastive"]), "contrastive"), field("temperature", Ty::Num(0.001, 1.0), "0.02"), batch("16"), lr("2e-5"), epochs("3")]
        }
        Trainer::VlmSft => vec![
            field("min_image_tokens", Ty::Int(1, 4096), "64"),
            field("max_image_tokens", Ty::Int(1, 4096), "256"),
            field("do_image_splitting", Ty::Bool, "true"),
            field("freeze_vision_encoder", Ty::Bool, "true"),
            lr("5e-5"),
            epochs("1"),
        ],
        Trainer::VlmDpo => vec![
            field("beta", Ty::Num(1e-4, 10.0), "0.1"),
            field("max_image_tokens", Ty::Int(1, 4096), "256"),
            field("do_image_splitting", Ty::Bool, "true"),
            lr("5e-7"),
            epochs("1"),
            length("4096"),
        ],
        Trainer::MoeSft | Trainer::MoeDpo | Trainer::MoeSftEp => vec![
            field("aux_loss_coef", Ty::Num(0.0, 1.0), "0.01"),
            field("z_loss_coef", Ty::Num(0.0, 1.0), "0.001"),
            field("expert_parallel_size", Ty::Int(1, 64), if matches!(t, Trainer::MoeSftEp) { "2" } else { "1" }),
            lr("1e-5"),
            epochs("1"),
            batch("1"),
        ],
    }
}

const COMMON: &[(&str, Ty)] = &[
    ("weight_decay", Ty::Num(0.0, 1.0)),
    ("warmup_ratio", WARMUP),
    ("lr_scheduler_type", SCHEDULERS),
    ("max_grad_norm", Ty::Num(0.0, 1000.0)),
    ("max_steps", Ty::Int(1, 1_000_000)),
    // the validation set is measured every so many steps, not at each epoch
    ("eval_steps", Ty::Int(1, 1_000_000)),
    ("label_smoothing_factor", Ty::Num(0.0, 0.9)),
    ("neftune_noise_alpha", Ty::Num(0.0, 100.0)),
    ("optim", Ty::One(&["adamw_torch", "adamw_torch_fused", "adafactor", "sgd"])),
    ("adam_beta1", Ty::Num(0.0, 0.9999)),
    ("adam_beta2", Ty::Num(0.0, 0.99999)),
    ("adam_epsilon", Ty::Num(1e-12, 0.1)),
    ("seed", Ty::Int(0, 4_294_967_295)),
    ("gradient_accumulation_steps", Ty::Int(1, 1024)),
];
const DPO_ONLY: &[(&str, Ty)] = &[("label_smoothing", Ty::Num(0.0, 0.5)), ("precompute_ref_log_probs", Ty::Bool)];
const GRPO_ONLY: &[(&str, Ty)] = &[
    ("learning_rate", LR),
    ("num_train_epochs", EPOCHS),
    ("temperature", Ty::Num(0.01, 5.0)),
    ("top_p", Ty::Num(0.01, 1.0)),
    ("top_k", Ty::Int(0, 1000)),
    ("min_p", Ty::Num(0.0, 1.0)),
    ("repetition_penalty", Ty::Num(0.5, 3.0)),
    ("scale_rewards", Ty::One(&["group", "batch", "none"])),
    ("mask_truncated_completions", Ty::Bool),
];
const KTO_ONLY: &[(&str, Ty)] = &[("num_train_epochs", EPOCHS)];

/// The keys the advanced box takes for a type, besides the simple form's. Nothing else reaches the job.
fn advanced_keys(t: Trainer) -> Vec<(&'static str, Ty)> {
    let form: HashSet<&str> = fields(t).iter().map(|f| f.key).collect();
    let more: &[(&str, Ty)] = match t.kind() {
        Kind::Dpo | Kind::VlmDpo => DPO_ONLY,
        Kind::Grpo | Kind::VlmGrpo => GRPO_ONLY,
        Kind::Kto => KTO_ONLY,
        _ => &[],
    };
    let retrieval = t.kind().is_retrieval();
    COMMON
        .iter()
        .chain(more)
        .copied()
        // the retrieval losses do not accumulate
        .filter(|(k, _)| !form.contains(k) && !(retrieval && *k == "gradient_accumulation_steps"))
        .collect()
}

/// More keys Kalango Train sets or leaves alone, besides the runner's own list ([`job::RESERVED`]).
const OURS: &[&str] = &["fp16", "save_total_limit", "generation_batch_size", "remove_unused_columns", "dataloader_num_workers"];

/// The number of one-letter changes from `a` to `b`.
fn distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let here = if ca == *cb { diagonal } else { 1 + diagonal.min(row[j]).min(row[j + 1]) };
            diagonal = std::mem::replace(&mut row[j + 1], here);
        }
    }
    row[b.len()]
}

/// The key the person most likely meant.
fn meant(t: Trainer, key: &str) -> Option<&'static str> {
    let near = |k: &&'static str| distance(key, k) <= 2;
    let form = fields(t).into_iter().map(|f| f.key);
    form.chain(advanced_keys(t).into_iter().map(|(k, _)| k)).filter(near).min_by_key(|k| distance(key, k))
}

/// The text of a value as the key takes it, or what it takes.
fn value(ty: Ty, text: &str) -> Result<Value, String> {
    let t = text.trim();
    let dot = t.replace(',', ".");
    match ty {
        Ty::Int(lo, hi) => {
            t.parse::<i64>().ok().filter(|n| (lo..=hi).contains(n)).map(|n| json!(n)).ok_or_else(|| trf("a whole number from {min} to {max}", &[("min", lo.to_string()), ("max", hi.to_string())]))
        }
        Ty::Num(lo, hi) => dot
            .parse::<f64>()
            .ok()
            .filter(|n| n.is_finite() && (lo..=hi).contains(n))
            .map(|n| json!(n))
            .ok_or_else(|| trf("a number from {min} to {max}", &[("min", lo.to_string()), ("max", hi.to_string())])),
        Ty::Bool => match t.to_lowercase().as_str() {
            "true" | "on" | "yes" => Ok(json!(true)),
            "false" | "off" | "no" => Ok(json!(false)),
            _ => Err(tr("true or false").into()),
        },
        Ty::One(of) => of.iter().find(|o| **o == t).map(|o| json!(o)).ok_or_else(|| trf("one of: {list}", &[("list", of.join(", "))])),
        Ty::Text if crate::plain::name(text).is_err() => Err(tr("a short line of text").into()),
        Ty::Text => Ok(json!(text)),
    }
}

// ------------------------------------------------------------------------------------------------------- the machine

/// A base model on this computer (or not).
#[derive(Clone, Debug, PartialEq)]
pub struct Base {
    pub id: &'static str,
    /// The size of its weights, when they are here.
    pub bytes: Option<u64>,
    pub licence: Option<PathBuf>,
}

impl Base {
    pub fn short(&self) -> &'static str {
        self.id.rsplit('/').next().unwrap_or(self.id)
    }
}

#[cfg(not(test))]
const CHAT: &[&str] = &["LiquidAI/LFM3-1.7B"];
/// The tests' base is an invented one first: the real one has to be, file by file, the one whose code was read.
#[cfg(test)]
const CHAT: &[&str] = &["LiquidAI/LFM3-teste", "LiquidAI/LFM3-1.7B"];
const VISION: &[&str] = &["LiquidAI/LFM3-VL-2B"];
const EMBEDDING: &[&str] = &["LiquidAI/LFM2.5-Embedding-350M"];
const COLBERT: &[&str] = &["LiquidAI/LFM2.5-ColBERT-350M"];

/// The bases a type may start from: LFM3 only, and the two LFM2.5 of retrieval while no LFM3 one exists.
pub fn bases_of(k: Kind) -> &'static [&'static str] {
    match k {
        Kind::Embedding => EMBEDDING,
        Kind::Colbert => COLBERT,
        k if k.is_vision() => VISION,
        _ => CHAT,
    }
}

/// The model as the trainer would load it: the size and the licence are of that one revision.
fn find_base(hub: &Path, id: &'static str) -> Base {
    let mut b = Base { id, bytes: None, licence: None };
    let Some((_, snap)) = code::snapshot(hub, id) else { return b };
    let files = std::fs::read_dir(&snap).into_iter().flatten().flatten();
    let weights: u64 =
        files.filter(|f| f.path().extension().is_some_and(|e| e == "safetensors")).filter_map(|f| std::fs::metadata(f.path()).ok()).map(|m| m.len()).sum();
    if weights > 0 {
        b.bytes = Some(weights);
        b.licence = Some(snap.join("LICENSE")).filter(|l| l.is_file());
    }
    b
}

/// The size of a base's weights in the cache.
pub fn base_bytes(id: &str) -> Option<u64> {
    let id = CHAT.iter().find(|b| **b == id)?;
    find_base(&hub_cache(), id).bytes
}

/// The licence of the LFM3 family, from the main base on this computer.
pub fn family_licence(data_dir: &Path) -> Option<Licence> {
    CHAT.iter().find_map(|id| licence(data_dir, &find_base(&hub_cache(), id)))
}

/// Whether an export still is what its version holds now.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SetCheck {
    /// The sealed evaluation versions the set was compared with ("avaliação-congelada v1").
    pub frozen: Option<String>,
    /// Lines of the files that are not approved items of the version, that its evaluation now holds, that are there
    /// once more than approved, or that are missing.
    pub stale: usize,
    /// Items of the version the evaluation holds (they stay out of an export).
    pub contaminated: usize,
    pub approved: usize,
    /// Items whose content came from outside (approved one by one by the person).
    pub outside: usize,
    /// GRPO lines without a `solution`, which the accuracy reward compares with.
    pub unsolved: usize,
    /// The lines compared.
    pub train: usize,
    pub validation: usize,
    /// The SHA-256 of the very bytes compared; an empty or missing validation file is not here.
    pub files: Vec<(PathBuf, String)>,
    /// Why it could not be compared.
    pub error: Option<String>,
}

impl SetCheck {
    pub fn clean(&self) -> bool {
        self.error.is_none() && self.stale == 0
    }
}

/// Compares the files of an export with the approved items of its version, line by line: what trains is what was
/// approved, is not in the frozen evaluation, and was not changed by hand. Whatever cannot be read was not compared, and
/// is an error.
pub fn check_export(data_dir: &Path, x: &ExportRow) -> SetCheck {
    if pretended() {
        let (train, validation) = x.card.as_ref().map_or((x.rows, 0), |c| (c.train, c.validation));
        let files = std::iter::once(x.train.clone()).chain(cycle::validation_of(&x.train));
        let files = files.filter_map(|f| Some((f.clone(), train_runner::consent::sha256_file(&f).ok()?))).collect();
        return SetCheck { frozen: Some("congelada v1".into()), approved: train + validation, train, validation, files, ..Default::default() };
    }
    let fail = |e: String| SetCheck { error: Some(e), ..Default::default() };
    let Some(card) = &x.card else {
        return fail(tr("This export does not say which dataset version it came from. Export it again.").into());
    };
    let Some(format) = x.format() else { return fail(tr("This kind of dataset does not train a model.").into()) };
    let mut o = Config::load(data_dir).store_options();
    o.read_only = true;
    let store = match Store::open_with(data_dir, o) {
        Ok(s) => s,
        Err(e) => return fail(e.to_string()),
    };
    let found = (|| {
        let name_of = |id: i64| Ok::<_, train_store::StoreError>(store.list_datasets()?.into_iter().find(|d| d.id == id).map(|d| d.name));
        // the card is a file beside the data: what it says of itself is what the store says of that version
        let of = match store.versions_by_id(card.version_id)? {
            Some(v) => name_of(v.dataset_id)?.map(|name| (name, v.n)),
            None => None,
        };
        let (train, validation, report) = train_curate::export::training_items(&store, card.version_id)?;
        let records = store.item_records(card.version_id, Some(train_core::privacy::ItemStatus::Approved))?;
        // each approved line, and how many times it was approved
        let mut lines: [HashMap<String, usize>; 2] = Default::default();
        for (set, items) in lines.iter_mut().zip([&train, &validation]) {
            for l in to_jsonl(format, items).0.lines() {
                *set.entry(l.to_owned()).or_default() += 1;
            }
        }
        let mut frozen = Vec::new();
        for v in store.sealed_versions()? {
            if let Some(ver) = store.versions_by_id(v)? {
                let name = name_of(ver.dataset_id)?.unwrap_or_default();
                frozen.push(format!("{name} v{}", ver.n));
            }
        }
        Ok::<_, train_store::StoreError>((of, lines, report, records, frozen))
    })();
    let (of, mut lines, report, records, frozen) = match found {
        Ok(f) => f,
        Err(e) => return fail(e.to_string()),
    };
    if of.as_ref() != Some(&(card.dataset.clone(), card.version)) {
        return fail(tr("The export's card does not match the version it names. Export it again.").into());
    }
    let (mut stale, mut unsolved, mut counted, mut files) = (0, 0, [0, 0], Vec::new());
    let parts = [x.train.clone(), x.train.with_file_name("validation.jsonl")];
    for (i, (file, set)) in parts.into_iter().zip(&mut lines).enumerate() {
        let bytes = match train_runner::files::bytes(&file, train_runner::files::LARGE) {
            Ok(b) => b,
            // only a part that is not there counts as empty; one that cannot be read was not compared
            Err(e) if i == 1 && e.kind() == std::io::ErrorKind::NotFound => {
                stale += set.values().sum::<usize>();
                continue;
            }
            Err(e) => return fail(format!("{}: {e}", file.display())),
        };
        let hash = sha(&bytes);
        let text = match crate::plain::decode(bytes) {
            Ok(t) => t,
            Err(e) => return fail(format!("{}: {e}", file.display())),
        };
        if i == 0 || !text.is_empty() {
            files.push((file, hash));
        }
        for l in text.lines().filter(|l| !l.trim().is_empty()) {
            counted[i] += 1;
            match set.get_mut(l).filter(|n| **n > 0) {
                Some(n) => *n -= 1,
                None => stale += 1,
            }
            let solved = || serde_json::from_str::<Value>(l).is_ok_and(|v| v["solution"].is_string());
            unsolved += usize::from(format == Format::Grpo && !solved());
        }
        stale += set.values().sum::<usize>();
    }
    SetCheck {
        frozen: frozen.last().cloned(),
        stale,
        unsolved,
        contaminated: report.contaminated.len(),
        approved: records.len(),
        outside: records.iter().filter(|r| matches!(r.provenance, train_core::provenance::Provenance::External(_))).count(),
        train: counted[0],
        validation: counted[1],
        files,
        error: None,
    }
}

/// Captures only: the pictures' exports are invented and have no store behind them.
fn pretended() -> bool {
    cfg!(feature = "test-geometry") && std::env::var_os("KALANGO_TRAIN_CAPTURA_MEU").is_some()
}

/// What the composer reads of the computer, off the main loop.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Machine {
    /// Why the training tool cannot run.
    pub tool: Option<String>,
    /// This system cannot isolate the training, and why: nothing installed here changes that.
    pub no_isolation: Option<String>,
    /// It is not there at all: Ambiente installs it.
    pub tool_absent: bool,
    pub bases: Vec<Base>,
    pub exports: Vec<ExportRow>,
    pub checks: Vec<(String, SetCheck)>,
    pub gpu: Option<GpuState>,
    pub cap_percent: u32,
    pub disk_free: Option<u64>,
    pub rewards: Vec<RewardRow>,
    /// Seconds per unit of work ([`effort`]) of the last run of each type, by `training_type`.
    pub speed: BTreeMap<String, f64>,
}

impl Machine {
    pub fn read(data_dir: &Path) -> Machine {
        let exports = cycle::exports(data_dir);
        let hub = hub_cache();
        let tool = train_runner::env::Tool::locate().err();
        #[allow(unused_mut)]
        let mut machine = Machine {
            tool: tool.as_ref().map(ToString::to_string),
            no_isolation: train_setup::install::Setup::system()
                .machine()
                .iter()
                .find(|b| matches!(b, train_setup::install::Blocker::Kernel(_)))
                .map(crate::setup::why),
            tool_absent: matches!(tool, Some(ToolError::Missing(_) | ToolError::NoVenv(_))),
            bases: [CHAT, VISION, EMBEDDING, COLBERT].concat().into_iter().map(|id| find_base(&hub, id)).collect(),
            checks: exports.iter().map(|x| (x.name.clone(), check_export(data_dir, x))).collect(),
            exports,
            gpu: gpu::query().ok(),
            cap_percent: vram_cap(data_dir),
            disk_free: disk_free(data_dir),
            rewards: crate::rewards::list(data_dir),
            speed: speeds(data_dir),
        };
        // the captures of a computer without the tool, or that cannot train
        #[cfg(feature = "test-geometry")]
        match std::env::var("KALANGO_TRAIN_CAPTURA_AMBIENTE").as_deref() {
            Ok("nao-instalado") => (machine.tool, machine.tool_absent) = (Some(String::new()), true),
            Ok("indisponivel") => machine.no_isolation = Some(crate::setup::why(&train_setup::install::Blocker::Unconfirmed)),
            _ => {}
        }
        machine
    }

    pub fn base(&self, id: &str) -> Option<&Base> {
        self.bases.iter().find(|b| b.id == id)
    }

    pub fn check(&self, export: &str) -> Option<&SetCheck> {
        self.checks.iter().find(|(n, _)| n == export).map(|(_, c)| c)
    }
}

/// How many times a job goes over its `rows`: `max_steps`, when set, decides instead of the epochs (the trainer's own
/// rule). GRPO counts the answers it writes: a batch is of answers, `num_generations` of them for each row.
fn passes(epochs: f64, rows: f64, step: f64, max_steps: Option<f64>, generations: f64) -> f64 {
    max_steps.map_or(epochs, |s| s * step / (rows * generations).max(1.0))
}

/// What a job has to get through, in rows read (for GRPO, in tokens written): what its time grows with.
fn effort(rows: f64, passes: f64, written: Option<(f64, f64)>) -> f64 {
    rows * passes * written.map_or(1.0, |(generations, length)| generations * length)
}

/// GRPO's answers for each row and the longest one, from a getter of its settings.
fn written(kind: &str, get: impl Fn(&str) -> Option<f64>) -> Option<(f64, f64)> {
    kind.ends_with("grpo").then(|| (get("num_generations").unwrap_or(8.0), get("max_completion_length").unwrap_or(256.0)))
}

/// [`passes`] and [`effort`] of a job over `rows`.
fn effort_of(s: &JobSpec, rows: usize) -> (f64, f64) {
    let get = |k: &str| s.extra.get(k).and_then(Value::as_f64);
    let w = written(s.kind.training_type(), get);
    let p = passes(s.epochs, rows as f64, f64::from(s.batch) * f64::from(s.grad_accum), get("max_steps"), w.map_or(1.0, |w| w.0));
    (p, effort(rows as f64, p, w))
}

/// Seconds per unit of work of the last finished run of each type: the only basis for a time before a run.
fn speeds(data_dir: &Path) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for (work, st) in monitor::runs(&Paths::for_data(data_dir)) {
        let rows = st.dataset.as_ref().and_then(|c| c["train"].as_f64()).unwrap_or(0.0);
        let yaml = train_runner::files::text(&work.join("trabalho.yaml"), train_runner::files::SMALL).unwrap_or_default();
        let get = |k: &str| monitor::yaml_value(&yaml, k).and_then(|v| v.parse::<f64>().ok());
        let w = written(&st.kind, get);
        let step = get("per_device_train_batch_size").unwrap_or(1.0) * get("gradient_accumulation_steps").unwrap_or(1.0);
        let n = effort(rows, passes(st.epochs, rows, step, get("max_steps").filter(|s| *s > 0.0), w.map_or(1.0, |w| w.0)), w);
        if st.success != Some(true) || n <= 0.0 || out.contains_key(&st.kind) {
            continue;
        }
        if let (Some(s), _) = run::final_metrics(&run::log_tail(&work, run::LOG, 64 * 1024).unwrap_or_default()) {
            if s.is_finite() {
                out.insert(st.kind, s / n);
            }
        }
    }
    out
}

/// The free bytes of the disk `dir` is on.
pub fn disk_free(dir: &Path) -> Option<u64> {
    if pretended() {
        // the pictures' home is in memory
        return Some(212_000_000_000);
    }
    use gtk::gio::prelude::FileExt;
    let i = gtk::gio::File::for_path(dir).query_filesystem_info("filesystem::free", gtk::gio::Cancellable::NONE).ok()?;
    Some(i.attribute_uint64("filesystem::free"))
}

/// The MiB a run may use now: the person's ceiling, and never the last 2 GiB of the free memory.
pub fn gpu_room(g: &GpuState, cap_percent: u32) -> u64 {
    (g.free_mib() * u64::from(cap_percent) / 100).min(g.free_mib().saturating_sub(RESERVE_MIB))
}

/// The person's VRAM ceiling, in percent. Settings that exist and cannot be read give the lowest one: what she chose is
/// not known.
pub fn vram_cap(data_dir: &Path) -> u32 {
    match std::fs::read(data_dir.join("config.json")) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Config::default(),
        Ok(b) => match serde_json::from_slice::<Config>(&b) {
            Ok(c) => c,
            Err(_) => return 10,
        },
        Err(_) => return 10,
    }
    .training
    .vram_cap_percent
    .clamp(10, 100)
}

/// Kept free for what else draws on the GPU (the CLI's own default).
const RESERVE_MIB: u64 = 2048;

/// The disk a job over `rows` takes at its peak, its GGUF included.
pub fn disk_need_of(s: &JobSpec, weights: u64, rows: usize) -> u64 {
    train_export::sizes::training_need(weights, Some(s.qat.and_then(Qat::gguf_quant).unwrap_or("Q4_K_M")), s.qat.is_some(), s.lora.is_some(), effort_of(s, rows).0)
}

// --------------------------------------------------------------------------------------------------------- the draft

/// The adapter as typed.
#[derive(Clone, Debug, PartialEq)]
pub struct Adapter {
    pub on: bool,
    pub r: String,
    pub alpha: String,
    pub dropout: String,
}

/// What the person has picked so far.
#[derive(Clone, Debug, PartialEq)]
pub struct Draft {
    pub trainer: Trainer,
    pub base: &'static str,
    /// The export's folder name.
    pub export: Option<String>,
    /// The simple form, by key (missing: the default).
    pub typed: BTreeMap<&'static str, String>,
    pub adapter: Adapter,
    pub qat: Option<Qat>,
    /// The advanced box: `key: value`, one per line.
    pub extra: String,
    /// The reward functions on, with their weights as typed.
    pub rewards: BTreeMap<String, String>,
    /// The name of the model it makes (empty: the default one).
    pub name: String,
}

impl Draft {
    pub fn new(trainer: Trainer, m: &Machine) -> Draft {
        let mut d = Draft {
            trainer,
            base: "",
            export: None,
            typed: BTreeMap::new(),
            adapter: Adapter { on: true, r: "8".into(), alpha: "16".into(), dropout: "0.1".into() },
            qat: None,
            extra: String::new(),
            rewards: BTreeMap::new(),
            name: String::new(),
        };
        d.pick(trainer, m);
        d
    }

    /// Another type: its own defaults, and an export it can use. The adapter, the name and the advanced text stay.
    pub fn pick(&mut self, t: Trainer, m: &Machine) {
        self.trainer = t;
        self.base = bases_of(t.kind())[0];
        self.typed.clear();
        self.adapter.on = t != Trainer::Sft && !t.kind().is_retrieval();
        self.qat = (t == Trainer::Qat).then_some(Qat::GgufQ4_0);
        if matches!(t, Trainer::Grpo | Trainer::VlmGrpo) && self.rewards.is_empty() {
            // the two that come with the training tool; the person's own she turns on herself
            let ready = m.rewards.iter().filter(|r| r.state == crate::rewards::State::Ready);
            self.rewards = ready.map(|r| (r.id.clone(), cycle::decimal(r.weight, 1))).collect();
        }
        if !self.export.as_ref().is_some_and(|e| m.exports.iter().any(|x| x.name == *e && t.takes(x))) {
            self.export = m.exports.iter().find(|x| t.takes(x)).map(|x| x.name.clone());
        }
    }

    pub fn text(&self, f: &Field) -> String {
        self.typed.get(f.key).cloned().unwrap_or_else(|| f.default.to_owned())
    }

    pub fn export_row<'a>(&self, m: &'a Machine) -> Option<&'a ExportRow> {
        let name = self.export.as_ref()?;
        m.exports.iter().find(|x| x.name == *name)
    }
}

/// What a problem's button does.
#[derive(Clone, Debug, PartialEq)]
pub enum Fix {
    /// A key of the advanced box, and the one meant.
    Rename(String, &'static str),
    UseLora,
    Datasets,
    Rewards,
    Environment,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Problem {
    /// `Error` stops the run; `Warn` does not.
    pub tone: Tone,
    pub title: String,
    pub text: String,
    pub fix: Option<Fix>,
}

/// The numbers shown before anything runs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Estimate {
    pub need_mib: u64,
    pub free_mib: u64,
    pub room_mib: u64,
    /// The batch that fits now (smaller than asked, maybe).
    pub batch: Option<u32>,
    pub seconds: Option<f64>,
    pub disk_need: Option<u64>,
    pub disk_free: Option<u64>,
}

/// A draft looked at whole.
#[derive(Clone, Debug, PartialEq)]
pub struct Checked {
    /// The job as it would be written (a missing dataset shows as a blank path).
    pub spec: JobSpec,
    pub problems: Vec<Problem>,
    /// Lines of the advanced box left out of the job.
    pub dropped: Vec<String>,
    pub estimate: Option<Estimate>,
}

impl Checked {
    pub fn ready(&self) -> bool {
        self.problems.iter().all(|p| p.tone != Tone::Error)
    }
}

/// Turns the draft into a job and says everything that stops it, the most basic first.
pub fn check(d: &Draft, m: &Machine) -> Checked {
    let mut problems: Vec<Problem> = Vec::new();
    let mut error = |title: &str, text: String, fix: Option<Fix>| problems.push(Problem { tone: Tone::Error, title: title.to_owned(), text, fix });
    let t = d.trainer;
    let k = t.kind();
    let not_here = t.not_here();
    if let Some(why) = &not_here {
        error(tr("Configuration only"), why.clone(), None);
    } else if let Some(why) = &m.no_isolation {
        error(tr("Training unavailable on this computer"), why.clone(), None);
    } else if let Some(why) = &m.tool {
        let (title, text) = if m.tool_absent {
            (tr("The training environment is not installed"), tr("Without it no training starts. You see everything that is fetched before you accept.").to_owned())
        } else {
            (tr("The training tool is not ready"), why.clone())
        };
        error(title, text, Some(Fix::Environment));
    }
    let base = m.base(d.base);
    if not_here.is_none() && base.is_none_or(|b| b.bytes.is_none()) {
        error(
            tr("The base model is not on this computer"),
            trf("{model} has to be in the Hugging Face cache. Kalango Train does not download models yet.", &[("model", d.base.to_owned())]),
            None,
        );
    }

    let row = d.export_row(m);
    let data = row.map(|x| x.train.clone());
    if not_here.is_none() {
        match (row, row.and_then(|x| m.check(&x.name))) {
            (None, _) => error(tr("No dataset for this type"), trf("{type} needs an exported dataset of its own kind.", &[("type", t.title().to_owned())]), Some(Fix::Datasets)),
            (_, Some(SetCheck { error: Some(why), .. })) => error(tr("The dataset could not be checked"), why.clone(), Some(Fix::Datasets)),
            (_, Some(c)) if c.stale > 0 => error(
                tr("The dataset changed after the export"),
                trf("{n} of its lines are not the approved ones of the version: changed, missing, repeated, or in the frozen evaluation now. Export it again.", &[("n", thousands(c.stale as i64))]),
                Some(Fix::Datasets),
            ),
            _ => {}
        }
    }

    // the settings
    let mut spec = JobSpec {
        name: format!("app_{}", safe(d.export.as_deref().unwrap_or(t.key()))),
        kind: k,
        base_model: d.base.to_owned(),
        val_path: data.as_ref().and_then(|t| cycle::validation_of(t)),
        train_path: data.unwrap_or_default(),
        epochs: 1.0,
        batch: 1,
        grad_accum: 1,
        learning_rate: 1e-6,
        max_length: 1024,
        lora: None,
        beta: None,
        seed: 42,
        qat: d.qat,
        extra: Map::new(),
        rewards: Vec::new(),
        checkpoint: None,
    };
    let mut prompts = Map::new();
    for f in fields(t) {
        match value(f.ty, &d.text(&f)) {
            Ok(v) if f.key.starts_with("prompts.") => {
                prompts.insert(f.key[8..].to_owned(), v);
            }
            Ok(v) => put(&mut spec, f.key, v),
            Err(takes) => error(tr("A setting is not valid"), trf("{name} takes {what}.", &[("name", f.name().to_owned()), ("what", takes)]), None),
        }
    }
    if !prompts.is_empty() {
        spec.extra.insert("prompts".into(), Value::Object(prompts));
    }
    if t == Trainer::MoeSftEp || k.is_retrieval() {
        spec.lora = None;
    } else if d.adapter.on {
        let mut l = Lora::lfm3();
        let mut bad = |name: &str, takes: String| error(tr("A setting is not valid"), trf("{name} takes {what}.", &[("name", name.to_owned()), ("what", takes)]), None);
        match value(Ty::Int(1, 256), &d.adapter.r) {
            Ok(v) => l.r = v.as_u64().unwrap_or(8) as u32,
            Err(e) => bad("r", e),
        }
        match value(Ty::Int(1, 1024), &d.adapter.alpha) {
            Ok(v) => l.alpha = v.as_u64().unwrap_or(16) as u32,
            Err(e) => bad("alpha", e),
        }
        match value(Ty::Num(0.0, 0.9), &d.adapter.dropout) {
            Ok(v) => l.dropout = v.as_f64().unwrap_or(0.1),
            Err(e) => bad("dropout", e),
        }
        spec.lora = Some(l);
    }
    if matches!(k, Kind::Grpo | Kind::VlmGrpo) {
        for (id, weight) in &d.rewards {
            let Some(r) = m.rewards.iter().find(|r| r.id == *id) else { continue };
            match (r.usable(), value(Ty::Num(0.01, 100.0), weight)) {
                (Some(mut job), Ok(w)) => {
                    job.weight = w.as_f64().unwrap_or(1.0);
                    spec.rewards.push(job);
                }
                (None, _) => error(tr("A reward is blocked"), trf("{name} has to be reviewed before it runs.", &[("name", r.name.clone())]), Some(Fix::Rewards)),
                (_, Err(takes)) => error(tr("A setting is not valid"), trf("{name} takes {what}.", &[("name", r.name.clone()), ("what", takes)]), None),
            }
        }
        let unsolved = d.export_row(m).and_then(|x| m.check(&x.name)).map_or(0, |c| c.unsolved);
        if unsolved > 0 && spec.rewards.iter().any(|r| r.function == "accuracy_reward") {
            error(tr("Examples without an answer"), trf("{n} examples have no expected answer, and accuracy_reward compares with it. Turn it off, or give them one.", &[("n", thousands(unsolved as i64))]), None);
        }
        if d.rewards.is_empty() {
            error(tr("No reward picked"), tr("GRPO learns from a score: turn on at least one reward function.").into(), Some(Fix::Rewards));
        }
    }

    // the advanced box
    let mut dropped = Vec::new();
    let mut warnings = Vec::new();
    for line in d.extra.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let Some((key, text)) = line.split_once(':').map(|(a, b)| (a.trim(), b.trim().trim_matches('"'))) else {
            error(tr("A line is not a setting"), trf("\"{line}\" has to be written as key: value.", &[("line", line.to_owned())]), None);
            dropped.push(line.to_owned());
            continue;
        };
        // a setting of the form is told as such, though the runner also keeps it for itself
        let of_form = fields(t).iter().any(|f| f.key == key) || advanced_keys(t).iter().any(|(k, _)| *k == key);
        if !of_form && (OURS.contains(&key) || job::RESERVED.contains(&key)) {
            error(tr("A setting that is not yours to change"), trf("\"{key}\" decides what a run loads, writes or sends: Kalango Train sets it.", &[("key", key.to_owned())]), None);
            dropped.push(line.to_owned());
        } else if let Some(f) = fields(t).iter().find(|f| f.key == key) {
            error(tr("A setting twice"), trf("\"{key}\" is already in the simple form, as {name}.", &[("key", key.to_owned()), ("name", f.name().to_owned())]), None);
            dropped.push(line.to_owned());
        } else if let Some((name, ty)) = advanced_keys(t).into_iter().find(|(x, _)| *x == key) {
            match value(ty, text) {
                Ok(v) => put(&mut spec, name, v),
                Err(takes) => {
                    error(tr("A setting is not valid"), trf("{name} takes {what}.", &[("name", key.to_owned()), ("what", takes)]), None);
                    dropped.push(line.to_owned());
                }
            }
        } else {
            let near = meant(t, key);
            let mut text = unknown_key(key);
            if let Some(n) = near {
                text.push(' ');
                text.push_str(&trf("Probably a typo of {key}.", &[("key", n.to_owned())]));
            }
            warnings.push(Problem { tone: Tone::Warn, title: tr("Unknown key").into(), text, fix: near.map(|n| Fix::Rename(key.to_owned(), n)) });
            dropped.push(line.to_owned());
        }
    }

    // room on the GPU and on the disk
    let estimate = m.gpu.as_ref().filter(|_| not_here.is_none()).map(|g| {
        let e = gpu::estimate(&spec);
        let room = gpu_room(g, m.cap_percent);
        let weights = base.and_then(|b| b.bytes);
        Estimate {
            need_mib: e.at(spec.batch),
            free_mib: g.free_mib(),
            room_mib: room,
            batch: gpu::fit_batch(room, 0, e, spec.batch),
            seconds: row.zip(m.speed.get(k.training_type())).map(|(x, s)| s * effort_of(&spec, x.rows).1),
            disk_need: weights.map(|w| disk_need_of(&spec, w, row.map_or(0, |x| x.rows))),
            disk_free: m.disk_free,
        }
    });
    if not_here.is_none() && estimate.is_none() {
        error(tr("No GPU found"), tr("Training runs on this computer's NVIDIA GPU, and its driver did not answer.").into(), None);
    }
    if let Some(e) = &estimate {
        if e.disk_need.zip(e.disk_free).is_some_and(|(need, free)| need > free) {
            error(tr("Not enough disk space"), trf("It needs about {need}; {free} are free.", &[("need", cycle::gigabytes(e.disk_need.unwrap_or(0))), ("free", cycle::gigabytes(e.disk_free.unwrap_or(0)))]), None);
        }
        match e.batch {
            None if spec.lora.is_none() && !k.is_retrieval() => error(
                tr("Over the VRAM ceiling"),
                tr("Full training does not fit beside what uses the GPU now, even one example at a time. Use LoRA.").into(),
                Some(Fix::UseLora),
            ),
            None => error(tr("Over the VRAM ceiling"), tr("It does not fit in the free GPU memory, even one example at a time. Shorten the sequences, or free the GPU.").into(), None),
            Some(b) if b < spec.batch => warnings.push(Problem {
                tone: Tone::Warn,
                title: tr("The batch will be smaller").into(),
                text: trf("A batch of {n} does not fit in the memory that is free now; it would start with {fit}.", &[("n", spec.batch.to_string()), ("fit", b.to_string())]),
                fix: None,
            }),
            Some(_) => {}
        }
    }
    // the runner's own rules have the last word
    if problems.is_empty() {
        if let Err(e) = job::validate(&spec) {
            problems.push(Problem { tone: Tone::Error, title: tr("The trainer refuses this job").into(), text: e.to_string(), fix: None });
        }
    }
    problems.extend(warnings);
    Checked { spec, problems, dropped, estimate }
}

fn safe(name: &str) -> String {
    name.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect()
}

/// A setting in its place: the job's own field, or one more key of its configuration.
fn put(s: &mut JobSpec, key: &str, v: Value) {
    let int = v.as_u64().unwrap_or(1).min(u64::from(u32::MAX)) as u32;
    let num = v.as_f64().unwrap_or(0.0);
    match key {
        "num_train_epochs" => s.epochs = num,
        "per_device_train_batch_size" => s.batch = int,
        "gradient_accumulation_steps" => s.grad_accum = int,
        "learning_rate" => s.learning_rate = num,
        "max_length" => s.max_length = int,
        "seed" => s.seed = v.as_u64().unwrap_or(42),
        "beta" if matches!(s.kind, Kind::Dpo | Kind::VlmDpo | Kind::Kto) => s.beta = Some(num),
        _ => {
            s.extra.insert(key.to_owned(), v);
        }
    }
}

/// The job file for reading: what the runner writes, with the job first, then its data, its settings and its adapter;
/// plain words without quotes, short lists in one line, and the home folder as `~`.
pub fn yaml(s: &JobSpec) -> String {
    const ORDER: &[&str] = &["project_name", "model_name", "training_type", "dataset", "training_config", "rewards", "peft_config"];
    let home = std::env::var("HOME").unwrap_or_default();
    let word = |t: &str| -> String {
        let plain = t.strip_prefix('"').and_then(|t| t.strip_suffix('"')).filter(|t| !t.is_empty() && t.chars().all(|c| c.is_alphanumeric() || "_-./~".contains(c)) && !["no", "yes", "on", "off", "true", "false", "null"].contains(t) && t.parse::<f64>().is_err());
        let t = plain.unwrap_or(t);
        match t.strip_prefix(&home) {
            Some(rest) if home.len() > 1 && rest.starts_with('/') => format!("~{rest}"),
            _ => t.to_owned(),
        }
    };
    // (key, its lines)
    let mut blocks: Vec<(String, Vec<String>)> = Vec::new();
    for l in job::to_yaml(&job::compose(s)).lines() {
        let (pad, rest) = l.split_at(l.len() - l.trim_start().len());
        if let Some(item) = rest.strip_prefix("- ") {
            // a list goes on in the line of its key
            if let Some(last) = blocks.last_mut().and_then(|b| b.1.last_mut()) {
                let open = last.strip_suffix(']').map(|l| format!("{l}, ")).unwrap_or_else(|| format!("{last} ["));
                *last = format!("{open}{}]", word(item.trim()));
                continue;
            }
        }
        let (key, value) = rest.split_once(':').unwrap_or((rest, ""));
        let (key, value) = (word(key), word(value.trim()));
        let line = if value.is_empty() { format!("{pad}{key}:") } else { format!("{pad}{key}: {value}") };
        match blocks.last_mut().filter(|_| !pad.is_empty()) {
            Some((_, b)) if key == "extends" => b.insert(1, line),
            Some((_, b)) => b.push(line),
            None => blocks.push((key, vec![line])),
        }
    }
    blocks.sort_by_key(|(k, _)| ORDER.iter().position(|o| o == k).unwrap_or(ORDER.len()));
    blocks.into_iter().flat_map(|b| b.1).collect::<Vec<_>>().join("\n")
}

// ------------------------------------------------------------------------------------------------------- the licence

/// Which licence texts the person accepted, by base model (a file of the window's).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Acceptance {
    pub sha256: String,
    pub ts_ns: i64,
    pub who: String,
}

fn licences_path(data_dir: &Path) -> PathBuf {
    data_dir.join("licencas.json")
}

fn licences(data_dir: &Path) -> BTreeMap<String, Acceptance> {
    std::fs::read(licences_path(data_dir)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

pub fn sha(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    train_runner::consent::hex(&Sha256::digest(bytes))
}

/// The licence of a base: its text, and when the person accepted this very text.
#[derive(Clone, Debug, PartialEq)]
pub struct Licence {
    pub text: String,
    pub accepted_ns: Option<i64>,
}

pub fn licence(data_dir: &Path, base: &Base) -> Option<Licence> {
    let text = train_runner::files::text(base.licence.as_ref()?, train_runner::files::SMALL).ok().filter(|t| !t.trim().is_empty())?;
    crate::plain::check(&text, crate::plain::PROSE_LINE).ok()?;
    let accepted_ns = licences(data_dir).get(base.id).filter(|a| a.sha256 == sha(text.as_bytes())).map(|a| a.ts_ns);
    Some(Licence { text, accepted_ns })
}

/// Every licence of a base model the person accepted here: the model, when and who.
pub fn accepted_licences(data_dir: &Path) -> Vec<(String, i64, String)> {
    licences(data_dir).into_iter().map(|(base, a)| (base, a.ts_ns, a.who)).collect()
}

/// Records that the person accepted this text for `base`.
pub fn accept_licence(data_dir: &Path, base: &str, text: &str, who: &PersonApproval) -> Result<(), String> {
    let mut all = licences(data_dir);
    all.insert(base.to_owned(), Acceptance { sha256: sha(text.as_bytes()), ts_ns: who.ts_ns(), who: who.approver().to_owned() });
    write_json(&licences_path(data_dir), &all)
}

// -------------------------------------------------------------------------------------------- the review and the consent

/// Exactly what the person is asked to consent to: the job, its files by SHA-256, the base model and its licence.
#[derive(Clone, Debug)]
pub struct Review {
    /// The base model's files, at the revision in use, with their SHA-256.
    pub model: HubFiles,
    /// The images a vision dataset names, with theirs.
    pub images: Images,
    pub spec: JobSpec,
    pub export: ExportRow,
    pub name: String,
    pub check: SetCheck,
    pub base: Base,
    pub licence: Option<Licence>,
    pub seconds: Option<f64>,
    /// The batch asked for, when only a smaller one fits now: the job is the smaller one, and is what she consents to.
    pub asked_batch: Option<u32>,
    /// The checkpoint it goes on from, looked at file by file.
    pub resumes: Option<Found>,
    /// The data and the reward code, as they are now.
    files: Vec<(PathBuf, String)>,
    /// The cache of models the base was found in.
    hub: PathBuf,
}

/// The type a job is of.
fn trainer_of(s: &JobSpec) -> Trainer {
    match s.kind {
        Kind::Sft if s.qat.is_some() => Trainer::Qat,
        Kind::Sft if s.lora.is_some() => Trainer::SftLora,
        Kind::Sft => Trainer::Sft,
        Kind::Dpo => Trainer::Dpo,
        Kind::Kto => Trainer::Kto,
        Kind::Grpo => Trainer::Grpo,
        Kind::Embedding => Trainer::Embedding,
        Kind::Colbert => Trainer::Colbert,
        Kind::VlmSft => Trainer::VlmSft,
        Kind::VlmDpo => Trainer::VlmDpo,
        Kind::VlmGrpo => Trainer::VlmGrpo,
        Kind::MoeSft => Trainer::MoeSft,
        Kind::MoeDpo => Trainer::MoeDpo,
    }
}

/// The composer's rules on a job that may not come from it (the one of an older run, the one a closed window left in
/// the queue): only settings its type takes, with values in their range.
fn rules(s: &JobSpec) -> Result<(), String> {
    let t = trainer_of(s);
    if let Some(why) = t.not_here() {
        return Err(why);
    }
    let takes = |name: &str, ty: Ty, v: &Value| -> Result<(), String> {
        let text = v.as_str().map_or_else(|| v.to_string(), str::to_owned);
        match value(ty, &text) {
            Ok(ok) if ok == *v => Ok(()),
            Ok(_) => Err(trf("{name} takes {what}.", &[("name", crate::plain::shown(name)), ("what", tr("another kind of value").into())])),
            Err(what) => Err(trf("{name} takes {what}.", &[("name", crate::plain::shown(name)), ("what", what)])),
        }
    };
    takes("num_train_epochs", EPOCHS, &json!(s.epochs))?;
    takes("per_device_train_batch_size", BATCH, &json!(s.batch))?;
    takes("gradient_accumulation_steps", Ty::Int(1, 1024), &json!(s.grad_accum))?;
    takes("learning_rate", LR, &json!(s.learning_rate))?;
    takes("max_length", LENGTH, &json!(s.max_length))?;
    takes("seed", Ty::Int(0, 4_294_967_295), &json!(s.seed))?;
    if let Some(b) = s.beta {
        takes("beta", Ty::Num(1e-4, 10.0), &json!(b))?;
    }
    if let Some(l) = &s.lora {
        takes("r", Ty::Int(1, 256), &json!(l.r))?;
        takes("alpha", Ty::Int(1, 1024), &json!(l.alpha))?;
        takes("dropout", Ty::Num(0.0, 0.9), &json!(l.dropout))?;
        if l.target_modules != Lora::lfm3().target_modules {
            return Err(trf("\"{key}\" decides what a run loads, writes or sends: Kalango Train sets it.", &[("key", "target_modules".into())]));
        }
    }
    for r in &s.rewards {
        takes("rewards.weights", Ty::Num(0.01, 100.0), &json!(r.weight))?;
    }
    let mut allowed = advanced_keys(t);
    allowed.extend(fields(t).iter().map(|f| (f.key, f.ty)));
    // these have a place of their own in the job: as an extra they would be a second value
    allowed.retain(|(k, _)| !job::RESERVED.contains(k) && !k.starts_with("prompts."));
    for (k, v) in &s.extra {
        if k == "prompts" && t.kind().is_retrieval() {
            for (part, text) in v.as_object().into_iter().flatten() {
                if !matches!(part.as_str(), "query" | "positive") || !text.is_string() {
                    return Err(unknown_key(part));
                }
                takes(part, Ty::Text, text)?;
            }
            continue;
        }
        let Some((_, ty)) = allowed.iter().find(|(a, _)| a == k) else {
            return Err(if job::RESERVED.contains(&k.as_str()) || OURS.contains(&k.as_str()) {
                trf("\"{key}\" decides what a run loads, writes or sends: Kalango Train sets it.", &[("key", k.clone())])
            } else {
                unknown_key(k)
            });
        };
        takes(k, *ty, v)?;
    }
    Ok(())
}

fn unknown_key(key: &str) -> String {
    trf("Unknown key \"{key}\": the training tool would ignore it, so it stays out of the job.", &[("key", crate::plain::shown(key))])
}

/// Every setting the job has, as the consent shows them.
pub fn settings(s: &JobSpec) -> Vec<(String, String)> {
    let text = |v: &Value| v.as_str().map_or_else(|| v.to_string(), str::to_owned);
    let mut out: Vec<(String, String)> = vec![
        ("num_train_epochs".into(), json!(s.epochs).to_string()),
        ("per_device_train_batch_size".into(), s.batch.to_string()),
        ("gradient_accumulation_steps".into(), s.grad_accum.to_string()),
        ("learning_rate".into(), json!(s.learning_rate).to_string()),
        ("max_length".into(), s.max_length.to_string()),
        ("seed".into(), s.seed.to_string()),
    ];
    if let Some(b) = s.beta {
        out.push(("beta".into(), json!(b).to_string()));
    }
    if let Some(l) = &s.lora {
        out.push(("LoRA".into(), format!("r {} · alpha {} · dropout {}", l.r, l.alpha, l.dropout)));
    }
    out.extend(s.extra.iter().map(|(k, v)| (k.clone(), text(v))));
    out.extend(s.rewards.iter().map(|r| (r.function.clone(), json!(r.weight).to_string())));
    out
}

/// Reads again, right before asking, everything the consent is about. Every job passes here, whatever page it starts
/// from: a job written down (beside an older run, in the queue a closed window left) is input nobody vouches for.
pub fn review(data_dir: &Path, mut spec: JobSpec, name: &str) -> Result<Review, String> {
    let p = Paths::for_data(data_dir);
    let found = spec.checkpoint.is_some().then(|| checkpoint::prepare(&p.runs, &mut spec)).transpose().map_err(|e| e.to_string())?;
    review_here(data_dir, spec, name, found)
}

/// The same for a run that stopped before its end, by its folder's name: its own job, from its newest checkpoint that is
/// still as it was written.
pub fn review_resume(data_dir: &Path, run: &str, name: &str) -> Result<Review, String> {
    let (spec, found) = checkpoint::resume(&Paths::for_data(data_dir).runs, run).map_err(|e| e.to_string())?;
    review_here(data_dir, spec, name, Some(found))
}

fn review_here(data_dir: &Path, spec: JobSpec, name: &str, found: Option<Found>) -> Result<Review, String> {
    cycle::room(&Paths::for_data(data_dir))?;
    let room = gpu::query().ok().map(|g| gpu_room(&g, vram_cap(data_dir)));
    Ok(Review { resumes: found.clone(), ..review_on(data_dir, &hub_cache(), room.filter(|_| found.is_none()), spec, name)? })
}

/// [`review`] with the models in `hub` and `room` MiB of the GPU to use (`None`: not known now, or a job that keeps the
/// batch it had, because it goes on from a checkpoint; it waits for room).
fn review_on(data_dir: &Path, hub: &Path, room: Option<u64>, mut spec: JobSpec, name: &str) -> Result<Review, String> {
    let export = cycle::exports(data_dir).into_iter().find(|x| x.train == spec.train_path).ok_or_else(|| tr("The exported dataset is gone.").to_owned())?;
    rules(&spec)?;
    let check = check_export(data_dir, &export);
    if let Some(e) = &check.error {
        return Err(e.clone());
    }
    if check.stale > 0 {
        return Err(tr("The dataset changed after the export. Export it again.").into());
    }
    // what she reads in the consent: the names and the job file
    for n in [&export.name, &export.card.as_ref().map(|c| c.dataset.clone()).unwrap_or_default(), &check.frozen.clone().unwrap_or_default()] {
        crate::plain::name(n)?;
    }
    crate::plain::check(&yaml(&spec), crate::plain::PROSE_LINE)?;
    // the hashes of the very bytes compared with the approved items: the consent refuses any other
    let mut files = check.files.clone();
    if files.iter().map(|f| &f.0).ne(std::iter::once(&spec.train_path).chain(&spec.val_path)) {
        return Err(tr("The job's validation set is not the one of this export.").into());
    }
    let id = bases_of(spec.kind).iter().find(|b| **b == spec.base_model).ok_or_else(|| tr("This base model is not one this type may start from.").to_owned())?;
    let base = find_base(hub, id);
    if base.bytes.is_none() {
        return Err(tr("The base model is not on this computer").into());
    }
    // the sheet shows the very job that runs: nothing shrinks it later. When not even one example fits now, the job
    // stays as asked and waits for room.
    let fits = room.and_then(|r| gpu::fit_batch(r, 0, gpu::estimate(&spec), spec.batch)).filter(|b| *b < spec.batch);
    let asked_batch = fits.map(|b| std::mem::replace(&mut spec.batch, b));
    job::validate(&spec).map_err(|e| e.to_string())?;
    files.extend(reward_files(data_dir, &spec)?);
    // what the runner will load has to be, file by file, what she is shown
    let model = code::verify_hub(hub, id).map_err(|e| e.to_string())?;
    let model = HubFiles::of(&model).map_err(|e| e.to_string())?.ok_or_else(|| tr("The base model is not on this computer").to_owned())?;
    let mut images = Images::new();
    if spec.kind.is_vision() {
        for p in std::iter::once(&spec.train_path).chain(&spec.val_path) {
            images.extend(consented_images(p).map_err(|e| e.to_string())?.1);
        }
    }
    let seconds = speeds(data_dir).get(spec.kind.training_type()).map(|s| s * effort_of(&spec, export.rows).1);
    Ok(Review { resumes: None, hub: hub.to_path_buf(), asked_batch, licence: licence(data_dir, &base), check, base, name: name.to_owned(), seconds, files, model, images, export, spec })
}

/// The reward code of a job with its hashes; code that may not run here stops the job.
fn reward_files(data_dir: &Path, s: &JobSpec) -> Result<Vec<(PathBuf, String)>, String> {
    let one = |r: &job::Reward| {
        let h = train_runner::consent::sha256_file(&r.file).map_err(|e| e.to_string())?;
        if crate::rewards::may_run(data_dir, &r.file, &h) { Ok((r.file.clone(), h)) } else { Err(format!("{}: {}", r.function, crate::rewards::unread())) }
    };
    s.rewards.iter().map(one).collect()
}

/// The person's consent to what she was shown. Anything that changed since is refused.
pub fn consent(r: &Review, who: PersonApproval) -> Result<ConsentedJob, String> {
    let licence = r.licence.as_ref().filter(|l| l.accepted_ns.is_some()).ok_or_else(|| tr("The base model's licence has to be accepted first.").to_owned())?;
    let job = match r.resumes.clone() {
        Some(found) => ConsentedJob::resuming_in(r.spec.clone(), who, &licence.text, &r.hub, found),
        None => ConsentedJob::new_in(r.spec.clone(), who, &licence.text, &r.hub),
    }
    .map_err(|e| e.to_string())?;
    let rec = job.record();
    if rec.base_hub.is_none() {
        return Err(tr("The base model is not on this computer").into());
    }
    if rec.data.iter().chain(&rec.rewards).ne(&r.files) || rec.base_hub.as_ref() != Some(&r.model) || rec.images != r.images {
        return Err(tr("A file of this job changed while you were reading. Review it again.").into());
    }
    Ok(job)
}

/// Every file of the job with its SHA-256, as the sheet shows them: the data, the code, the images and the model. The
/// runner compares these very bytes again before it starts, and the training reads only them.
pub fn pinned(r: &Review) -> Vec<(String, String)> {
    let name = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut out: Vec<(String, String)> = r.files.iter().map(|(p, h)| (name(p), h.clone())).collect();
    out.extend(r.images.iter().map(|(p, h)| (name(p), h.clone())));
    out.extend(r.model.files.iter().map(|(f, h)| (format!("{}/{f}", r.base.short()), h.clone())));
    out
}

/// A small file of the window's, written whole and private.
pub fn write_json(path: &Path, v: &impl Serialize) -> Result<(), String> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let dir = path.parent().ok_or("sem pasta")?;
    train_store::paths::ensure_private_dir(dir).map_err(|e| e.to_string())?;
    let tmp = path.with_extension(format!("{}.novo", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let text = serde_json::to_vec_pretty(v).map_err(|e| e.to_string())?;
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)
        .and_then(|mut f| f.write_all(&text).and_then(|_| f.sync_all()))
        .and_then(|_| std::fs::rename(&tmp, path))
        .map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// An invented base model in an invented cache: the revision in use, and an older, larger one with other terms.
    pub(crate) fn fake_hub(dir: &Path) -> PathBuf {
        let hub = dir.join("hub");
        let m = hub.join("models--LiquidAI--LFM3-teste");
        for (rev, bytes, licence) in [("aaa0", 900, "Other License"), ("bbb1", 300, "LFM Open License")] {
            std::fs::create_dir_all(m.join("snapshots").join(rev)).unwrap();
            std::fs::write(m.join("snapshots").join(rev).join("model.safetensors"), vec![0u8; bytes]).unwrap();
            std::fs::write(m.join("snapshots").join(rev).join("LICENSE"), licence).unwrap();
        }
        std::fs::create_dir_all(m.join("refs")).unwrap();
        std::fs::write(m.join("refs/main"), "bbb1").unwrap();
        hub
    }

    /// The size and the licence shown are those of the revision that trains.
    #[test]
    fn the_size_and_the_licence_are_of_the_revision_in_use() {
        let d = tempfile::tempdir().unwrap();
        let hub = fake_hub(d.path());
        let b = find_base(&hub, CHAT[0]);
        assert_eq!((b.bytes, licence(d.path(), &b).unwrap().text.as_str()), (Some(300), "LFM Open License"));
        std::fs::write(hub.join("models--LiquidAI--LFM3-teste/refs/main"), "nenhuma").unwrap();
        let b = find_base(&hub, CHAT[0]);
        assert_eq!((b.bytes, b.licence), (None, None));
    }

    /// The review is on the files as they are when she is asked: a changed line, a name or a setting with something
    /// hidden in it, and code that may not run are refused there too.
    #[test]
    fn the_review_looks_again_at_everything() {
        let d = tempfile::tempdir().unwrap();
        let hub = fake_hub(d.path());
        let x = exported(d.path());
        let go = |s: JobSpec| review_on(d.path(), &hub, None, s, "");
        assert!(go(job_of(&x)).is_ok());
        // hidden text in the job file, where only the file as a whole shows it: a folder's name
        let hidden = d.path().join("a\u{200b}b");
        let y = exported(&hidden);
        let why = review_on(&hidden, &hub, None, job_of(&y), "").expect_err("refused");
        assert_eq!(why, crate::plain::check(&yaml(&job_of(&y)), crate::plain::PROSE_LINE).unwrap_err());
        let code = d.path().join("minha.py");
        std::fs::write(&code, "def r(c, **k):\n    return [1.0]\n").unwrap();
        let mut s = job_of(&x);
        s.rewards = vec![job::Reward { file: code, function: "r".into(), weight: 1.0 }];
        assert!(reward_files(d.path(), &s).unwrap_err().contains(crate::rewards::unread()));
        let whole = std::fs::read_to_string(&x.train).unwrap();
        std::fs::write(&x.train, whole.replace("inventada 0", "trocada 0")).unwrap();
        assert!(go(job_of(&x)).unwrap_err().contains("changed after the export"));
    }

    /// A line twice trains twice, and one that is missing was approved: neither is the approved version.
    #[test]
    fn a_repeated_or_missing_line_is_a_changed_export() {
        let d = tempfile::tempdir().unwrap();
        let x = exported(d.path());
        let whole = std::fs::read_to_string(&x.train).unwrap();
        std::fs::write(&x.train, whole.repeat(2)).unwrap();
        assert_eq!(check_export(d.path(), &x).stale, 1);
        std::fs::write(&x.train, "").unwrap();
        assert_eq!(check_export(d.path(), &x).stale, 1);
        std::fs::write(&x.train, whole).unwrap();
        assert!(check_export(d.path(), &x).clean());
        std::fs::remove_file(x.train.with_file_name("validation.jsonl")).unwrap();
        assert_eq!(check_export(d.path(), &x).stale, 1, "the validation part is gone");
    }

    /// The batch that does not fit is made smaller before she is asked, and said; after that the job is what it is.
    #[test]
    fn she_consents_to_the_batch_that_runs() {
        use train_core::privacy::ApprovalOrigin;
        let d = tempfile::tempdir().unwrap();
        let hub = fake_hub(d.path());
        let x = exported(d.path());
        let spec = job_of(&x);
        let e = gpu::estimate(&spec);
        assert_eq!(spec.batch, 8);
        let mut r = review_on(d.path(), &hub, Some(e.at(3)), spec.clone(), "").unwrap();
        assert_eq!((r.spec.batch, r.asked_batch), (3, Some(8)));
        assert!(settings(&r.spec).contains(&("per_device_train_batch_size".into(), "3".into())));
        r.licence.as_mut().unwrap().accepted_ns = Some(1);
        let who = || PersonApproval::for_tests("maria", 1, ApprovalOrigin::Ui).unwrap();
        assert_eq!(consent(&r, who()).unwrap().spec().batch, 3);
        // all of it fits, or not even one example: as asked (and then it waits)
        for room in [Some(e.at(8)), Some(e.at(1) - 1), None] {
            let r = review_on(d.path(), &hub, room, spec.clone(), "").unwrap();
            assert_eq!((r.spec.batch, r.asked_batch), (8, None));
        }
        // the base model is part of the consent: gone from the cache, there is none
        std::fs::remove_file(hub.join("models--LiquidAI--LFM3-teste/refs/main")).unwrap();
        assert!(consent(&r, who()).is_err());
    }

    /// Her own code is blocked in the composer until she reads it, and the disk a run needs is counted before it starts.
    #[test]
    fn unread_code_and_a_full_disk_stop_the_composer() {
        use crate::rewards::State;
        let d = tempfile::tempdir().unwrap();
        let mut m = machine(d.path(), "grpo");
        m.rewards = vec![RewardRow { id: "a.py::r".into(), name: "r".into(), origin: String::new(), weight: 1.0, state: State::Blocked(None), file: Some(d.path().join("a.py")), sha256: String::new() }];
        let mut draft = Draft::new(Trainer::Grpo, &m);
        draft.rewards.insert("a.py::r".into(), "1".into());
        let said = |c: &Checked, title: &str| c.problems.iter().any(|p| p.title == title && p.tone == Tone::Error);
        assert!(said(&check(&draft, &m), "A reward is blocked"));
        m.rewards[0].state = State::Reviewed;
        let c = check(&draft, &m);
        assert!(!said(&c, "A reward is blocked"));
        assert_eq!(c.spec.rewards.iter().map(|r| r.function.as_str()).collect::<Vec<_>>(), ["r"]);

        let m = machine(d.path(), "sft");
        let need = check(&Draft::new(Trainer::SftLora, &m), &m).estimate.unwrap().disk_need.unwrap();
        // merged, the file the GGUF is made from, and one checkpoint
        let w = 3u64 << 30;
        assert_eq!(need, w * 2 + w / 10);
        for (free, ok) in [(need, true), (need - 1, false)] {
            let c = check(&Draft::new(Trainer::SftLora, &m), &Machine { disk_free: Some(free), ..m.clone() });
            assert_eq!((c.ready(), said(&c, "Not enough disk space")), (ok, !ok));
        }
    }

    /// `max_steps` decides how much is trained instead of the epochs; GRPO's work is the answers it writes.
    #[test]
    fn the_estimates_know_the_steps_and_the_answers() {
        let d = tempfile::tempdir().unwrap();
        let m = machine(d.path(), "sft");
        let mut s = check(&Draft::new(Trainer::SftLora, &m), &m).spec;
        s.epochs = 3.0;
        assert_eq!(effort_of(&s, 100), (3.0, 300.0));
        s.extra.insert("max_steps".into(), json!(25));
        assert_eq!(effort_of(&s, 100), (2.0, 200.0), "25 batches of 8");
        s.extra.remove("max_steps");
        s.kind = Kind::Grpo;
        s.extra.insert("num_generations".into(), json!(2));
        s.extra.insert("max_completion_length".into(), json!(100));
        let two = effort_of(&s, 100).1;
        let memory = gpu::estimate(&s).at(1);
        s.extra.insert("num_generations".into(), json!(8));
        assert_eq!(effort_of(&s, 100).1, two * 4.0);
        assert!(gpu::estimate(&s).at(1) > memory);
    }

    fn machine(dir: &Path, kind: &str) -> Machine {
        let train = dir.join("train.jsonl");
        std::fs::write(&train, "{}\n{}\n").unwrap();
        let card = train_curate::export::ExportCard { dataset: "c".into(), kind: kind.into(), version: 1, version_id: 1, train: 2, validation: 0, exported_ns: 0, origins: Vec::new() };
        Machine {
            bases: CHAT.iter().map(|id| Base { id, bytes: Some(3 << 30), licence: None }).collect(),
            exports: vec![ExportRow { name: "c-v1".into(), train, rows: 2, card: Some(card) }],
            checks: vec![("c-v1".into(), SetCheck::default())],
            gpu: Some(GpuState { total_mib: 24_576, used_mib: 2_576, apps: vec![] }),
            cap_percent: 90,
            disk_free: Some(100 << 30),
            ..Default::default()
        }
    }

    #[test]
    fn the_default_job_of_each_type_that_runs_here_is_accepted_by_the_runner() {
        let d = tempfile::tempdir().unwrap();
        for (t, kind) in [(Trainer::SftLora, "sft"), (Trainer::Qat, "tool"), (Trainer::Dpo, "dpo")] {
            let m = machine(d.path(), kind);
            let c = check(&Draft::new(t, &m), &m);
            assert!(c.ready(), "{t:?}: {:?}", c.problems);
            job::validate(&c.spec).unwrap();
        }
        // full training asks for more than the 19.4 GB ceiling of a shared GPU: the way out is LoRA
        let mut m = machine(d.path(), "sft");
        m.gpu = Some(GpuState { total_mib: 24_576, used_mib: 8_000, apps: vec![] });
        let c = check(&Draft::new(Trainer::Sft, &m), &m);
        assert!(!c.ready() && c.problems.iter().any(|p| p.fix == Some(Fix::UseLora)), "{:?}", c.problems);
    }

    #[test]
    fn a_type_that_cannot_run_here_is_never_ready_and_says_why() {
        let d = tempfile::tempdir().unwrap();
        let m = machine(d.path(), "kto");
        for t in [Trainer::VlmSft, Trainer::VlmDpo, Trainer::VlmGrpo, Trainer::MoeSft, Trainer::MoeDpo, Trainer::MoeSftEp] {
            let c = check(&Draft::new(t, &m), &m);
            assert!(t.not_here().is_some() && !c.ready(), "{t:?}");
            // the configuration is still there to read
            assert!(yaml(&c.spec).contains("training_type: "), "{t:?}");
        }
    }

    #[test]
    fn the_advanced_box_lets_in_only_what_the_trainer_takes() {
        let d = tempfile::tempdir().unwrap();
        let m = machine(d.path(), "sft");
        let mut draft = Draft::new(Trainer::SftLora, &m);
        draft.extra = "weight_decay: 0,01\nlearnin_rate: 1e-6\n# a note\n".into();
        let c = check(&draft, &m);
        assert!(c.ready());
        assert_eq!(c.spec.extra["weight_decay"], json!(0.01));
        assert!(!c.spec.extra.contains_key("learnin_rate"));
        assert_eq!(c.problems[0].fix, Some(Fix::Rename("learnin_rate".into(), "learning_rate")));
        // what decides where a run loads from, writes or talks to never comes from free text
        for key in ["resume_from_checkpoint: /x", "output_dir: /x", "tracker: wandb", "chat_template_path: /x", "use_vllm: true", "learning_rate: 1", "weight_decay: much", "no colon"] {
            draft.extra = key.into();
            let c = check(&draft, &m);
            assert!(!c.ready(), "{key}");
            let k = key.split(':').next().unwrap();
            assert!(!c.spec.extra.contains_key(k), "{key}");
        }
    }

    #[test]
    fn a_changed_export_does_not_train() {
        let d = tempfile::tempdir().unwrap();
        let mut m = machine(d.path(), "sft");
        m.checks[0].1.stale = 1;
        assert!(!check(&Draft::new(Trainer::SftLora, &m), &m).ready());
        // an export without its version cannot be compared with anything
        m.exports[0].card = None;
        assert!(!check_export(d.path(), &m.exports[0]).clean());
    }

    #[test]
    fn the_room_is_the_ceiling_and_never_the_last_two_gigabytes() {
        let g = |used| GpuState { total_mib: 24_000, used_mib: used, apps: vec![] };
        assert_eq!(gpu_room(&g(0), 50), 12_000);
        assert_eq!(gpu_room(&g(14_000), 100), 10_000 - 2_048);
        assert_eq!(gpu_room(&g(23_000), 100), 0);
    }

    #[test]
    fn the_job_file_reads_without_quoted_keys() {
        let d = tempfile::tempdir().unwrap();
        let m = machine(d.path(), "sft");
        let y = yaml(&check(&Draft::new(Trainer::SftLora, &m), &m).spec);
        assert!(y.starts_with("project_name: ") && y.contains("\ntraining_config:\n  extends: DEFAULT_SFT\n"), "{y}");
        assert!(y.contains("\n  target_modules: [feed_forward.w1, "), "{y}");
        assert!(y.contains("training_config:\n") && y.contains("\n  learning_rate: 0.0002\n"), "{y}");
        assert_eq!(distance("learnin_rate", "learning_rate"), 1);
    }

    /// Nothing trains without the licence accepted, nor when a file is not the one the person was shown.
    #[test]
    fn the_consent_is_to_the_files_shown_and_needs_the_licence() {
        use train_core::privacy::ApprovalOrigin;
        let who = || PersonApproval::for_tests("maria", 1, ApprovalOrigin::Ui).unwrap();
        let d = tempfile::tempdir().unwrap();
        let m = machine(d.path(), "sft");
        let spec = check(&Draft::new(Trainer::SftLora, &m), &m).spec;
        let hub = fake_hub(d.path());
        let shown = |accepted_ns| Review {
            files: vec![(spec.train_path.clone(), train_runner::consent::sha256_file(&spec.train_path).unwrap())],
            spec: spec.clone(),
            export: m.exports[0].clone(),
            name: String::new(),
            check: SetCheck::default(),
            base: m.bases[0].clone(),
            licence: Some(Licence { text: "LFM Open License".into(), accepted_ns }),
            seconds: None,
            asked_batch: None,
            resumes: None,
            hub: hub.clone(),
            model: HubFiles::of(&code::verify_hub(&hub, CHAT[0]).unwrap()).unwrap().unwrap(),
            images: Images::new(),
        };
        assert!(consent(&shown(None), who()).is_err());
        assert!(consent(&Review { licence: None, ..shown(Some(1)) }, who()).is_err());
        let r = shown(Some(1));
        assert_eq!(consent(&r, who()).unwrap().spec(), &spec);
        std::fs::write(&spec.train_path, "{}\n{\"other\": 1}\n").unwrap();
        assert!(consent(&r, who()).is_err(), "the data changed after it was shown");
    }

    /// The sheet shows the SHA-256 of every file the runner checks, and a model changed while she read is refused.
    #[test]
    fn the_sheet_shows_every_hash_the_runner_checks() {
        use train_core::privacy::ApprovalOrigin;
        let who = || PersonApproval::for_tests("maria", 1, ApprovalOrigin::Ui).unwrap();
        let d = tempfile::tempdir().unwrap();
        let hub = fake_hub(d.path());
        let mut r = review_on(d.path(), &hub, None, job_of(&exported(d.path())), "").unwrap();
        r.licence.as_mut().unwrap().accepted_ns = Some(1);
        let job = consent(&r, who()).unwrap();
        let rec = job.record();
        let shown: Vec<String> = pinned(&r).into_iter().map(|(_, h)| h).collect();
        let model = rec.base_hub.as_ref().unwrap();
        assert_eq!((model.revision.as_str(), model.files.is_empty()), ("bbb1", false));
        for h in rec.data.iter().chain(&rec.rewards).map(|(_, h)| h).chain(rec.images.values()).chain(model.files.iter().map(|(_, h)| h)) {
            assert!(shown.contains(h), "{h}");
        }
        std::fs::write(hub.join("models--LiquidAI--LFM3-teste/snapshots/bbb1/model.safetensors"), [1u8; 300]).unwrap();
        assert!(consent(&r, who()).unwrap_err().contains("changed while you were reading"));
    }

    /// A job read from a file (an older run's, the queue's) passes the composer's rules before anyone is asked.
    #[test]
    fn a_job_written_down_gets_no_setting_the_composer_would_refuse() {
        let d = tempfile::tempdir().unwrap();
        let m = machine(d.path(), "sft");
        let mut draft = Draft::new(Trainer::SftLora, &m);
        draft.extra = "weight_decay: 0.01\nmax_steps: 10\nseed: 7".into();
        let good = check(&draft, &m).spec;
        assert_eq!(rules(&good), Ok(()));
        for (k, v) in [
            ("resume_from_checkpoint", json!("/x")),
            ("output_dir", json!("/x")),
            ("made_up", json!(1)),
            ("weight_decay", json!(9.0)),
            ("weight_decay", json!("0.01")),
            ("max_steps", json!(2.5)),
            ("lr_scheduler_type", json!({"a": 1})),
            // another type's key
            ("num_generations", json!(4)),
        ] {
            let mut s = good.clone();
            s.extra.insert(k.into(), v.clone());
            assert!(rules(&s).is_err(), "{k}: {v}");
        }
        let mut s = good.clone();
        s.batch = 5000;
        assert!(rules(&s).is_err());
        let mut s = good.clone();
        s.lora.as_mut().unwrap().target_modules.push("lm_head".into());
        assert!(rules(&s).is_err());
        // and the consent shows each one
        let shown = settings(&good);
        for k in good.extra.keys() {
            assert!(shown.iter().any(|(s, _)| s == k), "{k}");
        }
    }

    /// A dataset with one approved item in each part, exported.
    pub(crate) fn exported(dir: &Path) -> ExportRow {
        use train_core::privacy::{ApprovalOrigin, Item, ItemContent, ItemMeta, TaintDecision};
        let mut store = Store::open(dir).unwrap();
        let ds = store.create_dataset("aulas", train_core::model::DatasetKind::Sft, None).unwrap();
        let v = store.latest_version(ds.id).unwrap().id;
        let turn = |role: &str, text: String| json!({"role": role, "content": text});
        for (i, split) in ["train", "validation"].into_iter().enumerate() {
            let meta = ItemMeta { id: format!("i{i}"), source_trace: None, source_obs: None, provenance: train_core::provenance::Provenance::User, taint: train_core::provenance::Taint::NONE, split: Some(split.into()) };
            let input = json!({"messages": [turn("user", format!("pergunta inventada numero {i}"))]}).to_string();
            let it = Item::new(meta, ItemContent { input, expected_output: Some(turn("assistant", format!("resposta inventada {i}")).to_string()), metadata: json!({}) });
            store.save_candidate(v, &it).unwrap();
            store.save_scrubbed(v, &it.scrub(&train_curate::PiiScrubber::new(), 1).unwrap()).unwrap();
            let who = PersonApproval::for_tests("maria", 1, ApprovalOrigin::Ui).unwrap();
            train_curate::queue::approve(&mut store, &format!("i{i}"), who, TaintDecision::Exclude).unwrap();
        }
        let out = crate::actions::default_export_dir(dir).join("aulas-v1");
        train_store::paths::ensure_private_dir(&out).unwrap();
        train_curate::export::export(&store, v, Format::Sft, &out).unwrap();
        cycle::exports(dir).remove(0)
    }

    pub(crate) fn job_of(x: &ExportRow) -> JobSpec {
        let elsewhere = tempfile::tempdir().unwrap();
        let m = machine(elsewhere.path(), "sft");
        let mut s = check(&Draft::new(Trainer::SftLora, &m), &m).spec;
        (s.train_path, s.val_path) = (x.train.clone(), cycle::validation_of(&x.train));
        s
    }

    /// Whatever page asks, the review itself applies the rules: the job may come from a file.
    #[test]
    fn the_review_refuses_what_the_composer_would() {
        let d = tempfile::tempdir().unwrap();
        let x = exported(d.path());
        let why = |s: JobSpec| review(d.path(), s, "").map(|_| ()).unwrap_err();
        let mut s = job_of(&x);
        s.extra.insert("resume_from_checkpoint".into(), json!("/x"));
        assert!(why(s).contains("Kalango Train sets it"));
        // the validation set of another export, or none when this one has it
        for other in [None, Some(x.train.clone())] {
            let mut s = job_of(&x);
            s.val_path = other;
            assert!(why(s).contains("validation set"));
        }
    }

    /// What could not be read was not compared: an error, never "no line is wrong".
    #[test]
    fn an_export_that_cannot_be_read_is_not_a_clean_one() {
        let d = tempfile::tempdir().unwrap();
        let x = exported(d.path());
        let c = check_export(d.path(), &x);
        assert!(c.clean(), "{c:?}");
        assert_eq!((c.train, c.validation, c.files.len()), (1, 1, 2));
        // the hashes are of the bytes compared
        assert_eq!(c.files[0], (x.train.clone(), train_runner::consent::sha256_file(&x.train).unwrap()));
        let val = x.train.with_file_name("validation.jsonl");
        let whole = std::fs::read(&val).unwrap();
        // there and unreadable (a folder in its place), then not text
        std::fs::remove_file(&val).unwrap();
        std::fs::create_dir(&val).unwrap();
        assert!(!check_export(d.path(), &x).clean());
        std::fs::remove_dir(&val).unwrap();
        std::fs::write(&val, b"\xff\xfe\n").unwrap();
        assert!(!check_export(d.path(), &x).clean());
        assert!(review(d.path(), job_of(&x), "").is_err());
        // a part that is not there has its approved lines missing
        std::fs::remove_file(&val).unwrap();
        let c = check_export(d.path(), &x);
        assert!(c.error.is_none() && (c.stale, c.validation, c.files.len()) == (1, 0, 1));
        std::fs::write(&val, whole).unwrap();
        // the card is a file too: it does not get to name another dataset
        let mut other = x.clone();
        other.card.as_mut().unwrap().dataset = "outro".into();
        assert!(!check_export(d.path(), &other).clean());
    }

    /// Settings that cannot be read are not "90 %".
    #[test]
    fn an_unreadable_ceiling_is_the_lowest_one() {
        let d = tempfile::tempdir().unwrap();
        assert_eq!(vram_cap(d.path()), Config::default().training.vram_cap_percent);
        std::fs::write(d.path().join("config.json"), r#"{"training": {"vram_cap_percent": 50}}"#).unwrap();
        assert_eq!(vram_cap(d.path()), 50);
        std::fs::write(d.path().join("config.json"), "{").unwrap();
        assert_eq!(vram_cap(d.path()), 10);
    }

    #[test]
    fn a_licence_is_accepted_by_its_exact_text() {
        let d = tempfile::tempdir().unwrap();
        let file = d.path().join("LICENSE");
        std::fs::write(&file, "LFM Open License").unwrap();
        let b = Base { id: CHAT[0], bytes: Some(1), licence: Some(file.clone()) };
        assert_eq!(licence(d.path(), &b).unwrap().accepted_ns, None);
        let mut all = BTreeMap::new();
        all.insert(b.id.to_owned(), Acceptance { sha256: sha(b"LFM Open License"), ts_ns: 7, who: "maria".into() });
        write_json(&licences_path(d.path()), &all).unwrap();
        assert_eq!(licence(d.path(), &b).unwrap().accepted_ns, Some(7));
        std::fs::write(&file, "LFM Open License, v2").unwrap();
        assert_eq!(licence(d.path(), &b).unwrap().accepted_ns, None);
        // a text that hides something is not one she can accept
        std::fs::write(&file, "LFM Open\u{200b} License").unwrap();
        assert_eq!(licence(d.path(), &b), None);
    }
}
