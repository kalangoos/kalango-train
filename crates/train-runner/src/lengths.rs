//! Which conversations still have an answer to learn from at a given `max_length`, counted with the model's own
//! tokenizer and liquid-finetune's own reading of the data, before the person is asked anything.
//!
//! What is past `max_length` is cut off. When the question and the tools fill it, nothing of the answer is left: the
//! conversation teaches nothing, and a batch made only of those stops the trainer. `launcher.py` leaves them out, and
//! refuses the training when they are more than one in ten ([`Fit::too_many`] is the same rule, told earlier).

use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::code;
use crate::env::Tool;
use crate::gpu;
use crate::isolated;
use crate::job::{compose, to_yaml, JobSpec, Kind};
use crate::output::{self, Output};
use crate::own::Own;
use crate::run::RunError;

/// Where the first answer starts and the last one ends, in tokens.
type Span = (u32, u32);

#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize)]
pub struct Lengths {
    train: Vec<Span>,
    val: Vec<Span>,
}

/// What a `max_length` does to the conversations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fit {
    pub total: usize,
    /// Nothing of the answer fits: left out of the training.
    pub lost: usize,
    /// The end of the answer is cut off.
    pub cut: usize,
    /// So many are lost that the training is refused.
    pub too_many: bool,
}

/// Lengths are offered in this step.
const STEP: u32 = 64;

/// The tokenizer's files, and no other of the model's: the code that comes with it does not run to count.
const TOKENIZER: [&str; 5] = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "chat_template.jinja"];

impl Lengths {
    pub fn at(&self, max_length: u32) -> Fit {
        let lost = |part: &[Span]| part.iter().filter(|(start, _)| *start >= max_length).count();
        let many = |part: &[Span]| lost(part) * 10 > part.len();
        let all = || self.train.iter().chain(&self.val);
        Fit {
            total: all().count(),
            lost: lost(&self.train) + lost(&self.val),
            cut: all().filter(|(start, end)| *start < max_length && *end > max_length).count(),
            too_many: many(&self.train) || many(&self.val),
        }
    }

    /// The shortest `max_length` that cuts nothing.
    pub fn whole(&self) -> u32 {
        self.train.iter().chain(&self.val).map(|(_, end)| *end).max().unwrap_or(0)
    }

    /// The `max_length` to offer: the one where everything fits or, without memory for it, the longest the GPU takes
    /// one conversation at a time. None when the job's own is already as good.
    pub fn offer(&self, spec: &JobSpec, free_mib: u64, reserve_mib: u64) -> Option<u32> {
        let room = free_mib.saturating_sub(reserve_mib);
        let fits = |max_length: u32| gpu::estimate(&JobSpec { max_length, ..spec.clone() }).at(1) <= room;
        let best = (1..=self.whole().div_ceil(STEP)).rev().map(|n| n * STEP).find(|n| fits(*n))?;
        (self.whole() > spec.max_length && best > spec.max_length).then_some(best)
    }
}

/// Kinds that learn from an answer after a question. Images are counted by the image processor, which needs the model's
/// code: for those liquid-finetune itself stops when a batch is longer than `max_length`.
pub fn counted(kind: Kind) -> bool {
    matches!(kind, Kind::Sft | Kind::Dpo | Kind::Kto)
}

/// Counts, isolated as a training is, with neither GPU nor model: only the dataset and the tokenizer. The work is done in
/// a folder of its own in `runs`, the app's folder of runs: deleted at the end or, if this app is killed first, by
/// [`isolated::tidy`].
pub fn measure(spec: &JobSpec, tool: &Tool, runs: &Path) -> Result<Lengths, RunError> {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let base = Path::new(&spec.base_model);
    let model = if base.is_dir() { code::verify_dir(base)? } else { code::verify_hub(&code::hub_cache(), &spec.base_model)? };
    let work = runs.join(format!("contagem-{}-{}", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed)));
    let own = Own::passing(&work)?;
    let here = own.make("contagem").map_err(|e| RunError::Io(work.clone(), e.to_string()))?;
    let lengths = count(spec, tool, &model, &here);
    if let Err(e) = own.end() {
        eprintln!("kalango-train: {e}");
    }
    lengths
}

fn count(spec: &JobSpec, tool: &Tool, model: &code::Verified, here: &Output) -> Result<Lengths, RunError> {
    let work = here.path();
    let io = |e: std::io::Error| RunError::Io(work.to_path_buf(), e.to_string());
    // liquid-finetune tells the model's family by its name
    let called = Path::new(&spec.base_model).file_name().unwrap_or("modelo".as_ref());
    let folder = Path::new("tokenizador").join(called);
    let tokenizer = here.sub(&folder).map_err(io)?;
    for (rel, bytes) in model.texts().filter(|(rel, _)| TOKENIZER.iter().any(|f| *rel == Path::new(f))) {
        tokenizer.write(rel, bytes, 0o400).map_err(io)?;
    }
    let mut spec = spec.clone();
    spec.base_model = work.join(&folder).display().to_string();
    spec.train_path = isolated::real(&spec.train_path)?;
    let mut data = vec![spec.train_path.clone()];
    if let Some(v) = &mut spec.val_path {
        *v = isolated::real(v)?;
        data.push(v.clone());
    }
    here.write(Path::new("trabalho.yaml"), to_yaml(&compose(&spec)).as_bytes(), 0o600).map_err(io)?;
    let outputs = here.sub(Path::new("saidas")).map_err(io)?;
    let launcher = isolated::launcher(here)?;
    let home = here.sub(Path::new(isolated::HOME_DIR)).map_err(io)?;
    let mut policy = isolated::base_policy(tool, work, &home, outputs.path())?;
    policy.read.extend(data);
    policy.read.push(launcher.clone());
    for f in ["trabalho.yaml", "tokenizador"] {
        policy.read.push(isolated::real(&work.join(f))?);
    }
    policy.env.insert("CUDA_VISIBLE_DEVICES".into(), String::new());

    let log = here.create(Path::new("contagem.log"), 0o600).map_err(io)?;
    let err = log.try_clone().map_err(io)?;
    let told = outputs.path().join("tamanhos.json");
    let args = [launcher.as_path(), Path::new("lengths"), &work.join("trabalho.yaml"), &told].map(|p| p.display().to_string());
    let status = isolated::start(tool, "contagem das conversas", &policy, &work.join("isolamento.json"), &args, [Stdio::null(), log.into(), err.into()])?.wait()?;
    if !status.success() {
        let log = here.tail(Path::new("contagem.log"), 4096).unwrap_or_default();
        let last = output::clean(log.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("sem mensagem"));
        return Err(RunError::Io(spec.train_path, format!("não consegui contar o tamanho das conversas: {last}")));
    }
    // read as numbers only: at most a few times its size in memory
    let told = outputs.bytes(Path::new("tamanhos.json"), 1 << 26).map_err(io)?;
    serde_json::from_slice(&told).map_err(|e| RunError::Io(work.to_path_buf(), e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_length_tells_who_loses_the_answer_and_who_loses_its_end() {
        let l = Lengths { train: vec![(100, 200), (500, 600), (512, 700), (600, 610)], val: vec![(10, 20)] };
        assert_eq!(l.at(512), Fit { total: 5, lost: 2, cut: 1, too_many: true });
        assert_eq!(l.at(700), Fit { total: 5, lost: 0, cut: 0, too_many: false });
        assert_eq!(l.whole(), 700);
        // one in ten is left out; more than that is refused, in the validation part too
        let mut ten = vec![(1, 2); 9];
        ten.push((900, 950));
        assert!(!Lengths { train: ten.clone(), val: vec![] }.at(512).too_many);
        assert!(Lengths { train: ten, val: vec![(512, 513), (1, 2)] }.at(512).too_many);
    }

    #[test]
    fn the_length_offered_fits_everything_or_the_gpu() {
        let d = tempfile::tempdir().unwrap();
        let mut s = crate::job::tests::spec(d.path());
        s.max_length = 512;
        let l = Lengths { train: vec![(500, 1000), (3000, 4000)], val: vec![] };
        assert_eq!(l.offer(&s, 24_000, 2_048), Some(4032));
        let tight = l.offer(&s, 7_500, 2_048).unwrap();
        assert!((513..4032).contains(&tight) && tight.is_multiple_of(STEP), "{tight}");
        assert!(gpu::estimate(&JobSpec { max_length: tight, ..s.clone() }).at(1) <= 7_500 - 2_048);
        assert_eq!(l.offer(&s, 3_000, 2_048), None);
        s.max_length = 4000;
        assert_eq!(l.offer(&s, 24_000, 2_048), None);
    }
}
