//! Another size of a model already trained here. A run keeps only its LoRA adapter (the merged weights are removed
//! after the first GGUF), so another size starts by merging it again into its base, isolated as a training is
//! ([`train_runner::merge`]); the GGUF then comes out of [`crate::gguf::export`] as any other.
//!
//! The run's folder is not trusted: from the adapter only the weights (safetensors, never a pickle) and its settings are
//! taken, they must be the ones kept when the training ended ([`Trained`]), and the settings must be a plain LoRA.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use train_runner::consent::HubFiles;
use train_runner::env::Tool;
use train_runner::merge::{ADAPTER, Parts};
use train_runner::output::Output;
use train_runner::run::find_outputs;

use crate::gguf::ExportError;

const SETTINGS: &str = ADAPTER[0];
const WEIGHTS: &str = ADAPTER[1];

/// What a model of a run is made of, taken as the run ends and kept in the registry's notes under [`Trained::NOTE`]: with it
/// the model can be put together again, and nothing else can take its place.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Trained {
    /// The base model's files the person agreed to.
    pub base: HubFiles,
    /// The adapter's folder, relative to the run's.
    pub adapter: PathBuf,
    /// SHA-256 of its [`ADAPTER`] files.
    pub sha256: [String; 2],
}

impl Trained {
    pub const NOTE: &str = "montagem";

    /// Of the run in `run`, which just ended. `None`: a local base model, a full fine-tune, or no plain LoRA.
    pub fn of(run: &Path, base: Option<&HubFiles>) -> Option<Trained> {
        let adapter = adapter_of(run)?;
        plain_lora(&adapter).ok()?;
        let here = Output::open(&adapter).ok()?;
        let sha = |name: &str| here.sha256(Path::new(name)).ok();
        let sha256 = [sha(ADAPTER[0])?, sha(ADAPTER[1])?];
        Some(Trained { base: base?.clone(), adapter: adapter.strip_prefix(run).ok()?.to_path_buf(), sha256 })
    }
}

/// What the converter writes by itself; every other type goes through `llama-quantize`.
pub const DIRECT: &[&str] = &["F32", "F16", "BF16", "Q8_0"];

/// llama.cpp's program for the other types, when it is built.
pub fn quantizer(tool: &Tool) -> Option<PathBuf> {
    tool.llama_cpp.as_ref().map(|d| d.join("build/bin/llama-quantize")).filter(|p| p.is_file())
}

/// About how large `quant` makes a model whose 16-bit weights take `weights` bytes (llama.cpp's average bits per
/// weight of each type).
pub fn estimate(weights: u64, quant: &str) -> u64 {
    let bits = match quant {
        "F32" => 32.0,
        "Q8_0" => 8.5,
        "Q6_K" => 6.6,
        "Q5_K_M" => 5.7,
        "Q5_K_S" | "Q5_0" => 5.5,
        "Q4_K_M" => 4.9,
        "Q4_K_S" | "Q4_0" => 4.6,
        "Q3_K_L" => 4.3,
        "Q3_K_M" => 4.0,
        "Q3_K_S" => 3.6,
        "Q2_K" => 3.2,
        _ => 16.0,
    };
    (weights as f64 * bits / 16.0) as u64
}

/// What an export of `weights` bytes in 16 bits needs on disk while it works. What the converter writes by itself: the
/// weights and the result. The others are made from a file as large as the weights, which are gone before the result is
/// written ([`crate::gguf::export_while`]): at the peak, the weights and that file.
pub fn disk_need(weights: u64, quant: &str) -> u64 {
    let result = estimate(weights, quant);
    if DIRECT.contains(&quant) { weights + result } else { weights + weights.max(result) }
}

/// [`disk_need`] of a model trained for a quantization, which is saved in 32 bits and goes through a 32-bit file.
pub fn disk_need_qat(weights: u64, quant: &str) -> u64 {
    disk_need(estimate(weights, "F32"), quant)
}

/// What a training needs on disk at its peak: what it keeps of each epoch (the adapter, or the weights and the
/// optimizer of a full training), the merged model and, when it is exported to `quant`, all of [`disk_need`].
pub fn training_need(weights: u64, quant: Option<&str>, qat: bool, lora: bool, epochs: f64) -> u64 {
    let checkpoint = if lora { weights / 10 } else { weights * 3 };
    let need = if qat { disk_need_qat } else { disk_need };
    quant.map_or(weights, |q| need(weights, q)) + checkpoint * (epochs.ceil().max(1.0) as u64)
}

/// The size of the weights in a model's folder.
pub fn weights_in(folder: &Path) -> Option<u64> {
    let files = std::fs::read_dir(folder).ok()?.flatten().filter(|f| f.path().extension().is_some_and(|e| e == "safetensors"));
    Some(files.filter_map(|f| std::fs::metadata(f.path()).ok()).map(|m| m.len()).sum()).filter(|n| *n > 0)
}

/// The bytes the person may still write on the disk of `path`, which may not be there yet.
pub fn disk_free(path: &Path) -> Option<u64> {
    let path = std::path::absolute(path).ok()?;
    let there = path.ancestors().find(|p| p.exists())?;
    let c = std::ffi::CString::new(there.as_os_str().as_encoded_bytes()).ok()?;
    // SAFETY: a valid C string, and a struct of plain numbers for the kernel to fill
    let s = unsafe {
        let mut s: libc::statvfs = std::mem::zeroed();
        (libc::statvfs(c.as_ptr(), &mut s) == 0).then_some(s)
    }?;
    Some(s.f_bavail as u64 * s.f_frsize as u64)
}

/// The adapter a finished run left: the one outside its checkpoints, or the newest of them.
pub fn adapter_of(run: &Path) -> Option<PathBuf> {
    let found: Vec<PathBuf> = find_outputs(run).1.into_iter().filter(|d| d.join(WEIGHTS).is_file()).collect();
    let step = |d: &PathBuf| d.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_prefix("checkpoint-")).and_then(|n| n.parse::<u64>().ok());
    found.iter().find(|d| step(d).is_none()).or_else(|| found.iter().max_by_key(|d| step(d))).cloned()
}

fn io(p: &Path, e: impl std::fmt::Display) -> ExportError {
    ExportError::Io(format!("{}: {e}", p.display()))
}

/// Refuses settings that are not a plain LoRA's: nothing in them names code to import.
fn plain_lora(adapter: &Path) -> Result<(), ExportError> {
    // a training wrote there: no link is followed, and only plain files are read
    let settings = adapter.join(SETTINGS);
    let v: Value = Output::open(adapter).and_then(|o| o.json(Path::new(SETTINGS), train_runner::files::SMALL)).map_err(|e| io(&settings, e))?;
    if v["peft_type"] != "LORA" || !v["auto_mapping"].is_null() || v.get("lora_runtime_config").is_some_and(|c| c.as_object().is_none_or(|c| c.values().any(|x| x.as_bool() == Some(true)))) {
        return Err(io(&settings, "não é um adaptador LoRA comum"));
    }
    Ok(())
}

/// The adapter's two files alone, in `to`, a new folder; only of a plain LoRA. Returns their size.
pub fn copy_adapter(adapter: &Path, to: &Output) -> Result<u64, ExportError> {
    plain_lora(adapter)?;
    let from = Output::open(adapter).map_err(|e| io(adapter, e))?;
    let mut bytes = 0;
    for name in ADAPTER.map(Path::new) {
        let mut left = from.metadata(name).map_err(|e| io(&adapter.join(name), e))?.len();
        bytes += left;
        from.copy(name, to, name, &mut left).map_err(|e| io(&adapter.join(name), e))?;
    }
    Ok(bytes)
}

/// Puts the adapter of the run in `run` back into `base`, in `work` (a new or empty folder), and returns the folder of the
/// whole model there. Ended when `go_on` says no.
pub fn merge(tool: &Tool, base: &str, run: &Path, t: &Trained, work: &Path, go_on: &dyn Fn() -> bool) -> Result<PathBuf, ExportError> {
    let adapter = run.join(&t.adapter);
    if t.adapter.components().any(|c| !matches!(c, std::path::Component::Normal(_))) {
        return Err(io(&adapter, "não fica dentro da execução"));
    }
    plain_lora(&adapter)?;
    let parts = Parts { base, base_files: &t.base, adapter: &adapter, adapter_sha256: [&t.sha256[0], &t.sha256[1]] };
    match train_runner::merge::merge_while(&parts, tool, work, go_on) {
        Ok(Some(whole)) => Ok(whole),
        Ok(None) => Err(ExportError::Cancelled),
        Err(e) => Err(ExportError::Merge(e.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `llama-quantize` starts from a file as large as the weights; the weights are gone when it writes.
    #[test]
    fn the_disk_counts_the_file_the_quantization_starts_from() {
        let w = 3u64 << 30;
        assert_eq!(disk_need(w, "F16"), 2 * w);
        assert_eq!(disk_need(w, "Q8_0"), w + estimate(w, "Q8_0"));
        assert_eq!(disk_need(w, "Q4_K_M"), 2 * w);
        assert_eq!(disk_need_qat(w, "Q4_K_M"), 4 * w);
        assert_eq!(training_need(w, Some("Q4_K_M"), false, true, 2.5), 2 * w + w / 10 * 3);
        assert_eq!(training_need(w, Some("Q4_0"), true, true, 1.0), 4 * w + w / 10);
        assert_eq!(training_need(w, None, false, false, 1.0), 4 * w);
        let d = tempfile::tempdir().unwrap();
        assert_eq!((weights_in(d.path()), disk_free(&d.path().join("a/b")).is_some()), (None, true));
        std::fs::write(d.path().join("model.safetensors"), [0; 9]).unwrap();
        assert_eq!(weights_in(d.path()), Some(9));
    }

    fn adapter(dir: &Path, name: &str, settings: &str) -> PathBuf {
        let d = dir.join(name);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join(WEIGHTS), b"pesos").unwrap();
        std::fs::write(d.join(SETTINGS), settings).unwrap();
        d
    }

    #[test]
    fn the_adapter_of_a_run_is_its_last_one() {
        let d = tempfile::tempdir().unwrap();
        assert_eq!(adapter_of(d.path()), None);
        adapter(d.path(), "saidas/checkpoint-9", "{}");
        let ten = adapter(d.path(), "saidas/checkpoint-10", "{}");
        assert_eq!(adapter_of(d.path()), Some(ten));
        let whole = adapter(d.path(), "saidas/zfinal", "{}");
        assert_eq!(adapter_of(d.path()), Some(whole));
    }

    /// What is kept of a run is the hash of two files, and only of a plain LoRA over a base of the hub.
    #[test]
    fn only_a_plain_lora_can_be_put_together_again() {
        let d = tempfile::tempdir().unwrap();
        let base = HubFiles { revision: "r".into(), files: Vec::new() };
        let run = |name: &str, settings: &str| {
            adapter(d.path(), &format!("{name}/saidas/final"), settings);
            d.path().join(name)
        };
        let a = run("a", r#"{"peft_type": "LORA", "auto_mapping": null}"#);
        let t = Trained::of(&a, Some(&base)).unwrap();
        assert_eq!((t.adapter.as_path(), t.sha256[1].len()), (Path::new("saidas/final"), 64));
        assert_eq!(serde_json::from_value::<Trained>(serde_json::to_value(&t).unwrap()).unwrap(), t);
        assert_eq!(Trained::of(&a, None), None);
        for bad in [r#"{"peft_type": "IA3"}"#, r#"{"peft_type": "LORA", "auto_mapping": {"parent_library": "x"}}"#, "{"] {
            assert_eq!(Trained::of(&run("b", bad), Some(&base)), None, "{bad}");
        }
        let l = run("c", r#"{"peft_type": "LORA"}"#);
        std::fs::remove_file(l.join("saidas/final").join(WEIGHTS)).unwrap();
        std::os::unix::fs::symlink("/etc/hostname", l.join("saidas/final").join(WEIGHTS)).unwrap();
        assert_eq!(Trained::of(&l, Some(&base)), None);
        // and never from outside the run
        let tool = Tool::limits_only();
        for out in ["../b", "/etc"] {
            let e = merge(&tool, "LiquidAI/LFM3-1.7B", &a, &Trained { adapter: out.into(), ..t.clone() }, &d.path().join("m"), &|| true);
            assert!(e.unwrap_err().to_string().contains("dentro da execução"));
        }
    }

    #[test]
    fn a_size_is_estimated_from_the_16_bit_weights() {
        assert_eq!(estimate(3_400_000_000, "BF16"), 3_400_000_000);
        assert_eq!(estimate(3_400_000_000, "F32"), 6_800_000_000);
        for q in crate::gguf::QUANTS.iter().filter(|q| !matches!(**q, "F32" | "F16" | "BF16")) {
            assert!(estimate(1000, q) < 600, "{q}");
        }
    }
}
