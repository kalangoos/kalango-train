//! The GPU as the runner sees it: free memory, who is using it, and a batch size that fits beside the processes
//! already there (the shared LFM3 `llama-server` of the KalangoOS keeps running during a training run).
//!
//! Read through `nvidia-smi` (the driver's own tool, present wherever the NVIDIA driver is). NVML by `libloading`
//! (PLANO §6.2) would avoid a process per sample; at one sample per second the difference does not matter.

use std::process::Command;

use crate::job::{JobSpec, Kind};

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct GpuState {
    pub total_mib: u64,
    pub used_mib: u64,
    /// (pid, MiB) of every compute process.
    pub apps: Vec<(u32, u64)>,
}

impl GpuState {
    pub fn free_mib(&self) -> u64 {
        self.total_mib.saturating_sub(self.used_mib)
    }
}

/// `nvidia-smi --query-gpu=memory.total,memory.used` and `--query-compute-apps=pid,used_memory`, both
/// `--format=csv,noheader,nounits` (first GPU only).
pub fn parse(gpu_csv: &str, apps_csv: &str) -> Option<GpuState> {
    let line = gpu_csv.lines().next()?;
    let mut it = line.split(',').map(|s| s.trim().parse::<u64>());
    let total_mib = it.next()?.ok()?;
    let used_mib = it.next()?.ok()?;
    let apps = apps_csv
        .lines()
        .filter_map(|l| {
            let mut f = l.split(',').map(str::trim);
            Some((f.next()?.parse().ok()?, f.next()?.parse().ok()?))
        })
        .collect();
    Some(GpuState { total_mib, used_mib, apps })
}

pub fn query() -> Result<GpuState, String> {
    let run = |args: &[&str]| -> Result<String, String> {
        let out = Command::new("nvidia-smi").args(args).output().map_err(|e| format!("nvidia-smi: {e}"))?;
        if !out.status.success() {
            return Err(format!("nvidia-smi saiu com {}", out.status));
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    };
    let gpu = run(&["--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits", "--id=0"])?;
    let apps = run(&["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits", "--id=0"])?;
    parse(&gpu, &apps).ok_or_else(|| "saída do nvidia-smi ilegível".to_string())
}

/// Memory a run needs: a fixed part (weights, LoRA optimizer state, CUDA context) and a part per sample of the batch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Estimate {
    pub fixed_mib: u64,
    pub per_sample_mib: u64,
}

impl Estimate {
    pub fn at(&self, batch: u32) -> u64 {
        self.fixed_mib + self.per_sample_mib * u64::from(batch)
    }
}

/// Calibrated on this RTX 3090 with LFM3-1.7B, bf16, LoRA r 8 and gradient checkpointing (docs/CICLO-1.md has the
/// measurements): SFT at 1 024 tokens peaked at 6 470 MiB with batch 4 (FUMACA-1). Activations grow with the
/// sequence length; a DPO sample carries two sequences (chosen and rejected) and the reference pass of the base
/// (the adapter switched off, no second copy of the weights). Full fine-tuning (no LoRA) adds the AdamW state of
/// every weight: about four times the bf16 weights. An estimate, not a promise: the runner still watches the real
/// peak.
///
/// Second measurement (2026-12-18, ciclo-1): the trainer's own processes peaked at 6 302 MiB with batch 8, and the
/// whole GPU grew by 4 902 MiB with batch 4: below this estimate, which stays on the FUMACA-1 side to be safe.
pub fn estimate(s: &JobSpec) -> Estimate {
    let len = f64::from(s.max_length) / 1024.0;
    let per_seq = (560.0 * len).ceil() as u64;
    let (fixed, per_sample) = match s.kind {
        Kind::Dpo | Kind::VlmDpo => (4_300, per_seq * 2 + 120),
        Kind::Kto => (4_300, per_seq + 200),
        Kind::Grpo | Kind::VlmGrpo => (5_000, per_seq * s.extra.get("num_generations").and_then(serde_json::Value::as_u64).unwrap_or(4).max(1)),
        Kind::Embedding | Kind::Colbert => (2_200, (180.0 * len).ceil() as u64),
        _ => (4_200, per_seq),
    };
    let fixed = if s.lora.is_none() && !s.kind.is_retrieval() { fixed + 4 * 3_400 } else { fixed };
    Estimate { fixed_mib: fixed, per_sample_mib: per_sample }
}

/// The largest batch up to `max` that fits in `free_mib` keeping `reserve_mib` for the rest of the machine.
pub fn fit_batch(free_mib: u64, reserve_mib: u64, est: Estimate, max: u32) -> Option<u32> {
    let room = free_mib.checked_sub(reserve_mib)?;
    (1..=max).rev().find(|&b| est.at(b) <= room)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_smi_lines() {
        let g = parse("24576, 10561\n", "4960, 4748\n1577453, 4884\n").unwrap();
        assert_eq!(g.free_mib(), 14_015);
        assert_eq!(g.apps, vec![(4960, 4748), (1_577_453, 4884)]);
        assert!(parse("", "").is_none());
    }

    #[test]
    fn the_batch_shrinks_to_what_fits_beside_the_shared_server() {
        let e = Estimate { fixed_mib: 4_200, per_sample_mib: 560 };
        assert_eq!(fit_batch(14_000, 2_048, e, 8), Some(8));
        assert_eq!(fit_batch(8_000, 2_048, e, 8), Some(3));
        assert_eq!(fit_batch(5_000, 2_048, e, 8), None);
        assert_eq!(fit_batch(1_000, 2_048, e, 8), None);
    }
}
