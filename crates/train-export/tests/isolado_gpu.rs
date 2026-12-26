//! Isolated training on the real GPU, in two short stages: LoRA SFT on LFM3-1.7B (8 invented conversations) and DPO
//! (4 pairs) on top of the merged folder it saved. The second stage is the point: the merged folder carries the model's
//! Python code, copied by Transformers, and must pass the manifest's check like the hub model does.
//!
//! Run: `cargo build -p train-runner` and then
//! `KALANGO_TRAIN_GPU=1 cargo test -p train-export --test isolado_gpu -- --ignored --nocapture`
//! (`KALANGO_TRAIN_ISOLADO_DIR` = run folder, default `/dev/shm/kalango-ciclo/isolado`).

use std::path::{Path, PathBuf};

use train_runner::consent::ConsentedJob;
use train_runner::env::Tool;
use train_runner::job::{JobSpec, Kind, Lora};
use train_runner::{code, gpu, run};

mod comum;
use comum::*;

#[test]
#[ignore = "GPU real: KALANGO_TRAIN_GPU=1 e --ignored"]
fn a_second_stage_continues_from_the_merged_model_inside_the_isolation() {
    comum::require_gpu();
    let root = comum::run_root("KALANGO_TRAIN_ISOLADO_DIR", "isolado");
    let tool = Tool::locate().expect("liquid-finetune no commit fixado com o ambiente");
    let rows = |from: &str, n: usize, to: &str| -> PathBuf {
        let text = std::fs::read_to_string(repo().join("testes/ciclo").join(from)).unwrap();
        let p = root.join(to);
        std::fs::write(&p, text.lines().take(n).map(|l| format!("{l}\n")).collect::<String>()).unwrap();
        p
    };
    let train = |name: &str, kind: Kind, base: &str, data: &Path| -> run::Outcome {
        let mut spec = JobSpec {
            name: name.into(),
            kind,
            base_model: base.into(),
            train_path: data.into(),
            val_path: None,
            epochs: 1.0,
            batch: 4,
            grad_accum: 1,
            learning_rate: 2e-5,
            max_length: 512,
            lora: Some(Lora::lfm3()),
            beta: None,
            seed: 42,
            qat: None,
            extra: Default::default(),
            rewards: Vec::new(),
            checkpoint: None,
        };
        spec.batch = gpu::fit_batch(gpu::query().unwrap().free_mib(), 2048, gpu::estimate(&spec), 4).expect("a GPU livre não comporta nem lote 1");
        let job = ConsentedJob::new(spec, person(), "LFM Open License (teste)").unwrap();
        let work = root.join(name);
        let out = run::start(&job, &tool, &work).unwrap().wait().unwrap();
        eprintln!("{name}: ok {} em {:.1} s, perda {:?}, pico {} MiB", out.success, out.wall_s, out.train_loss, out.peak_vram_mib);
        assert!(out.success, "{name}: veja {}", work.join("treino.log").display());
        assert!(!work.join("casa").exists(), "a HOME temporária ficou para trás");
        out
    };
    let sft = train("sft", Kind::Sft, "LiquidAI/LFM3-1.7B", &rows("conversas.jsonl", 8, "sft.jsonl"));
    let merged = sft.merged.expect("o SFT com LoRA salva o modelo fundido");
    code::verify_dir(&merged).unwrap_or_else(|e| panic!("{e} ({})", merged.display()));
    let dpo = train("dpo", Kind::Dpo, &merged.display().to_string(), &rows("pares.jsonl", 4, "dpo.jsonl"));
    assert!(dpo.merged.is_some());

    // and code changed in that folder is not run
    std::fs::write(merged.join("modeling_lfm3.py"), "print('outro')\n").unwrap();
    assert!(matches!(code::verify_dir(&merged), Err(code::CodeError::Changed(..))));
    let _ = std::fs::remove_dir_all(&root);
}
