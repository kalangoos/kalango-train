//! P6 on the real GPU: liquid-finetune's own evaluator (`liquid-finetune eval`, backend `llama_cpp`, E01/E02) on
//! GGUF files: the factory model and, when given, a candidate. The benchmark is testes/avaliacao/geral-1.jsonl
//! (general questions in pt-BR, metric `short_answer`): a forgetting check, the trained model should not lose them.
//!
//! The evaluator is isolated (no socket); the runner starts a llama-server for it and stops it at the end.
//! Run: `KALANGO_TRAIN_GPU=1 cargo test -p train-export --test p6_gpu -- --ignored --nocapture`
//! (`KALANGO_TRAIN_CANDIDATO=<file.gguf>`; `KALANGO_TRAIN_P6_DIR`, default `/dev/shm/kalango-ciclo/p6`).

use std::path::PathBuf;
use std::time::Instant;

use serde_json::json;
use train_runner::bench::{Benchmark, EvalSpec, run};
use train_runner::env::Tool;

mod comum;
use comum::*;

#[test]
#[ignore = "GPU real: KALANGO_TRAIN_GPU=1 e --ignored"]
fn liquid_finetune_evaluates_gguf_models() {
    comum::require_gpu();
    let root = comum::run_root("KALANGO_TRAIN_P6_DIR", "p6");
    let mut rep = Report { path: root.join("relatorio.json"), v: Default::default(), t0: Instant::now() };
    let tool = Tool::locate().expect("liquid-finetune no commit fixado com o ambiente");
    // read-only: the factory GGUF the agent loads today
    let factory = std::env::var_os("KALANGO_MODELO").map(PathBuf::from).unwrap_or_else(|| home().join(".local/share/kalango/modelos/LFM3-1.7B-Q4_K_M.gguf"));
    let mut models = vec![("fabrica", std::fs::canonicalize(&factory).expect("modelo de fábrica"))];
    if let Some(c) = std::env::var_os("KALANGO_TRAIN_CANDIDATO") {
        models.push(("candidato", PathBuf::from(c)));
    }
    let bench = Benchmark { name: "geral_1".into(), path: repo().join("testes/avaliacao/geral-1.jsonl"), metric: "short_answer".into(), limit: None, match_mode: None };
    for (label, gguf) in models {
        let spec = EvalSpec {
            name: format!("p6_{label}"),
            gguf: gguf.clone(),
            benchmarks: vec![bench.clone()],
            max_new_tokens: 64,
            server_binary: train_export::serve::server_binary(),
        };
        let out = run(&tool, &spec, &root.join(label)).unwrap_or_else(|e| panic!("{label}: {e}"));
        rep.put(label, json!({"gguf": gguf, "metricas": out.metrics, "parede_s": out.wall_s}));
        assert!(!out.metrics.is_empty(), "{label}: sem métricas");
    }
}
