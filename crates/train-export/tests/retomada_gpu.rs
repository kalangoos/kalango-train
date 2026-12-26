//! A training stopped in the middle and resumed, on the real GPU: LoRA SFT on LFM3-1.7B with few invented
//! conversations, once from end to end and once stopped after a checkpoint and resumed from it. Both must end at the
//! same step with a comparable loss. The optimizer's pickle goes through the isolated `torch.load`, which refuses code.
//!
//! Run: `cargo build -p train-runner` and then
//! `KALANGO_TRAIN_GPU=1 cargo test -p train-export --test retomada_gpu -- --ignored --nocapture`
//! (`KALANGO_TRAIN_RETOMADA_DIR` = run folder, default `/dev/shm/kalango-ciclo/retomada`).

use std::path::PathBuf;
use std::time::{Duration, Instant};

use serde_json::Value;
use train_runner::consent::ConsentedJob;
use train_runner::env::Tool;
use train_runner::job::{CheckpointRef, JobSpec, Kind, Lora};
use train_runner::{gpu, isolated, run};

mod comum;
use comum::*;

const LICENSE: &str = "LFM Open License (teste)";

/// Step and loss of each logged step.
fn losses(history: &[Value]) -> Vec<(u64, f64)> {
    history.iter().filter_map(|e| Some((e["step"].as_u64()?, e["loss"].as_f64()?))).collect()
}

#[test]
#[ignore = "GPU real: KALANGO_TRAIN_GPU=1 e --ignored"]
fn a_stopped_training_goes_on_to_the_same_end() {
    comum::require_gpu();
    let root = std::env::var_os("KALANGO_TRAIN_RETOMADA_DIR").map(PathBuf::from).unwrap_or_else(|| "/dev/shm/kalango-ciclo/retomada".into());
    private_dir(&root);
    let tool = Tool::locate().expect("liquid-finetune no commit fixado com o ambiente");
    let text = std::fs::read_to_string(repo().join("testes/ciclo/conversas.jsonl")).unwrap();
    let data = root.join("treino.jsonl");
    std::fs::write(&data, text.lines().take(24).map(|l| format!("{l}\n")).collect::<String>()).unwrap();
    let spec = JobSpec {
        name: "retomada".into(),
        kind: Kind::Sft,
        base_model: "LiquidAI/LFM3-1.7B".into(),
        train_path: data,
        val_path: None,
        epochs: 3.0,
        batch: 2,
        grad_accum: 1,
        learning_rate: 5e-5,
        max_length: 1024,
        lora: Some(Lora::lfm3()),
        beta: None,
        seed: 42,
        qat: None,
        extra: Default::default(),
        rewards: Vec::new(),
        checkpoint: None,
    };
    let batch = gpu::fit_batch(gpu::query().unwrap().free_mib(), 2048, gpu::estimate(&spec), 2);
    assert_eq!(batch, Some(2), "a GPU livre não comporta o lote do teste");
    for d in ["inteiro", "parado", "retomado"] {
        let _ = std::fs::remove_dir_all(root.join(d));
    }
    let drop_model = |work: &PathBuf, out: &run::Outcome| run::remove_model(work, out.merged.as_ref().expect("modelo fundido")).unwrap();

    let job = ConsentedJob::new(spec.clone(), person(), LICENSE).unwrap();
    let work = root.join("inteiro");
    let whole = run::start(&job, &tool, &work).unwrap().wait().unwrap();
    assert!(whole.success, "veja {}", work.join("treino.log").display());
    drop_model(&work, &whole);
    let end = losses(&whole.log_history);
    eprintln!("inteiro: {:.1} s, último passo {:?}, perda média {:?}, pico {} MiB", whole.wall_s, end.last(), whole.train_loss, whole.peak_vram_mib);

    let work = root.join("parado");
    let saving = run::Saving { every: Duration::from_secs(4), ..Default::default() };
    let mut stopped = run::start_saving(&job, &tool, &work, saving).unwrap();
    let recorded = || -> Vec<Value> {
        let text = std::fs::read_to_string(work.join("pontos.json")).unwrap_or_default();
        serde_json::from_str::<Value>(&text).ok().and_then(|v| v["points"].as_array().cloned()).unwrap_or_default()
    };
    let limit = Instant::now() + Duration::from_secs(400);
    while recorded().is_empty() {
        assert!(Instant::now() < limit, "nenhum ponto de retomada");
        std::thread::sleep(Duration::from_millis(100));
    }
    stopped.cancel(Duration::from_secs(10)).unwrap();
    assert!(!stopped.wait().unwrap().success);
    let points = recorded();
    let step = points.iter().filter_map(|p| p["step"].as_u64()).max().unwrap();
    let last = end.last().unwrap().0;
    assert!(points.len() <= 2 && step < last, "parado no passo {step} de {last}");
    let size: u64 = run::find_outputs(&work.join("saidas")).1.iter().flat_map(|d| std::fs::read_dir(d).unwrap()).map(|e| e.unwrap().metadata().unwrap().len()).sum();
    eprintln!("parado: ponto no passo {step} de {last}; {} ponto(s), {size} bytes ao todo", points.len());

    let mut resumed = JobSpec { checkpoint: Some(CheckpointRef { run: "parado".into(), step }), ..spec };
    let found = train_runner::checkpoint::prepare(&root, &mut resumed).unwrap();
    let job = ConsentedJob::resuming(resumed, person(), LICENSE, found).unwrap();
    let new = root.join("retomado");
    let out = run::start(&job, &tool, &new).unwrap().wait().unwrap();
    assert!(out.success, "veja {}", new.join("treino.log").display());
    drop_model(&new, &out);
    let again = losses(&out.log_history);
    let loss = |v: &[(u64, f64)], s: u64| v.iter().find(|(n, _)| *n == s).map(|(_, l)| *l);
    eprintln!("retomado: {:.1} s; passo: perda do inteiro / do retomado", out.wall_s);
    for s in (step.saturating_sub(1)..=last).filter(|s| *s <= step + 3 || *s + 3 > last) {
        eprintln!("  {s}: {:?} / {:?}", loss(&end, s), loss(&again, s));
    }
    assert_eq!(again.last().unwrap().0, last, "o retomado acaba em outro passo");
    // it went on, it did not start over: the bar of the new run starts at the checkpoint
    assert_eq!(again.iter().filter(|(s, _)| *s <= step).count() as u64, step);
    let mean = |v: &[(u64, f64)]| v.iter().filter(|(s, _)| *s > step).map(|(_, l)| l).sum::<f64>() / (last - step) as f64;
    let (a, b) = (mean(&end), mean(&again));
    eprintln!("perda média depois do passo {step}: {a:.4} inteiro, {b:.4} retomado");
    assert!((a - b).abs() < 0.1 * a, "{a} e {b}");
    // never more than two, whatever the copy
    assert!(run::find_outputs(&new.join("saidas")).1.len() <= 2);

    // a pickle that runs code, loaded the way that would allow it
    let probe = root.join("pickle");
    let _ = std::fs::remove_dir_all(&probe);
    std::fs::create_dir_all(probe.join("saidas")).unwrap();
    let script = probe.join("prova.py");
    std::fs::write(&script, PICKLE).unwrap();
    let home = train_runner::output::Output::make(&probe.join(isolated::HOME_DIR)).unwrap();
    let mut policy = isolated::base_policy(&tool, &probe, &home, &probe.join("saidas")).unwrap();
    policy.read.push(script.clone());
    let quiet = || std::process::Stdio::null();
    let mut child = isolated::start(&tool, "prova do ponto", &policy, &probe.join("isolamento.json"), &[script.display().to_string()], [quiet(), quiet(), quiet()]).unwrap();
    assert!(child.wait().unwrap().success());
    let told = std::fs::read_to_string(probe.join("saidas/relato")).unwrap();
    eprintln!("pickle com código: {told}");
    assert!(told.starts_with("recusado") && !probe.join("saidas/executou").exists());
    let _ = std::fs::remove_dir_all(&root);
}

const PICKLE: &str = r#"
import os, pickle, torch
out = os.environ["OUTPUT_DIR"]
class Code:
    def __reduce__(self):
        return (os.mkdir, (out + "/executou",))
torch.save({"a": Code()}, out + "/optimizer.pt")
try:
    torch.load(out + "/optimizer.pt", weights_only=False)
    told = "carregado"
except pickle.UnpicklingError as e:
    told = "recusado: " + str(e).splitlines()[0][:80]
open(out + "/relato", "w").write(told)
"#;
