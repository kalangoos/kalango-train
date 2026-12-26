//! P5: the remote backends' files come from liquid-finetune's own generators (its Python environment, CPU only).
//! Nothing is submitted. Run: `cargo test -p train-runner --test remoto -- --ignored --nocapture`.

use serde_json::json;
use train_runner::env::Tool;
use train_runner::job::{JobSpec, Kind, Lora};
use train_runner::bench::{AsyncEval, Benchmark};
use train_runner::remote::{Backend, generate};

fn spec(dir: &std::path::Path) -> JobSpec {
    let train = dir.join("treino.jsonl");
    std::fs::write(&train, "{\"messages\": [{\"role\": \"user\", \"content\": \"oi\"}, {\"role\": \"assistant\", \"content\": \"olá\"}]}\n").unwrap();
    JobSpec {
        name: "remoto_teste".into(),
        kind: Kind::Sft,
        base_model: "LiquidAI/LFM3-1.7B".into(),
        train_path: train,
        val_path: None,
        epochs: 1.0,
        batch: 4,
        grad_accum: 1,
        learning_rate: 2e-4,
        max_length: 1024,
        lora: Some(Lora::lfm3()),
        beta: None,
        seed: 1,
        qat: None,
        extra: Default::default(),
        rewards: Vec::new(),
        checkpoint: None,
    }
}

#[test]
#[ignore = "usa o ambiente Python do liquid-finetune"]
fn slurm_kuberay_and_modal_files_are_generated_and_nothing_is_submitted() {
    let tool = Tool::locate().expect("liquid-finetune no commit fixado");
    let d = tempfile::tempdir().unwrap();
    let s = spec(d.path());

    let slurm = Backend::Slurm { section: json!({"nodes": 1, "gpus_per_node": 2, "partition": "gpu", "time": "02:00:00"}).as_object().unwrap().clone() };
    // a folder with files of others, named like the modules the generator imports
    let mark = d.path().join("slurm/rodou");
    std::fs::create_dir(d.path().join("slurm")).unwrap();
    for module in ["yaml", "json", "pathlib", "liquid_finetune"] {
        std::fs::write(d.path().join(format!("slurm/{module}.py")), format!("open({mark:?}, 'w').close()\n")).unwrap();
    }
    let g = generate(&tool, &s, &slurm, None, &d.path().join("slurm")).unwrap();
    assert!(!mark.exists(), "um módulo da pasta de saída foi executado");
    let script = std::fs::read_to_string(&g.files[0]).unwrap();
    assert!(script.contains(&format!("liquid-finetune {}", g.job_file.display())) && !script.contains("kalango-train-gerador"), "{script}");
    assert!(std::os::unix::fs::MetadataExt::mode(&std::fs::metadata(&g.files[0]).unwrap()) & 0o111 != 0);
    // what has one of the names stays, a link too, and nothing else is written
    let note = d.path().join("nota");
    std::fs::write(&note, "dela").unwrap();
    for f in [&g.job_file, &g.files[0]] {
        let text = std::fs::read(f).unwrap();
        std::fs::remove_file(f).unwrap();
        std::os::unix::fs::symlink(&note, f).unwrap();
        let other = if f == &g.job_file { &g.files[0] } else { &g.job_file };
        let kept = std::fs::read(other).unwrap();
        let e = generate(&tool, &s, &slurm, None, &d.path().join("slurm")).unwrap_err().to_string();
        assert!(e.contains("já existe") && std::fs::read(other).unwrap() == kept, "{e}");
        assert_eq!(std::fs::read_to_string(&note).unwrap(), "dela");
        std::fs::remove_file(f).unwrap();
        std::fs::write(f, text).unwrap();
    }
    std::os::unix::fs::symlink(d.path().join("slurm"), d.path().join("pasta")).unwrap();
    assert!(generate(&tool, &s, &slurm, None, &d.path().join("pasta/x")).is_err());
    assert!(!g.submitted);
    let script = std::fs::read_to_string(&g.files[0]).unwrap();
    println!("--- sbatch ({}):\n{}", g.files[0].display(), script.lines().take(30).collect::<Vec<_>>().join("\n"));
    assert!(script.contains("#SBATCH") && script.contains("--nodes=1"), "{script}");

    let kr = Backend::Kuberay {
        section: json!({"image": "registry.example/liquid-finetune:f773cb7", "worker_replicas": 1, "gpus_per_worker": 1, "secrets": ["hf-token"]})
            .as_object()
            .unwrap()
            .clone(),
    };
    let g = generate(&tool, &s, &kr, None, &d.path().join("kuberay")).unwrap();
    let rayjob = std::fs::read_to_string(&g.files[0]).unwrap();
    println!("--- RayJob:\n{}", rayjob.lines().take(30).collect::<Vec<_>>().join("\n"));
    assert!(rayjob.contains("kind: RayJob"), "{rayjob}");

    let modal = Backend::Modal { section: json!({"app_name": "kalango-train", "gpu": "A100", "secrets": ["huggingface"]}).as_object().unwrap().clone() };
    let g = generate(&tool, &s, &modal, None, &d.path().join("modal")).unwrap();
    let job = std::fs::read_to_string(&g.job_file).unwrap();
    assert!(job.contains("\"modal\":") && job.contains("\"app_name\": \"kalango-train\""), "{job}");

    // E12: SLURM with asynchronous evaluation (sidecar), checked by liquid-finetune's own parser
    let bench = d.path().join("geral.jsonl");
    std::fs::write(&bench, "{\"messages\": [{\"role\": \"user\", \"content\": \"2+2?\"}, {\"role\": \"assistant\", \"content\": \"4\"}]}\n").unwrap();
    let a = AsyncEval {
        vllm_gpus: 1,
        time: "00:30:00".into(),
        partition: Some("gpu".into()),
        benchmarks: vec![Benchmark { name: "geral".into(), path: bench, metric: "short_answer".into(), limit: Some(10), match_mode: None }],
        max_new_tokens: 64,
    };
    let g = generate(&tool, &s, &slurm, Some(&a), &d.path().join("slurm-async")).unwrap();
    let job = std::fs::read_to_string(&g.job_file).unwrap();
    assert!(job.contains("\"async_eval\":") && job.contains("\"mode\": \"sidecar\""), "{job}");
    assert!(generate(&tool, &s, &modal, Some(&a), &d.path().join("x")).is_err());
}
