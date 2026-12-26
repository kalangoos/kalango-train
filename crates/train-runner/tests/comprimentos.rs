//! The count made before the consent, with the real tokenizer, on the 24 conversations that stopped a training with
//! `max_length` 512. No GPU: it needs the training environment and LFM3-1.7B in the cache.
//!
//! Run: `cargo test -p train-runner --test comprimentos -- --ignored --nocapture`

use train_runner::env::Tool;
use train_runner::job::{JobSpec, Kind, Lora};
use train_runner::lengths;

#[test]
#[ignore = "ambiente de treino e LFM3-1.7B no cache"]
fn the_conversations_that_stopped_a_training_are_counted_before_it() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().canonicalize().unwrap();
    let all = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../testes/ciclo/conversas.jsonl")).unwrap();
    let train_path = root.join("treino.jsonl");
    std::fs::write(&train_path, all.lines().take(24).map(|l| format!("{l}\n")).collect::<String>()).unwrap();
    let spec = JobSpec {
        name: "conta".into(),
        kind: Kind::Sft,
        base_model: "LiquidAI/LFM3-1.7B".into(),
        train_path,
        val_path: None,
        epochs: 1.0,
        batch: 2,
        grad_accum: 1,
        learning_rate: 5e-5,
        max_length: 512,
        lora: Some(Lora::lfm3()),
        beta: None,
        seed: 42,
        qat: None,
        extra: Default::default(),
        rewards: Vec::new(),
        checkpoint: None,
    };
    let t = std::time::Instant::now();
    let runs = root.join("treinos");
    std::fs::create_dir(&runs).unwrap();
    let l = lengths::measure(&spec, &Tool::locate().unwrap(), &runs).unwrap();
    assert_eq!(std::fs::read_dir(&runs).unwrap().count(), 0);
    let (short, long) = (l.at(512), l.at(1024));
    let offer = l.offer(&spec, 13_000, 2048);
    eprintln!("{:.1} s; com 512: {short:?}; com 1024: {long:?}; a maior tem {} tokens; oferece {offer:?}", t.elapsed().as_secs_f64(), l.whole());
    assert_eq!((short.total, long.total), (24, 24));
    assert!(short.lost > 2 && short.too_many);
    assert!(long.lost == 0 && long.cut == 0 && !long.too_many);
    assert!(offer.is_some_and(|n| n >= l.whole() && n <= 1024));
}
