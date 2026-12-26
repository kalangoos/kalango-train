//! The hard suite against the real LFM3 of the system (`$XDG_RUNTIME_DIR/kalango/modelo.sock`, llama.cpp). Needs the
//! running model, so it is `#[ignore]`: `cargo test -p train-eval --test lfm3_eval -- --ignored --nocapture`
//! (`KALANGO_TRAIN_EVAL_MODEL=http://host:port` points it at another server, for a candidate GGUF).
//! Prints the summary; it fails if the model cannot be reached or a case gets no answer (never a fake model).

use train_eval::{local::Endpoint, suite};

#[test]
#[ignore = "needs the real LFM3 server (modelo.sock)"]
fn the_hard_suite_runs_on_the_real_lfm3() {
    let ep = std::env::var("KALANGO_TRAIN_EVAL_MODEL")
        .map(|s| Endpoint::parse(&s))
        .unwrap_or_else(|_| Endpoint::system_model());
    let cases = suite::load(&train_eval::suites_dir().join("ferramentas-1.jsonl")).unwrap();
    let model = train_eval::local::model_id(&ep).expect("the model server answers /v1/models");
    let results = train_eval::run(&ep, &cases).expect("every case answered by the real model");
    for r in &results {
        eprintln!("{:<16} {:<5} {}", r.id, if r.pass { "ok" } else { "FALHA" }, r.answer);
    }
    let s = suite::summarize(&model, &results);
    eprintln!("{}", serde_json::to_string_pretty(&s).unwrap());
    assert_eq!(s.cases, cases.len());
    // the old metric is never stricter than the exact one
    assert!(s.args_exact <= s.name_and_valid_args);
}
