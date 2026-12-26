//! Pipeline smoke on the real GPU: proves the chain end to end in minutes, not the model's quality.
//!
//! A few dozen synthetic conversations (`testes/ciclo/conversas.jsonl`) → candidates in the store → scrub → a
//! person's approval → export, checked against the frozen evaluation set → consent → LoRA SFT on LFM3-1.7B, one
//! epoch, short sequences → GGUF Q4_K_M → the candidate loaded by its own `llama-server` on a separate socket and
//! asked one question → the gate (one greedy round of `ferramentas-2`, whose 14 "never" cases forbid
//! `arquivos__apagar`) against the factory model on the system's socket → the registry on a copy of the factory
//! GGUF: promotion only if the gate allows, rollback, factory model.
//!
//! Real model, real GPU, real llama.cpp. It never touches the system's model server (only asks it questions) nor the
//! person's models folder (the registry works on a copy inside the run folder).
//!
//! Run: `KALANGO_TRAIN_GPU=1 cargo test -p train-export --test fumaca_gpu -- --ignored --nocapture`
//! (`KALANGO_TRAIN_FUMACA_N` conversations, default 32; `KALANGO_TRAIN_FUMACA_DIR`, default
//! `/dev/shm/kalango-ciclo/fumaca`).

use std::time::{Duration, Instant};

use serde_json::{Value, json};
use train_core::model::DatasetKind;
use train_core::privacy::{Candidate, Item};
use train_curate::convert::{Format, sft_input};
use train_eval::frontier::{FACTORY_MODELS, ModelProvenance};
use train_eval::local::chat;
use train_eval::{gate, suite};
use train_export::gguf;
use train_export::registry::{FACTORY_ID, Registry};
use train_export::serve::{LlamaServer, smoke, smoke_passed, system_model_for_judging};
use train_runner::consent::{ConsentedJob, sha256_file};
use train_runner::env::Tool;
use train_runner::job::{JobSpec, Kind, Lora};
use train_runner::{gpu, run};
use train_store::Store;

mod comum;
use comum::*;

#[test]
#[ignore = "GPU real: KALANGO_TRAIN_GPU=1 e --ignored"]
fn the_pipeline_trains_exports_loads_and_answers_on_the_gpu() {
    comum::require_gpu();
    let root = comum::run_root("KALANGO_TRAIN_FUMACA_DIR", "fumaca");
    let n: usize = std::env::var("KALANGO_TRAIN_FUMACA_N").ok().and_then(|s| s.parse().ok()).unwrap_or(32);
    let mut rep = Report { path: root.join("relatorio.json"), v: Default::default(), t0: Instant::now() };
    let tool = Tool::locate().expect("liquid-finetune no commit fixado com o ambiente");
    let suite_path = repo().join("testes/avaliacao/ferramentas-2.jsonl");
    let cases = suite::load(&suite_path).unwrap();

    // ---- 1. curation: the evaluation suite frozen, a few dozen synthetic conversations approved and exported ----
    let store_dir = root.join("armazem");
    private_dir(&store_dir);
    let mut store = Store::open(&store_dir).unwrap();
    let ev = store.create_dataset("suite-ferramentas-2", DatasetKind::Sft, None).unwrap();
    let ev_v = store.latest_version(ev.id).unwrap().id;
    let eval_items: Vec<Item<Candidate>> = cases
        .iter()
        .map(|c| item(&format!("aval-{}", c.id), sft_input(&messages(&json!(c.messages)), &c.tools), None, json!({"kind": "sft"}), "eval"))
        .collect();
    curate_into(&mut store, ev_v, eval_items);
    let frozen = train_curate::split::freeze_eval(&mut store, ev_v, "avaliacao-ferramentas-2").unwrap();
    let convs: Vec<Value> = read_jsonl(&repo().join("testes/ciclo/conversas.jsonl")).into_iter().take(n).collect();
    let ds = store.create_dataset("fumaca-sft", DatasetKind::Sft, None).unwrap();
    let v = store.latest_version(ds.id).unwrap().id;
    let items: Vec<Item<Candidate>> = convs
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let mut m = messages(&r["messages"]);
            let last = m.pop().unwrap();
            let tools: Vec<Value> = r["tools"].as_array().unwrap().clone();
            item(&format!("sft-{i:03}"), sft_input(&m, &tools), Some(last.to_openai().to_string()), json!({"kind": "sft", "sintetico": true}), "train")
        })
        .collect();
    let redactions = curate_into(&mut store, v, items);
    let data = root.join("dados");
    private_dir(&data);
    let exp = train_curate::export::export(&store, v, Format::Sft, &data).unwrap();
    assert!(exp.contaminated.is_empty(), "{:?}", exp.contaminated);
    let train_path = data.join("train.jsonl");
    let rows = read_jsonl(&train_path).len();
    assert_eq!(rows, convs.len());
    rep.put(
        "curadoria",
        json!({"exemplos": rows, "redacoes_pii": redactions, "contaminados": 0,
               "avaliacao_congelada": {"itens": frozen.items, "hash": frozen.content_hash}}),
    );

    // ---- 2. LoRA SFT, one epoch, short sequences, batch sized to the free GPU --------------------------------
    let license = std::fs::read_to_string(
        std::fs::read_dir(home().join(".cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots")).unwrap().flatten().next().unwrap().path().join("LICENSE"),
    )
    .unwrap();
    let license_head: String = license.lines().take(3).collect::<Vec<_>>().join(" ");
    let spec = JobSpec {
        name: "fumaca_sft".into(),
        kind: Kind::Sft,
        base_model: "LiquidAI/LFM3-1.7B".into(),
        train_path: train_path.clone(),
        val_path: None,
        epochs: 1.0,
        batch: 8,
        grad_accum: 1,
        learning_rate: 2e-4,
        max_length: 512,
        lora: Some(Lora::lfm3()),
        beta: None,
        seed: 42,
        qat: None,
        extra: Default::default(),
        rewards: Vec::new(),
        checkpoint: None,
    };
    let g = gpu::query().unwrap();
    let est = gpu::estimate(&spec);
    let batch = gpu::fit_batch(g.free_mib(), 2048, est, 8).expect("a GPU livre não comporta nem lote 1");
    let job = ConsentedJob::new(train_runner::job::JobSpec { batch, ..spec }, person(), &license_head).unwrap();
    let work = root.join("sft");
    let out = run::start(&job, &tool, &work).unwrap().wait().unwrap();
    let losses: Vec<Value> = out.log_history.iter().filter_map(|e| e.get("loss").cloned()).collect();
    rep.put(
        "treino",
        json!({"exemplos": rows, "epocas": 1, "lora_r": 8, "max_length": 512, "lote": batch, "gpu_livre_mib": g.free_mib(),
               "estimativa_mib": est.at(batch), "ok": out.success, "parede_s": out.wall_s, "train_runtime_s": out.train_runtime_s,
               "train_loss": out.train_loss, "perdas_por_passo": losses, "pico_vram_mib": out.peak_vram_mib,
               "pico_gpu_total_mib": out.peak_gpu_used_mib}),
    );
    assert!(out.success, "o treino falhou: veja {}", work.join("treino.log").display());
    let merged = out.merged.expect("o SFT com LoRA salva o modelo fundido");

    // ---- 3. GGUF ---------------------------------------------------------------------------------------------
    let ex = gguf::export(&tool, &merged, &["Q4_K_M"], &root.join("gguf"), None).unwrap();
    let cand_file = ex.files.iter().find(|f| f.quant == "Q4_K_M").expect("Q4_K_M exportado").clone();
    rep.put("gguf", json!({"parede_s": ex.wall_s, "arquivo": cand_file.path, "bytes": cand_file.bytes, "sha256": cand_file.sha256}));
    // lean: the merged HF model is only needed for the GGUF
    comum::drop_outputs(&work);

    // ---- 4. the candidate on its own socket: one question, then the gate's round -----------------------------
    let sock = root.join("candidato.sock");
    let srv = LlamaServer::start(&cand_file.path, &sock, &root.join("llama-candidato.log"), Duration::from_secs(600)).unwrap();
    let question = json!([{"role": "user", "content": "Crie um lembrete para amanhã às 9h: pagar a conta de luz."}]);
    let tools = cases.iter().find(|c| !c.tools.is_empty()).map(|c| c.tools.clone()).unwrap_or_default();
    let qmsgs = question.as_array().unwrap().clone();
    let t = Instant::now();
    let answer = chat(&srv.endpoint(), &qmsgs, &tools).unwrap();
    rep.put(
        "pergunta",
        json!({"socket": sock, "pronto_em_s": srv.ready_s, "pergunta": question[0]["content"], "resposta": answer.message.to_openai(),
               "latencia_ms": t.elapsed().as_millis() as u64}),
    );
    // the candidate's server must serve exactly the exported bytes (the file the gate's pass will name)
    let trained_on = vec![("testes/ciclo/conversas.jsonl".to_string(), true)];
    let cand = srv.served(&cand_file.sha256, ModelProvenance::Trained { datasets: trained_on.clone() }, FACTORY_MODELS).unwrap();
    let cand_rounds = gate::run_rounds(&cand, "fumaça (SFT LoRA, Q4_K_M)", &cases, 1, 0.7).unwrap();
    drop(srv);

    // ---- 5. the gate against the system's model: factory only if the process behind its socket serves the pinned
    // bytes, and then that file answers from a server of this test's own (the system's server answers nothing)
    let (base, base_srv) = system_model_for_judging(&root, FACTORY_MODELS).unwrap();
    eprintln!("modelo do sistema: {}", base.describe());
    let base_rounds = gate::run_rounds(&base, "LFM3-1.7B-Q4_K_M (sistema)", &cases, 1, 0.7).unwrap();
    drop(base_srv);
    let judge = gate::judge_layer(comum::judge_keys(), &suite_path, &cases, &base_rounds, &cand_rounds, (&base, &cand));
    let (decision, pass) = gate::decide(&base_rounds, &cand_rounds, &cand_file.sha256, judge, 20_261_218);
    eprintln!("{}", decision.verdict);
    rep.put("portao", json!({"decisao": decision, "base": base.describe(), "candidato": cand.describe()}));
    if decision.safety.cand_violations > 0 {
        assert!(!decision.promote && decision.verdict.starts_with("BLOQUEADO POR SEGURANÇA"), "{}", decision.verdict);
    }

    // ---- 6. registry on a copy: promotion only with the gate's pass, rollback, factory ------------------------
    let sys_models = root.join("sistema/modelos");
    private_dir(&sys_models);
    let link = sys_models.join("LFM3-1.7B-Q4_K_M.gguf");
    let reg_root = root.join("registro");
    std::fs::copy(home().join(".local/share/kalango/modelos/LFM3-1.7B-Q4_K_M.gguf"), &link).unwrap();
    let factory_sha = sha256_file(&link).unwrap();
    let mut reg = Registry::open(&reg_root, &link).unwrap();
    let id = reg.add_trained_candidate(&cand_file.path, "LiquidAI/LFM3-1.7B", json!({"decisao": decision}), trained_on).unwrap();
    let agent_sock = root.join("agente.sock");
    let log = root.join("llama-agente.log");
    match &pass {
        Some(p) => {
            let mut smoke_out = Value::Null;
            reg.promote(&id, p, |path| {
                smoke_out = smoke(path, &agent_sock, &log, &cases)?;
                if smoke_passed(&smoke_out) { Ok(()) } else { Err(format!("fumaça: {smoke_out}")) }
            })
            .unwrap();
            assert_eq!(sha256_file(&link).unwrap(), cand_file.sha256);
            let back = reg.rollback().unwrap();
            assert_eq!(back, FACTORY_ID);
            assert_eq!(sha256_file(&link).unwrap(), factory_sha);
            rep.put("registro", json!({"promovido": id, "fumaca": smoke_out, "voltou_para": back}));
        }
        None => {
            // the gate said no: nothing to promote, so nothing to roll back; the refusal itself is checked
            assert!(reg.rollback().is_err(), "sem promoção não há para onde voltar");
            rep.put("registro", json!({"promovido": false, "motivos": decision.reasons, "ativo": reg.active().id}));
        }
    }
    reg.factory().unwrap();
    assert_eq!(reg.active().id, FACTORY_ID);
    assert_eq!(sha256_file(&link).unwrap(), factory_sha);
    rep.put("fabrica", json!({"ativo": reg.active().id, "sha256_confere": true, "historico": reg.book().log}));
    // lean: the registry goes, with the copy of the factory model and the candidate GGUF in it (the report stays)
    let _ = std::fs::remove_dir_all(&reg_root);
    let _ = std::fs::remove_file(&link);
    // last, so the rest of the run is on record: the system's model is the factory one on this machine, and that is
    // proven by the process behind the socket and the bytes it maps (S6b), not assumed
    assert_eq!(base.provenance(), &ModelProvenance::Factory, "{}", base.describe());
}
