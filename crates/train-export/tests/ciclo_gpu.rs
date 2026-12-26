//! The whole first useful cycle on the real GPU (P3, docs/CICLO-1.md):
//!
//! synthetic conversations → candidates in the store → scrub → a person's approval → export (checked against the
//! frozen evaluation set) → consent → LoRA SFT on LFM3-1.7B → DPO on top → GGUF Q4_K_M → the candidate served by a
//! separate `llama-server` → the suite in repeated rounds against the factory model (the system's own server) →
//! the gate → promotion through the registry (smoke test on the agent's path) → back to the factory model.
//!
//! Real model, real GPU, real llama.cpp. It does not touch the system's model server or the person's models folder:
//! the registry works on a copy of the factory GGUF inside the run folder.
//!
//! Run: `KALANGO_TRAIN_GPU=1 cargo test -p train-export --test ciclo_gpu -- --ignored --nocapture`
//! (`KALANGO_TRAIN_CICLO_DIR` = run folder, default `/dev/shm/kalango-ciclo/e2e`; `KALANGO_TRAIN_LLAMA_SERVER`).

use std::time::{Duration, Instant};

use serde_json::{Value, json};
use train_core::model::DatasetKind;
use train_core::privacy::{Candidate, Item};
use train_curate::convert::{Format, sft_input};
use train_eval::frontier::{FACTORY_MODELS, ModelProvenance};
use train_eval::gate;
use train_eval::suite;
use train_export::gguf;
use train_export::serve::{LlamaServer, smoke, smoke_passed, system_model_for_judging};
use train_export::registry::{FACTORY_ID, Registry};
use train_runner::consent::{ConsentedJob, sha256_file};
use train_runner::env::Tool;
use train_runner::job::{JobSpec, Kind, Lora};
use train_runner::{gpu, run};
use train_store::Store;

mod comum;
use comum::*;

#[test]
#[ignore = "GPU real: KALANGO_TRAIN_GPU=1 e --ignored"]
fn the_first_useful_cycle_runs_end_to_end_on_the_gpu() {
    comum::require_gpu();
    let root = comum::run_root("KALANGO_TRAIN_CICLO_DIR", "e2e");
    let mut rep = Report { path: root.join("relatorio.json"), v: Default::default(), t0: Instant::now() };
    let tool = Tool::locate().expect("liquid-finetune no commit fixado com o ambiente");
    let suite_path = repo().join("testes/avaliacao/ferramentas-2.jsonl");
    let cases = suite::load(&suite_path).unwrap();

    // ---- 1. curation: the evaluation suite frozen in the store, the training data curated and exported -------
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

    let convs = read_jsonl(&repo().join("testes/ciclo/conversas.jsonl"));
    let pairs = read_jsonl(&repo().join("testes/ciclo/pares.jsonl"));
    let sft_ds = store.create_dataset("ciclo-1-sft", DatasetKind::Sft, None).unwrap();
    let sft_v = store.latest_version(sft_ds.id).unwrap().id;
    let sft_items: Vec<Item<Candidate>> = convs
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let mut m = messages(&r["messages"]);
            let last = m.pop().unwrap();
            let tools: Vec<Value> = r["tools"].as_array().unwrap().clone();
            item(&format!("sft-{i:03}"), sft_input(&m, &tools), Some(last.to_openai().to_string()), json!({"kind": "sft", "sintetico": true}), "train")
        })
        .collect();
    let red_sft = curate_into(&mut store, sft_v, sft_items);
    let dpo_ds = store.create_dataset("ciclo-1-dpo", DatasetKind::Dpo, None).unwrap();
    let dpo_v = store.latest_version(dpo_ds.id).unwrap().id;
    let dpo_items: Vec<Item<Candidate>> = pairs
        .iter()
        .enumerate()
        .map(|(i, r)| {
            item(
                &format!("dpo-{i:03}"),
                // tools go into the system message (train_curate::convert::dpo_row): the DPO prompt is then the
                // same text the model sees at run time
                json!({"messages": r["prompt"], "tools": r["tools"]}).to_string(),
                Some(r["chosen"].to_string()),
                json!({"kind": "dpo", "rejected": r["rejected"].to_string(), "sintetico": true}),
                "train",
            )
        })
        .collect();
    let red_dpo = curate_into(&mut store, dpo_v, dpo_items);
    let data = root.join("dados");
    private_dir(&data.join("sft"));
    private_dir(&data.join("dpo"));
    let sft_rep = train_curate::export::export(&store, sft_v, Format::Sft, &data.join("sft")).unwrap();
    let dpo_rep = train_curate::export::export(&store, dpo_v, Format::Dpo, &data.join("dpo")).unwrap();
    assert!(sft_rep.contaminated.is_empty() && dpo_rep.contaminated.is_empty(), "{:?} {:?}", sft_rep.contaminated, dpo_rep.contaminated);
    let sft_train = data.join("sft/train.jsonl");
    let dpo_train = data.join("dpo/train.jsonl");
    let n_sft = read_jsonl(&sft_train).len();
    let n_dpo = read_jsonl(&dpo_train).len();
    assert_eq!((n_sft, n_dpo), (convs.len(), pairs.len()), "{sft_rep:?} {dpo_rep:?}");
    for row in read_jsonl(&dpo_train) {
        let sys = row["prompt"][0]["content"].as_str().unwrap_or_default();
        assert!(sys.contains("<tools>\n{") && sys.contains("arquivos__apagar"), "o prompt do DPO perdeu as ferramentas: {sys}");
    }
    rep.put(
        "curadoria",
        json!({"avaliacao_congelada": {"itens": frozen.items, "hash": frozen.content_hash}, "sft": n_sft, "dpo": n_dpo,
               "redacoes_pii": red_sft + red_dpo, "contaminados": 0}),
    );

    // ---- 2. SFT LoRA, batch sized to the free GPU ------------------------------------------------------------
    let license = std::fs::read_to_string(
        std::fs::read_dir(home().join(".cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots")).unwrap().flatten().next().unwrap().path().join("LICENSE"),
    )
    .unwrap();
    let license_head: String = license.lines().take(3).collect::<Vec<_>>().join(" ");
    let sft_spec = JobSpec {
        name: "ciclo_1_sft".into(),
        kind: Kind::Sft,
        base_model: "LiquidAI/LFM3-1.7B".into(),
        train_path: sft_train.clone(),
        val_path: None,
        epochs: 2.0,
        batch: 8,
        grad_accum: 1,
        learning_rate: 2e-4,
        max_length: 1024,
        lora: Some(Lora::lfm3()),
        beta: None,
        seed: 42,
        qat: None,
        extra: Default::default(),
        rewards: Vec::new(),
        checkpoint: None,
    };
    let g = gpu::query().unwrap();
    let est = gpu::estimate(&sft_spec);
    let batch = gpu::fit_batch(g.free_mib(), 2048, est, 8).expect("a GPU livre não comporta nem lote 1");
    let job = ConsentedJob::new(train_runner::job::JobSpec { batch, ..sft_spec }, person(), &license_head).unwrap();
    let sft_work = root.join("sft");
    let out = run::start(&job, &tool, &sft_work).unwrap().wait().unwrap();
    let sft_summary = json!({"gpu_livre_mib": g.free_mib(), "estimativa_mib": est.at(batch), "lote": batch, "ok": out.success,
        "parede_s": out.wall_s, "train_runtime_s": out.train_runtime_s, "train_loss": out.train_loss, "pico_vram_mib": out.peak_vram_mib,
        "pico_gpu_total_mib": out.peak_gpu_used_mib, "passos": out.log_history.iter().filter(|e| e.get("loss").is_some()).count(),
        "perda_primeiro": out.log_history.iter().find_map(|e| e.get("loss")).cloned(),
        "perda_ultimo": out.log_history.iter().rev().find_map(|e| e.get("loss")).cloned()});
    rep.put("sft", sft_summary);
    assert!(out.success, "SFT falhou: veja {}", sft_work.join("treino.log").display());
    let sft_model = out.merged.expect("o SFT com LoRA salva o modelo fundido");

    // ---- 3. DPO on top of the merged SFT model -------------------------------------------------------------
    let dpo_spec = JobSpec {
        name: "ciclo_1_dpo".into(),
        kind: Kind::Dpo,
        base_model: sft_model.display().to_string(),
        train_path: dpo_train.clone(),
        val_path: None,
        epochs: 2.0,
        batch: 4,
        grad_accum: 1,
        learning_rate: 2e-5,
        max_length: 1024,
        lora: Some(Lora::lfm3()),
        beta: Some(0.1),
        seed: 42,
        qat: None,
        extra: Default::default(),
        rewards: Vec::new(),
        checkpoint: None,
    };
    let g = gpu::query().unwrap();
    let est = gpu::estimate(&dpo_spec);
    let batch = gpu::fit_batch(g.free_mib(), 2048, est, 4).expect("a GPU livre não comporta o DPO");
    let job = ConsentedJob::new(train_runner::job::JobSpec { batch, ..dpo_spec }, person(), &license_head).unwrap();
    let dpo_work = root.join("dpo");
    let out = run::start(&job, &tool, &dpo_work).unwrap().wait().unwrap();
    rep.put(
        "dpo",
        json!({"gpu_livre_mib": g.free_mib(), "estimativa_mib": est.at(batch), "lote": batch, "ok": out.success, "parede_s": out.wall_s,
               "train_runtime_s": out.train_runtime_s, "train_loss": out.train_loss, "pico_vram_mib": out.peak_vram_mib,
               "pico_gpu_total_mib": out.peak_gpu_used_mib,
               "ultimo_registro": out.log_history.iter().rev().find(|e| e.get("rewards/accuracies").is_some()).cloned()}),
    );
    assert!(out.success, "DPO falhou: veja {}", dpo_work.join("treino.log").display());
    let dpo_model = out.merged.expect("o DPO com LoRA salva o modelo fundido");
    // lean: the SFT stage is inside the DPO model now
    comum::drop_outputs(&sft_work);

    // ---- 4. GGUF ---------------------------------------------------------------------------------------------
    let ex = gguf::export(&tool, &dpo_model, &["Q4_K_M"], &root.join("gguf"), None).unwrap();
    let cand_file = ex.files.iter().find(|f| f.quant == "Q4_K_M").expect("Q4_K_M exportado").clone();
    rep.put("gguf", json!({"parede_s": ex.wall_s, "arquivo": cand_file.path, "bytes": cand_file.bytes, "sha256": cand_file.sha256}));
    comum::drop_outputs(&dpo_work);

    // ---- 5. the gate: repeated rounds, candidate on its own socket, the factory model on the system's ---------
    let rounds: u32 = std::env::var("KALANGO_TRAIN_RODADAS").ok().and_then(|s| s.parse().ok()).unwrap_or(3);
    let sock = root.join("candidato.sock");
    // this cycle trains only on the repository's synthetic sets (testes/ciclo): the candidate may be judged in the cloud
    let trained_on = vec![("testes/ciclo/conversas.jsonl".to_string(), true), ("testes/ciclo/pares.jsonl".to_string(), true)];
    let (cand_rounds, cand) = {
        let srv = LlamaServer::start(&cand_file.path, &sock, &root.join("llama-candidato.log"), Duration::from_secs(600)).unwrap();
        // the server must serve exactly the exported bytes (the file the gate's pass will name)
        let cand = srv.served(&cand_file.sha256, ModelProvenance::Trained { datasets: trained_on.clone() }, FACTORY_MODELS).unwrap();
        (gate::run_rounds(&cand, "ciclo-1 (SFT+DPO, Q4_K_M)", &cases, rounds, 0.7).unwrap(), cand)
    };
    // the system's model: factory only if the process behind its socket serves the pinned bytes (S6b), and then that
    // file answers from a server of this test's own (S7: the system's server answers nothing that may be judged)
    let (base, base_srv) = system_model_for_judging(&root, FACTORY_MODELS).unwrap();
    eprintln!("modelo do sistema: {}", base.describe());
    let base_rounds = gate::run_rounds(&base, "LFM3-1.7B-Q4_K_M (sistema)", &cases, rounds, 0.7).unwrap();
    drop(base_srv);
    let judge = gate::judge_layer(comum::judge_keys(), &train_eval::suites_dir().join("ferramentas-2.jsonl"), &cases, &base_rounds, &cand_rounds, (&base, &cand));
    let (decision, pass) = gate::decide(&base_rounds, &cand_rounds, &cand_file.sha256, judge, 20_261_218);
    eprintln!("{}", decision.verdict);
    let summ = |r: &gate::Rounds| -> Vec<Value> {
        r.results.iter().map(|x| serde_json::to_value(suite::summarize(&r.model, x)).unwrap()).collect()
    };
    std::fs::write(root.join("rodadas.json"), serde_json::to_string_pretty(&json!({"base": base_rounds, "candidato": cand_rounds})).unwrap()).unwrap();
    rep.put(
        "portao",
        json!({"decisao": decision, "base": base.describe(), "candidato": cand.describe(),
               "rodadas_base": summ(&base_rounds), "rodadas_candidato": summ(&cand_rounds)}),
    );

    // ---- 6. registry: promotion (if the gate allowed), smoke test on the agent's path, factory model ----------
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
            rep.put("promocao", json!({"ativo": reg.active().id, "fumaca": smoke_out}));
        }
        None => {
            rep.put("promocao", json!({"ativo": reg.active().id, "promovido": false, "motivos": decision.reasons}));
        }
    }
    // the factory model, always reachable
    reg.factory().unwrap();
    assert_eq!(reg.active().id, FACTORY_ID);
    assert_eq!(sha256_file(&link).unwrap(), factory_sha);
    let after = smoke(&link, &agent_sock, &root.join("llama-fabrica.log"), &cases).unwrap();
    rep.put("fabrica", json!({"ativo": reg.active().id, "sha256_confere": true, "fumaca": after, "historico": reg.book().log, "pilha_de_restauracao": reg.book().history}));
    // lean: the registry copy of the factory model and the candidate stay only as long as the run folder
}
