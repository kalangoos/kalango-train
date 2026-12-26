//! P4 on the real GPU (docs/CICLO-1.md §P4): the other trainers, each a short real run from curated synthetic data.
//!
//! - embedding: LFM2.5-Embedding-350M (the only LFM2.5 use allowed, until an LFM3 embedding exists), retrieval
//!   metrics before (`eval_on_start`) and after, on held-out queries;
//! - colbert: LFM2.5-ColBERT-350M, the same;
//! - kto: LoRA KTO on LFM3-1.7B, 16 invented answers marked good or bad (a question with its right passage, and with
//!   a wrong one);
//! - grpo: LoRA GRPO on LFM3-1.7B with our tool-use reward (testes/ciclo/recompensa_ferramentas.py), generation in
//!   Transformers (the public vLLM does not run LFM3), reward at the first and last steps;
//! - qat: one epoch of LoRA SFT (48 conversations) on LFM3-1.7B with `qat: gguf_q4_0`, then the merged model exported to GGUF Q4_0 and loaded;
//! - vlm: LFM3-VL-2B, one epoch of LoRA SFT on 24 drawn images, only when its weights and all the Python files it needs
//!   are in the Hugging Face cache and authorized in the runner's manifest (else skipped, loudly).
//!
//! Every run is isolated (`train_runner::sandbox`), also embedding, ColBERT and KTO, which run without Ray (`launcher.py`).
//! The helper must be built: `cargo build -p train-runner`.
//!
//! Every dataset goes through the store: candidates, scrub, a person's approval, export.
//! Run: `KALANGO_TRAIN_GPU=1 cargo test -p train-export --test p4_gpu -- --ignored --nocapture`
//! (`KALANGO_TRAIN_P4=embedding,colbert,kto,grpo,qat,vlm` picks parts, `vlm` only when named; `KALANGO_TRAIN_P4_EPOCAS` = epochs of the
//! retrieval parts, default 3; `KALANGO_TRAIN_P4_DIR` = run folder, default
//! `/dev/shm/kalango-ciclo/p4`). The models may sit in different Hugging Face caches (the retrieval ones in one, LFM3
//! in another): each part looks in `HF_HUB_CACHE` as given, then in `KALANGO_TRAIN_HF_CACHES` (folders separated by
//! `:`), then in `~/.cache/huggingface/hub`, and the trainer of that part reads the cache that has its model. So the
//! whole test runs in one go, e.g. `KALANGO_TRAIN_HF_CACHES=/dev/shm/kalango-ciclo/hf`.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use train_core::model::DatasetKind;
use train_curate::convert::Format;
use train_export::gguf;
use train_export::serve::LlamaServer;
use train_runner::consent::ConsentedJob;
use train_runner::env::Tool;
use train_runner::job::{JobSpec, Kind, Lora, Qat, Reward};
use train_runner::{code, gpu, run};
use train_store::Store;

mod comum;
use comum::*;

fn spec(name: &str, kind: Kind, base: &str, train: &Path) -> JobSpec {
    JobSpec {
        name: name.into(),
        kind,
        base_model: base.into(),
        train_path: train.to_path_buf(),
        val_path: None,
        epochs: 1.0,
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
    }
}

/// The Hugging Face caches to look in, in order, as the run started: `HF_HUB_CACHE`, `KALANGO_TRAIN_HF_CACHES`, the
/// default one.
fn caches() -> &'static [PathBuf] {
    static CACHES: OnceLock<Vec<PathBuf>> = OnceLock::new();
    CACHES.get_or_init(|| {
        let mut v: Vec<PathBuf> = std::env::var_os("HF_HUB_CACHE").map(PathBuf::from).into_iter().collect();
        if let Some(list) = std::env::var_os("KALANGO_TRAIN_HF_CACHES") {
            v.extend(std::env::split_paths(&list).filter(|p| !p.as_os_str().is_empty()));
        }
        let default = home().join(".cache/huggingface/hub");
        if !v.contains(&default) {
            v.push(default);
        }
        v
    })
}

fn has_model(cache: &Path, repo_id: &str) -> bool {
    cache.join(format!("models--{}", repo_id.replace('/', "--"))).join("snapshots").is_dir()
}

/// Points `HF_HUB_CACHE` (inherited by the training process started next) at the first cache that has `repo_id`.
fn use_cache_of(repo_id: &str) -> PathBuf {
    let c = caches().iter().find(|c| has_model(c, repo_id)).unwrap_or(&caches()[0]).clone();
    std::env::set_var("HF_HUB_CACHE", &c);
    c
}

fn hub() -> PathBuf {
    std::env::var_os("HF_HUB_CACHE").map(PathBuf::from).unwrap_or_else(|| home().join(".cache/huggingface/hub"))
}

fn license(repo_id: &str) -> String {
    let snaps = hub().join(format!("models--{}", repo_id.replace('/', "--"))).join("snapshots");
    std::fs::read_dir(&snaps)
        .ok()
        .and_then(|mut d| d.next())
        .and_then(|e| e.ok())
        .and_then(|e| std::fs::read_to_string(e.path().join("LICENSE")).ok())
        .map(|t| t.lines().take(3).collect::<Vec<_>>().join(" "))
        .unwrap_or_else(|| format!("{repo_id}: LFM Open License (texto não encontrado no cache)"))
}

fn train(tool: &Tool, mut s: JobSpec, max_batch: u32, work: &Path) -> (run::Outcome, Value) {
    let g = gpu::query().unwrap();
    let est = gpu::estimate(&s);
    let batch = gpu::fit_batch(g.free_mib(), 2048, est, max_batch).expect("a GPU livre não comporta nem lote 1");
    s.batch = batch;
    let cache = if Path::new(&s.base_model).is_dir() { use_cache_of("LiquidAI/LFM3-1.7B") } else { use_cache_of(&s.base_model) };
    let lic = license(if Path::new(&s.base_model).is_dir() { "LiquidAI/LFM3-1.7B" } else { &s.base_model });
    let job = ConsentedJob::new(s, person(), &lic).unwrap();
    let out = run::start(&job, tool, work).unwrap().wait().unwrap();
    let summary = json!({"lote": batch, "estimativa_mib": est.at(batch), "gpu_livre_mib": g.free_mib(), "ok": out.success, "cache_hf": cache,
        "parede_s": out.wall_s, "train_runtime_s": out.train_runtime_s, "train_loss": out.train_loss,
        "pico_vram_mib": out.peak_vram_mib, "pico_gpu_total_mib": out.peak_gpu_used_mib});
    (out, summary)
}

const VLM: &str = "LiquidAI/LFM3-VL-2B";

/// `n` invented conversations about a drawn square (no photo, nothing of anybody), with the images beside them as
/// 24-bit BMP. They do not go through the store: it has no item with an image yet.
fn synthetic_images(dir: &Path, n: usize) -> PathBuf {
    const SIDE: usize = 96;
    let colors = [("vermelho", [40u8, 40, 220]), ("verde", [60, 170, 40]), ("azul", [220, 90, 30]), ("amarelo", [40, 210, 240])];
    private_dir(dir);
    let mut out = String::new();
    for i in 0..n {
        let (name, bgr) = colors[i % colors.len()];
        let (x0, y0, size) = (8 + (i * 7) % 32, 8 + (i * 11) % 32, 24 + (i * 5) % 24);
        let mut bmp = b"BM".to_vec();
        let body = SIDE * SIDE * 3;
        for v in [54 + body as u32, 0, 54, 40, SIDE as u32, SIDE as u32, 1 | 24 << 16, 0, body as u32, 2835, 2835, 0, 0] {
            bmp.extend(v.to_le_bytes());
        }
        for y in 0..SIDE {
            for x in 0..SIDE {
                let inside = (x0..x0 + size).contains(&x) && (y0..y0 + size).contains(&y);
                bmp.extend(if inside { bgr } else { [245, 245, 245] });
            }
        }
        let img = dir.join(format!("{i}.bmp"));
        std::fs::write(&img, bmp).unwrap();
        let line = json!({"messages": [
            {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Qual é a cor do quadrado?"}]},
            {"role": "assistant", "content": [{"type": "text", "text": format!("O quadrado é {name}.")}]},
        ]});
        out.push_str(&format!("{line}\n"));
    }
    let f = dir.join("train.jsonl");
    std::fs::write(&f, out).unwrap();
    f
}

#[test]
fn the_synthetic_images_are_whole() {
    let d = tempfile::tempdir().unwrap();
    let f = synthetic_images(&d.path().join("i"), 5);
    let lines = read_jsonl(&f);
    assert_eq!(lines.len(), 5);
    for l in lines {
        let b = std::fs::read(l["messages"][0]["content"][0]["image"].as_str().unwrap()).unwrap();
        let size = u32::from_le_bytes(b[2..6].try_into().unwrap()) as usize;
        assert_eq!((&b[..2], b.len()), (&b"BM"[..], size));
    }
}

fn base64(bytes: &[u8]) -> String {
    const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let n = c.iter().fold(0u32, |n, b| n << 8 | u32::from(*b)) << (8 * (3 - c.len()));
        for i in 0..4 {
            out.push(if i <= c.len() { ABC[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    out
}

fn evals(log: &[Value], key_part: &str) -> Value {
    let pick: Vec<&Value> = log.iter().filter(|e| e.as_object().is_some_and(|o| o.keys().any(|k| k.contains(key_part)))).collect();
    let keep = |e: &Value| -> Value {
        Value::Object(e.as_object().unwrap().iter().filter(|(k, _)| k.contains("ndcg@10") || k.contains("accuracy@1") || k.contains("mrr@10") || k.contains("triplet") || *k == "epoch").map(|(k, v)| (k.clone(), v.clone())).collect())
    };
    json!({"antes": pick.first().map(|e| keep(e)), "depois": pick.last().map(|e| keep(e)), "avaliacoes": pick.len()})
}

fn curated(store: &mut Store, name: &str, kind: DatasetKind, format: Format, rows: Vec<(String, Option<String>, Value, &str)>, out: &Path) -> (PathBuf, Option<PathBuf>) {
    let ds = store.create_dataset(name, kind, None).unwrap();
    let v = store.latest_version(ds.id).unwrap().id;
    let items = rows.into_iter().enumerate().map(|(i, (inp, exp, meta, split))| item(&format!("{name}-{i}"), inp, exp, meta, split)).collect();
    curate_into(store, v, items);
    private_dir(out);
    let r = train_curate::export::export(store, v, format, out).unwrap();
    assert!(r.contaminated.is_empty(), "{r:?}");
    let val = out.join("validation.jsonl");
    (out.join("train.jsonl"), val.is_file().then_some(val))
}

#[test]
#[ignore = "GPU real: KALANGO_TRAIN_GPU=1 e --ignored"]
fn the_other_trainers_run_on_the_gpu() {
    comum::require_gpu();
    let parts = std::env::var("KALANGO_TRAIN_P4").unwrap_or_else(|_| "embedding,colbert,kto,grpo,qat".into());
    // the caches as given, before any part points HF_HUB_CACHE at its own
    eprintln!("caches do Hugging Face: {:?}", caches());
    let want = |p: &str| parts.split(',').any(|x| x.trim() == p);
    let root = comum::run_root("KALANGO_TRAIN_P4_DIR", "p4");
    let mut rep = Report { path: root.join("relatorio.json"), v: Default::default(), t0: Instant::now() };
    let tool = Tool::locate().expect("liquid-finetune no commit fixado com o ambiente");
    let store_dir = root.join("armazem");
    private_dir(&store_dir);
    let mut store = Store::open(&store_dir).unwrap();
    let data = root.join("dados");
    let mut failures = Vec::new();

    // ---- retrieval: the same data for both models --------------------------------------------------------------
    let rows = |file: &str, split: &'static str| -> Vec<(String, Option<String>, Value, &'static str)> {
        read_jsonl(&repo().join("testes/ciclo").join(file))
            .into_iter()
            .map(|r| (r["query"].as_str().unwrap().to_string(), Some(r["positive"].as_str().unwrap().to_string()), json!({"negative": r["negative"]}), split))
            .collect()
    };
    if want("embedding") || want("colbert") {
        let mut all = rows("recuperacao-treino.jsonl", "train");
        all.extend(rows("recuperacao-avaliacao.jsonl", "validation"));
        let (tr, val) = curated(&mut store, "p4-recuperacao", DatasetKind::Retrieval, Format::Retrieval, all, &data.join("recuperacao"));
        for (part, kind, base, key) in [
            ("embedding", Kind::Embedding, "LiquidAI/LFM2.5-Embedding-350M", "eval_retrieval_cosine"),
            ("colbert", Kind::Colbert, "LiquidAI/LFM2.5-ColBERT-350M", "eval_retrieval_"),
        ] {
            if !want(part) {
                continue;
            }
            let mut s = spec(&format!("p4_{part}"), kind, base, &tr);
            s.val_path = val.clone();
            s.lora = None;
            s.epochs = std::env::var("KALANGO_TRAIN_P4_EPOCAS").ok().and_then(|e| e.parse().ok()).unwrap_or(3.0);
            s.learning_rate = 5e-5;
            s.extra.insert("eval_on_start".into(), json!(true));
            let work = root.join(part);
            let (out, mut sum) = train(&tool, s, 16, &work);
            sum["metricas"] = evals(&out.log_history, key);
            rep.put(part, sum);
            if !out.success {
                failures.push(format!("{part}: veja {}", work.join("treino.log").display()));
            }
            comum::drop_outputs(&work);
        }
    }

    // ---- KTO --------------------------------------------------------------------------------------------------------
    if want("kto") {
        let rows: Vec<_> = read_jsonl(&repo().join("testes/ciclo/recuperacao-treino.jsonl"))
            .into_iter()
            .take(8)
            .flat_map(|r| {
                let prompt = json!([{"role": "user", "content": r["query"]}]).to_string();
                [("positive", true), ("negative", false)].map(|(k, good)| {
                    (prompt.clone(), Some(json!({"role": "assistant", "content": r[k]}).to_string()), json!({"label": good}), "train")
                })
            })
            .collect();
        let (tr, _) = curated(&mut store, "p4-kto", DatasetKind::Kto, Format::Kto, rows, &data.join("kto"));
        let mut s = spec("p4_kto", Kind::Kto, "LiquidAI/LFM3-1.7B", &tr);
        s.learning_rate = 2e-5;
        s.max_length = 512;
        let work = root.join("kto");
        let (out, sum) = train(&tool, s, 4, &work);
        rep.put("kto", sum);
        if !out.success {
            failures.push(format!("kto: veja {}", work.join("treino.log").display()));
        }
        comum::drop_outputs(&work);
    }

    // ---- GRPO with the tool-use reward ----------------------------------------------------------------------------
    if want("grpo") {
        let rows: Vec<_> = read_jsonl(&repo().join("testes/ciclo/grpo.jsonl"))
            .into_iter()
            .map(|r| (json!({"messages": r["prompt"], "tools": r["tools"]}).to_string(), None, json!({"reward_columns": {"kind": r["kind"]}}), "train"))
            .collect();
        let (tr, _) = curated(&mut store, "p4-grpo", DatasetKind::Grpo, Format::Grpo, rows, &data.join("grpo"));
        let first = read_jsonl(&tr).remove(0);
        assert!(first["prompt"][0]["content"].as_str().unwrap().contains("<tools>\n{"), "o prompt do GRPO perdeu as ferramentas");
        let mut s = spec("p4_grpo", Kind::Grpo, "LiquidAI/LFM3-1.7B", &tr);
        s.learning_rate = 5e-6;
        s.rewards = vec![Reward { file: repo().join("testes/ciclo/recompensa_ferramentas.py"), function: "reward".into(), weight: 1.0 }];
        for (k, v) in [("max_steps", json!(12)), ("num_generations", json!(4)), ("max_completion_length", json!(160)), ("log_completions", json!(false))] {
            s.extra.insert(k.into(), v);
        }
        let work = root.join("grpo");
        let (out, mut sum) = train(&tool, s, 4, &work);
        let rewards: Vec<&Value> = out.log_history.iter().filter_map(|e| e.get("reward")).collect();
        sum["recompensa"] = json!({"primeiro": rewards.first(), "ultimo": rewards.last(), "passos": rewards.len(), "todas": rewards});
        rep.put("grpo", sum);
        if !out.success {
            failures.push(format!("grpo: veja {}", work.join("treino.log").display()));
        }
        comum::drop_outputs(&work);
    }

    // ---- QAT (gguf_q4_0) SFT, export to Q4_0, load ----------------------------------------------------------------
    if want("qat") {
        let rows: Vec<_> = read_jsonl(&repo().join("testes/ciclo/conversas.jsonl"))
            .into_iter()
            .take(48)
            .map(|r| {
                let mut msgs = r["messages"].as_array().unwrap().clone();
                let last = msgs.pop().unwrap();
                (json!({"messages": msgs, "tools": r["tools"]}).to_string(), Some(last.to_string()), json!({"kind": "sft"}), "train")
            })
            .collect();
        let (tr, _) = curated(&mut store, "p4-qat", DatasetKind::Sft, Format::Sft, rows, &data.join("qat"));
        let mut s = spec("p4_qat", Kind::Sft, "LiquidAI/LFM3-1.7B", &tr);
        s.qat = Some(Qat::GgufQ4_0);
        let work = root.join("qat");
        let (out, mut sum) = train(&tool, s, 4, &work);
        if out.success {
            let merged = out.merged.clone().expect("o SFT com LoRA salva o modelo fundido");
            let q = Qat::GgufQ4_0.gguf_quant().unwrap();
            match gguf::export(&tool, &merged, &[q], &root.join("qat-gguf"), None) {
                Ok(ex) => {
                    let f = &ex.files[0];
                    let srv = LlamaServer::start(&f.path, &root.join("qat.sock"), &root.join("llama-qat.log"), Duration::from_secs(600));
                    sum["gguf"] = json!({"quant": f.quant, "bytes": f.bytes, "sha256": f.sha256, "exportar_s": ex.wall_s,
                        "carregou": srv.as_ref().map(|s| s.ready_s).map_err(|e| e.clone())});
                    if srv.is_err() {
                        failures.push("qat: o GGUF não carregou".into());
                    }
                    drop(srv);
                    let _ = std::fs::remove_file(&f.path);
                }
                Err(e) => {
                    sum["gguf"] = json!({"erro": e.to_string()});
                    failures.push(format!("qat: exportação falhou: {e}"));
                }
            }
        } else {
            failures.push(format!("qat: veja {}", work.join("treino.log").display()));
        }
        rep.put("qat", sum);
        comum::drop_outputs(&work);
    }

    // ---- VLM: only with the weights already in the cache ---------------------------------------------------------
    if want("vlm") {
        let have = caches().iter().any(|c| has_model(c, VLM));
        if !have {
            eprintln!("PULADO (VLM): os pesos LiquidAI/LFM3-VL-2B não estão no cache do Hugging Face; NÃO conta como rodado.");
            rep.put("vlm", json!({"pulado": "pesos LFM3-VL-2B fora do cache"}));
        } else {
            use_cache_of(VLM);
            // the trainer's Transformers has no native class for this model: loading it runs Python files of the model's
            // repository, and only the person decides that. The runner's manifest has the whole set (the files import
            // each other, and the processor asks for more): all must be in the cache and authorized
            let missing = code::pending(&hub(), VLM);
            if !missing.is_empty() {
                eprintln!("PULADO (VLM): {VLM} só carrega com o código Python do repositório dele; fora do cache ou ainda não autorizados: {}. NÃO conta como rodado.", missing.join(", "));
                rep.put("vlm", json!({"pulado": "código Python do repositório do modelo fora do cache ou não autorizado", "arquivos": missing}));
            } else {
                let tr = synthetic_images(&data.join("vlm"), 24);
                let mut s = spec("p4_vlm", Kind::VlmSft, VLM, &tr);
                s.learning_rate = 5e-5;
                let work = root.join("vlm");
                let (out, mut sum) = train(&tool, s, 4, &work);
                if let (true, Some(merged)) = (out.success, &out.merged) {
                    let made = gguf::export(&tool, merged, &["Q4_K_M"], &work.join("gguf"), None).unwrap();
                    // never two whole models on the disk
                    run::remove_model(&work, merged).unwrap();
                    let is_eyes = |f: &&gguf::GgufFile| f.path.file_name().unwrap().to_string_lossy().starts_with("mmproj");
                    let eyes = &made.files.iter().find(is_eyes).expect("o arquivo que lê as imagens").path;
                    let model = &made.files.iter().find(|f| f.quant == "Q4_K_M" && !is_eyes(f)).expect("o modelo quantizado").path;
                    let asked = &read_jsonl(&tr)[0]["messages"];
                    let image = std::fs::read(asked[0]["content"][0]["image"].as_str().unwrap()).unwrap();
                    let messages = [json!({"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": format!("data:image/bmp;base64,{}", base64(&image))}},
                        asked[0]["content"][1],
                    ]})];
                    let srv = LlamaServer::seeing(model, Some(eyes), &work.join("s.sock"), &work.join("servidor.log"), Duration::from_secs(300)).unwrap();
                    let answer = train_eval::local::chat(&srv.endpoint(), &messages, &[]).unwrap();
                    drop(srv);
                    sum["gguf"] = json!(made.files);
                    sum["esperado"] = asked[1]["content"][0]["text"].clone();
                    sum["resposta"] = json!(format!("{answer:?}"));
                    if !sum["resposta"].as_str().unwrap().contains(sum["esperado"].as_str().unwrap().trim_end_matches('.')) {
                        failures.push(format!("vlm: respondeu {}, e não {}", sum["resposta"], sum["esperado"]));
                    }
                    let _ = std::fs::remove_dir_all(work.join("gguf"));
                } else {
                    failures.push(format!("vlm: {:?}; veja {}", out, work.join("treino.log").display()));
                }
                rep.put("vlm", sum);
                comum::drop_outputs(&work);
            }
        }
    }

    assert!(failures.is_empty(), "{failures:#?}");
}
