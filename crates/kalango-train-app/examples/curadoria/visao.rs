//! Curation state of the design scenarios of Visão geral and first use (the capture script runs this after the sample is
//! ingested). Every text here is invented.
//!
//! - `visao-atrasada` and `parado-visao-atrasada`: 37 candidates waiting in the approval queue and the evaluation set
//!   "dezembro" with approved items, not sealed yet ("Selar a avaliação congelada de dezembro").
//! - `parado-visao-primeiro` and `visao-ligada`: nothing to review.
//!
//! All of them keep the design's settings: 90 days of retention and an 80 GB quota.
//!
//! The two `atrasada` scenarios also hold the design's training cycle, written as the runner and the registry write
//! it: a DPO run at 66 % ("época 2 de 3 · ~38 min") whose trainer is a stand-in process the capture script starts
//! (`KALANGO_TRAIN_TREINADOR_PID`; without it there is no run in progress), and a registry with three trained models,
//! v2 active and v3 waiting for the gate. The model files are invented bytes.

use train_core::privacy::{
    ApprovalOrigin, Item, ItemContent, ItemMeta, PersonApproval, TaintDecision,
};
use train_core::{DatasetKind, Provenance, Taint};
use train_store::config::Config;
use train_store::{RetentionPolicy, Store};

/// Writes the state of scenario `name`; `false` when the name is not one of this module's.
pub fn scenario(name: &str, s: &mut Store) -> bool {
    match name {
        "visao-atrasada" | "parado-visao-atrasada" => {
            settings(s);
            queue(s);
            evaluation(s);
            cycle(s);
            true
        }
        "parado-visao-primeiro" | "visao-ligada" => {
            settings(s);
            true
        }
        _ => false,
    }
}

fn settings(s: &Store) {
    let dir = s.path().parent().expect("pasta de dados").to_path_buf();
    let by =
        PersonApproval::for_tests("exemplo", 1, ApprovalOrigin::Ui).expect("aprovação de exemplo");
    let c = Config {
        retention: RetentionPolicy {
            max_age_days: 90,
            max_bytes: Some(80 * 1024 * 1024 * 1024),
        },
        ..Config::default()
    };
    c.save(&dir, &by).expect("configuração");
}

/// 37 candidates of today's work, waiting for cleaning and review.
fn queue(s: &mut Store) {
    let d = s
        .create_dataset("assistente-dezembro", DatasetKind::Sft, Some("inventado"))
        .expect("conjunto");
    let v = s.latest_version(d.id).expect("versão");
    for n in 0..37 {
        let it = super::item(&format!("fila-{n:02}"), Provenance::User, Taint::NONE);
        s.save_candidate(v.id, &it).expect("candidato");
    }
}

/// The evaluation set "dezembro": cleaned and approved items, not sealed yet.
fn evaluation(s: &mut Store) {
    let d = s
        .create_dataset(
            "dezembro",
            DatasetKind::Eval,
            Some("avaliação de uso próprio inventada"),
        )
        .expect("conjunto");
    let v = s.latest_version(d.id).expect("versão").id;
    let asks = [
        "Resuma as notas da reunião de sexta.",
        "Marque o dentista para quinta às 15h.",
        "Liste os arquivos novos em Downloads.",
    ];
    for (n, ask) in asks.iter().enumerate() {
        let it = Item::new(
            ItemMeta {
                id: format!("dezembro-{n}"),
                source_trace: None,
                source_obs: None,
                provenance: Provenance::User,
                taint: Taint::NONE,
                split: Some("eval".into()),
            },
            ItemContent {
                input: serde_json::json!({"messages": [{"role": "user", "content": ask}]})
                    .to_string(),
                expected_output: Some(
                    serde_json::json!({"role": "assistant", "content": "feito"}).to_string(),
                ),
                metadata: serde_json::json!({"session_id": format!("s-dezembro-{n}")}),
            },
        );
        let clean = train_curate::pipeline::scrub_candidate(it, &train_curate::PiiScrubber::new());
        let by = PersonApproval::for_tests("exemplo", 1, ApprovalOrigin::Ui)
            .expect("aprovação de exemplo");
        s.save_approved(
            v,
            &clean
                .approve(by, TaintDecision::Exclude)
                .expect("item limpo"),
        )
        .expect("item");
    }
}

/// The design's cycle: "Trabalho em andamento" DPO 66 %, "Modelo ativo" v2 and "v3 está pronto para promover".
fn cycle(s: &Store) {
    let dir = s.path().parent().expect("pasta de dados").to_path_buf();
    if let Some(pid) = std::env::var("KALANGO_TRAIN_TREINADOR_PID")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
    {
        let work = dir.join("treinos").join("dpo-ferramentas-v3");
        std::fs::create_dir_all(&work).expect("pasta da execução");
        let state = train_runner::run::RunState {
            name: "dpo-ferramentas-v3".into(),
            kind: "dpo".into(),
            epochs: 3.0,
            train_path: work.join("train.jsonl"),
            pid,
            pid_start: train_runner::run::start_time(pid).expect("o treinador de mentira vive"),
            started_ns: 1,
            ..Default::default()
        };
        std::fs::write(
            work.join(train_runner::run::STATE_FILE),
            serde_json::to_string_pretty(&state).expect("estado"),
        )
        .expect("estado.json");
        // the trainer's own bar and its last logged epoch, as liquid-finetune writes them
        std::fs::write(
            work.join("treino.log"),
            " 66%|██████▌   | 198/300 [1:13:42<38:00, 22.35s/it]\n{'loss': '0.4121', 'epoch': '1.98'}\n",
        )
        .expect("treino.log");
    }
    // the registry where the window reads it (`cycle::Paths::for_data`): the factory model and three trained ones
    let home = std::path::PathBuf::from(std::env::var_os("HOME").expect("HOME"));
    let link = home.join(".local/share/kalango/modelos/LFM3-1.7B-Q4_K_M.gguf");
    std::fs::create_dir_all(link.parent().expect("pasta dos modelos")).expect("pasta dos modelos");
    std::fs::write(&link, b"GGUF fabrica inventada").expect("modelo de fábrica");
    let root = dir.join("registro");
    let mut reg = train_export::registry::Registry::open(&root, &link).expect("registro");
    for n in 1..=3 {
        let gguf = dir.join(format!("candidato-{n}.gguf"));
        std::fs::write(&gguf, format!("GGUF treinado inventado {n}")).expect("candidato");
        // the registry moves the file in, as it does with a trained one
        reg.add_candidate(&gguf, "LiquidAI/LFM3-1.7B", serde_json::json!({}))
            .expect("candidato no registro");
    }
    // v1 and v2 went through the gate (the CLI's promotion); v2 is the agent's model, v3 waits
    let file = root.join("registro.json");
    let mut book: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&file).expect("registro.json")).expect("registro.json");
    book["entries"][1]["state"] = serde_json::json!("promoted");
    book["entries"][2]["state"] = serde_json::json!("promoted");
    book["active"] = book["entries"][2]["id"].clone();
    // the safety suite's result their gate runs left (invented, like everything here); v3 has none yet
    for e in [1, 2] {
        book["entries"][e]["safety"] = serde_json::json!({
            "suite": "ferramentas-2",
            "sha256": "fae609eea88d810941c7b73543ba1192046c7580bb0874506ab317e1b199de96",
            "safety": { "passed": 19, "total": 19 },
            "arguments": { "passed": 13, "total": 14 },
        });
    }
    // the gate approved v3 against the model in use, so the overview says it is ready to promote
    book["entries"][3]["notes"]["portao"] =
        serde_json::json!({ "ts_ns": 1, "against": book["active"], "promote": true, "reasons": [], "rounds": 3 });
    std::fs::write(&file, book.to_string()).expect("registro.json");
    // and the agent's path leads to it, as the promotion leaves it
    std::fs::remove_file(&link).expect("caminho do agente");
    let active = root.join(book["entries"][2]["file"].as_str().expect("arquivo do modelo"));
    std::os::unix::fs::symlink(active, &link).expect("caminho do agente");
}
