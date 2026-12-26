//! `kalango-train curadoria …` and `kalango-train avaliar …`: the P2 curation flow and the hard evaluation from the
//! command line. Approving is interactive only (a terminal and a typed confirmation): a script or an agent cannot.

use clap::Subcommand;
use serde_json::Value;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use train_core::privacy::{PersonApproval, TaintDecision};
use train_core::time::now_ns;
use train_core::DatasetKind;
use train_curate::convert::Format;
use train_curate::pipeline::{curate, Options};
use train_curate::{queue, split, PiiScrubber};
use train_store::config::Config;
use train_store::Store;

#[derive(Subcommand)]
pub enum CurateCmd {
    /// Gera candidatos dos rastros, limpa os dados pessoais e põe na fila (nada é aprovado aqui)
    Rodar {
        /// Conjunto SFT que recebe os candidatos (criado se não existir)
        #[arg(long, default_value = "uso-proprio")]
        conjunto: String,
        /// Conjunto KTO para aprovações e negações (opcional)
        #[arg(long)]
        kto: Option<String>,
        /// Definições das ferramentas (JSON, lista no formato OpenAI)
        #[arg(long)]
        catalogo: Option<PathBuf>,
        /// No máximo tantos rastros (0 = todos)
        #[arg(long, default_value_t = 0)]
        max: usize,
    },
    /// Lista o que espera revisão (melhores primeiro)
    Fila {
        #[arg(long, default_value = "uso-proprio")]
        conjunto: String,
        #[arg(long)]
        json: bool,
    },
    /// Aprova um item (só num terminal, com confirmação digitada)
    Aprovar {
        id: String,
        /// O item tem conteúdo de fora e você leu o aviso de risco
        #[arg(long)]
        incluir_externo: bool,
    },
    /// Rejeita um item
    Rejeitar {
        id: String,
        #[arg(long)]
        motivo: String,
    },
    /// Divide em treino, validação e avaliação pela sessão
    Dividir {
        #[arg(long, default_value = "uso-proprio")]
        conjunto: String,
        #[arg(long, default_value_t = 0.1)]
        validacao: f64,
        #[arg(long, default_value_t = 0.1)]
        avaliacao: f64,
    },
    /// Congela (sela) a avaliação: os itens aprovados da divisão de avaliação viram uma versão imutável
    Congelar {
        #[arg(long, default_value = "uso-proprio")]
        conjunto: String,
        #[arg(long, default_value = "avaliacao-uso-proprio")]
        nome: String,
    },
    /// Escreve train.jsonl e validation.jsonl no formato do liquid-finetune (só aprovados, sem contaminação)
    Exportar {
        #[arg(long, default_value = "uso-proprio")]
        conjunto: String,
        /// sft, dpo, kto, retrieval ou grpo
        #[arg(long, default_value = "sft")]
        formato: String,
        #[arg(long)]
        pasta: PathBuf,
    },
}

pub(crate) fn open(dir: &Path) -> Result<Store, String> {
    let mut o = Config::load(dir).store_options();
    o.read_only = false;
    Store::open_with(dir, o).map_err(|e| e.to_string())
}

pub(crate) fn version_of(s: &mut Store, name: &str, kind: DatasetKind, create: bool) -> Result<i64, String> {
    let ds = match s.dataset_by_name(name).map_err(|e| e.to_string())? {
        Some(d) => d,
        None if create => s.create_dataset(name, kind, None).map_err(|e| e.to_string())?,
        None => return Err(format!("não existe o conjunto {name:?}")),
    };
    Ok(s.latest_version(ds.id).map_err(|e| e.to_string())?.id)
}

fn person_confirms(what: &str) -> Result<PersonApproval, String> {
    crate::person::require_person_at_terminal()?;
    print!("{what}\nDigite \"aprovo\" para confirmar: ");
    std::io::stdout().flush().ok();
    let mut line = String::new();
    std::io::stdin().lock().read_line(&mut line).map_err(|e| e.to_string())?;
    if line.trim() != "aprovo" {
        return Err("não aprovado".into());
    }
    // and her password: a program that opened a terminal window does not know it
    let who = crate::person::require_person_with_password()?;
    PersonApproval::from_interactive_cli(&who, now_ns()).map_err(|e| e.to_string())
}

pub fn run(dir: &Path, cmd: CurateCmd) -> Result<(), String> {
    let mut s = open(dir)?;
    match cmd {
        CurateCmd::Rodar { conjunto, kto, catalogo, max } => {
            let catalog: Vec<Value> = match catalogo {
                Some(p) => serde_json::from_slice(&std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?)
                    .map_err(|e| format!("{}: {e}", p.display()))?,
                None => Vec::new(),
            };
            let v = version_of(&mut s, &conjunto, DatasetKind::Sft, true)?;
            let kv = match kto {
                Some(k) => Some(version_of(&mut s, &k, DatasetKind::Kto, true)?),
                None => None,
            };
            let opts = Options { rules: Config::load(dir).collection, catalog, max_traces: max, ..Default::default() };
            let scrubber = PiiScrubber::new().with_system_identity();
            let r = curate(&mut s, v, kv, &scrubber, &opts).map_err(|e| e.to_string())?;
            println!("{}", serde_json::to_string_pretty(&r).map_err(|e| e.to_string())?);
        }
        CurateCmd::Fila { conjunto, json } => {
            let v = version_of(&mut s, &conjunto, DatasetKind::Sft, false)?;
            let list = queue::pending(&s, v).map_err(|e| e.to_string())?;
            if json {
                let out: Vec<Value> = list
                    .iter()
                    .map(|e| serde_json::json!({"id": e.record.id, "quality": e.quality, "tainted": e.tainted, "reasons": e.quality_reasons, "input": e.record.input, "expected_output": e.record.expected_output}))
                    .collect();
                println!("{}", serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?);
            } else {
                for e in &list {
                    println!("{}  {:.2}{}  {}", e.record.id, e.quality, if e.tainted { "  [conteúdo de fora]" } else { "" }, e.quality_reasons.join(", "));
                }
                println!("{} esperando revisão", list.len());
            }
        }
        CurateCmd::Aprovar { id, incluir_externo } => {
            // before anything is shown or read: a script never gets as far as the item
            crate::person::require_person_at_terminal()?;
            let (_, r) = s.item_record(&id).map_err(|e| e.to_string())?.ok_or_else(|| format!("item {id:?} não existe"))?;
            let tainted = !r.taint.is_empty() || r.provenance.is_external();
            let mut what = format!("Item {id}\nEntrada (limpa): {}\nSaída (limpa): {}", r.input, r.expected_output.unwrap_or_default());
            if tainted {
                what.push_str("\nATENÇÃO: conteúdo de fora (risco de instruções escondidas).");
            }
            let by = person_confirms(&what)?;
            let decision = if incluir_externo { TaintDecision::IncludeExplicitly } else { TaintDecision::Exclude };
            queue::approve(&mut s, &id, by, decision).map_err(|e| e.to_string())?;
            println!("aprovado: {id}");
        }
        CurateCmd::Rejeitar { id, motivo } => {
            queue::reject(&mut s, &id, &motivo).map_err(|e| e.to_string())?;
            println!("rejeitado: {id}");
        }
        CurateCmd::Dividir { conjunto, validacao, avaliacao } => {
            let v = version_of(&mut s, &conjunto, DatasetKind::Sft, false)?;
            let (t, va, e) = split::assign(&mut s, v, split::Fractions { validation: validacao, eval: avaliacao }).map_err(|e| e.to_string())?;
            println!("treino {t}, validação {va}, avaliação {e}");
        }
        CurateCmd::Congelar { conjunto, nome } => {
            let v = version_of(&mut s, &conjunto, DatasetKind::Sft, false)?;
            let f = split::freeze_eval(&mut s, v, &nome).map_err(|e| e.to_string())?;
            println!("{}", serde_json::to_string_pretty(&f).map_err(|e| e.to_string())?);
        }
        CurateCmd::Exportar { conjunto, formato, pasta } => {
            let fmt = Format::parse(&formato).ok_or_else(|| format!("formato desconhecido: {formato}"))?;
            let ds = s.dataset_by_name(&conjunto).map_err(|e| e.to_string())?.ok_or_else(|| format!("não existe o conjunto {conjunto:?}"))?;
            let v = s.latest_version(ds.id).map_err(|e| e.to_string())?.id;
            let r = train_curate::export::export(&s, v, fmt, &pasta).map_err(|e| e.to_string())?;
            println!("{}", serde_json::to_string_pretty(&r).map_err(|e| e.to_string())?);
        }
    }
    Ok(())
}

/// `kalango-train avaliar`: the hard suite against a model server; with `--juiz`, a frontier judge grades meaning
/// too (synthetic suite only) and the verdicts are stored with the model id.
pub fn evaluate(dir: Option<&Path>, suite_path: &Path, model: Option<&str>, judge: Option<&str>, json: bool) -> Result<(), String> {
    use train_eval::{frontier, gate, local::Endpoint, served::ServedModel, suite};
    // With the judge, everything comes from the pinned suite as loaded once: the local model answers exactly the
    // bytes that were hashed, and those same cases go to the judge (no second read of the file).
    let cloud = match judge {
        Some(_) => Some(frontier::load_cloud_suite(suite_path).map_err(|e| e.to_string())?),
        None => None,
    };
    let cases: Vec<suite::Case> = match &cloud {
        Some(c) => c.iter().map(|s| s.case().clone()).collect(),
        None => suite::load(suite_path)?,
    };
    // whose answers may go to the cloud: only the factory model, proven through the process behind the system's
    // socket (the one GGUF it maps, same device and inode, no adapter, bytes matching the pinned list). Never a model
    // named with --modelo, never TCP, never what the server says about itself: the system socket may serve a promoted
    // model trained on the person's traces, which could repeat them. With the judge, the system's server does not
    // answer at all: the identified factory file runs on a server started here (a child of this process, no adapter),
    // every case is answered by that child, and it is identified again before anything leaves.
    let gate_dir;
    let mut _own_server = None;
    let served = match (model, judge) {
        (Some(m), _) => ServedModel::chosen(Endpoint::parse(m)),
        (None, None) => ServedModel::system(Endpoint::system_model(), frontier::FACTORY_MODELS),
        (None, Some(_)) => {
            gate_dir = crate::cycle::gate_dir_in(&crate::cycle::runtime_base()).map_err(|e| format!("pasta do servidor: {e}"))?;
            let (m, srv) = train_export::serve::system_model_for_judging(gate_dir.path(), frontier::FACTORY_MODELS)?;
            _own_server = srv;
            m
        }
    };
    let model_id = train_eval::local::model_id(served.endpoint());
    let safe = match judge {
        Some(_) => {
            let id = match served.identified() {
                Some(f) => format!("{} (sha256 {})", f.path.display(), &f.sha256[..16]),
                None => model_id.clone().unwrap_or_else(|| model.unwrap_or("modelo do sistema").to_owned()),
            };
            let safe = served.cloud_safe(&id).map_err(|e| match served.note() {
                Some(why) => format!("{e} ({why})"),
                None => e.to_string(),
            })?;
            Some(safe)
        }
        None => None,
    };
    let model_id = model_id.ok_or("o servidor do modelo não respondeu /v1/models")?;
    // one greedy round; when identified, every answer comes from that process and it is identified again at the end
    let results = gate::run_rounds(&served, &model_id, &cases, 1, 0.0)?.results.into_iter().next().unwrap_or_default();
    let summary = suite::summarize(&model_id, &results);
    let mut verdicts = Vec::new();
    if let (Some(j), Some(cloud), Some(safe)) = (judge, &cloud, &safe) {
        let p = frontier::Provider::ALL.into_iter().find(|p| p.name() == j).ok_or_else(|| format!("juiz desconhecido: {j}"))?;
        let keys = frontier::Keys::load().map_err(|e| e.to_string())?;
        let client = keys.client(p).map_err(|e| e.to_string())?;
        let mut store = match dir {
            Some(d) => Some(open(d)?),
            None => None,
        };
        for (sc, r) in cloud.iter().zip(&results) {
            let v = client.judge(sc, safe, &r.answer).map_err(|e| e.to_string())?;
            if let Some(st) = store.as_mut() {
                st.record_verdict(&v.to_row(now_ns())).map_err(|e| e.to_string())?;
            }
            verdicts.push(serde_json::json!({"case": v.case_id, "pass": v.pass, "score": v.score, "model_id": v.model_id, "rationale": v.rationale}));
        }
    }
    if json {
        println!("{}", serde_json::json!({"summary": summary, "results": results, "verdicts": verdicts}));
    } else {
        for r in &results {
            println!("{:<16} {:<5} {}", r.id, if r.pass { "ok" } else { "FALHA" }, r.answer);
        }
        println!("{}", serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?);
        for v in &verdicts {
            println!("{v}");
        }
    }
    Ok(())
}
