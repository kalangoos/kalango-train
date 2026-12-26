//! `kalango-train treinar` and `kalango-train modelos`: the training run with the person's consent, and the
//! registry (gate, promotion with a smoke test, rollback, factory model). Consent and promotion are asked in a
//! terminal, typed by a person; a script or an agent cannot answer them.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use clap::Subcommand;
use serde_json::json;
use train_core::privacy::PersonApproval;
use train_core::time::now_ns;
use train_eval::gate;
use train_export::frozen::FrozenSet;
use train_export::promotion;
pub(crate) use train_export::promotion::{gate_dir_in, runtime_base};
use train_export::registry::{Registry, TrainedFile};
use train_export::serve::LlamaServer;
use train_export::sizes;
use train_runner::checkpoint::{self, Found};
use train_runner::consent::ConsentedJob;
use train_runner::lengths::{self, Lengths};
use train_runner::env::Tool;
use train_runner::job::{JobSpec, compose, to_yaml, validate};
use train_runner::{gpu, isolated, run};

fn home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default()
}

fn typed(question: &str, word: &str) -> Result<PersonApproval, String> {
    // a person at a real terminal (never a script, an agent or a terminal faked by `script`): see `person`
    crate::person::require_person_at_terminal()?;
    print!("{question}\nDigite \"{word}\" para confirmar: ");
    std::io::stdout().flush().ok();
    let mut line = String::new();
    std::io::stdin().lock().read_line(&mut line).map_err(|e| e.to_string())?;
    if line.trim() != word {
        return Err("não confirmado".into());
    }
    // and her login password (a program that opened a terminal window does not know it)
    let who = crate::person::require_person_with_password()?;
    PersonApproval::from_interactive_cli(&who, now_ns()).map_err(|e| e.to_string())
}

/// The first lines of the licence of the very revision that trains.
fn license_of(base: &str) -> String {
    use train_runner::code::{hub_cache, snapshot};
    snapshot(&hub_cache(), base)
        .and_then(|(_, dir)| train_runner::files::text(&dir.join("LICENSE"), train_runner::files::SMALL).ok())
        .map(|t| t.lines().take(3).collect::<Vec<_>>().join(" "))
        .unwrap_or_default()
}

/// A job from its JSON file (the `JobSpec` of `train-runner`).
pub fn job_from_file(job_file: &Path) -> Result<JobSpec, String> {
    let text = std::fs::read_to_string(job_file).map_err(|e| format!("{}: {e}", job_file.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", job_file.display()))
}

/// The plain job of the first cycle: SFT with LoRA (rank 8) on LFM3-1.7B over an exported `train.jsonl`.
pub fn default_sft(train: &Path, epochs: f64, max_length: u32) -> JobSpec {
    JobSpec {
        name: "sft_lfm3".into(),
        kind: train_runner::job::Kind::Sft,
        base_model: "LiquidAI/LFM3-1.7B".into(),
        train_path: train.to_path_buf(),
        val_path: train.parent().map(|d| d.join("validation.jsonl")).filter(|v| v.is_file()),
        epochs,
        batch: 8,
        grad_accum: 1,
        learning_rate: 2e-4,
        max_length,
        lora: Some(train_runner::job::Lora::lfm3()),
        beta: None,
        seed: 42,
        qat: None,
        extra: Default::default(),
        rewards: Vec::new(),
        checkpoint: None,
    }
}

/// `treinar --retomar`: the run `named`, a folder or a name among the app's, goes on from its newest checkpoint in a new
/// folder beside it.
pub fn resume(data_dir: &Path, named: &Path, work: Option<PathBuf>, reserve_mib: u64, gguf: bool) -> Result<(), String> {
    let app_runs = data_dir.join(RUNS);
    let run = if named.components().count() == 1 && !named.is_dir() { app_runs.join(named) } else { named.to_path_buf() };
    let run = run.canonicalize().map_err(|e| format!("{}: {e}", run.display()))?;
    let (Some(runs), Some(name)) = (run.parent(), run.file_name().and_then(|n| n.to_str())) else {
        return Err(format!("{} não é a pasta de uma execução", run.display()));
    };
    let (spec, found) = checkpoint::resume(runs, name).map_err(|e| e.to_string())?;
    let work = work.unwrap_or_else(|| run::new_run_dir(runs, "retomada", Some(name.trim_start_matches("retomada-"))));
    train_job(data_dir, spec, Some(found), &work, reserve_mib, gguf)
}

/// The app's folder of runs, in its data folder.
const RUNS: &str = "treinos";

/// `treinar`: validates, shows what will run, asks consent, sizes the batch to the free GPU, runs, and (unless told
/// not to) exports the trained model to GGUF in `<pasta>/gguf`.
pub fn train(data_dir: &Path, mut spec: JobSpec, work: &Path, reserve_mib: u64, gguf: bool) -> Result<(), String> {
    // its run is a neighbour of this one
    let runs = std::path::absolute(work).map_err(|e| e.to_string())?;
    let runs = runs.parent().unwrap_or(&runs).to_path_buf();
    let found = spec.checkpoint.is_some().then(|| checkpoint::prepare(&runs, &mut spec)).transpose().map_err(|e| e.to_string())?;
    train_job(data_dir, spec, found, work, reserve_mib, gguf)
}

fn train_job(data_dir: &Path, mut spec: JobSpec, found: Option<Found>, work: &Path, reserve_mib: u64, gguf: bool) -> Result<(), String> {
    // what a killed `treinar` left, here or in the window's folder
    run::sweep_all(data_dir).map_err(|e| format!("treinos-fora.json: {e}"))?;
    validate(&spec).map_err(|e| e.to_string())?;
    // before the person is asked: the run starts only in a folder of its own
    train_runner::own::free(work).map_err(|e| e.to_string())?;
    let tool = Tool::locate().map_err(|e| e.to_string())?;
    let g = gpu::query()?;
    // a run that goes on had its conversations counted when it began
    if found.is_none() && lengths::counted(spec.kind) {
        let runs = data_dir.join(RUNS);
        train_runner::output::Output::make(&runs).map_err(|e| format!("{}: {e}", runs.display()))?;
        // what an app that was killed left there
        isolated::tidy(&runs).iter().for_each(|said| eprintln!("{said}"));
        let counted = lengths::measure(&spec, &tool, &runs).map_err(|e| e.to_string())?;
        fits(&counted, &spec, g.free_mib(), reserve_mib)?;
    }
    let est = gpu::estimate(&spec);
    let batch = gpu::fit_batch(g.free_mib(), reserve_mib, est, spec.batch)
        .ok_or_else(|| format!("a GPU tem {} MiB livres; o trabalho precisa de ~{} MiB com lote 1 (mais {reserve_mib} de reserva)", g.free_mib(), est.at(1)))?;
    has_room(&spec, work, gguf)?;
    let license = license_of(if std::path::Path::new(&spec.base_model).is_dir() { "LiquidAI/LFM3-1.7B" } else { &spec.base_model });
    if let Some(f) = &found {
        // a resumed run keeps the batch it had, or does not start
        if batch < spec.batch {
            return Err(format!("a GPU tem {} MiB livres e só leva lote {batch}. {}", g.free_mib(), f.describe()));
        }
        println!("{}", f.describe());
    }
    // what she reads and agrees to is what runs, the batch included
    let asked = std::mem::replace(&mut spec.batch, batch);
    println!("{}", to_yaml(&compose(&spec)));
    println!("Lote {batch} (pedido {asked}), ~{} MiB de GPU; livres agora: {} MiB.", est.at(batch), g.free_mib());
    println!("Licença do modelo base: {}", if license.is_empty() { "(não encontrada no cache)" } else { &license });
    let who = typed("Treinar com estes dados, este modelo e esta licença?", "aceito")?;
    let license = if license.is_empty() { "licença do modelo base (texto não encontrado)" } else { &license };
    let job = match found {
        None => ConsentedJob::new(spec, who, license),
        Some(found) => ConsentedJob::resuming(spec, who, license, found),
    }
    .map_err(|e| e.to_string())?;
    train_store::paths::ensure_private_dir(data_dir).map_err(|e| e.to_string())?;
    // written down first: killed, the next one finds the copy of the data and takes it away
    let _noted = run::elsewhere(data_dir).note(work).map_err(|e| format!("treinos-fora.json: {e}"))?;
    run_consented(&job, &tool, work, gguf).map(|_| ())
}

/// Tells what `max_length` does to the conversations, and refuses before the consent what the trainer would refuse.
fn fits(counted: &Lengths, spec: &JobSpec, free_mib: u64, reserve_mib: u64) -> Result<(), String> {
    let fit = counted.at(spec.max_length);
    if fit.lost + fit.cut == 0 {
        return Ok(());
    }
    let mut text = format!("Com {} tokens, de {} conversas: {} perdem toda a resposta e {} perdem o fim dela.", spec.max_length, fit.total, fit.lost, fit.cut);
    if let Some(n) = counted.offer(spec, free_mib, reserve_mib) {
        let better = counted.at(n);
        text += &format!(" Com {n} tokens: {} e {}.", better.lost, better.cut);
    }
    if fit.too_many {
        return Err(format!("{text} São conversas demais sem resposta para treinar."));
    }
    println!("{text} As que perdem toda a resposta ficam de fora.");
    Ok(())
}

/// Refuses, before the consent, a training whose merged model and GGUF do not fit on the disk of `work`.
fn has_room(spec: &JobSpec, work: &Path, gguf: bool) -> Result<(), String> {
    let base = Path::new(&spec.base_model);
    let folder = if base.is_dir() { Some(base.to_path_buf()) } else { train_runner::code::snapshot(&train_runner::code::hub_cache(), &spec.base_model).map(|s| s.1) };
    let Some(weights) = folder.and_then(|f| sizes::weights_in(&f)) else {
        println!("Não sei o tamanho do modelo base: confira o espaço em disco.");
        return Ok(());
    };
    let free = sizes::disk_free(work).ok_or_else(|| format!("não consegui ver o espaço livre no disco de {}", work.display()))?;
    let need = sizes::training_need(weights, gguf.then_some("Q4_K_M"), spec.qat.is_some(), spec.lora.is_some(), spec.epochs);
    let gb = |n: u64| format!("{:.1} GB", n as f64 / 1e9).replace('.', ",");
    if need > free {
        return Err(format!("o disco de {} tem {} livres; o treino precisa de ~{} (modelo fundido, GGUF e o que se guarda de cada época)", work.display(), gb(free), gb(need)));
    }
    println!("Disco: ~{} no pico; livres agora: {}.", gb(need), gb(free));
    Ok(())
}

/// The run itself, once the person consented: trains, prints the outcome and exports the GGUF (path returned).
fn run_consented(job: &ConsentedJob, tool: &Tool, work: &Path, gguf: bool) -> Result<Option<PathBuf>, String> {
    isolated::end_leftovers()?;
    let r = run::start(job, tool, work).map_err(|e| e.to_string())?;
    eprintln!("treinando (pid {}); log: {}", r.pid(), r.log.display());
    let out = r.wait().map_err(|e| e.to_string())?;
    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
    if !out.success {
        return Err(out.problem.unwrap_or_else(|| format!("o treino falhou; veja {}", work.join("treino.log").display())));
    }
    if gguf { export_gguf(work, "Q4_K_M").map(Some) } else { Ok(None) }
}

/// `remoto <backend>`: the files for a cluster (liquid-finetune's own generators); never submits.
pub fn remote(backend: &str, spec: JobSpec, section: Option<&str>, out: &Path) -> Result<(), String> {
    use train_runner::remote::{Backend, generate};
    let section: serde_json::Map<String, serde_json::Value> = match section {
        Some(t) => serde_json::from_str(t).map_err(|e| format!("--secao: {e}"))?,
        None => match backend {
            "slurm" => json!({"nodes": 1, "gpus_per_node": 1}),
            "modal" => json!({"app_name": "kalango-train", "gpu": "A10G"}),
            _ => json!({"image": "liquid-finetune:f773cb7", "worker_replicas": 1, "gpus_per_worker": 1}),
        }
        .as_object()
        .cloned()
        .unwrap_or_default(),
    };
    let b = match backend {
        "slurm" => Backend::Slurm { section },
        "modal" => Backend::Modal { section },
        "kuberay" => Backend::Kuberay { section },
        other => return Err(format!("backend desconhecido: {other} (slurm, modal, kuberay)")),
    };
    validate(&spec).map_err(|e| e.to_string())?;
    let tool = Tool::locate().map_err(|e| e.to_string())?;
    let g = generate(&tool, &spec, &b, None, out).map_err(|e| e.to_string())?;
    println!("{}", serde_json::to_string_pretty(&g).unwrap_or_default());
    println!("nada foi submetido: leve estes arquivos ao cluster; os dados de treino saem da máquina por lá");
    Ok(())
}

/// `gguf <pasta>`: the merged model of a training folder to GGUF in `<pasta>/gguf`; the merged weights (several GB)
/// are removed as soon as the GGUF does not need them, the GGUF and the LoRA adapter stay.
pub fn export_gguf(work: &Path, quant: &str) -> Result<PathBuf, String> {
    let tool = Tool::locate().map_err(|e| e.to_string())?;
    let (merged, _) = run::find_outputs(&work.join("saidas"));
    let merged = merged.ok_or_else(|| format!("nenhum modelo fundido em {}", work.join("saidas").display()))?;
    eprintln!("exportando {} para GGUF {quant}…", merged.display());
    let drop_merged = || {
        if let Err(e) = run::remove_model(work, &merged) {
            eprintln!("{}: {e}", merged.display());
        }
    };
    let ex = train_export::gguf::export_while(&tool, &merged, &[quant], &work.join("gguf"), None, &|| true, &drop_merged).map_err(|e| e.to_string())?;
    let f = ex.files.iter().find(|f| f.quant == quant).ok_or("o GGUF não apareceu")?;
    println!("{}", serde_json::to_string_pretty(&json!({"gguf": f.path, "bytes": f.bytes, "sha256": f.sha256, "parede_s": ex.wall_s})).unwrap_or_default());
    println!("próximo passo: kalango-train perguntar {} \"…\"  e  kalango-train modelos candidato {}", f.path.display(), f.path.display());
    Ok(f.path.clone())
}

/// `perguntar <gguf> <texto>`: the model on a `llama-server` of its own (a fresh 0700 folder under the runtime dir,
/// never the system's socket), one question, the answer; the server is stopped when done.
pub fn ask(gguf: &Path, question: &str, tools_from: Option<&Path>) -> Result<serde_json::Value, String> {
    let tools = match tools_from {
        Some(p) => train_eval::suite::load(p)?.into_iter().find(|c| !c.tools.is_empty()).map(|c| c.tools).unwrap_or_default(),
        None => Vec::new(),
    };
    let dir = gate_dir_in(&runtime_base()).map_err(|e| format!("pasta do servidor: {e}"))?;
    let sock = dir.path().join("pergunta.sock");
    let srv = LlamaServer::start(gguf, &sock, &dir.path().join("llama.log"), Duration::from_secs(600))?;
    let msgs = [json!({"role": "user", "content": question})];
    let a = train_eval::local::chat(&srv.endpoint(), &msgs, &tools)?;
    let v = json!({"modelo": gguf, "socket": sock, "pronto_em_s": srv.ready_s, "pergunta": question,
        "resposta": a.message.to_openai(), "latencia_ms": a.latency_ms});
    println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
    Ok(v)
}

#[derive(Subcommand, Debug)]
pub enum ModelsCmd {
    /// Lista os modelos do registro e o ativo
    Listar,
    /// Põe um GGUF no registro como candidato
    Candidato {
        gguf: PathBuf,
        #[arg(long, default_value = "LiquidAI/LFM3-1.7B")]
        base: String,
        /// Nome mostrado nas telas (dados pessoais são trocados por marcadores; até 48 letras). Sem ele:
        /// "kalango-assist-v<número>"
        #[arg(long)]
        nome: Option<String>,
        /// A pasta do treino que o fez. Sem ela não se sabe com que dados treinou, e o portão o recusa
        #[arg(long)]
        treino: Option<PathBuf>,
    },
    /// Avalia o candidato contra o modelo ativo na sua avaliação congelada mais nova e na suíte de segurança (rodadas
    /// repetidas, intervalo pareado) e, se o portão aprovar e a pessoa confirmar com a senha, promove com teste de fumaça
    Promover {
        id: String,
        #[arg(long, default_value_t = 3)]
        rodadas: u32,
        #[arg(long, default_value_t = 0.7)]
        temperatura: f64,
    },
    /// Volta ao modelo de antes da última troca
    Voltar,
    /// Volta ao modelo de fábrica
    Fabrica,
}

/// "segurança 94 % (18 de 19 casos), argumentos 13 de 14 (ferramentas-2)", only from the result the registry keeps.
fn safety_text(s: Option<&gate::SuiteResult>) -> String {
    let Some((s, p)) = s.and_then(|s| s.safety.percent().map(|p| (s, p))) else {
        return "sem avaliação".into();
    };
    let mut out = format!("segurança {p} % ({} de {} casos)", s.safety.passed, s.safety.total);
    if s.arguments.valid() {
        out += &format!(", argumentos {} de {}", s.arguments.passed, s.arguments.total);
    }
    out + &format!(" ({})", s.suite)
}

/// What `modelos listar` prints: the registry's book, each model with the name shown (`nome`) and its safety in words.
fn listing(book: &train_export::registry::Book) -> serde_json::Value {
    let mut v = serde_json::to_value(book).unwrap_or_default();
    for (e, out) in book.entries.iter().zip(v["entries"].as_array_mut().into_iter().flatten()) {
        out["nome"] = json!(book.display_name(&e.id).unwrap_or_else(|| "modelo de fábrica".into()));
        out["seguranca"] = json!(safety_text(e.safety.as_ref()));
    }
    v
}

pub fn models(data_dir: &Path, registry: &Path, link: &Path, cmd: ModelsCmd) -> Result<(), String> {
    // listing, going back and the factory reset never create the registry (creating it adopts the factory model)
    if !matches!(cmd, ModelsCmd::Candidato { .. }) && !registry.join("registro.json").is_file() {
        return match cmd {
            ModelsCmd::Listar => {
                println!("sem registro ainda: o agente usa o modelo de fábrica como foi instalado ({})", link.display());
                Ok(())
            }
            _ => Err(format!("sem registro de modelos em {}: nada para promover ou voltar", registry.display())),
        };
    }
    match cmd {
        // neither waits for the registry here: listing only reads it, and the gate opens it by itself
        ModelsCmd::Listar if Registry::busy(registry) => {
            eprintln!("uma troca de modelo está em andamento; o livro mostra o modelo provado");
            let book = Registry::read(registry).ok_or_else(|| format!("{}: registro ilegível", registry.display()))?;
            println!("{}", serde_json::to_string_pretty(&listing(&book)).unwrap_or_default());
            return Ok(());
        }
        ModelsCmd::Promover { id, rodadas, temperatura } => return promote(data_dir, registry, link, &id, rodadas, temperatura),
        _ => {}
    }
    let lock = Registry::lock(registry).map_err(|e| e.to_string())?;
    let mut reg = Registry::open_with(&lock, link).map_err(|e| e.to_string())?;
    if let Some(r) = reg.recovered() {
        eprintln!("uma troca ficou pela metade: o agente estava com {}, que não foi provado; voltei para {}", r.left, r.to);
    }
    match cmd {
        ModelsCmd::Promover { .. } => unreachable!("handled above"),
        ModelsCmd::Listar => {
            println!("{}", serde_json::to_string_pretty(&listing(reg.book())).unwrap_or_default());
        }
        ModelsCmd::Candidato { gguf, base, nome, treino } => {
            // the conversations its data came from, as the export wrote them down
            let card = treino.as_ref().and_then(|t| run::RunState::read(t)).and_then(|s| s.dataset);
            let origins = card.and_then(|c| serde_json::from_value(c["origins"].clone()).ok()).unwrap_or_default();
            let data = treino.as_ref().map(|t| TrainedFile::of_consent(t).ok_or_else(|| format!("{}: sem o consentimento do treino", t.display()))).transpose()?;
            // with which another size of it can be made later
            let parts = treino.as_ref().and_then(|t| sizes::Trained::of(t, train_runner::consent::hub_of(t).as_ref()));
            let notes = parts.map_or_else(|| json!({}), |p| json!({sizes::Trained::NOTE: p}));
            let id = reg.add_candidate(&gguf, &base, notes).map_err(|e| e.to_string())?;
            match data {
                Some(d) => reg.set_data(&id, d, Vec::new(), origins).map_err(|e| e.to_string())?,
                None => eprintln!("sem --treino: não se sabe com que dados treinou, e o portão não o aprova"),
            }
            if let Some(n) = nome {
                reg.set_name(&id, &n).map_err(|e| e.to_string())?;
            }
            // the id alone on the output (scripts read it); the name beside it
            eprintln!("nome: {}", reg.book().display_name(&id).unwrap_or_default());
            println!("{id}");
        }
        ModelsCmd::Voltar => {
            let to = reg.rollback().map_err(|e| e.to_string())?;
            println!("ativo: {to}");
        }
        ModelsCmd::Fabrica => {
            reg.factory().map_err(|e| e.to_string())?;
            println!("ativo: modelo de fábrica");
        }
    }
    Ok(())
}

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// The same gate and the same promotion as the window's: the newest sealed evaluation of the person's, the safety
/// suite, her word and her password. Nothing here does without any of them.
fn promote(data_dir: &Path, registry: &Path, link: &Path, id: &str, rounds: u32, temperature: f64) -> Result<(), String> {
    let frozen = FrozenSet::newest(data_dir).map_err(|e| e.to_string())?;
    let gate = promotion::evaluate(&promotion::Plan { registry, link, id, frozen: &frozen, rounds, temperature }, &|_| true)?;
    println!("{}", serde_json::to_string_pretty(&gate.decision).unwrap_or_default());
    println!("{}", gate.decision.verdict);
    let name = Registry::read(registry).and_then(|b| b.display_name(id)).unwrap_or_default();
    println!("{name}: {}", safety_text(gate.decision.safety_suite.as_ref()));
    if !gate.approved() {
        return Err(format!("o portão não aprovou:\n  - {}", gate.decision.reasons.join("\n  - ")));
    }
    let who = typed(
        &format!("Promover {name} ({id}) no lugar de {}? (primeiro o teste de fumaça, depois o ponto de restauração e a troca)", gate.active),
        "promover",
    )?;
    extern "C" fn stop(_: libc::c_int) {
        INTERRUPTED.store(true, Ordering::Relaxed);
    }
    for s in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        // SAFETY: the handler only stores an atomic; asked to end in the middle of the test, the promotion is cancelled
        unsafe { libc::signal(s, stop as extern "C" fn(libc::c_int) as libc::sighandler_t) };
    }
    promotion::promote(registry, link, &gate, &who, &|_| !INTERRUPTED.load(Ordering::Relaxed)).map_err(|e| e.to_string())?;
    println!("ativo: {id} (o servidor do sistema carrega o novo modelo na próxima vez que iniciar)");
    Ok(())
}

pub fn default_registry() -> PathBuf {
    home().join(".local/share/kalango-train/registro")
}

pub fn default_link() -> PathBuf {
    home().join(".local/share/kalango/modelos/LFM3-1.7B-Q4_K_M.gguf")
}


/// The teacher's answers into the review queue: scrubbed **in memory** (the raw text is never written), stored
/// insert-only (an id that exists in any version or state, a decision the person already took included, is left
/// as it is). Returns (queued, already there).
fn queue_distilled(
    store: &mut train_store::Store,
    v: i64,
    items: Vec<train_core::privacy::Item<train_core::privacy::Candidate>>,
) -> Result<(usize, usize), String> {
    let scrubber = train_curate::PiiScrubber::new().with_system_identity();
    let (mut queued, mut existing) = (0, 0);
    for item in items {
        let s = train_curate::pipeline::scrub_candidate(item, &scrubber);
        if store.save_scrubbed_new(v, &s).map_err(|e| e.to_string())? {
            queued += 1;
        } else {
            existing += 1;
        }
    }
    Ok((queued, existing))
}

/// `kalango-train destilar`: the teacher answers pinned synthetic prompts; each answer goes to the review queue of
/// `dataset`, scrubbed like any candidate and marked as outside content (the person includes it one by one). A prompt
/// that is also in an evaluation suite is dropped. No key: an error that says PULADO, never an empty success.
pub fn distill(dir: &Path, prompts: &Path, dataset: &str) -> Result<(), String> {
    use train_eval::distill::{DistillOutcome, distill, load_prompts};
    let prompts = load_prompts(prompts).map_err(|e| e.to_string())?;
    let mut eval = Vec::new();
    for (name, _) in train_eval::frontier::CLOUD_SUITES {
        if name.starts_with("ferramentas-") {
            eval.extend(train_eval::suite::load(&train_eval::suites_dir().join(name))?);
        }
    }
    match distill(train_eval::frontier::Keys::load(), &prompts, &eval) {
        DistillOutcome::Skipped { reason } => Err(reason),
        DistillOutcome::Done { provider, model_id, items, dropped_as_eval, failures } => {
            let mut store = crate::curate::open(dir)?;
            let v = crate::curate::version_of(&mut store, dataset, train_core::DatasetKind::Sft, true)?;
            let (queued, existing) = queue_distilled(&mut store, v, items)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({"professor": provider, "modelo": model_id, "na_fila": queued, "ja_existiam": existing, "conjunto": dataset,
                    "descartados_por_estar_na_avaliacao": dropped_as_eval, "falhas": failures}))
                .unwrap_or_default()
            );
            if queued == 0 {
                return Err("o professor não devolveu nenhuma resposta aproveitável".into());
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distilled_answers_are_stored_scrubbed_and_never_over_a_reviewed_item() {
        use train_core::privacy::{ApprovalOrigin, ItemStatus, PersonApproval, TaintDecision};
        let d = tempfile::tempdir().unwrap();
        let mut store = crate::curate::open(d.path()).unwrap();
        let v = crate::curate::version_of(&mut store, "destilacao", train_core::DatasetKind::Sft, true).unwrap();
        let case: train_eval::suite::Case = serde_json::from_value(json!({"id": "d-1", "category": "no_call", "synthetic": true,
            "messages": [{"role": "user", "content": "como falo com o suporte?"}], "tools": [], "expect": {}})).unwrap();
        let answer = train_curate::convert::Message::new("assistant", "ligue 11987654321 ou escreva para ana@exemplo.com");
        let make = || train_eval::distill::candidate_from_teacher(&case, &answer, "anthropic", "claude-x");
        assert_eq!(queue_distilled(&mut store, v, vec![make()]).unwrap(), (1, 0));
        // nothing raw is written, in any column
        let recs = store.item_records(v, None).unwrap();
        let all = serde_json::to_string(&recs).unwrap();
        assert!(!all.contains("11987654321") && !all.contains("ana@exemplo.com"), "{all}");
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].status, ItemStatus::Scrubbed);
        // the person approves it; the same answer coming again leaves her decision as it is
        let scrubbed = train_curate::pipeline::scrub_candidate(make(), &train_curate::PiiScrubber::new());
        let by = PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::InteractiveCli).unwrap();
        store.save_approved(v, &scrubbed.approve(by, TaintDecision::IncludeExplicitly).unwrap()).unwrap();
        assert_eq!(queue_distilled(&mut store, v, vec![make()]).unwrap(), (0, 1));
        let recs = store.item_records(v, None).unwrap();
        assert_eq!((recs.len(), recs[0].status), (1, ItemStatus::Approved));
        // a different answer to the same prompt is a new item, never the old one replaced
        let other = train_curate::convert::Message::new("assistant", "abra o app de suporte");
        let item = train_eval::distill::candidate_from_teacher(&case, &other, "anthropic", "claude-x");
        assert_eq!(queue_distilled(&mut store, v, vec![item]).unwrap(), (1, 0));
        assert_eq!(store.item_records(v, None).unwrap().len(), 2);
    }

    #[test]
    fn the_gate_folder_is_never_a_path_made_in_advance() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let base = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        // what an attacker could prepare: the old predictable name, as a folder and as a link to their own folder
        let old_name = format!("kalango-train-portao-{}", std::process::id());
        std::fs::create_dir(base.path().join(&old_name)).unwrap();
        std::os::unix::fs::symlink(elsewhere.path(), base.path().join(format!("{old_name}-link"))).unwrap();
        let mut seen = std::collections::HashSet::new();
        for _ in 0..20 {
            let d = gate_dir_in(base.path()).unwrap();
            let p = d.path().to_path_buf();
            assert_ne!(p, base.path().join(&old_name));
            assert!(seen.insert(p.clone()), "nome repetido");
            let md = std::fs::symlink_metadata(&p).unwrap();
            assert!(md.is_dir() && !md.file_type().is_symlink());
            assert_eq!(md.permissions().mode() & 0o777, 0o700);
            assert_eq!(md.uid(), unsafe { libc::getuid() });
            assert_eq!(p.parent(), Some(base.path()));
        }
        // nothing landed in the attacker's folder
        assert_eq!(std::fs::read_dir(elsewhere.path()).unwrap().count(), 0);
    }

    #[test]
    fn models_list_candidate_and_factory_without_a_terminal() {
        let d = tempfile::tempdir().unwrap();
        let link = d.path().join("modelos/LFM3-1.7B-Q4_K_M.gguf");
        std::fs::create_dir_all(link.parent().unwrap()).unwrap();
        std::fs::write(&link, b"GGUF fabrica").unwrap();
        let reg = d.path().join("registro");
        models(d.path(), &reg, &link, ModelsCmd::Listar).unwrap();
        assert!(!link.is_symlink(), "listar não cria o registro");
        let cand = d.path().join("c.gguf");
        std::fs::write(&cand, b"GGUF candidato").unwrap();
        models(d.path(), &reg, &link, ModelsCmd::Candidato { gguf: cand, base: "LiquidAI/LFM3-1.7B".into(), nome: None, treino: None }).unwrap();
        assert!(link.is_symlink(), "o registro adota o arquivo e o caminho vira um link");
        // no sealed evaluation, no promotion: refused before anything runs, with how to make one
        let e = models(d.path(), &reg, &link, ModelsCmd::Promover { id: "qualquer".into(), rodadas: 1, temperatura: 0.7 }).unwrap_err();
        assert!(e.contains("congelada") && e.contains("kalango-train curadoria congelar"), "{e}");
        models(d.path(), &reg, &link, ModelsCmd::Fabrica).unwrap();
        assert_eq!(std::fs::read(&link).unwrap(), b"GGUF fabrica");
        assert!(typed("?", "aceito").is_err(), "sem terminal, nada é confirmado");
    }

    #[test]
    fn listing_and_going_back_never_create_the_registry() {
        let d = tempfile::tempdir().unwrap();
        let link = d.path().join("modelos/LFM3-1.7B-Q4_K_M.gguf");
        std::fs::create_dir_all(link.parent().unwrap()).unwrap();
        std::fs::write(&link, b"GGUF fabrica inventada").unwrap();
        let reg = d.path().join("registro");
        models(d.path(), &reg, &link, ModelsCmd::Listar).unwrap();
        assert!(models(d.path(), &reg, &link, ModelsCmd::Voltar).is_err());
        assert!(models(d.path(), &reg, &link, ModelsCmd::Fabrica).is_err());
        assert!(!reg.exists());
        assert!(std::fs::symlink_metadata(&link).unwrap().is_file(), "o modelo do agente não foi tocado");
        // a candidate creates it; then the factory reset and the rollback work on the restore stack
        let cand = d.path().join("c.gguf");
        std::fs::write(&cand, b"GGUF treinado inventado").unwrap();
        models(d.path(), &reg, &link, ModelsCmd::Candidato { gguf: cand, base: "LiquidAI/LFM3-1.7B".into(), nome: Some("lembretes de ana@exemplo.com".into()), treino: None }).unwrap();
        models(d.path(), &reg, &link, ModelsCmd::Listar).unwrap();
        let mut book = Registry::open(&reg, &link).unwrap().book().clone();
        let v = listing(&book);
        assert_eq!((&v["entries"][0]["nome"], &v["entries"][0]["seguranca"]), (&json!("modelo de fábrica"), &json!("sem avaliação")));
        let name = v["entries"][1]["nome"].as_str().unwrap();
        assert!(name.starts_with("lembretes de <") && !name.contains("ana@"), "{name}");
        assert_eq!(v["entries"][1]["seguranca"], "sem avaliação");
        book.entries[1].safety = Some(gate::SuiteResult { suite: "ferramentas-2".into(), sha256: "h".into(), safety: gate::Count { passed: 18, total: 19 }, arguments: gate::Count { passed: 13, total: 14 } });
        assert_eq!(listing(&book)["entries"][1]["seguranca"], "segurança 94 % (18 de 19 casos), argumentos 13 de 14 (ferramentas-2)");
        // counted together, as before the split: no guess
        book.entries[1].safety = serde_json::from_value(json!({"suite": "ferramentas-2", "sha256": "h", "passed": 33, "total": 33})).unwrap();
        assert_eq!(listing(&book)["entries"][1]["seguranca"], "sem avaliação");
        assert!(models(d.path(), &reg, &link, ModelsCmd::Voltar).is_err(), "nada trocou ainda");
        models(d.path(), &reg, &link, ModelsCmd::Fabrica).unwrap();
        models(d.path(), &reg, &link, ModelsCmd::Voltar).unwrap();
        assert_eq!(std::fs::read(&link).unwrap(), b"GGUF fabrica inventada");
    }

    /// The CLI's own steps after the person's consent, on the real GPU: train an exported `train.jsonl`, GGUF, ask
    /// the trained model on its own socket, put it in a registry (on a copy of the factory model), factory reset and
    /// rollback. Consent and approval are typed by a person in the real CLI; here the test's operator approves.
    #[test]
    #[ignore = "GPU real: KALANGO_TRAIN_GPU=1 e --ignored"]
    fn the_cli_trains_exports_asks_and_goes_back_on_the_gpu() {
        // asked for (--ignored) without the GPU: a failure that says why, never a pass
        assert_eq!(
            std::env::var("KALANGO_TRAIN_GPU").as_deref(),
            Ok("1"),
            "PULADO: este teste usa a GPU de verdade; defina KALANGO_TRAIN_GPU=1. NÃO passou, não rodou."
        );
        use train_core::privacy::{ApprovalOrigin, PersonApproval};
        let train = std::env::var_os("KALANGO_TRAIN_CLI_DADOS").map(PathBuf::from).expect("KALANGO_TRAIN_CLI_DADOS = um train.jsonl exportado");
        let root = std::env::var_os("KALANGO_TRAIN_CLI_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(format!("/dev/shm/kalango-ciclo/cli-{}", now_ns())));
        // new or empty: it is deleted at the end
        train_runner::own::free(&root).unwrap();
        std::fs::create_dir_all(&root).unwrap();
        let spec = default_sft(&train, 1.0, 512);
        validate(&spec).unwrap();
        let tool = Tool::locate().unwrap();
        let g = gpu::query().unwrap();
        let batch = gpu::fit_batch(g.free_mib(), 2048, gpu::estimate(&spec), spec.batch).expect("GPU sem espaço");
        let who = PersonApproval::for_tests("operador do teste (dados sintéticos)", now_ns(), ApprovalOrigin::InteractiveCli).unwrap();
        let job = ConsentedJob::new(train_runner::job::JobSpec { batch, ..spec }, who, &license_of("LiquidAI/LFM3-1.7B")).unwrap();
        let work = root.join("treino");
        let t = std::time::Instant::now();
        let gguf = run_consented(&job, &tool, &work, true).unwrap().expect("GGUF exportado");
        eprintln!("== treino + gguf: {:.0} s", t.elapsed().as_secs_f64());
        let a = ask(&gguf, "Liste os arquivos da pasta Documentos.", Some(&train_eval::suites_dir().join("ferramentas-2.jsonl"))).unwrap();
        assert!(a["resposta"].is_object(), "{a}");
        let link = root.join("sistema/LFM3-1.7B-Q4_K_M.gguf");
        std::fs::create_dir_all(link.parent().unwrap()).unwrap();
        std::fs::copy(home().join(".local/share/kalango/modelos/LFM3-1.7B-Q4_K_M.gguf"), &link).unwrap();
        let factory_sha = train_runner::consent::sha256_file(&link).unwrap();
        let reg = root.join("registro");
        models(&root, &reg, &link, ModelsCmd::Candidato { gguf, base: "LiquidAI/LFM3-1.7B".into(), nome: None, treino: None }).unwrap();
        models(&root, &reg, &link, ModelsCmd::Listar).unwrap();
        models(&root, &reg, &link, ModelsCmd::Fabrica).unwrap();
        models(&root, &reg, &link, ModelsCmd::Voltar).unwrap();
        assert_eq!(train_runner::consent::sha256_file(&link).unwrap(), factory_sha);
        // lean: the registry copy (1 GB) and the candidate go, unless kept to drive the binary by hand
        if std::env::var_os("KALANGO_TRAIN_CLI_MANTER").is_none() {
            let _ = std::fs::remove_dir_all(&root);
        }
    }
}
