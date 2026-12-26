//! `kalango-train`: CLI do armazém de rastros e o laço do `kalango-traind` (subcomando `daemon`).

mod curate;
mod cycle;
mod person;
mod setup;

use clap::{Args, Parser, Subcommand, ValueEnum};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use train_core::time::{now_ns, to_iso, NS_PER_SEC};
use train_ingest::normalize::{normalize, NormConfig};
use train_ingest::otlp::{decode_json, decode_protobuf, ExportTraceServiceRequest};
use train_store::config::Config;
use train_store::interop::{ExportOptions, Format, ImportOptions, ImportTrust};
use train_store::{GroupBy, Store, StoreOptions, TraceFilter};

#[derive(Parser)]
#[command(
    name = "kalango-train",
    version,
    about = "Armazém de rastros do Kalango Train"
)]
struct Cli {
    /// Pasta de dados (padrão: $XDG_DATA_HOME/kalango/train)
    #[arg(long, global = true)]
    data_dir: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Cria a pasta de dados (0700) e o banco (0600)
    Init,
    /// Roda o receptor OTLP e o gravador (o kalango-traind)
    Daemon {
        /// Caminho do socket (padrão: $KALANGO_TRAIND_SOCKET ou $XDG_RUNTIME_DIR/kalango/traind.sock)
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Não roda a retenção automática
        #[arg(long)]
        no_retention: bool,
    },
    /// Lê um arquivo OTLP (JSON ou protobuf) e grava direto no armazém
    Ingest { file: PathBuf },
    /// Explorar rastros
    Traces {
        #[command(subcommand)]
        cmd: TracesCmd,
    },
    /// Totais, descartes e contadores
    Stats {
        #[arg(long)]
        json: bool,
    },
    /// Exporta rastros e itens aprovados para um arquivo
    Export {
        #[arg(long, value_enum, default_value = "langfuse")]
        format: Fmt,
        /// Arquivo de saída (criado com 0600, nunca sobrescreve); `-` = saída padrão
        #[arg(long)]
        out: String,
        /// Inclui entradas/saídas brutas (padrão: não)
        #[arg(long)]
        include_content: bool,
        #[arg(long)]
        limit: Option<usize>,
        #[command(flatten)]
        filter: FilterArgs,
    },
    /// Importa um arquivo (JSONL do Kalango ou Langfuse); tudo entra como externo
    Import {
        file: PathBuf,
        /// Respeita a procedência do arquivo (só para arquivos que você mesmo exportou)
        #[arg(long)]
        as_own: bool,
    },
    /// Copia o banco inteiro (VACUUM INTO) para um arquivo novo 0600
    Backup { dest: PathBuf },
    /// Retenção
    Retention {
        #[command(subcommand)]
        cmd: RetentionCmd,
    },
    /// Pausa a coleta: o daemon descarta e conta, nunca grava
    Pause,
    /// Retoma a coleta
    Resume,
    /// Curadoria: candidatos, fila, divisão, avaliação congelada e exportação
    Curadoria {
        #[command(subcommand)]
        cmd: curate::CurateCmd,
    },
    /// Treina: valida o trabalho, pede o consentimento no terminal, ajusta o lote à GPU livre, roda o liquid-finetune
    /// e exporta o GGUF (Q4_K_M) do modelo treinado
    Treinar {
        /// O trabalho (JSON do JobSpec do train-runner); sem ele, um SFT com LoRA no LFM3-1.7B sobre --dados
        trabalho: Option<PathBuf>,
        /// O train.jsonl que `curadoria exportar` escreveu (quando não há arquivo de trabalho)
        #[arg(long)]
        dados: Option<PathBuf>,
        /// Épocas (quando não há arquivo de trabalho)
        #[arg(long, default_value_t = 1.0)]
        epocas: f64,
        /// Comprimento máximo das sequências, em tokens (quando não há arquivo de trabalho)
        #[arg(long, default_value_t = 512)]
        comprimento: u32,
        /// Retoma uma execução que parou antes do fim, do último ponto que ela gravou: o nome dela entre as do app, ou a pasta
        #[arg(long, value_name = "EXECUÇÃO", conflicts_with_all = ["trabalho", "dados", "epocas", "comprimento"])]
        retomar: Option<PathBuf>,
        /// Pasta da execução, nova ou vazia (arquivo do trabalho, consentimento, log, saídas, gguf/). Ao retomar, sem ela é
        /// uma nova ao lado da execução que parou
        #[arg(long, required_unless_present = "retomar")]
        pasta: Option<PathBuf>,
        /// MiB de GPU que ficam livres para o resto do sistema
        #[arg(long, default_value_t = 2048)]
        reserva: u64,
        /// Não exporta o GGUF no fim
        #[arg(long)]
        sem_gguf: bool,
    },
    /// O ambiente que treina: ver, instalar, reparar, remover
    Ambiente {
        #[command(subcommand)]
        cmd: setup::SetupCmd,
    },
    /// Exporta o GGUF do modelo fundido de uma pasta de treino (o que `treinar` já faz no fim)
    Gguf {
        /// Pasta da execução do treino
        pasta: PathBuf,
        #[arg(long, default_value = "Q4_K_M")]
        quant: String,
    },
    /// Gera os arquivos de um backend remoto (slurm, modal, kuberay) para a pessoa levar ao cluster; nada é submetido
    /// e nenhum segredo entra nos arquivos (só nomes de segredos que existem no cluster)
    Remoto {
        /// slurm, modal ou kuberay
        backend: String,
        /// O trabalho (JSON do JobSpec); sem ele, o SFT padrão sobre --dados
        trabalho: Option<PathBuf>,
        #[arg(long)]
        dados: Option<PathBuf>,
        /// A seção do backend (JSON), ex.: {"nodes": 1, "gpus_per_node": 1, "partition": "gpu"}
        #[arg(long)]
        secao: Option<String>,
        #[arg(long)]
        saida: PathBuf,
    },
    /// Carrega um GGUF num llama-server próprio (soquete separado, nunca o do sistema) e faz uma pergunta
    Perguntar {
        gguf: PathBuf,
        pergunta: String,
        /// Oferece ao modelo as ferramentas do primeiro caso desta suíte (ex.: testes/avaliacao/ferramentas-2.jsonl)
        #[arg(long)]
        ferramentas: Option<PathBuf>,
    },
    /// Registro de modelos: candidatos, portão e promoção, voltar, modelo de fábrica
    Modelos {
        /// Pasta do registro (padrão: ~/.local/share/kalango-train/registro)
        #[arg(long)]
        registro: Option<PathBuf>,
        /// O caminho que o agente carrega (padrão: ~/.local/share/kalango/modelos/LFM3-1.7B-Q4_K_M.gguf)
        #[arg(long)]
        caminho: Option<PathBuf>,
        #[command(subcommand)]
        cmd: cycle::ModelsCmd,
    },
    /// Destilação: um modelo de fronteira (professor) responde prompts sintéticos fixados do repositório; as
    /// respostas viram candidatas na fila (limpas, marcadas como conteúdo de fora; só uma pessoa aprova). Sem chave,
    /// falha dizendo PULADO (nunca um sucesso vazio)
    Destilar {
        /// Prompts (padrão: testes/avaliacao/destilacao-1.jsonl; só arquivos fixados por SHA-256)
        #[arg(long)]
        prompts: Option<PathBuf>,
        /// Conjunto que recebe as candidatas
        #[arg(long, default_value = "destilacao")]
        conjunto: String,
    },
    /// Roda uma suíte de avaliação contra um modelo (padrão: o LFM3 do sistema)
    Avaliar {
        /// Suíte JSONL (padrão: testes/avaliacao/ferramentas-1.jsonl do repositório)
        #[arg(long)]
        suite: Option<PathBuf>,
        /// Servidor do modelo: caminho de socket ou http://host:porta
        #[arg(long)]
        modelo: Option<String>,
        /// Juiz de fronteira: openrouter, anthropic, gemini ou openai (só suítes sintéticas)
        #[arg(long)]
        juiz: Option<String>,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum TracesCmd {
    /// Lista (mais recentes primeiro)
    Ls {
        #[command(flatten)]
        filter: FilterArgs,
        #[arg(long, default_value_t = 50)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Mostra um rastro (id completo ou prefixo de 6+ dígitos)
    Show {
        id: String,
        /// Mostra entradas e saídas (conteúdo)
        #[arg(long)]
        content: bool,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum RetentionCmd {
    /// Aplica a política agora
    Run {
        /// Dias de guarda (padrão: config.json ou 30)
        #[arg(long)]
        days: Option<u32>,
        /// Teto de tamanho em MiB (0 = sem teto)
        #[arg(long)]
        max_mb: Option<u64>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Fmt {
    Langfuse,
    Jsonl,
}

#[derive(Args, Default)]
struct FilterArgs {
    #[arg(long)]
    tool: Option<String>,
    #[arg(long)]
    model: Option<String>,
    #[arg(long)]
    tag: Option<String>,
    #[arg(long)]
    session: Option<String>,
    #[arg(long)]
    agent: Option<String>,
    /// Só rastros dos últimos N dias
    #[arg(long)]
    since_days: Option<f64>,
    /// Pontuação mínima, `nome=valor`
    #[arg(long, value_name = "NOME=VALOR")]
    min_score: Option<String>,
    /// Pontuação máxima, `nome=valor`
    #[arg(long, value_name = "NOME=VALOR")]
    max_score: Option<String>,
    /// Só rastros com conteúdo externo (taint)
    #[arg(long)]
    tainted: bool,
    /// Só rastros sem conteúdo externo
    #[arg(long, conflicts_with = "tainted")]
    clean: bool,
    #[arg(long)]
    errors: bool,
    /// Só rastros sem span raiz
    #[arg(long)]
    incomplete: bool,
    /// Busca de texto (nomes, ferramentas, modelos, etiquetas)
    #[arg(long)]
    text: Option<String>,
}

fn score_arg(s: &Option<String>) -> Result<Option<(String, f64)>, String> {
    match s {
        None => Ok(None),
        Some(v) => {
            let (n, x) = v.split_once('=').ok_or("use NOME=VALOR")?;
            Ok(Some((
                n.to_owned(),
                x.parse::<f64>().map_err(|_| "valor numérico inválido")?,
            )))
        }
    }
}

impl FilterArgs {
    fn build(&self) -> Result<TraceFilter, String> {
        Ok(TraceFilter {
            from_ns: self
                .since_days
                .map(|d| now_ns().saturating_sub((d * 86_400.0 * NS_PER_SEC as f64) as i64)),
            tool: self.tool.clone(),
            model: self.model.clone(),
            tag: self.tag.clone(),
            session: self.session.clone(),
            agent: self.agent.clone(),
            min_score: score_arg(&self.min_score)?,
            max_score: score_arg(&self.max_score)?,
            tainted: if self.tainted {
                Some(true)
            } else if self.clean {
                Some(false)
            } else {
                None
            },
            errors_only: self.errors,
            incomplete: self.incomplete.then_some(true),
            text: self.text.clone(),
            ..Default::default()
        })
    }
}

fn data_dir(cli: &Cli) -> Result<PathBuf, String> {
    cli.data_dir
        .clone()
        .or_else(train_store::paths::default_data_dir)
        .ok_or_else(|| {
            "não achei a pasta de dados: defina XDG_DATA_HOME ou HOME, ou use --data-dir".to_owned()
        })
}

fn open(dir: &Path, read_only: bool) -> Result<Store, String> {
    if read_only && !dir.join("train.db").exists() {
        return Err(format!(
            "não há banco em {} (rode `kalango-train init`)",
            dir.display()
        ));
    }
    let mut o = Config::load(dir).store_options();
    o.read_only = read_only;
    Store::open_with(dir, o).map_err(|e| e.to_string())
}

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
}

fn install_signals() {
    // SAFETY: o manipulador só faz um store atômico (seguro em contexto de sinal).
    unsafe {
        libc::signal(
            libc::SIGTERM,
            on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGINT,
            on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t,
        );
    }
}

/// Hora em UTC, dita explicitamente (`2025-10-09 08:53:20 UTC`).
/// What a trace recorded in content mode keeps, said where it is shown: the text as it came, personal data included,
/// cleaned only at curation (PLANO §7), and where the mode is chosen (the producer decides, not this store).
fn content_mode_notice(metadata: &serde_json::Value, pt: bool) -> Option<&'static str> {
    (metadata.get("privacy_mode").and_then(|v| v.as_str()) == Some("content")).then_some(if pt {
        "modo conteúdo: o texto está guardado como veio, dados pessoais inclusive (só neste computador); \
         a limpeza de dados pessoais só roda na curadoria. Para não guardar texto: Configurações do KalangoOS › \
         Privacidade › O que é gravado › Só metadados"
    } else {
        "content mode: the text is kept as it came, personal data included (on this computer only); \
         personal data is cleaned only at curation. To keep no text: KalangoOS Settings › Privacy › \
         What is recorded › Only metadata"
    })
}

/// How many passages of the request were pasted (`metadata.paste_ranges`): where, never what.
fn paste_line(metadata: &serde_json::Value, pt: bool) -> Option<String> {
    let n = metadata.get("paste_ranges").and_then(|v| v.as_array()).map(Vec::len).filter(|n| *n > 0)?;
    Some(match (pt, n) {
        (true, 1) => "colado: 1 trecho".to_string(),
        (true, n) => format!("colado: {n} trechos"),
        (false, 1) => "pasted: 1 passage".to_string(),
        (false, n) => format!("pasted: {n} passages"),
    })
}

/// The lines that say what a trace holds follow the person's language (`LANGUAGE`, `LC_ALL`, `LC_MESSAGES`, `LANG`, the
/// first one set): Portuguese for `pt*`, English otherwise. (The rest of the CLI is still written only in Portuguese.)
fn portuguese() -> bool {
    lang_is_portuguese(|k| std::env::var(k).ok())
}

fn lang_is_portuguese(var: impl Fn(&str) -> Option<String>) -> bool {
    ["LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG"]
        .iter()
        .filter_map(|k| var(k).filter(|v| !v.is_empty() && v != "C" && v != "POSIX"))
        .next()
        .is_none_or(|v| v.to_ascii_lowercase().starts_with("pt"))
}

fn short_time(ns: i64) -> String {
    format!("{} UTC", to_iso(ns)[..19].replace('T', " "))
}

fn run(cli: Cli) -> Result<(), String> {
    let dir = data_dir(&cli)?;
    match cli.cmd {
        Cmd::Init => {
            let s = Store::open(&dir).map_err(|e| e.to_string())?;
            println!(
                "pronto: {} (esquema {})",
                s.path().display(),
                s.schema_version().map_err(|e| e.to_string())?
            );
        }
        Cmd::Daemon {
            socket,
            no_retention,
        } => {
            let sock = socket
                .or_else(train_ingest::server::default_socket_path)
                .ok_or("defina XDG_RUNTIME_DIR ou KALANGO_TRAIND_SOCKET (ou use --socket)")?;
            let mut cfg = train_ingest::DaemonConfig::new(sock.clone(), dir.clone());
            cfg.scrub_prompt = Some(train_curate::scrub::scrub_text);
            if no_retention {
                cfg.retention_every = Duration::ZERO;
            }
            install_signals();
            let d = train_ingest::start(cfg)?;
            eprintln!(
                "kalango-traind: ouvindo em {} (dados em {})",
                sock.display(),
                dir.display()
            );
            train_ingest::daemon::sd_notify("READY=1");
            while !STOP.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(200));
            }
            train_ingest::daemon::sd_notify("STOPPING=1");
            eprintln!("kalango-traind: encerrando…");
            d.shutdown();
        }
        Cmd::Ingest { file } => {
            if train_ingest::pause::is_paused(&dir) {
                println!("coleta pausada: nada foi gravado (use `kalango-train resume`)");
                return Ok(());
            }
            let bytes = read_capped(&file, 256 << 20)?;
            let reqs = parse_otlp(&bytes)?;
            let mut s = open(&dir, false)?;
            let (mut obs, mut scores, mut invalid) = (0, 0, 0);
            for r in &reqs {
                let n = normalize(r, &NormConfig::default());
                invalid += n.stats.invalid_spans;
                let o = s.ingest(&n.items, &n.scores).map_err(|e| e.to_string())?;
                obs += o.observations;
                scores += o.scores;
            }
            println!("gravado: {obs} observações, {scores} pontuações ({invalid} spans inválidos descartados)");
        }
        Cmd::Traces {
            cmd:
                TracesCmd::Ls {
                    filter,
                    limit,
                    json,
                },
        } => {
            let s = open(&dir, true)?;
            let page = s
                .list_traces(&filter.build()?, limit, None)
                .map_err(|e| e.to_string())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&page).map_err(|e| e.to_string())?
                );
            } else {
                for r in &page.rows {
                    println!(
                        "{}  {}  {:<28}  {:<18}  obs={:<3} tok={}/{}{}{}{}",
                        short_time(r.start_ns),
                        &r.id.to_hex()[..12],
                        if r.incomplete && r.state == train_store::RunState::Running {
                            "(em andamento)"
                        } else if r.incomplete {
                            "(incompleto)"
                        } else {
                            r.name.as_str()
                        },
                        r.model.as_deref().unwrap_or("-"),
                        r.obs_count,
                        r.tok_in,
                        r.tok_out,
                        if r.err_count > 0 { "  ERRO" } else { "" },
                        if r.taint.is_empty() {
                            String::new()
                        } else {
                            format!("  taint={}", r.taint.tags().join(","))
                        },
                        r.session_id
                            .as_deref()
                            .map(|x| format!("  sessão={x}"))
                            .unwrap_or_default(),
                    );
                }
                if page.next.is_some() {
                    println!("… há mais; aumente --limit");
                }
            }
        }
        Cmd::Traces {
            cmd: TracesCmd::Show { id, content, json },
        } => {
            let s = open(&dir, true)?;
            let d = s
                .get_trace(&id)
                .map_err(|e| e.to_string())?
                .ok_or("rastro não encontrado")?;
            if json {
                let mut d = d;
                if !content {
                    d.trace.input = None;
                    d.trace.output = None;
                    for o in &mut d.observations {
                        o.input = None;
                        o.output = None;
                    }
                }
                println!(
                    "{}",
                    serde_json::to_string_pretty(&d).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "rastro {}  {}{}\n  início {}  duração {:.1} ms  obs={}  tokens={}/{}  procedência={}{}",
                    d.trace.id,
                    d.trace.name,
                    match (d.row.state, d.row.incomplete) {
                        (train_store::RunState::Running, _) => "  [EM ANDAMENTO]",
                        (train_store::RunState::Interrupted, _) => "  [INTERROMPIDO: o agente parou antes do fim]",
                        (_, true) => "  [INCOMPLETO: a raiz não chegou]",
                        _ => "",
                    },
                    short_time(d.trace.start_ns),
                    d.trace.end_ns.saturating_sub(d.trace.start_ns).max(0) as f64 / 1e6,
                    d.row.obs_count,
                    d.row.tok_in,
                    d.row.tok_out,
                    d.trace.provenance,
                    if d.trace.taint.is_empty() { String::new() } else { format!("  taint={}", d.trace.taint.tags().join(",")) },
                );
                if let Some(line) = paste_line(&d.trace.metadata, portuguese()) {
                    println!("  {line}");
                }
                if let Some(line) = content_mode_notice(&d.trace.metadata, portuguese()) {
                    println!("  {line}");
                }
                if let Some(sid) = &d.trace.session_id {
                    println!(
                        "  sessão={sid}  agente={}",
                        d.trace.agent_id.as_deref().unwrap_or("-")
                    );
                }
                fn walk(
                    n: &train_store::TreeNode,
                    depth: usize,
                    content: bool,
                    links: &[train_store::ToolLink],
                    label: &dyn Fn(train_core::SpanId, &str) -> String,
                ) {
                    let o = &n.obs;
                    println!(
                        "{}- [{}] {}  {:.1} ms{}{}{}{}{}",
                        "  ".repeat(depth + 1),
                        o.kind.as_str(),
                        o.name,
                        o.duration_ns() as f64 / 1e6,
                        o.model
                            .as_deref()
                            .map(|m| format!("  modelo={m} tok={}/{}", o.usage_in, o.usage_out))
                            .unwrap_or_default(),
                        o.tool_name
                            .as_deref()
                            .map(|t| format!(
                                "  ferramenta={t} nível={} acesso={}{}",
                                o.tool_level.as_deref().unwrap_or("-"),
                                o.access().unwrap_or("-"),
                                o.tool_call_id
                                    .as_deref()
                                    .map(|c| format!(" chamada={c}"))
                                    .unwrap_or_default()
                            ))
                            .unwrap_or_default(),
                        o.approval
                            .map(|a| format!("  aprovação={}", a.as_str()))
                            .unwrap_or_default(),
                        if o.level == train_core::Level::Error {
                            "  ERRO"
                        } else {
                            ""
                        },
                        if o.taint.is_empty() {
                            String::new()
                        } else {
                            format!("  taint={}", o.taint.tags().join(","))
                        },
                    );
                    // ligação entre o resultado de uma ferramenta e a chamada de modelo que o recebeu como entrada
                    let pad = "  ".repeat(depth + 1);
                    for l in links.iter().filter(|l| l.consumer == o.id) {
                        println!(
                            "{pad}    ↳ recebeu o resultado de {} [{}]",
                            label(l.tool_span, l.tool_name.as_deref().unwrap_or("ferramenta")),
                            l.call_id
                        );
                    }
                    for l in links.iter().filter(|l| l.tool_span == o.id) {
                        println!(
                            "{pad}    ↳ resultado usado por {} [{}]",
                            label(l.consumer, &l.consumer_name),
                            l.call_id
                        );
                    }
                    if content {
                        for (k, v) in [("entrada", &o.input), ("saída", &o.output)] {
                            if let Some(t) = v {
                                println!("{}    {k}: {t}", "  ".repeat(depth + 1));
                            }
                        }
                    }
                    for c in &n.children {
                        walk(c, depth + 1, content, links, label);
                    }
                }
                // Cada chamada de modelo ganha um nome distinto: ordem no turno, instante relativo e id curto do span
                // (várias chamadas do mesmo modelo recebem o mesmo resultado e não podem parecer iguais).
                let calls: Vec<&train_core::Observation> = d
                    .observations
                    .iter()
                    .filter(|o| o.kind == train_core::ObsKind::Generation)
                    .collect();
                let t0 = d.trace.start_ns;
                let label = |id: train_core::SpanId, name: &str| -> String {
                    let short = &id.to_hex()[..6];
                    match calls.iter().position(|o| o.id == id) {
                        Some(i) => format!(
                            "{name} #{} (+{:.2} s, {short})",
                            i + 1,
                            (calls[i].start_ns - t0).max(0) as f64 / 1e9
                        ),
                        None => format!("{name} ({short})"),
                    }
                };
                for n in train_store::build_tree(&d.observations) {
                    walk(&n, 0, content, &d.tool_links, &label);
                }
                for sc in &d.scores {
                    println!(
                        "  pontuação {}={:?} ({})",
                        sc.name,
                        sc.value,
                        sc.source.as_str()
                    );
                }
            }
        }
        Cmd::Stats { json } => {
            let s = open(&dir, true)?;
            let t = s.totals().map_err(|e| e.to_string())?;
            let counters = s.counters().map_err(|e| e.to_string())?;
            let paused = train_ingest::pause::is_paused(&dir);
            let by_model = s
                .aggregate(GroupBy::Model, None, None)
                .map_err(|e| e.to_string())?;
            let by_tool = s
                .aggregate(GroupBy::Tool, None, None)
                .map_err(|e| e.to_string())?;
            let used = s.used_bytes().map_err(|e| e.to_string())?;
            if json {
                let v = serde_json::json!({"totals": t, "paused": paused, "bytes": used,
                    "counters": counters.iter().cloned().collect::<std::collections::BTreeMap<_, _>>(),
                    "by_model": by_model, "by_tool": by_tool});
                println!(
                    "{}",
                    serde_json::to_string_pretty(&v).map_err(|e| e.to_string())?
                );
            } else {
                println!("coleta: {}", if paused { "PAUSADA" } else { "ativa" });
                println!("banco: {:.1} MiB", used as f64 / 1048576.0);
                println!(
                    "rastros={} observações={} sessões={} tokens={}/{} erros={} com taint={}",
                    t.traces,
                    t.observations,
                    t.sessions,
                    t.tok_in,
                    t.tok_out,
                    t.errors,
                    t.tainted_traces
                );
                for (k, v) in &counters {
                    println!("  {k} = {v}");
                }
                for a in by_model.iter().take(10) {
                    println!(
                        "  modelo {:<24} chamadas={} tok={}/{} média={:.0} ms",
                        a.key, a.count, a.tok_in, a.tok_out, a.avg_ms
                    );
                }
                for a in by_tool.iter().take(10) {
                    println!(
                        "  ferramenta {:<20} chamadas={} média={:.0} ms erros={}",
                        a.key, a.count, a.avg_ms, a.errors
                    );
                }
            }
        }
        Cmd::Export {
            format,
            out,
            include_content,
            limit,
            filter,
        } => {
            let s = open(&dir, true)?;
            let opts = ExportOptions {
                include_content,
                filter: filter.build()?,
                limit,
            };
            let fmt = match format {
                Fmt::Langfuse => Format::Langfuse,
                Fmt::Jsonl => Format::Jsonl,
            };
            let st = if out == "-" {
                let stdout = std::io::stdout();
                let mut w = BufWriter::new(stdout.lock());
                s.export_to(fmt, &opts, &mut w).map_err(|e| e.to_string())?
            } else {
                let f = train_store::paths::create_private_output(Path::new(&out))
                    .map_err(|e| e.to_string())?;
                let mut w = BufWriter::new(f);
                let st = s.export_to(fmt, &opts, &mut w).map_err(|e| e.to_string())?;
                w.flush().map_err(|e| e.to_string())?;
                st
            };
            eprintln!(
                "exportado: {} rastros, {} observações, {} pontuações, {} itens aprovados{}",
                st.traces,
                st.observations,
                st.scores,
                st.dataset_items,
                if include_content {
                    " (COM conteúdo bruto)"
                } else if st.dataset_items > 0 {
                    " (sem conteúdo, menos o texto dos itens aprovados, já limpo)"
                } else {
                    " (sem conteúdo)"
                }
            );
        }
        Cmd::Import { file, as_own } => {
            let bytes = read_capped(&file, train_store::interop::MAX_IMPORT_BYTES)?;
            let mut s = open(&dir, false)?;
            let opts = ImportOptions {
                trust: if as_own {
                    ImportTrust::AsOwn
                } else {
                    ImportTrust::External
                },
            };
            let st = s.import_bytes(&bytes, &opts).map_err(|e| e.to_string())?;
            println!(
                "importado: {} rastros, {} observações, {} pontuações, {} itens candidatos ({} ignorados){}{}{}",
                st.traces,
                st.observations,
                st.scores,
                st.dataset_items,
                st.skipped,
                if as_own { "" } else { "; marcados como externos (external:file)" },
                if st.sanitized > 0 {
                    format!("; {} valores inválidos em campos de identificação descartados", st.sanitized)
                } else {
                    String::new()
                },
                match st.unfinished {
                    0 => String::new(),
                    n => format!(
                        "; {n} {} antes de o turno terminar: o conteúdo fica escondido e é apagado em 24 h de receptor ligado",
                        if n == 1 { "rastro foi exportado" } else { "rastros foram exportados" }
                    ),
                }
            );
        }
        Cmd::Backup { dest } => {
            let s = open(&dir, true)?;
            s.backup_to(&dest).map_err(|e| e.to_string())?;
            println!("backup em {}", dest.display());
        }
        Cmd::Retention {
            cmd: RetentionCmd::Run { days, max_mb },
        } => {
            let mut s = open(&dir, false)?;
            if Config::unreadable(&dir) {
                return Err("config.json ilegível: nada é apagado por prazo até você salvar os ajustes no Kalango Train".into());
            }
            let mut p = Config::load(&dir).retention;
            if let Some(d) = days {
                p.max_age_days = d;
            }
            if let Some(m) = max_mb {
                p.max_bytes = if m == 0 { None } else { Some(m * 1024 * 1024) };
            }
            let r = s.run_retention(&p, now_ns()).map_err(|e| e.to_string())?;
            println!(
                "retenção: {} apagados por idade (> {} dias), {} por tamanho; {:.1} -> {:.1} MiB",
                r.deleted_by_age,
                p.max_age_days,
                r.deleted_by_size,
                r.bytes_before as f64 / 1048576.0,
                r.bytes_after as f64 / 1048576.0
            );
        }
        Cmd::Pause => {
            Store::open_with(&dir, StoreOptions::default()).map_err(|e| e.to_string())?;
            train_ingest::pause::set_paused(&dir, true).map_err(|e| e.to_string())?;
            println!("coleta pausada: o daemon descarta e conta; nada é gravado");
        }
        Cmd::Resume => {
            train_ingest::pause::set_paused(&dir, false).map_err(|e| e.to_string())?;
            println!("coleta retomada");
        }
        Cmd::Curadoria { cmd } => curate::run(&dir, cmd)?,
        Cmd::Treinar { retomar: Some(run), pasta, reserva, sem_gguf, .. } => cycle::resume(&dir, &run, pasta, reserva, !sem_gguf)?,
        Cmd::Treinar { trabalho, dados, epocas, comprimento, pasta, reserva, sem_gguf, .. } => {
            let pasta = pasta.ok_or("falta --pasta")?;
            let spec = match (trabalho, dados) {
                (Some(t), None) => cycle::job_from_file(&t)?,
                (None, Some(d)) => cycle::default_sft(&d, epocas, comprimento),
                _ => return Err("dê o arquivo do trabalho ou --dados (um dos dois)".into()),
            };
            cycle::train(&dir, spec, &pasta, reserva, !sem_gguf)?
        }
        Cmd::Remoto { backend, trabalho, dados, secao, saida } => {
            let spec = match (trabalho, dados) {
                (Some(t), None) => cycle::job_from_file(&t)?,
                (None, Some(d)) => cycle::default_sft(&d, 1.0, 512),
                _ => return Err("dê o arquivo do trabalho ou --dados (um dos dois)".into()),
            };
            cycle::remote(&backend, spec, secao.as_deref(), &saida)?;
        }
        Cmd::Ambiente { cmd } => setup::run(cmd)?,
        Cmd::Gguf { pasta, quant } => {
            cycle::export_gguf(&pasta, &quant)?;
        }
        Cmd::Perguntar { gguf, pergunta, ferramentas } => {
            cycle::ask(&gguf, &pergunta, ferramentas.as_deref())?;
        }
        Cmd::Modelos { registro, caminho, cmd } => {
            cycle::models(&dir, &registro.unwrap_or_else(cycle::default_registry), &caminho.unwrap_or_else(cycle::default_link), cmd)?
        }
        Cmd::Destilar { prompts, conjunto } => {
            let prompts = prompts.unwrap_or_else(|| train_eval::suites_dir().join("destilacao-1.jsonl"));
            cycle::distill(&dir, &prompts, &conjunto)?;
        }
        Cmd::Avaliar { suite, modelo, juiz, json } => {
            let suite = suite.unwrap_or_else(|| train_eval::suites_dir().join("ferramentas-1.jsonl"));
            let store_dir = juiz.is_some().then_some(dir.as_path());
            curate::evaluate(store_dir, &suite, modelo.as_deref(), juiz.as_deref(), json)?;
        }
    }
    Ok(())
}

fn read_capped(p: &Path, cap: u64) -> Result<Vec<u8>, String> {
    let f = std::fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let mut buf = Vec::new();
    f.take(cap + 1)
        .read_to_end(&mut buf)
        .map_err(|e| e.to_string())?;
    if buf.len() as u64 > cap {
        return Err(format!(
            "{} é grande demais (limite {} MiB)",
            p.display(),
            cap >> 20
        ));
    }
    Ok(buf)
}

/// Um arquivo pode ser uma requisição OTLP JSON, várias (uma por linha) ou protobuf.
fn parse_otlp(bytes: &[u8]) -> Result<Vec<ExportTraceServiceRequest>, String> {
    let first = bytes.iter().find(|b| !b.is_ascii_whitespace()).copied();
    if first == Some(b'{') {
        if let Ok(r) = decode_json(bytes) {
            return Ok(vec![r]);
        }
        let mut out = Vec::new();
        for l in bytes
            .split(|b| *b == b'\n')
            .filter(|l| !l.iter().all(u8::is_ascii_whitespace))
        {
            out.push(decode_json(l).map_err(|e| e.to_string())?);
        }
        if out.is_empty() {
            return Err("arquivo vazio".into());
        }
        return Ok(out);
    }
    decode_protobuf(bytes)
        .map(|r| vec![r])
        .map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    train_ingest::daemon::panics_without_text();
    let cli = Cli::parse();
    // Cano fechado (`kalango-train stats | head`): o padrão do Rust ignora SIGPIPE e `println!` entra em pânico.
    // Nos comandos de leitura volta ao padrão do Unix (o processo termina em silêncio). O daemon NÃO: ele precisa
    // de EPIPE nas escritas em conexões que o cliente fechou.
    if !matches!(cli.cmd, Cmd::Daemon { .. }) {
        // SAFETY: restaura a disposição padrão de SIGPIPE antes de qualquer outra thread existir.
        unsafe {
            libc::signal(libc::SIGPIPE, libc::SIG_DFL);
        }
    }
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("kalango-train: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{content_mode_notice, lang_is_portuguese, paste_line};
    use serde_json::json;

    #[test]
    fn a_content_mode_trace_says_personal_data_is_kept_and_where_to_change_it() {
        let n = content_mode_notice(&json!({"privacy_mode": "content"}), true).unwrap();
        assert!(n.contains("dados pessoais inclusive") && n.contains("curadoria") && n.contains("Só metadados"));
        let e = content_mode_notice(&json!({"privacy_mode": "content"}), false).unwrap();
        assert!(e.contains("personal data included") && e.contains("Only metadata"));
        assert_eq!(content_mode_notice(&json!({"privacy_mode": "metadata"}), true), None);
        assert_eq!(content_mode_notice(&json!({}), false), None);
    }

    #[test]
    fn the_paste_line_counts_in_the_persons_language_with_the_right_plural() {
        let one = json!({"paste_ranges": [[0, 4]]});
        let two = json!({"paste_ranges": [[0, 4], [9, 12]]});
        assert_eq!(paste_line(&one, true).as_deref(), Some("colado: 1 trecho"));
        assert_eq!(paste_line(&two, true).as_deref(), Some("colado: 2 trechos"));
        assert_eq!(paste_line(&one, false).as_deref(), Some("pasted: 1 passage"));
        assert_eq!(paste_line(&two, false).as_deref(), Some("pasted: 2 passages"));
        assert_eq!(paste_line(&json!({"paste_ranges": []}), true), None);
        assert_eq!(paste_line(&json!({}), true), None);
        let env = |pairs: &'static [(&'static str, &'static str)]| move |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string());
        assert!(lang_is_portuguese(env(&[("LANG", "pt_BR.UTF-8")])));
        assert!(!lang_is_portuguese(env(&[("LANGUAGE", "en_US"), ("LANG", "pt_BR.UTF-8")])));
        assert!(lang_is_portuguese(env(&[("LANGUAGE", ""), ("LC_ALL", "pt_PT.UTF-8")])));
        assert!(!lang_is_portuguese(env(&[("LANG", "de_DE.UTF-8")])));
        // (nothing set: Portuguese, the language of the rest of the CLI)
        assert!(lang_is_portuguese(env(&[("LANG", "C")])));
    }
}
