//! `kalango-train ambiente`: shows, installs, repairs and removes the environment that trains.

use std::io::{BufRead, Write};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use train_setup::install::{Event, Setup, Status, Step};

#[derive(clap::Subcommand)]
pub enum SetupCmd {
    /// Mostra o que está instalado, o que falta baixar, de onde, o espaço e as licenças; não baixa nada
    Ver {
        /// Lista a licença de cada parte
        #[arg(long)]
        licencas: bool,
    },
    /// Instala, ou conserta o que mudou: mostra o que vai baixar, pede o aceite e continua de onde parou
    Instalar,
    /// O mesmo que instalar: só busca o que falta ou mudou
    Reparar,
    /// Apaga o ambiente
    Remover {
        /// Apaga também o modelo base que o Kalango Train baixou; o que a pessoa baixou fica
        #[arg(long)]
        modelo: bool,
    },
}

fn gb(n: u64) -> String {
    format!("{:.1} GB", n as f64 / 1e9).replace('.', ",")
}

pub fn run(cmd: SetupCmd) -> Result<(), String> {
    let setup = Setup::system();
    match cmd {
        SetupCmd::Ver { licencas } => {
            show(&setup, licencas);
            Ok(())
        }
        SetupCmd::Instalar | SetupCmd::Reparar => install(&setup),
        SetupCmd::Remover { modelo } => {
            let kept = setup.remove(modelo).map_err(|e| e.to_string())?;
            if setup.status(false) == Status::Absent {
                println!("Ambiente de treino removido.");
            }
            for k in kept {
                println!("Ficou {}: {}.", k.path.display(), k.why);
            }
            Ok(())
        }
    }
}

fn show(setup: &Setup, licenses: bool) -> train_setup::install::Plan {
    let plan = setup.plan();
    match setup.status(false) {
        Status::Absent => println!("O ambiente de treino não está instalado."),
        Status::Ready => println!("O ambiente de treino está instalado em {}.", setup.root.display()),
        Status::Old => println!("O ambiente instalado é de outra versão do programa."),
        Status::Broken(f) => println!("{} arquivos do ambiente mudaram; o primeiro é {}.", f.len(), f[0]),
    }
    if plan.download() > 0 {
        println!("A baixar: {}, de", gb(plan.download()));
        for (host, n) in &plan.downloads {
            println!("  {host}: {}", gb(*n));
        }
        println!("Depois de instalado ocupa {}, e o modelo base {}.", gb(plan.installed), gb(plan.model));
        println!("Espaço: precisa de {} livres durante a instalação; há {}.", gb(plan.needed), gb(plan.free));
    }
    println!("Licenças: {} partes de código aberto; o modelo é da LiquidAI, com licença própria.", plan.licenses.len() - plan.nvidia.len());
    println!("Proprietárias da NVIDIA, que você aceita com ela: {}.", plan.nvidia.join(", "));
    if licenses {
        for (name, license) in &plan.licenses {
            println!("  {name}: {}", if license.is_empty() { "não declarada pelo pacote" } else { license });
        }
    }
    for b in &plan.blockers {
        println!("Impede a instalação: {b}.");
    }
    plan
}

fn install(setup: &Setup) -> Result<(), String> {
    let plan = show(setup, false);
    if let Some(b) = plan.blockers.first() {
        return Err(b.to_string());
    }
    if plan.download() == 0 && setup.status(true) == Status::Ready {
        println!("Está tudo certo: nada a fazer.");
        return Ok(());
    }
    // licences are accepted by a person, never by a script or an agent
    crate::person::require_person_at_terminal()?;
    print!("Digite \"aceito\" para baixar e aceitar as licenças: ");
    std::io::stdout().flush().ok();
    let mut line = String::new();
    std::io::stdin().lock().read_line(&mut line).map_err(|e| e.to_string())?;
    if line.trim() != "aceito" {
        return Err("não confirmado".into());
    }
    let who = train_core::person::login_name()?;
    let mut told = Instant::now();
    let mut say = |e: Event| match e {
        Event::Step(Step::Checking) => println!("Conferindo o que já existe..."),
        Event::Step(Step::Downloading) => println!("Baixando (Ctrl+C para; a próxima vez continua daqui)..."),
        Event::Step(Step::Installing) => println!("\nInstalando..."),
        Event::Step(Step::Proving) => println!("Treinando um modelo pequeno para conferir..."),
        Event::Stayed(kept) => kept.iter().for_each(|k| println!("Ficou {}: {}.", k.path.display(), k.why)),
        Event::Bytes { done, total } => {
            if done == total || told.elapsed() > Duration::from_millis(500) {
                told = Instant::now();
                print!("\r  {} de {}   ", gb(done), gb(total));
                std::io::stdout().flush().ok();
            }
        }
    };
    setup.install(&plan.accept(&who), &AtomicBool::new(false), &mut say).map_err(|e| e.to_string())?;
    println!("Pronto: o ambiente está instalado e treinou.");
    Ok(())
}
