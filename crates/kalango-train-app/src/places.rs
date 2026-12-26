//! Every place that can hold the words of the person's items, in one list: what each one holds, and what is done there
//! when an item is withdrawn (its turn had a secret) and when she erases everything. `docs/INGEST.md` §4c tells the
//! same list to people, and a test compares the two. A new file with item text enters here first.
//!
//! The store withdraws by itself, in whatever process ingests. The rest is settled when the window opens and when she
//! erases everything: nothing of it can keep words between those moments, since the evaluations keep none and a run's
//! copy of its data ends with the run.

use std::path::Path;

/// What is done in a place; `None`: nothing to do, or nothing that can be done.
type Act = Option<fn(&Path) -> Result<(), String>>;

pub struct Place {
    /// Inside the data folder, as the document names it.
    pub path: &'static str,
    pub withdrawn: Act,
    pub erased: Act,
}

const fn nothing(path: &'static str) -> Place {
    Place { path, withdrawn: None, erased: None }
}

pub const PLACES: &[Place] = &[
    // the store takes the text out in the same transaction
    nothing("train.db"),
    Place { path: "avaliacoes/", withdrawn: Some(crate::evals::settle), erased: Some(crate::evals::forget_texts) },
    Place { path: "treinos/*/dados", withdrawn: Some(runs), erased: Some(runs) },
    // only what the trainer is known to print, and only the weights and their settings: `train_runner::kept`
    Place { path: "treinos/*/treino.log", withdrawn: Some(runs), erased: Some(runs) },
    Place { path: "treinos/*/casa", withdrawn: Some(runs), erased: Some(runs) },
    Place { path: "treinos/*/saidas", withdrawn: Some(runs), erased: Some(runs) },
    // out of reach: the text left the store already, or was learnt
    nothing("exportacoes/"),
    nothing("gguf/"),
    Place { path: "gguf/.exportando-*", withdrawn: Some(crate::export::sweep_left), erased: Some(crate::export::sweep_left) },
    Place { path: "$XDG_RUNTIME_DIR/kalango-train-portao-*", withdrawn: Some(temporary), erased: Some(temporary) },
    Place { path: "/tmp/kalango-train-gerador-*", withdrawn: Some(temporary), erased: Some(temporary) },
    // paths and settings, no item text
    nothing("fila.json"),
    nothing("treinos-janela.json"),
    nothing("treinos-fora.json"),
    nothing("pastas-exportando.json"),
];

/// What is left of trainings that are over: the same the end of each one does.
fn runs(data_dir: &Path) -> Result<(), String> {
    train_runner::run::sweep_all(data_dir).map_err(|e| e.to_string())
}

/// The temporary folders of dead programs of ours.
fn temporary(_: &Path) -> Result<(), String> {
    train_runner::files::sweep_dead(&train_export::promotion::runtime_base(), train_export::promotion::GATE_DIR);
    train_runner::files::sweep_dead(&std::env::temp_dir(), train_runner::remote::GENERATOR_DIR);
    Ok(())
}

/// Goes through every place: after a withdrawal, or after she erased everything. All are tried; the first error is told.
pub fn settle(data_dir: &Path, erased: bool) -> Result<(), String> {
    let mut end = Ok(());
    for p in PLACES {
        if let Some(f) = if erased { &p.erased } else { &p.withdrawn } {
            end = end.and(f(data_dir).map_err(|e| format!("{}: {e}", p.path)));
        }
    }
    end
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_document_names_every_place() {
        let doc = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/INGEST.md")).unwrap();
        let part = doc.split("### 4c.").nth(1).unwrap().split("\n## ").next().unwrap().split("\n### ").next().unwrap();
        for p in PLACES {
            assert!(part.contains(&format!("`{}`", p.path)), "{} is not in INGEST.md §4c", p.path);
        }
    }

    /// What older versions left behind goes away on opening: the words in the evaluations, and the data of a dead run.
    #[test]
    fn what_was_left_behind_is_settled() {
        let d = tempfile::tempdir().unwrap();
        let w = d.path().join("treinos/morto");
        let own = train_runner::own::Own::begin(&w).unwrap();
        own.make("dados").unwrap();
        own.make("saidas").unwrap();
        drop(own);
        // the program that made it is gone: the record names a process that is not there
        let record = w.join(train_runner::own::RECORD);
        let said = std::fs::read_to_string(&record).unwrap();
        let dead = |l: &str| if l.starts_with("processo ") { format!("processo {} 1\n", u32::MAX - 1) } else { format!("{l}\n") };
        std::fs::write(&record, said.lines().map(dead).collect::<String>()).unwrap();
        std::fs::create_dir_all(w.join("dados/treino")).unwrap();
        std::fs::write(w.join("dados/treino/train.jsonl"), "pêssego azul").unwrap();
        std::fs::create_dir_all(w.join("saidas/completions")).unwrap();
        std::fs::write(w.join("saidas/completions/1.parquet"), "pêssego azul").unwrap();
        std::fs::write(w.join("treino.log"), "pêssego azul\n{'loss': 0.25}\n").unwrap();
        std::fs::write(w.join("estado.json"), serde_json::to_string(&train_runner::run::RunState { pid: u32::MAX - 1, pid_start: 1, ..Default::default() }).unwrap()).unwrap();
        let old = serde_json::json!({"id": "1", "what": "frozen", "set": "s", "version": "v1", "model": "m", "sha256": "", "ts_ns": 1, "rounds": 3, "end": "done", "score": 0.5,
            "lines": [{"case": "#1", "category": "exact_args", "input": "pêssego azul", "expected": "luz(pêssego)", "answer": "luz(pêssego)", "pass": true}]});
        std::fs::create_dir_all(d.path().join("avaliacoes")).unwrap();
        std::fs::write(d.path().join("avaliacoes/1.json"), old.to_string()).unwrap();
        settle(d.path(), false).unwrap();
        assert!(w.exists() && !w.join("dados").exists() && !w.join("saidas/completions").exists());
        let log = std::fs::read_to_string(w.join("treino.log")).unwrap();
        assert!(!log.contains("pêssego") && log.contains("0.25"), "{log}");
        let left = std::fs::read_to_string(d.path().join("avaliacoes/1.json")).unwrap();
        assert!(!left.contains("pêssego") && left.contains("#1") && left.contains("0.5"), "{left}");
        // one that cannot be read may hold anything: it goes when she erases everything
        std::fs::write(d.path().join("avaliacoes/2.json"), "{pêssego").unwrap();
        settle(d.path(), true).unwrap();
        assert!(!d.path().join("avaliacoes/2.json").exists() && d.path().join("avaliacoes/1.json").exists());
    }
}
