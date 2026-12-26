//! Treino › Trabalhos: the trainings of this computer, read from their own folders, with the ones that wait in the
//! window's queue on top. Nothing is written here.

use std::path::{Path, PathBuf};

use train_export::registry::Book;
use train_runner::run::{self, RunState};

use crate::cycle::{self, Paths};
use crate::i18n::{tr, trf};
use crate::monitor::{self, WindowNote};
use crate::queue;
use crate::vm::thousands;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Waiting,
    /// Left in the queue by a window that closed: it asks for the consent again.
    Asking,
    Training,
    Paused,
    Done,
    /// It ended by itself with a loss that is not a number: what came out is not to be trusted.
    Wrong,
    Failed,
    Cancelled,
    /// The trainer is gone and wrote no end.
    Lost,
}

/// Where a running training is.
#[derive(Clone, Debug, PartialEq)]
pub struct At {
    pub percent: u32,
    /// "Época 2 de 3 · restam ~38 min".
    pub text: String,
    /// "época 2 de 3".
    pub short: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct JobRow {
    /// Its folder, once it started.
    pub work: Option<PathBuf>,
    /// Its place in the queue, before that.
    pub waiting: Option<u64>,
    pub state: State,
    /// "DPO · LoRA".
    pub kind: String,
    pub base: String,
    /// "pref-v2 · v3" (the export's folder when it has no card).
    pub dataset: String,
    pub rows: Option<usize>,
    pub seconds: Option<u64>,
    pub result: String,
    pub started_ns: Option<i64>,
    pub consent_ns: Option<i64>,
    pub at: Option<At>,
    /// This window started it, so it can stop it.
    pub mine: bool,
    /// It stopped before its end and left a point to go on from.
    pub resume: Option<Resume>,
}

/// The newest point of a run that stopped. Its files are read only when the person asks to go on.
#[derive(Clone, Debug, PartialEq)]
pub struct Resume {
    pub step: u64,
    pub saved_ns: Option<i64>,
    /// Why the run stopped.
    pub why: String,
    pub no_memory: bool,
}

impl JobRow {
    pub fn id(&self) -> String {
        match (&self.work, self.waiting) {
            (Some(w), _) => monitor::dir_name(w),
            (_, Some(n)) => format!("fila-{n}"),
            _ => String::new(),
        }
    }

    pub fn active(&self) -> bool {
        matches!(self.state, State::Waiting | State::Asking | State::Training)
    }
}

fn kind_text(kind: &str, lora: bool) -> String {
    let k = kind.to_uppercase().replace('_', " ");
    if lora { format!("{k} · LoRA") } else { k }
}

/// The running ones first, then the queue in its order, then the past from the newest.
pub fn list(data_dir: &Path, p: &Paths) -> Vec<JobRow> {
    let book = cycle::read_book(p);
    let notes = monitor::notes(data_dir);
    let (mut running, mut past) = (Vec::new(), Vec::new());
    for (work, st) in monitor::runs(p) {
        let note = notes.get(&monitor::dir_name(&work)).cloned().unwrap_or_default();
        let r = row(&work, &st, &note, book.as_ref());
        if r.state == State::Training { running.push(r) } else { past.push(r) }
    }
    let waiting = queue::waiting().into_iter().map(|w| JobRow {
        work: None,
        waiting: Some(w.id),
        state: if w.consent_ns.is_some() { State::Waiting } else { State::Asking },
        kind: kind_text(&w.kind, w.lora.is_some()),
        base: w.base,
        dataset: w.export,
        rows: Some(w.rows),
        seconds: None,
        result: w.why,
        started_ns: None,
        consent_ns: w.consent_ns,
        at: None,
        mine: true,
        resume: None,
    });
    running.into_iter().chain(waiting).chain(past).collect()
}

fn row(work: &Path, st: &RunState, note: &WindowNote, book: Option<&Book>) -> JobRow {
    let (_, lora) = monitor::made_by(work).unwrap_or_default();
    let card = |k: &str| st.dataset.as_ref().map(|c| c[k].clone());
    let dataset = match (card("dataset").and_then(|v| v.as_str().map(str::to_owned)), card("version").and_then(|v| v.as_i64())) {
        (Some(d), Some(n)) if !d.is_empty() => format!("{d} · v{n}"),
        _ => st.train_path.parent().map(monitor::dir_name).unwrap_or_default(),
    };
    let state = match (st.running(), note.ended.as_deref(), st.success) {
        (true, ..) => State::Training,
        (_, Some("pausado"), _) => State::Paused,
        (_, Some(_), _) => State::Cancelled,
        (_, _, Some(true)) if note.unmade.is_some() => State::Failed,
        (_, _, Some(true)) if monitor::went_wrong(work) => State::Wrong,
        (_, _, Some(true)) => State::Done,
        (_, _, Some(false)) => State::Failed,
        _ => State::Lost,
    };
    let log = || run::log_tail(work, run::LOG, 256 * 1024).unwrap_or_default();
    let no_memory = state == State::Failed && ["CUDA out of memory", "OutOfMemoryError"].iter().any(|m| log().contains(m));
    let step = if matches!(state, State::Failed | State::Lost | State::Paused) { monitor::resumable(work) } else { None };
    // ended from outside (the watcher, a computer that went off) with a point to go on from: interrupted, not failed
    let state = if state == State::Failed && step.is_some() && !no_memory { State::Lost } else { state };
    let resume = step.map(|step| Resume {
        step,
        no_memory,
        saved_ns: run::last_checkpoint(work).filter(|c| c.1 == step).and_then(|c| modified_ns(&c.0)),
        why: match &st.problem {
            Some(p) => p.clone(),
            None if state == State::Paused => tr("paused by you").into(),
            None if no_memory => tr("out of GPU memory").into(),
            None => tr("The training stopped without finishing.").into(),
        },
    });
    let progress = matches!(state, State::Training | State::Lost).then(|| run::progress(&log())).flatten();
    let at = progress.as_ref().filter(|g| state == State::Training || g.done > 0).map(|g| {
        if state == State::Lost {
            let (done, total) = (thousands(g.done as i64), thousands(g.total as i64));
            return At {
                percent: g.percent(),
                text: trf("Stopped at step {n} of {total}", &[("n", done.clone()), ("total", total)]),
                short: trf("stopped at step {n}", &[("n", done)]),
            };
        }
        let all = st.epochs.ceil().max(1.0);
        let (mut text, short) = match g.epoch {
            Some(e) => {
                let args = [("n", format!("{:.0}", e.ceil().clamp(1.0, all))), ("total", format!("{all:.0}"))];
                (trf("Epoch {n} of {total}", &args), trf("epoch {n} of {total}", &args))
            }
            None => {
                let t = trf("step {done} of {total}", &[("done", thousands(g.done as i64)), ("total", thousands(g.total as i64))]);
                (t.clone(), t)
            }
        };
        if let Some(s) = g.remaining_s {
            text.push_str(" · ");
            text.push_str(&trf("~{time} left", &[("time", span(s))]));
        }
        At { percent: g.percent(), text, short }
    });
    let result = match state {
        State::Waiting | State::Asking => String::new(),
        State::Training => at.as_ref().map_or_else(|| tr("loading the model").to_owned(), |a| a.short.clone()),
        State::Paused => tr("paused by you").into(),
        State::Cancelled => tr("cancelled by you").into(),
        State::Lost => at.as_ref().map_or_else(|| tr("interrupted").to_owned(), |a| a.short.clone()),
        State::Failed if no_memory => tr("out of GPU memory").into(),
        State::Failed => note.unmade.as_ref().map_or_else(|| tr("see the end of the log").to_owned(), |why| trf("trained, but the model was not made: {why}", &[("why", why.clone())])),
        State::Done | State::Wrong => model_of(work, book).unwrap_or_else(|| tr("no model in the registry").into()),
    };
    let end = st.ended_ns.or_else(|| st.running().then(crate::vm::now_ns));
    JobRow {
        work: Some(work.to_path_buf()),
        waiting: None,
        state,
        kind: kind_text(&st.kind, lora.is_some()),
        base: monitor::base_of(work),
        dataset,
        rows: card("train").and_then(|v| v.as_u64()).map(|n| n as usize),
        seconds: end.map(|e| ((e - st.started_ns) / 1_000_000_000).max(0) as u64),
        result,
        started_ns: Some(st.started_ns),
        consent_ns: monitor::consent_ns(work),
        at,
        mine: monitor::is_mine(work),
        resume,
    }
}

fn modified_ns(p: &Path) -> Option<i64> {
    let at = std::fs::symlink_metadata(p).ok()?.modified().ok()?;
    at.duration_since(std::time::UNIX_EPOCH).ok().map(|d| d.as_nanos() as i64)
}

/// The model the run put in the registry, and where it is in its way to the agent.
fn model_of(work: &Path, book: Option<&Book>) -> Option<String> {
    let b = book?;
    let e = b.entries.iter().find(|e| e.notes.get("treino").and_then(|t| t.as_str()).is_some_and(|t| Path::new(t) == work))?;
    let name = b.display_name(&e.id)?;
    use train_export::registry::State as Model;
    Some(match e.state {
        _ if b.active == e.id => trf("{model}, the agent's model", &[("model", name)]),
        _ if e.archived => trf("{model}, archived", &[("model", name)]),
        Model::Candidate => trf("candidate {model}", &[("model", name)]),
        Model::Rejected => trf("{model}, rejected", &[("model", name)]),
        Model::Promoted | Model::Factory => trf("{model}, replaced by another", &[("model", name)]),
    })
}

/// "1 h 12 min", "38 min", "45 s".
pub fn span(s: u64) -> String {
    match s {
        0..=59 => format!("{s} s"),
        60..=3599 => format!("{} min", (s + 30) / 60),
        _ => format!("{} h {:02} min", s / 3600, s % 3600 / 60),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use train_export::registry::Registry;

    /// Each run says how it ended, by the model's name when it made one; the running one comes first.
    #[test]
    fn the_jobs_page_tells_how_each_run_ended() {
        let d = tempfile::tempdir().unwrap();
        let p = Paths { runs: d.path().join("treinos"), registry: d.path().join("registro"), link: d.path().join("agente.gguf") };
        std::fs::write(&p.link, b"GGUF fabrica").unwrap();
        let me = std::process::id();
        let alive = run::start_time(me).unwrap();
        let write = |name: &str, at: i64, success: Option<bool>, log: &str| {
            let w = p.runs.join(name);
            std::fs::create_dir_all(&w).unwrap();
            let st = RunState {
                kind: "sft".into(),
                epochs: 3.0,
                dataset: Some(json!({"dataset": "lembretes", "version": 2, "train": 40})),
                pid: me,
                pid_start: alive,
                started_ns: at * 1_000_000_000,
                ended_ns: success.map(|_| (at + 90) * 1_000_000_000),
                success,
                ..Default::default()
            };
            std::fs::write(w.join(run::STATE_FILE), serde_json::to_string(&st).unwrap()).unwrap();
            std::fs::write(w.join("treino.log"), log).unwrap();
            // as the runner writes it: quoted keys
            std::fs::write(w.join("trabalho.yaml"), "\"model_name\": \"LiquidAI/LFM3-1.7B\"\n\"peft_config\":\n  \"r\": 8\n").unwrap();
            w
        };
        write("rodando", 1, None, " 50%|█████     | 2/4 [00:03<01:30,  1.71s/it]\n{'loss': '1', 'epoch': '1.5'}\n");
        let done = write("feito", 5, Some(true), "");
        write("sem-memoria", 4, Some(false), "torch.OutOfMemoryError: CUDA out of memory\n");
        write("parado", 3, Some(false), "");
        write("sem-modelo", 2, Some(true), "");
        write("desandou", 0, Some(true), "{'loss': 'nan', 'epoch': '1.0'}\n{'train_runtime': '3', 'train_loss': '0.4'}\n");
        monitor::note(d.path(), &p.runs.join("parado"), |n| n.ended = Some("pausado".into())).unwrap();
        write("sem-disco", 1, Some(true), "");
        monitor::note(d.path(), &p.runs.join("sem-disco"), |n| n.unmade = Some("disco cheio".into())).unwrap();
        let mut reg = Registry::open(&p.registry, &p.link).unwrap();
        let c = d.path().join("c.gguf");
        std::fs::write(&c, b"GGUF um").unwrap();
        let id = reg.add_candidate(&c, "LiquidAI/LFM3-1.7B", json!({"treino": done})).unwrap();
        reg.set_name(&id, "lembretes-1").unwrap();

        let v = list(d.path(), &p);
        let seen: Vec<(String, State, &str)> = v.iter().map(|r| (r.id(), r.state, r.result.as_str())).collect();
        assert_eq!(
            seen,
            [
                ("rodando".to_owned(), State::Training, "epoch 2 of 3"),
                ("feito".to_owned(), State::Done, "candidate lembretes-1"),
                ("sem-memoria".to_owned(), State::Failed, "out of GPU memory"),
                ("parado".to_owned(), State::Paused, "paused by you"),
                ("sem-modelo".to_owned(), State::Done, "no model in the registry"),
                ("sem-disco".to_owned(), State::Failed, "trained, but the model was not made: disco cheio"),
                ("desandou".to_owned(), State::Wrong, "no model in the registry"),
            ]
        );
        assert_eq!((v[1].kind.as_str(), v[1].base.as_str(), v[1].dataset.as_str(), v[1].rows, v[1].seconds), ("SFT · LoRA", "LFM3-1.7B", "lembretes · v2", Some(40), Some(90)));
        // what became of the model since: never "candidate" for one that is not
        let file = p.registry.join("registro.json");
        let mut book: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        let mut now = |change: &dyn Fn(&mut serde_json::Value)| {
            change(&mut book);
            std::fs::write(&file, book.to_string()).unwrap();
            list(d.path(), &p)[1].result.clone()
        };
        assert_eq!(now(&|b| b["entries"][1]["state"] = json!("rejected")), "lembretes-1, rejected");
        assert_eq!(now(&|b| b["entries"][1]["archived"] = json!(true)), "lembretes-1, archived");
        assert_eq!(now(&|b| (b["entries"][1]["archived"], b["entries"][1]["state"]) = (json!(false), json!("promoted"))), "lembretes-1, replaced by another");
        assert_eq!(now(&|b| b["active"] = json!(id)), "lembretes-1, the agent's model");
        let at = v[0].at.as_ref().unwrap();
        assert_eq!((at.percent, at.text.as_str()), (50, "Epoch 2 of 3 · ~2 min left"));
        assert!(!v[0].mine);
    }

    #[test]
    fn spans_read_as_a_person_says_them() {
        assert_eq!([span(45), span(38 * 60), span(72 * 60), span(7440)], ["45 s", "38 min", "1 h 12 min", "2 h 04 min"]);
    }
}
