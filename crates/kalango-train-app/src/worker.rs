//! The window's reader: one thread owns a **read-only** connection to the store (the daemon is the only writer of
//! traces) and answers the pages' requests in order, so a slow query never freezes the window. Answers come back to
//! the GTK main loop through an `async-channel`. When there is no database yet (nothing ever collected) every answer
//! says so and the pages show their first-use state.

use std::path::PathBuf;
use std::sync::mpsc;

use train_store::config::Config;
use train_store::{AggRow, Cursor, Store, TraceFilter};

use crate::daemon::{self, Status};
use crate::data::{self, Detail, GenRow, Overview, ScoreSeries, TracePage};

pub enum Req {
    Overview,
    Page {
        gen: u64,
        filter: Box<TraceFilter>,
        after: Option<Cursor>,
    },
    Detail {
        gen: u64,
        id: String,
    },
    Sessions,
    SessionTraces {
        id: String,
    },
    Generations {
        from_ns: i64,
    },
    Scores,
    FilterOptions,
    Curation,
    DatasetDetail { name: String },
    Rules,
}

/// Why a page could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReadError {
    /// No `train.db` in the data folder: nothing collected yet.
    NoStore,
    /// The store exists but could not be read (the message says why).
    Failed(String),
}

pub type Answer<T> = Result<T, ReadError>;

pub enum Resp {
    /// The store's overview, the receiver's state and the training cycle (runs, registry: files, not the store).
    Overview(Box<Answer<Overview>>, Status, Box<crate::cycle::CycleNow>),
    Page {
        gen: u64,
        append: bool,
        result: Answer<TracePage>,
    },
    Detail {
        gen: u64,
        result: Box<Answer<Option<Detail>>>,
    },
    Sessions(Answer<Vec<train_core::Session>>),
    SessionTraces {
        id: String,
        result: Answer<data::SessionTraces>,
    },
    Generations(Answer<Vec<GenRow>>),
    Scores(Answer<Vec<ScoreSeries>>),
    FilterOptions(Answer<(Vec<AggRow>, Vec<AggRow>)>),
    Curation(Answer<data::Curation>),
    DatasetDetail(Box<Answer<data::DatasetDetail>>),
    Rules(Box<train_store::rules::CollectionRules>),
}

#[derive(Clone)]
pub struct Worker {
    tx: mpsc::Sender<Req>,
}

impl Worker {
    pub fn start(data_dir: PathBuf) -> (Self, async_channel::Receiver<Resp>) {
        let (tx, rx) = mpsc::channel::<Req>();
        let (out_tx, out_rx) = async_channel::unbounded::<Resp>();
        std::thread::Builder::new()
            .name("train-leitor".into())
            .spawn(move || run(data_dir, rx, out_tx))
            .expect("thread do leitor");
        (Worker { tx }, out_rx)
    }

    pub fn send(&self, r: Req) {
        let _ = self.tx.send(r);
    }
}

fn wrap<T>(r: data::Result<T>) -> Answer<T> {
    r.map_err(ReadError::Failed)
}

fn open(dir: &std::path::Path) -> Answer<Store> {
    if !dir.join("train.db").exists() {
        return Err(ReadError::NoStore);
    }
    let mut o = Config::load(dir).store_options();
    o.read_only = true;
    Store::open_with(dir, o).map_err(|e| ReadError::Failed(e.to_string()))
}

fn run(dir: PathBuf, rx: mpsc::Receiver<Req>, out: async_channel::Sender<Resp>) {
    let mut store: Option<Store> = None;
    while let Ok(req) = rx.recv() {
        // a store that vanished (apagar tudo, a new database) is reopened on the next request
        if store.is_some() && !dir.join("train.db").exists() {
            store = None;
        }
        let mut open_err = ReadError::NoStore;
        if store.is_none() {
            match open(&dir) {
                Ok(s) => store = Some(s),
                Err(e) => open_err = e,
            }
        }
        let st: Answer<&Store> = store.as_ref().ok_or(open_err);
        let now = crate::vm::now_ns();
        let resp = match req {
            Req::Overview => {
                let status = daemon::status(&dir);
                let ov = st.and_then(|s| wrap(data::load_overview(s, &dir, now)));
                let cycle = crate::cycle::now(&dir, &crate::cycle::Paths::for_data(&dir));
                Resp::Overview(Box::new(ov), status, Box::new(cycle))
            }
            Req::Page { gen, filter, after } => Resp::Page {
                gen,
                append: after.is_some(),
                result: st.and_then(|s| wrap(data::load_page(s, &filter, 100, after))),
            },
            Req::Detail { gen, id } => Resp::Detail {
                gen,
                result: Box::new(st.and_then(|s| wrap(data::load_detail(s, &id)))),
            },
            Req::Sessions => Resp::Sessions(st.and_then(|s| wrap(data::load_sessions(s, 300)))),
            Req::SessionTraces { id } => Resp::SessionTraces {
                result: st.and_then(|s| wrap(data::load_session_traces(s, &id))),
                id,
            },
            Req::Generations { from_ns } => {
                Resp::Generations(st.and_then(|s| wrap(data::load_generations(s, from_ns, 500))))
            }
            Req::Scores => Resp::Scores(st.and_then(|s| wrap(data::load_scores(s, now, 7)))),
            Req::Rules => Resp::Rules(Box::new(Config::load(&dir).collection)),
            Req::Curation => Resp::Curation(st.and_then(|s| wrap(data::load_curation(s)))),
            Req::DatasetDetail { name } => Resp::DatasetDetail(Box::new(st.and_then(|s| wrap(data::load_dataset_detail(s, &name))))),
            Req::FilterOptions => {
                Resp::FilterOptions(st.and_then(|s| wrap(data::filter_options(s))))
            }
        };
        // a failure may mean the file changed under us (schema migration by the daemon): reopen next time
        if matches!(
            &resp,
            Resp::Page {
                result: Err(ReadError::Failed(_)),
                ..
            }
        ) {
            store = None;
        }
        if out.send_blocking(resp).is_err() {
            break;
        }
    }
}
