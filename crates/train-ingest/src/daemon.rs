//! O laço do `kalango-traind`: receptor + gravador (thread única dona do armazém) + retenção periódica.

use crate::queue::BoundedQueue;
use crate::server::{accept_loop, bind_socket, Job, ServerConfig, Shared};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use train_store::config::Config;
use train_store::live::{Over, SWEEP_BATCH};
use train_store::{Store, StoreOptions};

#[derive(Clone, Debug)]
pub struct DaemonConfig {
    pub server: ServerConfig,
    pub store_options: StoreOptions,
    /// Intervalo da retenção automática (0 = desligada).
    pub retention_every: Duration,
    /// Intervalo da gravação dos contadores no banco (padrão 1 s; os testes usam 1 ms para provocar corridas).
    pub counters_flush_every: Duration,
    /// How often the running traces are checked for a process that died (default 10 s).
    pub sweep_every: Duration,
    /// How long the receiver runs before it may interrupt any trace (default 60 s): the senders that were waiting for it
    /// have the time to deliver.
    pub sweep_after: Duration,
    /// Takes the personal data out of the prompt texts the agent reports: they go to a registry the person reads and
    /// edits. Without it they are not kept (the scrubber is above this crate).
    pub scrub_prompt: Option<fn(&str) -> String>,
}

impl DaemonConfig {
    pub fn new(socket_path: PathBuf, data_dir: PathBuf) -> Self {
        let store_options = Config::load(&data_dir).store_options();
        Self {
            server: ServerConfig::new(socket_path, data_dir),
            store_options,
            retention_every: Duration::from_secs(6 * 3600),
            counters_flush_every: Duration::from_secs(1),
            sweep_every: Duration::from_secs(10),
            sweep_after: Duration::from_secs(60),
            scrub_prompt: None,
        }
    }
}

pub struct Running {
    shared: Arc<Shared>,
    accept: Option<JoinHandle<()>>,
    writer: Option<JoinHandle<()>>,
    /// The socket made here: another one with the name is not deleted.
    socket: Option<(u64, u64)>,
}

/// Which socket has the name.
fn socket_id(p: &std::path::Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    let m = std::fs::symlink_metadata(p).ok()?;
    m.file_type().is_socket().then(|| (m.dev(), m.ino()))
}

impl Running {
    pub fn shared(&self) -> &Arc<Shared> {
        &self.shared
    }

    pub fn socket_path(&self) -> &std::path::Path {
        &self.shared.cfg.socket_path
    }

    /// Fila vazia e nada em gravação.
    pub fn is_idle(&self) -> bool {
        self.shared.queue.is_idle()
    }

    pub fn wait_idle(&self, timeout: Duration) -> bool {
        let t = Instant::now();
        while t.elapsed() < timeout {
            if self.is_idle() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        self.is_idle()
    }

    /// Para de aceitar, grava o que restou na fila e encerra.
    pub fn shutdown(mut self) {
        self.stop();
    }

    fn stop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        if let Some(h) = self.accept.take() {
            let _ = h.join();
        }
        let t = Instant::now();
        while self.shared.active.load(Ordering::Acquire) > 0 && t.elapsed() < Duration::from_secs(2)
        {
            std::thread::sleep(Duration::from_millis(10));
        }
        self.shared.queue.close();
        if let Some(h) = self.writer.take() {
            let _ = h.join();
        }
        if self.socket.is_some() && self.socket == socket_id(&self.shared.cfg.socket_path) {
            let _ = std::fs::remove_file(&self.shared.cfg.socket_path);
        }
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        if self.accept.is_some() || self.writer.is_some() {
            self.stop();
        }
    }
}

/// Abre o armazém, liga o socket e dispara os threads. Falha se o armazém ou o socket não puderem ser abertos.
pub fn start(cfg: DaemonConfig) -> Result<Running, String> {
    train_store::paths::ensure_private_dir(&cfg.server.data_dir).map_err(|e| e.to_string())?;
    let store = Store::open_with(&cfg.server.data_dir, cfg.store_options.clone())
        .map_err(|e| e.to_string())?;
    let listener = bind_socket(&cfg.server.socket_path)
        .map_err(|e| format!("socket {}: {e}", cfg.server.socket_path.display()))?;
    let socket = socket_id(&cfg.server.socket_path);
    let mut server = cfg.server.clone();
    server.norm.ids = store.ids().ok();
    let shared = Arc::new(Shared::new(server));

    let sh = Arc::clone(&shared);
    let accept = std::thread::Builder::new()
        .name("traind-accept".into())
        .spawn(move || accept_loop(listener, sh))
        .map_err(|e| e.to_string())?;

    let sh = Arc::clone(&shared);
    let every = cfg.retention_every;
    let flush_every = cfg.counters_flush_every;
    let sweeper = Sweeper::new(cfg.sweep_every, cfg.sweep_after);
    let scrub = cfg.scrub_prompt;
    let data_dir = cfg.server.data_dir.clone();
    let writer = std::thread::Builder::new()
        .name("traind-writer".into())
        .spawn(move || writer_loop(store, sh, every, flush_every, sweeper, data_dir, scrub))
        .map_err(|e| e.to_string())?;
    Ok(Running {
        shared,
        accept: Some(accept),
        writer: Some(writer),
        socket,
    })
}

/// Closes the traces whose process died or went silent, a piece at a time between the batches. A trace is found in one
/// round and closed in a later one, after everything the queue had when it was found was written: the end of its turn may
/// have been there.
struct Sweeper {
    every: Duration,
    after: Duration,
    started: Instant,
    ticked: Instant,
    saved: Instant,
    last: Option<Instant>,
    /// Found, and where the queue was then.
    over: Vec<Over>,
    mark: u64,
    /// The last round had more to erase than fits in one.
    erasing: bool,
}

impl Sweeper {
    fn new(every: Duration, after: Duration) -> Self {
        let now = Instant::now();
        Self {
            every,
            after,
            started: now,
            ticked: now,
            saved: now,
            last: None,
            over: Vec::new(),
            mark: 0,
            erasing: false,
        }
    }

    /// Gives the store the time that went by since the last call.
    fn tick(&mut self, store: &mut Store) {
        let now = Instant::now();
        store.advance_run_clock(now - self.ticked);
        self.ticked = now;
    }

    fn run(&mut self, store: &mut Store, queue: &BoundedQueue<Job>) -> train_store::Result<()> {
        self.tick(store);
        if self.saved.elapsed() >= Duration::from_secs(60) {
            self.saved = Instant::now();
            store.save_run_clock()?;
            store.empty_wal()?;
        }
        if self.started.elapsed() < self.after {
            return Ok(());
        }
        let due = self.last.is_none_or(|t| t.elapsed() >= self.every);
        if self.erasing || due {
            self.erasing = store.erase_held()? == SWEEP_BATCH;
        }
        if !self.over.is_empty() {
            // a whole round later, too: what a process sent just before it died may still be on its way to the queue
            if due && queue.reached(self.mark) {
                let rest = self.over.split_off(self.over.len().min(SWEEP_BATCH));
                let batch = std::mem::replace(&mut self.over, rest);
                store.close_over(&batch)?;
                if self.over.is_empty() {
                    self.last = Some(Instant::now());
                }
            }
        } else if due {
            self.mark = queue.mark();
            self.over = store.find_over()?;
            self.last = Some(Instant::now());
        }
        Ok(())
    }
}

fn writer_loop(
    mut store: Store,
    sh: Arc<Shared>,
    retention_every: Duration,
    flush_every: Duration,
    mut sweeper: Sweeper,
    data_dir: PathBuf,
    scrub_prompt: Option<fn(&str) -> String>,
) {
    let mut flushed: std::collections::HashMap<&'static str, u64> =
        std::collections::HashMap::new();
    let mut last_flush = Instant::now();
    let mut last_retention = Instant::now();
    let mut first = true;
    loop {
        let jobs = sh.queue.pop_batch(2000, Duration::from_millis(200));
        if jobs.is_empty() {
            // Só encerra quando a fila foi FECHADA (depois que as conexões em andamento terminaram) e está vazia:
            // o simples pedido de desligamento ainda pode ter requisições sendo respondidas.
            if sh.queue.is_closed() && sh.queue.is_empty() {
                break;
            }
        } else {
            let mut items = Vec::new();
            let mut scores = Vec::new();
            let mut prompts = Vec::new();
            let mut senders = Vec::with_capacity(jobs.len());
            for Job {
                items: i,
                scores: s,
                prompts: p,
                emitter,
            } in jobs
            {
                items.extend(i);
                scores.extend(s);
                prompts.extend(p);
                senders.push((items.len(), emitter));
            }
            sweeper.tick(&mut store);
            match store.ingest_from(&items, &scores, &senders) {
                Ok(o) => {
                    sh.counters
                        .stored_observations
                        .fetch_add(o.observations as u64, Ordering::Relaxed);
                    sh.counters
                        .rejected_items
                        .fetch_add(o.rejected as u64, Ordering::Relaxed);
                }
                Err(e) => {
                    sh.counters.write_errors.fetch_add(1, Ordering::Relaxed);
                    eprintln!("kalango-traind: erro ao gravar o lote: {e}");
                }
            }
            if let Some(scrub) = scrub_prompt.filter(|_| !prompts.is_empty()) {
                match store.save_reported_prompts(&prompts, &scrub) {
                    Ok(o) => {
                        sh.counters
                            .scrub_failures
                            .fetch_add(o.failed as u64, Ordering::Relaxed);
                    }
                    Err(e) => {
                        sh.counters.write_errors.fetch_add(1, Ordering::Relaxed);
                        eprintln!("kalango-traind: erro ao gravar os prompts: {e}");
                    }
                }
            }
            sh.queue.finish();
        }
        if let Err(e) = store.settle_secrets() {
            eprintln!("kalango-traind: erro ao limpar um turno com segredo: {e}");
        }
        if last_flush.elapsed() >= flush_every {
            flush_counters(&store, &sh, &mut flushed);
            last_flush = Instant::now();
        }
        if let Err(e) = sweeper.run(&mut store, &sh.queue) {
            eprintln!("kalango-traind: erro ao fechar rastros interrompidos: {e}");
        }
        if !retention_every.is_zero()
            && (first || last_retention.elapsed() >= retention_every)
            && sh.queue.is_empty()
        {
            first = false;
            last_retention = Instant::now();
            match store.run_retention_of(&data_dir, train_core::time::now_ns()) {
                Ok(Some(_)) => {}
                Ok(None) => eprintln!("kalango-traind: config.json ilegível: nada é apagado por prazo até a pessoa salvar os ajustes"),
                Err(e) => eprintln!("kalango-traind: erro na retenção: {e}"),
            }
        }
    }
    sweeper.tick(&mut store);
    if let Err(e) = store.save_run_clock() {
        eprintln!("kalango-traind: erro ao gravar o tempo ligado: {e}");
    }
    // gravação final dos contadores, depois de tudo (fila fechada: ninguém mais incrementa)
    flush_counters(&store, &sh, &mut flushed);
}

/// A panic says only where it was. The usual message can quote the text being handled, and it goes to the journal.
pub fn panics_without_text() {
    std::panic::set_hook(Box::new(|p| {
        let at = p.location().map(ToString::to_string).unwrap_or_default();
        eprintln!("kalango-train: falha interna em {at}");
    }));
}

/// Counter (total and per day): traces that lost a span because the queue was full.
pub const DROPPED_TRACES: &str = "dropped_traces";

/// Grava no banco o que os contadores ganharam desde a última gravação. Tira **um único** instantâneo e grava
/// exatamente ele: o que entrar depois fica para a próxima rodada (nunca se perde nem se conta duas vezes).
fn flush_counters(
    store: &Store,
    sh: &Shared,
    flushed: &mut std::collections::HashMap<&'static str, u64>,
) {
    let mut snap = sh.counters.snapshot();
    snap.push(("dropped", sh.queue.dropped()));
    snap.push((DROPPED_TRACES, sh.dropped_traces.load(Ordering::Relaxed)));
    let deltas: Vec<(&str, i64)> = snap
        .iter()
        .filter_map(|(k, v)| {
            let prev = flushed.get(k).copied().unwrap_or(0);
            (*v > prev).then(|| (*k, (*v - prev) as i64))
        })
        .collect();
    if deltas.is_empty() {
        return;
    }
    if store.add_counters(&deltas).is_ok() {
        // the drops of each local day too ("31 descartes hoje"): this runs every second, so the day is the right one
        let today: Vec<(&str, i64)> = deltas
            .iter()
            .filter(|(k, _)| matches!(*k, DROPPED_TRACES | "dropped"))
            .copied()
            .collect();
        if !today.is_empty() {
            let date = train_store::day::local_date(train_core::time::now_ns());
            if let Err(e) = store.add_daily_counters(date, &today) {
                eprintln!("kalango-traind: erro nos contadores do dia: {e}");
            }
        }
        for (k, v) in snap {
            flushed.insert(k, v);
        }
    }
}

/// Avisa o systemd (`READY=1`, `STOPPING=1`…) se `NOTIFY_SOCKET` estiver definido. Sem ele, não faz nada.
pub fn sd_notify(state: &str) {
    use std::os::linux::net::SocketAddrExt;
    use std::os::unix::net::{SocketAddr, UnixDatagram};
    let Some(path) = std::env::var_os("NOTIFY_SOCKET").filter(|p| !p.is_empty()) else {
        return;
    };
    let Ok(sock) = UnixDatagram::unbound() else {
        return;
    };
    let bytes = std::os::unix::ffi::OsStrExt::as_bytes(path.as_os_str());
    let _ = if let Some(name) = bytes.strip_prefix(b"@") {
        SocketAddr::from_abstract_name(name).and_then(|a| sock.send_to_addr(state.as_bytes(), &a))
    } else {
        sock.send_to(state.as_bytes(), std::path::Path::new(&path))
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use train_core::{ObsKind, Observation, SpanId, SpanState, TraceId};
    use train_store::{Emitter, IngestObs, RunState, TraceFields};

    fn job() -> Job {
        Job {
            items: vec![],
            scores: vec![],
            prompts: vec![],
            emitter: None,
        }
    }
    /// The root of a turn, open, from a process that cannot exist.
    fn dead_turn(store: &mut Store) -> TraceId {
        let id = TraceId::from_slice(&[1; 16]).unwrap();
        let mut o = Observation::new(id, SpanId::from_slice(&[1; 8]).unwrap(), ObsKind::Span, "kalango.turn");
        o.state = SpanState::Open;
        let root = Some(TraceFields::default());
        let who = Some(Emitter { pid: 1, start: 0 });
        store.ingest_from(&[IngestObs { obs: o, root }], &[], &[(1, who)]).unwrap();
        id
    }
    fn written(store: &Store) -> RunState {
        let n = store.conn().query_row("SELECT run_state FROM traces", [], |r| r.get(0)).unwrap();
        RunState::from_code(n)
    }

    #[test]
    fn nothing_is_interrupted_before_the_queue_gave_what_it_had() {
        let d = tempfile::tempdir().unwrap();
        let mut store = Store::open(&d.path().join("d")).unwrap();
        dead_turn(&mut store);
        let queue = BoundedQueue::new(100);
        queue.push(job(), 1);
        let mut sweeper = Sweeper::new(Duration::ZERO, Duration::ZERO);
        for _ in 0..3 {
            sweeper.run(&mut store, &queue).unwrap();
            assert_eq!(written(&store), RunState::Running, "the end of the turn may be in the queue");
        }
        assert_eq!(queue.pop_batch(10, Duration::ZERO).len(), 1);
        // what came after it was found does not matter
        queue.push(job(), 1);
        sweeper.run(&mut store, &queue).unwrap();
        assert_eq!(written(&store), RunState::Interrupted);
    }

    #[test]
    fn nothing_is_interrupted_right_after_the_start() {
        let d = tempfile::tempdir().unwrap();
        let mut store = Store::open(&d.path().join("d")).unwrap();
        dead_turn(&mut store);
        let queue = BoundedQueue::new(100);
        let mut sweeper = Sweeper::new(Duration::ZERO, Duration::from_millis(80));
        while sweeper.started.elapsed() < Duration::from_millis(60) {
            sweeper.run(&mut store, &queue).unwrap();
            if sweeper.started.elapsed() < Duration::from_millis(80) {
                assert_eq!(written(&store), RunState::Running);
            }
        }
        std::thread::sleep(Duration::from_millis(30));
        (0..2).for_each(|_| sweeper.run(&mut store, &queue).unwrap());
        assert_eq!(written(&store), RunState::Interrupted);
        assert_eq!(DaemonConfig::new("s".into(), d.path().into()).sweep_after, Duration::from_secs(60));
    }

    #[test]
    fn a_dropped_item_also_leaves_the_queue() {
        let q = BoundedQueue::new(1);
        q.push(1, 1);
        let mark = q.mark();
        assert!(!q.reached(mark));
        q.push(2, 1);
        assert!(q.reached(mark));
    }
}
