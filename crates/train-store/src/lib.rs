//! Armazém SQLite embutido do Kalango Train (rusqlite com SQLite empacotado, WAL, FTS5).
//!
//! Arquivos em `$XDG_DATA_HOME/kalango/train` (pasta 0700, arquivos 0600). Veja [`paths`].

pub mod config;
pub mod day;
pub mod ids;
pub mod interop;
pub mod items;
pub mod live;
pub mod paths;
pub mod query;
pub mod registry;
mod roots;
pub mod retention;
pub mod rules;
pub mod schema;
pub mod validate;
pub mod verdicts;
mod withhold;
pub mod write;

use rusqlite::{params, Connection, OpenFlags};
use std::path::{Path, PathBuf};

pub use live::{Emitter, RunState};
pub use query::*;
pub use retention::{RetentionPolicy, RetentionReport};
pub use verdicts::VerdictRow;
pub use write::{IngestObs, IngestOutcome, TraceFields};

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("sqlite: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("e/s: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Invalid(String),
    #[error(
        "a pasta {0} pertence a outro usuário ou tem permissões inseguras que não pude corrigir"
    )]
    Insecure(PathBuf),
    #[error(
        "a pasta {0} não é segura para receber o arquivo (link simbólico, de outro dono, gravável por outros ou por um grupo que não é só seu); use uma pasta sua sem escrita de grupo (chmod g-w) ou 0700"
    )]
    UnsafeOutputDir(PathBuf),
    #[error("{0}")]
    Refused(registry::Refused),
    #[error("a versão selada {0} não confere com o seu selo (conteúdo mudou): recusada")]
    Tampered(i64),
    #[error("banco mais novo que este programa (versão {found}, suporto até {supported})")]
    TooNew { found: i64, supported: i64 },
    #[error("o banco precisa ser atualizado: abra o Kalango Train ({0})")]
    Outdated(Box<StoreError>),
}

pub type Result<T> = std::result::Result<T, StoreError>;

#[derive(Clone, Debug, Default)]
pub struct StoreOptions {
    /// Indexa o conteúdo (entradas/saídas) no FTS. Desligado por padrão (plano, seção 4).
    pub index_content: bool,
    pub read_only: bool,
}

pub struct Store {
    pub(crate) conn: Connection,
    pub(crate) path: PathBuf,
    pub(crate) opts: StoreOptions,
    /// How long the receiver has been running, over all its runs (`receiver_clock`).
    pub(crate) run_ns: i64,
    /// Turns that had a secret, said by a batch that could not be written (with the start of the span that said it).
    pub(crate) secrets: std::collections::HashMap<train_core::TraceId, i64>,
}

impl Store {
    /// Abre (criando se preciso) o banco em `dir/train.db`. `dir` é criada com 0700.
    pub fn open(dir: &Path) -> Result<Self> {
        Self::open_with(dir, StoreOptions::default())
    }

    pub fn open_with(dir: &Path, mut opts: StoreOptions) -> Result<Self> {
        paths::ensure_private_dir(dir)?;
        // the person chose it for this folder, whoever opens it
        opts.index_content |= config::Config::load(dir).index_content;
        let path = dir.join("train.db");
        if opts.read_only {
            update_first(dir, &path, &opts)?;
            let conn = Connection::open_with_flags(&path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
            conn.busy_timeout(std::time::Duration::from_secs(5))?;
            let run_ns = run_clock(&conn)?;
            return Ok(Self { conn, path, opts, run_ns, secrets: Default::default() });
        }
        paths::create_private_file(&path)?;
        let conn = Connection::open_with_flags(
            &path,
            OpenFlags::SQLITE_OPEN_READ_WRITE
                | OpenFlags::SQLITE_OPEN_CREATE
                | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        // one batch uses more statements than the default 16: below that they would be prepared again at every batch
        conn.set_prepared_statement_cache_capacity(64);
        let mut s = Self { conn, path, opts, run_ns: 0, secrets: Default::default() };
        s.configure_and_migrate()?;
        s.run_ns = run_clock(&s.conn)?;
        Ok(s)
    }

    fn configure_and_migrate(&mut self) -> Result<()> {
        let version: i64 = self
            .conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))?;
        let supported = schema::MIGRATIONS.len() as i64;
        if version > supported {
            return Err(StoreError::TooNew {
                found: version,
                supported,
            });
        }
        if version == 0 {
            // só tem efeito antes de existir qualquer tabela
            self.conn.pragma_update(None, "auto_vacuum", 2)?;
        }
        self.wal_mode()?;
        self.conn.pragma_update(None, "synchronous", "NORMAL")?;
        self.conn.pragma_update(None, "foreign_keys", true)?;
        self.conn.pragma_update(None, "temp_store", "MEMORY")?;
        self.conn.pragma_update(None, "cache_size", -32768)?;
        // what is deleted or replaced is overwritten with zeros, not only unlinked
        self.conn.pragma_update(None, "secure_delete", true)?;
        schema::know_rules(&self.conn)?;
        if version < supported {
            self.migrate(supported)?;
        }
        self.adopt_unsaid()?;
        self.do_chores();
        // WAL e shm herdam o modo do arquivo principal; reforça para o caso de já existirem.
        paths::chmod_private_siblings(&self.path);
        Ok(())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn schema_version(&self) -> Result<i64> {
        Ok(self
            .conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))?)
    }

    /// Bytes em uso (páginas não livres).
    pub fn used_bytes(&self) -> Result<u64> {
        let pc: i64 = self.conn.query_row("PRAGMA page_count", [], |r| r.get(0))?;
        let fl: i64 = self
            .conn
            .query_row("PRAGMA freelist_count", [], |r| r.get(0))?;
        let ps: i64 = self.conn.query_row("PRAGMA page_size", [], |r| r.get(0))?;
        Ok(((pc - fl).max(0) * ps) as u64)
    }

    /// Soma `delta` aos contadores (ingestão, descartes…). Cria se não existir.
    pub fn add_counters(&self, deltas: &[(&str, i64)]) -> Result<()> {
        let mut st = self.conn.prepare_cached(
            "INSERT INTO counters(name,value) VALUES(?1,?2) ON CONFLICT(name) DO UPDATE SET value=value+excluded.value",
        )?;
        for (k, v) in deltas {
            if *v != 0 {
                st.execute(params![k, v])?;
            }
        }
        Ok(())
    }

    pub fn counters(&self) -> Result<Vec<(String, i64)>> {
        let mut st = self
            .conn
            .prepare("SELECT name,value FROM counters ORDER BY name")?;
        let rows = st.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub fn counter(&self, name: &str) -> Result<i64> {
        Ok(self
            .conn
            .query_row("SELECT value FROM counters WHERE name=?1", [name], |r| {
                r.get(0)
            })
            .unwrap_or(0))
    }

    /// Two processes may create the same base at once: the change to WAL does not wait for the other one by itself.
    fn wal_mode(&self) -> Result<()> {
        let start = std::time::Instant::now();
        loop {
            match self.conn.pragma_update(None, "journal_mode", "WAL") {
                Err(e)
                    if e.sqlite_error_code() == Some(rusqlite::ErrorCode::DatabaseBusy)
                        && start.elapsed() < std::time::Duration::from_secs(30) =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                r => return Ok(r?),
            }
        }
    }

    /// Spans somebody wrote without saying where they are, so by the rules of before: cleaned as the migration would have.
    fn adopt_unsaid(&mut self) -> Result<()> {
        let index_content = self.opts.index_content;
        let unsaid = format!("SELECT 1 FROM observations WHERE outside={}", roots::UNSAID);
        if !self.conn.prepare(&unsaid)?.exists([])? {
            return Ok(());
        }
        let tx = self.conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        roots::adopt(&tx, index_content)?;
        tx.execute("INSERT OR IGNORE INTO chores VALUES('wal')", [])?;
        tx.commit()?;
        Ok(())
    }

    /// Each step in its own transaction, that first looks at where the base is: another process may be migrating it too.
    /// Whoever comes second waits (a large base takes minutes) and finds it done.
    fn migrate(&mut self, supported: i64) -> Result<()> {
        self.conn.busy_timeout(MIGRATION_WAIT)?;
        let index_content = self.opts.index_content;
        for (i, sql) in schema::MIGRATIONS.iter().enumerate() {
            let n = i as i64 + 1;
            let tx = self
                .conn
                .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let at: i64 = tx.query_row("PRAGMA user_version", [], |r| r.get(0))?;
            if at > supported {
                return Err(StoreError::TooNew { found: at, supported });
            }
            if at >= n {
                continue;
            }
            if n == schema::WITHHELD || n == schema::ROOTS {
                schema::add_outside(&tx)?;
            }
            tx.execute_batch(sql)?;
            if n == schema::WITHHELD {
                withhold::clear_old(&tx, index_content)?;
            }
            if n == schema::CLEAN {
                items::hash_sealed(&tx)?;
                tx.execute_batch(schema::SEAL_ITEMS_FINAL)?;
            }
            if n == schema::ROOTS {
                roots::adopt(&tx, index_content)?;
                // the words of every earlier version of a line leave the segments of the index
                tx.execute("INSERT INTO trace_fts(trace_fts) VALUES('rebuild')", [])?;
                schema::only_new_writers(&tx)?;
            }
            tx.pragma_update(None, "user_version", n)?;
            tx.commit()?;
        }
        self.conn.busy_timeout(WAIT)?;
        Ok(())
    }

    /// What is left of the migration: the file written again (the bases from before have old copies of texts in the unused
    /// parts of their pages) and the WAL emptied. Without the disk for it, or with a reader in the way, the base works
    /// and the next opening tries again. The receiver also tries the WAL from time to time.
    fn do_chores(&self) {
        let _ = self.chores();
    }

    fn chores(&self) -> Result<()> {
        let waiting = |name: &str| -> Result<bool> {
            Ok(self.conn.prepare_cached("SELECT 1 FROM chores WHERE name=?1")?.exists([name])?)
        };
        if waiting("vacuum")? {
            self.conn.busy_timeout(MIGRATION_WAIT)?;
            let r = (|| -> Result<()> {
                // the other process may be at it: wait for its turn to end, and look again
                self.conn.execute_batch("BEGIN IMMEDIATE; COMMIT;")?;
                if waiting("vacuum")? {
                    self.conn.execute_batch("VACUUM; DELETE FROM chores WHERE name='vacuum';")?;
                }
                Ok(())
            })();
            self.conn.busy_timeout(WAIT)?;
            r?;
        }
        self.empty_wal()
    }

    /// Empties the WAL when the migration still has old pages in it.
    pub fn empty_wal(&self) -> Result<()> {
        let left = "SELECT 1 FROM chores WHERE name='wal' AND NOT EXISTS(SELECT 1 FROM chores WHERE name='vacuum')";
        if self.conn.prepare_cached(left)?.exists([])? {
            // whoever reads now may go on: there is a next time
            self.conn.busy_timeout(std::time::Duration::from_millis(200))?;
            let busy = self
                .conn
                .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| r.get::<_, i64>(0));
            self.conn.busy_timeout(WAIT)?;
            if busy? == 0 {
                self.conn.execute("DELETE FROM chores WHERE name='wal'", [])?;
            }
        }
        Ok(())
    }

    /// Cópia consistente do banco (`VACUUM INTO`). O destino nasce com 0600 (pré-criado sem seguir links, em pasta
    /// que só nós escrevemos); recusa sobrescrever, links simbólicos e pastas gravíveis por outros.
    pub fn backup_to(&self, dest: &Path) -> Result<()> {
        if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
            if !parent.exists() {
                paths::ensure_private_dir(parent)?;
            }
        }
        // SQLite aceita um arquivo existente e vazio como destino de VACUUM INTO.
        drop(paths::create_private_output(dest)?);
        match self
            .conn
            .execute("VACUUM INTO ?1", [dest.to_string_lossy().as_ref()])
        {
            Ok(_) => {
                paths::set_mode(dest, 0o600)?;
                Ok(())
            }
            Err(e) => {
                let _ = std::fs::remove_file(dest);
                Err(e.into())
            }
        }
    }

    /// Verifica a integridade (`PRAGMA integrity_check`).
    pub fn integrity_check(&self) -> Result<bool> {
        let r: String = self
            .conn
            .query_row("PRAGMA integrity_check", [], |r| r.get(0))?;
        Ok(r == "ok")
    }

    pub fn checkpoint(&self) -> Result<()> {
        self.conn
            .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()))?;
        Ok(())
    }

    /// Acesso cru para testes e ferramentas internas.
    pub fn conn(&self) -> &Connection {
        &self.conn
    }
}

/// How long a write waits for another process.
const WAIT: std::time::Duration = std::time::Duration::from_secs(5);
/// The same while the base is being migrated.
const MIGRATION_WAIT: std::time::Duration = std::time::Duration::from_secs(1800);

/// Who only reads also finds the base in its present shape: no query knows an older one. It is updated here, under the same
/// lock as in any other opening, or refused.
fn update_first(dir: &Path, path: &Path, opts: &StoreOptions) -> Result<()> {
    let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    conn.busy_timeout(WAIT)?;
    let found: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    let supported = schema::MIGRATIONS.len() as i64;
    if found > supported {
        return Err(StoreError::TooNew { found, supported });
    }
    if found < supported {
        drop(conn);
        Store::open_with(dir, StoreOptions { read_only: false, ..opts.clone() })
            .map_err(|e| StoreError::Outdated(Box::new(e)))?;
    }
    Ok(())
}

fn run_clock(c: &Connection) -> Result<i64> {
    // never behind a moment already written down: after a crash the last of them is the best there is
    Ok(c.query_row(
        "SELECT MAX(run_ns, COALESCE((SELECT MAX(since_run) FROM held_traces), 0),
                    COALESCE((SELECT MAX(seen_run) FROM open_traces), 0)) FROM receiver_clock",
        [],
        |r| r.get(0),
    )?)
}

pub(crate) fn json_text(v: &serde_json::Value) -> Option<String> {
    if v.is_null() {
        None
    } else {
        serde_json::to_string(v).ok()
    }
}

pub(crate) fn json_parse(s: Option<String>) -> serde_json::Value {
    s.and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(serde_json::Value::Null)
}

/// SQL: the sum of a column of whole numbers. `SUM` refuses the whole query when it passes what a number holds, and one absurd
/// line (of a base from before they were checked) is enough for that.
pub(crate) fn sum(col: &str) -> String {
    format!("CAST(TOTAL({col}) AS INTEGER)")
}
