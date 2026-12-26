//! Retenção: por idade (padrão 30 dias para rastros fora de conjuntos) e por tamanho (mais antigo primeiro).
//!
//! Rastros referenciados por qualquer item de conjunto de dados, ou fixados (`pinned`), nunca são apagados.

use crate::{Result, Store};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use train_core::time::NS_PER_DAY;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RetentionPolicy {
    /// Dias que um rastro fora de conjuntos fica guardado.
    pub max_age_days: u32,
    /// Teto de bytes em uso do banco; `None` = sem teto.
    pub max_bytes: Option<u64>,
}

impl Default for RetentionPolicy {
    fn default() -> Self {
        Self {
            max_age_days: 30,
            max_bytes: Some(2 * 1024 * 1024 * 1024),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct RetentionReport {
    pub deleted_by_age: u64,
    pub deleted_by_size: u64,
    pub bytes_before: u64,
    pub bytes_after: u64,
}

const CHUNK: i64 = 2000;

const PROTECTED: &str =
    "t.pinned = 0 AND NOT EXISTS (SELECT 1 FROM dataset_items di WHERE di.source_trace = t.id)";

impl Store {
    /// A retenção com o que a pessoa escolheu para a pasta. `None` = o arquivo de ajustes não pôde ser lido, e nada foi
    /// apagado: o prazo dela pode ser maior que o padrão, e o que se apaga não volta.
    pub fn run_retention_of(&mut self, dir: &std::path::Path, now_ns: i64) -> Result<Option<(RetentionPolicy, RetentionReport)>> {
        if crate::config::Config::unreadable(dir) {
            return Ok(None);
        }
        let policy = crate::config::Config::load(dir).retention;
        let report = self.run_retention(&policy, now_ns)?;
        Ok(Some((policy, report)))
    }

    fn delete_oldest(&mut self, older_than: Option<i64>, limit: i64) -> Result<u64> {
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let tids: Vec<i64> = {
            let sql = format!(
                "SELECT t.tid FROM traces t WHERE (?1 IS NULL OR t.end_ns < ?1) AND {PROTECTED} ORDER BY t.end_ns LIMIT ?2"
            );
            let mut st = tx.prepare(&sql)?;
            let rows = st.query_map(params![older_than, limit], |r| r.get(0))?;
            rows.collect::<std::result::Result<_, _>>()?
        };
        if tids.is_empty() {
            return Ok(0);
        }
        let sessions: Vec<String> = {
            let mut s = tx.prepare_cached(
                "SELECT session_id FROM traces WHERE tid=?1 AND session_id IS NOT NULL",
            )?;
            let mut v = Vec::new();
            for t in &tids {
                if let Some(x) = s.query_map([t], |r| r.get::<_, String>(0))?.next() {
                    v.push(x?);
                }
            }
            v.sort();
            v.dedup();
            v
        };
        {
            let mut fts = tx.prepare_cached("DELETE FROM trace_fts WHERE rowid=?1")?;
            let mut del = tx.prepare_cached("DELETE FROM traces WHERE tid=?1")?;
            for t in &tids {
                fts.execute([t])?;
                del.execute([t])?; // ON DELETE CASCADE leva observações, pontuações, tags, ferramentas
            }
            let mut recount = tx.prepare_cached(
                "SELECT COUNT(*), MIN(start_ns), MAX(end_ns) FROM traces WHERE session_id=?1",
            )?;
            let mut upd = tx.prepare_cached(
                "UPDATE sessions SET first_ns=?2, last_ns=?3, trace_count=?4 WHERE id=?1",
            )?;
            let mut rm = tx.prepare_cached("DELETE FROM sessions WHERE id=?1")?;
            for s in &sessions {
                let (n, a, b): (i64, Option<i64>, Option<i64>) =
                    recount.query_row([s], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
                if n == 0 {
                    rm.execute([s])?;
                } else {
                    upd.execute(params![s, a, b, n])?;
                }
            }
        }
        tx.commit()?;
        Ok(tids.len() as u64)
    }

    pub fn run_retention(
        &mut self,
        policy: &RetentionPolicy,
        now_ns: i64,
    ) -> Result<RetentionReport> {
        let mut rep = RetentionReport {
            bytes_before: self.used_bytes()?,
            ..Default::default()
        };
        let cutoff =
            now_ns.saturating_sub(i64::from(policy.max_age_days).saturating_mul(NS_PER_DAY));
        loop {
            let n = self.delete_oldest(Some(cutoff), CHUNK)?;
            rep.deleted_by_age += n;
            if n < CHUNK as u64 {
                break;
            }
        }
        if let Some(cap) = policy.max_bytes {
            // O espaço só volta ao "em uso" depois de liberar páginas; confere a cada bloco.
            loop {
                let used = self.used_bytes()?;
                if used <= cap {
                    break;
                }
                // estima quantos rastros precisam sair (com folga, para não passar do ponto)
                let total: i64 = self
                    .conn
                    .query_row("SELECT COUNT(*) FROM traces", [], |r| r.get(0))?;
                let avg = (used / total.max(1) as u64).max(1);
                let need = (((used - cap) / avg) * 9 / 10).clamp(1, CHUNK as u64) as i64;
                let n = self.delete_oldest(None, need)?;
                rep.deleted_by_size += n;
                if n == 0 {
                    break;
                }
            }
        }
        self.drop_unused_prompts()?;
        self.reclaim()?;
        rep.bytes_after = self.used_bytes()?;
        Ok(rep)
    }

    /// Devolve páginas livres ao sistema de arquivos e encolhe o WAL.
    pub fn reclaim(&self) -> Result<()> {
        self.conn.execute_batch("PRAGMA incremental_vacuum;")?;
        self.checkpoint()?;
        Ok(())
    }

    pub fn set_pinned(&self, tid: i64, pinned: bool) -> Result<()> {
        self.conn.execute(
            "UPDATE traces SET pinned=?2 WHERE tid=?1",
            params![tid, pinned],
        )?;
        Ok(())
    }
}
