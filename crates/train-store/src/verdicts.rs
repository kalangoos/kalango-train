//! Verdicts of the frontier judge, kept for reproducibility: which model (exact id), which provider, which case
//! and the hash of the request. The case text is never kept here (it lives in the versioned suite in the repository).

use crate::{Result, Store, StoreError};
use rusqlite::params;

#[derive(Clone, Debug, PartialEq)]
pub struct VerdictRow {
    pub ts_ns: i64,
    pub suite: String,
    pub case_id: String,
    /// What was judged (for example `lfm3-1.7b-q4_k_m` or a candidate model's id).
    pub subject: String,
    pub provider: String,
    pub model_id: String,
    pub score: f64,
    pub pass: bool,
    pub rationale: String,
    pub request_hash: String,
}

impl Store {
    pub fn record_verdict(&mut self, v: &VerdictRow) -> Result<()> {
        if v.model_id.trim().is_empty() {
            return Err(StoreError::Invalid("um veredito sem o id do modelo não é reproduzível".into()));
        }
        if !(0.0..=1.0).contains(&v.score) {
            return Err(StoreError::Invalid(format!("nota fora de 0..1: {}", v.score)));
        }
        self.conn.execute(
            "INSERT INTO judge_verdicts(ts_ns,suite,case_id,subject,provider,model_id,score,pass,rationale,request_hash)
             VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
            params![
                v.ts_ns,
                v.suite,
                v.case_id,
                v.subject,
                v.provider,
                v.model_id,
                v.score,
                v.pass,
                v.rationale,
                v.request_hash
            ],
        )?;
        Ok(())
    }

    pub fn verdicts(&self, suite: &str) -> Result<Vec<VerdictRow>> {
        let mut st = self.conn.prepare_cached(
            "SELECT ts_ns,suite,case_id,subject,provider,model_id,score,pass,rationale,request_hash
             FROM judge_verdicts WHERE suite=?1 ORDER BY ts_ns, vid",
        )?;
        let rows = st.query_map([suite], |r| {
            Ok(VerdictRow {
                ts_ns: r.get(0)?,
                suite: r.get(1)?,
                case_id: r.get(2)?,
                subject: r.get(3)?,
                provider: r.get(4)?,
                model_id: r.get(5)?,
                score: r.get(6)?,
                pass: r.get::<_, i64>(7)? != 0,
                rationale: r.get(8)?,
                request_hash: r.get(9)?,
            })
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }
}
