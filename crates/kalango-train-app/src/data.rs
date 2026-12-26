//! What the window reads from the store, as plain data: every function takes a `&Store` (opened read-only by the
//! window's worker) and returns values the view models format. Nothing here knows GTK.
//!
//! The store's own queries (`list_traces`, `get_trace`, `aggregate`, `totals`, `list_sessions`) do the heavy lifting;
//! the few extra queries here (scores and tool approvals of a page of traces, traces per hour, the generations
//! table, the score distribution) go through the store's connection and only ever `SELECT`.

use std::collections::HashMap;
use std::path::Path;

use rusqlite::{params_from_iter, OptionalExtension};
use rusqlite::types::Value;
use train_core::time::NS_PER_DAY;
use train_core::{Approval, ScoreSource, Session};
use train_store::registry::ScoreDef;
use train_ingest::daemon::DROPPED_TRACES;
use train_store::config::Config;
use train_store::{
    AggRow, Cursor, GroupBy, RetentionPolicy, Store, Totals, TraceDetail, TraceFilter, TraceRow,
};

pub type Result<T> = std::result::Result<T, String>;

fn e<E: std::fmt::Display>(err: E) -> String {
    err.to_string()
}

/// Local midnight (in ns since the epoch) of the day that contains `ns`.
pub fn local_day_start(ns: i64) -> i64 {
    train_store::day::local_day_start(ns)
}

/// Ingestion counters kept by the daemon in the store (`kalango-train stats`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// Spans that reached the receiver.
    pub received: i64,
    /// Observations written to the store.
    pub stored: i64,
    /// Spans dropped because the receiver's queue was full.
    pub dropped: i64,
    /// Traces that lost a span because the receiver's queue was full.
    pub dropped_traces: i64,
    /// Spans dropped while collection was paused (never written).
    pub paused_dropped: i64,
    /// Spans refused as malformed.
    pub invalid: i64,
    /// Batches that failed to be written.
    pub write_errors: i64,
    /// Content events removed from spans that were not in content mode.
    pub content_stripped: i64,
    /// Secrets replaced by `[REDACTED]`.
    pub secrets_redacted: i64,
}

impl Counters {
    pub fn from_pairs(pairs: &[(String, i64)]) -> Self {
        let get = |k: &str| {
            pairs
                .iter()
                .find(|(n, _)| n == k)
                .map(|(_, v)| *v)
                .unwrap_or(0)
        };
        Counters {
            received: get("received_spans"),
            stored: get("stored_observations"),
            dropped: get("dropped") + get("span_cap_dropped"),
            dropped_traces: get(DROPPED_TRACES),
            paused_dropped: get("paused_dropped"),
            invalid: get("invalid_spans"),
            write_errors: get("write_errors"),
            content_stripped: get("content_stripped"),
            secrets_redacted: get("secrets_redacted"),
        }
    }
}

/// How many recent traces came in each privacy mode (the producer decides it; the window only shows it).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrivacyMix {
    pub content: i64,
    pub metadata: i64,
    pub none: i64,
}

/// Everything the overview shows.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Overview {
    pub totals: Totals,
    pub today: i64,
    pub yesterday: i64,
    pub tainted_today: i64,
    /// Traces that lost a span today because the queue was full.
    pub dropped_today: i64,
    pub incomplete: i64,
    /// Traces started in each local hour of today.
    pub per_hour: [i64; 24],
    pub counters: Counters,
    /// Bytes in use inside the database (pages that are not free).
    pub used_bytes: u64,
    /// Bytes on disk (database, WAL and shared memory files).
    pub file_bytes: u64,
    pub retention: RetentionPolicy,
    pub recent: Vec<ListItem>,
    pub privacy_7d: PrivacyMix,
    /// Dataset items still waiting for the person (candidates and cleaned items): the approval queue.
    pub pending: i64,
    /// Evaluation sets with approved items whose latest version is not sealed yet.
    pub unsealed_evals: Vec<String>,
}

fn count(store: &Store, sql: &str, p: &[Value]) -> Result<i64> {
    store
        .conn()
        .query_row(sql, params_from_iter(p.iter()), |r| r.get(0))
        .map_err(e)
}

/// Size on disk of the store's files.
/// The retention days a new person starts with (before the store answers).
pub fn default_retention_days() -> u32 {
    RetentionPolicy::default().max_age_days
}

pub fn file_bytes(data_dir: &Path) -> u64 {
    ["train.db", "train.db-wal", "train.db-shm"]
        .iter()
        .filter_map(|f| std::fs::metadata(data_dir.join(f)).ok())
        .map(|m| m.len())
        .sum()
}

pub fn load_overview(store: &Store, data_dir: &Path, now_ns: i64) -> Result<Overview> {
    let day = local_day_start(now_ns);
    let mut o = Overview {
        totals: store.totals().map_err(e)?,
        counters: Counters::from_pairs(&store.counters().map_err(e)?),
        used_bytes: store.used_bytes().map_err(e)?,
        file_bytes: file_bytes(data_dir),
        retention: Config::load(data_dir).retention,
        ..Default::default()
    };
    o.today = store.traces_in_day(now_ns).map_err(e)?;
    o.yesterday = store.traces_in_day(day - 1).map_err(e)?;
    o.dropped_today = store
        .daily_counter(train_store::day::local_date(now_ns), DROPPED_TRACES)
        .map_err(e)?;
    o.tainted_today = count(
        store,
        "SELECT COUNT(*) FROM traces WHERE start_ns >= ?1 AND taint != 0",
        &[day.into()],
    )?;
    o.incomplete = count(store, "SELECT COUNT(*) FROM traces WHERE has_root = 0", &[])?;
    {
        let mut st = store
            .conn()
            .prepare_cached(
                "SELECT (start_ns - ?1) / 3600000000000, COUNT(*) FROM traces WHERE start_ns >= ?1 AND start_ns < ?2 GROUP BY 1",
            )
            .map_err(e)?;
        let rows = st
            .query_map([day, day + NS_PER_DAY], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
            })
            .map_err(e)?;
        for row in rows {
            let (h, n) = row.map_err(e)?;
            if (0..24).contains(&h) {
                o.per_hour[h as usize] += n;
            }
        }
    }
    {
        let mut st = store
            .conn()
            .prepare_cached(
                "SELECT COALESCE(json_extract(metadata, '$.privacy_mode'), ''), COUNT(*) FROM traces WHERE start_ns >= ?1 GROUP BY 1",
            )
            .map_err(e)?;
        let rows = st
            .query_map([now_ns - 7 * NS_PER_DAY], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
            })
            .map_err(e)?;
        for row in rows {
            let (mode, n) = row.map_err(e)?;
            match mode.as_str() {
                "content" => o.privacy_7d.content += n,
                "metadata" => o.privacy_7d.metadata += n,
                _ => o.privacy_7d.none += n,
            }
        }
    }
    o.recent = enrich(
        store,
        store
            .list_traces(&TraceFilter::default(), 5, None)
            .map_err(e)?
            .rows,
    )?;
    o.pending = count(
        store,
        &format!(
            "SELECT COUNT(*) FROM dataset_items i WHERE {}",
            store.waiting_item_sql("i")
        ),
        &[],
    )?;
    {
        let mut st = store
            .conn()
            .prepare_cached(&format!(
                "SELECT d.name FROM datasets d
                 JOIN dataset_versions v ON v.dataset_id = d.id
                  AND v.n = (SELECT MAX(n) FROM dataset_versions WHERE dataset_id = d.id)
                 WHERE d.kind = 'eval' AND v.sealed = 0
                   AND EXISTS (SELECT 1 FROM dataset_items i WHERE i.version_id = v.id AND i.status = 'approved' AND {})
                 ORDER BY d.name",
                store.kept_item_sql("i")
            ))
            .map_err(e)?;
        o.unsealed_evals = st
            .query_map([], |r| r.get::<_, String>(0))
            .map_err(e)?
            .collect::<std::result::Result<_, _>>()
            .map_err(e)?;
    }
    Ok(o)
}

/// A score as the list and the detail show it.
#[derive(Clone, Debug, PartialEq)]
pub struct ScoreBrief {
    pub name: String,
    /// Numeric value (booleans are 0/1); `None` for categorical scores.
    pub num: Option<f64>,
    pub text: Option<String>,
    pub kind: String,
    pub source: ScoreSource,
}

/// Tool approvals of one trace (`kalango.approval` of its tool calls).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Approvals {
    pub asked: i64,
    pub approved: i64,
    pub denied: i64,
    pub not_needed: i64,
}

impl Approvals {
    pub fn add(&mut self, a: Approval, n: i64) {
        match a {
            Approval::None => self.not_needed += n,
            Approval::Asked => self.asked += n,
            Approval::Approved => self.approved += n,
            Approval::Denied => self.denied += n,
        }
    }
}

/// One row of the trace list: the store's row plus what the columns need.
#[derive(Clone, Debug, PartialEq)]
pub struct ListItem {
    pub row: TraceRow,
    pub scores: Vec<ScoreBrief>,
    pub approvals: Approvals,
    /// `content` | `metadata` | `none` (what the producer sent).
    pub privacy_mode: Option<String>,
    /// `service.name` of the producer (`kalango-agente`, `kalangod`…).
    pub service: Option<String>,
    /// The tools the turn called, in the order of their first call.
    pub tools: Vec<String>,
    /// Where the trace's dataset item stands in the approval queue (`None`: it never became a candidate).
    pub queue: Option<QueueState>,
}

/// The "Aprovação" column of the list: the state of the dataset items made from a trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueState {
    /// A candidate (cleaned or not) waiting for the person.
    Pending,
    /// The person approved it into a dataset.
    Approved,
    /// Rejected, or outside content left out by default (no override).
    Excluded,
}

impl QueueState {
    /// The state of a trace from its items' `(status, taint, tainted_override)`: one approved item is enough; a
    /// pending one beats the excluded ones.
    pub fn of(items: &[(String, i64, i64)]) -> Option<QueueState> {
        if items.is_empty() {
            return None;
        }
        if items.iter().any(|(s, _, _)| s == "approved") {
            return Some(QueueState::Approved);
        }
        let pending = items.iter().any(|(s, taint, over)| {
            (s == "candidate" || s == "scrubbed") && (*taint == 0 || *over != 0)
        });
        Some(if pending {
            QueueState::Pending
        } else {
            QueueState::Excluded
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TracePage {
    pub items: Vec<ListItem>,
    pub next: Option<Cursor>,
}

fn placeholders(n: usize) -> String {
    vec!["?"; n].join(",")
}

/// The scores, tool approvals and producer metadata of a set of traces (by `tid`).
fn enrich(store: &Store, rows: Vec<TraceRow>) -> Result<Vec<ListItem>> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let tids: Vec<Value> = rows.iter().map(|r| Value::from(r.tid)).collect();
    let ph = placeholders(tids.len());
    // cut since the last sweep: of its words only the identifiers are shown
    let word = |column: &str| store.word_sql("t", column);
    let mut scores: HashMap<i64, Vec<ScoreBrief>> = HashMap::new();
    {
        let sql = format!(
            "SELECT s.tid, COALESCE({}, ''), s.value_num, {}, s.value_kind, s.source
             FROM scores s JOIN traces t ON t.tid = s.tid WHERE s.tid IN ({ph}) ORDER BY s.sid",
            word("s.name"),
            word("s.value_text")
        );
        let mut st = store.conn().prepare(&sql).map_err(e)?;
        let it = st
            .query_map(params_from_iter(tids.iter()), |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    ScoreBrief {
                        name: r.get(1)?,
                        num: r.get(2)?,
                        text: r.get(3)?,
                        kind: r.get(4)?,
                        source: ScoreSource::parse(&r.get::<_, String>(5)?),
                    },
                ))
            })
            .map_err(e)?;
        for x in it {
            let (tid, s) = x.map_err(e)?;
            scores.entry(tid).or_default().push(s);
        }
    }
    let mut approvals: HashMap<i64, Approvals> = HashMap::new();
    {
        let sql = format!(
            "SELECT trace_tid, approval, COUNT(*) FROM observations WHERE trace_tid IN ({ph}) AND approval IS NOT NULL GROUP BY 1, 2"
        );
        let mut st = store.conn().prepare(&sql).map_err(e)?;
        let it = st
            .query_map(params_from_iter(tids.iter()), |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, i64>(2)?,
                ))
            })
            .map_err(e)?;
        for x in it {
            let (tid, a, n) = x.map_err(e)?;
            if let Some(a) = Approval::parse(&a) {
                approvals.entry(tid).or_default().add(a, n);
            }
        }
    }
    let mut tools: HashMap<i64, Vec<String>> = HashMap::new();
    {
        let sql = format!(
            "SELECT o.trace_tid, {} AS tool FROM observations o JOIN traces t ON t.tid = o.trace_tid
             WHERE o.trace_tid IN ({ph}) AND tool IS NOT NULL ORDER BY o.start_ns",
            word("o.tool_name")
        );
        let mut st = store.conn().prepare(&sql).map_err(e)?;
        let it = st
            .query_map(params_from_iter(tids.iter()), |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
            })
            .map_err(e)?;
        for x in it {
            let (tid, t) = x.map_err(e)?;
            let v = tools.entry(tid).or_default();
            if !v.contains(&t) {
                v.push(t);
            }
        }
    }
    let mut meta: HashMap<i64, (Option<String>, Option<String>)> = HashMap::new();
    {
        let sql = format!(
            "SELECT t.tid, json_extract(t.metadata, '$.privacy_mode'), {} FROM traces t WHERE t.tid IN ({ph})",
            word("json_extract(t.metadata, '$.service')")
        );
        let mut st = store.conn().prepare(&sql).map_err(e)?;
        let it = st
            .query_map(params_from_iter(tids.iter()), |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, Option<String>>(1)?,
                    r.get::<_, Option<String>>(2)?,
                ))
            })
            .map_err(e)?;
        for x in it {
            let (tid, p, s) = x.map_err(e)?;
            meta.insert(tid, (p, s));
        }
    }
    let mut items: HashMap<i64, Vec<(String, i64, i64)>> = HashMap::new();
    {
        let sql = format!(
            "SELECT t.tid, i.status, i.taint, i.tainted_override FROM dataset_items i JOIN traces t ON t.id = i.source_trace WHERE t.tid IN ({ph})"
        );
        let mut st = store.conn().prepare(&sql).map_err(e)?;
        let it = st
            .query_map(params_from_iter(tids.iter()), |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    (
                        r.get::<_, String>(1)?,
                        r.get::<_, i64>(2)?,
                        r.get::<_, i64>(3)?,
                    ),
                ))
            })
            .map_err(e)?;
        for x in it {
            let (tid, i) = x.map_err(e)?;
            items.entry(tid).or_default().push(i);
        }
    }
    Ok(rows
        .into_iter()
        .map(|row| {
            let (privacy_mode, service) = meta.remove(&row.tid).unwrap_or_default();
            ListItem {
                scores: scores.remove(&row.tid).unwrap_or_default(),
                approvals: approvals.remove(&row.tid).unwrap_or_default(),
                privacy_mode,
                service,
                tools: tools.remove(&row.tid).unwrap_or_default(),
                queue: QueueState::of(&items.remove(&row.tid).unwrap_or_default()),
                row,
            }
        })
        .collect())
}

pub fn load_page(
    store: &Store,
    filter: &TraceFilter,
    limit: usize,
    after: Option<Cursor>,
) -> Result<TracePage> {
    let page = store.list_traces(filter, limit, after).map_err(e)?;
    Ok(TracePage {
        items: enrich(store, page.rows)?,
        next: page.next,
    })
}

/// A trace opened in the explorer.
#[derive(Clone, Debug, PartialEq)]
pub struct Detail {
    pub detail: TraceDetail,
    /// How many traces its session has (inspector: "41c2 (3 rastros)").
    pub session_traces: Option<i64>,
    /// The scores the person can give it by hand.
    pub score_defs: Vec<ScoreDef>,
}

pub fn load_detail(store: &Store, id_hex: &str) -> Result<Option<Detail>> {
    let Some(detail) = store.get_trace(id_hex).map_err(e)? else {
        return Ok(None);
    };
    let session_traces = match &detail.row.session_id {
        Some(s) => store
            .conn()
            .query_row("SELECT trace_count FROM sessions WHERE id = ?1", [s], |r| {
                r.get(0)
            })
            .ok(),
        None => None,
    };
    Ok(Some(Detail {
        detail,
        session_traces,
        score_defs: store.score_defs().map_err(e)?,
    }))
}

pub fn load_sessions(store: &Store, limit: usize) -> Result<Vec<Session>> {
    store.list_sessions(limit).map_err(e)
}

/// The traces of one session, oldest first (a session reads as a timeline).
/// The traces of a session, newest first, and the dataset split its items went to (a session is never split, so
/// one value covers it; `None` while none of its traces became an item with a split).
pub fn load_session_traces(store: &Store, session: &str) -> Result<SessionTraces> {
    let f = TraceFilter {
        session: Some(session.to_owned()),
        ..Default::default()
    };
    let rows = store.list_traces(&f, 500, None).map_err(e)?.rows;
    let split = store
        .conn()
        .query_row(
            "SELECT i.split FROM dataset_items i JOIN traces t ON t.id = i.source_trace
             WHERE t.session_id = ?1 AND i.split IS NOT NULL LIMIT 1",
            [session],
            |r| r.get::<_, String>(0),
        )
        .optional()
        .map_err(e)?;
    Ok(SessionTraces {
        items: enrich(store, rows)?,
        split,
    })
}

/// What `load_session_traces` answers.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SessionTraces {
    pub items: Vec<ListItem>,
    pub split: Option<String>,
}

/// One model call of the generations table.
#[derive(Clone, Debug, PartialEq)]
pub struct GenRow {
    pub trace_id_hex: String,
    pub start_ns: i64,
    pub name: String,
    pub trace_name: String,
    pub model: Option<String>,
    pub tok_in: i64,
    pub tok_out: i64,
    pub duration_ns: i64,
    pub cost: f64,
}

/// The model calls since `from_ns`: the newest turn first, its calls in the order they ran.
pub fn load_generations(store: &Store, from_ns: i64, limit: usize) -> Result<Vec<GenRow>> {
    let mut st = store
        .conn()
        .prepare_cached(&format!(
            "SELECT t.id, o.start_ns, COALESCE({}, 'chat'), {}, {}, o.usage_in, o.usage_out, MAX(o.end_ns - o.start_ns, 0), o.cost
             FROM observations o JOIN traces t ON t.tid = o.trace_tid
             WHERE o.kind = 1 AND o.start_ns >= ?1
             ORDER BY t.start_ns DESC, o.trace_tid, o.start_ns LIMIT ?2",
            store.word_sql("t", "o.name"),
            store.title_sql("t"),
            store.word_sql("t", "o.model")
        ))
        .map_err(e)?;
    let rows = st
        .query_map([from_ns, limit.clamp(1, 2000) as i64], |r| {
            let id: Vec<u8> = r.get(0)?;
            Ok(GenRow {
                trace_id_hex: id.iter().map(|b| format!("{b:02x}")).collect(),
                start_ns: r.get(1)?,
                name: r.get(2)?,
                trace_name: r.get(3)?,
                model: r.get(4)?,
                tok_in: r.get(5)?,
                tok_out: r.get(6)?,
                duration_ns: r.get(7)?,
                cost: r.get(8)?,
            })
        })
        .map_err(e)?;
    rows.collect::<std::result::Result<_, _>>().map_err(e)
}

/// Mean latency (ms) of the model calls per bucket of `bucket_ns`, oldest first, between `from_ns` and `to_ns`.
/// Buckets without calls are `None` (the chart leaves a gap instead of drawing a zero).
pub fn latency_series(
    rows: &[GenRow],
    from_ns: i64,
    to_ns: i64,
    bucket_ns: i64,
) -> Vec<Option<f64>> {
    let n = ((to_ns - from_ns).max(0) / bucket_ns.max(1) + 1).min(400) as usize;
    let mut sum = vec![0.0; n];
    let mut cnt = vec![0u32; n];
    for r in rows {
        if r.start_ns < from_ns || r.start_ns > to_ns {
            continue;
        }
        let i = ((r.start_ns - from_ns) / bucket_ns.max(1)) as usize;
        if i < n {
            sum[i] += r.duration_ns as f64 / 1e6;
            cnt[i] += 1;
        }
    }
    (0..n)
        .map(|i| (cnt[i] > 0).then(|| sum[i] / f64::from(cnt[i])))
        .collect()
}

/// The series from its first bucket with a call on: the chart has no hours written under it, and the empty ones before the
/// first call only pushed the line into a corner. At least two buckets stay, which is what a line needs; a
/// series without any call is left as it is.
pub fn from_first_call(mut series: Vec<Option<f64>>) -> Vec<Option<f64>> {
    let first = series.iter().position(Option::is_some).unwrap_or(0);
    series.drain(..first.min(series.len().saturating_sub(2)));
    series
}

/// One score name over the last days.
#[derive(Clone, Debug, PartialEq)]
pub struct ScoreSeries {
    pub name: String,
    pub source: ScoreSource,
    pub total: i64,
    /// Count per local day, oldest first.
    pub per_day: Vec<i64>,
    /// Mean of the numeric values (booleans count as 0/1), when any.
    pub mean: Option<f64>,
}

pub fn load_scores(store: &Store, now_ns: i64, days: usize) -> Result<Vec<ScoreSeries>> {
    let today = local_day_start(now_ns);
    let from = today - (days as i64 - 1) * NS_PER_DAY;
    let mut st = store
        .conn()
        .prepare_cached(
            "SELECT name, source, ts_ns, value_num FROM scores WHERE ts_ns >= ?1 ORDER BY name",
        )
        .map_err(e)?;
    let rows = st
        .query_map([from], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, Option<f64>>(3)?,
            ))
        })
        .map_err(e)?;
    let mut out: Vec<ScoreSeries> = Vec::new();
    let mut sums: Vec<(f64, i64)> = Vec::new();
    for x in rows {
        let (name, source, ts, num) = x.map_err(e)?;
        let source = ScoreSource::parse(&source);
        let i = match out
            .iter()
            .position(|s| s.name == name && s.source == source)
        {
            Some(i) => i,
            None => {
                out.push(ScoreSeries {
                    name,
                    source,
                    total: 0,
                    per_day: vec![0; days],
                    mean: None,
                });
                sums.push((0.0, 0));
                out.len() - 1
            }
        };
        let day = ((local_day_start(ts) - from) / NS_PER_DAY).clamp(0, days as i64 - 1) as usize;
        out[i].per_day[day] += 1;
        out[i].total += 1;
        if let Some(v) = num {
            sums[i].0 += v;
            sums[i].1 += 1;
        }
    }
    for (s, (sum, n)) in out.iter_mut().zip(sums) {
        if n > 0 {
            s.mean = Some(sum / n as f64);
        }
    }
    // a score the person defined shows before she gives it for the first time
    for d in store.score_defs().map_err(e)? {
        let source = ScoreSource::Annotation;
        if !out.iter().any(|s| s.name == d.name && s.source == source) {
            out.push(ScoreSeries {
                name: d.name,
                source,
                total: 0,
                per_day: vec![0; days],
                mean: None,
            });
        }
    }
    out.sort_by(|a, b| b.total.cmp(&a.total).then(a.name.cmp(&b.name)));
    Ok(out)
}

/// Models and tools seen (for the filter menus), most used first.
pub fn filter_options(store: &Store) -> Result<(Vec<AggRow>, Vec<AggRow>)> {
    Ok((
        store.aggregate(GroupBy::Model, None, None).map_err(e)?,
        store.aggregate(GroupBy::Tool, None, None).map_err(e)?,
    ))
}

/// One dataset with its latest version and the items of each status (all read, nothing written).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DatasetRow {
    pub name: String,
    pub kind: String,
    pub version: i64,
    pub sealed: bool,
    pub candidate: i64,
    pub scrubbed: i64,
    pub approved: i64,
    pub rejected: i64,
    /// Items with outside content (taint or external provenance).
    pub external: i64,
    /// Items that left because their turn had a secret. The counts above are without them.
    pub withheld: i64,
}

/// One item of the queue: waiting for the person, or already approved or rejected, with its cleaned content.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PendingItem {
    pub id: String,
    pub dataset: String,
    pub status: String,
    pub provenance: String,
    pub tainted: bool,
    /// The cleaned input and expected answer (already scrubbed: the pipeline writes nothing else), for the review.
    pub input: String,
    pub output: Option<String>,
    /// The heuristic quality the pipeline gave it (0..1), when it did, and why.
    pub quality: Option<f64>,
    pub quality_reasons: Vec<String>,
    /// "sft", "kto" or "dpo", and the kind of its dataset.
    pub kind: Option<String>,
    pub dataset_kind: String,
    pub split: Option<String>,
    /// The cleaning broke on it: there is no text, only where it came from.
    pub failed: bool,
    /// What the person did in the turn: undid it, or corrected the proposal (there or in this review).
    pub undone: bool,
    pub edited: bool,
    /// Values the cleaning replaced.
    pub redactions: u32,
    /// Why it was rejected.
    pub reject_reason: Option<String>,
    /// The turn it came from, while the trace is here.
    pub session: Option<String>,
    pub when_ns: Option<i64>,
    pub model: Option<String>,
    pub tokens: Option<i64>,
}

impl PendingItem {
    pub fn title(&self) -> String {
        if self.failed {
            return crate::i18n::tr("Item without cleaned text").into();
        }
        item_label(&self.input, self.output.as_deref())
    }
}

/// A prompt name and version seen in the observations, with how many calls used it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptUse {
    pub name: String,
    pub version: Option<i64>,
    pub calls: i64,
    pub traces: i64,
    /// The first and the last call that used it.
    pub first_ns: i64,
    pub last_ns: i64,
}

/// A version's text in the `prompts` table (the registry).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptText {
    pub name: String,
    pub version: i64,
    pub body: String,
    /// The version's settings (a JSON object: temperature, limits), when it has them.
    pub config: Option<String>,
}

/// Everything the curation pages (Conjuntos, Fila, Prompts) read in one request.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Curation {
    pub datasets: Vec<DatasetRow>,
    pub pending: Vec<PendingItem>,
    /// The last ones the person approved and the ones set aside, newest first.
    pub approved: Vec<PendingItem>,
    pub rejected: Vec<PendingItem>,
    pub pending_total: i64,
    pub pending_external: i64,
    /// Items that left any dataset because their turn had a secret.
    pub withheld: i64,
    pub prompts: Vec<PromptUse>,
    /// Versions stored in the `prompts` table (the registry): what the agent sent and the person's drafts.
    pub prompt_versions_stored: i64,
    /// Their texts (the newest 400).
    pub prompt_texts: Vec<PromptText>,
}

/// An approved item kept out of training because it repeats the frozen evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct ContaminatedItem {
    pub id: String,
    pub title: String,
    pub reason: train_curate::contamination::Reason,
    pub eval_item: Option<String>,
    /// How many 13-grams it shares with the frozen evaluation (the n-gram reason only).
    pub shared_grams: Option<usize>,
    /// The frozen item it repeats, as its position (from 1) in its frozen set; for the n-gram reason, the frozen item
    /// it shares the most 13-grams with.
    pub against: Option<usize>,
}

/// One item of the detail's samples (approved items, or the ones still waiting).
#[derive(Clone, Debug, PartialEq)]
pub struct SampleItem {
    pub id: String,
    pub title: String,
    pub status: String,
    pub split: Option<String>,
    pub quality: Option<f64>,
    /// Personal-data values replaced by markers in this item.
    pub redactions: u32,
    /// The markers in the cleaned text by kind (`EMAIL`, `CPF`, `USER`…), in the order they first appear, with how
    /// many different values each.
    pub markers: Vec<(String, u32)>,
    /// The similarity to the closest item the deduplication compared it with, when the pipeline wrote one
    /// (`metadata.duplicate_similarity`).
    pub similar: Option<f64>,
}

/// A version of a dataset: its number, whether it is sealed, its approved items and its date: when it was created,
/// or, for a version from before the store kept that, when its last item was approved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VersionLine {
    pub n: i64,
    pub sealed: bool,
    /// Items that left it because their turn had a secret; `items` is without them.
    pub withheld: i64,
    pub items: i64,
    pub date_ns: Option<i64>,
}

/// A training run that used a version of a dataset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunUse {
    pub name: String,
    pub version: i64,
    pub ended_ns: i64,
}

/// What the detail of one dataset shows (its latest version).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DatasetDetail {
    pub name: String,
    pub kind: String,
    pub version_id: i64,
    pub version: i64,
    pub sealed: bool,
    pub approved: i64,
    pub pending: i64,
    /// Every rejected item of this version, the duplicates too.
    pub rejected: i64,
    /// Items of every version, whatever their status: what deleting the dataset erases.
    pub all_items: i64,
    /// Items the pipeline left out as duplicates: exact copies, and near ones.
    pub duplicates: i64,
    pub near_duplicates: i64,
    pub redactions: i64,
    /// Approved items by split: train, validation, eval, none yet.
    pub splits: [i64; 4],
    /// Items of every frozen evaluation set (what training is checked against).
    pub frozen: i64,
    /// Items that left those sets because their turn had a secret: `frozen` is what remains.
    pub frozen_withheld: i64,
    /// When this version was created; for one from before the store kept that, when its first item was approved.
    pub created_ns: Option<i64>,
    pub contaminated: Vec<ContaminatedItem>,
    /// Approved items (up to 50) and the items still waiting for the person (up to 50).
    pub sample: Vec<SampleItem>,
    pub pending_sample: Vec<SampleItem>,
    pub versions: Vec<VersionLine>,
    /// The finished training runs that used a version of this dataset, newest first (each run keeps the card of the
    /// export it trained on: `treinos/*/estado.json`).
    pub runs: Vec<RunUse>,
}

/// The personal-data markers the scrubber wrote (`<EMAIL_1>`, `<USER>`) by kind, in the order they first appear,
/// with how many different values of each kind.
pub fn markers(texts: &[&str]) -> Vec<(String, u32)> {
    const KINDS: [&str; 12] =
        ["EMAIL", "CPF", "CNPJ", "PHONE", "USER", "CARD", "IP", "MAC", "CEP", "SECRET", "CREDENTIALS", "PERSONAL"];
    let mut seen: Vec<&str> = Vec::new();
    let mut out: Vec<(String, u32)> = Vec::new();
    for t in texts {
        let mut rest: &str = t;
        while let Some(i) = rest.find('<') {
            rest = &rest[i + 1..];
            let Some(end) = rest.find('>') else { break };
            let token = &rest[..end];
            let kind = token.split('_').next().unwrap_or_default();
            let number = &token[kind.len()..];
            let well_formed = number.is_empty()
                || number.strip_prefix('_').is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
            if !KINDS.contains(&kind) || !well_formed || seen.contains(&token) {
                continue;
            }
            seen.push(token);
            match out.iter_mut().find(|(k, _)| k.as_str() == kind) {
                Some((_, n)) => *n += 1,
                None => out.push((kind.to_owned(), 1)),
            }
        }
    }
    out
}

/// The title of a dataset item: the tool it calls and that call's first text argument ("enviar_email · relatório
/// de gastos"), or else the first thing the person said.
pub fn item_label(input: &str, expected: Option<&str>) -> String {
    let call = expected
        .and_then(|e| train_curate::convert::Message::from_value(&serde_json::Value::String(e.to_owned())))
        .and_then(|m| m.tool_calls.into_iter().next());
    let Some(c) = call else {
        return item_title(input);
    };
    let args: Vec<&str> = c.keys().into_iter().filter_map(|k| c.arguments.get(k).and_then(serde_json::Value::as_str)).collect();
    // an argument that is only a marker (<EMAIL_1>) says nothing about the request
    let marker = |a: &str| a.starts_with('<') && a.ends_with('>') && a.matches('<').count() == 1;
    let arg = args.iter().find(|a| !marker(a.trim())).or(args.first());
    match arg {
        Some(a) => {
            let a = a.split_whitespace().collect::<Vec<_>>().join(" ");
            let a = if a.chars().count() > 60 { format!("{}…", a.chars().take(59).collect::<String>()) } else { a };
            format!("{} · {a}", c.name)
        }
        None => c.name.clone(),
    }
}

/// The first thing the person said in an item, for its title.
pub fn item_title(input: &str) -> String {
    let v: Option<serde_json::Value> = serde_json::from_str(input).ok();
    let text = v
        .as_ref()
        .and_then(|v| v.get("messages"))
        .and_then(|m| m.as_array())
        .and_then(|m| m.iter().find(|x| x.get("role").and_then(|r| r.as_str()) == Some("user")))
        .and_then(|x| x.get("content").and_then(|c| c.as_str()).map(str::to_owned))
        .unwrap_or_else(|| input.to_owned());
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.chars().count() > 80 {
        format!("{}…", line.chars().take(79).collect::<String>())
    } else {
        line
    }
}

/// The latest version of `name`, read only: counts, splits, what the frozen evaluation keeps out of training (with
/// the frozen item each one repeats), samples of items and the versions.
pub fn load_dataset_detail(store: &Store, name: &str) -> Result<DatasetDetail> {
    use train_core::privacy::{ItemRecord, ItemStatus};
    let Some(ds) = store.dataset_by_name(name).map_err(e)? else {
        return Err(crate::i18n::tr("This dataset no longer exists.").into());
    };
    let v = store.latest_version(ds.id).map_err(e)?;
    let recs = store.item_records(v.id, None).map_err(e)?;
    // every frozen item with its position (from 1) in its own sealed version
    let mut frozen: Vec<(usize, ItemRecord)> = Vec::new();
    let mut frozen_withheld = 0;
    for sv in store.sealed_versions().map_err(e)? {
        let items = store.item_records(sv, None).map_err(e)?;
        frozen_withheld += store.withheld_items(sv).map_err(e)?.len() as i64;
        frozen.extend(items.into_iter().enumerate().map(|(i, r)| (i + 1, r)));
    }
    let mut d = DatasetDetail {
        name: name.to_owned(),
        kind: ds.kind.as_str().to_owned(),
        version_id: v.id,
        version: v.n,
        sealed: v.sealed,
        frozen: frozen.len() as i64,
        frozen_withheld,
        ..Default::default()
    };
    for r in &recs {
        match r.status {
            ItemStatus::Approved => {
                d.approved += 1;
                let slot = match r.split.as_deref() {
                    Some("train") => 0,
                    Some("validation") => 1,
                    Some("eval") => 2,
                    _ => 3,
                };
                d.splits[slot] += 1;
            }
            ItemStatus::Candidate | ItemStatus::Scrubbed => d.pending += 1,
            ItemStatus::Rejected => {
                d.rejected += 1;
                match r.reject_reason.as_deref().and_then(duplicate_similarity) {
                    Some(s) if s >= 0.9995 => d.duplicates += 1,
                    Some(_) => d.near_duplicates += 1,
                    None => {}
                }
            }
        }
        if r.status != ItemStatus::Rejected {
            d.redactions += i64::from(r.scrub_report.as_ref().map_or(0, |s| s.redactions));
        }
        if let Some(t) = r.approved_ns {
            d.created_ns = Some(d.created_ns.map_or(t, |c| c.min(t)));
        }
    }
    let sample = |r: &ItemRecord| SampleItem {
        id: r.id.clone(),
        title: item_label(&r.input, r.expected_output.as_deref()),
        status: r.status.as_str().to_owned(),
        split: r.split.clone(),
        quality: r.metadata.get("quality").and_then(serde_json::Value::as_f64),
        redactions: r.scrub_report.as_ref().map_or(0, |s| s.redactions),
        // a candidate is not cleaned yet: its markers would be none, so none are shown
        markers: if r.scrub_report.is_some() {
            markers(&[r.input.as_str(), r.expected_output.as_deref().unwrap_or_default()])
        } else {
            Vec::new()
        },
        similar: r.metadata.get("duplicate_similarity").and_then(serde_json::Value::as_f64),
    };
    d.sample = recs.iter().filter(|r| r.status == ItemStatus::Approved).take(50).map(sample).collect();
    d.pending_sample = recs
        .iter()
        .filter(|r| matches!(r.status, ItemStatus::Candidate | ItemStatus::Scrubbed))
        .take(50)
        .map(sample)
        .collect();
    if !v.sealed {
        let (_, _, report) = train_curate::export::training_items(store, v.id).map_err(e)?;
        d.contaminated = report
            .contaminated
            .into_iter()
            .map(|h| {
                let rec = recs.iter().find(|r| r.id == h.item);
                // the report names the frozen item (the one sharing the most 13-grams, for that reason) and the count
                let against = h.eval_item.as_ref().and_then(|id| frozen.iter().find(|(_, f)| &f.id == id).map(|(n, _)| *n));
                ContaminatedItem {
                    title: rec.map_or_else(|| h.item.clone(), |r| item_label(&r.input, r.expected_output.as_deref())),
                    id: h.item,
                    reason: h.reason,
                    eval_item: h.eval_item,
                    shared_grams: h.shared_grams,
                    against,
                }
            })
            .collect();
    }
    // the versions from before migration 8 have no date
    let last_approval = "(SELECT MAX(i.approved_ns) FROM dataset_items i WHERE i.version_id = v.id)";
    let mut st = store
        .conn()
        .prepare(&format!(
            "SELECT v.n, v.sealed,
                    (SELECT COUNT(*) FROM dataset_items i WHERE i.version_id = v.id AND i.status = 'approved' AND {}),
                    COALESCE(v.created_ns, {last_approval}), v.id
             FROM dataset_versions v WHERE v.dataset_id = ?1 ORDER BY v.n DESC LIMIT 20",
            store.kept_item_sql("i")
        ))
        .map_err(e)?;
    d.versions = st
        .query_map([ds.id], |r| {
            Ok(VersionLine {
                n: r.get(0)?,
                sealed: r.get::<_, i64>(1)? != 0,
                withheld: store.withheld_items(r.get(4)?).map_or(0, |v| v.len() as i64),
                items: r.get(2)?,
                date_ns: r.get(3)?,
            })
        })
        .map_err(e)?
        .collect::<std::result::Result<_, _>>()
        .map_err(e)?;
    // (every status and every version: the list above has the approved ones of the latest twenty)
    d.all_items = store
        .conn()
        .query_row("SELECT COUNT(*) FROM dataset_items i JOIN dataset_versions v ON v.id = i.version_id WHERE v.dataset_id = ?1", [ds.id], |r| r.get(0))
        .map_err(e)?;
    let created: Option<i64> = store
        .conn()
        .query_row("SELECT created_ns FROM dataset_versions WHERE id = ?1", [v.id], |r| r.get(0))
        .map_err(e)?;
    d.created_ns = created.or(d.created_ns);
    if let Some(dir) = store.path().parent() {
        d.runs = runs_of(&crate::cycle::Paths::for_data(dir).runs, name);
    }
    Ok(d)
}

/// The finished training runs in `runs` (one folder each, with the runner's `estado.json`) whose export card names
/// `dataset`, newest first.
pub fn runs_of(runs: &Path, dataset: &str) -> Vec<RunUse> {
    let mut out: Vec<RunUse> = std::fs::read_dir(runs)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let st = train_runner::run::RunState::read(&e.path())?;
            let card: train_curate::export::ExportCard = serde_json::from_value(st.dataset?).ok()?;
            (card.dataset == dataset && st.success == Some(true)).then(|| RunUse {
                name: e.file_name().to_string_lossy().into_owned(),
                version: card.version,
                ended_ns: st.ended_ns.unwrap_or(st.started_ns),
            })
        })
        .collect();
    out.sort_by(|a, b| b.ended_ns.cmp(&a.ended_ns).then(b.name.cmp(&a.name)));
    out
}

/// The similarity the pipeline wrote when it set a duplicate aside ("duplicado de x (semelhança 0.97)").
fn duplicate_similarity(reason: &str) -> Option<f64> {
    if !reason.starts_with("duplicado") {
        return None;
    }
    let tail = reason.rsplit("semelhança ").next().unwrap_or_default();
    Some(tail.trim_end_matches(')').trim().parse::<f64>().unwrap_or(0.0))
}

/// The items `which` picks, as the review shows them: the whole text, since what is approved is all of it.
fn review_items(store: &Store, which: &str, order: &str, limit: usize) -> Result<Vec<PendingItem>> {
    let mut st = store
        .conn()
        .prepare(&format!(
            "SELECT i.id, d.name, d.kind, i.status, i.provenance,
                    (i.taint != 0 OR i.tainted_override != 0 OR i.provenance LIKE 'external%'),
                    i.input, i.expected_output, i.metadata,
                    CASE WHEN json_valid(i.metadata) THEN json_extract(i.metadata, '$.quality') END,
                    i.split, i.scrub_report, i.reject_reason, t.session_id, t.start_ns, t.model, t.tok_in + t.tok_out
             FROM dataset_items i
             JOIN dataset_versions v ON v.id = i.version_id
             JOIN datasets d ON d.id = v.dataset_id
             LEFT JOIN traces t ON t.id = i.source_trace AND t.withheld = 0
             WHERE {which}
             ORDER BY {order} LIMIT {limit}"
        ))
        .map_err(e)?;
    let rows = st
        .query_map([], |r| {
            let metadata: serde_json::Value =
                r.get::<_, Option<String>>(8)?.and_then(|m| serde_json::from_str(&m).ok()).unwrap_or_default();
            let said = |k: &str| metadata["signals"][k] == true;
            let report: Option<train_core::privacy::ScrubReport> =
                r.get::<_, Option<String>>(11)?.and_then(|t| serde_json::from_str(&t).ok());
            let status: String = r.get(3)?;
            Ok(PendingItem {
                id: r.get(0)?,
                dataset: r.get(1)?,
                dataset_kind: r.get(2)?,
                failed: train_curate::pipeline::scrub_failed(&metadata),
                status,
                provenance: r.get(4)?,
                tainted: r.get::<_, i64>(5)? != 0,
                input: r.get(6)?,
                output: r.get(7)?,
                quality: r.get(9)?,
                quality_reasons: metadata["quality_reasons"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect())
                    .unwrap_or_default(),
                kind: metadata["kind"].as_str().map(str::to_owned),
                undone: said("undo"),
                edited: said("edited") || metadata["edited_here"] == true,
                split: r.get(10)?,
                redactions: report.map_or(0, |s| s.redactions),
                reject_reason: r.get(12)?,
                session: r.get(13)?,
                when_ns: r.get(14)?,
                model: r.get(15)?,
                tokens: r.get(16)?,
            })
        })
        .map_err(e)?;
    rows.collect::<std::result::Result<_, _>>().map_err(e)
}

pub fn load_curation(store: &Store) -> Result<Curation> {
    let c = store.conn();
    let mut out = Curation::default();
    let mut st = c
        .prepare(&format!(
            "SELECT d.name, d.kind, v.n, v.sealed,
                    SUM(i.status='candidate'), SUM(i.status='scrubbed'), SUM(i.status='approved'),
                    SUM(i.status='rejected'),
                    SUM(i.taint != 0 OR i.provenance LIKE 'external%'), v.id
             FROM datasets d
             JOIN dataset_versions v ON v.dataset_id = d.id
              AND v.n = (SELECT MAX(n) FROM dataset_versions WHERE dataset_id = d.id)
             LEFT JOIN dataset_items i ON i.version_id = v.id AND {}
             GROUP BY d.id ORDER BY d.id",
            store.kept_item_sql("i")
        ))
        .map_err(e)?;
    out.datasets = st
        .query_map([], |r| {
            let n = |i: usize| r.get::<_, Option<i64>>(i).map(|v| v.unwrap_or(0));
            Ok(DatasetRow {
                name: r.get(0)?,
                kind: r.get(1)?,
                version: r.get(2)?,
                sealed: r.get::<_, i64>(3)? != 0,
                candidate: n(4)?,
                scrubbed: n(5)?,
                approved: n(6)?,
                rejected: n(7)?,
                external: n(8)?,
                withheld: store.withheld_items(r.get(9)?).map_or(0, |v| v.len() as i64),
            })
        })
        .map_err(e)?
        .collect::<std::result::Result<_, _>>()
        .map_err(e)?;
    out.pending = review_items(store, &store.waiting_item_sql("i"), "10 DESC, i.rowid", 200)?;
    let kept = store.kept_item_sql("i");
    let open = "v.sealed = 0";
    out.approved =
        review_items(store, &format!("i.status = 'approved' AND {open} AND {kept}"), "i.approved_ns DESC, i.rowid", 100)?;
    out.rejected = review_items(store, &format!("i.status = 'rejected' AND {open} AND {kept}"), "i.rowid DESC", 100)?;
    (out.pending_total, out.pending_external) = c
        .query_row(
            &format!(
                "SELECT COUNT(*), COALESCE(SUM(taint != 0 OR provenance LIKE 'external%'), 0)
                 FROM dataset_items i WHERE {}",
                store.waiting_item_sql("i")
            ),
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .map_err(e)?;
    let mut st = c
        .prepare(
            "SELECT prompt_name, prompt_version, COUNT(*), COUNT(DISTINCT trace_tid), MIN(start_ns), MAX(start_ns)
             FROM observations WHERE prompt_name IS NOT NULL AND prompt_name != '' AND outside != 2
             GROUP BY 1, 2 ORDER BY 1, 2 DESC LIMIT 200",
        )
        .map_err(e)?;
    out.prompts = st
        .query_map([], |r| {
            Ok(PromptUse {
                name: r.get(0)?,
                version: r.get(1)?,
                calls: r.get(2)?,
                traces: r.get(3)?,
                first_ns: r.get(4)?,
                last_ns: r.get(5)?,
            })
        })
        .map_err(e)?
        .collect::<std::result::Result<_, _>>()
        .map_err(e)?;
    out.prompt_versions_stored = c
        .query_row("SELECT COUNT(*) FROM prompts", [], |r| r.get(0))
        .map_err(e)?;
    out.withheld = count(store, "SELECT COUNT(*) FROM withheld_items", &[])?;
    out.prompt_texts = store
        .prompt_texts_with_config(400)
        .map_err(e)?
        .into_iter()
        .map(|(name, version, body, config)| PromptText { name, version, body, config })
        .collect();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use train_core::time::NS_PER_SEC;

    #[test]
    fn counters_map_the_daemon_names() {
        let c = Counters::from_pairs(&[
            ("received_spans".into(), 10),
            ("stored_observations".into(), 7),
            ("dropped".into(), 2),
            ("span_cap_dropped".into(), 1),
            ("paused_dropped".into(), 3),
        ]);
        assert_eq!(
            (c.received, c.stored, c.dropped, c.paused_dropped),
            (10, 7, 3, 3)
        );
    }

    #[test]
    fn local_midnight_is_at_most_a_day_back() {
        let now = 1_764_000_000 * NS_PER_SEC + 123;
        let d = local_day_start(now);
        assert!(d <= now && now - d < NS_PER_DAY);
        assert_eq!(local_day_start(d), d);
    }

    #[test]
    fn latency_buckets_average_and_leave_gaps() {
        let g = |start: i64, ms: i64| GenRow {
            trace_id_hex: String::new(),
            start_ns: start,
            name: String::new(),
            trace_name: String::new(),
            model: None,
            tok_in: 0,
            tok_out: 0,
            duration_ns: ms * 1_000_000,
            cost: 0.0,
        };
        let h = 3600 * NS_PER_SEC;
        let rows = [g(0, 100), g(10, 300), g(2 * h + 5, 50)];
        let s = latency_series(&rows, 0, 2 * h + 10, h);
        assert_eq!(s, vec![Some(200.0), None, Some(50.0)]);
        // the empty start goes, a gap in the middle stays, and one call alone still has a place
        assert_eq!(from_first_call(vec![None, None, Some(1.0), None, Some(2.0)]), [Some(1.0), None, Some(2.0)]);
        assert_eq!(from_first_call(vec![None, None, Some(1.0)]), [None, Some(1.0)]);
        // no call at all: nothing to cut, and nothing is drawn
        assert_eq!(from_first_call(vec![None; 3]), [None; 3]);
        assert!(from_first_call(Vec::new()).is_empty());
    }
}
