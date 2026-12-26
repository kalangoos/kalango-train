//! Caminho de escrita: lotes de observações e pontuações.

use crate::live::{Emitter, RunState};
use crate::withhold::{self, Why};
use crate::{json_text, roots, validate, Result, Store};
use rusqlite::{params, CachedStatement, Connection, OptionalExtension};
use std::collections::{HashMap, HashSet};
use train_core::{Approval, Observation, Provenance, Score, ScoreValue, SpanId, Taint, TraceId};

/// Campos do rastro que vêm do span raiz.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TraceFields {
    pub name: String,
    pub session_id: Option<String>,
    pub user_id: Option<String>,
    pub agent_id: Option<String>,
    pub tags: Vec<String>,
    pub release: Option<String>,
    pub version: Option<String>,
    pub input: Option<String>,
    pub output: Option<String>,
    pub metadata: serde_json::Value,
}

#[derive(Clone, Debug, PartialEq)]
pub struct IngestObs {
    pub obs: Observation,
    /// Presente quando o span é a raiz do rastro.
    pub root: Option<TraceFields>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IngestOutcome {
    pub observations: usize,
    pub traces_touched: usize,
    pub scores: usize,
    /// Stored spans that lost their content now (see `withhold.rs`).
    pub withdrawn: usize,
    /// Spans and scores the base refused, each one alone.
    pub rejected: usize,
}

/// The base refused a value: the fault is of the item being written, not of the base, and the others can
/// still be. Only asked of the statements that write what the item says: hiding and erasing must not fail.
fn of_an_item(e: &crate::StoreError) -> bool {
    use rusqlite::ErrorCode;
    match e {
        // these are of the base; with any other, what was being written is to blame
        crate::StoreError::Sqlite(e) => !matches!(
            e.sqlite_error_code(),
            Some(
                ErrorCode::DatabaseBusy
                    | ErrorCode::DatabaseLocked
                    | ErrorCode::ReadOnly
                    | ErrorCode::DiskFull
                    | ErrorCode::SystemIoFailure
                    | ErrorCode::DatabaseCorrupt
                    | ErrorCode::NotADatabase
                    | ErrorCode::CannotOpen
                    | ErrorCode::OutOfMemory
                    | ErrorCode::OperationInterrupted
                    | ErrorCode::OperationAborted
                    | ErrorCode::PermissionDenied
                    | ErrorCode::AuthorizationForStatementDenied
                    | ErrorCode::ApiMisuse
                    | ErrorCode::SchemaChanged
                    | ErrorCode::FileLockingProtocolFailed
                    | ErrorCode::InternalMalfunction
            )
        ),
        crate::StoreError::Json(_) => true,
        _ => false,
    }
}

struct TraceState {
    /// Something of it waits in the `held_*` tables.
    held: bool,
    tid: i64,
    /// The process that sent its root, or (`owns` false) the last one to send any span of it in the batch.
    emitter: Option<Emitter>,
    owns: bool,
    /// What its content is under (`traces.withheld`).
    withheld: i64,
    /// Running or interrupted before this batch.
    was_open: bool,
    /// May have tags of an earlier version of its root.
    tagged: bool,
    /// New in this batch, with its root, and every span of it in its place and ended: done without asking the base.
    whole: bool,
    taint: Taint,
    prov: Provenance,
    tools: HashSet<String>,
}

impl TraceState {
    /// The trace as it is in the base, or a new line for it. The line stays also when its only span is refused: what that one
    /// said of the turn (a secret, its taint) is for the spans that come later.
    fn of(c: &Connection, id: &TraceId, start_ns: i64, end_ns: i64) -> Result<Self> {
        let existing = c
            .prepare_cached("SELECT tid, taint, provenance, run_state, withheld, tid IN (SELECT tid FROM held_traces) FROM traces WHERE id=?1")?
            .query_row([&id.as_bytes()[..]], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, i64>(3)?,
                    r.get::<_, i64>(4)?,
                    r.get::<_, bool>(5)?,
                ))
            })
            .optional()?;
        let is_new = existing.is_none();
        let (tid, taint, prov, was, withheld, held) = match existing {
            Some((tid, t, p, s, w, h)) => (tid, Taint::from_bits(t as u8), prov_from_str(&p), s, w, h),
            None => {
                c.prepare_cached("INSERT INTO traces(id, start_ns, end_ns) VALUES(?1, ?2, ?3)")?
                    .execute(params![&id.as_bytes()[..], start_ns, end_ns])?;
                (c.last_insert_rowid(), Taint::NONE, Provenance::User, 0, withhold::NONE, false)
            }
        };
        Ok(TraceState {
            tid,
            emitter: None,
            owns: false,
            withheld,
            was_open: RunState::from_code(was) != RunState::Done,
            tagged: !is_new,
            whole: is_new,
            held,
            taint,
            prov,
            tools: HashSet::new(),
        })
    }
}

/// The value columns of a score: number, text, kind.
pub(crate) fn score_columns(v: &ScoreValue) -> (Option<f64>, Option<&str>, &'static str) {
    match v {
        ScoreValue::Num(v) => (Some(*v), None, "num"),
        ScoreValue::Bool(b) => (Some(f64::from(u8::from(*b))), None, "bool"),
        ScoreValue::Cat(c) => (None, Some(c), "cat"),
    }
}

/// Writes lines of the text index. It holds its statements open for the whole batch: taken from the cache for each trace
/// they cost 30% of the ingestion (measured; probably prepared again each time).
pub(crate) struct TextIndex<'c> {
    info: CachedStatement<'c>,
    content: Option<CachedStatement<'c>>,
    del: CachedStatement<'c>,
    ins: CachedStatement<'c>,
}

impl<'c> TextIndex<'c> {
    pub(crate) fn new(c: &'c Connection, index_content: bool) -> Result<Self> {
        let content = "SELECT group_concat(COALESCE(input,'') || ' ' || COALESCE(output,''), ' ')
             FROM observations WHERE trace_tid=?1 AND outside != 2 AND (SELECT withheld FROM traces WHERE tid=?1)=0";
        Ok(TextIndex {
            info: c.prepare_cached(&format!(
                "SELECT CASE WHEN withheld=0 THEN name ELSE {} END, COALESCE(session_id,''), COALESCE(agent_id,''),
                        CASE WHEN withheld=0 THEN tags ELSE '[]' END,
                        (SELECT group_concat(tool,' ') FROM trace_tools WHERE tid=?1
                           AND (t.withheld=0 OR tool NOT GLOB '*[^A-Za-z0-9_.:-]*')),
                        (SELECT group_concat(DISTINCT model) FROM observations o WHERE trace_tid=?1 AND model IS NOT NULL AND {}
                           AND (t.withheld=0 OR model NOT GLOB '*[^A-Za-z0-9_.:-]*'))
                 FROM traces t WHERE tid=?1",
                withhold::held_title(),
                roots::may_say("o", "model")
            ))?,
            content: index_content.then(|| c.prepare_cached(content)).transpose()?,
            del: c.prepare_cached("DELETE FROM trace_fts WHERE rowid=?1")?,
            ins: c.prepare_cached(
                "INSERT INTO trace_fts(rowid,name,session,agent,tags,tools,models,content_text) VALUES(?1,?2,?3,?4,?5,?6,?7,?8)",
            )?,
        })
    }

    /// Writes the trace's line again, from what is stored. Returns its session ("" without one).
    pub(crate) fn write(&mut self, tid: i64) -> Result<String> {
        let (name, session, agent, tags_json, tools, models) = self.info.query_row([tid], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, Option<String>>(4)?,
                r.get::<_, Option<String>>(5)?,
            ))
        })?;
        let tags: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();
        let content = match &mut self.content {
            Some(q) => q.query_row([tid], |r| r.get::<_, Option<String>>(0))?.unwrap_or_default(),
            None => String::new(),
        };
        self.del.execute([tid])?;
        self.ins.execute(params![
            tid,
            name,
            session,
            agent,
            tags.join(" "),
            tools.unwrap_or_default(),
            models.unwrap_or_default(),
            content
        ])?;
        Ok(session)
    }
}

/// The traces of which `items` has the root and every span, ended and in its place.
fn complete_turns(items: &[IngestObs], file: bool) -> HashSet<TraceId> {
    type Turn = (Option<SpanId>, bool, Vec<roots::Link<SpanId>>);
    let mut turns: HashMap<TraceId, Turn> = HashMap::new();
    for i in items {
        let t = turns.entry(i.obs.trace_id).or_insert((None, true, Vec::new()));
        if i.root.is_some() {
            t.0.get_or_insert(i.obs.id);
        }
        t.1 &= i.obs.state.is_ended();
        t.2.push((i.obs.id, i.obs.parent_id, None));
    }
    let placed = |root, links: &[_]| file || roots::places(root, links).iter().all(|p| *p == roots::Place::Inside);
    turns
        .into_iter()
        .filter(|(_, (root, ended, links))| *ended && root.is_some_and(|r| placed(r, links)))
        .map(|(id, _)| id)
        .collect()
}

fn prov_from_str(s: &str) -> Provenance {
    s.parse().unwrap_or(Provenance::Unknown)
}

impl Store {
    /// Grava um lote numa única transação. Idempotente por `(trace_id, span_id)`: reenviar o mesmo span
    /// substitui a linha e as agregações do rastro são recalculadas.
    ///
    /// Who sent it is unknown here: a trace without an end is "running" only until the silence passes its limit.
    pub fn ingest(&mut self, items: &[IngestObs], scores: &[Score]) -> Result<IngestOutcome> {
        self.ingest_from(items, scores, &[])
    }

    /// A file: what is in it is complete, so nothing of it waits for a parent or is outside its turn (`roots.rs`).
    pub(crate) fn ingest_file(&mut self, items: &[IngestObs], scores: &[Score]) -> Result<IngestOutcome> {
        self.ingest_batch(items, scores, &[], true)
    }

    /// Turns that had a secret, said by a batch that could not be written: cleaned now, if the base takes it.
    pub fn settle_secrets(&mut self) -> Result<()> {
        if !self.secrets.is_empty() {
            self.ingest(&[], &[])?;
        }
        Ok(())
    }

    /// [`Self::ingest`] knowing who sent each item: `senders` are runs of `items`, as `(end index, process)`, in
    /// order. An item the base cannot store is left out alone, and counted. What the batch says as a whole (who had a secret,
    /// which root came first, the taint, who sent what) is always read from all of it, what was refused included.
    pub fn ingest_from(
        &mut self,
        items: &[IngestObs],
        scores: &[Score],
        senders: &[(usize, Option<Emitter>)],
    ) -> Result<IngestOutcome> {
        self.ingest_batch(items, scores, senders, false)
    }

    fn ingest_batch(
        &mut self,
        items: &[IngestObs],
        scores: &[Score],
        senders: &[(usize, Option<Emitter>)],
        file: bool,
    ) -> Result<IngestOutcome> {
        let mut checked = std::borrow::Cow::Borrowed(items);
        if !items.iter().all(|i| validate::fine_numbers(&i.obs)) {
            checked.to_mut().iter_mut().for_each(|i| validate::numbers(&mut i.obs));
        }
        let items = &checked[..];
        // a secret in the context of one span holds back the content of the whole turn, whatever the order
        for i in items.iter().filter(|i| withhold::marked(&i.obs)) {
            self.secrets.entry(i.obs.trace_id).or_insert(i.obs.start_ns);
        }
        let secret = std::mem::take(&mut self.secrets);
        let done = match self.ingest_whole(items, scores, senders, &secret, file, false) {
            // nothing was written: again, now able to undo one item
            Ok(None) => self.ingest_whole(items, scores, senders, &secret, file, true),
            r => r,
        };
        if done.is_err() {
            // the batch is lost, but not that these turns had a secret: the next one that is written says so
            self.secrets = secret;
        }
        Ok(done?.unwrap_or_default())
    }

    /// One transaction. `undo`: each item can be taken back by itself; without it, `None` when the base refuses one.
    fn ingest_whole(
        &mut self,
        items: &[IngestObs],
        scores: &[Score],
        senders: &[(usize, Option<Emitter>)],
        secret: &HashMap<TraceId, i64>,
        file: bool,
        undo: bool,
    ) -> Result<Option<IngestOutcome>> {
        let run_ns = self.run_ns;
        let index_content = self.opts.index_content;
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let mut out = IngestOutcome::default();

        // 1. taint próprio de cada observação (declarado + o que a procedência externa introduz)
        // Procedência externa SEM tipo (`external:unknown`) só vale como taint quando o emissor não declarou os tipos
        // específicos: a lista declarada manda (o tipo genérico não pode virar um tipo espúrio).
        let own: Vec<Taint> = items
            .iter()
            .map(|i| {
                let generic =
                    i.obs.provenance == Provenance::External(train_core::ExternalKind::Unknown);
                if generic && !i.obs.taint.is_empty() {
                    i.obs.taint
                } else {
                    i.obs.taint.union(i.obs.provenance.taint())
                }
            })
            .collect();

        // the turns that come complete in this batch: nearly all of them, and nothing has to be asked of the base
        let complete: HashSet<TraceId> = if undo { HashSet::new() } else { complete_turns(items, file) };
        let mut traces: HashMap<TraceId, TraceState> = HashMap::new();
        let mut order: Vec<TraceId> = Vec::new();

        {
            let mut ins_obs = tx.prepare_cached(
                "INSERT INTO observations(trace_tid,id,parent_id,kind,name,start_ns,end_ns,model,model_params,input,output,
                   usage_in,usage_out,cost,level,status_message,finish_reason,prompt_name,prompt_version,tool_name,tool_level,
                   tool_read_only,approval,provenance,prov_rank,taint,own_taint,metadata,tool_call_id,intro_taint,state,outside)
                 VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,?23,?24,?25,?26,?26,?27,?28,?29,?30,?31)
                 ON CONFLICT(trace_tid,id) DO UPDATE SET
                   parent_id=excluded.parent_id, kind=excluded.kind, name=excluded.name, start_ns=excluded.start_ns,
                   end_ns=excluded.end_ns, model=excluded.model, model_params=excluded.model_params, input=excluded.input,
                   output=excluded.output, usage_in=excluded.usage_in, usage_out=excluded.usage_out, cost=excluded.cost,
                   level=excluded.level, status_message=excluded.status_message, finish_reason=excluded.finish_reason,
                   prompt_name=excluded.prompt_name, prompt_version=excluded.prompt_version, tool_name=excluded.tool_name,
                   tool_level=excluded.tool_level, tool_read_only=excluded.tool_read_only, approval=excluded.approval,
                   provenance=excluded.provenance, prov_rank=excluded.prov_rank, taint=excluded.taint, own_taint=excluded.own_taint, metadata=excluded.metadata,
                   tool_call_id=excluded.tool_call_id, intro_taint=excluded.intro_taint, state=excluded.state
                 -- the start of a span that already ended (late, or sent again) does not reopen it
                 WHERE excluded.state = 0 OR observations.state != 0",
            )?;
            let mut ins_tool =
                tx.prepare_cached("INSERT OR IGNORE INTO trace_tools(tid, tool) VALUES(?1, ?2)")?;
            // The ids stay when a version leaves them out; the content does not: it is the one of the version of the
            // root written now. An open root may carry text that the closing one withholds (a secret came up).
            let mut set_root = tx.prepare_cached(
                "UPDATE traces SET name=?2, session_id=COALESCE(?3,session_id), user_id=COALESCE(?4,user_id),
                   agent_id=COALESCE(?5,agent_id), tags=?6, release=COALESCE(?7,release), version=COALESCE(?8,version),
                   input=?9, output=?10, metadata=?11, has_root=1, root_id=?12
                 WHERE tid=?1 AND (root_id IS NULL OR root_id=?12)",
            )?;
            let mut ins_tag =
                tx.prepare_cached("INSERT OR IGNORE INTO trace_tags(tid, tag) VALUES(?1, ?2)")?;

            let mut del_tags = tx.prepare_cached("DELETE FROM trace_tags WHERE tid=?1")?;
            let mut sender_at = 0;
            for (idx, it) in items.iter().enumerate() {
                let o = &it.obs;
                while senders.get(sender_at).is_some_and(|s| s.0 <= idx) {
                    sender_at += 1;
                }
                let emitter = senders.get(sender_at).and_then(|s| s.1);
                // rastro
                if let std::collections::hash_map::Entry::Vacant(slot) = traces.entry(o.trace_id) {
                    order.push(o.trace_id);
                    let mut t = TraceState::of(&tx, &o.trace_id, o.start_ns, o.end_ns)?;
                    t.whole &= complete.contains(&o.trace_id);
                    slot.insert(t);
                }
                let ts = traces.get_mut(&o.trace_id).expect("inserido acima");
                // whatever the sender put there, the start of a span brings only its structure
                let why = if !o.state.is_ended() {
                    Some(Why::Open)
                } else if ts.withheld == withhold::SECRET || secret.contains_key(&o.trace_id) {
                    Some(Why::Secret)
                } else {
                    None
                };
                let without = why.map(|w| withhold::bare(&tx, it, w));
                let it = without.as_ref().unwrap_or(it);
                let o = &it.obs;

                let t = own[idx];

                let prov = o.provenance;
                ts.taint = ts.taint.union(t);
                ts.prov = Provenance::worst(ts.prov, prov);
                if undo {
                    tx.execute_batch("SAVEPOINT item")?;
                }
                let mut store = || -> Result<(bool, bool)> {
                    let written = ins_obs.execute(params![
                        ts.tid,
                        &o.id.as_bytes()[..],
                        o.parent_id.as_ref().map(|p| p.as_bytes().to_vec()),
                        o.kind.code(),
                        o.name,
                        o.start_ns,
                        o.end_ns,
                        o.model,
                        o.model_params.as_ref().and_then(json_text),
                        o.input,
                        o.output,
                        o.usage_in,
                        o.usage_out,
                        o.cost,
                        o.level.code(),
                        o.status_message,
                        o.finish_reason,
                        o.prompt_name,
                        o.prompt_version,
                        o.tool_name,
                        o.tool_level,
                        o.tool_read_only,
                        o.approval.map(Approval::as_str),
                        prov.to_string(),
                        prov.rank(),
                        t.bits(),
                        json_text(&o.metadata),
                        o.tool_call_id,
                        o.intro_taint.bits(),
                        o.state.code(),
                        // where it is, is written down once: a span sent again keeps its place
                        match ts.whole {
                            _ if file => roots::WHOLE,
                            true => roots::INSIDE,
                            false => roots::WAITS,
                        },
                    ])? > 0;
                    if let Some(tn) = o.tool_name.as_ref().filter(|t| !ts.tools.contains(*t)) {
                        ins_tool.execute(params![ts.tid, tn])?;
                    }
                    let Some(root) = it.root.as_ref().filter(|_| written) else { return Ok((written, false)) };
                    let tags_json = serde_json::to_string(&root.tags)?;
                    let is_its = set_root.execute(params![
                        ts.tid,
                        root.name,
                        // ids in every mode, never words
                        crate::ids::label(&tx, root.session_id.as_deref()),
                        crate::ids::label(&tx, root.user_id.as_deref()),
                        root.agent_id,
                        tags_json,
                        root.release,
                        root.version,
                        root.input,
                        root.output,
                        json_text(&root.metadata),
                        &o.id.as_bytes()[..],
                    ])? > 0;
                    // another root has nothing to say about the turn
                    if is_its {
                        if ts.tagged {
                            del_tags.execute([ts.tid])?;
                        }
                        for tag in &root.tags {
                            ins_tag.execute(params![ts.tid, tag])?;
                        }
                    }
                    Ok((written, is_its))
                };
                let (written, is_its) = match store() {
                    Ok(x) => x,
                    Err(e) if of_an_item(&e) => {
                        if !undo {
                            return Ok(None);
                        }
                        tx.execute_batch("ROLLBACK TO item; RELEASE item")?;
                        out.rejected += 1;
                        ts.whole = false;
                        if it.root.is_some() {
                            // it came first all the same: no other root takes its place
                            tx.prepare_cached("UPDATE traces SET root_id=?2 WHERE tid=?1 AND root_id IS NULL")?
                                .execute(params![ts.tid, &o.id.as_bytes()[..]])?;
                        }
                        continue;
                    }
                    Err(e) => return Err(e),
                };
                if undo {
                    tx.execute_batch("RELEASE item")?;
                }
                ts.tagged |= is_its;
                if written && ts.held {
                    withhold::forget_span(&tx, ts.tid, &o.id)?;
                }
                let root = o.parent_id.is_none();
                if emitter.is_some() && (root || !ts.owns) {
                    ts.emitter = emitter;
                    ts.owns = root;
                }
                out.observations += 1;
                if let Some(tn) = &o.tool_name {
                    ts.tools.insert(tn.clone());
                }
            }
            // a secret said by a batch that was lost, of a turn this one does not have
            for (id, start) in secret {
                if let std::collections::hash_map::Entry::Vacant(slot) = traces.entry(*id) {
                    order.push(*id);
                    slot.insert(TraceState::of(&tx, id, *start, *start)?);
                }
            }
        }

        // the version that says it was a secret may have just replaced the text itself, so this does not count spans
        let mut clean = false;
        for id in &order {
            let ts = &traces[id];
            if ts.withheld != withhold::SECRET && secret.contains_key(id) {
                out.withdrawn += withhold::withhold(&tx, ts.tid, Why::Secret)?;
                clean = true;
            }
        }
        if clean {
            crate::items::erase_sealed(&tx)?;
        }

        // a draft of the person does not keep the number of a version the agent uses
        let used: HashSet<(&str, i64)> = items
            .iter()
            .filter_map(|i| Some((i.obs.prompt_name.as_deref()?, i.obs.prompt_version?)))
            .collect();
        for (name, version) in used {
            crate::registry::clear_number(&tx, name, version)?;
        }

        // 2. recalcula as agregações dos rastros tocados
        {
            let mut agg = tx.prepare_cached(&format!(
                "UPDATE traces SET
                   (start_ns, end_ns, obs_count, err_count, tok_in, tok_out, cost, model, run_state) =
                   (SELECT COALESCE(MIN(start_ns), traces.start_ns), COALESCE(MAX(end_ns), traces.end_ns), COUNT(*), COALESCE(SUM(level=2),0), {},
                           {}, TOTAL(cost),
                           (SELECT model FROM observations m WHERE m.trace_tid=?1 AND m.model IS NOT NULL AND {}
                              ORDER BY m.start_ns LIMIT 1),
                           CASE WHEN ?4 THEN 1
                                WHEN COALESCE(SUM(state=0 AND id=traces.root_id), 0) = 0 THEN 2
                                ELSE 0 END
                    FROM observations WHERE trace_tid=?1),
                   taint=?2, provenance=?3
                 WHERE tid=?1",
                crate::sum("usage_in"),
                crate::sum("usage_out"),
                roots::may_say("m", "model")
            ))?;
            let mut get_state = tx.prepare_cached("SELECT run_state FROM traces WHERE tid=?1")?;
            // the process that owns the root stays: another one, that sent a span of the same trace, says nothing of it
            let mut set_open = tx.prepare_cached(
                "INSERT INTO open_traces(tid,pid,pid_start,owns,seen_run) VALUES(?1,?2,?3,?4,?5)
                 ON CONFLICT(tid) DO UPDATE SET
                   pid=CASE WHEN excluded.pid IS NULL OR owns > excluded.owns THEN pid ELSE excluded.pid END,
                   pid_start=CASE WHEN excluded.pid IS NULL OR owns > excluded.owns THEN pid_start ELSE excluded.pid_start END,
                   owns=MAX(owns, excluded.owns), seen_run=excluded.seen_run",
            )?;
            let mut set_closed = tx.prepare_cached("DELETE FROM open_traces WHERE tid=?1")?;
            for tid in &order {
                let ts = &traces[tid];
                let whole = ts.whole;
                // the index is written below, for every trace of the batch
                let has_secret = ts.withheld == withhold::SECRET || secret.contains_key(tid);
                let open = if whole {
                    false
                } else if has_secret {
                    roots::look(&tx, ts.tid)?.open()
                } else {
                    let left = roots::settle(&tx, ts.tid, false)?;
                    clean |= left.changed;
                    left.open
                };
                agg.execute(params![ts.tid, ts.taint.bits(), ts.prov.to_string(), open])?;
                if whole {
                    continue; // nearly all of them: a finished turn costs nothing more
                }
                let state: i64 = get_state.query_row([ts.tid], |r| r.get(0))?;
                if RunState::from_code(state) == RunState::Running {
                    set_open.execute(params![
                        ts.tid,
                        ts.emitter.map(|e| e.pid),
                        ts.emitter.map(|e| e.start as i64),
                        ts.owns,
                        run_ns
                    ])?;
                } else if ts.was_open {
                    set_closed.execute([ts.tid])?;
                }
                if !secret.contains_key(tid) {
                    withhold::settle(&tx, ts.tid, RunState::from_code(state), ts.withheld, run_ns)?;
                }
            }
            out.traces_touched = order.len();

            // 3. taint efetivo (independe da ordem de chegada): cada observação leva o próprio taint e o dos
            //    ancestrais; gerações levam também o de tudo que começou antes delas; a raiz leva a união.
            let mut load = tx.prepare_cached(
                "SELECT oid, id, parent_id, kind, start_ns, own_taint, taint, intro_taint FROM observations WHERE trace_tid=?1",
            )?;
            let mut set_taint =
                tx.prepare_cached("UPDATE observations SET taint=?2 WHERE oid=?1")?;
            for tid in &order {
                let ts = &traces[tid];
                if ts.taint.is_empty() {
                    continue;
                }
                struct Row {
                    oid: i64,
                    id: Vec<u8>,
                    parent: Option<Vec<u8>>,
                    kind: i64,
                    start: i64,
                    own: u8,
                    cur: u8,
                    intro: u8,
                }
                let rows: Vec<Row> = load
                    .query_map([ts.tid], |r| {
                        Ok(Row {
                            oid: r.get(0)?,
                            id: r.get(1)?,
                            parent: r.get(2)?,
                            kind: r.get(3)?,
                            start: r.get(4)?,
                            own: r.get::<_, i64>(5)? as u8,
                            cur: r.get::<_, i64>(6)? as u8,
                            intro: r.get::<_, i64>(7)? as u8,
                        })
                    })?
                    .collect::<std::result::Result<_, _>>()?;
                let by_id: HashMap<&[u8], usize> = rows
                    .iter()
                    .enumerate()
                    .map(|(i, r)| (r.id.as_slice(), i))
                    .collect();
                let all = rows.iter().fold(0u8, |a, r| a | r.own);
                for (i, r) in rows.iter().enumerate() {
                    let mut eff = r.own;
                    // ancestrais (com limite, contra ciclos). A RAIZ não repassa a união do turno para baixo: ela
                    // declara o que o turno inteiro viu, mas cada observação só leva o que realmente a atinge.
                    let mut cur = r.parent.as_deref();
                    for _ in 0..64 {
                        let Some(p) = cur.and_then(|p| by_id.get(p)) else {
                            break;
                        };
                        if rows[*p].parent.is_some() {
                            eff |= rows[*p].own;
                        } else if r.start >= rows[*p].start {
                            // a raiz repassa só o que ELA introduz (`intro_taint`), a quem começa nela ou depois;
                            // a união declarada do turno (`own` da raiz) fica só no resumo
                            eff |= rows[*p].intro;
                        }
                        cur = rows[*p].parent.as_deref();
                    }
                    if r.parent.is_none() {
                        eff = all;
                    }
                    if r.kind == train_core::ObsKind::Generation.code() {
                        for (j, o) in rows.iter().enumerate() {
                            // em ordem de tempo, sem contar a raiz (a união do turno inclui o que vem depois)
                            if j != i && o.parent.is_some() && o.start <= r.start {
                                eff |= o.own;
                            }
                        }
                    }
                    if eff != r.cur {
                        set_taint.execute(params![r.oid, eff])?;
                    }
                }
            }

            // 4. sessões e FTS
            let mut sess = tx.prepare_cached(
                "INSERT INTO sessions(id, first_ns, last_ns, trace_count)
                 SELECT session_id, MIN(start_ns), MAX(end_ns), COUNT(*) FROM traces WHERE session_id=?1
                 ON CONFLICT(id) DO UPDATE SET first_ns=excluded.first_ns, last_ns=excluded.last_ns,
                   trace_count=excluded.trace_count",
            )?;
            let mut index = TextIndex::new(&tx, index_content)?;
            let mut sess_seen: HashSet<String> = HashSet::new();
            for tid in &order {
                let ts = &traces[tid];
                let session = index.write(ts.tid)?;
                if !session.is_empty() && sess_seen.insert(session.clone()) {
                    sess.execute([&session])?;
                }
            }
        }

        // 5. pontuações
        {
            let mut tid_of = tx.prepare_cached(
                // the last: it is of a span that is outside the turn, or that did not come while its turn was open
                "SELECT t.tid, t.withheld, t.tid IN (SELECT tid FROM held_traces),
                        ?2 IS NOT NULL AND t.root_id IS NOT NULL AND COALESCE(
                          (SELECT o.outside=1 FROM observations o WHERE o.trace_tid=t.tid AND o.id=?2),
                          t.run_state=0 AND NOT EXISTS(
                            SELECT 1 FROM observations r WHERE r.trace_tid=t.tid AND r.id=t.root_id AND r.outside=3))
                 FROM traces t WHERE t.id=?1",
            )?;
            let mut ins = tx.prepare_cached(
                "INSERT INTO scores(id,tid,obs_id,name,value_num,value_text,value_kind,source,comment,ts_ns)
                 VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)
                 ON CONFLICT(tid, id) DO UPDATE SET value_num=excluded.value_num, value_text=excluded.value_text,
                   value_kind=excluded.value_kind, comment=excluded.comment, ts_ns=excluded.ts_ns
                 WHERE scores.source = excluded.source",
            )?;
            for said in scores {
                if !validate::fine_score(said) {
                    out.rejected += 1;
                    continue;
                }
                let span = said.observation_id.as_ref().map(|o| o.as_bytes().to_vec());
                let Some((tid, withheld, held, outside)) = tid_of
                    .query_row(params![&said.trace_id.as_bytes()[..], span], |r| {
                        Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, bool>(2)?, r.get::<_, bool>(3)?))
                    })
                    .optional()?
                else {
                    continue; // pontuação de rastro desconhecido é ignorada
                };
                let mut left = said.clone();
                if withheld != withhold::NONE || outside {
                    withhold::strip_score(&tx, &mut left);
                }
                let s = &left;
                let (num, text, kind) = score_columns(&s.value);
                if undo {
                    tx.execute_batch("SAVEPOINT item")?;
                }
                let written = ins.execute(params![
                    s.id,
                    tid,
                    span,
                    s.name,
                    num,
                    text,
                    kind,
                    s.source.as_str(),
                    s.comment,
                    s.ts_ns
                ]);
                let written = match written.map_err(crate::StoreError::from) {
                    Ok(n) => n,
                    Err(e) if of_an_item(&e) => {
                        if !undo {
                            return Ok(None);
                        }
                        tx.execute_batch("ROLLBACK TO item; RELEASE item")?;
                        out.rejected += 1;
                        continue;
                    }
                    Err(e) => return Err(e),
                };
                if undo {
                    tx.execute_batch("RELEASE item")?;
                }
                if held && !outside && written > 0 {
                    withhold::hold_score(&tx, tid, &s.id, said)?;
                }
                out.scores += 1;
            }
        }
        tx.commit()?;
        if clean {
            // the pages are zeroed (`secure_delete`), but the older ones are still in the WAL. The batch is kept
            // whatever happens here: a reader in the way only delays it to the next checkpoint
            let _ = self.checkpoint();
        }
        Ok(Some(out))
    }

    /// Atalho de conveniência para pontuações isoladas (sinais do usuário etc.).
    pub fn add_scores(&mut self, scores: &[Score]) -> Result<usize> {
        Ok(self.ingest(&[], scores)?.scores)
    }
}
