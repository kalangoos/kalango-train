//! What is kept of a span whose content must not be: one that has not ended, any span of a turn that had a secret in
//! its context, and any span of a turn that was cut before its root ended (nobody said it was free of secrets).
//!
//! The structure stays: kind, times, ids, model, tokens, tool, approval, provenance. Every text goes: what is left is
//! numbers, words from closed lists and identifiers by their shape ([`validate::only_labels`]), the name included.
//!
//! A secret erases at once. A cut only hides at first: the turn may still end (the receiver may have been slow, not the
//! turn dead), and then its content comes back. Meanwhile its texts are not in the tables everything reads but in
//! `held_spans` and `held_scores`, which only this file knows. They are erased after [`crate::live::GRACE_NS`].

use crate::write::{IngestObs, TraceFields};
use crate::ids::{label, not_label};
use crate::roots::may_say;
use crate::{json_text, validate, Result, RunState, Store};
use rusqlite::{params, Connection};
use serde_json::{Map, Value};
use train_core::{ObsKind, Observation, Score, ScoreValue, SpanId, Trace, TraceId};

/// `traces.withheld`: nothing to hold back; a secret came up (final: later spans come in without content too); it was
/// cut before its root ended (hidden while it is in `held_traces`, erased after).
pub(crate) const NONE: i64 = 0;
pub(crate) const SECRET: i64 = 1;
pub(crate) const CUT: i64 = 2;

/// SQL over trace `t`: one of its spans says a secret was in the model's context. Same rule as [`marked`].
pub(crate) const SECRET_SPAN: &str = "EXISTS(SELECT 1 FROM observations m WHERE m.trace_tid=t.tid \
     AND m.metadata LIKE '%secret_in_context%' AND CASE WHEN json_valid(m.metadata) THEN \
       (json_type(m.metadata,'$.secret_in_context') IS NOT NULL \
         AND lower(trim(COALESCE(json_extract(m.metadata,'$.secret_in_context'),'?'))) NOT IN ('0','false')) \
       OR (json_type(m.metadata,'$.attrs.\"kalango.secret_in_context\"') IS NOT NULL \
         AND lower(trim(COALESCE(json_extract(m.metadata,'$.attrs.\"kalango.secret_in_context\"'),'?'))) NOT IN ('0','false')) \
       OR COALESCE(json_extract(m.metadata,'$.attrs.\"kalango.content.omitted\"'),'')='secret_in_context' ELSE 0 END)";

/// What the metadata of a span says when it has no content because it is outside the turn.
pub(crate) const OUTSIDE: &str = "outside_turn";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    Open,
    Secret,
    Cut,
    /// It does not descend from the root of its trace (`roots.rs`).
    Outside,
    /// Its parent did not arrive yet. Only in what is read: the base keeps the content.
    Waiting,
}

impl Why {
    fn mark(self) -> Option<&'static str> {
        match self {
            Why::Open => None,
            Why::Secret => Some("secret"),
            Why::Cut => Some("interrupted"),
            Why::Outside => Some(OUTSIDE),
            Why::Waiting => Some("waiting_parent"),
        }
    }
}

/// The span says a secret was in the model's context.
pub(crate) fn marked(o: &Observation) -> bool {
    let m = &o.metadata;
    let yes = |v: Option<&Value>| v.is_some_and(validate::says_secret);
    if m.is_null() {
        return false;
    }
    let attrs = m.get("attrs");
    yes(m.get("secret_in_context"))
        || yes(attrs.and_then(|a| a.get("kalango.secret_in_context")))
        || attrs
            .and_then(|a| a.get("kalango.content.omitted"))
            .and_then(Value::as_str)
            == Some("secret_in_context")
}

/// The metadata without free text: the validated ids and sizes, the numbers and flags, and the ids and fixed words the
/// receiver itself writes.
fn kept(meta: &Value, why: Why) -> Value {
    const WORDS: [&str; 6] = [
        "privacy_mode",
        "service",
        "flow_id",
        "error_type",
        "content_omitted",
        "result_omitted",
    ];
    let mut out = match validate::validated_metadata(meta).0 {
        Value::Object(m) => m,
        _ => Map::new(),
    };
    let plain = |v: &Value| v.is_boolean() || v.is_number();
    for (k, v) in meta.as_object().into_iter().flatten() {
        if plain(v) || (WORDS.contains(&k.as_str()) && v.is_string()) {
            out.insert(k.clone(), v.clone());
        }
    }
    let attrs = meta.get("attrs").and_then(Value::as_object);
    for (k, v) in attrs.into_iter().flatten() {
        let fixed = k == "kalango.content.omitted" && (v == "final_pass" || v == "secret_in_context");
        if plain(v) || fixed {
            let a = out.entry("attrs").or_insert_with(|| Value::Object(Map::new()));
            if let Value::Object(a) = a {
                a.insert(k.clone(), v.clone());
            }
        }
    }
    validate::label_metadata(&mut out);
    if let Some(w) = why.mark() {
        out.insert("content_omitted".into(), w.into());
    }
    if out.is_empty() {
        Value::Null
    } else {
        Value::Object(out)
    }
}

pub(crate) fn strip(o: &mut Observation, why: Why) {
    o.input = None;
    o.output = None;
    o.status_message = None;
    o.metadata = kept(&o.metadata, why);
    validate::only_labels(o);
    if why == Why::Open {
        o.model_params = None;
        o.finish_reason = None;
    }
}

/// The same for the trace: `spans` gives it the name of its root span, if it arrived.
pub(crate) fn strip_trace(c: &Connection, t: &mut Trace, spans: &[Observation]) {
    t.input = None;
    t.output = None;
    t.metadata = kept(&t.metadata, Why::Open);
    t.tags.clear();
    for id in [&mut t.session_id, &mut t.user_id, &mut t.agent_id] {
        *id = label(c, id.as_deref());
    }
    t.release.take_if(|v| !validate::is_label(v));
    t.version.take_if(|v| !validate::is_label(v));
    t.name = match spans.iter().find(|o| o.parent_id.is_none()) {
        Some(o) if validate::OPERATIONS.contains(&o.name.as_str()) => o.name.clone(),
        Some(_) => validate::ROOT_NAME.into(),
        None => String::new(),
    };
}

/// A copy of what arrived, without its content.
pub(crate) fn bare(c: &Connection, it: &IngestObs, why: Why) -> IngestObs {
    let mut obs = it.obs.clone();
    strip(&mut obs, why);
    let root = it.root.as_ref().map(|r| TraceFields {
        // the title of the turn can have words of the request; its line says the root's operation
        name: if validate::OPERATIONS.contains(&obs.name.as_str()) {
            obs.name.clone()
        } else {
            validate::ROOT_NAME.into()
        },
        session_id: label(c, r.session_id.as_deref()),
        user_id: label(c, r.user_id.as_deref()),
        agent_id: label(c, r.agent_id.as_deref()),
        tags: Vec::new(),
        release: r.release.clone().filter(|v| validate::is_label(v)),
        version: r.version.clone().filter(|v| validate::is_label(v)),
        input: None,
        output: None,
        metadata: kept(&r.metadata, Why::Open),
    });
    IngestObs { obs, root }
}

fn parse(m: Option<String>) -> Value {
    m.and_then(|m| serde_json::from_str(&m).ok())
        .unwrap_or(Value::Null)
}

/// Writes every text of a stored span.
fn write_span(c: &Connection, oid: i64, o: &Observation) -> Result<()> {
    c.prepare_cached(
        "UPDATE observations SET input=?2, output=?3, status_message=?4, name=?5, model=?6, model_params=?7,
           finish_reason=?8, prompt_name=?9, tool_name=?10, tool_level=?11, tool_call_id=?12, metadata=?13 WHERE oid=?1",
    )?
    .execute(params![
        oid,
        o.input,
        o.output,
        o.status_message,
        o.name,
        o.model,
        o.model_params.as_ref().and_then(json_text),
        o.finish_reason,
        o.prompt_name,
        o.tool_name,
        o.tool_level,
        o.tool_call_id,
        json_text(&o.metadata)
    ])?;
    Ok(())
}

/// The columns [`span_row`] reads.
const SPAN: &str = "oid, input, output, status_message, kind, name, parent_id, model, model_params, finish_reason, \
     prompt_name, tool_name, tool_level, tool_call_id, metadata";

/// The texts of a stored span. Its ids are not read: the observation only carries them.
fn span_row(r: &rusqlite::Row) -> rusqlite::Result<(i64, Observation)> {
    let trace = TraceId::from_slice(&[1; 16]).expect("not zero");
    let span = SpanId::from_slice(&[1; 8]).expect("not zero");
    let mut o = Observation::new(trace, span, ObsKind::from_code(r.get(4)?), r.get::<_, String>(5)?);
    o.input = r.get(1)?;
    o.output = r.get(2)?;
    o.status_message = r.get(3)?;
    o.parent_id = r.get::<_, Option<Vec<u8>>>(6)?.map(|_| span);
    o.model = r.get(7)?;
    o.model_params = Some(parse(r.get(8)?)).filter(|v| !v.is_null());
    o.finish_reason = r.get(9)?;
    o.prompt_name = r.get(10)?;
    o.tool_name = r.get(11)?;
    o.tool_level = r.get(12)?;
    o.tool_call_id = r.get(13)?;
    o.metadata = parse(r.get(14)?);
    Ok((r.get(0)?, o))
}

/// Span `oid` is not of the turn of its trace: its content goes for good, also what a cut turn had set aside. `false` when it
/// had none.
pub(crate) fn leave_out(c: &Connection, oid: i64) -> Result<bool> {
    c.prepare_cached("UPDATE observations SET outside=1 WHERE oid=?1 AND outside!=1")?
        .execute([oid])?;
    c.prepare_cached("DELETE FROM held_spans WHERE oid=?1")?
        .execute([oid])?;
    let (_, o) = c
        .prepare_cached(&format!("SELECT {SPAN} FROM observations WHERE oid=?1"))?
        .query_row([oid], span_row)?;
    let mut left = o.clone();
    strip(&mut left, Why::Outside);
    if left != o {
        write_span(c, oid, &left)?;
    }
    Ok(left != o)
}

/// Clears the stored spans of a trace (`Why::Open`: only those that did not end), by the same [`strip`] as everywhere.
/// `hold`: what they said goes to `held_spans`. Returns how many had content.
fn clear_spans(c: &Connection, tid: i64, why: Why, hold: bool) -> Result<usize> {
    let rows: Vec<(i64, Observation)> = c
        .prepare_cached(&format!(
            "SELECT {SPAN} FROM observations WHERE trace_tid=?1 AND (state != 0 OR ?2)
               AND NOT (?3 AND oid IN (SELECT oid FROM held_spans WHERE tid=?1))"
        ))?
        .query_map(params![tid, why != Why::Open, hold], span_row)?
        .collect::<std::result::Result<_, _>>()?;
    let mut had = 0;
    for (oid, mut o) in rows {
        had += usize::from(o.input.is_some() || o.output.is_some() || o.status_message.is_some());
        if hold {
            c.prepare_cached("INSERT OR REPLACE INTO held_spans(oid,tid,body) VALUES(?1,?2,?3)")?
                .execute(params![oid, tid, serde_json::to_string(&o)?])?;
        }
        strip(&mut o, why);
        write_span(c, oid, &o)?;
    }
    Ok(had)
}

/// The person defined this score, or the system gives it: its name, and that category of it, are no text of a turn.
fn defined(c: &Connection, name: &str, category: Option<&str>) -> bool {
    if validate::KNOWN_SCORE_NAMES.contains(&name) {
        return category.is_none();
    }
    let list: Option<String> = c
        .prepare_cached("SELECT categories FROM score_defs WHERE name=?1")
        .and_then(|mut q| q.query_row([name], |r| r.get(0)))
        .ok();
    let list: Option<Vec<String>> = list.and_then(|l| serde_json::from_str(&l).ok());
    list.is_some_and(|l| category.is_none_or(|x| l.iter().any(|d| d == x)))
}

/// A score of a trace whose content is held back: no comment, and of its words only the ones that were there before the
/// turn (a name or a category of a defined score) or that have the shape of an identifier.
pub(crate) fn strip_score(c: &Connection, s: &mut Score) {
    let plain = |v: &str| label(c, Some(v)).unwrap_or_default();
    s.comment = None;
    if let ScoreValue::Cat(x) = &mut s.value {
        if !defined(c, &s.name, Some(x)) {
            *x = plain(x);
        }
    }
    if !defined(c, &s.name, None) {
        s.name = plain(&s.name);
    }
    s.id = plain(&s.id);
}

/// What a score says in words: its id, its name, its category, its comment.
type Words = (String, String, Option<String>, Option<String>);

fn words_of(s: &Score) -> Words {
    let category = match &s.value {
        ScoreValue::Cat(c) => Some(c.clone()),
        _ => None,
    };
    (s.id.clone(), s.name.clone(), category, s.comment.clone())
}

fn write_score(c: &Connection, sid: i64, w: &Words) -> Result<()> {
    let n = c
        .prepare_cached("UPDATE OR IGNORE scores SET id=?2, name=?3, value_text=?4, comment=?5 WHERE sid=?1")?
        .execute(params![sid, w.0, w.1, w.2, w.3])?;
    if n == 0 {
        // the trace already has a score with that id: it is the same one, given before, and that line stays
        c.prepare_cached("DELETE FROM scores WHERE sid=?1")?
            .execute([sid])?;
    }
    Ok(())
}

/// Keeps what score `id` of trace `tid` (already stored without its words) said, for when the turn ends.
pub(crate) fn hold_score(c: &Connection, tid: i64, id: &str, said: &Score) -> Result<()> {
    c.prepare_cached(
        "INSERT OR REPLACE INTO held_scores(sid,tid,body) SELECT sid, tid, ?3 FROM scores WHERE tid=?1 AND id=?2",
    )?
    .execute(params![tid, id, serde_json::to_string(&words_of(said))?])?;
    Ok(())
}

fn clear_scores(c: &Connection, tid: i64, hold: bool) -> Result<()> {
    let rows: Vec<(i64, Words)> = c
        .prepare_cached(
            "SELECT sid, id, name, value_text, comment FROM scores
             WHERE tid=?1 AND NOT (?2 AND sid IN (SELECT sid FROM held_scores WHERE tid=?1))",
        )?
        .query_map(params![tid, hold], |r| {
            Ok((r.get(0)?, (r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)))
        })?
        .collect::<std::result::Result<_, _>>()?;
    for (sid, said) in rows {
        if hold {
            c.prepare_cached("INSERT OR REPLACE INTO held_scores(sid,tid,body) VALUES(?1,?2,?3)")?
                .execute(params![sid, tid, serde_json::to_string(&said)?])?;
        }
        strip_stored_score(c, sid, &said)?;
    }
    Ok(())
}

/// Takes the words out of a stored score.
fn strip_stored_score(c: &Connection, sid: i64, said: &Words) -> Result<()> {
    let w = said.clone();
    let mut s = Score {
        id: w.0,
        trace_id: TraceId::from_slice(&[1; 16]).expect("not zero"),
        observation_id: None,
        name: w.1,
        value: w.2.map_or(ScoreValue::Bool(false), ScoreValue::Cat),
        source: train_core::ScoreSource::Api,
        comment: w.3,
        ts_ns: 0,
    };
    strip_score(c, &mut s);
    let left = words_of(&s);
    if left != *said {
        write_score(c, sid, &left)?;
    }
    Ok(())
}

/// [`leave_out`] for a score given to a span.
pub(crate) fn leave_score_out(c: &Connection, sid: i64) -> Result<()> {
    c.prepare_cached("DELETE FROM held_scores WHERE sid=?1")?
        .execute([sid])?;
    let said = c
        .prepare_cached("SELECT id, name, value_text, comment FROM scores WHERE sid=?1")?
        .query_row([sid], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?;
    strip_stored_score(c, sid, &said)
}

/// Something of trace `tid` was hidden now: its grace starts here.
fn wait(c: &Connection, tid: i64, run_ns: i64) -> Result<()> {
    c.prepare_cached(
        "INSERT INTO held_traces(tid,since_run) VALUES(?1,?2) ON CONFLICT(tid) DO UPDATE SET since_run=excluded.since_run",
    )?
    .execute([tid, run_ns])?;
    Ok(())
}

fn forget_held(c: &Connection, tid: i64) -> Result<()> {
    for t in ["held_spans", "held_scores", "held_traces"] {
        c.prepare_cached(&format!("DELETE FROM {t} WHERE tid=?1"))?.execute([tid])?;
    }
    Ok(())
}

/// A span of a trace that is held was written again: what the old one said does not come back.
pub(crate) fn forget_span(c: &Connection, tid: i64, id: &SpanId) -> Result<()> {
    c.prepare_cached("DELETE FROM held_spans WHERE oid=(SELECT oid FROM observations WHERE trace_tid=?1 AND id=?2)")?
        .execute(params![tid, &id.as_bytes()[..]])?;
    Ok(())
}

/// The turn ended, free of secrets: what its spans and scores said is back where it was.
fn bring_back(c: &Connection, tid: i64) -> Result<()> {
    let read = |t: &str, key: &str| -> Result<Vec<(i64, String)>> {
        Ok(c.prepare_cached(&format!("SELECT {key}, body FROM {t} WHERE tid=?1"))?
            .query_map([tid], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<std::result::Result<_, _>>()?)
    };
    for (oid, body) in read("held_spans", "oid")? {
        write_span(c, oid, &serde_json::from_str(&body)?)?;
    }
    for (sid, body) in read("held_scores", "sid")? {
        write_score(c, sid, &serde_json::from_str(&body)?)?;
    }
    forget_held(c, tid)?;
    crate::registry::settle_prompts(c, tid)?;
    from_spans(c, tid)
}

/// What the line of the trace takes from its spans: the model, the tools.
pub(crate) fn from_spans(c: &Connection, tid: i64) -> Result<()> {
    c.prepare_cached(&format!(
        "UPDATE traces SET model=(SELECT m.model FROM observations m WHERE m.trace_tid=?1 AND m.model IS NOT NULL AND {}
           ORDER BY m.start_ns LIMIT 1) WHERE tid=?1",
        may_say("m", "model")
    ))?
    .execute([tid])?;
    c.prepare_cached("DELETE FROM trace_tools WHERE tid=?1")?
        .execute([tid])?;
    c.prepare_cached(&format!(
        "INSERT OR IGNORE INTO trace_tools(tid,tool)
         SELECT trace_tid, tool_name FROM observations o WHERE trace_tid=?1 AND tool_name IS NOT NULL AND {}",
        may_say("o", "tool_name")
    ))?
    .execute([tid])?;
    Ok(())
}

/// SQL: what trace `t` is called while its title is held back: the operation of its root span (one of
/// [`validate::OPERATIONS`]), and nothing without a root. Same rule as [`strip_trace`].
pub(crate) fn held_title() -> &'static str {
    static SQL: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        let ops: Vec<String> = validate::OPERATIONS.iter().map(|o| format!("'{o}'")).collect();
        format!(
            "COALESCE((SELECT CASE WHEN r.name IN ({}) THEN r.name ELSE '{}' END FROM observations r \
             WHERE r.trace_tid=t.tid AND r.parent_id IS NULL ORDER BY r.start_ns, r.oid LIMIT 1), '')",
            ops.join(","),
            validate::ROOT_NAME
        )
    });
    &SQL
}

/// Clears what the trace itself holds: its texts, its title, its tags, the words in its ids.
fn clear_trace(c: &Connection, tid: i64, code: i64) -> Result<()> {
    type Row = (Option<String>, Option<String>, Option<String>, Option<String>);
    let (meta, session, user, agent): Row = c
        .prepare_cached("SELECT metadata, session_id, user_id, agent_id FROM traces WHERE tid=?1")?
        .query_row([tid], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?;
    c.prepare_cached(&format!(
        "UPDATE traces AS t SET input=NULL, output=NULL, metadata=?2, tags='[]', withheld=?3, name={},
           release=CASE WHEN {} THEN NULL ELSE release END, version=CASE WHEN {} THEN NULL ELSE version END,
           session_id=?4, user_id=?5, agent_id=?6 WHERE t.tid=?1",
        held_title(),
        not_label("release"),
        not_label("version")
    ))?
    .execute(params![
        tid,
        json_text(&kept(&parse(meta), Why::Open)),
        code,
        label(c, session.as_deref()),
        label(c, user.as_deref()),
        label(c, agent.as_deref())
    ])?;
    c.prepare_cached("DELETE FROM trace_tags WHERE tid=?1")?
        .execute([tid])?;
    from_spans(c, tid)
}

/// Hides a cut trace: every text of it goes to the `held_*` tables, also what arrived since the last time.
fn hold(c: &Connection, tid: i64) -> Result<()> {
    clear_spans(c, tid, Why::Cut, true)?;
    clear_scores(c, tid, true)?;
    clear_trace(c, tid, CUT)?;
    crate::registry::settle_prompts(c, tid)?;
    Ok(())
}

/// What a trace that is over does to its content: cut, it is hidden (and waits in `held_traces`); ended, what was hidden is
/// back. One with a secret stays as it is. Returns `true` when its line in the text index has to be written again.
pub(crate) fn settle(c: &Connection, tid: i64, state: RunState, withheld: i64, run_ns: i64) -> Result<bool> {
    match (state, withheld) {
        (_, SECRET) => Ok(false),
        (RunState::Interrupted, _) => {
            hold(c, tid)?;
            wait(c, tid, run_ns)?;
            Ok(true)
        }
        (RunState::Done, CUT) => {
            c.prepare_cached("UPDATE traces SET withheld=0 WHERE tid=?1")?
                .execute([tid])?;
            bring_back(c, tid)?;
            Ok(true)
        }
        // started again: still hidden, with what came now, until its root says how it ended
        (RunState::Running, CUT) => hold(c, tid).map(|()| true),
        _ => Ok(false),
    }
}

/// Erases the content of a stored trace: its spans, its title and tags, the words of its scores and ids, what was hidden, the prompt
/// texts no other turn sent and, for a secret, the items made from it (in a sealed version the line stays, empty: the caller
/// runs [`crate::items::erase_sealed`]); `withheld_items` keeps that each one existed. Returns how many spans had content. The text index is the caller's to rewrite.
pub(crate) fn withhold(c: &Connection, tid: i64, why: Why) -> Result<usize> {
    let mut had = clear_spans(c, tid, why, false)?;
    clear_trace(c, tid, if why == Why::Secret { SECRET } else { CUT })?;
    clear_scores(c, tid, false)?;
    let held: i64 = c
        .prepare_cached("SELECT COUNT(*) FROM held_spans WHERE tid=?1")?
        .query_row([tid], |r| r.get(0))?;
    had += held as usize;
    forget_held(c, tid)?;
    crate::registry::drop_prompts_of(c, tid)?;
    if why == Why::Secret {
        // migration 11 comes here before there is a hash to note; migration 13 fills it in
        let (col, hash) = match c.prepare_cached("SELECT 1 FROM pragma_table_info('withheld_items') WHERE name='row_hash'")?.exists([])? {
            true => (",row_hash", ", (SELECT h.row_hash FROM seal_items h WHERE h.version_id=i.version_id AND h.item_id=i.id)"),
            false => ("", ""),
        };
        c.prepare_cached(&format!(
            "INSERT OR IGNORE INTO withheld_items(item_id,version_id,status,ts_ns,reason{col})
             SELECT id, version_id, status, ?2, 'secret'{hash} FROM dataset_items i
             WHERE source_trace=(SELECT id FROM traces WHERE tid=?1)"
        ))?
        .execute([tid, train_core::time::now_ns()])?;
        c.prepare_cached(
            "DELETE FROM dataset_items WHERE source_trace=(SELECT id FROM traces WHERE tid=?1)
               AND version_id NOT IN (SELECT id FROM dataset_versions WHERE sealed=1)",
        )?
        .execute([tid])?;
    }
    Ok(had)
}

/// A file says, anywhere in the metadata of a trace or of a span, that a secret was in the model's context: in our shape, in
/// the flat key of the attribute, or inside `attributes` (an object or a list of key and value). In doubt it does.
pub(crate) fn file_says_secret(v: &Value) -> bool {
    fn says(key: &str, v: &Value) -> bool {
        // a value as OTLP writes it: `{"boolValue": true}`
        let v = match v {
            Value::Object(o) if o.len() == 1 => o.values().next().unwrap_or(v),
            _ => v,
        };
        match key {
            "kalango.secret_in_context" | "secret_in_context" => validate::says_secret(v),
            "kalango.content.omitted" | "content_omitted" => match v.as_str() {
                Some(s) => ["secret_in_context", "secret"].iter().any(|w| s.trim().eq_ignore_ascii_case(w)),
                None => true,
            },
            _ => false,
        }
    }
    fn look(v: &Value, depth: u8) -> bool {
        if depth == 0 {
            return false;
        }
        match v {
            Value::Object(o) => {
                let pair = o.get("key").and_then(Value::as_str).zip(o.get("value"));
                pair.is_some_and(|(k, v)| says(k, v)) || o.iter().any(|(k, v)| says(k, v) || look(v, depth - 1))
            }
            Value::Array(a) => a.iter().any(|v| look(v, depth - 1)),
            // metadata may come as the text of a JSON object
            Value::String(s) if s.trim_start().starts_with(['{', '[']) && s.contains("secret") => {
                serde_json::from_str(s).is_ok_and(|v| look(&v, depth - 1))
            }
            _ => false,
        }
    }
    look(v, 8)
}

/// Writes in the metadata what [`marked`] reads.
pub(crate) fn mark(meta: &mut Value) {
    if !meta.is_object() {
        *meta = Value::Object(Map::new());
    }
    if let Value::Object(m) = meta {
        m.insert("secret_in_context".into(), true.into());
    }
}

/// Migration 11: applies the rule to what a base from before holds, text index included. The turns in progress at the
/// update get the same grace as any other cut turn: their content is hidden, and comes back if they end.
pub(crate) fn clear_old(c: &Connection, index_content: bool) -> Result<()> {
    type Row = (i64, i64, bool, bool);
    let rows: Vec<Row> = c
        .prepare(&format!(
            "SELECT t.tid, t.run_state, {SECRET_SPAN},
                    NOT EXISTS(SELECT 1 FROM observations o WHERE o.trace_tid=t.tid AND o.parent_id IS NULL AND o.state=0)
             FROM traces t WHERE t.run_state != 0 OR {SECRET_SPAN}
               OR t.tid IN (SELECT trace_tid FROM observations WHERE state != 0)"
        ))?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
        .collect::<std::result::Result<_, _>>()?;
    let mut index = crate::write::TextIndex::new(c, index_content)?;
    // a session and a user are ids: words in their place (an e-mail, a title) become a hash in every trace
    type Named = (i64, Option<String>, Option<String>);
    let (no_session, no_user) = (not_label("session_id"), not_label("user_id"));
    let named: Vec<Named> = c
        .prepare(&format!("SELECT tid, session_id, user_id FROM traces WHERE {no_session} OR {no_user}"))?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
        .collect::<std::result::Result<_, _>>()?;
    for (tid, session, user) in &named {
        c.prepare_cached("UPDATE traces SET session_id=?2, user_id=?3 WHERE tid=?1")?
            .execute(params![tid, label(c, session.as_deref()), label(c, user.as_deref())])?;
        index.write(*tid)?;
    }
    if !named.is_empty() {
        c.execute_batch(&format!(
            "DELETE FROM sessions WHERE {};
             INSERT OR REPLACE INTO sessions(id, first_ns, last_ns, trace_count)
               SELECT session_id, MIN(start_ns), MAX(end_ns), COUNT(*) FROM traces WHERE session_id GLOB 'id-*' GROUP BY 1;",
            not_label("id")
        ))?;
    }
    for (tid, state, secret, no_root) in rows {
        if secret {
            withhold(c, tid, Why::Secret)?;
        } else if RunState::from_code(state) == RunState::Interrupted {
            settle(c, tid, RunState::Interrupted, NONE, 0)?;
        } else {
            clear_spans(c, tid, Why::Open, false)?;
            if no_root {
                clear_trace(c, tid, NONE)?;
            }
        }
        index.write(tid)?;
    }
    Ok(())
}

impl Store {
    /// SQL over trace `alias`: its title, or the name of its root span when its content is held back.
    pub fn title_sql(&self, alias: &str) -> String {
        let root = held_title().replace("t.tid", &format!("{alias}.tid"));
        format!("CASE WHEN {alias}.withheld != 0 THEN {root} ELSE {alias}.name END")
    }

    /// SQL: `column`, of a span or score of trace `alias`, or NULL when it is not an identifier and the texts of the trace may
    /// not be read. One still going on counts as not: its process may have died since the last sweep, and a query cannot look
    /// at that.
    pub fn word_sql(&self, alias: &str, column: &str) -> String {
        let words = not_label(column);
        format!("CASE WHEN {words} AND ({alias}.run_state != 0 OR {alias}.withheld != 0) THEN NULL ELSE {column} END")
    }

    /// SQL: item `alias` waits for the person: not approved nor refused, and nothing of its turn is held back.
    pub fn waiting_item_sql(&self, alias: &str) -> String {
        format!(
            "({alias}.status IN ('candidate','scrubbed') AND {}
              AND NOT EXISTS (SELECT 1 FROM traces wt WHERE wt.id = {alias}.source_trace AND wt.withheld != 0))",
            self.kept_item_sql(alias)
        )
    }

    /// SQL over item `alias`: its turn had no secret (the note of the item counts after the trace is gone too).
    pub fn kept_item_sql(&self, alias: &str) -> String {
        let fine = self.no_secret_source_sql(&format!("{alias}.source_trace"));
        format!("({fine} AND NOT EXISTS (SELECT 1 FROM withheld_items w WHERE w.item_id = {alias}.id))")
    }

    /// SQL: `column` (the source trace of an item) is not a turn that had a secret.
    pub fn no_secret_source_sql(&self, column: &str) -> String {
        format!("NOT EXISTS (SELECT 1 FROM traces st WHERE st.id = {column} AND st.withheld = {SECRET})")
    }
}
