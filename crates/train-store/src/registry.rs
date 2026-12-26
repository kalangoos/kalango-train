//! What the person keeps beside the traces: the versions of the prompts and the scores she gives by hand.
//!
//! A prompt version has two origins. The **agent's** is what it reported in a call (`kalango.prompt.body`), and lives
//! while a trace that used it does. The **person's** is a draft: nothing here hands it to the agent, and "in use"
//! stays what the agent reported. If the agent reports a version with the number of a draft, the draft moves to the
//! next free number, so a draft's text never shows as the text of a version in use.
//!
//! Every free text goes through the caller's scrubber ([`Scrub`]) on its way in: the functions ask for it, so no path
//! can forget it. The scrubber lives above this crate (`train-curate`).

use crate::{Result, Store, StoreError};
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use std::collections::HashMap;
use train_core::{ScoreSource, ScoreValue, SpanId, TraceId};

/// Takes the personal data and the secrets out of a text.
pub type Scrub<'a> = &'a dyn Fn(&str) -> String;

/// The largest prompt text kept, in bytes.
pub const MAX_PROMPT: usize = 64 * 1024;
/// The longest name of a prompt, of a score or of one of its categories, in characters.
pub const MAX_NAME: usize = 64;
pub const MAX_CATEGORIES: usize = 20;
/// How many versions of one prompt the agent may have here, and how many texts of it in all.
pub const MAX_REPORTED_VERSIONS: i64 = 100;
pub const MAX_REPORTED: i64 = 2000;
/// Versions past this are not numbers a person or an agent counted up to.
pub(crate) const MAX_VERSION: i64 = 1_000_000_000;

/// Why something was not kept. The app says each one in the person's language.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Refused {
    #[error("o nome está vazio ou é longo demais")]
    Name,
    #[error("já existe uma pontuação com esse nome")]
    Taken,
    #[error("esse nome é de um sinal automático")]
    Reserved,
    #[error("o mínimo tem de ser menor que o máximo")]
    Range,
    #[error("são precisas de 2 a 20 categorias diferentes, cada uma com até 64 caracteres")]
    Categories,
    #[error("o texto está vazio")]
    EmptyText,
    #[error("o texto passa de 64 KiB")]
    LongText,
    #[error("o texto é igual ao de uma versão que já existe")]
    SameText,
    #[error("o valor não cabe na definição desta pontuação")]
    Value,
    #[error("o rastro ou a pontuação não existe mais")]
    Gone,
}

/// The text of a prompt version the agent reported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReportedPrompt {
    /// The turn of the call that brought it.
    pub trace_id: TraceId,
    /// The span of that call.
    pub span_id: SpanId,
    pub name: String,
    pub version: i64,
    pub body: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ScoreKind {
    Num { min: f64, max: f64 },
    Bool,
    Cat(Vec<String>),
}

/// A score the person defined, to give by hand.
#[derive(Clone, Debug, PartialEq)]
pub struct ScoreDef {
    /// What the ids of its scores come from: the name is the person's words, and an id goes where words do not.
    pub id: i64,
    pub name: String,
    pub kind: ScoreKind,
}

impl ScoreDef {
    pub fn accepts(&self, v: &ScoreValue) -> bool {
        match (&self.kind, v) {
            (ScoreKind::Num { min, max }, ScoreValue::Num(n)) => (*min..=*max).contains(n),
            (ScoreKind::Bool, ScoreValue::Bool(_)) => true,
            (ScoreKind::Cat(c), ScoreValue::Cat(x)) => c.contains(x),
            _ => false,
        }
    }
}

fn no(r: Refused) -> StoreError {
    StoreError::Refused(r)
}

/// One line, trimmed and scrubbed.
fn name_of(text: &str, scrub: Scrub) -> Option<String> {
    let t = scrub(&text.split_whitespace().collect::<Vec<_>>().join(" "));
    (!t.is_empty() && t.chars().count() <= MAX_NAME).then_some(t)
}

fn next_version(c: &Connection, name: &str) -> rusqlite::Result<i64> {
    c.query_row(
        "SELECT 1 + COALESCE(MAX(v), 0) FROM (
           SELECT MAX(version) AS v FROM prompts WHERE name=?1
           UNION ALL
           SELECT MAX(prompt_version) FROM observations WHERE prompt_name=?1 AND prompt_version BETWEEN 0 AND ?2)",
        params![name, MAX_VERSION],
        |r| r.get(0),
    )
}

/// The agent uses `name`/`version`: a draft of the person with that number takes the next free one.
pub(crate) fn clear_number(c: &Connection, name: &str, version: i64) -> rusqlite::Result<()> {
    let drafted = c
        .prepare_cached("SELECT 1 FROM prompts WHERE name=?1 AND version=?2 AND origin='person'")?
        .exists(params![name, version])?;
    if drafted {
        c.execute(
            "UPDATE prompts SET version=?3 WHERE name=?1 AND version=?2",
            params![name, version, next_version(c, name)?],
        )?;
    }
    Ok(())
}

/// SQL: a turn that keeps its content sent this very text (`prompt_sources`). Having used the version is not enough, and
/// a cut turn, one with a secret, or one that has not ended (its process may be dead already) does not count.
const VOUCHED: &str = "EXISTS (SELECT 1 FROM prompt_sources p JOIN traces t ON t.tid = p.tid \
     WHERE p.name = prompts.name AND p.version = prompts.version AND p.digest = prompts.digest AND t.withheld = 0 AND t.run_state = 0)";

/// SQL: the same, or the content of that turn is only waiting for its end (`held_traces`): nobody reads the text, but it is
/// not erased yet.
const KEPT: &str = "EXISTS (SELECT 1 FROM prompt_sources p JOIN traces t ON t.tid = p.tid \
     WHERE p.name = prompts.name AND p.version = prompts.version AND p.digest = prompts.digest \
       AND (t.withheld = 0 OR t.tid IN (SELECT tid FROM held_traces)))";

/// The agent's texts under `which` that no turn vouches for: they go, and one the person had typed too goes back to being
/// the person's draft, under a number the agent does not use.
fn drop_unvouched(c: &Connection, which: &str, p: impl rusqlite::Params) -> rusqlite::Result<usize> {
    let gone: Vec<(String, i64, bool)> = c
        .prepare_cached(&format!(
            "SELECT name, version, typed FROM prompts WHERE origin='agent' AND {which} AND NOT {KEPT}"
        ))?
        .query_map(p, |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
        .collect::<rusqlite::Result<_>>()?;
    for (name, version, typed) in &gone {
        if *typed {
            c.execute(
                "UPDATE prompts SET origin='person', typed=0, config=NULL WHERE name=?1 AND version=?2",
                params![name, version],
            )?;
            clear_number(c, name, *version)?;
        } else {
            c.execute("DELETE FROM prompts WHERE name=?1 AND version=?2", params![name, version])?;
        }
    }
    Ok(gone.len())
}

/// The content of trace `tid` was just withheld: the prompt texts that no other turn sent go.
pub(crate) fn drop_prompts_of(c: &Connection, tid: i64) -> rusqlite::Result<usize> {
    let sent = "(name, version) IN (SELECT name, version FROM prompt_sources WHERE tid=?1)";
    let n = drop_unvouched(c, sent, [tid])?;
    // one that stays may be only of hidden turns now
    settle_prompts(c, tid)?;
    c.prepare_cached("DELETE FROM prompt_sources WHERE tid=?1")?
        .execute([tid])?;
    Ok(n)
}

/// The prompt texts that only the spans of trace `tid` outside its turn sent go.
pub(crate) fn drop_prompts_outside(c: &Connection, tid: i64) -> rusqlite::Result<()> {
    let sent: Vec<(String, i64)> = c
        .prepare_cached(
            "DELETE FROM prompt_sources WHERE tid=?1 AND span NOT IN (
               SELECT id FROM observations WHERE trace_tid=?1 AND outside!=1) RETURNING name, version",
        )?
        .query_map([tid], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    for (name, version) in &sent {
        drop_unvouched(c, "name=?1 AND version=?2", params![name, version])?;
        settle_prompt(c, name, *version)?;
    }
    Ok(())
}

/// The text of version `name`, `version` is in `prompts` while some turn that sent it is not hidden (and the span that did
/// does not wait for its parent), else in `held_prompts`,
/// where no query looks; its config goes with it, and does not come back (no sender reports one today). One the person typed
/// is theirs, and stays.
fn settle_prompt(c: &Connection, name: &str, version: i64) -> rusqlite::Result<()> {
    let open = "EXISTS (SELECT 1 FROM prompt_sources p JOIN traces t ON t.tid = p.tid \
       WHERE p.name = prompts.name AND p.version = prompts.version AND p.digest = prompts.digest AND t.withheld = 0 \
         AND NOT EXISTS(SELECT 1 FROM observations o WHERE o.trace_tid = p.tid AND o.id = p.span AND o.outside = 2))";
    let this = "name=?1 AND version=?2 AND origin='agent'";
    let key = params![name, version];
    c.prepare_cached(&format!(
        "INSERT OR REPLACE INTO held_prompts(name,version,body)
         SELECT name, version, body FROM prompts WHERE {this} AND typed=0 AND body!='' AND NOT {open}"
    ))?
    .execute(key)?;
    c.prepare_cached(&format!("UPDATE prompts SET body=CASE WHEN typed=1 THEN body ELSE '' END, config=NULL WHERE {this} AND NOT {open}"))?
        .execute(key)?;
    let back = c
        .prepare_cached(&format!(
            "UPDATE prompts SET body=(SELECT h.body FROM held_prompts h WHERE h.name=?1 AND h.version=?2)
             WHERE {this} AND body='' AND EXISTS(SELECT 1 FROM held_prompts h WHERE h.name=?1 AND h.version=?2) AND {open}"
        ))?
        .execute(key)?;
    if back > 0 {
        c.prepare_cached("DELETE FROM held_prompts WHERE name=?1 AND version=?2")?
            .execute(key)?;
    }
    Ok(())
}

/// The content of trace `tid` was hidden or came back: so do the prompt texts only it sent.
pub(crate) fn settle_prompts(c: &Connection, tid: i64) -> rusqlite::Result<()> {
    let sent: Vec<(String, i64)> = c
        .prepare_cached("SELECT name, version FROM prompt_sources WHERE tid=?1")?
        .query_map([tid], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    for (name, version) in &sent {
        settle_prompt(c, name, *version)?;
    }
    Ok(())
}

/// What [`Store::save_reported_prompts`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SavedPrompts {
    pub new: usize,
    /// The scrubber broke on them: not kept.
    pub failed: usize,
}

impl Store {
    /// Keeps the texts the agent reported, scrubbed. A version's text does not change: the first one stays. A draft
    /// with the same text is the one the agent took up: one line, that remembers the person typed it. A text past [`MAX_PROMPT`] is refused whole: cut,
    /// it could keep half of an e-mail no scrubber knows. Every turn that sends the kept text is written down: the text
    /// stays for as long as one of them keeps its content.
    pub fn save_reported_prompts(&mut self, prompts: &[ReportedPrompt], scrub: Scrub) -> Result<SavedPrompts> {
        let mut out = SavedPrompts::default();
        // the same text comes with every turn: scrubbed once per call of this function
        let mut clean: HashMap<&str, Option<String>> = HashMap::new();
        let ids = self.ids()?;
        for p in prompts {
            if !(0..=MAX_VERSION).contains(&p.version)
                || p.body.trim().is_empty()
                || p.body.len() > MAX_PROMPT
            {
                continue;
            }
            let span = p.span_id.as_bytes().to_vec();
            let tid = self
                .conn
                .prepare_cached(
                    "SELECT t.tid FROM traces t JOIN observations o ON o.trace_tid=t.tid AND o.id=?4 AND o.outside!=1 WHERE t.id=?1 AND (t.withheld=0 OR t.tid IN (SELECT tid FROM held_traces)) AND NOT EXISTS(
                       SELECT 1 FROM prompt_sources p WHERE p.tid=t.tid AND p.name=?2 AND p.version=?3 AND p.span=?4)",
                )?
                .query_row(params![&p.trace_id.as_bytes()[..], p.name, p.version, span], |r| r.get::<_, i64>(0))
                .optional()?;
            let Some(tid) = tid else { continue };
            let body = clean.entry(&p.body).or_insert_with(|| {
                // a text that breaks the scrubber must not take the writer down with it
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| scrub(&p.body))).ok()
            });
            let Some(body) = body.as_deref() else {
                out.failed += 1;
                continue;
            };
            if body.len() > MAX_PROMPT {
                continue;
            }
            let digest = ids.hash(body);
            let tx = self
                .conn
                .transaction_with_behavior(TransactionBehavior::Immediate)?;
            // by its digest: the text itself may be hidden
            let kept: Option<Option<Vec<u8>>> = tx
                .query_row(
                    "SELECT digest FROM prompts WHERE name=?1 AND version=?2 AND origin='agent'",
                    params![p.name, p.version],
                    |r| r.get(0),
                )
                .optional()?;
            match &kept {
                Some(k) if k.as_deref() != Some(&digest[..]) => continue,
                Some(_) => {}
                None => {
                    let typed = tx.execute(
                        "DELETE FROM prompts WHERE name=?1 AND body=?2 AND origin='person'",
                        params![p.name, body],
                    )?;
                    clear_number(&tx, &p.name, p.version)?;
                    // an agent that gives each turn a new version must not fill the registry: the oldest go, and with
                    // too many names the new ones are refused
                    let (versions, all): (i64, i64) = tx.query_row(
                        "SELECT COALESCE(SUM(name=?1),0), COUNT(*) FROM prompts WHERE origin='agent'",
                        [&p.name],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    )?;
                    if versions >= MAX_REPORTED_VERSIONS {
                        tx.execute(
                            "DELETE FROM prompts WHERE name=?1 AND origin='agent' AND typed=0 AND version IN (
                               SELECT version FROM prompts WHERE name=?1 AND origin='agent' AND typed=0
                               ORDER BY version LIMIT ?2)",
                            params![p.name, versions + 1 - MAX_REPORTED_VERSIONS],
                        )?;
                    } else if all >= MAX_REPORTED {
                        continue;
                    }
                    out.new += tx.execute(
                        "INSERT OR IGNORE INTO prompts(name,version,kind,body,origin,typed,digest) VALUES(?1,?2,'text',?3,'agent',?4,?5)",
                        params![p.name, p.version, body, typed > 0, &digest[..]],
                    )?;
                }
            }
            tx.execute(
                "INSERT OR IGNORE INTO prompt_sources(tid,name,version,digest,span) VALUES(?1,?2,?3,?4,?5)",
                params![tid, p.name, p.version, &digest[..], span],
            )?;
            settle_prompt(&tx, &p.name, p.version)?;
            tx.commit()?;
        }
        Ok(out)
    }

    /// [`Store::prompt_texts_with_config`] without the configs.
    pub fn prompt_texts(&self, limit: usize) -> Result<Vec<(String, i64, String)>> {
        Ok(self.prompt_texts_with_config(limit)?.into_iter().map(|(n, v, b, _)| (n, v, b)).collect())
    }

    /// The prompt texts that may be read, the newest version first: name, version, text, config. That the person typed
    /// the same text says nothing of the config: it is read only while a turn that keeps its content vouches for it.
    #[allow(clippy::type_complexity)]
    pub fn prompt_texts_with_config(&self, limit: usize) -> Result<Vec<(String, i64, String, Option<String>)>> {
        let mut st = self.conn.prepare(&format!(
            "SELECT name, version, body, CASE WHEN origin='person' OR {VOUCHED} THEN config END FROM prompts WHERE origin='person' OR typed=1 OR {VOUCHED} ORDER BY version DESC, name LIMIT ?1"
        ))?;
        let rows = st.query_map([limit as i64], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// The person saves a new version of a prompt (or the first one of a new name). It is a draft: the agent goes on
    /// with the version it has. Returns the name and the number it got.
    pub fn save_prompt_version(&mut self, name: &str, body: &str, scrub: Scrub) -> Result<(String, i64)> {
        let body = body.trim();
        if body.is_empty() {
            return Err(no(Refused::EmptyText));
        }
        let body = scrub(body);
        if body.len() > MAX_PROMPT {
            return Err(no(Refused::LongText));
        }
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        // a name the agent reported stays as it is: scrubbed, it would be another prompt
        let known = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM prompts WHERE name=?1)
                 OR EXISTS(SELECT 1 FROM observations WHERE prompt_name=?1)",
            [name.trim()],
            |r| r.get::<_, bool>(0),
        )?;
        let name = if known && !name.trim().is_empty() {
            name.trim().to_owned()
        } else {
            name_of(name, scrub).ok_or_else(|| no(Refused::Name))?
        };
        if tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM prompts WHERE name=?1 AND body=?2)",
            params![name, body],
            |r| r.get(0),
        )? {
            return Err(no(Refused::SameText));
        }
        let version = next_version(&tx, &name)?;
        tx.execute(
            "INSERT INTO prompts(name,version,kind,body,origin) VALUES(?1,?2,'text',?3,'person')",
            params![name, version, body],
        )?;
        tx.commit()?;
        Ok((name, version))
    }

    /// The agent's texts leave with the last trace that used them; the person's drafts stay.
    pub(crate) fn drop_unused_prompts(&self) -> Result<usize> {
        let tx = self.conn.unchecked_transaction()?;
        let n = drop_unvouched(&tx, "1", [])?;
        tx.commit()?;
        Ok(n)
    }

    pub fn create_score_def(&mut self, name: &str, kind: ScoreKind, scrub: Scrub) -> Result<ScoreDef> {
        let name = name_of(name, scrub).ok_or_else(|| no(Refused::Name))?;
        // the curation reads these by name: one given by hand would pass for what the person did in the agent
        if crate::validate::KNOWN_SCORE_NAMES
            .iter()
            .any(|k| k.eq_ignore_ascii_case(&name))
        {
            return Err(no(Refused::Reserved));
        }
        let kind = match kind {
            ScoreKind::Num { min, max } if !(min.is_finite() && max.is_finite() && min < max) => {
                return Err(no(Refused::Range))
            }
            ScoreKind::Cat(list) => {
                let mut out: Vec<String> = Vec::new();
                for c in list.iter().filter(|c| !c.trim().is_empty()) {
                    let c = name_of(c, scrub).ok_or_else(|| no(Refused::Categories))?;
                    if !out.contains(&c) {
                        out.push(c);
                    }
                }
                if !(2..=MAX_CATEGORIES).contains(&out.len()) {
                    return Err(no(Refused::Categories));
                }
                ScoreKind::Cat(out)
            }
            other => other,
        };
        let (code, min, max, cats) = match &kind {
            ScoreKind::Num { min, max } => ("num", Some(min), Some(max), "[]".to_owned()),
            ScoreKind::Bool => ("bool", None, None, "[]".to_owned()),
            ScoreKind::Cat(c) => ("cat", None, None, serde_json::to_string(c)?),
        };
        let n = self.conn.execute(
            "INSERT OR IGNORE INTO score_defs(name,kind,min,max,categories) VALUES(?1,?2,?3,?4,?5)",
            params![name, code, min, max, cats],
        )?;
        if n == 0 {
            return Err(no(Refused::Taken));
        }
        let id = self.conn.last_insert_rowid();
        Ok(ScoreDef { id, name, kind })
    }

    /// The scores the person defined, by name.
    pub fn score_defs(&self) -> Result<Vec<ScoreDef>> {
        let mut st = self
            .conn
            .prepare_cached("SELECT name, kind, min, max, categories, id FROM score_defs ORDER BY name")?;
        let rows = st.query_map([], |r| {
            let kind = match r.get::<_, String>(1)?.as_str() {
                "num" => ScoreKind::Num { min: r.get(2)?, max: r.get(3)? },
                "bool" => ScoreKind::Bool,
                _ => ScoreKind::Cat(serde_json::from_str(&r.get::<_, String>(4)?).unwrap_or_default()),
            };
            Ok(ScoreDef { id: r.get(5)?, name: r.get(0)?, kind })
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// The person gives a trace one of her scores; again replaces it, and `None` takes it back.
    pub fn give_score(&mut self, trace: &TraceId, name: &str, value: Option<&ScoreValue>) -> Result<()> {
        let defs = self.score_defs()?;
        let def = defs.iter().find(|d| d.name == name).ok_or_else(|| no(Refused::Gone))?;
        let tid: i64 = self
            .conn
            .query_row("SELECT tid FROM traces WHERE id=?1", [&trace.as_bytes()[..]], |r| r.get(0))
            .optional()?
            .ok_or_else(|| no(Refused::Gone))?;
        let id = format!("person-{}", def.id);
        let source = ScoreSource::Annotation.as_str();
        let Some(v) = value else {
            self.conn.execute(
                "DELETE FROM scores WHERE tid=?1 AND id=?2 AND source=?3",
                params![tid, id, source],
            )?;
            return Ok(());
        };
        if !def.accepts(v) {
            return Err(no(Refused::Value));
        }
        let (num, text, kind) = crate::write::score_columns(v);
        self.conn.execute(
            "INSERT INTO scores(id,tid,name,value_num,value_text,value_kind,source,ts_ns)
             VALUES(?1,?2,?3,?4,?5,?6,?7,?8)
             ON CONFLICT(tid, id) DO UPDATE SET name=excluded.name, obs_id=NULL, value_num=excluded.value_num,
               value_text=excluded.value_text, value_kind=excluded.value_kind, source=excluded.source, comment=NULL,
               ts_ns=excluded.ts_ns",
            params![id, tid, name, num, text, kind, source, train_core::time::now_ns()],
        )?;
        Ok(())
    }
}
