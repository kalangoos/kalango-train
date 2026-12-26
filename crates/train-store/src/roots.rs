//! One root per trace, for what a live sender says. The root of a trace is the first one that arrived (`traces.root_id`), and
//! its end says that the turn had no secret: for itself and for what descends from it. The rest has no place in the turn. A span
//! under another root loses its content as soon as it comes; one whose parent did not arrive may only be early: its content
//! waits, unread, and is lost when the turn is closed ([`crate::Store::close_over`]: its root ended and nothing else came for a
//! while). The structure stays, marked (`observations.outside`), and the content does not come back. A span once known to be of
//! the turn stays so, whatever parent it says later.
//!
//! An imported file is complete, and so is a turn that had finished under the rules of before: there nothing waits and nothing
//! is outside.

use crate::{registry, withhold, Result, RunState};
use rusqlite::{Connection, OptionalExtension};
use std::collections::HashMap;
use std::hash::Hash;
use train_core::SpanState;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    /// It descends from the root (or is it).
    Inside,
    /// Under another root, or under a span that was already left out.
    Outside,
    /// Its line of parents stops at one that is not here.
    Unknown,
}

/// One span of a trace: its id, its parent's, and its place when that is already decided.
pub(crate) type Link<K> = (K, Option<K>, Option<Place>);

/// Where each span of one trace is. A ring of parents counts as a parent that never comes.
pub(crate) fn places<K: Copy + Eq + Hash>(root: K, spans: &[Link<K>]) -> Vec<Place> {
    let at: HashMap<K, usize> = spans.iter().enumerate().map(|(i, s)| (s.0, i)).collect();
    let mut known: Vec<Option<Place>> = vec![None; spans.len()];
    let mut path = Vec::new();
    for i in 0..spans.len() {
        let mut next = Some(i);
        let place = loop {
            let Some(j) = next else { break Place::Unknown };
            if let Some(p) = known[j] {
                break p;
            }
            let (id, parent, decided) = spans[j];
            // if the walk comes back to this one, it is a ring
            known[j] = Some(Place::Unknown);
            path.push(j);
            match (decided, parent) {
                (Some(p), _) => break p,
                _ if id == root => break Place::Inside,
                (None, None) => break Place::Outside,
                (None, Some(p)) => next = at.get(&p).copied(),
            }
        };
        for j in path.drain(..) {
            known[j] = Some(place);
        }
    }
    known.into_iter().map(|p| p.unwrap_or(Place::Unknown)).collect()
}

/// `observations.outside`: of the turn; outside it, for good; waiting for its parent (nothing reads its text meanwhile); of a
/// complete file or of a turn that had finished under the old rules; and what no writer of today leaves there, so that
/// [`adopt`] knows what it still has to look at.
pub(crate) const INSIDE: i64 = 0;
pub(crate) const OUT: i64 = 1;
pub(crate) const WAITS: i64 = 2;
pub(crate) const WHOLE: i64 = 3;
pub(crate) const UNSAID: i64 = 4;

/// SQL: the words in `col`, of span `o`, may be read: the span does not wait for its parent, or they are an identifier.
pub(crate) fn may_say(o: &str, col: &str) -> String {
    format!("({o}.outside != {WAITS} OR NOT {})", crate::ids::not_label(&format!("{o}.{col}")))
}

/// The spans of a stored trace, and where each one is.
pub(crate) struct Seen {
    root: Option<[u8; 8]>,
    oids: Vec<i64>,
    spans: Vec<Link<[u8; 8]>>,
    /// `observations.outside` and `observations.state`, as stored.
    marks: Vec<(i64, i64)>,
    places: Vec<Place>,
}

impl Seen {
    /// The turn goes on: its root did not come, some span waits for its parent, or one of the turn is open. One that was
    /// interrupted is not open: nothing else comes from it.
    pub fn open(&self) -> bool {
        let one = |((_, state), place): (&(i64, i64), &Place)| {
            *place == Place::Unknown || (*place == Place::Inside && *state == SpanState::Open.code())
        };
        self.root.is_none() || self.marks.iter().zip(&self.places).any(one)
    }

    /// Its root came in a complete file, or had ended under the old rules: what a score was given to may be missing.
    fn whole(&self) -> bool {
        let root = self.spans.iter().position(|s| Some(s.0) == self.root);
        root.is_some_and(|i| self.marks[i].0 == WHOLE)
    }
}

pub(crate) fn look(c: &Connection, tid: i64) -> Result<Seen> {
    let root: Option<[u8; 8]> = c
        .prepare_cached("SELECT root_id FROM traces WHERE tid=?1")?
        .query_row([tid], |r| r.get(0))
        .optional()?
        .flatten();
    let (mut oids, mut spans, mut marks) = (Vec::new(), Vec::new(), Vec::new());
    let mut st = c.prepare_cached("SELECT oid, id, parent_id, outside, state FROM observations WHERE trace_tid=?1")?;
    let mut rows = st.query([tid])?;
    while let Some(r) = rows.next()? {
        oids.push(r.get(0)?);
        let decided = match r.get::<_, i64>(3)? {
            WAITS => None,
            OUT => Some(Place::Outside),
            _ => Some(Place::Inside),
        };
        spans.push((r.get(1)?, r.get(2)?, decided));
        marks.push((r.get(3)?, r.get(4)?));
    }
    let places = match root {
        Some(root) => places(root, &spans),
        None => vec![Place::Unknown; spans.len()],
    };
    Ok(Seen { root, oids, spans, marks, places })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Settled {
    /// Content left the base.
    pub changed: bool,
    /// The line of the text index has to be written again.
    pub reindex: bool,
    pub open: bool,
}

/// Writes down where each span of trace `tid` is, and takes the content of what is outside its turn; `over`: nothing else is
/// expected, so what waits for its parent is outside too. Not for a trace that had a secret, which has no content at all.
pub(crate) fn settle(c: &Connection, tid: i64, over: bool) -> Result<Settled> {
    let seen = look(c, tid)?;
    let over = over && seen.root.is_some();
    let open = !over && seen.open();
    let mark = |p: Place, over: bool| match p {
        Place::Inside => INSIDE,
        Place::Unknown if !over => WAITS,
        _ => OUT,
    };
    let (mut left, mut changed, mut waits, mut moved) = (false, false, false, false);
    let whole = seen.whole();
    for ((oid, place), (was, _)) in seen.oids.iter().zip(&seen.places).zip(&seen.marks) {
        if *place == Place::Inside && *was != WAITS {
            continue;
        }
        let is = mark(*place, over);
        if is == OUT {
            left = true;
            changed |= withhold::leave_out(c, *oid)?;
            continue;
        }
        waits |= is == WAITS;
        if is != *was {
            moved = true;
            c.prepare_cached("UPDATE observations SET outside=?2 WHERE oid=?1")?
                .execute([*oid, is])?;
        }
    }
    // a score does not keep the turn open: with nothing else to come, the span it is of will not come either
    let by_id: HashMap<[u8; 8], Place> = seen.spans.iter().map(|s| s.0).zip(seen.places).collect();
    let scores: Vec<(i64, [u8; 8])> = c
        .prepare_cached("SELECT sid, obs_id FROM scores WHERE tid=?1 AND obs_id IS NOT NULL")?
        .query_map([tid], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<std::result::Result<_, _>>()?;
    for (sid, span) in scores {
        let place = by_id.get(&span).copied().or((!whole).then_some(Place::Unknown));
        if place.is_some_and(|p| mark(p, !open) == OUT) {
            withhold::leave_score_out(c, sid)?;
        }
    }
    if left {
        registry::drop_prompts_outside(c, tid)?;
    }
    let reindex = changed || waits || moved;
    if reindex {
        withhold::from_spans(c, tid)?;
        registry::settle_prompts(c, tid)?;
    }
    Ok(Settled { changed, reindex, open })
}

/// What was written by the rules of before: at migration 13, and in any later opening that finds some. A turn that had finished
/// keeps all it has, and only one with a secret or a cut one is cleaned. Done twice, it changes nothing.
pub(crate) fn adopt(c: &Connection, index_content: bool) -> Result<()> {
    let tids = |which: &str| -> Result<Vec<i64>> {
        Ok(c.prepare(&format!(
            "SELECT t.tid FROM traces t WHERE t.tid IN (SELECT trace_tid FROM observations WHERE outside={UNSAID}) AND {which}"
        ))?
        .query_map([], |r| r.get(0))?
        .collect::<std::result::Result<_, _>>()?)
    };
    // the old rules wrote the title of the last root that came: that is the one. A finished turn without one has its first span
    c.execute(
        &format!(
            "UPDATE traces SET root_id=(SELECT o.id FROM observations o WHERE o.trace_tid=traces.tid
               ORDER BY o.parent_id IS NOT NULL, o.state, o.oid DESC LIMIT 1)
             WHERE root_id IS NULL AND (has_root=1 OR run_state=0)
               AND tid IN (SELECT trace_tid FROM observations WHERE outside={UNSAID})"
        ),
        [],
    )?;
    let now = crate::run_clock(c)?;
    let mut index = crate::write::TextIndex::new(c, index_content)?;
    for tid in tids(&format!("t.withheld!={} AND {}", withhold::SECRET, withhold::SECRET_SPAN))? {
        withhold::withhold(c, tid, withhold::Why::Secret)?;
        index.write(tid)?;
    }
    crate::items::erase_sealed(c)?;
    let going = tids(&format!("t.run_state!=0 AND t.withheld!={}", withhold::SECRET))?;
    for tid in &going {
        c.prepare_cached(&format!("UPDATE observations SET outside={WAITS} WHERE trace_tid=?1 AND outside={UNSAID}"))?
            .execute([tid])?;
    }
    c.execute(&format!("UPDATE observations SET outside={WHOLE} WHERE outside={UNSAID}"), [])?;
    for tid in going {
        let (state, withheld): (i64, i64) = c
            .prepare_cached("SELECT run_state, withheld FROM traces WHERE tid=?1")?
            .query_row([tid], |r| Ok((r.get(0)?, r.get(1)?)))?;
        let state = RunState::from_code(state);
        let mut again = settle(c, tid, false)?.reindex;
        if state == RunState::Interrupted {
            // the grace of one that was hidden already goes on from where it was
            let since: Option<i64> = c
                .prepare_cached("SELECT since_run FROM held_traces WHERE tid=?1")?
                .query_row([tid], |r| r.get(0))
                .optional()?;
            again |= withhold::settle(c, tid, state, withheld, now)?;
            if let Some(since) = since {
                c.prepare_cached("UPDATE held_traces SET since_run=?2 WHERE tid=?1")?.execute([tid, since])?;
            }
        }
        if again {
            index.write(tid)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_span_is_inside_only_when_its_parents_reach_the_root() {
        use Place::{Inside, Outside, Unknown};
        let all: Vec<(Link<u8>, Place)> = vec![
            ((1, None, None), Inside),
            ((2, Some(1), None), Inside),
            ((3, Some(2), None), Inside),
            ((4, None, None), Outside),
            ((5, Some(4), None), Outside),
            ((6, Some(99), None), Unknown),
            ((7, Some(6), None), Unknown),
            // left out before its parent came, and what comes under it
            ((8, Some(2), Some(Outside)), Outside),
            ((9, Some(8), None), Outside),
            // a ring, and a span that is its own parent
            ((10, Some(11), None), Unknown),
            ((11, Some(10), None), Unknown),
            ((12, Some(12), None), Unknown),
            // decided before: its parents say nothing any more
            ((13, Some(99), Some(Inside)), Inside),
            ((14, Some(13), None), Inside),
        ];
        let mut turned = all.clone();
        for _ in 0..all.len() {
            turned.rotate_left(1);
            for v in [turned.clone(), turned.iter().rev().copied().collect::<Vec<_>>()] {
                let links: Vec<_> = v.iter().map(|x| x.0).collect();
                let want: Vec<_> = v.iter().map(|x| x.1).collect();
                assert_eq!(places(1, &links), want);
            }
        }
        // a chain as long as a trace may be does not exhaust the stack
        let chain: Vec<Link<u32>> = (0..100_000u32).map(|i| (i, i.checked_sub(1), None)).collect();
        assert!(places(0, &chain).iter().all(|p| *p == Inside));
    }
}
