//! Traces that did not finish yet: which are still running and which were cut.
//!
//! A trace is **running** while its root did not end or a span that started did not end. The emitter's process (the
//! peer of the socket) is kept beside it, so a trace whose process died is **interrupted**, never "running" forever:
//! [`Store::sweep_open`] writes that down, and reading does the same check, so the window is right with the daemon off.

use crate::withhold::{self, Why};
use crate::{Result, Store};
use rusqlite::{params, OptionalExtension};
use std::collections::HashMap;
use std::time::Duration;
use train_core::time::NS_PER_SEC;
use train_core::SpanState;

/// How long the content of a cut trace waits, hidden, for the end of its turn before it is erased. Counted, like the
/// silences below, in time the receiver was running.
pub const GRACE_NS: i64 = 24 * 3600 * NS_PER_SEC;
/// How many traces may be running at once. Past it the sweep interrupts the extra ones (their content waits as any
/// other): a broken or hostile sender must not make each sweep slower forever.
pub const MAX_OPEN_TRACES: usize = 10_000;
/// How many traces one transaction of the sweep closes or erases: ingestion waits for it.
pub const SWEEP_BATCH: usize = 200;

/// Silence after which a trace of an unknown process is given as interrupted.
pub const SILENCE_UNKNOWN_NS: i64 = 3600 * NS_PER_SEC;
/// The same when the process is alive: a turn may wait hours for the person's approval, not for days.
pub const SILENCE_ALIVE_NS: i64 = 12 * 3600 * NS_PER_SEC;
/// How long the children may take to end after the root did (batches arrive out of order).
pub const SILENCE_ROOT_ENDED_NS: i64 = 300 * NS_PER_SEC;

/// Where a trace is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunState {
    /// The root ended and no span is open.
    #[default]
    Done,
    Running,
    /// It will not finish: the process ended (or went silent) first.
    Interrupted,
}

impl RunState {
    pub fn code(self) -> i64 {
        match self {
            Self::Done => 0,
            Self::Running => 1,
            Self::Interrupted => 2,
        }
    }
    pub fn from_code(c: i64) -> Self {
        match c {
            1 => Self::Running,
            2 => Self::Interrupted,
            _ => Self::Done,
        }
    }
}

/// The process that sent the spans. `start` (field 22 of `/proc/<pid>/stat`) tells a reused PID apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Emitter {
    pub pid: u32,
    pub start: u64,
}

impl Emitter {
    /// `None` for PID 0 (the peer is in another PID namespace: unknown). A process that already ended gets start 0,
    /// which never matches a live one.
    pub fn of_pid(pid: u32) -> Option<Self> {
        (pid != 0).then(|| Self {
            pid,
            start: process_start(pid).unwrap_or(0),
        })
    }

    pub fn is_alive(&self) -> bool {
        self.start != 0 && process_start(self.pid) == Some(self.start)
    }
}

/// When a process started, in clock ticks since boot; `None` when it does not exist or is a zombie.
fn process_start(pid: u32) -> Option<u64> {
    let s = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // the name (field 2) may hold spaces and parentheses: the fields start after the last one
    let mut f = s.rsplit_once(')')?.1.split_ascii_whitespace();
    if matches!(f.next()?, "Z" | "X") {
        return None;
    }
    f.nth(18)?.parse().ok()
}

/// `true` when an unfinished trace will not finish. `alive`: the process that sent its spans, when known; `owns`: it is
/// the one that sent the root (the end of any other says nothing about the turn). `silent_ns` is time the receiver was
/// running, so a clock set back or forward, or a suspended machine, cannot end a trace.
pub fn is_over(alive: Option<bool>, owns: bool, root_ended: bool, silent_ns: i64) -> bool {
    match alive {
        Some(false) if owns => true,
        _ if root_ended => silent_ns > SILENCE_ROOT_ENDED_NS,
        Some(true) => silent_ns > SILENCE_ALIVE_NS,
        _ => silent_ns > SILENCE_UNKNOWN_NS,
    }
}

/// SQL: the root of trace `t` ended.
const ROOT_ENDED: &str = "EXISTS (SELECT 1 FROM observations o WHERE o.trace_tid = t.tid AND o.id = t.root_id AND o.state = 0)";

/// What [`Store::find_over`] found: the trace, and the last time something of it arrived. If something else arrives
/// before it is closed, it is not closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Over {
    tid: i64,
    seen_run: i64,
}

impl Store {
    /// The receiver ran for `d` more (monotonic time). In memory: [`Self::save_run_clock`] writes it down.
    pub fn advance_run_clock(&mut self, d: Duration) {
        self.run_ns = self.run_ns.saturating_add(i64::try_from(d.as_nanos()).unwrap_or(i64::MAX));
    }

    /// Writes the running time down, when something is waiting for it (an idle receiver does not touch the disk).
    pub fn save_run_clock(&self) -> Result<()> {
        self.conn
            .prepare_cached(
                "UPDATE receiver_clock SET run_ns = ?1 WHERE run_ns < ?1
                   AND (EXISTS(SELECT 1 FROM open_traces) OR EXISTS(SELECT 1 FROM held_traces))",
            )?
            .execute([self.run_ns])?;
        Ok(())
    }

    /// Where a trace written down as running is now.
    pub(crate) fn state_now(&self, tid: i64) -> Result<RunState> {
        type Row = (Option<i64>, Option<i64>, bool, i64, bool);
        let row: Option<Row> = self
            .conn
            .prepare_cached(&format!(
                "SELECT x.pid, x.pid_start, x.owns, x.seen_run, {ROOT_ENDED} FROM open_traces x \
                 JOIN traces t ON t.tid = x.tid WHERE x.tid = ?1"
            ))?
            .query_row([tid], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)))
            .optional()?;
        let Some((pid, start, owns, seen, root)) = row else {
            // not there: the sweep or the end of the trace came between the two reads
            return Ok(RunState::Interrupted);
        };
        let alive = emitter(pid, start).map(|e| e.is_alive());
        Ok(match (is_over(alive, owns, root, self.run_ns - seen), root) {
            (false, _) => RunState::Running,
            (true, true) => RunState::Done,
            (true, false) => RunState::Interrupted,
        })
    }

    /// The running traces that will not finish: their process ended or went silent, or there are more than
    /// [`MAX_OPEN_TRACES`] (first the ones whose owner is not known to be alive, then the most silent). Nothing changes:
    /// the receiver still writes what it had already received before it closes them ([`Self::close_over`]).
    pub fn find_over(&self) -> Result<Vec<Over>> {
        type Row = (i64, Option<i64>, Option<i64>, bool, i64, bool);
        let rows: Vec<Row> = self
            .conn
            .prepare_cached(&format!(
                "SELECT x.tid, x.pid, x.pid_start, x.owns, x.seen_run, {ROOT_ENDED} FROM open_traces x \
                 JOIN traces t ON t.tid = x.tid"
            ))?
            .query_map([], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?))
            })?
            .collect::<std::result::Result<_, _>>()?;
        let mut alive: HashMap<Emitter, bool> = HashMap::new();
        let mut over = Vec::new();
        let mut going = Vec::new();
        for (tid, pid, start, owns, seen_run, root) in rows {
            let a = emitter(pid, start).map(|e| *alive.entry(e).or_insert_with(|| e.is_alive()));
            if is_over(a, owns, root, self.run_ns - seen_run) {
                over.push(Over { tid, seen_run });
            } else {
                going.push((a == Some(true) && owns, seen_run, tid));
            }
        }
        if going.len() > MAX_OPEN_TRACES {
            going.sort_unstable();
            let extra = going.len() - MAX_OPEN_TRACES;
            over.extend(going[..extra].iter().map(|&(_, seen_run, tid)| Over { tid, seen_run }));
        }
        Ok(over)
    }

    /// Marks as interrupted those of `over` that nothing else arrived for, in one transaction: give it a batch at a
    /// time. From then on nothing reads their content (their root never came to say they were free of secrets), but it is
    /// erased only after [`GRACE_NS`]. Returns how many were closed.
    pub fn close_over(&mut self, over: &[Over]) -> Result<usize> {
        let index_content = self.opts.index_content;
        let run_ns = self.run_ns;
        let mut closed = 0;
        let mut clean = false;
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        {
            let mut del = tx.prepare_cached("DELETE FROM open_traces WHERE tid = ?1 AND seen_run = ?2")?;
            let mut tr = tx.prepare_cached(&format!(
                "UPDATE traces AS t SET run_state = CASE WHEN {ROOT_ENDED} THEN 0 ELSE 2 END WHERE t.tid = ?1
                 RETURNING run_state, withheld"
            ))?;
            let mut ob = tx.prepare_cached(
                "UPDATE observations SET state = ?2 WHERE trace_tid = ?1 AND state != 0 AND state = ?3",
            )?;
            let mut index = crate::write::TextIndex::new(&tx, index_content)?;
            for o in over {
                if del.execute([o.tid, o.seen_run])? == 0 {
                    continue; // it went on
                }
                closed += 1;
                // the trace first: whether its root had ended is read from the spans before they change
                let (state, withheld): (i64, i64) = tr.query_row([o.tid], |r| Ok((r.get(0)?, r.get(1)?)))?;
                ob.execute(params![
                    o.tid,
                    SpanState::Interrupted.code(),
                    SpanState::Open.code()
                ])?;
                let state = RunState::from_code(state);
                // before what a cut turn set aside comes back: what is outside the turn does not
                // (the text index never had its words)
                if state == RunState::Done && withheld != withhold::SECRET {
                    clean |= crate::roots::settle(&tx, o.tid, true)?.changed;
                }
                if withhold::settle(&tx, o.tid, state, withheld, run_ns)? {
                    index.write(o.tid)?;
                }
            }
        }
        tx.commit()?;
        if clean {
            let _ = self.checkpoint();
        }
        Ok(closed)
    }

    /// [`Self::find_over`] and [`Self::close_over`] at once, for whoever has nothing else to write.
    pub fn sweep_open(&mut self) -> Result<usize> {
        let mut n = 0;
        for batch in self.find_over()?.chunks(SWEEP_BATCH) {
            n += self.close_over(batch)?;
        }
        Ok(n)
    }

    /// Erases the content of up to [`SWEEP_BATCH`] traces that were cut for longer than [`GRACE_NS`]. Returns how many;
    /// a full batch means there may be more.
    pub fn erase_held(&mut self) -> Result<usize> {
        let before = self.run_ns.saturating_sub(GRACE_NS);
        let due: Vec<i64> = self
            .conn
            .prepare_cached(
                "SELECT h.tid FROM held_traces h JOIN traces t ON t.tid = h.tid
                 WHERE h.since_run <= ?1 AND t.run_state = 2 LIMIT ?2",
            )?
            .query_map([before, SWEEP_BATCH as i64], |r| r.get(0))?
            .collect::<std::result::Result<_, _>>()?;
        if due.is_empty() {
            return Ok(0);
        }
        let index_content = self.opts.index_content;
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        {
            let mut index = crate::write::TextIndex::new(&tx, index_content)?;
            for tid in &due {
                withhold::withhold(&tx, *tid, Why::Cut)?;
                index.write(*tid)?;
            }
        }
        tx.commit()?;
        // the old pages leave the WAL too; a reader in the way only delays it
        let _ = self.checkpoint();
        Ok(due.len())
    }
}

fn emitter(pid: Option<i64>, start: Option<i64>) -> Option<Emitter> {
    Some(Emitter {
        pid: u32::try_from(pid?).ok()?,
        start: start.unwrap_or(0) as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_process_is_alive_only_with_its_own_start_time() {
        let me = Emitter::of_pid(std::process::id()).unwrap();
        assert!(me.is_alive());
        let reused = Emitter {
            start: me.start + 1,
            ..me
        };
        assert!(!reused.is_alive(), "a reused PID is another process");
        assert!(!Emitter { start: 0, ..me }.is_alive());
        assert_eq!(Emitter::of_pid(0), None);

        let mut c = std::process::Command::new("sleep")
            .arg("60")
            .spawn()
            .unwrap();
        let e = Emitter::of_pid(c.id()).unwrap();
        assert!(e.is_alive());
        c.kill().unwrap();
        // killed but not collected yet: a zombie does not send anything else
        for _ in 0..200 {
            if !e.is_alive() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(!e.is_alive());
        c.wait().unwrap();
        assert!(!e.is_alive());
    }

    #[test]
    fn nothing_stays_open_for_ever() {
        for (alive, root, limit) in [
            (None, false, SILENCE_UNKNOWN_NS),
            (Some(true), false, SILENCE_ALIVE_NS),
            (Some(true), true, SILENCE_ROOT_ENDED_NS),
            (None, true, SILENCE_ROOT_ENDED_NS),
        ] {
            for owns in [true, false] {
                assert!(!is_over(alive, owns, root, limit), "{alive:?} {root}");
                assert!(is_over(alive, owns, root, limit + 1), "{alive:?} {root}");
            }
        }
        assert!(is_over(Some(false), true, false, 0));
        assert!(!is_over(Some(false), false, false, SILENCE_UNKNOWN_NS), "not the process of the root");
        assert!(is_over(Some(false), false, false, SILENCE_UNKNOWN_NS + 1));
    }
}
