//! Modelos › Linha do tempo: the registry's history as a river. What was the agent's model runs along the river; a
//! candidate is a tributary above it, a rejected one leaves below. Only the registry's file is read, and everything
//! drawn is a date it has.

use train_export::registry::{Book, State};

use crate::cycle;

const DAY: i64 = 86_400 * 1_000_000_000;
const HOUR: i64 = 3_600 * 1_000_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fate {
    Factory,
    Active,
    /// It was the agent's model, and another one took its place.
    Replaced,
    Candidate,
    Rejected,
    /// Put away by the person before it was ever promoted.
    PutAway,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub id: String,
    /// `None`: the factory model.
    pub name: Option<String>,
    pub base: String,
    pub fate: Fate,
    /// Where its stretch starts: when it became the agent's model, or when the model it left from did.
    pub from: i64,
    /// When it was made, or when it stopped being the agent's model.
    pub to: i64,
    pub score: Option<f64>,
    pub approved: bool,
    /// The safety cases it failed, when it was rejected.
    pub failures: usize,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Timeline {
    pub start: i64,
    pub end: i64,
    /// Oldest first.
    pub nodes: Vec<Node>,
    /// When each restore point was made, and the model it goes back to.
    pub points: Vec<(i64, Option<String>)>,
}

/// The story the registry tells, until `now`. `stands` says whether a frozen set (its version and stamp) still is what it
/// was: the scores and approvals of one that is not are left out.
pub fn of(book: &Book, now: i64, stands: &dyn Fn(i64, &str) -> bool) -> Timeline {
    let Some(factory) = book.entries.iter().find(|e| e.state == State::Factory) else { return Timeline::default() };
    let start = factory.created_ns;
    // who was the agent's model since when
    let mut reigns: Vec<(i64, &str)> = vec![(start, factory.id.as_str())];
    reigns.extend(book.log.iter().map(|l| (l.ts_ns, l.to.as_str())));
    let reign_at = |ts: i64| reigns.iter().rev().find(|(t, _)| *t <= ts).map_or(start, |r| r.0);
    let nodes = book
        .entries
        .iter()
        .map(|e| {
            let active = e.id == book.active;
            let (fate, from, to) = match e.state {
                State::Factory => (Fate::Factory, start, start),
                State::Promoted | State::Candidate if active => {
                    let since = reigns.iter().rev().find(|r| r.1 == e.id).map_or(e.created_ns, |r| r.0);
                    (Fate::Active, since, since)
                }
                State::Promoted => {
                    let i = reigns.iter().rposition(|r| r.1 == e.id);
                    let since = i.map_or(e.created_ns, |i| reigns[i].0);
                    (Fate::Replaced, since, i.and_then(|i| reigns.get(i + 1)).map_or(now, |r| r.0))
                }
                State::Rejected => (Fate::Rejected, reign_at(e.created_ns), e.created_ns),
                State::Candidate if e.archived => (Fate::PutAway, reign_at(e.created_ns), e.created_ns),
                State::Candidate => (Fate::Candidate, reign_at(e.created_ns), e.created_ns),
            };
            let set = |v: &serde_json::Value| stands(v["version_id"].as_i64().unwrap_or(0), v["hash"].as_str().unwrap_or_default());
            let gate = e.notes.get(cycle::NOTE_GATE).filter(|g| set(&g["own"]));
            Node {
                id: e.id.clone(),
                name: book.display_name(&e.id),
                base: cycle::short_base(&e.base),
                fate,
                from,
                to,
                score: e.notes.get(cycle::NOTE_FROZEN).filter(|f| set(f)).and_then(|f| f["score"].as_f64()),
                approved: gate.is_some_and(|g| g["promote"] == true),
                failures: e.safety.as_ref().map_or(0, |s| s.safety.total.saturating_sub(s.safety.passed)),
            }
        })
        .collect();
    Timeline { start, end: now.max(start + HOUR), nodes, points: book.history.iter().map(|h| (h.ts_ns, book.display_name(&h.from))).collect() }
}

/// The dates of the vertical lines: at most six, at round steps from the start.
pub fn ticks(start: i64, end: i64) -> Vec<i64> {
    let span = (end - start).max(1);
    let steps = [HOUR, 3 * HOUR, 6 * HOUR, 12 * HOUR, DAY, 2 * DAY, 3 * DAY, 7 * DAY, 14 * DAY, 30 * DAY, 60 * DAY, 90 * DAY, 180 * DAY, 365 * DAY];
    let step = steps.into_iter().find(|s| span / s < 6).unwrap_or(span / 5);
    (0..).map(|i| start + i * step).take_while(|t| *t <= end).take(6).collect()
}

/// Where a label goes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spot {
    /// The label's top left corner.
    pub x: f64,
    pub y: f64,
    /// Where the tributary ends (a node on the river: the node).
    pub end: (f64, f64),
    /// Where it leaves the river.
    pub from_x: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Layout {
    pub river: f64,
    pub height: f64,
    pub spots: Vec<Spot>,
}

const LEFT: f64 = 80.0;
const RIGHT: f64 = 125.0;
const LANE: f64 = 110.0;
/// The room a label takes.
pub const LABEL: (f64, f64) = (230.0, 56.0);

pub fn x_of(t: &Timeline, width: f64, ts: i64) -> f64 {
    let span = (t.end - t.start).max(1) as f64;
    LEFT + ((ts - t.start) as f64 / span).clamp(0.0, 1.0) * (width - LEFT - RIGHT).max(100.0)
}

/// Places every node for a drawing `width` wide: each label in the first lane where it covers no other.
pub fn layout(t: &Timeline, width: f64, least: f64) -> Layout {
    #[derive(Clone, Copy, PartialEq)]
    enum Side {
        Above,
        River,
        Below,
    }
    let side = |f: Fate| match f {
        Fate::Factory | Fate::Active => Side::River,
        Fate::Rejected => Side::Below,
        _ => Side::Above,
    };
    // (from, to) taken in each lane, by side
    let mut taken: [Vec<Vec<(f64, f64)>>; 3] = Default::default();
    let mut lane_of = |s: Side, from: f64, to: f64| -> usize {
        let lanes = &mut taken[s as usize];
        let i = lanes.iter().position(|l| l.iter().all(|(a, b)| to + 8.0 < *a || from > *b + 8.0)).unwrap_or(lanes.len());
        if i == lanes.len() {
            lanes.push(Vec::new());
        }
        lanes[i].push((from, to));
        i
    };
    let keep = |x: f64| x.min(width - LABEL.0).max(0.0);
    let placed: Vec<(Side, usize, f64, f64, f64)> = t
        .nodes
        .iter()
        .map(|n| {
            let s = side(n.fate);
            let end = x_of(t, width, n.to);
            // a tributary is never so short that it cannot be seen
            let from = if s == Side::River { end } else { x_of(t, width, n.from).min(end - 70.0).max(0.0) };
            let x = keep(match s {
                Side::River => end - 8.0,
                Side::Above => end - 30.0,
                Side::Below => end - 90.0,
            });
            (s, lane_of(s, from.min(x), x + LABEL.0), x, from, end)
        })
        .collect();
    let lanes = |s: Side| placed.iter().filter(|p| p.0 == s).map(|p| p.1 + 1).max().unwrap_or(0) as f64;
    let river = 100.0 + LANE * lanes(Side::Above).max(1.0);
    let river_labels = lanes(Side::River).max(1.0) * (LABEL.1 + 8.0);
    let spots = placed
        .iter()
        .map(|(s, lane, x, from, end)| {
            let lane = *lane as f64;
            let (y, end_y) = match s {
                Side::River => (river + 24.0 + lane * (LABEL.1 + 8.0), river),
                Side::Above => {
                    let end_y = river - 90.0 - lane * LANE;
                    (end_y - 34.0 - LABEL.1, end_y)
                }
                Side::Below => {
                    let end_y = river + 30.0 + river_labels + lane * LANE;
                    (end_y + 22.0, end_y)
                }
            };
            Spot { x: *x, y, end: (*end, end_y), from_x: *from }
        })
        .collect();
    let height = river + 60.0 + river_labels + lanes(Side::Below) * LANE + 40.0;
    Layout { river, height: height.max(least), spots }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn book() -> Book {
        let e = |id: &str, state: &str, day: i64| json!({"id": id, "state": state, "file": "f", "sha256": "", "bytes": 1, "base": "LiquidAI/LFM3-1.7B", "created_ns": day * DAY});
        serde_json::from_value(json!({
            "entries": [e("fabrica", "factory", 0), e("a", "promoted", 1), e("b", "promoted", 8), e("c", "candidate", 10), e("d", "rejected", 11)],
            "active": "b",
            "history": [{"ts_ns": 2 * DAY, "from": "fabrica", "to": "a", "reason": ""}, {"ts_ns": 9 * DAY, "from": "a", "to": "b", "reason": ""}],
            "log": [{"ts_ns": 2 * DAY, "from": "fabrica", "to": "a", "reason": ""}, {"ts_ns": 9 * DAY, "from": "a", "to": "b", "reason": ""}]
        }))
        .unwrap()
    }

    #[test]
    fn each_model_has_the_stretch_the_registry_says() {
        let t = of(&book(), 12 * DAY, &|_, _| true);
        let n = |i: usize| (t.nodes[i].fate, t.nodes[i].from / DAY, t.nodes[i].to / DAY);
        assert_eq!(n(0), (Fate::Factory, 0, 0));
        assert_eq!(n(1), (Fate::Replaced, 2, 9));
        assert_eq!(n(2), (Fate::Active, 9, 9));
        // what was made later left from the model the agent had then
        assert_eq!(n(3), (Fate::Candidate, 9, 10));
        assert_eq!(n(4), (Fate::Rejected, 9, 11));
        assert_eq!(t.points, vec![(2 * DAY, None), (9 * DAY, Some("kalango-assist-v1".into()))]);
    }

    #[test]
    fn no_label_covers_another_however_many_models() {
        let mut b = book();
        for i in 0..20 {
            let mut e = b.entries[3 + (i % 2)].clone();
            e.id = format!("x{i}");
            e.created_ns += i as i64 * HOUR;
            b.entries.push(e);
        }
        let t = of(&b, 13 * DAY, &|_, _| true);
        for width in [520.0, 900.0, 1530.0] {
            let l = layout(&t, width, 0.0);
            for (i, a) in l.spots.iter().enumerate() {
                assert!(a.x >= 0.0 && a.x + LABEL.0 <= width + 0.5 && a.y >= 0.0 && a.y + LABEL.1 <= l.height, "{width} {i} {a:?}");
                for b in &l.spots[i + 1..] {
                    let apart = a.x + LABEL.0 <= b.x || b.x + LABEL.0 <= a.x || a.y + LABEL.1 <= b.y || b.y + LABEL.1 <= a.y;
                    assert!(apart, "{width}: {a:?} {b:?}");
                }
            }
        }
    }

    #[test]
    fn the_dates_are_few_and_start_at_the_beginning() {
        for days in [0, 1, 5, 13, 90, 2000] {
            let v = ticks(0, days * DAY + HOUR);
            assert!(!v.is_empty() && v.len() <= 6 && v[0] == 0, "{days}: {v:?}");
        }
    }
}
