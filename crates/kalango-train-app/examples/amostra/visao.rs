//! Design scenarios of the overview: invented content that reproduces the design's example for Visão geral and first
//! use.
//!
//! - `visao-atrasada` (Visão geral) and `parado-visao-atrasada` (the same day with the receiver stopped): 1 284 traces
//!   today in the design's bell of twelve hours ending at the current hour, 1 072 yesterday (+212 since yesterday).
//!   The capture script adds the 31 drops of a full queue to the names with `atrasada`.
//! - `parado-visao-primeiro` (first use, receiver stopped) and `visao-ligada` (first use, collection on): no trace at
//!   all, only an empty request so the store exists and the scenario's settings can be written next to it.
//!
//! Every trace is a metadata-only turn with no content: nothing here comes from a real person.

use serde_json::{json, Value};

use crate::sample::{i, s, Turn, SEC};

const MINUTE: i64 = 60 * SEC;
const HOUR: i64 = 60 * MINUTE;
const DAY: i64 = 24 * HOUR;

/// Traces started in each of the twelve hours that end at the current one: the bars of the design (the tallest is 70
/// px), 1 284 in all.
const TODAY: [u32; 12] = [6, 14, 33, 62, 101, 136, 181, 226, 199, 148, 106, 72];

/// Yesterday's traces: 212 fewer than today.
const YESTERDAY: u32 = 1_072;

/// Traces per request (the receiver takes up to 2 000 spans in one request).
const BATCH: usize = 200;

const SESSIONS: [&str; 4] = [
    "s-visao-manha",
    "s-visao-tarde",
    "s-visao-relatorio",
    "s-visao-agenda",
];

/// The requests for scenario `name`, or `None` when the name is not one of this module's.
pub fn scenario(name: &str, now_ns: i64) -> Option<Vec<Value>> {
    match name {
        "visao-atrasada" | "parado-visao-atrasada" => Some(day_of_work(now_ns)),
        "parado-visao-primeiro" | "visao-ligada" => Some(vec![json!({"resourceSpans": []})]),
        _ => None,
    }
}

fn day_of_work(now_ns: i64) -> Vec<Value> {
    let hour_start = now_ns - now_ns.rem_euclid(HOUR);
    let day_start = now_ns - now_ns.rem_euclid(DAY);
    let mut turns = Vec::new();
    let mut n = 1_000u32;
    for (k, count) in TODAY.iter().enumerate() {
        let from = hour_start - (TODAY.len() - 1 - k) as i64 * HOUR;
        // the current hour only up to now (half a minute before, so every turn has ended)
        let span = if k + 1 == TODAY.len() {
            (now_ns - from - 30 * SEC).max(MINUTE)
        } else {
            HOUR
        };
        for j in 0..*count {
            turns.push(turn(n, from + i64::from(j) * span / i64::from(*count)));
            n += 1;
        }
    }
    // yesterday from 08:00 to about 20:00
    let yesterday = day_start - DAY + 8 * HOUR;
    for j in 0..YESTERDAY {
        turns.push(turn(n, yesterday + i64::from(j) * 40 * SEC));
        n += 1;
    }
    turns.chunks(BATCH).map(batch).collect()
}

fn turn(n: u32, start: i64) -> Turn {
    let mut t = Turn::new(n, start, "metadata", SESSIONS[n as usize % SESSIONS.len()]);
    t.root(1_200, vec![], vec![]);
    t
}

fn batch(turns: &[Turn]) -> Value {
    let spans: Vec<Value> = turns.iter().flat_map(|t| t.spans.iter().cloned()).collect();
    json!({"resourceSpans": [{
        "resource": {"attributes": [
            s("service.name", "kalango-agente"),
            i("kalango.schema_version", 1),
            s("kalango.privacy.mode", "metadata"),
        ]},
        "scopeSpans": [{"scope": {"name": "kalango.agent"}, "spans": spans}]
    }]})
}
