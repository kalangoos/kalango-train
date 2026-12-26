//! Design scenarios of settings, prompts, generations and scores: invented content that reproduces the design's example for Configurações, Prompts, Gerações and Pontuações.

use serde_json::Value;

use crate::sample::{i, list, request, s, Turn, MS, SEC};

/// The requests for scenario `name`, or `None` when the name is not one of this module's.
pub fn scenario(name: &str, now_ns: i64) -> Option<Vec<Value>> {
    match name {
        "prompts" => Some(prompts(now_ns)),
        "geracoes" => Some(generations(now_ns)),
        "pontuacoes" => Some(score_turns(now_ns)),
        _ => None,
    }
}

const MIN: i64 = 60 * SEC;
const HOUR: i64 = 60 * MIN;
const DAY: i64 = 24 * HOUR;

/// One agent turn whose model call used prompt `name` version `version`, `ago` before now.
fn prompt_turn(n: u32, now_ns: i64, ago: i64, name: &str, version: i64) -> Value {
    let mut t = Turn::new(n, now_ns - ago, "metadata", "s-prompts");
    t.root(2400, vec![], vec![]);
    t.span(
        2,
        Some(1),
        "chat lfm3-1.7b-q8_0",
        100,
        2300,
        vec![
            s("gen_ai.operation.name", "chat"),
            s("gen_ai.provider.name", "llama.cpp"),
            s("gen_ai.request.model", "lfm3-1.7b-q8_0"),
            i("gen_ai.usage.input_tokens", 812),
            i("gen_ai.usage.output_tokens", 96),
            list("gen_ai.response.finish_reasons", &["stop"]),
            s("kalango.prompt.name", name),
            i("kalango.prompt.version", version),
        ],
        vec![],
    );
    request(&t, "kalango-agente")
}

/// Prompts: Sistema v7 (in use since today) over v6 (from 17/11), Ferramentas v4 (from 20/11, in use) over v3 (from
/// 10/11). The clock is the design's (27/11 14:40); the texts of Sistema go to the registry in the curation step.
fn prompts(now: i64) -> Vec<Value> {
    // (prompt, version, first use, last use), as time before now
    let uses: [(&str, i64, i64, i64); 4] = [
        ("Sistema", 7, 2 * HOUR, 10 * MIN),
        ("Sistema", 6, 10 * DAY, 5 * HOUR),
        ("Ferramentas", 4, 7 * DAY, HOUR + 40 * MIN),
        ("Ferramentas", 3, 17 * DAY, 8 * DAY),
    ];
    let mut out = Vec::new();
    let mut n = 0x700;
    for (name, version, first, last) in uses {
        for ago in [first, last] {
            out.push(prompt_turn(n, now, ago, name, version));
            n += 1;
        }
    }
    out
}

/// A turn named `name` (the trace's name) that started `at` ns after the epoch and lasted `ms`. In content mode: the
/// store keeps the name a producer gives a trace only then (in metadata mode the name is the generic one).
fn named_turn(n: u32, at: i64, name: &str, ms: i64) -> Turn {
    let mut t = Turn::new(n, at, "content", "s-geracoes");
    t.span(
        1,
        None,
        name,
        0,
        ms,
        vec![
            s("kalango.session.id", "s-geracoes"),
            s("kalango.agent.id", "agente"),
            s("kalango.privacy.mode", "content"),
            s("kalango.release", "0.1.1"),
        ],
        vec![],
    );
    t
}

/// A model call `name` in turn `t`, from `from_ms` for `ms`, with its tokens.
fn model_call(t: &mut Turn, k: u32, name: &str, from_ms: i64, ms: i64, tin: i64, tout: i64) {
    t.span(
        k,
        Some(1),
        name,
        from_ms,
        from_ms + ms,
        vec![
            s("gen_ai.operation.name", "chat"),
            s("gen_ai.provider.name", "llama.cpp"),
            s("gen_ai.request.model", "LFM3-1.7B"),
            i("gen_ai.usage.input_tokens", tin),
            i("gen_ai.usage.output_tokens", tout),
            list("gen_ai.response.finish_reasons", &["stop"]),
        ],
        vec![],
    );
}

/// Gerações: today's eleven model calls of the design (14:32:08 plan · enviar_email … 06:52:05 plan · bom_dia), with
/// their tokens and latencies (812/412 in 1,1 s reads 374 tokens/s). The clock is the design's, 14:40.
fn generations(now: i64) -> Vec<Value> {
    // the time of day of `h:m:s` today (the captures pin now at 14:40:00)
    let at = |h: i64, m: i64, sec: i64| now - (14 * HOUR + 40 * MIN) + h * HOUR + m * MIN + sec * SEC;
    let mut out = Vec::new();
    let mut t = named_turn(0x801, at(14, 32, 7) + 500 * MS, "enviar_email", 2_800);
    model_call(&mut t, 2, "plan", 500, 1_102, 812, 412);
    model_call(&mut t, 3, "compose", 1_700, 900, 1_090, 288);
    out.push(request(&t, "kalango-agente"));
    let mut t = named_turn(0x802, at(14, 20, 41) - 200 * MS, "abrir_arquivo", 900);
    model_call(&mut t, 2, "plan", 200, 500, 640, 150);
    out.push(request(&t, "kalango-agente"));
    let mut t = named_turn(0x803, at(13, 58, 12) - 200 * MS, "agendar", 1_200);
    model_call(&mut t, 2, "plan", 200, 800, 910, 220);
    out.push(request(&t, "kalango-agente"));
    // and one call in each hour before, from 6 on: the nine points of the latency chart
    let earlier = [
        (at(12, 41, 30), "resumir_nota", "plan", 980, 860, 294),
        (at(11, 5, 17), "buscar_arquivo", "plan", 560, 540, 140),
        (at(10, 22, 8), "criar_lembrete", "plan", 760, 720, 190),
        (at(9, 47, 53), "responder_email", "compose", 1_200, 1_240, 360),
        (at(8, 30, 12), "abrir_projeto", "plan", 360, 410, 72),
        (at(7, 15, 40), "ler_agenda", "plan", 610, 600, 122),
        (at(6, 52, 5), "bom_dia", "plan", 420, 380, 84),
    ];
    for (k, (start, turn, call, ms, tin, tout)) in earlier.into_iter().enumerate() {
        let mut t = named_turn(0x804 + k as u32, start - 200 * MS, turn, ms + 400);
        model_call(&mut t, 2, call, 200, ms, tin, tout);
        out.push(request(&t, "kalango-agente"));
    }
    out
}

/// Pontuações: one quiet turn a day for the last seven days (no signal of its own); the scores themselves are
/// written in the curation step (`examples/curadoria/ajustes.rs`), against these traces.
fn score_turns(now: i64) -> Vec<Value> {
    (0..7)
        .map(|d| {
            let t = named_turn(0x900 + d as u32, now - (d as i64) * DAY - 3 * HOUR, "kalango.turn", 1_500);
            request(&t, "kalango-agente")
        })
        .collect()
}
