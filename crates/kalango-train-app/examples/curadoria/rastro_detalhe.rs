//! Scores of the design scenarios of an opened trace (`examples/amostra/rastro_detalhe.rs`): besides the person's
//! approval, which the ingest makes from the root's signal, the design shows "sem desfazer" (the person did not undo
//! it), "formato de chamada válido" and "qualidade 0,86". Invented, like the trace.

use train_core::{Score, ScoreSource, ScoreValue, TraceId};
use train_store::Store;

/// The trace the scenarios open (`TRACE_ID` of `examples/amostra/rastro_detalhe.rs`).
const TRACE_ID: &str = "9c1f3a7b5d0e4c8f9a2b6d1e0f73e204";

/// Writes the state of scenario `name`; `false` when the name is not one of this module's.
pub fn scenario(name: &str, s: &mut Store) -> bool {
    match name {
        "rastro-detalhe" | "rastro-conteudo-grande" => {
            scores(s);
            true
        }
        // the same trace, with a score the person can give by hand: the button exists only then
        "rastro-detalhe-pontuar" => {
            scores(s);
            let kind = train_store::registry::ScoreKind::Num { min: 0.0, max: 1.0 };
            s.create_score_def("utilidade", kind, &str::to_owned).expect("pontuação");
            true
        }
        // still running: the person has not answered and nothing evaluated it yet
        "rastro-em-andamento" => true,
        _ => false,
    }
}

fn scores(s: &mut Store) {
    let trace_id = TraceId::from_hex(TRACE_ID).expect("id do rastro");
    // a little after the turn ended (14:32:11.8 with the design's clock)
    let ts_ns = std::env::var("KALANGO_TRAIN_AGORA")
        .ok()
        .and_then(|v| v.parse::<i64>().ok())
        .map_or(0, |now| (now - 7 * 60 - 48) * 1_000_000_000);
    let score = |id: &str, name: &str, value: ScoreValue, source: ScoreSource| Score {
        id: id.into(),
        trace_id,
        observation_id: None,
        name: name.into(),
        value,
        source,
        comment: None,
        ts_ns,
    };
    s.add_scores(&[
        score(
            "rd-undo",
            "undo",
            ScoreValue::Bool(false),
            ScoreSource::Signal,
        ),
        score(
            "rd-format",
            "tool_call_valid",
            ScoreValue::Bool(true),
            ScoreSource::Eval,
        ),
        score(
            "rd-quality",
            "quality",
            ScoreValue::Num(0.86),
            ScoreSource::Eval,
        ),
    ])
    .expect("pontuações");
}
