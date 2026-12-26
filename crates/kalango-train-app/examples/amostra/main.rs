//! Writes the invented sample of agent turns (or, with a scenario name, the design's example content for it) (OTLP/JSON lines, times relative to now) for `kalango-train ingest`:
//!
//! ```sh
//! cargo run -p kalango-train-app --example amostra > /tmp/amostra.jsonl
//! kalango-train --data-dir /tmp/train-amostra ingest /tmp/amostra.jsonl
//! ```
//!
//! Every text, file name and address in it is invented (`exemplo.test`); see `src/sample.rs`.

#[path = "../../src/sample.rs"]
mod sample;

// the design scenarios, one module per front of the screens (each answers only the names it owns)
mod ajustes;
mod rastro_detalhe;
mod rastros;
mod visao;

fn main() {
    // `KALANGO_TRAIN_AGORA=<unix seconds>` pins "now" (the captures compare against the design's clock)
    let now = std::env::var("KALANGO_TRAIN_AGORA")
        .ok()
        .and_then(|v| v.parse::<i64>().ok())
        .map(|s| s * 1_000_000_000)
        .unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as i64)
                .unwrap_or(0)
        });
    // `amostra <cenario>`: the design's example content for that scenario; the plain sample otherwise
    let name = std::env::args().nth(1).unwrap_or_default();
    let reqs = rastros::scenario(&name, now)
        .or_else(|| rastro_detalhe::scenario(&name, now))
        .or_else(|| visao::scenario(&name, now))
        .or_else(|| ajustes::scenario(&name, now))
        .unwrap_or_else(|| {
            if name == "sessoes" {
                sample::sessions_requests(now)
            } else {
                sample::requests(now)
            }
        });
    print!("{}", sample::lines(reqs));
}
