//! Kalango Train evaluation, the part P2 needs and P3 builds on:
//!
//! - [`suite`]: synthetic suites versioned in the repository and the tool-call metrics that separate a base model
//!   from a tuned one (exact arguments, per-key accuracy, forbidden calls, unneeded calls);
//! - [`local`]: the model under test through `llama-server` (the system's LFM3 socket, or a candidate GGUF);
//! - [`frontier`]: the frontier judge and teacher (OpenRouter, Anthropic, Gemini, OpenAI), synthetic data only.
//!
//! - [`gate`] (P3): repeated rounds, the paired bootstrap, the safety rule and the decision that lets a candidate be
//!   promoted (a [`gate::GatePass`] exists only when every rule passed);
//! - [`distill`] (P3): teacher answers from a frontier model turned into SFT candidates for the review queue.

pub mod distill;
#[cfg(test)]
mod fake;
pub mod frontier;
pub mod gate;
pub mod local;
pub mod own;
pub mod served;
pub mod suite;

use std::path::Path;

/// Runs a suite against a model; failures to reach the model are errors (never a silent pass).
pub fn run(ep: &local::Endpoint, cases: &[suite::Case]) -> Result<Vec<suite::CaseResult>, String> {
    cases
        .iter()
        .map(|c| local::chat(ep, &c.messages, &c.tools).map(|a| suite::score(c, &a)).map_err(|e| format!("{}: {e}", c.id)))
        .collect()
}

/// The suites folder: `avaliacao` next to the program, as an installed one has it; a development build without one reads
/// the repository's. An installed program never looks where it was compiled: whoever made that path on another computer
/// would choose the safety cases of the gate.
pub fn suites_dir() -> &'static Path {
    static DIR: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        let here = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join("avaliacao"))).unwrap_or_else(|| "/usr/lib/kalango/train/avaliacao".into());
        #[cfg(debug_assertions)]
        if !here.is_dir() {
            return concat!(env!("CARGO_MANIFEST_DIR"), "/../../testes/avaliacao").into();
        }
        here
    })
}
