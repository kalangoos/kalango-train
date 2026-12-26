//! Kalango Train curation (PLANO §7): candidates from traces, personal-data scrubbing, deduplication, quality,
//! the review queue, splits by session, the frozen evaluation set, contamination and the converters to the
//! liquid-finetune formats (LFM3 template only).
//!
//! Invariants (tested in `tests/`): no item reaches `approved` without the scrub and a person's action (by type:
//! `train_core::privacy`); export takes only `Item<Approved>`; a synthetic trace with an injected e-mail never
//! reaches the queue with it; a sealed set refuses edits; training never sees a sealed or contaminated item.

pub mod candidates;
pub mod contamination;
pub mod convert;
pub mod dedup;
pub mod export;
pub mod pipeline;
pub mod quality;
pub mod queue;
pub mod scrub;
pub mod split;
pub mod text;

pub use scrub::PiiScrubber;
