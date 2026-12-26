//! The training environment of an installed system: what the person accepts ([`install::plan`]), the download, the
//! installation, the proof that it trains, the repair and the removal.
//!
//! Nothing here runs what it fetches. `kalango-train-ambiente` ([`helper`]) does the two steps that read bytes from
//! outside, closed in by Landlock: the download reaches the network and one folder; the unpacking reaches two folders
//! and no network, and only copies files out of archives whose SHA-256 is in [`manifest`]. The first Python of the new
//! environment starts in the isolation every training has, for the final proof.

pub mod fetch;
pub mod helper;
pub mod install;
pub mod licenses;
pub mod manifest;
pub mod unpack;
