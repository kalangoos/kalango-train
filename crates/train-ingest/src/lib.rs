//! Receptor OTLP/HTTP do Kalango Train. O contrato com quem emite está em `docs/INGEST.md`.

pub mod alive;
pub mod daemon;
pub mod normalize;
pub mod otlp;
pub mod pause;
pub mod peer;
pub mod queue;
pub mod redact;
pub mod server;

pub use daemon::{start, DaemonConfig, Running};
pub use normalize::{normalize, NormConfig, Normalized, SCHEMA_VERSION};
pub use server::ServerConfig;
