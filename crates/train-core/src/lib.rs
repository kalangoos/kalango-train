//! Tipos compartilhados do Kalango Train.
//!
//! Sem dependência de GTK, de rede nem de armazenamento. O que mora aqui:
//! ids ([`ids`]), tempo ([`time`]), procedência e taint ([`provenance`]), o modelo de dados dos rastros
//! ([`model`]) e a máquina de estados de privacidade dos itens de conjunto de dados ([`privacy`]).

pub mod ids;
pub mod model;
#[cfg(any(test, feature = "person-ui", feature = "person-cli", feature = "test-person"))]
pub mod person;
pub mod privacy;
pub mod provenance;
pub mod time;

pub use ids::{SpanId, TraceId};
pub use model::*;
pub use provenance::{ExternalKind, Provenance, Taint};
