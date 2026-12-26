//! Kalango Train export and registry (P3): GGUF through the pinned llama.cpp ([`gguf`]) and the model registry that
//! promotes a candidate only with a gate pass, keeps a restore point and always gets back to the factory model
//! ([`registry`]), a `llama-server` of our own for candidates and smoke tests ([`serve`]), and the gate and the promotion that the command
//! line and the window both run ([`promotion`]), always with a frozen evaluation of the person's own ([`frozen`]).

pub mod frozen;
pub mod gguf;
pub mod promotion;
pub mod registry;
pub mod serve;
pub mod sizes;
pub mod whole;
