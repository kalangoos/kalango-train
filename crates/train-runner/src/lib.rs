//! Kalango Train runner (P3, P5): the job composer and its rules ([`job`]), consent ([`consent`]), the GPU and the batch
//! that fits beside the shared model server ([`gpu`]), the pinned Python tool ([`env`]) and one run ([`run`]).
//!
//! Every run is isolated ([`sandbox`]: no network, no keys, writes only in its own folder) and only executes model
//! code listed, byte for byte, in a manifest ([`code`]), on private copies of its data ([`inputs`]). GGUF export and
//! the evaluator run in the same isolation, and each ends with everything it started ([`isolated`]). What
//! any of them leaves behind is read back only through [`output`], and of a training only what [`kept`] knows stays.
//!
//! [`remote`] (P5) only generates the files for SLURM, Modal and KubeRay: training is local in the KalangoOS.
//! [`bench`] (P6) runs liquid-finetune's own evaluator on a GGUF and writes the `async_eval` section for SLURM.
//!
//! [`isolated`] owns every process started here, the `llama-server`s too; [`files`] reads a file without trusting it.
//!
//! liquid-finetune stays a separate tool: it is run as a child process, never imported (AGENTS.md).

pub mod bench;
pub mod checkpoint;
pub mod code;
pub mod consent;
pub mod env;
pub mod files;
pub mod gpu;
pub mod inputs;
pub mod installed;
pub mod isolated;
pub mod job;
pub mod kept;
pub mod lengths;
pub mod merge;
pub mod output;
pub mod own;
pub mod remote;
pub mod run;
pub mod sandbox;
