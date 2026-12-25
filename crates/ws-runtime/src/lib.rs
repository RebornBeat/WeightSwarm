//! A CPU inference runtime for Llama-family decoder models.
//!
//! It reads weights through the [`ws_provider::WeightProvider`] (so the same
//! verified, content-addressed bytes that the swarm distributes are what run),
//! executes the forward pass on quantized or float matrices, keeps a KV
//! cache that can roll back, samples, tokenizes, and speeds decoding up with
//! exact speculative sampling. It is a real engine — small and unfused, not
//! a replacement for GPU runtimes.

#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]

pub mod batch;
pub mod chat;
mod compact;
pub mod config;
pub mod dflash;
pub mod encoder;
pub mod engine;
pub mod fleet;
pub mod gguf;
pub mod json;
pub mod kv;
pub mod loader;
pub mod lora;
pub mod mamba;
pub mod matrix;
pub mod medusa;
pub mod metrics;
pub mod model;
pub mod mtp;
mod ollama;
pub mod ops;
pub mod pace;
pub mod precision;
mod presplit;
pub mod resident;
pub mod sampler;
pub mod server;
pub mod speech;
pub mod speech_server;
pub mod spill;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
pub mod tokenizer;
pub mod vision;
pub mod wordpiece;
pub mod workgroup;

pub use config::Config;
pub use engine::{Engine, GenParams, Stats};
pub use kv::{KvCache, KvFormat};
pub use matrix::Matrix;
pub use model::{
    Expert, ExpertSource, Ffn, Model, MoeFfn, ResidentExperts, SharedExpert, Slot, Want,
};
pub use sampler::{Sampler, SamplerConfig};
pub use tokenizer::Tokenizer;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Config(String),
    #[error("missing tensor '{0}'")]
    MissingTensor(String),
    #[error("tensor '{name}': {why}")]
    BadTensor { name: String, why: String },
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    #[error("{0}")]
    Context(String),
    #[error(transparent)]
    Provider(#[from] ws_core::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
