//! Weight quantization.
//!
// Block formats are walked with `chunks_exact(BLOCK)` zipped against other
// slices; `as_chunks` would only add type juggling to the same iteration.
#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]

pub mod activation;
pub mod alloc;
pub mod blob;
pub mod convert;
pub mod derive;
pub mod formats;
pub mod fp8;
pub mod gguf;
pub mod int8;
pub mod iq;
pub mod iq_tables;
pub mod kquants;
pub mod lowrank;
pub mod metrics;
pub mod mini;
pub mod pipeline;
pub mod prepack;
pub mod simd;
pub mod sparsity;
pub mod ternary;
pub mod tournament;
pub mod vmath;

pub use formats::{Format, QuantMatrix, quantize_weighted};
