//! Lossless compression for model weights.
//!
//! Floating-point weights are poorly served by generic compressors: the
//! *exponent* bits are highly skewed (most weights have similar magnitude)
//! while the *mantissa* bits are close to random. Splitting each tensor into
//! byte planes — so the skewed bytes are coded together — and entropy-coding
//! each plane separately captures the redundancy that exists and leaves the
//! random planes untouched. A fine-tune differs from its base in a way that
//! XOR-ing the two exposes, making deltas far smaller than either file.

pub mod planes;
pub mod rans;

pub use planes::{
    Dtype, compress_tensor, decompress_tensor, decompress_tensor_limited, delta_apply,
    delta_apply_limited, delta_compress,
};

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("corrupt compressed data: {0}")]
    Corrupt(&'static str),
    #[error("decoded size {0} exceeds the permitted {1} bytes")]
    TooLarge(usize, usize),
    #[error("data length {0} is not a multiple of the element size {1}")]
    Misaligned(usize, usize),
    #[error("base and target tensors differ in length ({0} vs {1} bytes)")]
    LengthMismatch(usize, usize),
}

pub type Result<T> = std::result::Result<T, Error>;
