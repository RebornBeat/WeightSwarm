//! Speculative decoding.

pub mod adaptive;
pub mod draft;
pub mod lookahead;
pub mod portfolio;
pub mod verify;

/// A probability distribution over the vocabulary.
pub type Dist = Vec<f32>;
