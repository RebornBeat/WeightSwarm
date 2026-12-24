//! The MoE expert engine.

pub mod cache;
pub mod census;
pub mod controller;
pub mod domain;
pub mod hidden;
pub mod naming;
pub mod pack;
pub mod precision;
pub mod predict;
pub mod prefetch;
pub mod prune;
pub mod sim;
pub mod token_route;

/// Identifies one expert of one MoE layer.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct ExpertKey {
    pub layer: u16,
    pub expert: u16,
}

impl ExpertKey {
    pub fn new(layer: usize, expert: usize) -> Self {
        ExpertKey {
            layer: layer as u16,
            expert: expert as u16,
        }
    }
}
