//! The Specialized Engine Foundry.
//!
//! The Foundry turns knowledge about a model's *structure* and a machine's
//! *capabilities* into validated, signed execution recipes:
//!
//! 1. [`meb`] analyses a model manifest into a Model Execution Blueprint;
//! 2. [`levers`] records every known acceleration lever, which of them apply
//!    to a blueprint and machine, how they interact, and — honestly — which
//!    are implemented in WeightSwarm today;
//! 3. [`search`] generates candidate implementations, checks them against a
//!    reference for correctness, benchmarks them and keeps only real wins;
//! 4. [`capsule`] packages a winner as a signed, compatibility-checked
//!    recipe that a planner can select — never executable code.

pub mod capsule;
pub mod levers;
pub mod meb;
pub mod search;
pub mod spec;
