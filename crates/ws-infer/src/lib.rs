//! The WeightSwarm Execution Planner (WSEP).
//!
//! Given a model's available variants, the hardware, and what the user is
//! trying to do, choose the variant, backend, speculative method and
//! placement that best serve the stated objective — and say why. Predictions
//! come from a roofline performance model; measured profiles override them.

pub mod cascade;
pub mod energy;
pub mod hardware;
pub mod model;
pub mod multigpu;
pub mod perf;
pub mod planner;
pub mod profiles;
pub mod thermal;
pub mod topology;

pub use hardware::{Device, DeviceKind, HardwareProfile};
pub use model::{Backend, ModelSpec, MoeSpec, Variant};
pub use planner::{Candidate, Plan, PlanRequest, plan};
pub use profiles::Profile;
