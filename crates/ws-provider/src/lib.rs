//! WeightSwarm weight provider: verified, prioritised, single-flight access
//! to model tensors across the storage tiers.

pub mod provider;
pub mod scheduler;

pub use provider::{
    ExportReport, MappedTensor, PrefetchHandle, PrefetchReport, ProviderConfig, ProviderStats,
    ReadOptions, Residency, ResidencyState, Segments, SourceStats, TensorView, VerifyReport,
    WeightProvider, set_default_compressed_ram,
};
pub use scheduler::{Lane, Scheduler, SchedulerStats};
