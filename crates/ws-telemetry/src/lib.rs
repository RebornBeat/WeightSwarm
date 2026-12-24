//! Benchmark statistics, profile registry and population aggregation.

pub mod aggregate;
pub mod profile;
pub mod stats;

pub use aggregate::{Aggregator, ExpertHistogram, Published, Report, Usage, UsageBook, shares};
pub use profile::{Measurement, ProfileKey, ProfileStore};
pub use stats::{Comparison, Summary, bootstrap_ci, compare_paired, summarize};
