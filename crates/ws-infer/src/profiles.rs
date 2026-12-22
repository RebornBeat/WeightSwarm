//! Objective profiles: what "best" means is the user's call, so each
//! profile is an explicit set of weights and hard constraints.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Profile {
    /// Low time-to-first-token and steady inter-token latency for one user.
    Interactive,
    /// Maximum single-stream decode speed.
    MaxSpeed,
    /// Maximum aggregate throughput across concurrent requests.
    Throughput,
    /// Highest quality that fits, speed second.
    QualityFirst,
    /// Run the biggest/best model that can run at all, with bounded stalls.
    MemoryConstrained,
    Balanced,
}

#[derive(Clone, Copy, Debug)]
pub struct Weights {
    pub ttft: f64,
    pub decode: f64,
    pub throughput: f64,
    pub quality: f64,
    pub memory: f64,
}

impl Profile {
    pub fn weights(self) -> Weights {
        match self {
            Profile::Interactive => Weights {
                ttft: 0.40,
                decode: 0.35,
                throughput: 0.0,
                quality: 0.20,
                memory: 0.05,
            },
            Profile::MaxSpeed => Weights {
                ttft: 0.10,
                decode: 0.75,
                throughput: 0.0,
                quality: 0.15,
                memory: 0.0,
            },
            Profile::Throughput => Weights {
                ttft: 0.05,
                decode: 0.15,
                throughput: 0.60,
                quality: 0.15,
                memory: 0.05,
            },
            Profile::QualityFirst => Weights {
                ttft: 0.05,
                decode: 0.15,
                throughput: 0.0,
                quality: 0.80,
                memory: 0.0,
            },
            Profile::MemoryConstrained => Weights {
                ttft: 0.10,
                decode: 0.20,
                throughput: 0.0,
                quality: 0.40,
                memory: 0.30,
            },
            Profile::Balanced => Weights {
                ttft: 0.20,
                decode: 0.30,
                throughput: 0.10,
                quality: 0.30,
                memory: 0.10,
            },
        }
    }

    /// Minimum acceptable quality unless the user overrides it. A speed
    /// profile never silently accepts a visibly degraded model.
    pub fn default_quality_floor(self) -> f64 {
        match self {
            Profile::QualityFirst => 0.99,
            Profile::MemoryConstrained => 0.80,
            _ => 0.93,
        }
    }

    pub fn parse(s: &str) -> Option<Profile> {
        Some(match s.to_ascii_lowercase().as_str() {
            "interactive" => Profile::Interactive,
            "max-speed" | "maxspeed" | "speed" => Profile::MaxSpeed,
            "throughput" => Profile::Throughput,
            "quality" | "quality-first" => Profile::QualityFirst,
            "memory" | "memory-constrained" => Profile::MemoryConstrained,
            "balanced" => Profile::Balanced,
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_are_normalised_and_floors_are_ordered() {
        for p in [
            Profile::Interactive,
            Profile::MaxSpeed,
            Profile::Throughput,
            Profile::QualityFirst,
            Profile::MemoryConstrained,
            Profile::Balanced,
        ] {
            let w = p.weights();
            let sum = w.ttft + w.decode + w.throughput + w.quality + w.memory;
            assert!((sum - 1.0).abs() < 1e-9, "{p:?}: {sum}");
        }
        assert!(
            Profile::QualityFirst.default_quality_floor()
                > Profile::Balanced.default_quality_floor()
        );
        assert!(
            Profile::MemoryConstrained.default_quality_floor()
                < Profile::Balanced.default_quality_floor()
        );
        assert_eq!(Profile::parse("Max-Speed"), Some(Profile::MaxSpeed));
        assert_eq!(Profile::parse("nope"), None);
    }
}
