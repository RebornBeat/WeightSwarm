//! Fetch-vs-derive planning: given what is local, what is on the network and
//! how fast this machine is, which route gets a quantized artifact ready
//! soonest? There is no universal answer — this is the arithmetic that
//! decides per case.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Environment {
    /// Effective download goodput from the best source, bytes/s.
    pub link_bps: f64,
    /// Effective goodput from a trusted LAN peer, bytes/s (0 if none).
    pub lan_bps: f64,
    /// Quantizer throughput on this machine, weights/s (measure it).
    pub quant_weights_per_s: f64,
    pub disk_write_bps: f64,
    pub disk_read_bps: f64,
    /// 1.0 when idle; > 1 stretches compute while inference is running.
    pub cpu_contention: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Target {
    pub weights: u64,
    pub target_bytes: u64,
    pub canonical_bytes: u64,
    /// The exact target artifact is already in the local cache.
    pub target_cached: bool,
    /// A published copy of the target exists on the network.
    pub target_published: bool,
    /// A LAN peer already holds the target (e.g. derived by another device).
    pub target_on_lan: bool,
    /// The canonical (high-precision) source is already local.
    pub canonical_local: bool,
    /// The canonical source can be fetched.
    pub canonical_published: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Path {
    ReuseCached,
    FetchLan,
    FetchPublished,
    DeriveLocal,
    FetchCanonicalThenDerive,
    /// Fetch canonical tensors and quantize them while they arrive.
    StreamDerive,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PathCost {
    pub path: Path,
    pub seconds: f64,
    pub network_bytes: u64,
}

/// Fixed cost of looking up and validating a cached artifact.
const REUSE_SECONDS: f64 = 0.05;
/// Pipelined derivation never overlaps perfectly.
const PIPELINE_INEFFICIENCY: f64 = 1.10;

/// All feasible routes, fastest first.
pub fn plan(env: &Environment, t: &Target) -> Vec<PathCost> {
    let mut v = Vec::new();
    let quant = t.weights as f64 / env.quant_weights_per_s.max(1.0) * env.cpu_contention.max(1.0);
    let write_target = t.target_bytes as f64 / env.disk_write_bps.max(1.0);
    if t.target_cached {
        v.push(PathCost {
            path: Path::ReuseCached,
            seconds: REUSE_SECONDS,
            network_bytes: 0,
        });
    }
    if t.target_on_lan && env.lan_bps > 0.0 {
        v.push(PathCost {
            path: Path::FetchLan,
            seconds: t.target_bytes as f64 / env.lan_bps
                + write_target.min(t.target_bytes as f64 / env.lan_bps),
            network_bytes: 0,
        });
    }
    if t.target_published {
        // download and write overlap; the slower of the two bounds it
        let s = (t.target_bytes as f64 / env.link_bps.max(1.0)).max(write_target);
        v.push(PathCost {
            path: Path::FetchPublished,
            seconds: s,
            network_bytes: t.target_bytes,
        });
    }
    if t.canonical_local {
        let read = t.canonical_bytes as f64 / env.disk_read_bps.max(1.0);
        v.push(PathCost {
            path: Path::DeriveLocal,
            seconds: read.max(quant) + write_target.min(quant.max(read)),
            network_bytes: 0,
        });
    }
    if t.canonical_published && !t.canonical_local {
        let dl = t.canonical_bytes as f64 / env.link_bps.max(1.0);
        v.push(PathCost {
            path: Path::FetchCanonicalThenDerive,
            seconds: dl + quant + write_target,
            network_bytes: t.canonical_bytes,
        });
        v.push(PathCost {
            path: Path::StreamDerive,
            seconds: dl.max(quant) * PIPELINE_INEFFICIENCY + write_target.min(dl.max(quant)),
            network_bytes: t.canonical_bytes,
        });
    }
    v.sort_by(|a, b| a.seconds.total_cmp(&b.seconds));
    v
}

pub fn best(env: &Environment, t: &Target) -> Option<PathCost> {
    plan(env, t).into_iter().next()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env() -> Environment {
        Environment {
            link_bps: 50e6,
            lan_bps: 0.0,
            quant_weights_per_s: 200e6,
            disk_write_bps: 500e6,
            disk_read_bps: 1e9,
            cpu_contention: 1.0,
        }
    }

    /// An 8B-parameter model: ~4.5 GB at Q4_0, ~16 GB canonical F16.
    fn target() -> Target {
        Target {
            weights: 8_000_000_000,
            target_bytes: 4_500_000_000,
            canonical_bytes: 16_000_000_000,
            target_cached: false,
            target_published: true,
            target_on_lan: false,
            canonical_local: false,
            canonical_published: true,
        }
    }

    #[test]
    fn cached_artifact_always_wins() {
        let t = Target {
            target_cached: true,
            ..target()
        };
        assert_eq!(best(&env(), &t).unwrap().path, Path::ReuseCached);
    }

    #[test]
    fn published_target_beats_downloading_the_big_canonical() {
        let b = best(&env(), &target()).unwrap();
        assert_eq!(b.path, Path::FetchPublished);
        assert_eq!(b.network_bytes, 4_500_000_000);
    }

    #[test]
    fn local_canonical_wins_on_a_slow_link() {
        let slow = Environment {
            link_bps: 5e6,
            ..env()
        }; // 4.5 GB would take 15 min
        let t = Target {
            canonical_local: true,
            ..target()
        };
        let b = best(&slow, &t).unwrap();
        assert_eq!(b.path, Path::DeriveLocal, "{b:?}");
        assert_eq!(b.network_bytes, 0);
    }

    #[test]
    fn deriving_loses_when_compute_is_slow_or_busy() {
        let t = Target {
            canonical_local: true,
            ..target()
        };
        let fast_link = Environment {
            link_bps: 400e6,
            ..env()
        };
        assert_eq!(best(&fast_link, &t).unwrap().path, Path::FetchPublished);
        let busy = Environment {
            cpu_contention: 6.0,
            link_bps: 100e6,
            ..env()
        };
        assert_eq!(best(&busy, &t).unwrap().path, Path::FetchPublished);
    }

    #[test]
    fn unpublished_target_streams_when_that_is_faster_than_serial() {
        let t = Target {
            target_published: false,
            ..target()
        };
        let p = plan(&env(), &t);
        assert_eq!(p[0].path, Path::StreamDerive);
        let serial = p
            .iter()
            .find(|c| c.path == Path::FetchCanonicalThenDerive)
            .unwrap();
        assert!(p[0].seconds < serial.seconds);
    }

    #[test]
    fn lan_peer_beats_the_wan() {
        let e = Environment {
            lan_bps: 110e6,
            ..env()
        };
        let t = Target {
            target_on_lan: true,
            ..target()
        };
        assert_eq!(best(&e, &t).unwrap().path, Path::FetchLan);
    }

    #[test]
    fn no_route_is_reported_as_none() {
        let t = Target {
            target_published: false,
            canonical_published: false,
            ..target()
        };
        assert!(best(&env(), &t).is_none());
    }
}
