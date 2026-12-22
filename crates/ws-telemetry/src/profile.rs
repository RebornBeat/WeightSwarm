//! Performance profiles: what a specific configuration measured on
//! specific hardware, keyed precisely enough that a number is never reused
//! outside the conditions that produced it.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::stats::{Summary, summarize};

/// `Family × ModelCore × Target × Capsule × Hardware × Runtime × Workload`.
/// Unknown fields are empty strings and widen the key (see `generalize`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ProfileKey {
    pub family: String,
    pub model_core: String,
    pub target: String,
    pub capsule: String,
    pub hardware: String,
    pub runtime: String,
    pub workload: String,
}

impl ProfileKey {
    /// A coarser key for sparse cohorts. Level 0 is the key itself; each
    /// level drops the least transferable detail first.
    pub fn generalize(&self, level: usize) -> ProfileKey {
        let mut k = self.clone();
        if level >= 1 {
            k.workload.clear();
        }
        if level >= 2 {
            k.capsule.clear();
        }
        if level >= 3 {
            k.runtime.clear();
        }
        if level >= 4 {
            k.hardware = k.hardware.split('/').next().unwrap_or("").to_string(); // keep the vendor/class only
        }
        k
    }

    pub fn id(&self) -> String {
        let bytes = serde_json::to_vec(self).expect("key serialises");
        hex::encode(&blake3::hash(&bytes).as_bytes()[..8])
    }
}

/// One benchmark run's outcome. Every field is optional because different
/// workloads report different things.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Measurement {
    pub ttft_ms: Option<f64>,
    pub prefill_tps: Option<f64>,
    pub decode_tps: Option<f64>,
    pub tpot_ms: Option<f64>,
    pub e2e_ms: Option<f64>,
    pub peak_vram_mb: Option<f64>,
    pub peak_ram_mb: Option<f64>,
    /// Task quality in [0, 1] (accuracy, pass rate, or 1 − normalised loss).
    pub quality: Option<f64>,
    pub energy_j_per_token: Option<f64>,
    pub stall_ms_p95: Option<f64>,
    pub cache_hit_rate: Option<f64>,
    pub network_bytes: Option<f64>,
}

impl Measurement {
    pub fn get(&self, metric: &str) -> Option<f64> {
        Some(match metric {
            "ttft_ms" => self.ttft_ms?,
            "prefill_tps" => self.prefill_tps?,
            "decode_tps" => self.decode_tps?,
            "tpot_ms" => self.tpot_ms?,
            "e2e_ms" => self.e2e_ms?,
            "peak_vram_mb" => self.peak_vram_mb?,
            "peak_ram_mb" => self.peak_ram_mb?,
            "quality" => self.quality?,
            "energy_j_per_token" => self.energy_j_per_token?,
            "stall_ms_p95" => self.stall_ms_p95?,
            "cache_hit_rate" => self.cache_hit_rate?,
            "network_bytes" => self.network_bytes?,
            _ => return None,
        })
    }

    pub const METRICS: [&'static str; 12] = [
        "ttft_ms",
        "prefill_tps",
        "decode_tps",
        "tpot_ms",
        "e2e_ms",
        "peak_vram_mb",
        "peak_ram_mb",
        "quality",
        "energy_j_per_token",
        "stall_ms_p95",
        "cache_hit_rate",
        "network_bytes",
    ];
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Line {
    key: ProfileKey,
    m: Measurement,
}

/// Append-only JSONL store of measurements, indexed by key.
pub struct ProfileStore {
    path: Option<PathBuf>,
    data: BTreeMap<ProfileKey, Vec<Measurement>>,
}

impl ProfileStore {
    pub fn in_memory() -> Self {
        ProfileStore {
            path: None,
            data: BTreeMap::new(),
        }
    }

    pub fn open(path: &Path) -> std::io::Result<Self> {
        let mut data: BTreeMap<ProfileKey, Vec<Measurement>> = BTreeMap::new();
        match std::fs::read_to_string(path) {
            Ok(text) => {
                for line in text.lines().filter(|l| !l.trim().is_empty()) {
                    // a torn last line (crash mid-append) is skipped, not fatal
                    if let Ok(l) = serde_json::from_str::<Line>(line) {
                        data.entry(l.key).or_default().push(l.m);
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        Ok(ProfileStore {
            path: Some(path.to_path_buf()),
            data,
        })
    }

    pub fn record(&mut self, key: ProfileKey, m: Measurement) -> std::io::Result<()> {
        if let Some(p) = &self.path {
            if let Some(dir) = p.parent() {
                std::fs::create_dir_all(dir)?;
            }
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)?;
            let mut line = serde_json::to_vec(&Line {
                key: key.clone(),
                m: m.clone(),
            })
            .map_err(std::io::Error::other)?;
            line.push(b'\n');
            f.write_all(&line)?;
        }
        self.data.entry(key).or_default().push(m);
        Ok(())
    }

    pub fn runs(&self, key: &ProfileKey) -> &[Measurement] {
        self.data.get(key).map_or(&[], |v| v.as_slice())
    }

    pub fn keys(&self) -> impl Iterator<Item = &ProfileKey> {
        self.data.keys()
    }

    pub fn summary(&self, key: &ProfileKey, metric: &str) -> Summary {
        summarize(
            &self
                .runs(key)
                .iter()
                .filter_map(|m| m.get(metric))
                .collect::<Vec<_>>(),
        )
    }

    /// Distribution of `metric` at the most specific level that has at least
    /// `min_runs` samples; returns the level used.
    pub fn best_available(
        &self,
        key: &ProfileKey,
        metric: &str,
        min_runs: usize,
    ) -> Option<(usize, Summary)> {
        for level in 0..=4 {
            let g = key.generalize(level);
            let samples: Vec<f64> = self
                .data
                .iter()
                .filter(|(k, _)| k.generalize(level) == g)
                .flat_map(|(_, runs)| runs.iter().filter_map(|m| m.get(metric)))
                .collect();
            if samples.len() >= min_runs {
                return Some((level, summarize(&samples)));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(hw: &str, workload: &str) -> ProfileKey {
        ProfileKey {
            family: "dense".into(),
            model_core: "llama-q4".into(),
            target: "decode".into(),
            capsule: "c1".into(),
            hardware: hw.into(),
            runtime: "rt-1".into(),
            workload: workload.into(),
        }
    }

    fn m(tps: f64) -> Measurement {
        Measurement {
            decode_tps: Some(tps),
            ..Default::default()
        }
    }

    #[test]
    fn records_persist_and_torn_lines_are_tolerated() {
        let dir = std::env::temp_dir().join(format!("ws-telemetry-test-{}", std::process::id()));
        let path = dir.join("profiles.jsonl");
        let _ = std::fs::remove_dir_all(&dir);
        let mut s = ProfileStore::open(&path).unwrap();
        s.record(key("nvidia/4090", "chat"), m(100.0)).unwrap();
        s.record(key("nvidia/4090", "chat"), m(110.0)).unwrap();
        drop(s);
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(b"{\"key\": broken")
            .unwrap();
        let s = ProfileStore::open(&path).unwrap();
        assert_eq!(s.runs(&key("nvidia/4090", "chat")).len(), 2);
        assert_eq!(
            s.summary(&key("nvidia/4090", "chat"), "decode_tps").mean,
            105.0
        );
        assert_eq!(s.summary(&key("nvidia/4090", "chat"), "ttft_ms").n, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sparse_keys_fall_back_to_coarser_cohorts() {
        let mut s = ProfileStore::in_memory();
        for i in 0..6 {
            s.record(key("nvidia/4090", &format!("w{i}")), m(100.0 + i as f64))
                .unwrap();
        }
        let wanted = key("nvidia/4090", "never-seen");
        assert!(s.best_available(&wanted, "decode_tps", 20).is_none());
        let (level, sum) = s.best_available(&wanted, "decode_tps", 5).unwrap();
        assert_eq!(level, 1, "dropping only the workload is enough");
        assert_eq!(sum.n, 6);
        // an exact match is preferred when it is dense enough
        for _ in 0..5 {
            s.record(wanted.clone(), m(50.0)).unwrap();
        }
        assert_eq!(s.best_available(&wanted, "decode_tps", 5).unwrap().0, 0);
    }

    #[test]
    fn key_ids_are_stable_and_distinct() {
        assert_eq!(key("a", "b").id(), key("a", "b").id());
        assert_ne!(key("a", "b").id(), key("a", "c").id());
        assert_eq!(key("nvidia/4090", "x").generalize(4).hardware, "nvidia");
    }
}
