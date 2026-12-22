//! Energy accounting from Intel/AMD RAPL counters, so the planner can
//! optimise joules per token and users can see what a model costs to run.
//! Counters wrap; the meter handles that. The root directory is injectable
//! so the logic is tested against a fake sysfs tree.

use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
struct Domain {
    name: String,
    energy_path: PathBuf,
    max_range_uj: u64,
}

pub struct EnergyMeter {
    domains: Vec<Domain>,
}

#[derive(Clone, Debug)]
pub struct Reading {
    uj: Vec<u64>,
}

impl EnergyMeter {
    /// Finds top-level package domains under `root` (normally
    /// `/sys/class/powercap`). Sub-domains (core, dram) are skipped so
    /// energy is not double counted.
    pub fn discover(root: &Path) -> EnergyMeter {
        let mut domains = Vec::new();
        if let Ok(rd) = std::fs::read_dir(root) {
            let mut entries: Vec<_> = rd.flatten().collect();
            entries.sort_by_key(|e| e.file_name());
            for e in entries {
                let fname = e.file_name().to_string_lossy().into_owned();
                // top-level domains look like "intel-rapl:0", sub-domains "intel-rapl:0:1"
                let Some((_, rest)) = fname.split_once("rapl:") else {
                    continue;
                };
                if rest.contains(':') {
                    continue;
                }
                let p = e.path();
                let read = |f: &str| {
                    std::fs::read_to_string(p.join(f))
                        .ok()
                        .map(|s| s.trim().to_string())
                };
                let (Some(max), Some(_)) = (
                    read("max_energy_range_uj").and_then(|s| s.parse::<u64>().ok()),
                    read("energy_uj"),
                ) else {
                    continue;
                };
                domains.push(Domain {
                    name: read("name").unwrap_or(fname),
                    energy_path: p.join("energy_uj"),
                    max_range_uj: max,
                });
            }
        }
        EnergyMeter { domains }
    }

    pub fn system() -> EnergyMeter {
        Self::discover(Path::new("/sys/class/powercap"))
    }

    pub fn available(&self) -> bool {
        !self.domains.is_empty()
    }

    pub fn domain_names(&self) -> Vec<&str> {
        self.domains.iter().map(|d| d.name.as_str()).collect()
    }

    /// `None` if a counter cannot be read (e.g. no permission).
    pub fn read(&self) -> Option<Reading> {
        let uj: Option<Vec<u64>> = self
            .domains
            .iter()
            .map(|d| {
                std::fs::read_to_string(&d.energy_path)
                    .ok()?
                    .trim()
                    .parse()
                    .ok()
            })
            .collect();
        uj.map(|uj| Reading { uj })
    }

    /// Joules consumed between two readings, handling one counter wrap per domain.
    pub fn joules_between(&self, a: &Reading, b: &Reading) -> f64 {
        self.domains
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let (x, y) = (a.uj[i], b.uj[i]);
                (if y >= x {
                    y - x
                } else {
                    d.max_range_uj - x + y
                }) as f64
                    / 1e6
            })
            .sum()
    }

    /// Runs `f`, returning its result and the joules it consumed (when measurable).
    pub fn measure<T>(&self, f: impl FnOnce() -> T) -> (T, Option<f64>) {
        let before = self.read();
        let out = f();
        let after = self.read();
        let j = match (before, after) {
            (Some(a), Some(b)) => Some(self.joules_between(&a, &b)),
            _ => None,
        };
        (out, j)
    }
}

pub fn joules_per_token(joules: f64, tokens: u64) -> Option<f64> {
    (tokens > 0 && joules.is_finite() && joules >= 0.0).then(|| joules / tokens as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn fake(root: &Path, dom: &str, name: &str, energy: u64, max: u64) {
        let d = root.join(dom);
        fs::create_dir_all(&d).unwrap();
        fs::write(d.join("name"), name).unwrap();
        fs::write(d.join("energy_uj"), energy.to_string()).unwrap();
        fs::write(d.join("max_energy_range_uj"), max.to_string()).unwrap();
    }

    fn set(root: &Path, dom: &str, energy: u64) {
        fs::write(root.join(dom).join("energy_uj"), energy.to_string()).unwrap();
    }

    #[test]
    fn it_sums_packages_skips_subdomains_and_handles_wraparound() {
        let t = tempfile::tempdir().unwrap();
        fake(t.path(), "intel-rapl:0", "package-0", 1_000_000, 10_000_000);
        fake(t.path(), "intel-rapl:1", "package-1", 9_000_000, 10_000_000);
        fake(t.path(), "intel-rapl:0:0", "core", 5, 10_000_000);
        let m = EnergyMeter::discover(t.path());
        assert_eq!(m.domain_names(), vec!["package-0", "package-1"]);
        let a = m.read().unwrap();
        set(t.path(), "intel-rapl:0", 3_500_000); // +2.5 J
        set(t.path(), "intel-rapl:1", 1_000_000); // wrapped: 1 J to the limit + 1 J after
        let b = m.read().unwrap();
        let j = m.joules_between(&a, &b);
        assert!((j - 4.5).abs() < 1e-9, "{j}");
        assert_eq!(joules_per_token(j, 9), Some(0.5));
        assert_eq!(joules_per_token(j, 0), None);
        assert_eq!(joules_per_token(f64::NAN, 3), None);
    }

    #[test]
    fn measure_wraps_a_closure_and_missing_hardware_degrades_gracefully() {
        let t = tempfile::tempdir().unwrap();
        fake(t.path(), "intel-rapl:0", "package-0", 0, 1_000_000_000);
        let m = EnergyMeter::discover(t.path());
        let root = t.path().to_path_buf();
        let (v, j) = m.measure(|| {
            set(&root, "intel-rapl:0", 2_000_000);
            42
        });
        assert_eq!((v, j), (42, Some(2.0)));

        let none = EnergyMeter::discover(&t.path().join("nonexistent"));
        assert!(!none.available());
        // with no counters there is nothing to read; a zero-domain meter reports 0 J, and callers check `available()`
        let (v, j) = none.measure(|| 7);
        assert_eq!((v, j), (7, Some(0.0)));
        let _ = EnergyMeter::system().available(); // never panics
    }
}
