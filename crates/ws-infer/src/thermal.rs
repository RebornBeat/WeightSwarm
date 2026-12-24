//! Processor temperature from Linux's thermal zones, and how many cores to use so that it stays under a limit.
//! The root directory is injectable, as in [`crate::energy`].

use std::path::{Path, PathBuf};

pub struct Sensors {
    paths: Vec<PathBuf>,
}

impl Sensors {
    /// The processor's zones under `root` (normally `/sys/class/thermal`); every zone when none says it is the processor's.
    pub fn discover(root: &Path) -> Sensors {
        let mut zones: Vec<(PathBuf, String)> = std::fs::read_dir(root)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with("thermal_zone"))
            .map(|e| {
                let kind = std::fs::read_to_string(e.path().join("type")).unwrap_or_default();
                (e.path().join("temp"), kind.trim().to_lowercase())
            })
            .filter(|(p, _)| read(p).is_some())
            .collect();
        zones.sort();
        let cpu = |k: &str| ["cpu", "pkg", "soc", "core"].iter().any(|w| k.contains(w));
        if zones.iter().any(|(_, k)| cpu(k)) {
            zones.retain(|(_, k)| cpu(k));
        }
        Sensors {
            paths: zones.into_iter().map(|(p, _)| p).collect(),
        }
    }

    pub fn system() -> Sensors {
        Self::discover(Path::new("/sys/class/thermal"))
    }

    pub fn available(&self) -> bool {
        !self.paths.is_empty()
    }

    /// The hottest zone, °C.
    pub fn hottest(&self) -> Option<f64> {
        self.paths
            .iter()
            .filter_map(|p| read(p))
            .max_by(f64::total_cmp)
    }
}

fn read(p: &Path) -> Option<f64> {
    let milli: f64 = std::fs::read_to_string(p).ok()?.trim().parse().ok()?;
    // a zone that is switched off reports nonsense
    Some(milli / 1000.0).filter(|c| (-40.0..200.0).contains(c))
}

/// Gives up a quarter of the cores at every reading at or above the limit and takes one back at every reading clearly
/// below it.
#[derive(Clone, Debug)]
pub struct Governor {
    limit: f64,
    all: usize,
    now: usize,
}

impl Governor {
    /// Below the limit by this much, °C, before cores are taken back.
    const MARGIN: f64 = 5.0;

    pub fn new(limit: f64, cores: usize) -> Governor {
        let all = cores.max(1);
        Governor {
            limit,
            all,
            now: all,
        }
    }

    /// Cores to use after a reading.
    pub fn update(&mut self, celsius: f64) -> usize {
        if celsius >= self.limit {
            self.now = (self.now - self.now.div_ceil(4)).max(1);
        } else if celsius < self.limit - Self::MARGIN {
            self.now = (self.now + 1).min(self.all);
        }
        self.now
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_processor_zones_are_read_and_cores_follow_the_heat() {
        let t = tempfile::tempdir().unwrap();
        for (z, kind, temp) in [
            ("thermal_zone0", "acpitz", "95000"),
            ("thermal_zone1", "x86_pkg_temp", "61000"),
            ("thermal_zone2", "cpu-1", "-274000"),
            ("cooling_device0", "cpu", "1"),
        ] {
            let d = t.path().join(z);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("type"), kind).unwrap();
            std::fs::write(d.join("temp"), temp).unwrap();
        }
        let s = Sensors::discover(t.path());
        assert_eq!(s.hottest(), Some(61.0));
        assert!(!Sensors::discover(&t.path().join("none")).available());

        let mut g = Governor::new(80.0, 8);
        assert_eq!(g.update(70.0), 8);
        assert_eq!([g.update(80.0), g.update(85.0), g.update(85.0)], [6, 4, 3]);
        assert_eq!(g.update(78.0), 3, "close to the limit nothing changes");
        assert_eq!([g.update(74.0), g.update(60.0)], [4, 5]);
        for _ in 0..20 {
            g.update(99.0);
        }
        assert_eq!(g.update(99.0), 1);
    }
}
