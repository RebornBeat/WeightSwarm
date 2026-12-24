//! Measurement primitives shared by the runtime and the swarm (Roadmap 6.1): a lock-free latency
//! histogram and the operating system's view of this process.
//!
//! The histograms are lock-free (atomic bucket counters) so recording one on the decode path costs
//! a few relaxed increments. Quantiles are estimated from the buckets by linear interpolation
//! inside the bucket that holds the requested rank, which is the same estimate Prometheus makes
//! with `histogram_quantile`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Upper bounds in seconds; the last bucket is `+Inf`.
const BOUNDS: [f64; 18] = [
    0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0,
    120.0, 300.0,
];

pub struct Histogram {
    buckets: [AtomicU64; BOUNDS.len() + 1],
    sum_us: AtomicU64,
    count: AtomicU64,
}

impl Default for Histogram {
    fn default() -> Self {
        Histogram {
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            sum_us: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }
}

impl Histogram {
    pub fn observe(&self, d: Duration) {
        let s = d.as_secs_f64();
        let i = BOUNDS.iter().position(|b| s <= *b).unwrap_or(BOUNDS.len());
        self.buckets[i].fetch_add(1, Ordering::Relaxed);
        self.sum_us.fetch_add(
            d.as_micros().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    pub fn count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }

    pub fn mean(&self) -> Option<Duration> {
        let n = self.count();
        (n > 0).then(|| Duration::from_micros(self.sum_us.load(Ordering::Relaxed) / n))
    }

    /// The `q`-quantile (0..=1), or `None` before the first observation. Values above the last
    /// bound report that bound.
    pub fn quantile(&self, q: f64) -> Option<Duration> {
        let counts: Vec<u64> = self
            .buckets
            .iter()
            .map(|b| b.load(Ordering::Relaxed))
            .collect();
        let total: u64 = counts.iter().sum();
        if total == 0 {
            return None;
        }
        let rank = (q.clamp(0.0, 1.0) * total as f64).max(f64::MIN_POSITIVE);
        let mut seen = 0.0;
        for (i, c) in counts.iter().enumerate() {
            let next = seen + *c as f64;
            if *c > 0 && next >= rank {
                let upper = BOUNDS.get(i).copied().unwrap_or(BOUNDS[BOUNDS.len() - 1]);
                let lower = if i == 0 { 0.0 } else { BOUNDS[i - 1] };
                let frac = ((rank - seen) / *c as f64).clamp(0.0, 1.0);
                return Some(Duration::from_secs_f64(if i >= BOUNDS.len() {
                    upper
                } else {
                    lower + (upper - lower) * frac
                }));
            }
            seen = next;
        }
        None
    }

    /// Prometheus text exposition of a histogram.
    pub fn render(&self, name: &str, help: &str, out: &mut String) {
        out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} histogram\n"));
        let mut cum = 0u64;
        for (i, b) in BOUNDS.iter().enumerate() {
            cum += self.buckets[i].load(Ordering::Relaxed);
            out.push_str(&format!("{name}_bucket{{le=\"{b}\"}} {cum}\n"));
        }
        cum += self.buckets[BOUNDS.len()].load(Ordering::Relaxed);
        out.push_str(&format!("{name}_bucket{{le=\"+Inf\"}} {cum}\n"));
        out.push_str(&format!(
            "{name}_sum {}\n{name}_count {}\n",
            self.sum_us.load(Ordering::Relaxed) as f64 / 1e6,
            self.count.load(Ordering::Relaxed)
        ));
    }

    /// `{count, mean_ms, p50_ms, p95_ms, p99_ms}` for the JSON endpoint.
    pub fn summary(&self) -> serde_json::Value {
        let ms = |d: Option<Duration>| d.map(|d| d.as_secs_f64() * 1000.0);
        serde_json::json!({"count": self.count(), "mean_ms": ms(self.mean()), "p50_ms": ms(self.quantile(0.5)), "p95_ms": ms(self.quantile(0.95)), "p99_ms": ms(self.quantile(0.99))})
    }
}

/// Operating-system view of this process (Linux; `None` elsewhere).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcessStats {
    /// Faults served from memory (page cache, including first touch of mmapped weights).
    pub minor_faults: u64,
    /// Faults that had to read from storage.
    pub major_faults: u64,
    /// Resident set, bytes.
    pub resident_bytes: u64,
}

pub fn process_stats() -> Option<ProcessStats> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    // fields after the parenthesised command name: state(1) ppid(2) ... minflt(8) cminflt(9) majflt(10)
    let rest = stat
        .rsplit_once(')')?
        .1
        .split_whitespace()
        .collect::<Vec<_>>();
    let (minor_faults, major_faults) = (rest.get(7)?.parse().ok()?, rest.get(9)?.parse().ok()?);
    let pages: u64 = std::fs::read_to_string("/proc/self/statm")
        .ok()?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()?;
    Some(ProcessStats {
        minor_faults,
        major_faults,
        resident_bytes: pages * page_size(),
    })
}

fn page_size() -> u64 {
    4096
}

pub fn render_process(out: &mut String) {
    if let Some(p) = process_stats() {
        for (name, help, kind, v) in [
            (
                "weightswarm_process_minor_page_faults_total",
                "Page faults served without reading storage.",
                "counter",
                p.minor_faults,
            ),
            (
                "weightswarm_process_major_page_faults_total",
                "Page faults that read from storage (cold mmapped weights).",
                "counter",
                p.major_faults,
            ),
            (
                "weightswarm_process_resident_bytes",
                "Resident memory of the process.",
                "gauge",
                p.resident_bytes,
            ),
        ] {
            out.push_str(&format!(
                "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {v}\n"
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_come_from_the_bucket_holding_the_rank() {
        let h = Histogram::default();
        assert!(h.quantile(0.5).is_none() && h.mean().is_none());
        for _ in 0..90 {
            h.observe(Duration::from_millis(15)); // the 0.01–0.02 s bucket
        }
        for _ in 0..10 {
            h.observe(Duration::from_millis(800)); // the 0.5–1 s bucket
        }
        let (p50, p95, p99) = (
            h.quantile(0.5).unwrap().as_secs_f64(),
            h.quantile(0.95).unwrap().as_secs_f64(),
            h.quantile(0.99).unwrap().as_secs_f64(),
        );
        assert!((0.01..=0.02).contains(&p50), "p50 {p50}");
        assert!(
            (0.5..=1.0).contains(&p95) && p95 <= p99,
            "p95 {p95} p99 {p99}"
        );
        assert_eq!(h.count(), 100);
        let mean = h.mean().unwrap().as_secs_f64();
        assert!((mean - 0.0935).abs() < 1e-4, "mean {mean}");
        // a value past the last bound is counted and reports the last bound
        h.observe(Duration::from_secs(10_000));
        assert_eq!(h.count(), 101);
    }

    #[test]
    fn the_prometheus_text_is_cumulative_and_ends_with_inf_sum_and_count() {
        let h = Histogram::default();
        h.observe(Duration::from_millis(3));
        h.observe(Duration::from_millis(40));
        h.observe(Duration::from_secs(1000));
        let mut s = String::new();
        h.render("x_seconds", "help", &mut s);
        assert!(s.contains("# TYPE x_seconds histogram\n"));
        assert!(
            s.contains("x_seconds_bucket{le=\"0.005\"} 1\n")
                && s.contains("x_seconds_bucket{le=\"0.05\"} 2\n"),
            "{s}"
        );
        assert!(
            s.contains("x_seconds_bucket{le=\"+Inf\"} 3\n") && s.contains("x_seconds_count 3\n")
        );
        let counts: Vec<u64> = s
            .lines()
            .filter(|l| l.contains("_bucket"))
            .map(|l| l.rsplit(' ').next().unwrap().parse().unwrap())
            .collect();
        assert!(
            counts.windows(2).all(|w| w[0] <= w[1]),
            "buckets must be cumulative"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn process_statistics_see_a_real_allocation_and_a_real_page_fault() {
        let a = process_stats().expect("/proc is available on Linux");
        let mut v = vec![0u8; 64 << 20];
        for i in (0..v.len()).step_by(4096) {
            v[i] = 1; // touch every page
        }
        let b = process_stats().unwrap();
        // with transparent huge pages set to "always" one fault maps 2 MiB, so 64 MiB is ~32 faults instead of 16k
        let huge = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
            .is_ok_and(|t| t.contains("[always]"));
        let need = if huge { 16 } else { 1_000 }; // some kernels and sandboxes map several pages per fault
        assert!(
            b.minor_faults >= a.minor_faults + need,
            "touching 16k pages raised minor faults {} -> {}",
            a.minor_faults,
            b.minor_faults
        );
        assert!(
            b.resident_bytes >= a.resident_bytes + (48 << 20),
            "resident {} -> {}",
            a.resident_bytes,
            b.resident_bytes
        );
        assert!(v[4096] == 1);
    }
}
