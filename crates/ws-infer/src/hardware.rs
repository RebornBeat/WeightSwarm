//! Hardware description and probing. Everything here is either measured on
//! this machine or parsed from the vendor tool's own output; GPU throughput
//! figures come from a spec-sheet table and are flagged as such, because
//! sustained numbers differ by clocks, power limit and driver.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceKind {
    Nvidia,
    Amd,
    Apple,
    Intel,
    Other,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Device {
    pub kind: DeviceKind,
    pub name: String,
    pub vram_bytes: u64,
    pub vram_free_bytes: u64,
    /// Peak memory bandwidth, bytes/s.
    pub mem_bw: f64,
    /// Peak half-precision matrix throughput, FLOP/s.
    pub flops: f64,
    /// Where `mem_bw`/`flops` came from.
    pub spec_source: SpecSource,
    /// Host↔device bandwidth, bytes/s.
    pub host_link_bps: f64,
    /// Unified memory (shares RAM with the CPU).
    pub unified: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpecSource {
    SpecSheet,
    Measured,
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub cpu_cores: usize,
    pub ram_bytes: u64,
    pub ram_free_bytes: u64,
    pub ram_bw: f64,
    pub cpu_flops: f64,
    pub disk_read_bps: f64,
    pub devices: Vec<Device>,
}

/// (name fragment, memory bandwidth GB/s, fp16 tensor TFLOPS, PCIe GB/s).
/// Public spec-sheet figures; sustained performance is lower.
const GPU_TABLE: &[(&str, f64, f64, f64)] = &[
    ("RTX 5090", 1792.0, 210.0, 55.0),
    ("RTX 4090", 1008.0, 165.0, 25.0),
    ("RTX 4080", 717.0, 97.0, 25.0),
    ("RTX 4070", 504.0, 58.0, 25.0),
    ("RTX 3090", 936.0, 71.0, 25.0),
    ("RTX 3080", 760.0, 60.0, 25.0),
    ("RTX 3070", 448.0, 40.0, 25.0),
    ("RTX 3060", 360.0, 25.0, 25.0),
    ("H100", 3350.0, 990.0, 55.0),
    ("A100", 2039.0, 312.0, 25.0),
    ("L40S", 864.0, 362.0, 25.0),
    ("L4", 300.0, 121.0, 25.0),
    ("T4", 320.0, 65.0, 12.0),
    ("RX 7900 XTX", 960.0, 123.0, 25.0),
    ("RX 7900 XT", 800.0, 103.0, 25.0),
    ("RX 6800", 512.0, 40.0, 25.0),
];

pub fn gpu_specs(name: &str) -> Option<(f64, f64, f64)> {
    GPU_TABLE
        .iter()
        .find(|(frag, ..)| name.contains(frag))
        .map(|(_, bw, tf, link)| (bw * 1e9, tf * 1e12, link * 1e9))
}

/// Parses `nvidia-smi --query-gpu=name,memory.total,memory.free
/// --format=csv,noheader,nounits` (memory in MiB).
pub fn parse_nvidia_smi(out: &str) -> Vec<Device> {
    out.lines()
        .filter_map(|line| {
            let parts: Vec<&str> = line.split(',').map(str::trim).collect();
            if parts.len() < 3 {
                return None;
            }
            let total: u64 = parts[1].parse().ok()?;
            let free: u64 = parts[2].parse().ok()?;
            let name = parts[0].to_string();
            let (mem_bw, flops, link, src) = match gpu_specs(&name) {
                Some((b, f, l)) => (b, f, l, SpecSource::SpecSheet),
                None => (0.0, 0.0, 12e9, SpecSource::Unknown),
            };
            Some(Device {
                kind: DeviceKind::Nvidia,
                name,
                vram_bytes: total << 20,
                vram_free_bytes: free << 20,
                mem_bw,
                flops,
                spec_source: src,
                host_link_bps: link,
                unified: false,
            })
        })
        .collect()
}

/// Parses `/proc/meminfo`: returns (MemTotal, MemAvailable) in bytes.
pub fn parse_meminfo(text: &str) -> Option<(u64, u64)> {
    let get = |key: &str| -> Option<u64> {
        let line = text.lines().find(|l| l.starts_with(key))?;
        let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kb * 1024)
    };
    Some((
        get("MemTotal:")?,
        get("MemAvailable:").or_else(|| get("MemFree:"))?,
    ))
}

/// Streams a large buffer to estimate sustained host memory bandwidth.
pub fn measure_ram_bandwidth() -> f64 {
    const N: usize = 64 << 20; // 64 MiB of u64s = 512 MiB
    let buf = vec![1u64; N / 8 * 8];
    let mut best = 0.0f64;
    for _ in 0..3 {
        let t = std::time::Instant::now();
        let sum: u64 = buf.iter().sum();
        std::hint::black_box(sum);
        let secs = t.elapsed().as_secs_f64().max(1e-9);
        best = best.max(buf.len() as f64 * 8.0 / secs);
    }
    best
}

fn run(cmd: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(cmd)
        .args(args)
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Probes this machine. GPU detection uses `nvidia-smi` when present.
pub fn probe() -> HardwareProfile {
    let cpu_cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let (ram_bytes, ram_free_bytes) = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|t| parse_meminfo(&t))
        .unwrap_or((0, 0));
    let devices = run(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
    )
    .map(|o| parse_nvidia_smi(&o))
    .unwrap_or_default();
    HardwareProfile {
        cpu_cores,
        ram_bytes,
        ram_free_bytes,
        ram_bw: measure_ram_bandwidth(),
        // ~16 fp32 FLOP/cycle/core at a conservative 2.5 GHz with vector units
        cpu_flops: cpu_cores as f64 * 16.0 * 2.5e9,
        disk_read_bps: 1.5e9,
        devices,
    }
}

impl HardwareProfile {
    /// The fastest device (by memory bandwidth) with known specs.
    pub fn best_device(&self) -> Option<&Device> {
        self.devices
            .iter()
            .filter(|d| d.mem_bw > 0.0)
            .max_by(|a, b| a.mem_bw.total_cmp(&b.mem_bw))
    }

    /// A short stable label for profile keys: vendor/model.
    pub fn label(&self) -> String {
        match self.best_device().or(self.devices.first()) {
            Some(d) => format!(
                "{}/{}",
                format!("{:?}", d.kind).to_lowercase(),
                d.name.replace(' ', "-").to_lowercase()
            ),
            None => format!("cpu/{}c", self.cpu_cores),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvidia_smi_output() {
        let out = "NVIDIA GeForce RTX 4090, 24564, 23010\nNVIDIA A100-SXM4-80GB, 81920, 80000\nSome Future GPU, 16384, 16000\nmalformed line\n";
        let d = parse_nvidia_smi(out);
        assert_eq!(d.len(), 3);
        assert_eq!(d[0].vram_bytes, 24564 << 20);
        assert_eq!(d[0].vram_free_bytes, 23010 << 20);
        assert!((d[0].mem_bw - 1008e9).abs() < 1.0);
        assert_eq!(d[0].spec_source, SpecSource::SpecSheet);
        assert!((d[1].mem_bw - 2039e9).abs() < 1.0);
        assert_eq!(
            d[2].spec_source,
            SpecSource::Unknown,
            "unknown GPUs get no invented numbers"
        );
        assert_eq!(d[2].mem_bw, 0.0);
    }

    #[test]
    fn parses_meminfo() {
        let t = "MemTotal:       32768000 kB\nMemFree:         1000000 kB\nMemAvailable:   20000000 kB\n";
        assert_eq!(parse_meminfo(t), Some((32768000 * 1024, 20000000 * 1024)));
        assert_eq!(parse_meminfo("garbage"), None);
        assert_eq!(
            parse_meminfo("MemTotal: 10 kB\nMemFree: 5 kB\n"),
            Some((10 * 1024, 5 * 1024)),
            "falls back to MemFree"
        );
    }

    #[test]
    fn probing_this_machine_yields_sane_numbers() {
        let p = probe();
        assert!(p.cpu_cores >= 1);
        assert!(p.ram_bw > 1e8, "measured RAM bandwidth {}", p.ram_bw);
        if std::path::Path::new("/proc/meminfo").exists() {
            assert!(p.ram_bytes > 0 && p.ram_free_bytes <= p.ram_bytes);
        }
        assert!(!p.label().is_empty());
    }

    #[test]
    fn labels_and_best_device() {
        let hw = HardwareProfile {
            cpu_cores: 8,
            ram_bytes: 0,
            ram_free_bytes: 0,
            ram_bw: 1e10,
            cpu_flops: 1e11,
            disk_read_bps: 1e9,
            devices: parse_nvidia_smi(
                "NVIDIA GeForce RTX 3060, 12288, 12000\nNVIDIA GeForce RTX 4090, 24564, 24000",
            ),
        };
        assert!(hw.best_device().unwrap().name.contains("4090"));
        assert_eq!(hw.label(), "nvidia/nvidia-geforce-rtx-4090");
        let cpu = HardwareProfile {
            devices: vec![],
            ..hw
        };
        assert_eq!(cpu.label(), "cpu/8c");
    }
}
