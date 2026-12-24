//! The machine fingerprint every benchmark result carries (Review §58.7: "publish exact machine configuration,
//! GPU/CPU model, memory, SSD, OS, driver, runtime versions and commits").

use std::process::Command;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Fingerprint {
    pub cpu_model: String,
    pub logical_cpus: usize,
    /// Interesting instruction-set flags present (avx2, avx512*, amx, fma, f16c, neon...).
    pub cpu_flags: Vec<String>,
    pub ram_total_gib: f64,
    pub os: String,
    pub kernel: String,
    pub arch: String,
    pub virtualized: bool,
    pub cpu_governor: String,
    pub gpus: Vec<String>,
    pub gpu_driver: String,
    /// Sequential RAM read bandwidth measured by the weightswarm probe, GB/s.
    pub ram_bw_gbps: f64,
    pub disk_read_gbps: f64,
    pub weightswarm: String,
    pub tools: Vec<(String, String)>,
}

fn run(cmd: &str, args: &[&str]) -> Option<String> {
    let o = Command::new(cmd).args(args).output().ok()?;
    o.status
        .success()
        .then(|| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

pub fn parse_cpuinfo(text: &str) -> (String, usize, Vec<String>) {
    let mut model = String::new();
    let mut n = 0;
    let mut flags = Vec::new();
    for l in text.lines() {
        if let Some((k, v)) = l.split_once(':') {
            match k.trim() {
                "model name" | "Model" | "Hardware" if model.is_empty() => {
                    model = v.trim().to_string()
                }
                "processor" => n += 1,
                "flags" | "Features" if flags.is_empty() => {
                    let want = [
                        "avx",
                        "avx2",
                        "fma",
                        "f16c",
                        "avx512f",
                        "avx512bw",
                        "avx512vl",
                        "avx512_vnni",
                        "avx_vnni",
                        "amx_tile",
                        "amx_int8",
                        "amx_bf16",
                        "sse4_2",
                        "neon",
                        "asimd",
                        "asimddp",
                        "sve",
                        "i8mm",
                        "bf16",
                    ];
                    flags = v
                        .split_whitespace()
                        .filter(|f| want.contains(f))
                        .map(String::from)
                        .collect();
                }
                _ => {}
            }
        }
    }
    (model, n, flags)
}

pub fn parse_nvidia_smi(out: &str) -> Vec<String> {
    out.lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect()
}

pub fn collect(ws_bin: &str, extra_tools: &[(&str, &[&str])]) -> Fingerprint {
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let (cpu_model, logical, cpu_flags) = parse_cpuinfo(&cpuinfo);
    let mut f = Fingerprint {
        cpu_model,
        logical_cpus: logical
            .max(std::thread::available_parallelism().map_or(1, |n| n.get()))
            .min(4096),
        cpu_flags,
        arch: std::env::consts::ARCH.into(),
        ..Default::default()
    };
    f.virtualized = cpuinfo.contains("hypervisor");
    if f.cpu_model.is_empty() {
        f.cpu_model = run("sysctl", &["-n", "machdep.cpu.brand_string"]).unwrap_or_default();
    }
    f.os = std::fs::read_to_string("/etc/os-release")
        .ok()
        .and_then(|t| {
            t.lines().find_map(|l| {
                l.strip_prefix("PRETTY_NAME=")
                    .map(|v| v.trim_matches('"').to_string())
            })
        })
        .or_else(|| run("sw_vers", &["-productVersion"]).map(|v| format!("macOS {v}")))
        .unwrap_or_default();
    f.kernel = run("uname", &["-r"]).unwrap_or_default();
    f.cpu_governor =
        std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| "unknown".into());
    if let Some(m) = std::fs::read_to_string("/proc/meminfo").ok().and_then(|t| {
        t.lines()
            .find(|l| l.starts_with("MemTotal"))
            .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
    }) {
        f.ram_total_gib = m / 1024.0 / 1024.0;
    }
    if let Some(o) = run(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
    ) {
        let g = parse_nvidia_smi(&o);
        f.gpu_driver = g
            .first()
            .and_then(|l| l.rsplit(',').next())
            .unwrap_or("")
            .trim()
            .to_string();
        f.gpus = g;
    }
    if f.gpus.is_empty()
        && let Some(o) = run("rocm-smi", &["--showproductname"])
    {
        f.gpus = o
            .lines()
            .filter(|l| l.contains("Card") || l.contains("GPU"))
            .map(|l| l.trim().to_string())
            .collect();
    }
    if f.gpus.is_empty()
        && let Some(o) = run("system_profiler", &["SPDisplaysDataType"])
    {
        f.gpus = o
            .lines()
            .filter(|l| l.contains("Chipset Model"))
            .map(|l| l.trim().to_string())
            .collect();
    }
    let hp = ws_infer::hardware::probe();
    f.ram_bw_gbps = hp.ram_bw / 1e9;
    f.disk_read_gbps = hp.disk_read_bps / 1e9;
    f.weightswarm = run(ws_bin, &["--version"]).unwrap_or_else(|| "unknown".into());
    for (name, args) in extra_tools {
        if let Some(v) = run(name, args).and_then(|o| o.lines().next().map(String::from)) {
            f.tools.push((name.to_string(), v));
        }
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpuinfo_parsing_extracts_model_count_and_the_flags_that_matter() {
        let t = "processor\t: 0\nmodel name\t: Intel(R) Xeon(R) CPU @ 2.10GHz\nflags\t\t: fpu sse4_2 avx avx2 fma avx512f avx512_vnni hypervisor\n\nprocessor\t: 1\nmodel name\t: Intel(R) Xeon(R) CPU @ 2.10GHz\nflags\t\t: fpu avx\n";
        let (m, n, f) = parse_cpuinfo(t);
        assert_eq!((m.as_str(), n), ("Intel(R) Xeon(R) CPU @ 2.10GHz", 2));
        assert_eq!(
            f,
            ["sse4_2", "avx", "avx2", "fma", "avx512f", "avx512_vnni"]
        );
        // arm
        let (_, _, f) = parse_cpuinfo("processor : 0\nFeatures : fp asimd asimddp i8mm\n");
        assert_eq!(f, ["asimd", "asimddp", "i8mm"]);
    }

    #[test]
    fn nvidia_smi_lines_are_kept_verbatim_minus_blanks() {
        assert_eq!(
            parse_nvidia_smi("NVIDIA GeForce RTX 4090, 24564 MiB, 550.54\n\n"),
            ["NVIDIA GeForce RTX 4090, 24564 MiB, 550.54"]
        );
    }

    #[test]
    fn collect_on_this_machine_fills_the_basics() {
        let f = collect("/no/such/ws", &[("sh", &["-c", "echo toolver"])]);
        assert!(f.logical_cpus >= 1 && f.ram_total_gib > 0.1 && !f.arch.is_empty());
        assert_eq!(f.weightswarm, "unknown");
        assert_eq!(f.tools, [("sh".to_string(), "toolver".to_string())]);
    }
}
