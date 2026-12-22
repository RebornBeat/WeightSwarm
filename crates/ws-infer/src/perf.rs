//! A roofline performance model: decoding is limited by how fast weights
//! can be read, prefill by how fast the matrices can be multiplied, and an
//! oversubscribed model by the slowest link its weights must cross each
//! token. These are first-principles *predictions*; measured profiles
//! override them whenever they exist.

use serde::Serialize;

use crate::hardware::{Device, HardwareProfile};
use crate::model::{Backend, ModelSpec, Variant};

#[derive(Clone, Copy, Debug)]
pub struct Workload {
    pub prompt_tokens: u32,
    pub output_tokens: u32,
    pub concurrency: u32,
    /// Context length the KV cache must hold per sequence.
    pub context_len: u32,
}

impl Default for Workload {
    fn default() -> Self {
        Workload {
            prompt_tokens: 512,
            output_tokens: 256,
            concurrency: 1,
            context_len: 4096,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Placement {
    /// Everything on the accelerator.
    OnDevice,
    /// Part on the accelerator, the rest streamed from RAM/disk each token.
    Offload,
    /// Run on the CPU out of system RAM.
    CpuRam,
    /// Weights do not fit RAM either: streamed from storage.
    CpuDisk,
}

#[derive(Clone, Debug, Serialize)]
pub struct Prediction {
    pub placement: Placement,
    pub fits: bool,
    pub decode_tps: f64,
    pub aggregate_tps: f64,
    pub prefill_tps: f64,
    pub ttft_s: f64,
    pub device_bytes: u64,
    pub host_bytes: u64,
    pub resident_fraction: f64,
    pub streamed_bytes_per_token: f64,
    pub notes: Vec<String>,
}

const KV_BYTES_PER_ELEM: f64 = 2.0;
/// Launch/sync overhead per layer per token on an accelerator.
const LAYER_OVERHEAD_S: f64 = 15e-6;

pub struct Env<'a> {
    pub hw: &'a HardwareProfile,
    /// `None` runs on the CPU.
    pub device: Option<&'a Device>,
    /// VRAM usable for weights + KV (free memory minus a safety reserve).
    pub vram_budget: u64,
    /// Host RAM usable for offloaded weights.
    pub ram_budget: u64,
}

fn workspace(bytes: u64) -> u64 {
    (bytes as f64 * 0.06) as u64 + (256 << 20)
}

pub fn predict(
    model: &ModelSpec,
    v: &Variant,
    backend: Backend,
    env: &Env<'_>,
    w: &Workload,
    cold_load_s: f64,
) -> Prediction {
    let eff = backend.efficiency();
    let bpt = model.bytes_per_token(v);
    let kv_total = (w.context_len as f64
        * model.kv_bytes_per_token(KV_BYTES_PER_ELEM)
        * w.concurrency as f64) as u64;
    let ws = workspace(v.bytes);
    let flops_per_token = 2.0 * model.active_params() as f64;
    let mut notes = Vec::new();

    let (
        placement,
        device_bytes,
        host_bytes,
        resident_fraction,
        mem_bw,
        flops,
        link_bps,
        fits,
        streamed,
    ) = match env.device.filter(|d| d.mem_bw > 0.0 && d.flops > 0.0) {
        Some(d) => {
            let need = v.bytes + kv_total + ws;
            if need <= env.vram_budget {
                (
                    Placement::OnDevice,
                    need,
                    0,
                    1.0,
                    d.mem_bw,
                    d.flops,
                    d.host_link_bps,
                    true,
                    0.0,
                )
            } else {
                let room = env.vram_budget.saturating_sub(kv_total + ws);
                let r = (room as f64 / v.bytes as f64).clamp(0.0, 1.0);
                let host = v.bytes - (v.bytes as f64 * r) as u64;
                // routed experts follow skewed popularity: caching a share r
                // of them serves more than r of the traffic
                let hit = if model.moe.is_some() {
                    1.0 - (1.0 - r).powi(2)
                } else {
                    r
                };
                let streamed = bpt * (1.0 - hit);
                let (link, ok, label) = if host <= env.ram_budget {
                    (d.host_link_bps, true, "host RAM over the PCIe link")
                } else {
                    (env.hw.disk_read_bps.min(d.host_link_bps), true, "storage")
                };
                notes.push(format!(
                    "{:.0}% of the weights fit on the device; the rest stream from {label}",
                    r * 100.0
                ));
                (
                    Placement::Offload,
                    v.bytes - host + kv_total + ws,
                    host,
                    r,
                    d.mem_bw,
                    d.flops,
                    link,
                    ok && room > 0,
                    streamed,
                )
            }
        }
        None => {
            let need = v.bytes + kv_total + ws;
            if need <= env.ram_budget {
                (
                    Placement::CpuRam,
                    0,
                    need,
                    1.0,
                    env.hw.ram_bw,
                    env.hw.cpu_flops,
                    env.hw.ram_bw,
                    true,
                    0.0,
                )
            } else {
                let r = (env.ram_budget.saturating_sub(kv_total + ws)) as f64 / v.bytes as f64;
                let r = r.clamp(0.0, 1.0);
                let hit = if model.moe.is_some() {
                    1.0 - (1.0 - r).powi(2)
                } else {
                    r
                };
                notes.push(format!(
                    "only {:.0}% of the weights fit in RAM; the rest stream from storage",
                    r * 100.0
                ));
                (
                    Placement::CpuDisk,
                    0,
                    env.ram_budget,
                    r,
                    env.hw.ram_bw,
                    env.hw.cpu_flops,
                    env.hw.disk_read_bps,
                    true,
                    bpt * (1.0 - hit),
                )
            }
        }
    };

    let resident_bytes = bpt - streamed;
    let t_mem = resident_bytes / (mem_bw * eff).max(1.0);
    let t_stream = if streamed > 0.0 {
        streamed / link_bps.max(1.0)
    } else {
        0.0
    };
    let t_compute = flops_per_token / (flops * eff * 0.5).max(1.0);
    let overhead = if placement == Placement::OnDevice || placement == Placement::Offload {
        model.layers as f64 * LAYER_OVERHEAD_S
    } else {
        0.0
    };
    // streaming and local compute overlap only partially; take the safer sum
    let t_token = t_mem.max(t_compute) + t_stream + overhead;
    let decode_tps = if fits { 1.0 / t_token } else { 0.0 };

    // aggregate throughput: weights are read once per step for every
    // sequence, so batching amortises the memory traffic until compute binds
    let c = w.concurrency.max(1) as f64;
    let kv_read = w.context_len as f64 * model.kv_bytes_per_token(KV_BYTES_PER_ELEM)
        / (mem_bw * eff).max(1.0);
    let step = (t_mem + c * kv_read).max(t_compute * c) + t_stream + overhead;
    let aggregate_tps = if fits { c / step } else { 0.0 };

    let prefill_tps = if fits {
        flops * eff * 0.5 / flops_per_token
    } else {
        0.0
    };
    let ttft_s = if fits {
        w.prompt_tokens as f64 / prefill_tps.max(1e-9)
            + cold_load_s
            + t_stream * w.prompt_tokens.min(64) as f64 * 0.0
    } else {
        f64::INFINITY
    };

    if !fits {
        notes.push("does not fit in the available memory".into());
    }
    Prediction {
        placement,
        fits,
        decode_tps,
        aggregate_tps,
        prefill_tps,
        ttft_s,
        device_bytes,
        host_bytes,
        resident_fraction,
        streamed_bytes_per_token: streamed,
        notes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{parse_nvidia_smi, probe};
    use crate::model::{MoeSpec, Variant};
    use ws_quant::Format;

    fn model() -> ModelSpec {
        ModelSpec {
            name: "m".into(),
            params: 7_000_000_000,
            layers: 32,
            kv_heads: 8,
            head_dim: 128,
            moe: None,
            variants: vec![
                Variant {
                    name: "f16".into(),
                    format: Format::F16,
                    bytes: 14_000_000_000,
                    quality: 1.0,
                    backends: vec![Backend::LlamaCpp],
                },
                Variant {
                    name: "q4".into(),
                    format: Format::Q4_0,
                    bytes: 3_950_000_000,
                    quality: 0.95,
                    backends: vec![Backend::LlamaCpp],
                },
            ],
        }
    }

    fn hw(gpu: &str) -> HardwareProfile {
        HardwareProfile {
            cpu_cores: 16,
            ram_bytes: 64 << 30,
            ram_free_bytes: 48 << 30,
            ram_bw: 60e9,
            cpu_flops: 6e11,
            disk_read_bps: 3e9,
            devices: if gpu.is_empty() {
                vec![]
            } else {
                parse_nvidia_smi(gpu)
            },
        }
    }

    fn env<'a>(h: &'a HardwareProfile, vram: u64) -> Env<'a> {
        Env {
            hw: h,
            device: h.devices.first(),
            vram_budget: vram,
            ram_budget: h.ram_free_bytes,
        }
    }

    #[test]
    fn decode_is_memory_bound_so_speed_scales_with_bytes_read() {
        let h = hw("NVIDIA GeForce RTX 4090, 24564, 24000");
        let e = env(&h, 22 << 30);
        let w = Workload::default();
        let f16 = predict(
            &model(),
            &model().variants[0],
            Backend::LlamaCpp,
            &e,
            &w,
            0.0,
        );
        let q4 = predict(
            &model(),
            &model().variants[1],
            Backend::LlamaCpp,
            &e,
            &w,
            0.0,
        );
        assert_eq!(
            (f16.placement, q4.placement),
            (Placement::OnDevice, Placement::OnDevice)
        );
        let ratio = q4.decode_tps / f16.decode_tps;
        assert!(
            ratio > 2.5 && ratio < 3.7,
            "bytes ratio is 3.5×, got {ratio:.2}× (overhead tempers it)"
        );
        // 1008 GB/s × 0.65 / 14 GB ≈ 47 tok/s ceiling for f16
        assert!(
            f16.decode_tps > 25.0 && f16.decode_tps < 60.0,
            "{}",
            f16.decode_tps
        );
    }

    #[test]
    fn a_model_that_does_not_fit_streams_and_slows_dramatically() {
        let h = hw("NVIDIA GeForce RTX 3060, 12288, 12000");
        let e = env(&h, 10 << 30);
        let p = predict(
            &model(),
            &model().variants[0],
            Backend::LlamaCpp,
            &e,
            &Workload::default(),
            0.0,
        );
        assert_eq!(p.placement, Placement::Offload);
        assert!(p.resident_fraction < 0.8 && p.streamed_bytes_per_token > 1e9);
        let fits = predict(
            &model(),
            &model().variants[1],
            Backend::LlamaCpp,
            &e,
            &Workload::default(),
            0.0,
        );
        assert!(
            fits.decode_tps > p.decode_tps * 4.0,
            "{} vs {}",
            fits.decode_tps,
            p.decode_tps
        );
        assert!(p.notes.iter().any(|n| n.contains("stream")));
    }

    #[test]
    fn moe_offload_is_far_less_painful_than_dense_offload() {
        let h = hw("NVIDIA GeForce RTX 3060, 12288, 12000");
        let e = env(&h, 10 << 30);
        let dense = ModelSpec {
            params: 100_000_000_000,
            variants: vec![Variant {
                name: "q4".into(),
                format: Format::Q4_0,
                bytes: 56_000_000_000,
                quality: 0.95,
                backends: vec![Backend::LlamaCpp],
            }],
            ..model()
        };
        let moe = ModelSpec {
            moe: Some(MoeSpec {
                experts: 64,
                active_per_token: 4,
                expert_fraction: 0.95,
            }),
            ..dense.clone()
        };
        let d = predict(
            &dense,
            &dense.variants[0],
            Backend::LlamaCpp,
            &e,
            &Workload::default(),
            0.0,
        );
        let m = predict(
            &moe,
            &moe.variants[0],
            Backend::LlamaCpp,
            &e,
            &Workload::default(),
            0.0,
        );
        assert!(
            m.decode_tps > d.decode_tps * 5.0,
            "moe {} vs dense {}",
            m.decode_tps,
            d.decode_tps
        );
    }

    #[test]
    fn cpu_only_is_bounded_by_ram_bandwidth() {
        let h = hw("");
        let e = Env {
            hw: &h,
            device: None,
            vram_budget: 0,
            ram_budget: h.ram_free_bytes,
        };
        let p = predict(
            &model(),
            &model().variants[1],
            Backend::LlamaCpp,
            &e,
            &Workload::default(),
            0.0,
        );
        assert_eq!(p.placement, Placement::CpuRam);
        // 60 GB/s × 0.65 / 3.95 GB ≈ 9.9 tok/s
        assert!((p.decode_tps - 9.9).abs() < 2.0, "{}", p.decode_tps);
        let big = ModelSpec {
            params: 70_000_000_000,
            variants: vec![Variant {
                name: "f16".into(),
                format: Format::F16,
                bytes: 140_000_000_000,
                quality: 1.0,
                backends: vec![],
            }],
            ..model()
        };
        let q = predict(
            &big,
            &big.variants[0],
            Backend::LlamaCpp,
            &e,
            &Workload::default(),
            0.0,
        );
        assert_eq!(q.placement, Placement::CpuDisk);
        assert!(q.decode_tps < 1.0, "{}", q.decode_tps);
    }

    #[test]
    fn batching_amortises_weight_reads_until_kv_and_compute_bind() {
        let h = hw("NVIDIA GeForce RTX 4090, 24564, 24000");
        let e = env(&h, 22 << 30);
        let at = |c| {
            predict(
                &model(),
                &model().variants[1],
                Backend::Vllm,
                &e,
                &Workload {
                    concurrency: c,
                    context_len: 1024,
                    ..Default::default()
                },
                0.0,
            )
        };
        let (a1, a8, a64) = (at(1), at(8), at(64));
        assert!(
            a8.aggregate_tps > a1.aggregate_tps * 4.0,
            "{} vs {}",
            a8.aggregate_tps,
            a1.aggregate_tps
        );
        assert!(a64.aggregate_tps > a8.aggregate_tps, "still improving");
        assert!(
            a64.aggregate_tps < a1.aggregate_tps * 64.0,
            "but sub-linear: KV traffic and compute bind"
        );
        assert!(
            (a1.decode_tps - a8.decode_tps).abs() < 1e-9,
            "single-stream speed is a per-sequence figure"
        );
    }

    #[test]
    fn prefill_is_compute_bound_and_cold_loads_add_to_ttft() {
        let h = hw("NVIDIA GeForce RTX 4090, 24564, 24000");
        let e = env(&h, 22 << 30);
        let w = Workload {
            prompt_tokens: 2048,
            ..Default::default()
        };
        let warm = predict(
            &model(),
            &model().variants[1],
            Backend::LlamaCpp,
            &e,
            &w,
            0.0,
        );
        let cold = predict(
            &model(),
            &model().variants[1],
            Backend::LlamaCpp,
            &e,
            &w,
            12.0,
        );
        assert!((cold.ttft_s - warm.ttft_s - 12.0).abs() < 1e-9);
        assert!(
            warm.prefill_tps > warm.decode_tps * 20.0,
            "prefill is far faster per token than decode"
        );
        let _ = probe; // the probe is exercised in the hardware tests
    }

    #[test]
    fn impossible_configurations_are_marked_unfit() {
        let h = hw("NVIDIA GeForce RTX 3060, 12288, 12000");
        let e = env(&h, 300 << 20); // nothing left after reserves
        let p = predict(
            &model(),
            &model().variants[0],
            Backend::LlamaCpp,
            &e,
            &Workload {
                concurrency: 64,
                context_len: 32768,
                ..Default::default()
            },
            0.0,
        );
        assert!(!p.fits);
        assert_eq!(p.decode_tps, 0.0);
        assert!(p.ttft_s.is_infinite());
    }
}
