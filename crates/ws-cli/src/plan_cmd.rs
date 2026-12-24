//! `probe` and `plan`: describe this machine and choose how to run a model.

use std::path::Path;

use ws_core::{Error, Result};
pub use ws_foundry::spec::{Overrides, installed_backends, spec_from_store};
use ws_infer::model::{Backend, ModelSpec};
use ws_infer::{HardwareProfile, PlanRequest, Profile, plan};
use ws_store::ObjectStore;

/// Where a store keeps the measurements `plan` prefers over its predictions.
pub fn profiles_path(home: &Path) -> std::path::PathBuf {
    home.join("profiles.jsonl")
}

/// Where a node that shares measurements keeps what the population reported.
pub fn priors_path(home: &Path) -> std::path::PathBuf {
    home.join("priors.jsonl")
}

/// The planner's lookup keys for every stored model on this machine, one per backend.
pub fn profile_keys(
    store: &ObjectStore,
    hw: &HardwareProfile,
) -> Result<Vec<ws_telemetry::ProfileKey>> {
    let mut out = Vec::new();
    for (root, _) in store.list_manifests()? {
        // models whose metadata is incomplete cannot be planned for anyway
        let Ok(spec) = spec_from_store(store, &root, Overrides::default(), &[]) else {
            continue;
        };
        for v in &spec.variants {
            for b in &v.backends {
                out.push(ws_telemetry::ProfileKey {
                    family: spec.name.clone(),
                    model_core: v.name.clone(),
                    target: "decode".into(),
                    capsule: String::new(),
                    hardware: hw.label(),
                    runtime: b.name().into(),
                    workload: String::new(),
                });
            }
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}

/// Adds the decode speeds of a `matrix` run to `into`, under the keys the planner looks up. Each engine is represented by
/// its plain arm (other engines standalone, WeightSwarm with its defaults). Returns how many were added.
pub fn record_matrix(
    res: &ws_bench::matrix::Results,
    spec: &ModelSpec,
    hw: &HardwareProfile,
    into: &mut ws_telemetry::ProfileStore,
) -> Result<usize> {
    let Some(variant) = spec.variants.first() else {
        return Ok(0);
    };
    let runtimes = [
        ("weightswarm/default", Backend::Generic),
        ("llama.cpp/standalone", Backend::LlamaCpp),
        ("vllm/standalone", Backend::Vllm),
        ("sglang/standalone", Backend::Sglang),
    ];
    let mut n = 0;
    for s in res
        .samples
        .iter()
        .filter(|s| s.ok && s.workload == "decode")
    {
        let Some((_, b)) = runtimes.iter().find(|(a, _)| *a == s.arm) else {
            continue;
        };
        into.record(
            ws_telemetry::ProfileKey {
                family: spec.name.clone(),
                model_core: variant.name.clone(),
                target: "decode".into(),
                capsule: String::new(),
                hardware: hw.label(),
                runtime: b.name().into(),
                workload: String::new(),
            },
            ws_telemetry::Measurement {
                decode_tps: s.metrics.get("decode_tps").copied(),
                ttft_ms: s.metrics.get("ttft_s").map(|x| x * 1e3),
                ..Default::default()
            },
        )?;
        n += 1;
    }
    Ok(n)
}

/// How the GPUs are linked, when `nvidia-smi` can say.
pub fn gpu_topology() -> Option<ws_infer::topology::GpuTopology> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["topo", "-m"])
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    ws_infer::topology::parse_topo_matrix(&String::from_utf8_lossy(&out.stdout))
}

/// Splits a model's layers over the machine's GPUs, nearest-linked first: which device holds which layers.
pub fn split(
    bytes: u64,
    layers: u32,
    kv_bytes: u64,
    hw: &HardwareProfile,
    topo: Option<&ws_infer::topology::GpuTopology>,
) -> Option<String> {
    use ws_infer::multigpu::{GpuSlot, LayerCost, partition};
    let order = topo
        .and_then(|t| t.best_group(hw.devices.len().min(t.gpus)))
        .filter(|g| g.len() == hw.devices.len())
        .unwrap_or_else(|| (0..hw.devices.len()).collect());
    if order.len() < 2 || layers == 0 {
        return None;
    }
    let slowest = hw
        .devices
        .iter()
        .map(|d| d.mem_bw)
        .fold(f64::INFINITY, f64::min);
    let slots: Vec<GpuSlot> = order
        .iter()
        .map(|i| &hw.devices[*i])
        .map(|d| GpuSlot {
            name: d.name.clone(),
            mem_bytes: d.vram_free_bytes,
            speed: d.mem_bw / slowest,
        })
        .collect();
    let n = u64::from(layers);
    let layer = LayerCost {
        weight_bytes: bytes / n,
        kv_bytes: kv_bytes / n,
        // decoding reads every weight once per token
        time_s: (bytes / n) as f64 / slowest,
    };
    let reserve = 512 << 20;
    // activations of one token are a few KiB: the hop costs its latency, not bandwidth
    Some(
        match partition(&vec![layer; layers as usize], &slots, 20e-6, reserve) {
            Err(e) => format!("split over {} GPUs: {e}", slots.len()),
            Ok(p) => {
                let parts: Vec<String> = p
                    .stages
                    .iter()
                    .map(|s| {
                        format!(
                            "gpu{} ({}) layers {}-{} {:.1} GiB",
                            order[s.device],
                            slots[s.device].name,
                            s.layers.start,
                            s.layers.end - 1,
                            s.bytes as f64 / (1u64 << 30) as f64
                        )
                    })
                    .collect();
                format!("split       {}", parts.join("; "))
            }
        },
    )
}

pub fn load_hardware(path: Option<&Path>) -> Result<HardwareProfile> {
    match path {
        Some(p) => Ok(serde_json::from_slice(&std::fs::read(p)?)?),
        None => Ok(ws_infer::hardware::probe()),
    }
}

pub struct Options {
    pub profile: Profile,
    pub prompt_tokens: u32,
    pub output_tokens: u32,
    pub concurrency: u32,
    pub context: u32,
    pub quality_floor: Option<f64>,
    pub backends: Vec<Backend>,
    /// This machine's own measurements; they override predictions.
    pub measured: ws_telemetry::ProfileStore,
    /// Medians reported by other machines, fetched by `node --share-measurements`.
    pub priors: ws_telemetry::ProfileStore,
}

pub fn run(spec: &ModelSpec, hw: &HardwareProfile, o: &Options, json: bool) -> Result<String> {
    let req = PlanRequest {
        model: spec,
        hw,
        workload: ws_infer::perf::Workload {
            prompt_tokens: o.prompt_tokens,
            output_tokens: o.output_tokens,
            concurrency: o.concurrency,
            context_len: o.context,
        },
        profile: o.profile,
        quality_floor: o.quality_floor,
        backends: &o.backends,
        methods: &[],
        bytes_to_fetch: &[],
        fetch_bps: 50e6,
        vram_reserve: 1 << 30,
        measured: Some(&o.measured),
        priors: Some(&o.priors),
        require_exact_speculation: true,
    };
    let p = plan(&req);
    if json {
        return Ok(serde_json::to_string_pretty(&p)?);
    }
    let mut out = String::new();
    out.push_str(&format!(
        "model       {} ({:.1}B params{})\n",
        spec.name,
        spec.params as f64 / 1e9,
        spec.moe.map_or(String::new(), |m| format!(
            ", MoE {}/{} experts",
            m.active_per_token, m.experts
        ))
    ));
    out.push_str(&format!(
        "hardware    {} · {} cores · {:.0} GiB RAM free\n",
        hw.label(),
        hw.cpu_cores,
        hw.ram_free_bytes as f64 / (1u64 << 30) as f64
    ));
    for r in &p.reasons {
        out.push_str(&format!("→ {r}\n"));
    }
    if let Some(c) = &p.chosen {
        let v = spec.variants.iter().find(|v| v.name == c.variant);
        let kv = (spec.kv_bytes_per_token(2.0) * f64::from(o.context)) as u64;
        if let Some(line) =
            v.and_then(|v| split(v.bytes, spec.layers, kv, hw, gpu_topology().as_ref()))
        {
            out.push_str(&line);
            out.push('\n');
        }
    }
    for (i, c) in p.alternatives.iter().take(3).enumerate() {
        out.push_str(&format!(
            "  alt {}: {} via {} — {:.1} tok/s, quality {:.3}, {:.1} GiB, {:?}\n",
            i + 1,
            c.variant,
            c.backend,
            c.decode_tps,
            c.quality,
            c.memory_bytes as f64 / (1u64 << 30) as f64,
            c.placement
        ));
    }
    for (n, why) in &p.rejected {
        out.push_str(&format!("  ✗ {n}: {why}\n"));
    }
    if p.chosen.is_none() {
        return Err(Error::Store(out));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_foundry::spec::estimated_quality;
    use ws_infer::model::Variant;
    use ws_quant::Format;

    #[test]
    fn quality_estimate_is_monotone_and_anchored() {
        assert!((estimated_quality(4.5) - 0.95).abs() < 1e-9);
        assert!((estimated_quality(8.5) - 0.995).abs() < 1e-9);
        assert_eq!(estimated_quality(16.0), 1.0);
        assert_eq!(estimated_quality(32.0), 1.0);
        assert_eq!(estimated_quality(1.0), 0.70);
        let mut prev = 0.0;
        for i in 0..200 {
            let q = estimated_quality(2.0 + i as f64 * 0.08);
            assert!(q >= prev);
            prev = q;
        }
    }

    #[test]
    fn a_split_covers_every_layer_once_and_says_when_it_cannot_fit() {
        let gpu = |name: &str, gib: u64, bw: f64| ws_infer::Device {
            name: name.into(),
            kind: ws_infer::DeviceKind::Nvidia,
            vram_bytes: gib << 30,
            vram_free_bytes: gib << 30,
            mem_bw: bw,
            flops: 1e13,
            host_link_bps: 16e9,
            unified: false,
            spec_source: ws_infer::hardware::SpecSource::Unknown,
        };
        let mut hw = ws_infer::HardwareProfile {
            cpu_cores: 8,
            ram_bytes: 1 << 36,
            ram_free_bytes: 1 << 35,
            ram_bw: 5e10,
            cpu_flops: 1e11,
            disk_read_bps: 1e9,
            devices: vec![gpu("fast", 24, 1e12), gpu("slow", 24, 5e11)],
        };
        let s = split(30 << 30, 40, 2 << 30, &hw, None).unwrap();
        assert!(
            s.contains("fast") && s.contains("slow") && s.contains("layers 0-"),
            "{s}"
        );
        assert!(s.contains("-39 "), "the last layer is placed: {s}");
        assert!(
            split(80 << 30, 40, 0, &hw, None)
                .unwrap()
                .contains("does not fit")
        );
        hw.devices.pop();
        assert_eq!(
            split(30 << 30, 40, 0, &hw, None),
            None,
            "one GPU needs no split"
        );
    }

    #[test]
    fn a_matrix_run_changes_what_the_planner_believes() {
        use ws_bench::matrix::{Results, Sample};
        let hw = ws_infer::HardwareProfile {
            cpu_cores: 2,
            ram_bytes: 8 << 30,
            ram_free_bytes: 6 << 30,
            ram_bw: 1e10,
            cpu_flops: 1e11,
            disk_read_bps: 1e9,
            devices: vec![],
        };
        let spec = ModelSpec {
            name: "m".into(),
            params: 270_000_000,
            layers: 18,
            kv_heads: 1,
            head_dim: 256,
            moe: None,
            variants: vec![Variant {
                name: "m@bench".into(),
                format: Format::Q8_0,
                bytes: 290_000_000,
                quality: 0.99,
                backends: vec![Backend::LlamaCpp, Backend::Generic],
            }],
        };
        let sample = |arm: &str, tps: f64| Sample {
            arm: arm.into(),
            workload: "decode".into(),
            ok: true,
            metrics: [("decode_tps".to_string(), tps)].into(),
            ..Default::default()
        };
        let plan_with = |store: ws_telemetry::ProfileStore| {
            let o = Options {
                profile: Profile::parse("balanced").unwrap(),
                prompt_tokens: 64,
                output_tokens: 64,
                concurrency: 1,
                context: 1024,
                quality_floor: None,
                backends: vec![Backend::LlamaCpp, Backend::Generic],
                measured: store,
                priors: ws_telemetry::ProfileStore::in_memory(),
            };
            let v: serde_json::Value =
                serde_json::from_str(&run(&spec, &hw, &o, true).unwrap()).unwrap();
            v["chosen"]["backend"].as_str().unwrap().to_string()
        };
        let mut res = Results::default();
        for _ in 0..40 {
            res.samples.push(sample("weightswarm/default", 500.0));
            res.samples.push(sample("llama.cpp/standalone", 5.0));
            res.samples.push(sample("weightswarm/abl-kv-q8", 9000.0));
        }
        let mut store = ws_telemetry::ProfileStore::in_memory();
        assert_eq!(record_matrix(&res, &spec, &hw, &mut store).unwrap(), 80);
        assert_eq!(
            plan_with(ws_telemetry::ProfileStore::in_memory()),
            "llama.cpp"
        );
        assert_eq!(
            plan_with(store),
            "generic",
            "measurements must beat the prediction"
        );
    }
}
