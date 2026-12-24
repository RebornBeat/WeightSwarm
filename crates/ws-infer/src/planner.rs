//! The planner: enumerate (variant × backend × speculative method), drop
//! what cannot work and say why, predict the rest, correct predictions with
//! measurements, and pick by the stated objective.

use serde::Serialize;
use ws_spec::portfolio::{self, Method};
use ws_telemetry::aggregate::blend;
use ws_telemetry::{ProfileKey, ProfileStore};

use crate::hardware::HardwareProfile;
use crate::model::{Backend, ModelSpec};
use crate::perf::{Env, Placement, Prediction, Workload, predict};
use crate::profiles::Profile;

pub struct PlanRequest<'a> {
    pub model: &'a ModelSpec,
    pub hw: &'a HardwareProfile,
    pub workload: Workload,
    pub profile: Profile,
    /// Override the profile's default quality floor.
    pub quality_floor: Option<f64>,
    /// Backends installed on this machine.
    pub backends: &'a [Backend],
    /// Speculative methods whose drafts are available.
    pub methods: &'a [Method],
    /// Bytes of each variant still to be fetched (for cold-start TTFT).
    pub bytes_to_fetch: &'a [(String, u64)],
    /// Download goodput, bytes/s (for the cold-start estimate).
    pub fetch_bps: f64,
    /// VRAM held back for the OS/compositor/other processes.
    pub vram_reserve: u64,
    /// Measured results, when available.
    pub measured: Option<&'a ProfileStore>,
    /// What other machines of the same kind measured. A starting point only: any local measurement of the same
    /// configuration replaces it.
    pub priors: Option<&'a ProfileStore>,
    /// Prefer exactness-preserving speculation only.
    pub require_exact_speculation: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Source {
    Predicted,
    /// Taken from other machines' measurements.
    Population,
    /// Blended with this many local measurements.
    Measured(usize),
}

#[derive(Clone, Debug, Serialize)]
pub struct Candidate {
    pub variant: String,
    pub backend: String,
    pub speculation: Option<String>,
    pub gamma: usize,
    pub placement: Placement,
    pub decode_tps: f64,
    pub aggregate_tps: f64,
    pub ttft_s: f64,
    pub quality: f64,
    pub memory_bytes: u64,
    pub score: f64,
    pub source: Source,
    pub notes: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Plan {
    pub chosen: Option<Candidate>,
    /// Every other viable candidate, best first.
    pub alternatives: Vec<Candidate>,
    /// Everything considered and why it was dropped.
    pub rejected: Vec<(String, String)>,
    /// Human-readable justification of the choice.
    pub reasons: Vec<String>,
}

/// Speed-like metrics are scored by their ratio to the best candidate, so a
/// configuration twice as slow scores half — never "zero because it is the
/// worst of a close field".
fn ratio_to_best(values: &[f64], higher_is_better: bool) -> Vec<f64> {
    let best = if higher_is_better {
        values.iter().cloned().fold(f64::MIN, f64::max)
    } else {
        values.iter().cloned().fold(f64::MAX, f64::min)
    };
    values
        .iter()
        .map(|v| {
            if !v.is_finite() || *v <= 0.0 || best <= 0.0 {
                0.0
            } else if higher_is_better {
                v / best
            } else {
                best / v
            }
        })
        .collect()
}

pub fn plan(req: &PlanRequest<'_>) -> Plan {
    let hw = req.hw;
    let device = hw.best_device();
    let vram_budget = device.map_or(0, |d| d.vram_free_bytes.saturating_sub(req.vram_reserve));
    let env = Env {
        hw,
        device,
        vram_budget,
        ram_budget: hw.ram_free_bytes,
    };
    let floor = req
        .quality_floor
        .unwrap_or_else(|| req.profile.default_quality_floor());
    let mut rejected: Vec<(String, String)> = Vec::new();
    let mut cands: Vec<Candidate> = Vec::new();

    for v in &req.model.variants {
        if v.quality < floor {
            rejected.push((
                v.name.clone(),
                format!(
                    "quality {:.3} is below the {:.3} floor for the {:?} profile",
                    v.quality, floor, req.profile
                ),
            ));
            continue;
        }
        let usable: Vec<Backend> = v
            .backends
            .iter()
            .copied()
            .filter(|b| req.backends.contains(b))
            .collect();
        if usable.is_empty() {
            rejected.push((
                v.name.clone(),
                "no installed backend can run this variant".into(),
            ));
            continue;
        }
        let cold_bytes = req
            .bytes_to_fetch
            .iter()
            .find(|(n, _)| *n == v.name)
            .map_or(0, |(_, b)| *b);
        let cold_s = if cold_bytes > 0 {
            cold_bytes as f64 / req.fetch_bps.max(1.0)
        } else {
            0.0
        };
        for backend in usable {
            let pred: Prediction = predict(req.model, v, backend, &env, &req.workload, cold_s);
            if !pred.fits {
                rejected.push((
                    format!("{}/{}", v.name, backend.name()),
                    pred.notes
                        .last()
                        .cloned()
                        .unwrap_or_else(|| "does not fit".into()),
                ));
                continue;
            }
            // measured profiles override predictions
            let mut decode = pred.decode_tps;
            let mut source = Source::Predicted;
            if req.measured.is_some() || req.priors.is_some() {
                let key = ProfileKey {
                    family: req.model.name.clone(),
                    model_core: v.name.clone(),
                    target: "decode".into(),
                    capsule: String::new(),
                    hardware: hw.label(),
                    runtime: backend.name().into(),
                    workload: String::new(),
                };
                let local = req
                    .measured
                    .and_then(|m| m.best_available(&key, "decode_tps", 3));
                let cohort = req
                    .priors
                    .and_then(|p| p.best_available(&key, "decode_tps", 1));
                if let Some((_, s)) = local {
                    let start = cohort.map_or(pred.decode_tps, |(_, c)| c.mean);
                    decode = blend(start, s.mean, s.n, 3.0);
                    source = Source::Measured(s.n);
                } else if let Some((_, c)) = cohort {
                    decode = c.mean;
                    source = Source::Population;
                }
            }
            // speculation only helps a resident, memory-bound decode
            let (mut spec, mut gamma, mut uplift) = (None, 0usize, 1.0);
            if pred.placement == Placement::OnDevice || pred.placement == Placement::CpuRam {
                let t = portfolio::Target {
                    step_s: 1.0 / decode.max(1e-9),
                    verify_slope: 0.05,
                };
                let spare = env
                    .device
                    .map_or(env.ram_budget, |_| env.vram_budget)
                    .saturating_sub(pred.device_bytes + pred.host_bytes);
                let c = portfolio::select(
                    req.methods,
                    &t,
                    spare,
                    8,
                    1.15,
                    req.require_exact_speculation,
                );
                if let Some(m) = c.method {
                    spec = Some(m);
                    gamma = c.gamma;
                    uplift = c.speedup;
                }
            }
            let decode_final = decode * uplift;
            let mut notes = pred.notes.clone();
            if spec.is_some() {
                notes.push(format!("speculative decoding adds ×{uplift:.2}"));
            }
            cands.push(Candidate {
                variant: v.name.clone(),
                backend: backend.name().into(),
                speculation: spec,
                gamma,
                placement: pred.placement,
                decode_tps: decode_final,
                aggregate_tps: pred.aggregate_tps * (decode / pred.decode_tps.max(1e-9)),
                ttft_s: pred.ttft_s,
                quality: v.quality,
                memory_bytes: pred.device_bytes + pred.host_bytes,
                score: 0.0,
                source,
                notes,
            });
        }
    }

    // Streaming a model is a last resort: unless the user asked for the
    // memory-constrained profile, never prefer it over a fully resident option.
    if req.profile != Profile::MemoryConstrained
        && cands
            .iter()
            .any(|c| matches!(c.placement, Placement::OnDevice | Placement::CpuRam))
    {
        cands.retain(|c| {
            let resident = matches!(c.placement, Placement::OnDevice | Placement::CpuRam);
            if !resident {
                rejected.push((
                    format!("{}/{}", c.variant, c.backend),
                    "needs streaming, and a fully resident option exists".into(),
                ));
            }
            resident
        });
    }

    if cands.is_empty() {
        return Plan {
            chosen: None,
            alternatives: vec![],
            reasons: vec![format!(
                "no runnable configuration for '{}' on this hardware under the {:?} profile",
                req.model.name, req.profile
            )],
            rejected,
        };
    }

    let w = req.profile.weights();
    let col = |f: fn(&Candidate) -> f64, hi: bool| {
        ratio_to_best(&cands.iter().map(f).collect::<Vec<_>>(), hi)
    };
    let (ttft, dec, thr, mem) = (
        col(|c| c.ttft_s, false),
        col(|c| c.decode_tps, true),
        col(|c| c.aggregate_tps, true),
        col(|c| c.memory_bytes as f64, false),
    );
    for (i, c) in cands.iter_mut().enumerate() {
        // quality on an absolute scale: how far above the floor, out of how far it could be
        let q = if floor >= 1.0 {
            1.0
        } else {
            ((c.quality - floor) / (1.0 - floor)).clamp(0.0, 1.0)
        };
        c.score = w.ttft * ttft[i]
            + w.decode * dec[i]
            + w.throughput * thr[i]
            + w.quality * q
            + w.memory * mem[i];
    }
    cands.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then(b.quality.total_cmp(&a.quality))
            .then(a.memory_bytes.cmp(&b.memory_bytes))
            .then(a.variant.cmp(&b.variant))
    });

    let best = cands[0].clone();
    let mut reasons = vec![format!(
        "{:?} profile: {} on {} via {} ({:.1} tok/s decode, {:.2} s TTFT, quality {:.3}, {:.1} GiB)",
        req.profile,
        best.variant,
        hw.label(),
        best.backend,
        best.decode_tps,
        best.ttft_s,
        best.quality,
        best.memory_bytes as f64 / (1u64 << 30) as f64
    )];
    if let Some(m) = &best.speculation {
        reasons.push(format!("speculation: {m} with draft length {}", best.gamma));
    } else if !req.methods.is_empty() {
        reasons.push("speculation declined: it does not beat plain decoding here (or the model is not resident)".into());
    }
    match best.source {
        Source::Predicted => {
            reasons.push("speed is a roofline prediction; no local measurements yet".into())
        }
        Source::Population => reasons.push(
            "speed is the median other machines of this kind reported; measure here to replace it"
                .into(),
        ),
        Source::Measured(n) => {
            reasons.push(format!("speed is corrected by {n} local measurement(s)"))
        }
    }
    if let Some(second) = cands.get(1) {
        reasons.push(format!(
            "next best: {} via {} (score {:.3} vs {:.3})",
            second.variant, second.backend, second.score, best.score
        ));
    }
    Plan {
        chosen: Some(best),
        alternatives: cands.into_iter().skip(1).collect(),
        rejected,
        reasons,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::parse_nvidia_smi;
    use crate::model::{MoeSpec, Variant};
    use ws_quant::Format;
    use ws_telemetry::Measurement;

    fn model() -> ModelSpec {
        let v = |n: &str, f: Format, gb: f64, q: f64| Variant {
            name: n.into(),
            format: f,
            bytes: (gb * 1e9) as u64,
            quality: q,
            backends: vec![Backend::LlamaCpp, Backend::Vllm],
        };
        ModelSpec {
            name: "m7b".into(),
            params: 7_000_000_000,
            layers: 32,
            kv_heads: 8,
            head_dim: 128,
            moe: None,
            variants: vec![
                v("f16", Format::F16, 14.0, 1.0),
                v("q8_0", Format::Q8_0, 7.4, 0.995),
                v("q5_0", Format::Q5_0, 4.9, 0.98),
                v("q4_0", Format::Q4_0, 3.95, 0.95),
            ],
        }
    }

    fn hw(gpu: &str, ram_gb: u64) -> HardwareProfile {
        HardwareProfile {
            cpu_cores: 16,
            ram_bytes: ram_gb << 30,
            ram_free_bytes: ram_gb << 30,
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

    fn req<'a>(m: &'a ModelSpec, h: &'a HardwareProfile, p: Profile) -> PlanRequest<'a> {
        PlanRequest {
            model: m,
            hw: h,
            workload: Workload::default(),
            profile: p,
            quality_floor: None,
            backends: &[Backend::LlamaCpp, Backend::Vllm],
            methods: &[],
            bytes_to_fetch: &[],
            fetch_bps: 50e6,
            vram_reserve: 1 << 30,
            measured: None,
            priors: None,
            require_exact_speculation: true,
        }
    }

    #[test]
    fn profiles_pick_different_variants_on_the_same_machine() {
        let (m, h) = (model(), hw("NVIDIA GeForce RTX 4090, 24564, 24000", 64));
        let speed = plan(&req(&m, &h, Profile::MaxSpeed));
        let quality = plan(&req(&m, &h, Profile::QualityFirst));
        assert_eq!(
            speed.chosen.as_ref().unwrap().variant,
            "q4_0",
            "speed wants the fewest bytes above the floor"
        );
        assert_eq!(
            quality.chosen.as_ref().unwrap().variant,
            "f16",
            "quality wants full precision, which fits in 24 GB"
        );
        assert!(speed.chosen.unwrap().decode_tps > quality.chosen.unwrap().decode_tps * 2.0);
    }

    #[test]
    fn small_gpus_force_smaller_variants_and_say_why() {
        let (m, h) = (model(), hw("NVIDIA GeForce RTX 3060, 12288, 12000", 32));
        let p = plan(&req(&m, &h, Profile::QualityFirst));
        let c = p.chosen.as_ref().unwrap();
        assert_eq!(
            c.variant, "q8_0",
            "f16 (14 GB) cannot be resident on 12 GB; q8 meets the 0.99 floor and is"
        );
        assert_eq!(c.placement, Placement::OnDevice, "{c:?}");
        assert!(
            p.rejected
                .iter()
                .any(|(n, why)| n.starts_with("f16") && why.contains("streaming")),
            "{:?}",
            p.rejected
        );
        assert!(
            p.rejected
                .iter()
                .any(|(n, why)| n == "q4_0" && why.contains("floor"))
        );
        assert!(!p.reasons.is_empty());
    }

    #[test]
    fn when_nothing_resident_meets_the_floor_a_streaming_option_is_still_offered() {
        // 6 GB card, 0.99 floor: only q8 and f16 qualify and neither fits resident
        let (m, h) = (model(), hw("NVIDIA GeForce RTX 3060, 8192, 8000", 32));
        let p = plan(&req(&m, &h, Profile::QualityFirst));
        let c = p
            .chosen
            .expect("the planner must not refuse when a slow answer exists");
        assert_eq!(c.placement, Placement::Offload);
        assert!(c.notes.iter().any(|n| n.contains("stream")));
        assert!(c.quality >= 0.99);
    }

    #[test]
    fn quality_floor_is_a_hard_constraint_even_for_the_speed_profile() {
        let (m, h) = (model(), hw("NVIDIA GeForce RTX 4090, 24564, 24000", 64));
        let r = PlanRequest {
            quality_floor: Some(0.99),
            ..req(&m, &h, Profile::MaxSpeed)
        };
        let p = plan(&r);
        assert_eq!(p.chosen.as_ref().unwrap().variant, "q8_0");
        assert!(
            p.rejected
                .iter()
                .any(|(n, why)| n == "q4_0" && why.contains("floor"))
        );
        let impossible = plan(&PlanRequest {
            quality_floor: Some(1.5),
            ..req(&m, &h, Profile::MaxSpeed)
        });
        assert!(impossible.chosen.is_none());
        assert!(impossible.reasons[0].contains("no runnable configuration"));
    }

    #[test]
    fn missing_backends_and_cpu_only_machines_are_handled() {
        let (m, h) = (model(), hw("", 32));
        let p = plan(&req(&m, &h, Profile::Balanced));
        assert_eq!(p.chosen.as_ref().unwrap().placement, Placement::CpuRam);
        let none = plan(&PlanRequest {
            backends: &[Backend::Mlx],
            ..req(&m, &h, Profile::Balanced)
        });
        assert!(none.chosen.is_none());
        assert!(none.rejected.iter().all(|(_, why)| why.contains("backend")));
    }

    #[test]
    fn speculation_is_added_only_when_it_pays_and_the_model_is_resident() {
        let (m, h) = (model(), hw("NVIDIA GeForce RTX 4090, 24564, 24000", 64));
        let good = [Method {
            name: "eagle".into(),
            draft_s: 0.0003,
            memory_bytes: 1 << 30,
            alpha: 0.8,
            exact: true,
        }];
        let weak = [Method {
            name: "weak".into(),
            draft_s: 0.02,
            memory_bytes: 1 << 30,
            alpha: 0.1,
            exact: true,
        }];
        let with = plan(&PlanRequest {
            methods: &good,
            ..req(&m, &h, Profile::MaxSpeed)
        });
        assert_eq!(
            with.chosen.as_ref().unwrap().speculation.as_deref(),
            Some("eagle")
        );
        let base = plan(&req(&m, &h, Profile::MaxSpeed));
        assert!(
            with.chosen.as_ref().unwrap().decode_tps
                > base.chosen.as_ref().unwrap().decode_tps * 1.5
        );
        let declined = plan(&PlanRequest {
            methods: &weak,
            ..req(&m, &h, Profile::MaxSpeed)
        });
        assert!(declined.chosen.as_ref().unwrap().speculation.is_none());
        assert!(declined.reasons.iter().any(|r| r.contains("declined")));
        // an oversubscribed (offloaded) model gets no speculation
        let small = hw("NVIDIA GeForce RTX 3060, 6144, 6000", 64);
        let off = plan(&PlanRequest {
            methods: &good,
            quality_floor: Some(0.999),
            ..req(&m, &small, Profile::MemoryConstrained)
        });
        let c = off.chosen.expect("a streaming plan exists");
        assert_eq!(c.placement, Placement::Offload);
        assert!(
            c.speculation.is_none(),
            "speculation needs a resident, memory-bound decode"
        );
    }

    #[test]
    fn measurements_override_predictions() {
        let (m, h) = (model(), hw("NVIDIA GeForce RTX 4090, 24564, 24000", 64));
        let base = plan(&req(&m, &h, Profile::MaxSpeed));
        let predicted = base.chosen.as_ref().unwrap();
        assert_eq!(predicted.source, Source::Predicted);
        // the favourite measures far slower than predicted on this machine
        let mut store = ProfileStore::in_memory();
        let key = ProfileKey {
            family: "m7b".into(),
            model_core: predicted.variant.clone(),
            target: "decode".into(),
            capsule: String::new(),
            hardware: h.label(),
            runtime: predicted.backend.clone(),
            workload: String::new(),
        };
        for _ in 0..30 {
            store
                .record(
                    key.clone(),
                    Measurement {
                        decode_tps: Some(2.0),
                        ..Default::default()
                    },
                )
                .unwrap();
        }
        let corrected = plan(&PlanRequest {
            measured: Some(&store),
            priors: None,
            ..req(&m, &h, Profile::MaxSpeed)
        });
        let c = corrected.chosen.as_ref().unwrap();
        assert_ne!(
            c.variant, predicted.variant,
            "the measured loser must be dethroned: {c:?}"
        );
        assert!(
            corrected
                .alternatives
                .iter()
                .chain(std::iter::once(c))
                .any(|x| matches!(x.source, Source::Measured(n) if n >= 30))
        );
    }

    #[test]
    fn cold_start_downloads_shift_the_choice_toward_smaller_files_for_interactive_use() {
        let (m, h) = (model(), hw("NVIDIA GeForce RTX 4090, 24564, 24000", 64));
        let fetch: Vec<(String, u64)> = m
            .variants
            .iter()
            .map(|v| (v.name.clone(), v.bytes))
            .collect();
        let r = PlanRequest {
            bytes_to_fetch: &fetch,
            fetch_bps: 20e6,
            ..req(&m, &h, Profile::Interactive)
        };
        let p = plan(&r);
        let c = p.chosen.unwrap();
        assert_eq!(
            c.variant, "q4_0",
            "a 14 GB download at 20 MB/s is 700 s; the 4 GB one is 200 s"
        );
        assert!(c.ttft_s > 190.0);
    }

    #[test]
    fn moe_that_cannot_fit_runs_with_streaming_under_the_memory_profile() {
        let big = ModelSpec {
            name: "moe".into(),
            params: 100_000_000_000,
            layers: 48,
            kv_heads: 8,
            head_dim: 128,
            moe: Some(MoeSpec {
                experts: 64,
                active_per_token: 4,
                expert_fraction: 0.95,
            }),
            variants: vec![Variant {
                name: "q4".into(),
                format: Format::Q4_0,
                bytes: 56_000_000_000,
                quality: 0.95,
                backends: vec![Backend::LlamaCpp],
            }],
        };
        let h = hw("NVIDIA GeForce RTX 3060, 12288, 12000", 96);
        let p = plan(&req(&big, &h, Profile::MemoryConstrained));
        let c = p.chosen.unwrap();
        assert_eq!(c.placement, Placement::Offload);
        assert!(c.notes.iter().any(|n| n.contains("stream")));
        assert!(
            c.decode_tps > 0.5 && c.decode_tps < 40.0,
            "{}",
            c.decode_tps
        );
    }
}
