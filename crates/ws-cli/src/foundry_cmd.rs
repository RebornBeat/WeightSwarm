//! `levers`, `foundry` and `capsule`.

use std::path::Path;

use ws_core::signing::{Keypair, PublicKey};
use ws_core::{Error, ObjectId, Result};
use ws_foundry::capsule::{
    Capsule, Compat, Environment, Evidence, Registry, SCHEMA, SignedCapsule,
};
use ws_foundry::levers::{self, Context, Impl};
use ws_foundry::meb::{self, Blueprint};
use ws_foundry::search::{self, Campaign, KernelVariant, Verdict as TrialVerdict};
use ws_infer::HardwareProfile;
use ws_quant::Format;
use ws_store::ObjectStore;

pub fn environment(hw: &HardwareProfile) -> Environment {
    Environment {
        hardware_label: hw.label(),
        ram_free_bytes: hw.ram_free_bytes,
        vram_free_bytes: hw.best_device().map_or(0, |d| d.vram_free_bytes),
        cores: hw.cpu_cores,
        os: std::env::consts::OS.to_string(),
        runtimes: crate::plan_cmd::installed_backends()
            .iter()
            .map(|b| b.name().to_string())
            .collect(),
    }
}

pub fn blueprint(store: &ObjectStore, root: &ObjectId) -> Result<Blueprint> {
    Ok(meb::analyze(&store.load_envelope(root)?.manifest))
}

pub fn describe(b: &Blueprint) -> String {
    let c = &b.caps;
    let mut s = String::new();
    s.push_str(&format!("fingerprint {}\n", b.fingerprint));
    s.push_str(&format!(
        "attention   {:?}{}{}\n",
        c.attention,
        if c.sliding_window {
            " + sliding window"
        } else {
            ""
        },
        if c.hybrid { " (hybrid)" } else { "" }
    ));
    s.push_str(&format!(
        "ffn         {:?}{}\n",
        c.ffn,
        b.experts.map_or(String::new(), |e| format!(
            " · {e} experts{}",
            if c.shared_experts { " + shared" } else { "" }
        ))
    ));
    s.push_str(&format!(
        "modalities  {:?}{}\n",
        c.modalities,
        if c.mtp { " · MTP heads" } else { "" }
    ));
    s.push_str(&format!(
        "layers      {} [{}] · state: {} KV, {} recurrent\n",
        b.layers, b.layer_pattern, b.state.kv_layers, b.state.recurrent_layers
    ));
    let total = b.bytes.total().max(1) as f64;
    let pct = |x: u64| 100.0 * x as f64 / total;
    s.push_str(&format!(
        "bytes       attention {:.1}% · dense ffn {:.1}% · experts {:.1}% · shared {:.1}% · embeddings {:.1}% · other {:.1}%\n",
        pct(b.bytes.attention), pct(b.bytes.ffn_dense), pct(b.bytes.ffn_experts), pct(b.bytes.ffn_shared), pct(b.bytes.embeddings), pct(b.bytes.other + b.bytes.norms)
    ));
    if !b.unclassified.is_empty() {
        s.push_str(&format!("unclassified {}\n", b.unclassified.join(", ")));
    }
    s
}

pub fn levers_report(
    filter: Option<&str>,
    applicable_for: Option<(&Blueprint, &HardwareProfile)>,
    json: bool,
) -> Result<String> {
    let keep = |l: &levers::Lever| match filter {
        None | Some("all") => true,
        Some("implemented") => l.implementation == Impl::Implemented,
        Some("partial") => l.implementation == Impl::Partial,
        Some("planned") => l.implementation == Impl::Planned,
        Some("out-of-scope") => l.implementation == Impl::OutOfScope,
        Some(_) => false,
    };
    if let Some(f) = filter
        && !["all", "implemented", "partial", "planned", "out-of-scope"].contains(&f)
    {
        return Err(Error::Store(format!(
            "unknown filter '{f}' (all | implemented | partial | planned | out-of-scope)"
        )));
    }
    let applic: Option<std::collections::BTreeSet<u16>> = applicable_for.map(|(b, hw)| {
        let ctx = Context {
            caps: &b.caps,
            has_gpu: hw.best_device().is_some(),
            multi_gpu: hw.devices.len() > 1,
            resident: hw
                .best_device()
                .is_none_or(|d| b.bytes.total() < d.vram_free_bytes),
            concurrency: 1,
            context_len: 4096,
            network: true,
            local_model: true,
            draft_available: false,
        };
        levers::applicable(&ctx).iter().map(|l| l.id).collect()
    });
    let rows: Vec<&levers::Lever> = levers::LEVERS
        .iter()
        .filter(|l| keep(l))
        .filter(|l| applic.as_ref().is_none_or(|a| a.contains(&l.id)))
        .collect();
    if json {
        return Ok(serde_json::to_string_pretty(
            &serde_json::json!({ "coverage": levers::coverage(), "levers": rows }),
        )?);
    }
    let c = levers::coverage();
    let mut out = format!(
        "{} implemented · {} partial · {} planned · {} out of scope (of {})\n",
        c.implemented,
        c.partial,
        c.planned,
        c.out_of_scope,
        levers::LEVERS.len()
    );
    if applic.is_some() {
        out.push_str(&format!(
            "{} apply to this model on this machine\n",
            rows.len()
        ));
    }
    for l in rows {
        let mark = match l.implementation {
            Impl::Implemented => "●",
            Impl::Partial => "◐",
            Impl::Planned => "○",
            Impl::OutOfScope => "×",
        };
        out.push_str(&format!(
            "{mark} {:>3}  {:<64} {}\n",
            l.id, l.name, l.module
        ));
    }
    Ok(out)
}

pub struct TuneOptions {
    pub rows: Option<usize>,
    pub cols: Option<usize>,
    pub format: Format,
    pub rounds: usize,
    pub also: Vec<Format>,
    pub max_output_error: f64,
}

/// Picks a representative matrix shape from the model's largest float matrix.
fn shape_for(store: &ObjectStore, root: &ObjectId) -> Option<(usize, usize)> {
    let env = store.load_envelope(root).ok()?;
    env.manifest
        .tensors
        .iter()
        .filter(|t| {
            t.shape.len() == 2
                && t.shape[1] % 32 == 0
                && matches!(t.dtype.as_str(), "F32" | "F16" | "BF16")
        })
        .max_by_key(|t| t.len)
        .map(|t| (t.shape[0] as usize, t.shape[1] as usize))
}

pub struct Tuned {
    pub text: String,
    pub signed: Option<SignedCapsule>,
}

pub fn tune(
    store: &ObjectStore,
    root: &ObjectId,
    hw: &HardwareProfile,
    o: &TuneOptions,
    key: Option<&Keypair>,
    now: u64,
) -> Result<Tuned> {
    let bp = blueprint(store, root)?;
    let (mut rows, mut cols) = shape_for(store, root).unwrap_or((1024, 1024));
    rows = o.rows.unwrap_or(rows).min(8192);
    cols = (o.cols.unwrap_or(cols).min(8192) / 32).max(1) * 32;
    let baseline = KernelVariant {
        format: o.format,
        threads: 1,
        rows_per_task: 32,
    };
    let space = search::default_space(o.format, &o.also, hw.cpu_cores)
        .into_iter()
        .filter(|v| *v != baseline)
        .collect();
    let report = search::run(&Campaign {
        rows,
        cols,
        baseline,
        candidates: space,
        rounds: o.rounds,
        max_output_error: o.max_output_error,
        seed: 1,
    });

    let mut text = format!(
        "matrix      {rows}×{cols} (representative of the model's largest layer), baseline {}\n",
        baseline.label()
    );
    text.push_str(&format!(
        "baseline    {:.2} ms per matvec\n",
        report.baseline.median_ns / 1e6
    ));
    let mut ranked: Vec<_> = report.trials.iter().collect();
    ranked.sort_by(|a, b| a.median_ns.total_cmp(&b.median_ns));
    for t in ranked.iter().take(8) {
        let sp = t
            .speedup
            .map_or("   n/a".into(), |s| format!("{:>5.2}×", s.ratio));
        text.push_str(&format!(
            "  {:<18} {sp}  {:?}\n",
            t.variant.label(),
            t.verdict
        ));
    }
    let rejected = report
        .trials
        .iter()
        .filter(|t| matches!(t.verdict, TrialVerdict::Rejected(_)))
        .count();
    if rejected > 0 {
        text.push_str(&format!(
            "  ({rejected} candidate(s) rejected by the correctness/error gate)\n"
        ));
    }
    let Some(winner) = report.winner else {
        text.push_str(
            "result      no candidate beat the baseline with confidence; nothing to publish\n",
        );
        return Ok(Tuned { text, signed: None });
    };
    let t = report
        .trials
        .iter()
        .find(|t| t.variant == winner)
        .expect("winner is a trial");
    text.push_str(&format!(
        "result      winner {} — {:.2}× (95% CI {:.2}–{:.2}) over the baseline\n",
        winner.label(),
        t.speedup.expect("winner has a ratio").ratio,
        t.speedup.unwrap().ci_low,
        t.speedup.unwrap().ci_high
    ));

    let signed = match key {
        None => None,
        Some(k) => {
            let env = environment(hw);
            let model_bytes = store.load_envelope(root)?.manifest.total_size();
            let family = bp
                .caps
                .attention
                .iter()
                .next()
                .map_or("transformer".to_string(), |a| {
                    format!("{a:?}").to_lowercase()
                });
            let cap = Capsule {
                schema: SCHEMA,
                model: *root,
                blueprint: bp.fingerprint,
                family,
                model_core: format!("cpu-{}", winner.format.name().to_lowercase()),
                target: "decode".into(),
                weight_repr: winner.format.name().into(),
                config: serde_json::json!({ "kernel": { "format": winner.format.name(), "threads": winner.threads, "rows_per_task": winner.rows_per_task }, "matrix": { "rows": rows, "cols": cols } }),
                compat: Compat {
                    hardware: vec![format!(
                        "{}/",
                        env.hardware_label.split('/').next().unwrap_or("")
                    )],
                    min_ram_bytes: model_bytes,
                    min_vram_bytes: 0,
                    min_cores: winner.threads,
                    os: vec![env.os.clone()],
                    runtimes: vec![],
                },
                evidence: Evidence {
                    workload: format!("matvec-{rows}x{cols}"),
                    hardware_label: env.hardware_label,
                    metrics: [
                        ("matvec_ns".to_string(), t.median_ns),
                        ("output_error".to_string(), t.output_error),
                    ]
                    .into(),
                    speedup: t.speedup,
                    quality: Some((1.0 - t.output_error).clamp(0.0, 1.0)),
                    samples: o.rounds,
                },
                created_unix: now,
                tool: format!("weightswarm/{}", env!("CARGO_PKG_VERSION")),
                fallback: None,
            };
            Some(SignedCapsule::sign(cap, &[k])?)
        }
    };
    if signed.is_some() {
        text.push_str("capsule     signed (use `capsule publish` to register it)\n");
    }
    Ok(Tuned { text, signed })
}

pub fn registry(home: &Path) -> Result<Registry> {
    Registry::open(&home.join("foundry"))
}

pub fn parse_keys(keys: &[String]) -> Result<Vec<PublicKey>> {
    keys.iter().map(|k| PublicKey::from_hex(k)).collect()
}
