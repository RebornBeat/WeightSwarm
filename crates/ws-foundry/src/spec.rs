//! From stored manifests to the planner's input: what a model and its stored variants look like, and which engines this
//! machine has. Shared by `weightswarm plan` and the C ABI's `ws_recommend_config_json`.

use ws_core::manifest::Relation;
use ws_core::{Error, Manifest, ObjectId, Result};
use ws_infer::model::{Backend, ModelSpec, MoeSpec, Variant};
use ws_moe::naming::{Kind, classify};
use ws_quant::Format;
use ws_store::ObjectStore;

/// Quality of a quantized variant relative to full precision, estimated from
/// its effective bits per weight. These anchors are rough public
/// rules of thumb; a quantization tournament's measured results should
/// replace them (`--quality name=value`).
pub fn estimated_quality(bits_per_weight: f64) -> f64 {
    const ANCHORS: [(f64, f64); 6] = [
        (2.5, 0.70),
        (3.5, 0.88),
        (4.5, 0.95),
        (5.5, 0.98),
        (8.5, 0.995),
        (16.0, 1.0),
    ];
    if bits_per_weight <= ANCHORS[0].0 {
        return ANCHORS[0].1;
    }
    for w in ANCHORS.windows(2) {
        if bits_per_weight <= w[1].0 {
            let t = (bits_per_weight - w[0].0) / (w[1].0 - w[0].0);
            return w[0].1 + t * (w[1].1 - w[0].1);
        }
    }
    1.0
}

fn param(m: &Manifest, keys: &[&str]) -> Option<f64> {
    keys.iter()
        .find_map(|k| m.architecture.parameters.get(*k))
        .and_then(|v| v.parse::<f64>().ok())
}

fn gguf_meta(m: &Manifest, suffix: &str) -> Option<f64> {
    m.files
        .iter()
        .flat_map(|f| f.metadata.iter())
        .find(|(k, _)| k.ends_with(suffix))
        .and_then(|(_, v)| v.parse::<f64>().ok())
}

#[derive(Default, Clone, Copy)]
pub struct Overrides {
    pub layers: Option<u32>,
    pub kv_heads: Option<u32>,
    pub head_dim: Option<u32>,
}

/// Builds a planning spec from a stored model and every stored variant of it.
pub fn spec_from_store(
    store: &ObjectStore,
    root: &ObjectId,
    ov: Overrides,
    quality_overrides: &[(String, f64)],
) -> Result<ModelSpec> {
    let env = store.load_envelope(root)?;
    let m = &env.manifest;
    let missing = |what: &str| {
        Error::Store(format!(
            "model metadata does not say its {what}; pass --{} to the plan command",
            what.replace(' ', "-")
        ))
    };

    let layers = ov
        .layers
        .map(f64::from)
        .or_else(|| param(m, &["num_hidden_layers", "n_layer"]))
        .or_else(|| gguf_meta(m, ".block_count"))
        .ok_or_else(|| missing("layers"))? as u32;
    let kv_heads = ov
        .kv_heads
        .map(f64::from)
        .or_else(|| param(m, &["num_key_value_heads", "num_attention_heads"]))
        .or_else(|| gguf_meta(m, ".attention.head_count_kv"))
        .or_else(|| gguf_meta(m, ".attention.head_count"))
        .ok_or_else(|| missing("kv heads"))? as u32;
    let head_dim = ov
        .head_dim
        .map(f64::from)
        .or_else(|| param(m, &["head_dim"]))
        .or_else(|| Some(param(m, &["hidden_size"])? / param(m, &["num_attention_heads"])?))
        .or_else(|| gguf_meta(m, ".attention.key_length"))
        .or_else(|| {
            Some(gguf_meta(m, ".embedding_length")? / gguf_meta(m, ".attention.head_count")?)
        })
        .ok_or_else(|| missing("head dim"))? as u32;

    let params: u64 = m
        .tensors
        .iter()
        .filter(|t| matches!(t.dtype.as_str(), "F32" | "F16" | "BF16") || t.quant.is_some())
        .map(|t| t.shape.iter().product::<u64>())
        .sum();
    if params == 0 {
        return Err(Error::Store("model has no tensors to size".into()));
    }

    // MoE structure: expert tensors' share of the bytes, expert counts from metadata
    let (mut expert_bytes, mut total_bytes) = (0u64, 0u64);
    for t in &m.tensors {
        total_bytes += t.len;
        if matches!(
            classify(&t.name).map(|c| c.kind),
            Some(Kind::PerExpert { .. } | Kind::Stacked { .. })
        ) {
            expert_bytes += t.len;
        }
    }
    let moe = if expert_bytes > 0 {
        let experts = param(m, &["num_local_experts", "num_experts", "n_routed_experts"])
            .or_else(|| gguf_meta(m, ".expert_count"))
            .ok_or_else(|| missing("expert count"))? as u32;
        let active = param(m, &["num_experts_per_tok", "top_k"])
            .or_else(|| gguf_meta(m, ".expert_used_count"))
            .ok_or_else(|| missing("experts per token"))? as u32;
        Some(MoeSpec {
            experts,
            active_per_token: active,
            expert_fraction: expert_bytes as f64 / total_bytes.max(1) as f64,
        })
    } else {
        None
    };

    let mut variants = Vec::new();
    let mut push = |label: String, vm: &Manifest| {
        let bytes = vm.total_size();
        let bpw = bytes as f64 * 8.0 / params as f64;
        let quality = quality_overrides
            .iter()
            .find(|(n, _)| *n == label)
            .map_or_else(|| estimated_quality(bpw), |(_, q)| *q);
        let format = vm
            .tensors
            .iter()
            .find_map(|t| t.quant.as_deref().and_then(Format::parse))
            .unwrap_or(if bpw > 24.0 { Format::F32 } else { Format::F16 });
        variants.push(Variant {
            name: label,
            format,
            bytes,
            quality,
            backends: vec![Backend::LlamaCpp, Backend::Generic],
        });
    };
    push(format!("{}@{}", m.name, m.revision), m);
    for (r, e) in store.list_manifests()? {
        if r != *root
            && e.manifest
                .base
                .as_ref()
                .is_some_and(|b| b.manifest == *root && b.relation == Relation::Variant)
        {
            push(
                format!("{}@{}", e.manifest.name, e.manifest.revision),
                &e.manifest,
            );
        }
    }
    Ok(ModelSpec {
        name: m.name.clone(),
        params,
        layers,
        kv_heads,
        head_dim,
        moe,
        variants,
    })
}

pub fn installed_backends() -> Vec<Backend> {
    let on_path = |bin: &str| {
        std::env::var_os("PATH")
            .is_some_and(|p| std::env::split_paths(&p).any(|d| d.join(bin).is_file()))
    };
    let mut v = vec![Backend::Generic];
    for (bin, b) in [
        ("llama-cli", Backend::LlamaCpp),
        ("llama-server", Backend::LlamaCpp),
        ("vllm", Backend::Vllm),
        ("trtllm-serve", Backend::TensorRt),
    ] {
        if on_path(bin) && !v.contains(&b) {
            v.push(b);
        }
    }
    v
}
