//! The Model Execution Blueprint: a normalised description of how a
//! checkpoint computes, derived only from what the manifest actually
//! contains (tensor names, shapes, dtypes and recorded configuration).
//! Anything that cannot be determined is reported as unknown or
//! unsupported; nothing is guessed.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use ws_core::{Manifest, ObjectId};
use ws_moe::naming::{Kind, classify};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Attention {
    /// Multi-head: as many KV heads as query heads.
    Mha,
    /// Grouped-query: fewer KV heads than query heads.
    Gqa,
    /// Multi-query: a single KV head.
    Mqa,
    /// Multi-head latent attention (compressed KV projections).
    Mla,
    /// Recurrent / state-space / linear attention (Mamba, DeltaNet, …).
    Linear,
    /// Attention projections exist but the head layout is not recorded.
    Standard,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Ffn {
    Dense,
    Moe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Modality {
    Text,
    Vision,
    Audio,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Capabilities {
    pub attention: BTreeSet<Attention>,
    pub ffn: BTreeSet<Ffn>,
    pub modalities: BTreeSet<Modality>,
    pub sliding_window: bool,
    pub shared_experts: bool,
    /// The checkpoint ships multi-token-prediction heads.
    pub mtp: bool,
    /// Layers mix several attention kinds (hybrid models).
    pub hybrid: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bytes {
    pub attention: u64,
    pub ffn_dense: u64,
    pub ffn_experts: u64,
    pub ffn_shared: u64,
    pub embeddings: u64,
    pub norms: u64,
    pub vision: u64,
    pub audio: u64,
    pub mtp: u64,
    pub other: u64,
}

impl Bytes {
    pub fn total(&self) -> u64 {
        self.attention
            + self.ffn_dense
            + self.ffn_experts
            + self.ffn_shared
            + self.embeddings
            + self.norms
            + self.vision
            + self.audio
            + self.mtp
            + self.other
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateModel {
    /// Layers that keep a KV cache.
    pub kv_layers: usize,
    /// Layers that keep recurrent state instead.
    pub recurrent_layers: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Blueprint {
    pub source: ObjectId,
    pub fingerprint: ObjectId,
    pub caps: Capabilities,
    pub layers: usize,
    /// One tag per layer, e.g. `A` (attention) / `S` (state-space).
    pub layer_pattern: String,
    pub bytes: Bytes,
    pub state: StateModel,
    pub experts: Option<u32>,
    pub params: BTreeMap<String, String>,
    /// Tensor name patterns the analyser could not place in any category.
    pub unclassified: Vec<String>,
}

fn layer_index(name: &str) -> Option<usize> {
    for key in ["layers.", "blk.", "h.", "block."] {
        if let Some(i) = name.find(key) {
            let digits: String = name[i + key.len()..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if !digits.is_empty() {
                return digits.parse().ok();
            }
        }
    }
    None
}

fn has(name: &str, any: &[&str]) -> bool {
    any.iter().any(|k| name.contains(k))
}

fn pattern_of(name: &str) -> String {
    // collapse digit runs so per-layer names group together
    let mut out = String::new();
    let mut in_digits = false;
    for c in name.chars() {
        if c.is_ascii_digit() {
            if !in_digits {
                out.push('#');
            }
            in_digits = true;
        } else {
            out.push(c);
            in_digits = false;
        }
    }
    out
}

pub fn analyze(m: &Manifest) -> Blueprint {
    let mut caps = Capabilities::default();
    let mut bytes = Bytes::default();
    let mut per_layer_attn: BTreeMap<usize, BTreeSet<Attention>> = BTreeMap::new();
    let mut kv_layers = BTreeSet::new();
    let mut rec_layers = BTreeSet::new();
    let mut unclassified: BTreeMap<String, u64> = BTreeMap::new();
    let mut max_expert = 0u32;
    caps.modalities.insert(Modality::Text);

    for t in &m.tensors {
        let n = t.name.as_str();
        let layer = layer_index(n);
        let len = t.len;

        // modality towers first: their internals look like text-model parts
        if has(
            n,
            [
                "visual.",
                "vision_tower",
                "vision_model",
                "mm_projector",
                "multi_modal_projector",
                "v.blk.",
                "mmproj",
            ]
            .as_slice(),
        ) {
            caps.modalities.insert(Modality::Vision);
            bytes.vision += len;
            continue;
        }
        if has(
            n,
            ["audio_tower", "audio_encoder", "whisper", "speech_encoder"].as_slice(),
        ) {
            caps.modalities.insert(Modality::Audio);
            bytes.audio += len;
            continue;
        }
        if has(n, [".mtp.", "mtp_", "nextn", "mtp."].as_slice()) {
            caps.mtp = true;
            bytes.mtp += len;
            continue;
        }

        if let Some(c) = classify(n) {
            caps.ffn.insert(Ffn::Moe);
            match c.kind {
                Kind::PerExpert { expert, .. } => {
                    max_expert = max_expert.max(expert + 1);
                    bytes.ffn_experts += len;
                }
                Kind::Stacked { .. } => {
                    if let Some(e) = t.shape.last() {
                        max_expert = max_expert.max(*e as u32);
                    }
                    bytes.ffn_experts += len;
                }
                Kind::Shared => {
                    caps.shared_experts = true;
                    bytes.ffn_shared += len;
                }
            }
            continue;
        }

        let mut tag = None;
        if has(
            n,
            [
                "q_a_proj",
                "kv_a_proj_with_mqa",
                "kv_b_proj",
                "q_b_proj",
                "attn_kv_a_mqa",
                "attn_kv_b",
                "attn_q_a",
            ]
            .as_slice(),
        ) {
            tag = Some(Attention::Mla);
        } else if has(
            n,
            [
                "A_log",
                "dt_proj",
                "conv1d",
                "ssm_",
                "linear_attn",
                "delta_net",
                "in_proj_qkv",
                "mamba",
            ]
            .as_slice(),
        ) {
            tag = Some(Attention::Linear);
        } else if has(
            n,
            [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "qkv_proj",
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_qkv",
                "attn_output",
                "self_attn",
                "attention.w",
                "c_attn",
            ]
            .as_slice(),
        ) {
            tag = Some(Attention::Standard);
        }
        if let Some(tag) = tag {
            bytes.attention += len;
            if let Some(l) = layer {
                per_layer_attn.entry(l).or_default().insert(tag);
                if tag == Attention::Linear {
                    rec_layers.insert(l);
                } else {
                    kv_layers.insert(l);
                }
            }
            caps.attention.insert(tag);
        } else if has(
            n,
            [
                "gate_proj",
                "up_proj",
                "down_proj",
                "ffn_gate",
                "ffn_up",
                "ffn_down",
                "mlp.fc",
                "mlp.c_fc",
                "mlp.c_proj",
                "feed_forward",
            ]
            .as_slice(),
        ) {
            caps.ffn.insert(Ffn::Dense);
            bytes.ffn_dense += len;
        } else if has(
            n,
            [
                "embed",
                "wte",
                "lm_head",
                "output.weight",
                "tok_embeddings",
                "token_embd",
            ]
            .as_slice(),
        ) {
            bytes.embeddings += len;
        } else if has(n, ["norm", "ln_", "layernorm"].as_slice()) {
            bytes.norms += len;
        } else {
            bytes.other += len;
            *unclassified.entry(pattern_of(n)).or_default() += len;
        }
    }

    // refine "Standard" attention with the recorded head counts
    let p = |k: &str| {
        m.architecture
            .parameters
            .get(k)
            .and_then(|v| v.parse::<f64>().ok())
    };
    if caps.attention.remove(&Attention::Standard) {
        let heads = p("num_attention_heads").or_else(|| meta(m, ".attention.head_count"));
        let kv = p("num_key_value_heads").or_else(|| meta(m, ".attention.head_count_kv"));
        caps.attention.insert(match (heads, kv) {
            (Some(h), Some(k)) if k == 1.0 && h > 1.0 => Attention::Mqa,
            (Some(h), Some(k)) if k < h => Attention::Gqa,
            (Some(_), Some(_)) => Attention::Mha,
            _ => Attention::Standard,
        });
    }
    caps.sliding_window = p("sliding_window").is_some_and(|w| w > 0.0)
        || meta(m, ".attention.sliding_window").is_some();
    caps.hybrid = per_layer_attn
        .values()
        .flatten()
        .collect::<BTreeSet<_>>()
        .len()
        > 1
        || (!kv_layers.is_empty() && !rec_layers.is_empty());

    let layers = per_layer_attn
        .keys()
        .chain(rec_layers.iter())
        .chain(kv_layers.iter())
        .max()
        .map_or(0, |l| l + 1)
        .max(p("num_hidden_layers").unwrap_or(0.0) as usize);
    let layer_pattern: String = (0..layers)
        .map(|l| match per_layer_attn.get(&l) {
            Some(s) if s.contains(&Attention::Linear) && s.len() == 1 => 'S',
            Some(s) if s.contains(&Attention::Mla) => 'M',
            Some(_) => 'A',
            None => '-',
        })
        .collect();

    let experts = (max_expert > 0).then_some(max_expert).or_else(|| {
        p("num_local_experts")
            .or_else(|| p("num_experts"))
            .map(|e| e as u32)
    });
    let mut u: Vec<(String, u64)> = unclassified.into_iter().collect();
    u.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));

    // the fingerprint ignores names and weights: only structure counts
    let shape_params: BTreeMap<String, Option<String>> = [
        "hidden_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "intermediate_size",
        "num_experts_per_tok",
        "vocab_size",
    ]
    .iter()
    .map(|k| (k.to_string(), m.architecture.parameters.get(*k).cloned()))
    .collect();
    let structural = serde_json::json!({ "caps": caps, "layers": layers, "pattern": layer_pattern, "experts": experts, "params": shape_params });
    let fingerprint = ObjectId::of(
        serde_json::to_string(&structural)
            .expect("structural JSON serialises")
            .as_bytes(),
    );

    Blueprint {
        source: m.root_id().unwrap_or_else(|_| ObjectId::of(b"")),
        fingerprint,
        caps,
        layers,
        layer_pattern,
        bytes,
        state: StateModel {
            kv_layers: kv_layers.len(),
            recurrent_layers: rec_layers.len(),
        },
        experts,
        params: m.architecture.parameters.clone(),
        unclassified: u.into_iter().take(10).map(|(p, _)| p).collect(),
    }
}

fn meta(m: &Manifest, suffix: &str) -> Option<f64> {
    m.files
        .iter()
        .flat_map(|f| f.metadata.iter())
        .find(|(k, _)| k.ends_with(suffix))
        .and_then(|(_, v)| v.parse().ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_core::manifest::{
        Architecture, FileEntry, FileKind, Provenance, SCHEMA_VERSION, TensorEntry,
    };

    fn manifest(names: &[(&str, &[u64])], params: &[(&str, &str)]) -> Manifest {
        let mut off = 0;
        let tensors: Vec<TensorEntry> = names
            .iter()
            .map(|(n, shape)| {
                let len = shape.iter().product::<u64>() * 2;
                let t = TensorEntry {
                    name: n.to_string(),
                    file: 0,
                    offset: off,
                    len,
                    dtype: "F16".into(),
                    shape: shape.to_vec(),
                    quant: None,
                };
                off += len;
                t
            })
            .collect();
        Manifest {
            schema: SCHEMA_VERSION,
            name: "x".into(),
            revision: "1".into(),
            license: None,
            architecture: Architecture {
                family: None,
                parameters: params
                    .iter()
                    .map(|(k, v)| (k.to_string(), v.to_string()))
                    .collect(),
            },
            base: None,
            files: vec![FileEntry {
                path: "m".into(),
                kind: FileKind::Safetensors,
                size: off,
                blake3: ObjectId::of(b""),
                chunks: vec![],
                metadata: Default::default(),
            }],
            tensors,
            provenance: Provenance {
                source: None,
                tool: "t".into(),
                created_unix: 0,
            },
        }
    }

    fn dense_layer(l: usize) -> Vec<(String, Vec<u64>)> {
        [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
            "input_layernorm",
        ]
        .iter()
        .map(|p| (format!("model.layers.{l}.{p}.weight"), vec![8, 8]))
        .collect()
    }

    fn build(parts: Vec<(String, Vec<u64>)>, params: &[(&str, &str)]) -> Blueprint {
        let refs: Vec<(&str, &[u64])> = parts
            .iter()
            .map(|(n, s)| (n.as_str(), s.as_slice()))
            .collect();
        analyze(&manifest(&refs, params))
    }

    #[test]
    fn dense_gqa_transformer() {
        let mut parts = vec![
            ("model.embed_tokens.weight".to_string(), vec![100, 8]),
            ("lm_head.weight".to_string(), vec![100, 8]),
        ];
        for l in 0..4 {
            parts.extend(dense_layer(l));
        }
        let b = build(
            parts,
            &[
                ("num_attention_heads", "8"),
                ("num_key_value_heads", "2"),
                ("num_hidden_layers", "4"),
            ],
        );
        assert_eq!(b.caps.attention, [Attention::Gqa].into());
        assert_eq!(b.caps.ffn, [Ffn::Dense].into());
        assert!(!b.caps.hybrid && !b.caps.mtp && b.experts.is_none());
        assert_eq!((b.layers, b.layer_pattern.as_str()), (4, "AAAA"));
        assert_eq!(
            b.state,
            StateModel {
                kv_layers: 4,
                recurrent_layers: 0
            }
        );
        assert!(b.bytes.embeddings > 0 && b.bytes.attention > 0 && b.bytes.norms > 0);
        assert!(b.unclassified.is_empty());
    }

    #[test]
    fn attention_kind_follows_head_counts() {
        let layer = dense_layer(0);
        let mha = build(
            layer.clone(),
            &[("num_attention_heads", "8"), ("num_key_value_heads", "8")],
        );
        let mqa = build(
            layer.clone(),
            &[("num_attention_heads", "8"), ("num_key_value_heads", "1")],
        );
        let unknown = build(layer, &[]);
        assert_eq!(mha.caps.attention, [Attention::Mha].into());
        assert_eq!(mqa.caps.attention, [Attention::Mqa].into());
        assert_eq!(
            unknown.caps.attention,
            [Attention::Standard].into(),
            "no head counts recorded: stay honest"
        );
    }

    #[test]
    fn mixture_of_experts_with_shared_experts_and_mtp() {
        let mut parts = Vec::new();
        for l in 0..2 {
            parts.extend(
                dense_layer(l)
                    .into_iter()
                    .filter(|(n, _)| n.contains("self_attn")),
            );
            for e in 0..4 {
                for r in ["gate_proj", "up_proj", "down_proj"] {
                    parts.push((
                        format!("model.layers.{l}.mlp.experts.{e}.{r}.weight"),
                        vec![8, 8],
                    ));
                }
            }
            parts.push((
                format!("model.layers.{l}.mlp.shared_expert.up_proj.weight"),
                vec![8, 8],
            ));
        }
        parts.push(("model.mtp.0.proj.weight".to_string(), vec![8, 8]));
        let b = build(parts, &[]);
        assert_eq!(b.caps.ffn, [Ffn::Moe].into());
        assert!(b.caps.shared_experts && b.caps.mtp);
        assert_eq!(b.experts, Some(4));
        assert!(b.bytes.ffn_experts > b.bytes.ffn_shared && b.bytes.mtp > 0);
    }

    #[test]
    fn hybrid_attention_and_state_space_layers() {
        let mut parts = Vec::new();
        for l in 0..6 {
            if l % 3 == 2 {
                parts.extend(
                    dense_layer(l)
                        .into_iter()
                        .filter(|(n, _)| n.contains("self_attn")),
                );
            } else {
                parts.push((format!("model.layers.{l}.linear_attn.A_log"), vec![8]));
                parts.push((
                    format!("model.layers.{l}.linear_attn.conv1d.weight"),
                    vec![8, 4],
                ));
            }
            parts.push((format!("model.layers.{l}.mlp.gate_proj.weight"), vec![8, 8]));
        }
        let b = build(
            parts,
            &[("num_attention_heads", "4"), ("num_key_value_heads", "4")],
        );
        assert!(b.caps.hybrid);
        assert_eq!(b.layer_pattern, "SSASSA");
        assert_eq!(
            b.state,
            StateModel {
                kv_layers: 2,
                recurrent_layers: 4
            }
        );
        assert!(
            b.caps.attention.contains(&Attention::Linear)
                && b.caps.attention.contains(&Attention::Mha)
        );
    }

    #[test]
    fn mla_vision_and_unknown_tensors() {
        let mut parts = Vec::new();
        for l in 0..2 {
            parts.push((
                format!("model.layers.{l}.self_attn.q_a_proj.weight"),
                vec![8, 8],
            ));
            parts.push((
                format!("model.layers.{l}.self_attn.kv_a_proj_with_mqa.weight"),
                vec![8, 8],
            ));
            parts.push((format!("model.layers.{l}.mlp.gate_proj.weight"), vec![8, 8]));
        }
        parts.push(("visual.blocks.0.attn.qkv.weight".to_string(), vec![8, 8]));
        parts.push((
            "model.layers.0.weird_thing.7.weight".to_string(),
            vec![8, 8],
        ));
        let b = build(parts, &[("sliding_window", "4096")]);
        assert!(b.caps.attention.contains(&Attention::Mla));
        assert!(b.caps.modalities.contains(&Modality::Vision) && b.bytes.vision > 0);
        assert!(b.caps.sliding_window);
        assert_eq!(b.layer_pattern, "MM");
        assert_eq!(
            b.unclassified,
            vec!["model.layers.#.weird_thing.#.weight".to_string()],
            "unknown structure is surfaced, not ignored"
        );
    }

    #[test]
    fn fingerprint_ignores_names_and_weights_but_not_structure() {
        let mk = |prefix: &str, heads: &str| {
            let parts: Vec<(String, Vec<u64>)> = (0..3)
                .flat_map(|l| {
                    dense_layer(l)
                        .into_iter()
                        .map(|(n, s)| (n.replace("model.", prefix), s))
                        .collect::<Vec<_>>()
                })
                .collect();
            build(
                parts,
                &[("num_attention_heads", "8"), ("num_key_value_heads", heads)],
            )
        };
        let a = mk("model.", "2");
        let renamed = mk("transformer.", "2");
        let different = mk("model.", "4");
        assert_eq!(
            a.fingerprint, renamed.fingerprint,
            "same compute structure under different naming"
        );
        assert_ne!(a.fingerprint, different.fingerprint);
    }
}
