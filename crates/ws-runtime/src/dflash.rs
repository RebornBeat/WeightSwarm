//! DFlash block-diffusion drafting (lever 92), following the reference implementation published with
//! `z-lab/*-DFlash-*` checkpoints (`modeling_dflash.py` / `spec_generate`).
//!
//! A DFlash drafter is a few Qwen3-style decoder layers that, in **one** pass, fill a block of `block_size - 1`
//! masked positions. Its inputs are
//! * the *context*: residual-stream features the target model produced at the already accepted positions, taken after
//!   the layers in `target_layer_ids`, concatenated, passed through `fc` (no bias) and `hidden_norm`; and
//! * the *noise block*: the embedding (the target's own) of the token the target just produced followed by
//!   `block_size - 1` copies of the mask token.
//!
//! In every layer the queries come from the noise block, and the keys/values from the context (projected by that
//! layer's own `k_proj`/`v_proj`) and from the noise block, attended **without a causal mask**; `q_norm`/`k_norm` and
//! rotary embeddings use the true positions (context at its positions, the block starting at the next one). The drafter's
//! context keys/values persist between rounds; the noise block's are discarded. Its output goes through the layer
//! stack's final norm and the *target's* output head. The draft is verified by the target exactly as in speculative
//! decoding, so output is unchanged.

use crate::config::Config;
use crate::matrix::Matrix;
use crate::model::{Ffn, Layer, Model};
use crate::ops::{rmsnorm, rope, rope_freqs, silu, softmax};
use crate::{Error, Result};
use std::sync::Arc;

pub struct DFlashDraft {
    cfg: Config,
    layers: Vec<Arc<Layer>>,
    fc: Matrix,
    hidden_norm: Vec<f32>,
    norm: Vec<f32>,
    pub target_layer_ids: Vec<usize>,
    pub block_size: usize,
    pub mask_token: u32,
    freqs: Vec<f32>,
    threads: usize,
}

/// The drafter's persistent context keys and values (post-norm, post-rotary), per layer.
pub struct DFlashState {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
}

impl DFlashState {
    /// Context positions held.
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// What a drafter's `config.json` adds to an ordinary Qwen3 configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DFlashConfig {
    pub block_size: usize,
    pub mask_token: u32,
    pub target_layer_ids: Vec<usize>,
}

impl DFlashConfig {
    pub fn from_hf_json(text: &str) -> Result<DFlashConfig> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| Error::Config(format!("config.json: {e}")))?;
        let block_size = v
            .get("block_size")
            .and_then(|x| x.as_u64())
            .ok_or_else(|| Error::Config("config.json: no block_size".into()))?
            as usize;
        let d = v.get("dflash_config").ok_or_else(|| {
            Error::Config("config.json: no dflash_config (not a DFlash drafter)".into())
        })?;
        let mask_token = d
            .get("mask_token_id")
            .and_then(|x| x.as_u64())
            .ok_or_else(|| Error::Config("dflash_config: no mask_token_id".into()))?;
        let ids = d
            .get("target_layer_ids")
            .and_then(|x| x.as_array())
            .ok_or_else(|| Error::Config("dflash_config: no target_layer_ids".into()))?;
        let target_layer_ids = ids
            .iter()
            .map(|x| {
                x.as_u64().map(|n| n as usize).ok_or_else(|| {
                    Error::Config("dflash_config: target_layer_ids must be integers".into())
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if !(2..=64).contains(&block_size) {
            return Err(Error::Config(format!(
                "block_size {block_size} is outside 2..=64"
            )));
        }
        if target_layer_ids.is_empty() || target_layer_ids.len() > 64 {
            return Err(Error::Config(
                "dflash_config: between 1 and 64 target layers are expected".into(),
            ));
        }
        if mask_token > u32::MAX as u64 {
            return Err(Error::Config("mask_token_id is too large".into()));
        }
        Ok(DFlashConfig {
            block_size,
            mask_token: mask_token as u32,
            target_layer_ids,
        })
    }
}

impl DFlashDraft {
    /// `cfg` describes the drafter's own layers (`layers` of them, same width as the target); `layers` must hold dense
    /// layers with query/key norms.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        main: &Config,
        cfg: Config,
        layers: Vec<Arc<Layer>>,
        fc: Matrix,
        hidden_norm: Vec<f32>,
        norm: Vec<f32>,
        d: &DFlashConfig,
        threads: usize,
    ) -> Result<DFlashDraft> {
        let dim = main.dim;
        if cfg.dim != dim {
            return Err(Error::Config(format!(
                "the drafter is {} wide, the target {dim}",
                cfg.dim
            )));
        }
        if layers.len() != cfg.layers || layers.is_empty() {
            return Err(Error::Config(format!(
                "{} drafter layers supplied, config says {}",
                layers.len(),
                cfg.layers
            )));
        }
        if d.mask_token as usize >= main.vocab {
            return Err(Error::Config(format!(
                "mask token {} is outside the target's vocabulary of {}",
                d.mask_token, main.vocab
            )));
        }
        if let Some(bad) = d.target_layer_ids.iter().find(|i| **i >= main.layers) {
            return Err(Error::Config(format!(
                "the drafter reads target layer {bad}, the target has {}",
                main.layers
            )));
        }
        if (fc.rows(), fc.cols()) != (dim, d.target_layer_ids.len() * dim)
            || hidden_norm.len() != dim
            || norm.len() != dim
        {
            return Err(Error::Config(format!(
                "drafter fc/norms do not fit: expected fc {dim}×{}, norms of {dim}",
                d.target_layer_ids.len() * dim
            )));
        }
        for (i, l) in layers.iter().enumerate() {
            l.validate(&cfg, i)?;
            if !matches!(l.ffn, Ffn::Dense { .. })
                || l.q_norm.is_none()
                || l.k_norm.is_none()
                || l.post_attn_norm.is_some()
                || cfg.arch.moe.is_some()
                || cfg.arch.norm_plus_one
            {
                return Err(Error::Config(format!(
                    "drafter layer {i} is not a dense Qwen3-style layer"
                )));
            }
        }
        if !cfg.head_dim.is_multiple_of(2)
            || cfg.heads == 0
            || cfg.kv_heads == 0
            || !cfg.heads.is_multiple_of(cfg.kv_heads)
        {
            return Err(Error::Config(
                "drafter attention shape is inconsistent".into(),
            ));
        }
        let freqs = rope_freqs(cfg.head_dim, cfg.rope_theta);
        Ok(DFlashDraft {
            cfg,
            layers,
            fc,
            hidden_norm,
            norm,
            target_layer_ids: d.target_layer_ids.clone(),
            block_size: d.block_size,
            mask_token: d.mask_token,
            freqs,
            threads,
        })
    }

    pub fn new_state(&self) -> DFlashState {
        DFlashState {
            k: vec![Vec::new(); self.layers.len()],
            v: vec![Vec::new(); self.layers.len()],
            len: 0,
        }
    }

    pub fn bytes(&self) -> usize {
        self.fc.bytes() + self.layers.iter().map(|l| l.bytes()).sum::<usize>()
    }

    /// Adds context `feats` (one concatenated feature vector per position, consecutive from `st.len()`) to the state.
    fn extend_context(&self, st: &mut DFlashState, feats: &[Vec<f32>]) -> Result<()> {
        let c = &self.cfg;
        let (dim, kvd, hd) = (c.dim, c.kv_dim(), c.head_dim);
        let width = self.target_layer_ids.len() * dim;
        let n = feats.len();
        let mut ctx = vec![0f32; n * dim];
        let mut raw = vec![0f32; dim];
        for (i, f) in feats.iter().enumerate() {
            if f.len() != width {
                return Err(Error::Context(format!(
                    "a context feature is {} wide, expected {width}",
                    f.len()
                )));
            }
            self.fc.matvec(f, &mut raw, self.threads);
            rmsnorm(
                &mut ctx[i * dim..(i + 1) * dim],
                &raw,
                &self.hidden_norm,
                c.norm_eps,
            );
        }
        let (mut k, mut v) = (vec![0f32; n * kvd], vec![0f32; n * kvd]);
        let mut tmp = vec![0f32; hd];
        for (li, l) in self.layers.iter().enumerate() {
            l.wk.matmul(&ctx, n, &mut k, self.threads);
            l.wv.matmul(&ctx, n, &mut v, self.threads);
            let kn = l.k_norm.as_ref().expect("checked");
            for i in 0..n {
                let row = &mut k[i * kvd..(i + 1) * kvd];
                for h in row.chunks_exact_mut(hd) {
                    tmp.copy_from_slice(h);
                    rmsnorm(h, &tmp, kn, c.norm_eps);
                }
                rope(
                    row,
                    c.kv_heads,
                    hd,
                    st.len + i,
                    &self.freqs,
                    c.rope_interleaved,
                );
            }
            st.k[li].extend_from_slice(&k);
            st.v[li].extend_from_slice(&v);
        }
        st.len += n;
        Ok(())
    }

    /// Drafts `block_size - 1` tokens. `new_feats` are the target's features for the positions accepted since the last
    /// call (consecutive, ending right before `pending`'s position); `pending` is the token the target just produced.
    /// The context stays in `st`; nothing of the noise block does.
    pub fn draft(
        &self,
        main: &Model,
        st: &mut DFlashState,
        new_feats: &[Vec<f32>],
        pending: u32,
    ) -> Result<Vec<u32>> {
        let argmax = |l: &[f32]| {
            l.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
                .map_or(0, |(i, _)| i as u32)
        };
        Ok(self
            .draft_logits(main, st, new_feats, pending)?
            .iter()
            .map(|l| argmax(l))
            .collect())
    }

    /// Like [`draft`](Self::draft) but returns the target-head logits of each drafted position (`block_size - 1` of them).
    pub fn draft_logits(
        &self,
        main: &Model,
        st: &mut DFlashState,
        new_feats: &[Vec<f32>],
        pending: u32,
    ) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let (dim, qd, kvd, hd, bs) = (c.dim, c.q_dim(), c.kv_dim(), c.head_dim, self.block_size);
        if pending as usize >= main.cfg.vocab {
            return Err(Error::Context(format!(
                "token {pending} is outside the vocabulary"
            )));
        }
        self.extend_context(st, new_feats)?;
        let start = st.len;
        // noise block: the pending token, then masks
        let mut h = vec![0f32; bs * dim];
        for i in 0..bs {
            main.embed_token(
                if i == 0 { pending } else { self.mask_token },
                &mut h[i * dim..(i + 1) * dim],
            );
        }
        let (mut x, mut q, mut kn, mut vn) = (
            vec![0f32; bs * dim],
            vec![0f32; bs * qd],
            vec![0f32; bs * kvd],
            vec![0f32; bs * kvd],
        );
        let (mut attn, mut proj) = (vec![0f32; bs * qd], vec![0f32; bs * dim]);
        let (mut g, mut u) = (vec![0f32; bs * c.ffn], vec![0f32; bs * c.ffn]);
        let mut tmp = vec![0f32; hd];
        let group = c.heads / c.kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        for (li, l) in self.layers.iter().enumerate() {
            for i in 0..bs {
                rmsnorm(
                    &mut x[i * dim..(i + 1) * dim],
                    &h[i * dim..(i + 1) * dim],
                    &l.attn_norm,
                    c.norm_eps,
                );
            }
            l.wq.matmul(&x, bs, &mut q, self.threads);
            l.wk.matmul(&x, bs, &mut kn, self.threads);
            l.wv.matmul(&x, bs, &mut vn, self.threads);
            let (qnw, knw) = (
                l.q_norm.as_ref().expect("checked"),
                l.k_norm.as_ref().expect("checked"),
            );
            for i in 0..bs {
                for (row, w, heads, width) in [
                    (&mut q[i * qd..(i + 1) * qd], qnw, c.heads, qd),
                    (&mut kn[i * kvd..(i + 1) * kvd], knw, c.kv_heads, kvd),
                ] {
                    debug_assert_eq!(row.len(), width);
                    for hh in row.chunks_exact_mut(hd) {
                        tmp.copy_from_slice(hh);
                        rmsnorm(hh, &tmp, w, c.norm_eps);
                    }
                    rope(row, heads, hd, start + i, &self.freqs, c.rope_interleaved);
                }
            }
            // every query sees all context positions and the whole block (no causal mask)
            let total = start + bs;
            let mut scores = vec![0f32; total];
            for i in 0..bs {
                for head in 0..c.heads {
                    let kv = head / group;
                    let qh = &q[i * qd + head * hd..i * qd + (head + 1) * hd];
                    for (t, sc) in scores.iter_mut().enumerate() {
                        let kh = if t < start {
                            &st.k[li][t * kvd + kv * hd..t * kvd + (kv + 1) * hd]
                        } else {
                            &kn[(t - start) * kvd + kv * hd..(t - start) * kvd + (kv + 1) * hd]
                        };
                        *sc = crate::ops::dot(qh, kh) * scale;
                    }
                    softmax(&mut scores);
                    let out = &mut attn[i * qd + head * hd..i * qd + (head + 1) * hd];
                    out.fill(0.0);
                    for (t, w) in scores.iter().enumerate() {
                        let vh = if t < start {
                            &st.v[li][t * kvd + kv * hd..t * kvd + (kv + 1) * hd]
                        } else {
                            &vn[(t - start) * kvd + kv * hd..(t - start) * kvd + (kv + 1) * hd]
                        };
                        out.iter_mut().zip(vh).for_each(|(o, x)| *o += w * x);
                    }
                }
            }
            l.wo.matmul(&attn, bs, &mut proj, self.threads);
            h.iter_mut().zip(&proj).for_each(|(a, b)| *a += b);
            for i in 0..bs {
                rmsnorm(
                    &mut x[i * dim..(i + 1) * dim],
                    &h[i * dim..(i + 1) * dim],
                    &l.ffn_norm,
                    c.norm_eps,
                );
            }
            let Ffn::Dense { gate, up, down } = &l.ffn else {
                unreachable!("checked")
            };
            gate.matmul(&x, bs, &mut g, self.threads);
            up.matmul(&x, bs, &mut u, self.threads);
            g.iter_mut().zip(&u).for_each(|(a, b)| *a = silu(*a) * b);
            down.matmul(&g, bs, &mut proj, self.threads);
            h.iter_mut().zip(&proj).for_each(|(a, b)| *a += b);
        }
        let mut out = Vec::with_capacity(bs - 1);
        let mut normed = vec![0f32; dim];
        for i in 1..bs {
            rmsnorm(
                &mut normed,
                &h[i * dim..(i + 1) * dim],
                &self.norm,
                c.norm_eps,
            );
            out.push(main.logits_of_hidden(&normed));
        }
        Ok(out)
    }
}
