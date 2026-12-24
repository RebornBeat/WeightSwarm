//! A model's own multi-token-prediction (MTP) head as a speculative drafter (lever 91).
//!
//! Some checkpoints ship an extra, small decoder block trained to predict a token ahead (MiMo-7B: `model.mtp_layers.0.*`).
//! For the token `x_p` and the main model's final-normed hidden state `h_{p-1}` the head computes
//!
//! ```text
//! u   = input_proj([ rmsnorm(h_{p-1}) ; rmsnorm(embed(x_p)) ])
//! out = final_norm(decoder_layer(u))         attends over its own KV cache of earlier pairs
//! ```
//!
//! and the main output head turns `out` into logits for `x_{p+1}` — the token the main model itself will produce at
//! position `p`. Chaining the head on its own output (`h ← out`, `x ← the token it just proposed`) drafts several tokens.
//! The drafts are verified by the main model exactly as in speculative decoding, so greedy output is identical to plain
//! generation; the head only decides how many main-model passes are saved.

use crate::config::Config;
use crate::kv::{KvCache, KvFormat};
use crate::matrix::Matrix;
use crate::model::{Layer, Model, Resident};
use crate::ops::rmsnorm;
use crate::{Error, Result};
use std::sync::Arc;

/// Which published layout a head follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadKind {
    /// MiMo: norms on both inputs, `[hidden ; token]`, final norm, no projection bias.
    Mtp,
    /// EAGLE-1: no input norms, `[token ; hidden]`, projection bias, no final norm, no input norm in the layer.
    Eagle,
}

pub struct MtpHead {
    pub kind: HeadKind,
    token_norm: Option<Vec<f32>>,
    hidden_norm: Option<Vec<f32>>,
    proj_bias: Option<Vec<f32>>,
    /// `[dim, 2·dim]`
    input_proj: Matrix,
    /// One decoder layer plus the head's final norm, run through the ordinary layer code.
    inner: Model,
    eps: f32,
    threads: usize,
}

/// The head's own cache of `(h_{p-1}, x_p)` pairs, and how many of them are settled.
pub struct MtpState {
    cache: KvCache,
}

impl MtpState {
    pub fn len(&self) -> usize {
        self.cache.len()
    }
    pub fn is_empty(&self) -> bool {
        self.cache.len() == 0
    }
}

impl MtpHead {
    pub fn new(
        main: &Config,
        token_norm: Vec<f32>,
        hidden_norm: Vec<f32>,
        input_proj: Matrix,
        layer: Arc<Layer>,
        final_norm: Vec<f32>,
        threads: usize,
    ) -> Result<MtpHead> {
        let dim = main.dim;
        if token_norm.len() != dim
            || hidden_norm.len() != dim
            || final_norm.len() != dim
            || (input_proj.rows(), input_proj.cols()) != (dim, 2 * dim)
        {
            return Err(Error::Config(format!(
                "MTP head: expected {dim}-wide norms and a {dim}×{} input projection",
                2 * dim
            )));
        }
        if main.arch.norm_plus_one {
            return Err(Error::Config(
                "MTP head: norm_plus_one architectures are not supported".into(),
            ));
        }
        let mut cfg = main.clone();
        cfg.layers = 1;
        cfg.arch.looped = None;
        cfg.arch.index = None;
        cfg.vocab = 1; // the head never looks tokens up or produces logits itself
        cfg.tie_embeddings = true;
        let embed = Matrix::from_f32(1, dim, vec![0.0; dim]);
        let inner = Model::with_source(
            cfg,
            embed,
            Box::new(Resident(vec![layer])),
            final_norm,
            None,
            threads,
        )?;
        Ok(MtpHead {
            kind: HeadKind::Mtp,
            token_norm: Some(token_norm),
            hidden_norm: Some(hidden_norm),
            proj_bias: None,
            input_proj,
            inner,
            eps: main.norm_eps,
            threads,
        })
    }

    /// An EAGLE-1 head: `fc` over `[embed(x_p) ; h_{p-1}]` (with bias), one decoder layer that has no input norm, and
    /// the main model's output head applied to the layer's output as it is (no final norm).
    pub fn eagle(
        main: &Config,
        fc: Matrix,
        fc_bias: Vec<f32>,
        layer: Arc<Layer>,
        threads: usize,
    ) -> Result<MtpHead> {
        let dim = main.dim;
        if fc_bias.len() != dim || (fc.rows(), fc.cols()) != (dim, 2 * dim) {
            return Err(Error::Config(format!(
                "EAGLE head: expected a {dim}×{} fc with a {dim}-wide bias",
                2 * dim
            )));
        }
        if main.arch.norm_plus_one {
            return Err(Error::Config(
                "EAGLE head: norm_plus_one architectures are not supported".into(),
            ));
        }
        let mut cfg = main.clone();
        cfg.layers = 1;
        cfg.vocab = 1;
        cfg.tie_embeddings = true;
        // the output norm is replaced by an identity: with `final_norm_plain` the weights are used as given
        let mut inner = Model::with_source(
            cfg,
            Matrix::from_f32(1, dim, vec![0.0; dim]),
            Box::new(Resident(vec![layer])),
            vec![1.0; dim],
            None,
            threads,
        )?;
        inner.skip_first_attn_norm = true;
        inner.raw_output = true;
        Ok(MtpHead {
            kind: HeadKind::Eagle,
            token_norm: None,
            hidden_norm: None,
            proj_bias: Some(fc_bias),
            input_proj: fc,
            inner,
            eps: main.norm_eps,
            threads,
        })
    }

    pub fn new_state(&self) -> MtpState {
        MtpState {
            cache: KvCache::new(&self.inner.cfg, KvFormat::F32),
        }
    }

    pub fn bytes(&self) -> usize {
        self.input_proj.bytes() + self.inner.bytes()
    }

    /// Feeds `(previous hidden, token)` pairs and returns the head's output hidden state for each.
    fn feed(
        &self,
        main: &Model,
        st: &mut MtpState,
        pairs: &[(Vec<f32>, u32)],
    ) -> Result<Vec<Vec<f32>>> {
        let dim = main.cfg.dim;
        let mut rows = vec![0f32; pairs.len() * dim];
        let (mut cat, mut e, mut ph) = (vec![0f32; 2 * dim], vec![0f32; dim], vec![0f32; dim]);
        for (i, (h, t)) in pairs.iter().enumerate() {
            if h.len() != dim {
                return Err(Error::Context(
                    "MTP: a hidden state has the wrong width".into(),
                ));
            }
            if *t as usize >= main.cfg.vocab {
                return Err(Error::Context(format!(
                    "MTP: token {t} is outside the vocabulary"
                )));
            }
            main.embed_token(*t, &mut e);
            match (&self.hidden_norm, &self.token_norm) {
                (Some(hn), Some(tn)) => {
                    rmsnorm(&mut ph, h, hn, self.eps);
                    cat[..dim].copy_from_slice(&ph);
                    rmsnorm(&mut cat[dim..], &e, tn, self.eps);
                }
                _ => {
                    cat[..dim].copy_from_slice(&e);
                    cat[dim..].copy_from_slice(h);
                }
            }
            let row = &mut rows[i * dim..(i + 1) * dim];
            self.input_proj.matvec(&cat, row, self.threads);
            if let Some(b) = &self.proj_bias {
                row.iter_mut().zip(b).for_each(|(r, b)| *r += b);
            }
        }
        self.inner.forward_from_embeddings(&rows, &mut st.cache)
    }

    /// Drafts `g` tokens. `carry` are the pairs not yet in the head's cache (every position since the last call);
    /// they stay in the cache. The chain's own entries are removed again before returning.
    pub fn draft(
        &self,
        main: &Model,
        st: &mut MtpState,
        carry: &[(Vec<f32>, u32)],
        g: usize,
    ) -> Result<Vec<u32>> {
        if carry.is_empty() || g == 0 {
            return Ok(Vec::new());
        }
        let mut hm = self
            .feed(main, st, carry)?
            .pop()
            .expect("one output per pair");
        let settled = st.cache.len();
        let argmax = |l: &[f32]| {
            l.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
                .map_or(0, |(i, _)| i as u32)
        };
        let mut out = vec![argmax(&main.logits_of_hidden(&hm))];
        while out.len() < g {
            let next = self
                .feed(main, st, &[(hm.clone(), *out.last().expect("non-empty"))])?
                .pop()
                .expect("one output");
            out.push(argmax(&main.logits_of_hidden(&next)));
            hm = next;
        }
        st.cache.truncate(settled);
        Ok(out)
    }
}
