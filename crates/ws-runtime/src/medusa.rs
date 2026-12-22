//! Medusa-style draft heads: small residual heads that read the model's final hidden state and propose
//! the tokens *after* the one the model itself is about to emit, so several tokens can be checked in one
//! pass (levers 2 and 3).
//!
//! Head `j` (1-based) maps the hidden state `h` at position `p` to `h + silu(W_j h + b_j)` and reads that
//! through the model's *own* output head, so it predicts the token at `p + 1 + j` (the model predicts
//! `p + 1`). Sharing the output matrix keeps a head at `dim² + dim` parameters instead of `dim × vocab`.
//! Heads start at `W = 0, b = 0`, where they predict the model's own next token again; training moves them
//! toward the following tokens. Verification is exactly the speculative-decoding verification, so the
//! output never depends on how good the heads are, only the speed does.
//!
//! Training is self-distillation: sequences the model itself generates (or any token sequences you give
//! it) are run through the frozen model, and each head is trained with cross-entropy on the token it must
//! predict, by Adam, with the gradient taken through the frozen output head.

use std::sync::Arc;

use crate::kv::{KvCache, KvFormat};
use crate::model::{Model, Want};
use crate::{Error, Result};

const MAGIC: &[u8; 8] = b"WSMEDUSA";
const VERSION: u32 = 1;
/// Parser limits: a file claiming more than this is rejected before anything is allocated.
const MAX_DIM: usize = 1 << 16;
const MAX_HEADS: usize = 64;

#[derive(Clone, Debug, PartialEq)]
pub struct Head {
    /// `dim × dim`, row-major (`out × in`).
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MedusaHeads {
    pub dim: usize,
    pub heads: Vec<Head>,
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl MedusaHeads {
    /// `n` heads that initially reproduce the model's own next-token prediction.
    pub fn zeros(dim: usize, n: usize) -> MedusaHeads {
        MedusaHeads {
            dim,
            heads: (0..n)
                .map(|_| Head {
                    w: vec![0.0; dim * dim],
                    b: vec![0.0; dim],
                })
                .collect(),
        }
    }

    pub fn len(&self) -> usize {
        self.heads.len()
    }

    pub fn is_empty(&self) -> bool {
        self.heads.is_empty()
    }

    /// `h + silu(W h + b)` for head `j` (0-based here), and the pre-activation `z`.
    fn features(&self, j: usize, h: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (hd, dim) = (&self.heads[j], self.dim);
        let z: Vec<f32> = (0..dim)
            .map(|o| {
                hd.b[o]
                    + hd.w[o * dim..(o + 1) * dim]
                        .iter()
                        .zip(h)
                        .map(|(w, x)| w * x)
                        .sum::<f32>()
            })
            .collect();
        let f = h.iter().zip(&z).map(|(x, z)| x + silu(*z)).collect();
        (f, z)
    }

    /// The tokens heads `1..=g` predict from final-normed hidden state `h`, greedily.
    pub fn propose(&self, model: &Model, h: &[f32], g: usize) -> Vec<u32> {
        (0..g.min(self.heads.len()))
            .map(|j| {
                let (f, _) = self.features(j, h);
                let l = model.logits_of_hidden(&f);
                l.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0, |(i, _)| i as u32)
            })
            .collect()
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out =
            Vec::with_capacity(20 + self.heads.len() * (self.dim * self.dim + self.dim) * 4);
        out.extend_from_slice(MAGIC);
        for v in [VERSION, self.dim as u32, self.heads.len() as u32] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for h in &self.heads {
            for x in h.w.iter().chain(&h.b) {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        out
    }

    /// Parses a heads file. Anything inconsistent (wrong magic or version, absurd sizes, a length that does
    /// not match, non-finite weights) is an error, never a panic or an oversized allocation.
    pub fn from_bytes(b: &[u8]) -> Result<MedusaHeads> {
        let bad = |m: &str| Error::Config(format!("medusa heads: {m}"));
        if b.len() < 20 || &b[..8] != MAGIC {
            return Err(bad("not a heads file"));
        }
        let u = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        if u(8) != VERSION {
            return Err(bad("unsupported version"));
        }
        let (dim, n) = (u(12) as usize, u(16) as usize);
        if dim == 0 || dim > MAX_DIM || n == 0 || n > MAX_HEADS {
            return Err(bad("dimension or head count out of range"));
        }
        let per = dim
            .checked_mul(dim)
            .and_then(|d| d.checked_add(dim))
            .ok_or_else(|| bad("size overflows"))?;
        let want = per
            .checked_mul(n)
            .and_then(|t| t.checked_mul(4))
            .and_then(|t| t.checked_add(20))
            .ok_or_else(|| bad("size overflows"))?;
        if b.len() != want {
            return Err(bad("length does not match the header"));
        }
        let mut vals = b[20..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        let mut heads = Vec::with_capacity(n);
        for _ in 0..n {
            let w: Vec<f32> = vals.by_ref().take(dim * dim).collect();
            let bias: Vec<f32> = vals.by_ref().take(dim).collect();
            if w.iter().chain(&bias).any(|x| !x.is_finite()) {
                return Err(bad("non-finite weight"));
            }
            heads.push(Head { w, b: bias });
        }
        Ok(MedusaHeads { dim, heads })
    }
}

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub lr: f32,
    pub epochs: usize,
    pub batch: usize,
    pub seed: u64,
    /// L2 penalty on `W` and `b` (per step, decoupled from the learning rate scale).
    pub weight_decay: f32,
    /// Fraction of the sequences (taken from the end) held out to pick the best epoch. Each head keeps the
    /// weights with the lowest held-out loss, the untrained start included, so training can never leave a
    /// head worse on unseen text than it began. 0 disables it (the last epoch is kept). Ignored with
    /// fewer than 5 sequences.
    pub validation_fraction: f32,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            lr: 0.01,
            epochs: 20,
            batch: 32,
            seed: 1,
            weight_decay: 1e-3,
            validation_fraction: 0.15,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TrainReport {
    /// Mean cross-entropy per head before and after training.
    pub loss_before: Vec<f32>,
    pub loss_after: Vec<f32>,
    /// Fraction of positions where each head's argmax is the right token, before and after.
    pub top1_before: Vec<f32>,
    pub top1_after: Vec<f32>,
    /// The same on the held-out sequences (empty when none were held out).
    pub val_loss_before: Vec<f32>,
    pub val_loss_after: Vec<f32>,
    pub val_top1_before: Vec<f32>,
    pub val_top1_after: Vec<f32>,
    /// The epoch each head's kept weights come from (0 = the untrained start).
    pub best_epoch: Vec<usize>,
    pub samples: usize,
}

/// One training example: the hidden state at a position and the token head `j` must predict from it.
struct Sample {
    h: usize,
    target: u32,
}

/// The model's greedy continuations of `prompts` (the full sequences, prompt included), to train on.
pub fn self_generate(
    model: &Arc<Model>,
    prompts: &[Vec<u32>],
    total_len: usize,
) -> Result<Vec<Vec<u32>>> {
    let mut out = Vec::with_capacity(prompts.len());
    for p in prompts {
        let mut seq = p.clone();
        let mut cache = KvCache::new(&model.cfg, KvFormat::F32);
        let mut logits = model.forward(&seq, &mut cache, Want::Last)?.remove(0);
        while seq.len() < total_len.min(model.cfg.max_seq - 1) {
            let t = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i as u32);
            seq.push(t);
            logits = model.forward(&[t], &mut cache, Want::Last)?.remove(0);
        }
        out.push(seq);
    }
    Ok(out)
}

fn softmax_ce(logits: &[f32], target: usize, grad: &mut [f32]) -> f32 {
    let m = logits.iter().cloned().fold(f32::MIN, f32::max);
    let mut sum = 0f32;
    for (g, l) in grad.iter_mut().zip(logits) {
        *g = (l - m).exp();
        sum += *g;
    }
    grad.iter_mut().for_each(|g| *g /= sum);
    let loss = -(grad[target].max(1e-30)).ln();
    grad[target] -= 1.0;
    loss
}

impl MedusaHeads {
    /// Mean cross-entropy and top-1 accuracy of each head on `sequences` (use text the heads were not
    /// trained on to see how well they generalise).
    pub fn evaluate(&self, model: &Model, sequences: &[Vec<u32>]) -> Result<(Vec<f32>, Vec<f32>)> {
        let (mut loss, mut top1, mut n) = (
            vec![0f32; self.heads.len()],
            vec![0f32; self.heads.len()],
            vec![0usize; self.heads.len()],
        );
        let mut g = vec![0f32; model.cfg.vocab];
        for seq in sequences {
            let hs = model.forward_hidden(seq, &mut KvCache::new(&model.cfg, KvFormat::F32))?;
            for j in 0..self.heads.len() {
                for t in 0..seq.len().saturating_sub(2 + j) {
                    let (f, _) = self.features(j, &hs[t]);
                    let l = model.logits_of_hidden(&f);
                    let target = seq[t + 2 + j] as usize;
                    loss[j] += softmax_ce(&l, target, &mut g);
                    top1[j] += (l
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(i, _)| i)
                        == Some(target)) as u32 as f32;
                    n[j] += 1;
                }
            }
        }
        for j in 0..self.heads.len() {
            loss[j] /= n[j].max(1) as f32;
            top1[j] /= n[j].max(1) as f32;
        }
        Ok((loss, top1))
    }

    /// Trains the heads on `sequences` (token sequences the frozen `model` reads). Head `j` learns to
    /// predict the token `j + 1` positions after the one the model predicts.
    pub fn train(
        &mut self,
        model: &Model,
        sequences: &[Vec<u32>],
        cfg: &TrainConfig,
    ) -> Result<TrainReport> {
        let dim = self.dim;
        if dim != model.cfg.dim {
            return Err(Error::Config(format!(
                "heads are {dim} wide, the model is {}",
                model.cfg.dim
            )));
        }
        let n_val = if sequences.len() >= 5 {
            ((sequences.len() as f32 * cfg.validation_fraction).ceil() as usize)
                .min(sequences.len() / 2)
        } else {
            0
        };
        let (train_seqs, val_seqs) = sequences.split_at(sequences.len() - n_val);
        // hidden states of every position, once: the model is frozen
        let mut hidden: Vec<Vec<f32>> = Vec::new();
        let mut per_head: Vec<Vec<Sample>> = (0..self.heads.len()).map(|_| Vec::new()).collect();
        for seq in train_seqs {
            if seq.len() < 3 {
                continue;
            }
            let hs = model.forward_hidden(seq, &mut KvCache::new(&model.cfg, KvFormat::F32))?;
            let base = hidden.len();
            hidden.extend(hs);
            for (j, samples) in per_head.iter_mut().enumerate() {
                // position t's hidden predicts t+1 (the model); head j predicts t + 2 + j
                for t in 0..seq.len().saturating_sub(2 + j) {
                    samples.push(Sample {
                        h: base + t,
                        target: seq[t + 2 + j],
                    });
                }
            }
        }
        let total: usize = per_head.iter().map(Vec::len).sum();
        if per_head.iter().any(Vec::is_empty) {
            return Err(Error::Config("the sequences are too short to train every head (head j needs sequences longer than j + 2 tokens)".into()));
        }
        let evaluate = |this: &MedusaHeads, per_head: &[Vec<Sample>]| -> (Vec<f32>, Vec<f32>) {
            let (mut loss, mut top1) = (vec![0f32; this.heads.len()], vec![0f32; this.heads.len()]);
            let mut g = vec![0f32; model.cfg.vocab];
            for (j, samples) in per_head.iter().enumerate() {
                for s in samples {
                    let (f, _) = this.features(j, &hidden[s.h]);
                    let l = model.logits_of_hidden(&f);
                    loss[j] += softmax_ce(&l, s.target as usize, &mut g);
                    top1[j] += (l
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(i, _)| i as u32)
                        == Some(s.target)) as u32 as f32;
                }
                let n = samples.len().max(1) as f32;
                loss[j] /= n;
                top1[j] /= n;
            }
            (loss, top1)
        };
        let (loss_before, top1_before) = evaluate(self, &per_head);
        let (val_loss_before, val_top1_before) = if n_val > 0 {
            self.evaluate(model, val_seqs)?
        } else {
            (vec![], vec![])
        };
        let mut best_val = val_loss_before.clone();
        let mut best: Vec<(usize, Head)> = self.heads.iter().map(|h| (0, h.clone())).collect();

        // Adam state per head
        let n_par = dim * dim + dim;
        let mut m: Vec<Vec<f32>> = vec![vec![0.0; n_par]; self.heads.len()];
        let mut v = m.clone();
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let mut step = 0i32;
        let mut rng = cfg.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut logits_grad = vec![0f32; model.cfg.vocab];
        let mut dh = vec![0f32; dim];
        for epoch in 1..=cfg.epochs {
            for samples in per_head.iter_mut() {
                for i in (1..samples.len()).rev() {
                    samples.swap(i, (next() % (i as u64 + 1)) as usize);
                }
            }
            for j in 0..self.heads.len() {
                for batch in per_head[j].chunks(cfg.batch.max(1)) {
                    let mut grad = vec![0f32; n_par];
                    for s in batch {
                        let h = &hidden[s.h];
                        let (f, z) = self.features(j, h);
                        let l = model.logits_of_hidden(&f);
                        softmax_ce(&l, s.target as usize, &mut logits_grad);
                        model.head_backward(&l, &logits_grad, &mut dh);
                        for o in 0..dim {
                            let sg = 1.0 / (1.0 + (-z[o]).exp());
                            let dz = dh[o] * sg * (1.0 + z[o] * (1.0 - sg));
                            grad[dim * dim + o] += dz;
                            grad[o * dim..(o + 1) * dim]
                                .iter_mut()
                                .zip(h)
                                .for_each(|(g, x)| *g += dz * x);
                        }
                    }
                    step += 1;
                    let scale = 1.0 / batch.len() as f32;
                    let (c1, c2) = (1.0 - b1.powi(step), 1.0 - b2.powi(step));
                    let hd = &mut self.heads[j];
                    for (k, g) in grad.iter().enumerate() {
                        let g = g * scale;
                        m[j][k] = b1 * m[j][k] + (1.0 - b1) * g;
                        v[j][k] = b2 * v[j][k] + (1.0 - b2) * g * g;
                        let cur = if k < dim * dim {
                            hd.w[k]
                        } else {
                            hd.b[k - dim * dim]
                        };
                        let upd = cfg.lr
                            * ((m[j][k] / c1) / ((v[j][k] / c2).sqrt() + eps)
                                + cfg.weight_decay * cur);
                        if k < dim * dim {
                            hd.w[k] -= upd
                        } else {
                            hd.b[k - dim * dim] -= upd
                        }
                    }
                }
            }
            if n_val > 0 {
                let (vl, _) = self.evaluate(model, val_seqs)?;
                for j in 0..self.heads.len() {
                    if vl[j] < best_val[j] {
                        best_val[j] = vl[j];
                        best[j] = (epoch, self.heads[j].clone());
                    }
                }
            }
        }
        // (held-out selection happens per epoch above)
        let mut best_epoch = vec![cfg.epochs; self.heads.len()];
        if n_val > 0 {
            for (j, (e, h)) in best.into_iter().enumerate() {
                self.heads[j] = h;
                best_epoch[j] = e;
            }
        }
        let (loss_after, top1_after) = evaluate(self, &per_head);
        let (val_loss_after, val_top1_after) = if n_val > 0 {
            self.evaluate(model, val_seqs)?
        } else {
            (vec![], vec![])
        };
        Ok(TrainReport {
            loss_before,
            loss_after,
            top1_before,
            top1_after,
            val_loss_before,
            val_loss_after,
            val_top1_before,
            val_top1_after,
            best_epoch,
            samples: total,
        })
    }
}
