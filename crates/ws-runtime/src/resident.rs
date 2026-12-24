//! Device-resident decoding: after the prompt's token embedding goes up, a whole layer — norms, projections, rotary
//! embedding, KV store, attention, gated feed-forward, residual adds — runs on the device with activations and the KV
//! cache staying there. Only the final-normed hidden state of the position that needs logits comes back.
//!
//! The decoder is generic over [`DeviceOps`]. [`HostDevice`] is a plain-memory implementation with the host forward
//! pass's own arithmetic; it is the reference the tests compare against and lets the orchestration be checked on any
//! machine. The devices are [`ws_gpu::NativeDevice`] (CUDA or ROCm/HIP; kernels verified on a CPU emulation of the CUDA
//! programming model and by a self-test at device open) and [`ws_gpu::WgpuDevice`] (Vulkan, Metal, DX12; run by the
//! authors on a software Vulkan device). Neither has been run on real GPU hardware by the authors.
//!
//! Scope: dense gated feed-forwards with RMS norms, optional per-head RMS query/key norms, post-norms, sliding
//! windows, logit soft-capping of attention, partial and interleaved rotary embeddings, grouped-query attention.
//! [`ResidentDecoder::unsupported`] says in words why a model is outside it; such a model keeps using the host or
//! matrix-offload path. The KV cache is f32 on the device.

use crate::config::Activation;
use crate::engine::GenParams;
use crate::matrix::Matrix;
use crate::model::{Ffn, Layer, Model};
use crate::ops::{rmsnorm, rmsnorm_plain, softmax};
use crate::sampler::Sampler;
use crate::{Error, Result};
use std::cell::RefCell;
use std::sync::Arc;

/// The operations a resident layer needs. Buffers hold f32 and live where the device keeps them.
pub trait DeviceOps {
    type Buf;
    fn alloc(&self, n: usize) -> Result<Self::Buf>;
    fn upload(&self, data: &[f32]) -> Result<Self::Buf>;
    fn write(&self, buf: &Self::Buf, data: &[f32]) -> Result<()>;
    fn read(&self, buf: &Self::Buf, out: &mut [f32]) -> Result<()>;
    /// `y[b·rows + r] = Σₖ W[r,k]·x[b·cols + k]`.
    fn matmul(&self, m: &Matrix, x: &Self::Buf, y: &Self::Buf, batch: usize) -> Result<()>;
    fn rmsnorm(
        &self,
        x: &Self::Buf,
        w: Option<&Self::Buf>,
        y: &Self::Buf,
        n: usize,
        batch: usize,
        eps: f32,
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn rope(
        &self,
        x: &Self::Buf,
        freqs: &Self::Buf,
        heads: usize,
        head_dim: usize,
        n_pairs: usize,
        pos: usize,
        interleaved: bool,
    ) -> Result<()>;
    fn act_mul(
        &self,
        gate: &Self::Buf,
        up: &Self::Buf,
        out: &Self::Buf,
        n: usize,
        act: Activation,
    ) -> Result<()>;
    fn add(&self, x: &Self::Buf, y: &Self::Buf, n: usize) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn kv_store(
        &self,
        k: &Self::Buf,
        v: &Self::Buf,
        k_cache: &Self::Buf,
        v_cache: &Self::Buf,
        kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        pos: usize,
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn attn_decode(
        &self,
        q: &Self::Buf,
        k_cache: &Self::Buf,
        v_cache: &Self::Buf,
        scores: &Self::Buf,
        out: &Self::Buf,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        start: usize,
        len: usize,
        scale: f32,
        softcap: f32,
    ) -> Result<()>;
}

fn gpu_err(e: ws_gpu::Error) -> Error {
    Error::Config(format!("GPU: {e}"))
}

fn gpu_act(a: Activation) -> Result<ws_gpu::Act> {
    match a {
        Activation::Silu => Ok(ws_gpu::Act::Silu),
        Activation::GeluTanh => Ok(ws_gpu::Act::GeluTanh),
        Activation::Gelu => Ok(ws_gpu::Act::GeluExact),
        Activation::Relu | Activation::ReluSquared => Err(Error::Config(
            "a ReLU gate has no device kernel".to_string(),
        )),
    }
}

impl DeviceOps for Arc<ws_gpu::NativeDevice> {
    type Buf = ws_gpu::DevBuf;
    fn alloc(&self, n: usize) -> Result<Self::Buf> {
        self.alloc_f32(n).map_err(gpu_err)
    }
    fn upload(&self, data: &[f32]) -> Result<Self::Buf> {
        self.upload_f32(data).map_err(gpu_err)
    }
    fn write(&self, buf: &Self::Buf, data: &[f32]) -> Result<()> {
        buf.write(data).map_err(gpu_err)
    }
    fn read(&self, buf: &Self::Buf, out: &mut [f32]) -> Result<()> {
        buf.read(out).map_err(gpu_err)
    }
    fn matmul(&self, m: &Matrix, x: &Self::Buf, y: &Self::Buf, batch: usize) -> Result<()> {
        let g = m
            .device_matrix()
            .ok_or_else(|| Error::Config("a weight matrix is not resident on the device".into()))?;
        g.matmul_dev(x, y, batch).map_err(gpu_err)
    }
    fn rmsnorm(
        &self,
        x: &Self::Buf,
        w: Option<&Self::Buf>,
        y: &Self::Buf,
        n: usize,
        batch: usize,
        eps: f32,
    ) -> Result<()> {
        ws_gpu::NativeDevice::rmsnorm(self, x, w, y, n, batch, eps).map_err(gpu_err)
    }
    fn rope(
        &self,
        x: &Self::Buf,
        freqs: &Self::Buf,
        heads: usize,
        head_dim: usize,
        n_pairs: usize,
        pos: usize,
        interleaved: bool,
    ) -> Result<()> {
        ws_gpu::NativeDevice::rope(self, x, freqs, heads, head_dim, n_pairs, pos, interleaved)
            .map_err(gpu_err)
    }
    fn act_mul(
        &self,
        gate: &Self::Buf,
        up: &Self::Buf,
        out: &Self::Buf,
        n: usize,
        act: Activation,
    ) -> Result<()> {
        ws_gpu::NativeDevice::act_mul(self, gate, up, out, n, gpu_act(act)?).map_err(gpu_err)
    }
    fn add(&self, x: &Self::Buf, y: &Self::Buf, n: usize) -> Result<()> {
        ws_gpu::NativeDevice::add(self, x, y, n).map_err(gpu_err)
    }
    fn kv_store(
        &self,
        k: &Self::Buf,
        v: &Self::Buf,
        k_cache: &Self::Buf,
        v_cache: &Self::Buf,
        kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        pos: usize,
    ) -> Result<()> {
        ws_gpu::NativeDevice::kv_store(
            self, k, v, k_cache, v_cache, kv_heads, head_dim, max_seq, pos,
        )
        .map_err(gpu_err)
    }
    fn attn_decode(
        &self,
        q: &Self::Buf,
        k_cache: &Self::Buf,
        v_cache: &Self::Buf,
        scores: &Self::Buf,
        out: &Self::Buf,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        start: usize,
        len: usize,
        scale: f32,
        softcap: f32,
    ) -> Result<()> {
        ws_gpu::NativeDevice::attn_decode(
            self, q, k_cache, v_cache, scores, out, heads, kv_heads, head_dim, max_seq, start, len,
            scale, softcap,
        )
        .map_err(gpu_err)
    }
}

impl DeviceOps for Arc<ws_gpu::WgpuDevice> {
    type Buf = ws_gpu::WgpuBuf;
    fn alloc(&self, n: usize) -> Result<Self::Buf> {
        self.alloc_f32(n).map_err(gpu_err)
    }
    fn upload(&self, data: &[f32]) -> Result<Self::Buf> {
        self.upload_f32(data).map_err(gpu_err)
    }
    fn write(&self, buf: &Self::Buf, data: &[f32]) -> Result<()> {
        buf.write(data).map_err(gpu_err)
    }
    fn read(&self, buf: &Self::Buf, out: &mut [f32]) -> Result<()> {
        buf.read(out).map_err(gpu_err)
    }
    fn matmul(&self, m: &Matrix, x: &Self::Buf, y: &Self::Buf, batch: usize) -> Result<()> {
        let g = m
            .device_matrix()
            .ok_or_else(|| Error::Config("a weight matrix is not resident on the device".into()))?;
        g.matmul_wgpu(x, y, batch).map_err(gpu_err)
    }
    fn rmsnorm(
        &self,
        x: &Self::Buf,
        w: Option<&Self::Buf>,
        y: &Self::Buf,
        n: usize,
        batch: usize,
        eps: f32,
    ) -> Result<()> {
        ws_gpu::WgpuDevice::rmsnorm(self, x, w, y, n, batch, eps).map_err(gpu_err)
    }
    fn rope(
        &self,
        x: &Self::Buf,
        freqs: &Self::Buf,
        heads: usize,
        head_dim: usize,
        n_pairs: usize,
        pos: usize,
        interleaved: bool,
    ) -> Result<()> {
        ws_gpu::WgpuDevice::rope(self, x, freqs, heads, head_dim, n_pairs, pos, interleaved)
            .map_err(gpu_err)
    }
    fn act_mul(
        &self,
        gate: &Self::Buf,
        up: &Self::Buf,
        out: &Self::Buf,
        n: usize,
        act: Activation,
    ) -> Result<()> {
        ws_gpu::WgpuDevice::act_mul(self, gate, up, out, n, gpu_act(act)?).map_err(gpu_err)
    }
    fn add(&self, x: &Self::Buf, y: &Self::Buf, n: usize) -> Result<()> {
        ws_gpu::WgpuDevice::add(self, x, y, n).map_err(gpu_err)
    }
    fn kv_store(
        &self,
        k: &Self::Buf,
        v: &Self::Buf,
        k_cache: &Self::Buf,
        v_cache: &Self::Buf,
        kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        pos: usize,
    ) -> Result<()> {
        ws_gpu::WgpuDevice::kv_store(
            self, k, v, k_cache, v_cache, kv_heads, head_dim, max_seq, pos,
        )
        .map_err(gpu_err)
    }
    fn attn_decode(
        &self,
        q: &Self::Buf,
        k_cache: &Self::Buf,
        v_cache: &Self::Buf,
        scores: &Self::Buf,
        out: &Self::Buf,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        start: usize,
        len: usize,
        scale: f32,
        softcap: f32,
    ) -> Result<()> {
        ws_gpu::WgpuDevice::attn_decode(
            self, q, k_cache, v_cache, scores, out, heads, kv_heads, head_dim, max_seq, start, len,
            scale, softcap,
        )
        .map_err(gpu_err)
    }
}

/// Host memory standing in for a device: the reference implementation of [`DeviceOps`].
pub struct HostDevice {
    pub threads: usize,
}

impl HostDevice {
    pub fn new(threads: usize) -> HostDevice {
        HostDevice {
            threads: threads.max(1),
        }
    }
}

type HostBuf = RefCell<Vec<f32>>;

impl DeviceOps for HostDevice {
    type Buf = HostBuf;
    fn alloc(&self, n: usize) -> Result<HostBuf> {
        Ok(RefCell::new(vec![0.0; n]))
    }
    fn upload(&self, data: &[f32]) -> Result<HostBuf> {
        Ok(RefCell::new(data.to_vec()))
    }
    fn write(&self, buf: &HostBuf, data: &[f32]) -> Result<()> {
        let mut b = buf.borrow_mut();
        if b.len() != data.len() {
            return Err(Error::Config("host buffer size mismatch".into()));
        }
        b.copy_from_slice(data);
        Ok(())
    }
    fn read(&self, buf: &HostBuf, out: &mut [f32]) -> Result<()> {
        out.copy_from_slice(&buf.borrow());
        Ok(())
    }
    fn matmul(&self, m: &Matrix, x: &HostBuf, y: &HostBuf, batch: usize) -> Result<()> {
        m.matmul(&x.borrow(), batch, &mut y.borrow_mut(), self.threads);
        Ok(())
    }
    fn rmsnorm(
        &self,
        x: &HostBuf,
        w: Option<&HostBuf>,
        y: &HostBuf,
        n: usize,
        batch: usize,
        eps: f32,
    ) -> Result<()> {
        let src = x.borrow().clone();
        let mut dst = vec![0.0; n * batch];
        for b in 0..batch {
            let (xi, yi) = (&src[b * n..(b + 1) * n], &mut dst[b * n..(b + 1) * n]);
            match w {
                Some(w) => rmsnorm(yi, xi, &w.borrow(), eps),
                None => rmsnorm_plain(yi, xi, eps),
            }
        }
        y.borrow_mut().copy_from_slice(&dst);
        Ok(())
    }
    fn rope(
        &self,
        x: &HostBuf,
        freqs: &HostBuf,
        heads: usize,
        head_dim: usize,
        _n_pairs: usize,
        pos: usize,
        interleaved: bool,
    ) -> Result<()> {
        crate::ops::rope(
            &mut x.borrow_mut(),
            heads,
            head_dim,
            pos,
            &freqs.borrow(),
            interleaved,
        );
        Ok(())
    }
    fn act_mul(
        &self,
        gate: &HostBuf,
        up: &HostBuf,
        out: &HostBuf,
        n: usize,
        act: Activation,
    ) -> Result<()> {
        let (g, u) = (gate.borrow().clone(), up.borrow().clone());
        let mut o = out.borrow_mut();
        for i in 0..n {
            let mut t = [g[i]];
            crate::model::activate_pub(act, &mut t, &[u[i]]);
            o[i] = t[0];
        }
        Ok(())
    }
    fn add(&self, x: &HostBuf, y: &HostBuf, n: usize) -> Result<()> {
        let yv = y.borrow().clone();
        x.borrow_mut()[..n]
            .iter_mut()
            .zip(&yv)
            .for_each(|(a, b)| *a += b);
        Ok(())
    }
    fn kv_store(
        &self,
        k: &HostBuf,
        v: &HostBuf,
        k_cache: &HostBuf,
        v_cache: &HostBuf,
        kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        pos: usize,
    ) -> Result<()> {
        let (k, v) = (k.borrow(), v.borrow());
        let (mut kc, mut vc) = (k_cache.borrow_mut(), v_cache.borrow_mut());
        for h in 0..kv_heads {
            let at = (h * max_seq + pos) * head_dim;
            kc[at..at + head_dim].copy_from_slice(&k[h * head_dim..(h + 1) * head_dim]);
            vc[at..at + head_dim].copy_from_slice(&v[h * head_dim..(h + 1) * head_dim]);
        }
        Ok(())
    }
    fn attn_decode(
        &self,
        q: &HostBuf,
        k_cache: &HostBuf,
        v_cache: &HostBuf,
        _scores: &HostBuf,
        out: &HostBuf,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        start: usize,
        len: usize,
        scale: f32,
        softcap: f32,
    ) -> Result<()> {
        let (q, kc, vc) = (q.borrow(), k_cache.borrow(), v_cache.borrow());
        let mut o = out.borrow_mut();
        let group = heads / kv_heads;
        for h in 0..heads {
            let kvh = h / group;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let mut sc: Vec<f32> = (start..len)
                .map(|t| {
                    let at = (kvh * max_seq + t) * head_dim;
                    let raw = crate::ops::dot(qh, &kc[at..at + head_dim]) * scale;
                    if softcap > 0.0 {
                        softcap * (raw / softcap).tanh()
                    } else {
                        raw
                    }
                })
                .collect();
            softmax(&mut sc);
            let oh = &mut o[h * head_dim..(h + 1) * head_dim];
            oh.fill(0.0);
            for (i, w) in sc.iter().enumerate() {
                let at = (kvh * max_seq + start + i) * head_dim;
                oh.iter_mut()
                    .zip(&vc[at..at + head_dim])
                    .for_each(|(a, x)| *a += w * x);
            }
        }
        Ok(())
    }
}

struct LayerBufs<B> {
    attn_norm: B,
    ffn_norm: B,
    post_attn: Option<B>,
    post_ffn: Option<B>,
    q_norm: Option<B>,
    k_norm: Option<B>,
    k_cache: B,
    v_cache: B,
    freqs: usize, // 0 global, 1 local
    rotary: bool,
    local: bool,
}

/// One sequence decoding on a device.
pub struct ResidentDecoder<D: DeviceOps> {
    model: Arc<Model>,
    dev: D,
    layers: Vec<Arc<Layer>>,
    bufs: Vec<LayerBufs<D::Buf>>,
    freqs: [D::Buf; 2],
    pairs: [usize; 2],
    x: D::Buf,
    xb: D::Buf,
    q: D::Buf,
    k: D::Buf,
    v: D::Buf,
    att: D::Buf,
    gate: D::Buf,
    up: D::Buf,
    scores: D::Buf,
    final_norm: D::Buf,
    max_seq: usize,
    pos: usize,
}

impl<D: DeviceOps> ResidentDecoder<D> {
    /// Why `model` cannot run resident, or `None` when it can (the matrices' placement is checked by [`Self::new`]).
    pub fn unsupported(model: &Model) -> Option<String> {
        let c = &model.cfg;
        let a = &c.arch;
        let no = |why: &str| Some(why.to_string());
        if a.layer_norm || a.no_pre_norm {
            return no("LayerNorm / norm-free blocks");
        }
        if a.norm_weightless || a.plain_mlp || a.gated_attention {
            return no("weight-less norms, an ungated feed-forward or an attention gate");
        }
        if a.mla.is_some() {
            return no("latent attention");
        }
        if a.parallel_residual {
            return no("parallel residual blocks");
        }
        if a.embed_norm {
            return no("a norm on the embeddings");
        }
        if a.clip_qkv.is_some() || a.q_scale.is_some() || a.qk_norm_full || a.qk_norm_heads {
            return no("query/key clipping, scaling or non-RMS query/key norms");
        }
        if a.qk_norm_rotated || a.q_growth.is_some() {
            return no("query/key norms after the rotation or queries that grow with the position");
        }
        if a.qk_layernorm_shared {
            return no("shared LayerNorm on queries and keys");
        }
        if a.residual_scale.is_some_and(|r| r != 1.0) {
            return no("a residual scale");
        }
        if matches!(a.activation, Activation::Relu | Activation::ReluSquared) {
            return no("a ReLU gate");
        }
        if a.sub_norms || a.bits.is_some() {
            return no("BitNet layers");
        }
        if model.skip_first_attn_norm || model.raw_output {
            return no("an EAGLE draft layer");
        }
        if model.rope_tables().2 != 1.0 {
            return no("a rotary attention scale (LongRoPE)");
        }
        if model.experts.is_some() {
            return no("a mixture of experts");
        }
        None
    }

    /// Builds a decoder holding `max_seq` positions (clamped to the model's context) on `dev`.
    pub fn new(model: Arc<Model>, dev: D, max_seq: usize) -> Result<ResidentDecoder<D>> {
        if let Some(why) = Self::unsupported(&model) {
            return Err(Error::Config(format!(
                "this model cannot run device-resident: {why}"
            )));
        }
        let c = model.cfg.clone();
        let max_seq = max_seq.min(c.max_seq).max(1);
        let (dim, qd, kvd) = (c.dim, c.q_dim(), c.kv_dim());
        let (fg, fl, _) = model.rope_tables();
        let freqs = [dev.upload(fg)?, dev.upload(fl)?];
        let pairs = [fg.len(), fl.len()];
        let mut layers = Vec::new();
        let mut bufs = Vec::new();
        for li in 0..model.source.count() {
            let layer = model.source.get(li)?;
            let l = &*layer;
            if l.attn_norm_bias.is_some()
                || l.ffn_norm_bias.is_some()
                || l.bo.is_some()
                || l.bq.is_some()
                || l.bk.is_some()
                || l.bv.is_some()
                || l.b_up.is_some()
                || l.b_down.is_some()
                || l.attn_gate.is_some()
                || l.q_norm_bias.is_some()
                || l.k_norm_bias.is_some()
            {
                return Err(Error::Config(format!(
                    "layer {li} has biases or an attention gate; it cannot run device-resident"
                )));
            }
            let Ffn::Dense { .. } = &l.ffn else {
                return Err(Error::Config(format!(
                    "layer {li} does not have a dense gated feed-forward"
                )));
            };
            let local = c.arch.is_local(li);
            bufs.push(LayerBufs {
                attn_norm: dev.upload(&l.attn_norm)?,
                ffn_norm: dev.upload(&l.ffn_norm)?,
                post_attn: l
                    .post_attn_norm
                    .as_deref()
                    .map(|w| dev.upload(w))
                    .transpose()?,
                post_ffn: l
                    .post_ffn_norm
                    .as_deref()
                    .map(|w| dev.upload(w))
                    .transpose()?,
                q_norm: l.q_norm.as_deref().map(|w| dev.upload(w)).transpose()?,
                k_norm: l.k_norm.as_deref().map(|w| dev.upload(w)).transpose()?,
                k_cache: dev.alloc(c.kv_heads * max_seq * c.head_dim)?,
                v_cache: dev.alloc(c.kv_heads * max_seq * c.head_dim)?,
                freqs: usize::from(local),
                rotary: c
                    .arch
                    .rope_layers
                    .as_ref()
                    .is_none_or(|r| r.get(li).copied().unwrap_or(true)),
                local,
            });
            layers.push(layer);
        }
        Ok(ResidentDecoder {
            final_norm: dev.upload(&model.final_norm)?,
            x: dev.alloc(dim)?,
            xb: dev.alloc(dim)?,
            q: dev.alloc(qd)?,
            k: dev.alloc(kvd)?,
            v: dev.alloc(kvd)?,
            att: dev.alloc(qd)?,
            gate: dev.alloc(c.ffn)?,
            up: dev.alloc(c.ffn)?,
            scores: dev.alloc(c.heads * max_seq)?,
            freqs,
            pairs,
            model,
            dev,
            layers,
            bufs,
            max_seq,
            pos: 0,
        })
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn capacity(&self) -> usize {
        self.max_seq
    }

    /// Forgets the sequence; the next token is position 0.
    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Rewinds to `len` positions (a prefix of what was decoded).
    pub fn truncate(&mut self, len: usize) {
        self.pos = self.pos.min(len);
    }

    /// Runs one token through every layer at the next position. Returns the final-normed hidden state when
    /// `want_hidden`, so prompt tokens whose logits nobody reads skip the read-back and the output head.
    fn step(&mut self, token: u32, want_hidden: bool) -> Result<Option<Vec<f32>>> {
        let m = Arc::clone(&self.model);
        let c = &m.cfg;
        if self.pos >= self.max_seq {
            return Err(Error::Context(format!(
                "context is full ({} positions)",
                self.pos
            )));
        }
        if token as usize >= c.vocab && token < crate::vision::IMAGE_BASE {
            return Err(Error::Context(format!(
                "token {token} is outside the vocabulary of {}",
                c.vocab
            )));
        }
        let (dim, qd, hd) = (c.dim, c.q_dim(), c.head_dim);
        let pos = self.pos;
        let mut emb = vec![0f32; dim];
        m.embed_token(token, &mut emb);
        self.dev.write(&self.x, &emb)?;
        let scale = c.arch.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt());
        let softcap = c.arch.attn_softcap.unwrap_or(0.0);
        let post_eps = c.arch.post_norm_eps.unwrap_or(c.norm_eps);
        let d = &self.dev;
        for (li, (layer, b)) in self.layers.iter().zip(&self.bufs).enumerate() {
            let _ = li;
            let l = &**layer;
            d.rmsnorm(&self.x, Some(&b.attn_norm), &self.xb, dim, 1, c.norm_eps)?;
            d.matmul(&l.wq, &self.xb, &self.q, 1)?;
            d.matmul(&l.wk, &self.xb, &self.k, 1)?;
            d.matmul(&l.wv, &self.xb, &self.v, 1)?;
            if let (Some(qn), Some(kn)) = (&b.q_norm, &b.k_norm) {
                d.rmsnorm(&self.q, Some(qn), &self.q, hd, c.heads, c.norm_eps)?;
                d.rmsnorm(&self.k, Some(kn), &self.k, hd, c.kv_heads, c.norm_eps)?;
            }
            if c.arch.qk_plain_norm {
                d.rmsnorm(&self.q, None, &self.q, hd, c.heads, c.norm_eps)?;
                d.rmsnorm(&self.k, None, &self.k, hd, c.kv_heads, c.norm_eps)?;
            }
            if b.rotary {
                let f = &self.freqs[b.freqs];
                let np = self.pairs[b.freqs];
                d.rope(&self.q, f, c.heads, hd, np, pos, c.rope_interleaved)?;
                d.rope(&self.k, f, c.kv_heads, hd, np, pos, c.rope_interleaved)?;
            }
            d.kv_store(
                &self.k,
                &self.v,
                &b.k_cache,
                &b.v_cache,
                c.kv_heads,
                hd,
                self.max_seq,
                pos,
            )?;
            let start = match (b.local, c.arch.sliding_window) {
                (true, Some(w)) => (pos + 1).saturating_sub(w),
                _ => 0,
            };
            d.attn_decode(
                &self.q,
                &b.k_cache,
                &b.v_cache,
                &self.scores,
                &self.att,
                c.heads,
                c.kv_heads,
                hd,
                self.max_seq,
                start,
                pos + 1,
                scale,
                softcap,
            )?;
            d.matmul(&l.wo, &self.att, &self.xb, 1)?;
            if let Some(pn) = &b.post_attn {
                d.rmsnorm(&self.xb, Some(pn), &self.xb, dim, 1, post_eps)?;
            }
            d.add(&self.x, &self.xb, dim)?;
            d.rmsnorm(&self.x, Some(&b.ffn_norm), &self.xb, dim, 1, c.norm_eps)?;
            let Ffn::Dense { gate, up, down } = &l.ffn else {
                unreachable!("checked when the decoder was built");
            };
            d.matmul(gate, &self.xb, &self.gate, 1)?;
            d.matmul(up, &self.xb, &self.up, 1)?;
            d.act_mul(&self.gate, &self.up, &self.gate, c.ffn, c.arch.activation)?;
            d.matmul(down, &self.gate, &self.xb, 1)?;
            if let Some(pn) = &b.post_ffn {
                d.rmsnorm(&self.xb, Some(pn), &self.xb, dim, 1, post_eps)?;
            }
            d.add(&self.x, &self.xb, dim)?;
        }
        self.pos += 1;
        if !want_hidden {
            return Ok(None);
        }
        d.rmsnorm(
            &self.x,
            Some(&self.final_norm),
            &self.xb,
            dim,
            1,
            c.norm_eps,
        )?;
        let mut normed = vec![0f32; dim];
        d.read(&self.xb, &mut normed)?;
        let _ = qd;
        Ok(Some(normed))
    }

    /// Runs `tokens` (appending to the sequence) and returns the logits after the last one.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let Some((last, rest)) = tokens.split_last() else {
            return Err(Error::Context("no tokens to run".into()));
        };
        for t in rest {
            self.step(*t, false)?;
        }
        let normed = self
            .step(*last, true)?
            .expect("the hidden state was asked for");
        Ok(self.model.apply_head(&normed, 1))
    }

    /// Plain autoregressive generation with a per-token callback (see `Engine::generate_streaming`).
    /// The sequence starts from nothing: a prompt that extends the previous one by whole tokens reuses its prefix.
    pub fn generate_streaming(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        sampler: &mut Sampler,
        history: &mut Vec<u32>,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        if prompt.is_empty() {
            return Err(Error::Context(
                "the prompt must contain at least one token".into(),
            ));
        }
        let common = history
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count()
            .min(prompt.len() - 1)
            .min(self.pos);
        self.truncate(common);
        for t in &prompt[common..prompt.len() - 1] {
            self.step(*t, false)?;
        }
        *history = prompt.to_vec();
        let mut out = Vec::new();
        while out.len() < params.max_new && self.pos < self.max_seq {
            let pending = *history.last().expect("non-empty");
            let normed = self.step(pending, true)?.expect("asked for");
            let logits = self.model.apply_head(&normed, 1);
            let t = sampler.sample(&logits, history);
            history.push(t);
            out.push(t);
            if params.stop.contains(&t) || !on_token(t) {
                break;
            }
        }
        Ok(out)
    }
}
