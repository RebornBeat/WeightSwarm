//! Device-resident layer operations (CUDA and ROCm/HIP): activations live in device buffers between operations, so a whole
//! transformer layer (norm, projections, rotary embedding, KV-cache store, attention, gated MLP, residual) runs without a host
//! round trip per matrix product. The kernels are the ones in `kernels.cu`; their arithmetic is checked against a double
//! precision reference on the CPU by `tests/host_kernels.cpp`, and every opening of a device runs [`NativeGpu::layer_self_test`]
//! so a driver or compiler problem is reported instead of trusted. Nothing here has run on a real device yet.

use std::ffi::c_void;
use std::sync::Arc;

use super::{NativeGpu, NativeMatrix};
use crate::{Error, Result};

/// Names of the layer kernels, looked up when the module is loaded.
pub(super) const LAYER_KERNELS: [&str; 6] = [
    "rmsnorm_rows",
    "rope_heads",
    "act_mul",
    "add_inplace",
    "kv_store",
    "attn_decode",
];

/// Which gated activation `act_mul` applies to the gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Silu,
    GeluTanh,
    GeluExact,
}

/// A device buffer of `f32`, freed on drop.
pub struct DevBuf {
    gpu: Arc<NativeGpu>,
    ptr: u64,
    len: usize,
}

impl std::fmt::Debug for DevBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DevBuf({} f32)", self.len)
    }
}

impl DevBuf {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Copies `data` (at most `len` floats) into the start of the buffer.
    pub fn write(&self, data: &[f32]) -> Result<()> {
        if data.len() > self.len {
            return Err(Error::Shape(format!(
                "writing {} floats into a buffer of {}",
                data.len(),
                self.len
            )));
        }
        if data.is_empty() {
            return Ok(());
        }
        let _io = self.gpu.io.lock().unwrap_or_else(|p| p.into_inner());
        self.gpu.bind()?;
        // SAFETY: the buffer holds at least `data.len()` floats.
        self.gpu.drv.check("buffer write", unsafe {
            (self.gpu.drv.htod)(self.ptr, data.as_ptr() as *const c_void, data.len() * 4)
        })
    }

    /// Copies the first `out.len()` floats of the buffer into `out` (after all queued work has finished).
    pub fn read(&self, out: &mut [f32]) -> Result<()> {
        if out.len() > self.len {
            return Err(Error::Shape(format!(
                "reading {} floats from a buffer of {}",
                out.len(),
                self.len
            )));
        }
        if out.is_empty() {
            return Ok(());
        }
        let _io = self.gpu.io.lock().unwrap_or_else(|p| p.into_inner());
        self.gpu.bind()?;
        // SAFETY: waits for queued launches, then copies `out.len()` floats the buffer holds.
        unsafe {
            self.gpu.drv.check("synchronise", (self.gpu.drv.sync)())?;
            self.gpu.drv.check(
                "buffer read",
                (self.gpu.drv.dtoh)(out.as_mut_ptr() as *mut c_void, self.ptr, out.len() * 4),
            )
        }
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if self.ptr != 0 && self.gpu.bind().is_ok() {
            // SAFETY: allocated by `NativeGpu::alloc_f32` and not freed elsewhere.
            unsafe { (self.gpu.drv.mem_free)(self.ptr) };
        }
    }
}

enum Arg {
    P(u64),
    U(u32),
    F(f32),
}

impl NativeGpu {
    /// A zero-initialised device buffer of `n` floats.
    pub fn alloc_f32(self: &Arc<Self>, n: usize) -> Result<DevBuf> {
        let _io = self.io.lock().unwrap_or_else(|p| p.into_inner());
        self.bind()?;
        let ptr = self.alloc(n * 4)?;
        let zeros = vec![0u8; n * 4];
        if n > 0 {
            // SAFETY: the allocation holds `n * 4` bytes.
            self.drv.check("buffer clear", unsafe {
                (self.drv.htod)(ptr, zeros.as_ptr() as *const c_void, zeros.len())
            })?;
        }
        Ok(DevBuf {
            gpu: self.clone(),
            ptr,
            len: n,
        })
    }

    /// A device buffer holding `data`.
    pub fn upload_f32(self: &Arc<Self>, data: &[f32]) -> Result<DevBuf> {
        let b = self.alloc_f32(data.len())?;
        b.write(data)?;
        Ok(b)
    }

    fn layer_func(&self, name: &str) -> Result<usize> {
        self.layer_funcs
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, f)| *f)
            .ok_or_else(|| Error::Device(format!("kernel {name} was not loaded")))
    }

    /// Launches `name` on the default stream (device work runs in issue order, so successive layer operations need no events).
    fn launch_layer(&self, name: &str, grid: u32, args: &[Arg]) -> Result<()> {
        let f = self.layer_func(name)? as *mut c_void;
        let mut vals: Vec<[u8; 8]> = args
            .iter()
            .map(|a| {
                let mut b = [0u8; 8];
                match a {
                    Arg::P(p) => b.copy_from_slice(&p.to_ne_bytes()),
                    Arg::U(u) => b[..4].copy_from_slice(&u.to_ne_bytes()),
                    Arg::F(x) => b[..4].copy_from_slice(&x.to_ne_bytes()),
                }
                b
            })
            .collect();
        let mut params: Vec<*mut c_void> = vals
            .iter_mut()
            .map(|b| b.as_mut_ptr() as *mut c_void)
            .collect();
        let _io = self.io.lock().unwrap_or_else(|p| p.into_inner());
        self.bind()?;
        // SAFETY: `params` points at one correctly sized, live value per kernel argument, in the kernel's order.
        self.drv.check(&format!("launch of {name}"), unsafe {
            (self.drv.launch)(
                f,
                grid.max(1),
                1,
                1,
                128,
                1,
                1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        })
    }

    /// `y[b] = rmsnorm(x[b]) * w` for `batch` rows of `n` floats (`w` may be absent for a norm without a learned weight).
    /// `x` and `y` may be the same buffer.
    pub fn rmsnorm(
        &self,
        x: &DevBuf,
        w: Option<&DevBuf>,
        y: &DevBuf,
        n: usize,
        batch: usize,
        eps: f32,
    ) -> Result<()> {
        check_len("rmsnorm input", x, n * batch)?;
        check_len("rmsnorm output", y, n * batch)?;
        if let Some(w) = w {
            check_len("rmsnorm weight", w, n)?;
        }
        self.launch_layer(
            "rmsnorm_rows",
            batch as u32,
            &[
                Arg::P(x.ptr),
                Arg::P(w.map_or(x.ptr, |w| w.ptr)),
                Arg::P(y.ptr),
                Arg::U(n as u32),
                Arg::F(eps),
                Arg::U(w.is_some() as u32),
            ],
        )
    }

    /// Rotates `heads` heads of `head_dim` in `x` to position `pos`; `freqs` holds one rate per rotated pair.
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        x: &DevBuf,
        freqs: &DevBuf,
        heads: usize,
        head_dim: usize,
        n_pairs: usize,
        pos: usize,
        interleaved: bool,
    ) -> Result<()> {
        check_len("rope input", x, heads * head_dim)?;
        check_len("rope frequencies", freqs, n_pairs)?;
        self.launch_layer(
            "rope_heads",
            heads as u32,
            &[
                Arg::P(x.ptr),
                Arg::P(freqs.ptr),
                Arg::U(head_dim as u32),
                Arg::U(n_pairs as u32),
                Arg::U(pos as u32),
                Arg::U(interleaved as u32),
            ],
        )
    }

    /// `out = act(gate) * up` over `n` floats.
    pub fn act_mul(
        &self,
        gate: &DevBuf,
        up: &DevBuf,
        out: &DevBuf,
        n: usize,
        act: Act,
    ) -> Result<()> {
        for (what, b) in [("gate", gate), ("up", up), ("out", out)] {
            check_len(what, b, n)?;
        }
        self.launch_layer(
            "act_mul",
            n.div_ceil(128) as u32,
            &[
                Arg::P(gate.ptr),
                Arg::P(up.ptr),
                Arg::P(out.ptr),
                Arg::U(n as u32),
                Arg::U(match act {
                    Act::Silu => 0,
                    Act::GeluTanh => 1,
                    Act::GeluExact => 2,
                }),
            ],
        )
    }

    /// `x += y` over `n` floats (the residual connection).
    pub fn add(&self, x: &DevBuf, y: &DevBuf, n: usize) -> Result<()> {
        check_len("add x", x, n)?;
        check_len("add y", y, n)?;
        self.launch_layer(
            "add_inplace",
            n.div_ceil(128) as u32,
            &[Arg::P(x.ptr), Arg::P(y.ptr), Arg::U(n as u32)],
        )
    }

    /// Stores one position of K and V into caches laid out `[kv_head][max_seq][head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_store(
        &self,
        k: &DevBuf,
        v: &DevBuf,
        k_cache: &DevBuf,
        v_cache: &DevBuf,
        kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        pos: usize,
    ) -> Result<()> {
        if pos >= max_seq {
            return Err(Error::Shape(format!(
                "position {pos} is outside a cache of {max_seq}"
            )));
        }
        check_len("k", k, kv_heads * head_dim)?;
        check_len("v", v, kv_heads * head_dim)?;
        check_len("k cache", k_cache, kv_heads * max_seq * head_dim)?;
        check_len("v cache", v_cache, kv_heads * max_seq * head_dim)?;
        self.launch_layer(
            "kv_store",
            kv_heads as u32,
            &[
                Arg::P(k.ptr),
                Arg::P(v.ptr),
                Arg::P(k_cache.ptr),
                Arg::P(v_cache.ptr),
                Arg::U(head_dim as u32),
                Arg::U(max_seq as u32),
                Arg::U(pos as u32),
            ],
        )
    }

    /// Attention of one query token over cache positions `[start, len)` (grouped-query when `heads > kv_heads`).
    /// `scores` is scratch of `heads * max_seq` floats. `softcap` of 0 means none.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode(
        &self,
        q: &DevBuf,
        k_cache: &DevBuf,
        v_cache: &DevBuf,
        scores: &DevBuf,
        out: &DevBuf,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        start: usize,
        len: usize,
        scale: f32,
        softcap: f32,
    ) -> Result<()> {
        if kv_heads == 0 || !heads.is_multiple_of(kv_heads) || len > max_seq || start >= len {
            return Err(Error::Shape(format!(
                "attention over [{start}, {len}) with {heads} heads on {kv_heads} kv heads and room for {max_seq}"
            )));
        }
        check_len("q", q, heads * head_dim)?;
        check_len("out", out, heads * head_dim)?;
        check_len("k cache", k_cache, kv_heads * max_seq * head_dim)?;
        check_len("v cache", v_cache, kv_heads * max_seq * head_dim)?;
        check_len("scores", scores, heads * max_seq)?;
        self.launch_layer(
            "attn_decode",
            heads as u32,
            &[
                Arg::P(q.ptr),
                Arg::P(k_cache.ptr),
                Arg::P(v_cache.ptr),
                Arg::P(scores.ptr),
                Arg::P(out.ptr),
                Arg::U(heads as u32),
                Arg::U(kv_heads as u32),
                Arg::U(head_dim as u32),
                Arg::U(max_seq as u32),
                Arg::U(start as u32),
                Arg::U(len as u32),
                Arg::F(scale),
                Arg::F(softcap),
            ],
        )
    }

    /// Runs every layer kernel on small inputs and compares with a double-precision CPU computation. Called when a device is opened.
    pub(super) fn layer_self_test(self: &Arc<Self>) -> Result<()> {
        let rnd = |s: u64| -> f32 {
            ((s.wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407)
                >> 40) as f32
                / (1u64 << 24) as f32)
                - 0.5
        };
        let fail = |what: &str, worst: f64, scale: f64| {
            Err(Error::Device(format!(
                "{} layer self-test failed in {what}: worst error {worst} against scale {scale}",
                self.drv.flavor.name()
            )))
        };
        let close = |got: &[f32], want: &[f64]| -> Option<(f64, f64)> {
            let scale = want.iter().fold(1e-6f64, |m, v| m.max(v.abs()));
            let worst = got
                .iter()
                .zip(want)
                .fold(0f64, |m, (a, b)| m.max((*a as f64 - b).abs()));
            (worst.is_nan() || worst > scale * 1e-3).then_some((worst, scale))
        };
        // rmsnorm
        let (n, batch) = (300usize, 2usize);
        let x: Vec<f32> = (0..n * batch).map(|i| rnd(i as u64 + 1) * 4.0).collect();
        let w: Vec<f32> = (0..n).map(|i| rnd(i as u64 + 777) + 1.0).collect();
        let (dx, dw, dy) = (
            self.upload_f32(&x)?,
            self.upload_f32(&w)?,
            self.alloc_f32(n * batch)?,
        );
        self.rmsnorm(&dx, Some(&dw), &dy, n, batch, 1e-5)?;
        let mut got = vec![0f32; n * batch];
        dy.read(&mut got)?;
        let mut want = vec![0f64; n * batch];
        for b in 0..batch {
            let ss: f64 = (0..n).map(|i| (x[b * n + i] as f64).powi(2)).sum();
            let inv = 1.0 / (ss / n as f64 + 1e-5).sqrt();
            for i in 0..n {
                want[b * n + i] = x[b * n + i] as f64 * inv * w[i] as f64;
            }
        }
        if let Some((e, s)) = close(&got, &want) {
            return fail("rmsnorm", e, s);
        }
        // act_mul (silu) and add
        let g: Vec<f32> = (0..n).map(|i| rnd(i as u64 + 31) * 8.0).collect();
        let u: Vec<f32> = (0..n).map(|i| rnd(i as u64 + 4242)).collect();
        let (dg, du, dout) = (
            self.upload_f32(&g)?,
            self.upload_f32(&u)?,
            self.alloc_f32(n)?,
        );
        self.act_mul(&dg, &du, &dout, n, Act::Silu)?;
        let mut got = vec![0f32; n];
        dout.read(&mut got)?;
        let want: Vec<f64> = (0..n)
            .map(|i| {
                let x = g[i] as f64;
                x / (1.0 + (-x).exp()) * u[i] as f64
            })
            .collect();
        if let Some((e, s)) = close(&got, &want) {
            return fail("act_mul", e, s);
        }
        self.add(&dg, &du, n)?;
        dg.read(&mut got)?;
        let want: Vec<f64> = (0..n).map(|i| g[i] as f64 + u[i] as f64).collect();
        if let Some((e, s)) = close(&got, &want) {
            return fail("add", e, s);
        }
        // rope (split-half) at a position
        let (heads, hd) = (2usize, 16usize);
        let rx: Vec<f32> = (0..heads * hd).map(|i| rnd(i as u64 + 9)).collect();
        let freqs: Vec<f32> = (0..hd / 2)
            .map(|i| 10000f32.powf(-2.0 * i as f32 / hd as f32))
            .collect();
        let (drx, df) = (self.upload_f32(&rx)?, self.upload_f32(&freqs)?);
        self.rope(&drx, &df, heads, hd, hd / 2, 11, false)?;
        let mut got = vec![0f32; heads * hd];
        drx.read(&mut got)?;
        let mut want: Vec<f64> = rx.iter().map(|v| *v as f64).collect();
        for h in 0..heads {
            for (i, fr) in freqs.iter().enumerate() {
                let ang = 11.0 * *fr as f64;
                let (s, c) = ang.sin_cos();
                let (a, b) = (h * hd + i, h * hd + i + hd / 2);
                want[a] = rx[a] as f64 * c - rx[b] as f64 * s;
                want[b] = rx[a] as f64 * s + rx[b] as f64 * c;
            }
        }
        if let Some((e, s)) = close(&got, &want) {
            return fail("rope", e, s);
        }
        // kv_store + grouped-query attention
        let (heads, kvh, hd, max_seq, len) = (4usize, 2usize, 8usize, 12usize, 9usize);
        let (kc, vc) = (
            self.alloc_f32(kvh * max_seq * hd)?,
            self.alloc_f32(kvh * max_seq * hd)?,
        );
        let mut kh = vec![0f32; kvh * max_seq * hd];
        let mut vh = kh.clone();
        for pos in 0..len {
            let k: Vec<f32> = (0..kvh * hd)
                .map(|i| rnd((pos * 100 + i) as u64 + 5) * 2.0)
                .collect();
            let v: Vec<f32> = (0..kvh * hd)
                .map(|i| rnd((pos * 100 + i) as u64 + 50000))
                .collect();
            self.kv_store(
                &self.upload_f32(&k)?,
                &self.upload_f32(&v)?,
                &kc,
                &vc,
                kvh,
                hd,
                max_seq,
                pos,
            )?;
            for h in 0..kvh {
                for i in 0..hd {
                    kh[(h * max_seq + pos) * hd + i] = k[h * hd + i];
                    vh[(h * max_seq + pos) * hd + i] = v[h * hd + i];
                }
            }
        }
        let q: Vec<f32> = (0..heads * hd)
            .map(|i| rnd(i as u64 + 123456) * 2.0)
            .collect();
        let (dq, dsc, dattn) = (
            self.upload_f32(&q)?,
            self.alloc_f32(heads * max_seq)?,
            self.alloc_f32(heads * hd)?,
        );
        let scale = 1.0 / (hd as f32).sqrt();
        self.attn_decode(
            &dq, &kc, &vc, &dsc, &dattn, heads, kvh, hd, max_seq, 0, len, scale, 0.0,
        )?;
        let mut got = vec![0f32; heads * hd];
        dattn.read(&mut got)?;
        let mut want = vec![0f64; heads * hd];
        for h in 0..heads {
            let g = h / (heads / kvh);
            let mut s: Vec<f64> = (0..len)
                .map(|t| {
                    (0..hd)
                        .map(|i| q[h * hd + i] as f64 * kh[(g * max_seq + t) * hd + i] as f64)
                        .sum::<f64>()
                        * scale as f64
                })
                .collect();
            let m = s.iter().cloned().fold(f64::MIN, f64::max);
            s.iter_mut().for_each(|v| *v = (*v - m).exp());
            let z: f64 = s.iter().sum();
            for i in 0..hd {
                want[h * hd + i] = (0..len)
                    .map(|t| s[t] / z * vh[(g * max_seq + t) * hd + i] as f64)
                    .sum();
            }
        }
        if let Some((e, s)) = close(&got, &want) {
            return fail("attn_decode", e, s);
        }
        Ok(())
    }
}

fn check_len(what: &str, b: &DevBuf, need: usize) -> Result<()> {
    if b.len < need {
        return Err(Error::Shape(format!(
            "{what}: buffer of {} floats, {need} needed",
            b.len
        )));
    }
    Ok(())
}

impl NativeMatrix {
    /// `y = W x` for `batch` columns where `x` (`batch × cols`) and `y` (`batch × rows`) are already on the device.
    pub fn matmul_dev(&self, x: &DevBuf, y: &DevBuf, batch: usize) -> Result<()> {
        check_len("matmul input", x, batch * self.cols)?;
        check_len("matmul output", y, batch * self.rows)?;
        if batch == 0 {
            return Ok(());
        }
        let g = &*self.gpu;
        let (mut w, mut sc, mut xp, mut yp) = (self.w, self.sc, x.ptr, y.ptr);
        let (mut rows, mut cols, mut stride, mut b) = (
            self.rows as u32,
            self.cols as u32,
            self.stride as u32,
            batch as u32,
        );
        let mut params: [*mut c_void; 8] = [
            &mut w as *mut u64 as *mut c_void,
            &mut sc as *mut u64 as *mut c_void,
            &mut xp as *mut u64 as *mut c_void,
            &mut yp as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
            &mut stride as *mut u32 as *mut c_void,
            &mut b as *mut u32 as *mut c_void,
        ];
        let f = g.func(self.kind) as *mut c_void;
        let _io = g.io.lock().unwrap_or_else(|p| p.into_inner());
        g.bind()?;
        // SAFETY: `params` lists pointers to the eight arguments in the kernel's order, all alive for the call.
        g.drv.check("device matmul launch", unsafe {
            (g.drv.launch)(
                f,
                self.rows as u32,
                1,
                batch.div_ceil(crate::TILE) as u32,
                128,
                1,
                1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        })
    }
}
