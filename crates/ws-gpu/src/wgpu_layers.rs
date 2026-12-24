//! The operations of a transformer layer on a wgpu device (Vulkan, Metal, DX12), so that activations and the KV cache can
//! stay there: the WGSL counterparts of the CUDA/HIP layer kernels in `native/kernels.cu`, with the same arithmetic.
//!
//! Operations are recorded into one command list and submitted together when a result is read back (or new input is
//! written), so a whole token costs one submission instead of one per operation.

use crate::native::Act;
use crate::wgpu_backend::{Pipeline, WgpuGpu, WgpuMatrix};
use crate::{Error, Result};
use std::sync::Arc;
use wgpu::util::DeviceExt;

/// `f32`s on the device.
pub struct WgpuBuf {
    gpu: Arc<WgpuGpu>,
    pub(crate) buf: wgpu::Buffer,
    len: usize,
}

const HEAD: &str = r#"
struct P { a: u32, b: u32, c: u32, d: u32, e: u32, f: u32, g: u32, h: u32, x: f32, y: f32, z: f32, w: f32 }
var<workgroup> red: array<f32, 64>;
fn total(t: u32, v: f32) -> f32 {
    red[t] = v;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (t < s) { red[t] = red[t] + red[t + s]; }
        workgroupBarrier();
    }
    return workgroupUniformLoad(&red)[0];
}
fn largest(t: u32, v: f32) -> f32 {
    red[t] = v;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (t < s) { red[t] = max(red[t], red[t + s]); }
        workgroupBarrier();
    }
    return workgroupUniformLoad(&red)[0];
}
// some drivers overflow for large arguments
fn th(v: f32) -> f32 { return tanh(clamp(v, -20.0, 20.0)); }
"#;

// a = n, b = weights present, x = eps; one workgroup per row. SRC is the input: `s`, or `y` when it works in place.
const RMSNORM: &str = r#"
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
//DECL
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let base = g.x * p.a;
    var ss = 0.0;
    for (var i = l.x; i < p.a; i = i + 64u) { ss = ss + SRC[base + i] * SRC[base + i]; }
    let inv = 1.0 / sqrt(total(l.x, ss) / f32(p.a) + p.x);
    for (var i = l.x; i < p.a; i = i + 64u) {
        var k = inv;
        if (p.b == 1u) { k = k * w[i]; }
        y[base + i] = SRC[base + i] * k;
    }
}
"#;

// a = head_dim, b = pairs, c = position, d = interleaved, e = distance of a split-half pair; one workgroup per head
const ROPE: &str = r#"
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let v = g.x * p.a;
    for (var i = l.x; i < p.b; i = i + 64u) {
        let ang = f32(p.c) * w[i];
        let s = sin(ang);
        let c = cos(ang);
        var a = v + i;
        var b = v + i + p.e;
        if (p.d == 1u) { a = v + 2u * i; b = a + 1u; }
        let x0 = y[a];
        let x1 = y[b];
        y[a] = x0 * c - x1 * s;
        y[b] = x0 * s + x1 * c;
    }
}
"#;

// a = n, b = kind
const ACT_MUL: &str = r#"
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
//DECL
fn erf(v: f32) -> f32 {
    let a = abs(v);
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let q = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return sign(v) * (1.0 - q * exp(-a * a));
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= p.a) { return; }
    let g = SRC[i];
    var a = 0.0;
    if (p.b == 0u) { a = g / (1.0 + exp(-g)); }
    else if (p.b == 1u) { a = 0.5 * g * (1.0 + th(0.7978846 * (g + 0.044715 * g * g * g))); }
    else { a = 0.5 * g * (1.0 + erf(g * 0.70710678)); }
    y[i] = a * w[i];
}
"#;

// a = n
const ADD: &str = r#"
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < p.a) { y[id.x] = y[id.x] + w[id.x]; }
}
"#;

// a = head_dim, b = max_seq, c = position; one workgroup per head; stores one of K and V
const STORE: &str = r#"
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let to = (g.x * p.b + p.c) * p.a;
    for (var i = l.x; i < p.a; i = i + 64u) { y[to + i] = w[g.x * p.a + i]; }
}
"#;

// a = heads per kv head, b = head_dim, c = max_seq, d = start, e = len, x = scale, y = softcap.
// First pass (SCORES): softmax of the scores, one workgroup per head. Second (MIX): the weighted values. Two passes
// because four storage buffers per stage is all that the weakest devices promise.
const SCORES: &str = r#"
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> k: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let h = g.x;
    let kb = (h / p.a) * p.c * p.b;
    let sb = h * p.c;
    var m = -3.0e38;
    for (var t = p.d + l.x; t < p.e; t = t + 64u) {
        var a = 0.0;
        for (var i = 0u; i < p.b; i = i + 1u) { a = a + w[h * p.b + i] * k[kb + t * p.b + i]; }
        a = a * p.x;
        if (p.y > 0.0) { a = p.y * th(a / p.y); }
        y[sb + t] = a;
        m = max(m, a);
    }
    m = largest(l.x, m);
    var sum = 0.0;
    for (var t = p.d + l.x; t < p.e; t = t + 64u) {
        let e = exp(y[sb + t] - m);
        y[sb + t] = e;
        sum = sum + e;
    }
    let inv = 1.0 / total(l.x, sum);
    for (var t = p.d + l.x; t < p.e; t = t + 64u) { y[sb + t] = y[sb + t] * inv; }
}
"#;

const MIX: &str = r#"
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> k: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let h = g.x;
    let vb = (h / p.a) * p.c * p.b;
    for (var i = l.x; i < p.b; i = i + 64u) {
        var a = 0.0;
        for (var t = p.d; t < p.e; t = t + 1u) { a = a + w[h * p.c + t] * k[vb + t * p.b + i]; }
        y[h * p.b + i] = a;
    }
}
"#;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Op {
    Rmsnorm { in_place: bool },
    Rope,
    ActMul { in_place: bool },
    Add,
    Store,
    Scores,
    Mix,
}

impl Op {
    fn source(self) -> String {
        let (body, in_place) = match self {
            Op::Rmsnorm { in_place } => (RMSNORM, in_place),
            Op::ActMul { in_place } => (ACT_MUL, in_place),
            Op::Rope => (ROPE, true),
            Op::Add => (ADD, true),
            Op::Store => (STORE, true),
            Op::Scores => (SCORES, true),
            Op::Mix => (MIX, true),
        };
        // WebGPU forbids binding one buffer both read-only and writable, so an operation in place reads its output
        let body = if in_place {
            body.replace("SRC", "y")
        } else {
            body.replace("SRC", "s").replace(
                "//DECL",
                "@group(0) @binding(3) var<storage, read> s: array<f32>;",
            )
        };
        format!("{HEAD}{body}")
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    u: [u32; 8],
    f: [f32; 4],
}

impl WgpuBuf {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Replaces the contents. What was recorded before runs first.
    pub fn write(&self, data: &[f32]) -> Result<()> {
        if data.len() != self.len {
            return Err(Error::Shape(format!(
                "{} values written to a buffer of {}",
                data.len(),
                self.len
            )));
        }
        self.gpu.flush();
        self.gpu
            .queue
            .write_buffer(&self.buf, 0, bytemuck::cast_slice(data));
        Ok(())
    }

    /// Runs what was recorded and copies the contents back.
    pub fn read(&self, out: &mut [f32]) -> Result<()> {
        if out.len() != self.len {
            return Err(Error::Shape(format!(
                "{} values read from a buffer of {}",
                out.len(),
                self.len
            )));
        }
        self.gpu.read_back(&self.buf, out)
    }
}

impl WgpuGpu {
    pub fn alloc_f32(self: &Arc<Self>, n: usize) -> Result<WgpuBuf> {
        let size = n.max(1) as u64 * 4;
        if size > self.max_binding {
            return Err(Error::Device(format!(
                "a buffer of {size} bytes exceeds this device's limit of {}",
                self.max_binding
            )));
        }
        Ok(WgpuBuf {
            buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            gpu: self.clone(),
            len: n,
        })
    }

    pub fn upload_f32(self: &Arc<Self>, data: &[f32]) -> Result<WgpuBuf> {
        let b = self.alloc_f32(data.len())?;
        if !data.is_empty() {
            self.queue
                .write_buffer(&b.buf, 0, bytemuck::cast_slice(data));
        }
        Ok(b)
    }

    fn op(&self, op: Op) -> Arc<wgpu::ComputePipeline> {
        let mut cache = self.ops.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((_, p)) = cache.iter().find(|(o, _)| *o == op) {
            return p.clone();
        }
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("layer"),
                source: wgpu::ShaderSource::Wgsl(op.source().into()),
            });
        let p = Arc::new(
            self.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("layer"),
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: self.kept(),
                }),
        );
        self.keep();
        cache.push((op, p.clone()));
        p
    }

    /// Adds one dispatch to the pending commands. `bufs` are bindings 1, 2, …
    fn record(
        &self,
        op: Op,
        bufs: &[&wgpu::Buffer],
        groups: usize,
        u: &[usize],
        f: &[f32],
    ) -> Result<()> {
        if groups == 0 {
            return Ok(());
        }
        if groups > 65535 {
            return Err(Error::Shape(format!("{groups} workgroups in one dispatch")));
        }
        let mut p = Params::default();
        for (d, s) in p.u.iter_mut().zip(u) {
            *d = u32::try_from(*s).map_err(|_| Error::Shape(format!("{s} is too large")))?;
        }
        p.f[..f.len()].copy_from_slice(f);
        let uniform = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::bytes_of(&p),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let pipe = self.op(op);
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        }];
        entries.extend(bufs.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32 + 1,
            resource: b.as_entire_binding(),
        }));
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &entries,
        });
        self.encode(|pass| {
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups as u32, 1, 1);
        });
        Ok(())
    }

    pub(crate) fn encode(&self, f: impl FnOnce(&mut wgpu::ComputePass<'_>)) {
        let mut g = self.pending.lock().unwrap_or_else(|p| p.into_inner());
        let enc = g.get_or_insert_with(|| self.device.create_command_encoder(&Default::default()));
        f(&mut enc.begin_compute_pass(&Default::default()));
    }

    /// Submits the pending commands.
    pub(crate) fn flush(&self) {
        let enc = self
            .pending
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        if let Some(e) = enc {
            self.queue.submit([e.finish()]);
        }
    }

    /// `y[b] = x[b] / sqrt(mean(x[b]²) + eps) · w` for each of `batch` rows of `n`. `x` and `y` may be the same buffer.
    pub fn rmsnorm(
        &self,
        x: &WgpuBuf,
        w: Option<&WgpuBuf>,
        y: &WgpuBuf,
        n: usize,
        batch: usize,
        eps: f32,
    ) -> Result<()> {
        need(&[(x, n * batch), (y, n * batch)])?;
        if let Some(w) = w {
            need(&[(w, n)])?;
        }
        let in_place = same(x, y);
        // without weights something still has to be bound there
        let unit = &self.unit;
        let mut b = vec![
            &y.buf,
            w.map_or_else(
                || unit.get_or_init(|| self.storage("unit", &[])),
                |w| &w.buf,
            ),
        ];
        if !in_place {
            b.push(&x.buf);
        }
        let u = [n, usize::from(w.is_some())];
        self.record(Op::Rmsnorm { in_place }, &b, batch, &u, &[eps])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        x: &WgpuBuf,
        freqs: &WgpuBuf,
        heads: usize,
        head_dim: usize,
        n_pairs: usize,
        pos: usize,
        interleaved: bool,
    ) -> Result<()> {
        let pairs = n_pairs.min(head_dim / 2);
        need(&[(x, heads * head_dim), (freqs, pairs)])?;
        let u = [head_dim, pairs, pos, usize::from(interleaved), pairs];
        self.record(Op::Rope, &[&x.buf, &freqs.buf], heads, &u, &[])
    }

    /// `out = act(gate) · up`. `gate` and `out` may be the same buffer.
    pub fn act_mul(
        &self,
        gate: &WgpuBuf,
        up: &WgpuBuf,
        out: &WgpuBuf,
        n: usize,
        act: Act,
    ) -> Result<()> {
        need(&[(gate, n), (up, n), (out, n)])?;
        if same(up, out) {
            return Err(Error::Shape("the output may alias only the gate".into()));
        }
        let kind = match act {
            Act::Silu => 0,
            Act::GeluTanh => 1,
            Act::GeluExact => 2,
        };
        let in_place = same(gate, out);
        let mut b = vec![&out.buf, &up.buf];
        if !in_place {
            b.push(&gate.buf);
        }
        self.record(Op::ActMul { in_place }, &b, n.div_ceil(64), &[n, kind], &[])
    }

    /// `x += y`.
    pub fn add(&self, x: &WgpuBuf, y: &WgpuBuf, n: usize) -> Result<()> {
        need(&[(x, n), (y, n)])?;
        if same(x, y) {
            return Err(Error::Shape("a buffer cannot be added to itself".into()));
        }
        self.record(Op::Add, &[&x.buf, &y.buf], n.div_ceil(64), &[n], &[])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_store(
        &self,
        k: &WgpuBuf,
        v: &WgpuBuf,
        k_cache: &WgpuBuf,
        v_cache: &WgpuBuf,
        kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        pos: usize,
    ) -> Result<()> {
        let (one, all) = (kv_heads * head_dim, kv_heads * max_seq * head_dim);
        need(&[(k, one), (v, one), (k_cache, all), (v_cache, all)])?;
        if pos >= max_seq {
            return Err(Error::Shape(format!("position {pos} of {max_seq}")));
        }
        for (from, to) in [(k, k_cache), (v, v_cache)] {
            self.record(
                Op::Store,
                &[&to.buf, &from.buf],
                kv_heads,
                &[head_dim, max_seq, pos],
                &[],
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode(
        &self,
        q: &WgpuBuf,
        k_cache: &WgpuBuf,
        v_cache: &WgpuBuf,
        scores: &WgpuBuf,
        out: &WgpuBuf,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        start: usize,
        len: usize,
        scale: f32,
        softcap: f32,
    ) -> Result<()> {
        if kv_heads == 0 || !heads.is_multiple_of(kv_heads) || start >= len || len > max_seq {
            return Err(Error::Shape(format!(
                "attention of {heads} heads over {kv_heads} kv heads, positions {start}..{len} of {max_seq}"
            )));
        }
        let all = kv_heads * max_seq * head_dim;
        need(&[
            (q, heads * head_dim),
            (k_cache, all),
            (v_cache, all),
            (scores, heads * max_seq),
            (out, heads * head_dim),
        ])?;
        let u = [heads / kv_heads, head_dim, max_seq, start, len];
        self.record(
            Op::Scores,
            &[&scores.buf, &q.buf, &k_cache.buf],
            heads,
            &u,
            &[scale, softcap],
        )?;
        self.record(
            Op::Mix,
            &[&out.buf, &scores.buf, &v_cache.buf],
            heads,
            &u,
            &[],
        )
    }
}

fn same(a: &WgpuBuf, b: &WgpuBuf) -> bool {
    a.buf == b.buf
}

fn need(bufs: &[(&WgpuBuf, usize)]) -> Result<()> {
    match bufs.iter().find(|(b, n)| b.len < *n) {
        Some((b, n)) => Err(Error::Shape(format!(
            "a buffer of {} values where {n} are needed",
            b.len
        ))),
        None => Ok(()),
    }
}

impl WgpuMatrix {
    /// `y = x·Wᵀ` for buffers on the device, recorded with the other operations.
    pub fn matmul_dev(&self, x: &WgpuBuf, y: &WgpuBuf, batch: usize) -> Result<()> {
        need(&[(x, batch * self.cols()), (y, batch * self.rows())])?;
        if batch == 0 {
            return Ok(());
        }
        if same(x, y) {
            return Err(Error::Shape(
                "a product cannot be written over its input".into(),
            ));
        }
        let g = self.gpu();
        let pipe: Arc<Pipeline> = g.pipeline(self.kind());
        let bind = g.io_bind(&pipe, &x.buf, &y.buf, batch);
        g.encode(|pass| self.dispatch(pass, &pipe, &bind, batch));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wgpu_backend::tests::{close, data, gpu};

    fn read(b: &WgpuBuf) -> Vec<f32> {
        let mut v = vec![0.0; b.len()];
        b.read(&mut v).unwrap();
        v
    }

    fn f64s(v: Vec<f64>) -> Vec<f32> {
        v.into_iter().map(|x| x as f32).collect()
    }

    #[test]
    fn norms_match_the_reference_in_place_and_not() {
        let Some(g) = gpu() else { return };
        for (n, batch) in [(1, 1), (7, 3), (64, 1), (300, 4)] {
            let (x, w) = (data(n * batch, 1), data(n, 2));
            for weighted in [true, false] {
                let want: Vec<f64> = (0..n * batch)
                    .map(|i| {
                        let row = &x[i / n * n..(i / n + 1) * n];
                        let ms = row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / n as f64;
                        let k = if weighted { f64::from(w[i % n]) } else { 1.0 };
                        f64::from(x[i]) / (ms + 1e-6).sqrt() * k
                    })
                    .collect();
                let want = f64s(want);
                let (dx, dw, dy) = (
                    g.upload_f32(&x).unwrap(),
                    g.upload_f32(&w).unwrap(),
                    g.alloc_f32(n * batch).unwrap(),
                );
                let dw = weighted.then_some(&dw);
                g.rmsnorm(&dx, dw, &dy, n, batch, 1e-6).unwrap();
                close(&read(&dy), &want, "rmsnorm");
                g.rmsnorm(&dx, dw, &dx, n, batch, 1e-6).unwrap();
                close(&read(&dx), &want, "rmsnorm in place");
            }
        }
    }

    #[test]
    fn rotation_activation_and_sum_match_the_reference() {
        let Some(g) = gpu() else { return };
        let (heads, hd) = (3, 96);
        for (pairs, interleaved) in [(48, false), (48, true), (16, false), (16, true)] {
            let x = data(heads * hd, 3);
            let fr: Vec<f32> = (0..pairs)
                .map(|i| 10000f32.powf(-(i as f32) / pairs as f32))
                .collect();
            let mut want: Vec<f64> = x.iter().map(|v| f64::from(*v)).collect();
            for h in 0..heads {
                for (i, f) in fr.iter().enumerate() {
                    let (s, c) = f64::from(37.0 * f).sin_cos();
                    let (a, b) = if interleaved {
                        (h * hd + 2 * i, h * hd + 2 * i + 1)
                    } else {
                        (h * hd + i, h * hd + i + pairs)
                    };
                    let (p, q) = (f64::from(x[a]), f64::from(x[b]));
                    (want[a], want[b]) = (p * c - q * s, p * s + q * c);
                }
            }
            let (dx, df) = (g.upload_f32(&x).unwrap(), g.upload_f32(&fr).unwrap());
            g.rope(&dx, &df, heads, hd, pairs, 37, interleaved).unwrap();
            close(&read(&dx), &f64s(want), "rope");
        }
        let n = 1000;
        // up to ±40, where a careless tanh or exp overflows
        let gate: Vec<f32> = data(n, 4).iter().map(|v| v * 40.0).collect();
        let up = data(n, 5);
        for act in [Act::Silu, Act::GeluTanh, Act::GeluExact] {
            let want: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(x, u)| {
                    let x = f64::from(*x);
                    let a = match act {
                        Act::Silu => x / (1.0 + (-x).exp()),
                        Act::GeluTanh => {
                            0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x.powi(3))).tanh())
                        }
                        Act::GeluExact => 0.5 * x * (1.0 + libm::erf(x / 2f64.sqrt())),
                    };
                    (a * f64::from(*u)) as f32
                })
                .collect();
            let (dg, du, dy) = (
                g.upload_f32(&gate).unwrap(),
                g.upload_f32(&up).unwrap(),
                g.alloc_f32(n).unwrap(),
            );
            g.act_mul(&dg, &du, &dy, n, act).unwrap();
            close(&read(&dy), &want, "activation");
            g.act_mul(&dg, &du, &dg, n, act).unwrap();
            close(&read(&dg), &want, "activation in place");
            g.add(&dy, &du, n).unwrap();
            let sum: Vec<f32> = want.iter().zip(&up).map(|(a, b)| a + b).collect();
            close(&read(&dy), &sum, "sum");
        }
    }

    #[test]
    fn attention_over_a_stored_cache_matches_the_reference() {
        let Some(g) = gpu() else { return };
        let (heads, kvh, hd, max) = (6, 2, 40, 150);
        let all = kvh * max * hd;
        let (kc, vc) = (g.alloc_f32(all).unwrap(), g.alloc_f32(all).unwrap());
        let (mut k, mut v) = (vec![0f32; all], vec![0f32; all]);
        for pos in 0..130 {
            let (a, b) = (
                data(kvh * hd, 100 + pos as u64),
                data(kvh * hd, 900 + pos as u64),
            );
            for h in 0..kvh {
                let to = (h * max + pos) * hd;
                k[to..to + hd].copy_from_slice(&a[h * hd..(h + 1) * hd]);
                v[to..to + hd].copy_from_slice(&b[h * hd..(h + 1) * hd]);
            }
            let (da, db) = (g.upload_f32(&a).unwrap(), g.upload_f32(&b).unwrap());
            g.kv_store(&da, &db, &kc, &vc, kvh, hd, max, pos).unwrap();
        }
        close(&read(&kc), &k, "stored keys");
        let q = data(heads * hd, 7);
        let (dq, sc, out) = (
            g.upload_f32(&q).unwrap(),
            g.alloc_f32(heads * max).unwrap(),
            g.alloc_f32(heads * hd).unwrap(),
        );
        for (start, len, cap) in [(0, 1, 0.0), (0, 130, 0.0), (70, 130, 0.0), (0, 129, 2.0)] {
            let mut want = Vec::new();
            for h in 0..heads {
                let base = h / 3 * max * hd;
                let s: Vec<f64> = (start..len)
                    .map(|t| {
                        let a: f64 = (0..hd)
                            .map(|i| f64::from(q[h * hd + i]) * f64::from(k[base + t * hd + i]))
                            .sum::<f64>()
                            * 1.5;
                        if cap > 0.0 { cap * (a / cap).tanh() } else { a }
                    })
                    .collect();
                let m = s.iter().copied().fold(f64::MIN, f64::max);
                let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                let z: f64 = e.iter().sum();
                want.extend((0..hd).map(|i| {
                    e.iter()
                        .enumerate()
                        .map(|(t, w)| w / z * f64::from(v[base + (start + t) * hd + i]))
                        .sum::<f64>() as f32
                }));
            }
            g.attn_decode(
                &dq, &kc, &vc, &sc, &out, heads, kvh, hd, max, start, len, 1.5, cap as f32,
            )
            .unwrap();
            close(&read(&out), &want, "attention");
        }
        assert!(
            g.attn_decode(&dq, &kc, &vc, &sc, &out, heads, 4, hd, max, 0, 5, 1.0, 0.0)
                .is_err()
        );
        assert!(g.kv_store(&dq, &dq, &kc, &vc, kvh, hd, max, max).is_err());
    }

    #[test]
    fn a_product_recorded_among_other_operations_sees_their_results_in_order() {
        let Some(g) = gpu() else { return };
        let (rows, cols) = (70, 96);
        let w = data(rows * cols, 11);
        let m = WgpuMatrix::upload(&g, rows, cols, crate::Weights::F32(&w)).unwrap();
        let (x, one) = (data(cols, 12), vec![1.0f32; cols]);
        let (dx, d1, dy) = (
            g.upload_f32(&x).unwrap(),
            g.upload_f32(&one).unwrap(),
            g.alloc_f32(rows).unwrap(),
        );
        g.add(&dx, &d1, cols).unwrap();
        m.matmul_dev(&dx, &dy, 1).unwrap();
        // a write must not overtake what was recorded before it
        dx.write(&vec![0.0; cols]).unwrap();
        let want: Vec<f32> = (0..rows)
            .map(|r| {
                (0..cols)
                    .map(|c| f64::from(w[r * cols + c]) * f64::from(x[c] + 1.0))
                    .sum::<f64>() as f32
            })
            .collect();
        close(&read(&dy), &want, "product in sequence");
        assert!(m.matmul_dev(&dx, &dx, 1).is_err());
    }
}
