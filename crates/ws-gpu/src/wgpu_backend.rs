//! The wgpu backend (Vulkan, Metal, DX12, or a software Vulkan device).

use std::sync::{Arc, Mutex};

use wgpu::util::DeviceExt;

use crate::{BLOCK, DeviceInfo, Error, Result, TILE, Weights, f16_to_f32};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    F32,
    F16,
    Bf16,
    Q8,
    Q4,
}

impl Kind {
    fn shader(self) -> String {
        let body = match self {
            Kind::F32 => F32_BODY.to_string(),
            Kind::F16 => HALF_BODY.replace("WIDEN", "unpack2x16float(wd)"),
            Kind::Bf16 => HALF_BODY.replace(
                "WIDEN",
                "vec2<f32>(bitcast<f32>(wd << 16u), bitcast<f32>(wd & 0xffff0000u))",
            ),
            Kind::Q8 => Q8_BODY.to_string(),
            Kind::Q4 => Q4_BODY.to_string(),
        };
        SHADER.replace("//ACCUMULATE", &body)
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PartParams {
    rows: u32,
    cols: u32,
    row_off: u32,
    total_rows: u32,
    /// Row stride in the kernel's own unit: weights (F32), words (half), blocks (quantized).
    stride: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CallParams {
    batch: u32,
    _pad: [u32; 3],
}

const SHADER: &str = r#"
struct Part { rows: u32, cols: u32, row_off: u32, total_rows: u32, stride: u32, p0: u32, p1: u32, p2: u32 }
struct Call { batch: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> sc: array<f32>;
@group(0) @binding(2) var<uniform> part: Part;
@group(1) @binding(0) var<storage, read> x: array<f32>;
@group(1) @binding(1) var<storage, read_write> y: array<f32>;
@group(1) @binding(2) var<uniform> call: Call;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let row = wg.x + wg.y * nwg.x;
    let b0 = wg.z * 4u;
    let t = lid.x;
    let cols = part.cols;
    var acc = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    if (row < part.rows) {
//ACCUMULATE
    }
    for (var j = 0u; j < 4u; j = j + 1u) {
        red[j * 64u + t] = acc[j];
    }
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (t < s) {
            for (var j = 0u; j < 4u; j = j + 1u) {
                red[j * 64u + t] = red[j * 64u + t] + red[j * 64u + t + s];
            }
        }
        workgroupBarrier();
    }
    if (t == 0u && row < part.rows) {
        for (var j = 0u; j < 4u; j = j + 1u) {
            if (b0 + j < call.batch) {
                y[(b0 + j) * part.total_rows + part.row_off + row] = red[j * 64u];
            }
        }
    }
}
"#;

const F32_BODY: &str = r#"
        let base = row * part.stride;
        for (var k = t; k < cols; k = k + 64u) {
            let wv = bitcast<f32>(w[base + k]);
            for (var j = 0u; j < 4u; j = j + 1u) {
                if (b0 + j < call.batch) {
                    acc[j] = acc[j] + wv * x[(b0 + j) * cols + k];
                }
            }
        }
"#;

const HALF_BODY: &str = r#"
        let base = row * part.stride;
        for (var i = t; i < part.stride; i = i + 64u) {
            let wd = w[base + i];
            let v = WIDEN;
            let k0 = i * 2u;
            for (var j = 0u; j < 4u; j = j + 1u) {
                if (b0 + j < call.batch) {
                    var a = v.x * x[(b0 + j) * cols + k0];
                    if (k0 + 1u < cols) {
                        a = a + v.y * x[(b0 + j) * cols + k0 + 1u];
                    }
                    acc[j] = acc[j] + a;
                }
            }
        }
"#;

const Q8_BODY: &str = r#"
        for (var blk = t; blk < part.stride; blk = blk + 64u) {
            let d = sc[row * part.stride + blk];
            let qb = (row * part.stride + blk) * 8u;
            var s = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
            for (var q = 0u; q < 8u; q = q + 1u) {
                let wd = w[qb + q];
                for (var e = 0u; e < 4u; e = e + 1u) {
                    let v = f32(bitcast<i32>(wd << (24u - 8u * e)) >> 24u);
                    let k = blk * 32u + q * 4u + e;
                    for (var j = 0u; j < 4u; j = j + 1u) {
                        if (b0 + j < call.batch) {
                            s[j] = s[j] + v * x[(b0 + j) * cols + k];
                        }
                    }
                }
            }
            for (var j = 0u; j < 4u; j = j + 1u) {
                acc[j] = acc[j] + d * s[j];
            }
        }
"#;

const Q4_BODY: &str = r#"
        for (var blk = t; blk < part.stride; blk = blk + 64u) {
            let d = sc[row * part.stride + blk];
            let qb = (row * part.stride + blk) * 4u;
            var s = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
            for (var q = 0u; q < 4u; q = q + 1u) {
                let wd = w[qb + q];
                for (var e = 0u; e < 4u; e = e + 1u) {
                    let byte = (wd >> (8u * e)) & 255u;
                    let lo = f32(i32(byte & 15u) - 8);
                    let hi = f32(i32(byte >> 4u) - 8);
                    let k = blk * 32u + q * 4u + e;
                    for (var j = 0u; j < 4u; j = j + 1u) {
                        if (b0 + j < call.batch) {
                            s[j] = s[j] + lo * x[(b0 + j) * cols + k] + hi * x[(b0 + j) * cols + k + 16u];
                        }
                    }
                }
            }
            for (var j = 0u; j < 4u; j = j + 1u) {
                acc[j] = acc[j] + d * s[j];
            }
        }
"#;

/// A device, its queue and the compiled kernels. Cheap to share (`Arc`).
pub struct WgpuGpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: DeviceInfo,
    max_binding: u64,
    pipelines: Mutex<Vec<(Kind, Arc<Pipeline>)>>,
    io: Mutex<Io>,
}

struct Pipeline {
    pipeline: wgpu::ComputePipeline,
    weights_layout: wgpu::BindGroupLayout,
    io_layout: wgpu::BindGroupLayout,
}

/// Input, output and read-back buffers, grown on demand and reused between calls.
#[derive(Default)]
struct Io {
    x: Option<(wgpu::Buffer, u64)>,
    y: Option<(wgpu::Buffer, u64)>,
    stage: Option<(wgpu::Buffer, u64)>,
}

impl WgpuGpu {
    /// Opens the best adapter wgpu offers (a discrete GPU first). Set `WGPU_BACKEND` (for example
    /// `vulkan`) to pick a backend; `allow_software` accepts a CPU-emulated device.
    pub fn new(allow_software: bool) -> Result<Arc<WgpuGpu>> {
        pollster::block_on(Self::open(allow_software))
    }

    async fn open(allow_software: bool) -> Result<Arc<WgpuGpu>> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::from_env().unwrap_or_default(),
            ..Default::default()
        });
        let mut adapters = instance.enumerate_adapters(wgpu::Backends::all());
        adapters.retain(|a| allow_software || a.get_info().device_type != wgpu::DeviceType::Cpu);
        let rank = |a: &wgpu::Adapter| match a.get_info().device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Other => 3,
            wgpu::DeviceType::Cpu => 4,
        };
        adapters.sort_by_key(rank);
        let adapter = adapters.into_iter().next().ok_or_else(|| {
            Error::NoAdapter(if allow_software {
                "none enumerated".into()
            } else {
                "only software devices (pass allow_software)".into()
            })
        })?;
        let ai = adapter.get_info();
        let limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("weightswarm"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits {
                    max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
                    max_buffer_size: limits.max_buffer_size,
                    ..wgpu::Limits::downlevel_defaults()
                },
                ..Default::default()
            })
            .await
            .map_err(|e| Error::Device(e.to_string()))?;
        let max_binding =
            (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        Ok(Arc::new(WgpuGpu {
            device,
            queue,
            info: DeviceInfo {
                name: ai.name,
                backend: format!("{:?}", ai.backend),
                kind: format!("{:?}", ai.device_type),
            },
            max_binding,
            pipelines: Mutex::new(Vec::new()),
            io: Mutex::new(Io::default()),
        }))
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn pipeline(&self, kind: Kind) -> Arc<Pipeline> {
        let mut cache = self.pipelines.lock().unwrap();
        if let Some((_, p)) = cache.iter().find(|(k, _)| *k == kind) {
            return p.clone();
        }
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("matmul"),
                source: wgpu::ShaderSource::Wgsl(kind.shader().into()),
            });
        let entry = |binding, ty, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        };
        let storage = |read_only| wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let c = wgpu::ShaderStages::COMPUTE;
        let weights_layout =
            self.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &[
                        entry(0, storage(true), c),
                        entry(1, storage(true), c),
                        entry(2, uniform, c),
                    ],
                });
        let io_layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[
                    entry(0, storage(true), c),
                    entry(1, storage(false), c),
                    entry(2, uniform, c),
                ],
            });
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[&weights_layout, &io_layout],
                push_constant_ranges: &[],
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("matmul"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let p = Arc::new(Pipeline {
            pipeline,
            weights_layout,
            io_layout,
        });
        cache.push((kind, p.clone()));
        p
    }

    fn storage(&self, label: &str, bytes: &[u8]) -> wgpu::Buffer {
        // a binding must be a multiple of 4 bytes and never empty
        let mut padded;
        let data = if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
            padded = bytes.to_vec();
            padded.resize(bytes.len().div_ceil(4).max(1) * 4, 0);
            &padded[..]
        } else {
            bytes
        };
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: data,
                usage: wgpu::BufferUsages::STORAGE,
            })
    }

    fn grown<'a>(
        &self,
        slot: &'a mut Option<(wgpu::Buffer, u64)>,
        need: u64,
        usage: wgpu::BufferUsages,
    ) -> &'a wgpu::Buffer {
        if slot.as_ref().is_none_or(|(_, size)| *size < need) {
            let size = need.next_power_of_two().max(256);
            *slot = Some((
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size,
                    usage,
                    mapped_at_creation: false,
                }),
                size,
            ));
        }
        &slot.as_ref().unwrap().0
    }
}

/// One slice of a matrix's rows, small enough for a single storage binding.
struct Part {
    bind: wgpu::BindGroup,
    rows: usize,
    first: usize,
}

/// A weight matrix resident on the device.
pub struct WgpuMatrix {
    gpu: Arc<WgpuGpu>,
    kind: Kind,
    rows: usize,
    cols: usize,
    parts: Vec<Part>,
    resident: usize,
}

impl std::fmt::Debug for WgpuMatrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuMatrix")
            .field("kind", &self.kind)
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("parts", &self.parts.len())
            .field("resident", &self.resident)
            .finish()
    }
}

impl WgpuMatrix {
    /// Uploads `rows × cols` weights. Fails on a shape the bytes do not match.
    pub fn upload(
        gpu: &Arc<WgpuGpu>,
        rows: usize,
        cols: usize,
        weights: Weights<'_>,
    ) -> Result<WgpuMatrix> {
        if rows == 0 || cols == 0 {
            return Err(Error::Shape("empty matrix".into()));
        }
        let (kind, stride, row_bytes, bad) = match &weights {
            Weights::F32(d) => (Kind::F32, cols, cols * 4, d.len() != rows * cols),
            Weights::Half { bits, brain } => (
                if *brain { Kind::Bf16 } else { Kind::F16 },
                cols.div_ceil(2),
                cols.div_ceil(2) * 4,
                bits.len() != rows * cols,
            ),
            Weights::Q8_0(b) => (
                Kind::Q8,
                cols / BLOCK,
                cols / BLOCK * (4 + BLOCK),
                !cols.is_multiple_of(BLOCK) || b.len() != rows * (cols / BLOCK) * 34,
            ),
            Weights::Q4_0(b) => (
                Kind::Q4,
                cols / BLOCK,
                cols / BLOCK * (4 + 16),
                !cols.is_multiple_of(BLOCK) || b.len() != rows * (cols / BLOCK) * 18,
            ),
        };
        if bad {
            return Err(Error::Shape(format!(
                "{rows}×{cols} weights do not match the data given"
            )));
        }
        let per_part = ((gpu.max_binding as usize) / row_bytes).clamp(1, rows);
        let pipe = gpu.pipeline(kind);
        let mut parts = Vec::new();
        let mut resident = 0;
        let mut first = 0;
        while first < rows {
            let n = per_part.min(rows - first);
            let (words, scales): (Vec<u8>, Vec<f32>) = match &weights {
                Weights::F32(d) => (
                    bytemuck::cast_slice(&d[first * cols..(first + n) * cols]).to_vec(),
                    Vec::new(),
                ),
                Weights::Half { bits, .. } => {
                    let mut out = Vec::with_capacity(n * stride * 4);
                    for r in first..first + n {
                        let row = &bits[r * cols..(r + 1) * cols];
                        for pair in row.chunks(2) {
                            out.extend_from_slice(&pair[0].to_le_bytes());
                            out.extend_from_slice(&pair.get(1).copied().unwrap_or(0).to_le_bytes());
                        }
                    }
                    (out, Vec::new())
                }
                Weights::Q8_0(b) | Weights::Q4_0(b) => {
                    let bb = if kind == Kind::Q8 { 34 } else { 18 };
                    let blocks = &b[first * stride * bb..(first + n) * stride * bb];
                    let mut scales = Vec::with_capacity(n * stride);
                    let mut quants = Vec::with_capacity(n * stride * (bb - 2));
                    for blk in blocks.chunks_exact(bb) {
                        scales.push(f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                        quants.extend_from_slice(&blk[2..]);
                    }
                    (quants, scales)
                }
            };
            let wbuf = gpu.storage("weights", &words);
            let sbuf = gpu.storage("scales", bytemuck::cast_slice(&scales));
            let params = PartParams {
                rows: n as u32,
                cols: cols as u32,
                row_off: first as u32,
                total_rows: rows as u32,
                stride: stride as u32,
                _pad: [0; 3],
            };
            let ubuf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("part"),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipe.weights_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wbuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: sbuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: ubuf.as_entire_binding(),
                    },
                ],
            });
            resident += words.len() + scales.len() * 4;
            parts.push(Part {
                bind,
                rows: n,
                first,
            });
            first += n;
        }
        Ok(WgpuMatrix {
            gpu: gpu.clone(),
            kind,
            rows,
            cols,
            parts,
            resident,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Bytes held on the device.
    pub fn resident_bytes(&self) -> usize {
        self.resident
    }

    /// `ys[b·rows + r] = Σₖ W[r,k]·xs[b·cols + k]` for each of `batch` inputs.
    pub fn matmul(&self, xs: &[f32], batch: usize, ys: &mut [f32]) -> Result<()> {
        if xs.len() != batch * self.cols || ys.len() != batch * self.rows {
            return Err(Error::Shape(format!(
                "expected {batch}×{} in and {batch}×{} out",
                self.cols, self.rows
            )));
        }
        if batch == 0 {
            return Ok(());
        }
        let g = &*self.gpu;
        let pipe = g.pipeline(self.kind);
        let (xb, yb) = (
            std::mem::size_of_val(xs) as u64,
            std::mem::size_of_val(ys) as u64,
        );
        let mut io = g.io.lock().unwrap();
        let Io { x, y, stage } = &mut *io;
        let x = g.grown(
            x,
            xb,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let y = g.grown(
            y,
            yb,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let stage = g.grown(
            stage,
            yb,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        g.queue.write_buffer(x, 0, bytemuck::cast_slice(xs));
        let call = g
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::bytes_of(&CallParams {
                    batch: batch as u32,
                    _pad: [0; 3],
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bind = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.io_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: x.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: y.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: call.as_entire_binding(),
                },
            ],
        });
        let mut enc = g.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe.pipeline);
            pass.set_bind_group(1, &bind, &[]);
            let limit = 65535usize;
            for part in &self.parts {
                pass.set_bind_group(0, &part.bind, &[]);
                let (gx, gy) = (part.rows.min(limit), part.rows.div_ceil(limit));
                pass.dispatch_workgroups(gx as u32, gy as u32, batch.div_ceil(TILE) as u32);
                debug_assert!(part.first + part.rows <= self.rows);
            }
        }
        enc.copy_buffer_to_buffer(y, 0, stage, 0, yb);
        g.queue.submit([enc.finish()]);
        let slice = stage.slice(..yb);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        g.device
            .poll(wgpu::PollType::Wait)
            .map_err(|e| Error::Readback(e.to_string()))?;
        rx.recv()
            .map_err(|e| Error::Readback(e.to_string()))?
            .map_err(|e| Error::Readback(e.to_string()))?;
        {
            let view = slice.get_mapped_range();
            ys.copy_from_slice(bytemuck::cast_slice(&view));
        }
        stage.unmap();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu() -> Option<Arc<WgpuGpu>> {
        match WgpuGpu::new(true) {
            Ok(g) => {
                eprintln!("GPU test device: {:?}", g.info());
                Some(g)
            }
            Err(e) => {
                // WEIGHTSWARM_REQUIRE_GPU=1 makes a missing device a failure instead of a skip
                assert!(
                    std::env::var_os("WEIGHTSWARM_REQUIRE_GPU").is_none(),
                    "no GPU device: {e}"
                );
                eprintln!("skipping GPU test: {e}");
                None
            }
        }
    }

    fn data(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    fn reference(w: &[f32], rows: usize, cols: usize, xs: &[f32], batch: usize) -> Vec<f32> {
        let mut ys = vec![0.0f64; batch * rows];
        for b in 0..batch {
            for r in 0..rows {
                ys[b * rows + r] = (0..cols)
                    .map(|k| w[r * cols + k] as f64 * xs[b * cols + k] as f64)
                    .sum();
            }
        }
        ys.into_iter().map(|v| v as f32).collect()
    }

    fn close(a: &[f32], b: &[f32], what: &str) {
        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let worst = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(
            worst <= scale * 2e-4,
            "{what}: worst error {worst} against scale {scale}"
        );
    }

    #[test]
    fn float_kernels_match_a_double_precision_reference() {
        let Some(gpu) = gpu() else { return };
        for (rows, cols, batch) in [(5, 7, 1), (130, 96, 3), (33, 257, 9), (70, 64, 4)] {
            let w = data(rows * cols, 1);
            let xs = data(batch * cols, 2);
            let want = reference(&w, rows, cols, &xs, batch);
            let mut got = vec![0.0; batch * rows];
            WgpuMatrix::upload(&gpu, rows, cols, Weights::F32(&w))
                .unwrap()
                .matmul(&xs, batch, &mut got)
                .unwrap();
            close(&got, &want, &format!("f32 {rows}x{cols} b{batch}"));
            // 16-bit weights, compared against the same weights widened on the CPU
            let f16: Vec<u16> = w
                .iter()
                .map(|v| half::f16::from_f32(*v).to_bits())
                .collect();
            let wide: Vec<f32> = f16.iter().map(|b| f16_to_f32(*b)).collect();
            WgpuMatrix::upload(
                &gpu,
                rows,
                cols,
                Weights::Half {
                    bits: &f16,
                    brain: false,
                },
            )
            .unwrap()
            .matmul(&xs, batch, &mut got)
            .unwrap();
            close(
                &got,
                &reference(&wide, rows, cols, &xs, batch),
                &format!("f16 {rows}x{cols} b{batch}"),
            );
            let bf: Vec<u16> = w
                .iter()
                .map(|v| half::bf16::from_f32(*v).to_bits())
                .collect();
            let wide: Vec<f32> = bf
                .iter()
                .map(|b| half::bf16::from_bits(*b).to_f32())
                .collect();
            WgpuMatrix::upload(
                &gpu,
                rows,
                cols,
                Weights::Half {
                    bits: &bf,
                    brain: true,
                },
            )
            .unwrap()
            .matmul(&xs, batch, &mut got)
            .unwrap();
            close(
                &got,
                &reference(&wide, rows, cols, &xs, batch),
                &format!("bf16 {rows}x{cols} b{batch}"),
            );
        }
    }

    /// Builds `rows` Q8_0 or Q4_0 rows from raw random blocks (scales a plausible f16) and the
    /// weights they decode to.
    fn quant_rows(q8: bool, rows: usize, cols: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
        let bb = if q8 { 34 } else { 18 };
        let blocks = rows * cols / BLOCK;
        let raw = data(blocks * bb, seed);
        let mut bytes = Vec::with_capacity(blocks * bb);
        let mut wide = Vec::with_capacity(rows * cols);
        for blk in 0..blocks {
            let d = half::f16::from_f32(0.01 + raw[blk * bb].abs() * 0.1);
            bytes.extend_from_slice(&d.to_bits().to_le_bytes());
            let q: Vec<u8> = (0..bb - 2)
                .map(|i| (raw[blk * bb + 2 + i] * 600.0) as i32 as u8)
                .collect();
            bytes.extend_from_slice(&q);
            let d = d.to_f32();
            if q8 {
                wide.extend(q.iter().map(|b| *b as i8 as f32 * d));
            } else {
                wide.extend(q.iter().map(|b| ((b & 15) as i32 - 8) as f32 * d));
                let n = wide.len();
                wide.extend(std::iter::repeat_n(0.0, 16));
                for (j, b) in q.iter().enumerate() {
                    wide[n + j] = ((b >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        (bytes, wide)
    }

    #[test]
    fn quantized_kernels_match_the_decoded_weights() {
        let Some(gpu) = gpu() else { return };
        for q8 in [true, false] {
            for (rows, cols, batch) in [(3, 32, 1), (50, 64, 2), (129, 160, 5), (17, 2048, 4)] {
                let (bytes, wide) = quant_rows(q8, rows, cols, 7);
                let xs = data(batch * cols, 3);
                let w = if q8 {
                    Weights::Q8_0(&bytes)
                } else {
                    Weights::Q4_0(&bytes)
                };
                let m = WgpuMatrix::upload(&gpu, rows, cols, w).unwrap();
                let mut got = vec![0.0; batch * rows];
                m.matmul(&xs, batch, &mut got).unwrap();
                close(
                    &got,
                    &reference(&wide, rows, cols, &xs, batch),
                    &format!(
                        "{} {rows}x{cols} b{batch}",
                        if q8 { "q8_0" } else { "q4_0" }
                    ),
                );
            }
        }
    }

    #[test]
    fn a_matrix_larger_than_one_binding_is_split_and_still_exact() {
        let Some(gpu) = gpu() else { return };
        // force several parts by shrinking the binding limit on a private context
        let small = Arc::new(WgpuGpu {
            device: gpu.device.clone(),
            queue: gpu.queue.clone(),
            info: gpu.info.clone(),
            max_binding: 4096,
            pipelines: Mutex::new(Vec::new()),
            io: Mutex::new(Io::default()),
        });
        let (rows, cols, batch) = (70_000usize / 8, 8, 2);
        let w = data(rows * cols, 5);
        let xs = data(batch * cols, 6);
        let m = WgpuMatrix::upload(&small, rows, cols, Weights::F32(&w)).unwrap();
        assert!(
            m.parts.len() > 1,
            "expected several parts, got {}",
            m.parts.len()
        );
        let mut got = vec![0.0; batch * rows];
        m.matmul(&xs, batch, &mut got).unwrap();
        close(&got, &reference(&w, rows, cols, &xs, batch), "split");
    }

    #[test]
    fn mismatched_shapes_are_errors_not_panics() {
        let Some(gpu) = gpu() else { return };
        assert!(WgpuMatrix::upload(&gpu, 2, 3, Weights::F32(&[0.0; 5])).is_err());
        assert!(WgpuMatrix::upload(&gpu, 2, 33, Weights::Q8_0(&[0; 68])).is_err());
        let m = WgpuMatrix::upload(&gpu, 2, 3, Weights::F32(&[1.0; 6])).unwrap();
        assert!(m.matmul(&[0.0; 5], 2, &mut [0.0; 4]).is_err());
    }
}
