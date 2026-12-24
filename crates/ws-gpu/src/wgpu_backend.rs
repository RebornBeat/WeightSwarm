//! The wgpu backend (Vulkan, Metal, DX12, or a software Vulkan device).

use std::sync::{Arc, Mutex};

use wgpu::util::DeviceExt;

use crate::{BLOCK, DeviceInfo, Error, Result, SPARSE_BLOCK, TILE, Weights, f16_to_f32};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    F32,
    F16,
    Bf16,
    Q8,
    Q4,
    Sparse,
    Ternary,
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
            Kind::Sparse => SPARSE_BODY.to_string(),
            Kind::Ternary => TERNARY_BODY.to_string(),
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

const SPARSE_BODY: &str = r#"
        for (var blk = t; blk < part.stride; blk = blk + 64u) {
            let d = sc[row * part.stride + blk];
            let qb = (row * part.stride + blk) * 5u;
            let places = w[qb + 4u];
            var s = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
            for (var g = 0u; g < 8u; g = g + 1u) {
                let wd = w[qb + (g >> 1u)] >> (16u * (g & 1u));
                let v0 = f32(bitcast<i32>(wd << 24u) >> 24u);
                let v1 = f32(bitcast<i32>(wd << 16u) >> 24u);
                let p = places >> (4u * g);
                let k = blk * 32u + g * 4u;
                for (var j = 0u; j < 4u; j = j + 1u) {
                    if (b0 + j < call.batch) {
                        let at = (b0 + j) * cols + k;
                        s[j] = s[j] + v0 * x[at + (p & 3u)] + v1 * x[at + ((p >> 2u) & 3u)];
                    }
                }
            }
            for (var j = 0u; j < 4u; j = j + 1u) {
                acc[j] = acc[j] + d * s[j];
            }
        }
"#;

// `t` walks the words: 8 per step of 128 weights
const TERNARY_BODY: &str = r#"
        for (var i = t; i < part.stride * 8u; i = i + 64u) {
            let wd = w[row * part.stride * 8u + i];
            let base = (i >> 3u) * 128u + (i & 7u) * 4u;
            for (var e = 0u; e < 16u; e = e + 1u) {
                // bits 2e: plane e mod 4 of byte e / 4
                let k = base + (e >> 2u) + (e & 3u) * 32u;
                if (k < cols) {
                    let v = f32((wd >> (2u * e)) & 3u) - 1.0;
                    for (var j = 0u; j < 4u; j = j + 1u) {
                        if (b0 + j < call.batch) {
                            acc[j] = acc[j] + v * x[(b0 + j) * cols + k];
                        }
                    }
                }
            }
        }
"#;

/// A device, its queue and the compiled kernels. Cheap to share (`Arc`).
pub struct WgpuGpu {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    info: DeviceInfo,
    pub(crate) max_binding: u64,
    /// Layer operations: compiled kernels, commands not yet submitted, a placeholder binding.
    pub(crate) ops: Mutex<Vec<(crate::wgpu_layers::Op, Arc<wgpu::ComputePipeline>)>>,
    pub(crate) pending: Mutex<Option<wgpu::CommandEncoder>>,
    pub(crate) unit: std::sync::OnceLock<wgpu::Buffer>,
    /// The driver's compiled kernels and the file they are kept in between runs (Vulkan).
    kept: Option<(wgpu::PipelineCache, std::path::PathBuf, String)>,
    pipelines: Mutex<Vec<(Kind, Arc<Pipeline>)>>,
    io: Mutex<Io>,
}

pub(crate) struct Pipeline {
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

/// What this device's driver compiled in earlier runs. A file that is damaged or from another device or driver is not used.
fn kernel_cache(
    device: &wgpu::Device,
    ai: &wgpu::AdapterInfo,
) -> Option<(wgpu::PipelineCache, std::path::PathBuf, String)> {
    use crate::native::cache;
    let dir =
        cache::dir().filter(|_| device.features().contains(wgpu::Features::PIPELINE_CACHE))?;
    let key = cache::key(
        "wgpu",
        &wgpu::util::pipeline_cache_key(ai)?,
        &ai.driver_info,
        env!("CARGO_PKG_VERSION"),
    );
    let data = cache::load(&dir, &key);
    // SAFETY: the data was returned by `get_data` of such a cache under the same key and its checksum holds; the driver
    // checks its own header too and starts empty on a mismatch (`fallback`).
    let c = unsafe {
        device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
            label: Some("kernels"),
            data: data.as_deref(),
            fallback: true,
        })
    };
    Some((c, dir, key))
}

impl WgpuGpu {
    pub(crate) fn kept(&self) -> Option<&wgpu::PipelineCache> {
        self.kept.as_ref().map(|k| &k.0)
    }

    /// Saves the compiled kernels, after one was added.
    pub(crate) fn keep(&self) {
        if let Some((c, dir, key)) = &self.kept
            && let Some(data) = c.get_data()
        {
            crate::native::cache::store(dir, key, &data);
        }
    }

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
                required_features: adapter.features() & wgpu::Features::PIPELINE_CACHE,
                required_limits: wgpu::Limits {
                    max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
                    max_buffer_size: limits.max_buffer_size,
                    ..wgpu::Limits::downlevel_defaults()
                },
                ..Default::default()
            })
            .await
            .map_err(|e| Error::Device(e.to_string()))?;
        let kept = kernel_cache(&device, &ai);
        let max_binding =
            (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        Ok(Arc::new(WgpuGpu {
            ops: Mutex::default(),
            pending: Mutex::new(None),
            unit: Default::default(),
            device,
            queue,
            info: DeviceInfo {
                name: ai.name,
                backend: format!("{:?}", ai.backend),
                kind: format!("{:?}", ai.device_type),
            },
            max_binding,
            kept,
            pipelines: Mutex::new(Vec::new()),
            io: Mutex::new(Io::default()),
        }))
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    pub(crate) fn pipeline(&self, kind: Kind) -> Arc<Pipeline> {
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
                cache: self.kept(),
            });
        self.keep();
        let p = Arc::new(Pipeline {
            pipeline,
            weights_layout,
            io_layout,
        });
        cache.push((kind, p.clone()));
        p
    }

    pub(crate) fn storage(&self, label: &str, bytes: &[u8]) -> wgpu::Buffer {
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

    pub(crate) fn io_bind(
        &self,
        pipe: &Pipeline,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        batch: usize,
    ) -> wgpu::BindGroup {
        let g = self;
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
        g.device.create_bind_group(&wgpu::BindGroupDescriptor {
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
        })
    }

    /// Copies the first `bytes` of a mappable buffer out, waiting for the work that fills it.
    fn map_read(&self, stage: &wgpu::Buffer, bytes: u64, out: &mut [f32]) -> Result<()> {
        let slice = stage.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::Wait)
            .map_err(|e| Error::Readback(e.to_string()))?;
        rx.recv()
            .map_err(|e| Error::Readback(e.to_string()))?
            .map_err(|e| Error::Readback(e.to_string()))?;
        out.copy_from_slice(bytemuck::cast_slice(&slice.get_mapped_range()));
        stage.unmap();
        Ok(())
    }

    /// Submits the pending layer operations together with a copy of `buf`, and waits for it.
    pub(crate) fn read_back(&self, buf: &wgpu::Buffer, out: &mut [f32]) -> Result<()> {
        if out.is_empty() {
            self.flush();
            return Ok(());
        }
        let bytes = std::mem::size_of_val(out) as u64;
        let mut io = self.io.lock().unwrap_or_else(|p| p.into_inner());
        let stage = self.grown(
            &mut io.stage,
            bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let pending = self
            .pending
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        let mut enc =
            pending.unwrap_or_else(|| self.device.create_command_encoder(&Default::default()));
        enc.copy_buffer_to_buffer(buf, 0, stage, 0, bytes);
        self.queue.submit([enc.finish()]);
        self.map_read(stage, bytes, out)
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
            Weights::Sparse(b) => (
                Kind::Sparse,
                cols / BLOCK,
                cols / BLOCK * (4 + 20),
                !cols.is_multiple_of(BLOCK) || b.len() != rows * (cols / BLOCK) * SPARSE_BLOCK,
            ),
            Weights::Ternary(b) => (
                Kind::Ternary,
                cols.div_ceil(128),
                cols.div_ceil(128) * 32,
                b.len() != rows * cols.div_ceil(128) * 32,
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
                Weights::Ternary(b) => (
                    b[first * row_bytes..(first + n) * row_bytes].to_vec(),
                    Vec::new(),
                ),
                Weights::Q8_0(b) | Weights::Q4_0(b) | Weights::Sparse(b) => {
                    let bb = match kind {
                        Kind::Q8 => 34,
                        Kind::Sparse => SPARSE_BLOCK,
                        _ => 18,
                    };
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

    pub(crate) fn gpu(&self) -> &Arc<WgpuGpu> {
        &self.gpu
    }

    pub(crate) fn kind(&self) -> Kind {
        self.kind
    }

    pub(crate) fn dispatch(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        pipe: &Pipeline,
        bind: &wgpu::BindGroup,
        batch: usize,
    ) {
        pass.set_pipeline(&pipe.pipeline);
        pass.set_bind_group(1, bind, &[]);
        let limit = 65535usize;
        for part in &self.parts {
            pass.set_bind_group(0, &part.bind, &[]);
            let (gx, gy) = (part.rows.min(limit), part.rows.div_ceil(limit));
            pass.dispatch_workgroups(gx as u32, gy as u32, batch.div_ceil(TILE) as u32);
            debug_assert!(part.first + part.rows <= self.rows);
        }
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
        let bind = g.io_bind(&pipe, x, y, batch);
        let mut enc = g.device.create_command_encoder(&Default::default());
        self.dispatch(
            &mut enc.begin_compute_pass(&Default::default()),
            &pipe,
            &bind,
            batch,
        );
        enc.copy_buffer_to_buffer(y, 0, stage, 0, yb);
        g.queue.submit([enc.finish()]);
        g.map_read(stage, yb, ys)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn gpu() -> Option<Arc<WgpuGpu>> {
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

    pub(crate) fn data(n: usize, seed: u64) -> Vec<f32> {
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

    pub(crate) fn close(a: &[f32], b: &[f32], what: &str) {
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
    fn sparse_and_ternary_kernels_match_the_decoded_weights() {
        let Some(gpu) = gpu() else { return };
        for (rows, cols, batch) in [(3, 32, 1), (50, 64, 2), (129, 160, 5), (17, 2048, 4)] {
            let (mut bytes, mut wide) = quant_rows(true, rows, cols, 11);
            assert!(crate::pack_sparse(&bytes).is_none(), "nothing is zero yet");
            for (b, w) in bytes.chunks_exact_mut(34).zip(wide.chunks_exact_mut(BLOCK)) {
                for g in 0..8 {
                    // zero, one, two or three of four are dropped, but at least two
                    let gone =
                        [[0, 1, 9], [2, 3, 9], [0, 3, 1], [1, 2, 9]][(g + b[2] as usize) % 4];
                    for i in gone.into_iter().filter(|i| *i < 4) {
                        b[2 + 4 * g + i] = 0;
                        w[4 * g + i] = 0.0;
                    }
                }
            }
            let packed = crate::pack_sparse(&bytes).unwrap();
            assert_eq!(packed.len() * 34, bytes.len() * SPARSE_BLOCK);
            let xs = data(batch * cols, 3);
            let m = WgpuMatrix::upload(&gpu, rows, cols, Weights::Sparse(&packed)).unwrap();
            let mut got = vec![0.0; batch * rows];
            m.matmul(&xs, batch, &mut got).unwrap();
            let want = reference(&wide, rows, cols, &xs, batch);
            close(&got, &want, &format!("sparse {rows}x{cols} b{batch}"));
        }
        for (rows, cols, batch) in [(3, 5, 1), (50, 128, 2), (9, 300, 5), (17, 2048, 4)] {
            let w: Vec<f32> = data(rows * cols, 4)
                .iter()
                .map(|v| (v * 3.0).round().clamp(-1.0, 1.0))
                .collect();
            let row = cols.div_ceil(128) * 32;
            let mut bytes = vec![0u8; rows * row];
            for (i, w) in w.iter().enumerate() {
                let (r, c) = (i / cols, i % cols);
                bytes[r * row + c / 128 * 32 + c % 32] |= ((w + 1.0) as u8) << (2 * (c % 128 / 32));
            }
            // whole numbers, as these models' rounded inputs are: the sums are exact
            let xs: Vec<f32> = data(batch * cols, 3)
                .iter()
                .map(|v| (v * 254.0).round())
                .collect();
            let m = WgpuMatrix::upload(&gpu, rows, cols, Weights::Ternary(&bytes)).unwrap();
            let mut got = vec![0.0; batch * rows];
            m.matmul(&xs, batch, &mut got).unwrap();
            assert_eq!(got, reference(&w, rows, cols, &xs, batch));
        }
    }

    #[test]
    fn compiled_kernels_are_kept_between_devices() {
        let Some(gpu) = gpu() else { return };
        let Some((_, dir, key)) = &gpu.kept else {
            eprintln!("this driver has no pipeline cache");
            return;
        };
        let m = WgpuMatrix::upload(&gpu, 1, 1, Weights::F32(&[2.0])).unwrap();
        assert!(crate::native::cache::load(dir, key).is_some_and(|d| !d.is_empty()));
        // a second device starts from the file and computes the same
        let again = WgpuGpu::new(true).unwrap();
        let n = WgpuMatrix::upload(&again, 1, 1, Weights::F32(&[2.0])).unwrap();
        let (mut a, mut b) = ([0.0], [0.0]);
        m.matmul(&[3.0], 1, &mut a).unwrap();
        n.matmul(&[3.0], 1, &mut b).unwrap();
        assert_eq!((a, b), ([6.0], [6.0]));
    }

    #[test]
    fn a_matrix_larger_than_one_binding_is_split_and_still_exact() {
        let Some(gpu) = gpu() else { return };
        // force several parts by shrinking the binding limit on a private context
        let small = Arc::new(WgpuGpu {
            ops: Mutex::default(),
            pending: Mutex::new(None),
            unit: Default::default(),
            device: gpu.device.clone(),
            queue: gpu.queue.clone(),
            info: gpu.info.clone(),
            max_binding: 4096,
            kept: None,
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
