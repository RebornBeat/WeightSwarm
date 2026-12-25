use ws_quant::formats::{BLOCK, Format, QuantMatrix, dequantize_row};
use ws_quant::kquants::KMatrix;

/// The worker pool for `threads` threads, or fewer while [`crate::pace`] says so: a persistent one per thread count, so a matrix product costs a hand-off, not thread creation.
pub(crate) fn pool(threads: usize) -> std::sync::Arc<rayon::ThreadPool> {
    let threads = crate::pace::allowed(threads);
    static POOLS: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<usize, std::sync::Arc<rayon::ThreadPool>>>,
    > = std::sync::OnceLock::new();
    let mut m = POOLS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    m.entry(threads)
        .or_insert_with(|| {
            std::sync::Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .thread_name(|i| format!("ws-matmul-{i}"))
                    .build()
                    .expect("thread pool"),
            )
        })
        .clone()
}

/// Applies an element-wise `f(a_chunk, b_chunk)` over two equally long slices on the matrix thread pool when the work is big
/// enough to pay for the hand-off. Element-wise, so splitting changes no bit.
pub(crate) fn par_elementwise(
    threads: usize,
    a: &mut [f32],
    b: &[f32],
    f: impl Fn(&mut [f32], &[f32]) + Sync,
) {
    assert_eq!(a.len(), b.len());
    if threads <= 1 || a.len() < (1 << 15) {
        return f(a, b);
    }
    let chunk = a.len().div_ceil(threads * 4).max(1024);
    pool(threads).install(|| {
        use rayon::prelude::*;
        a.par_chunks_mut(chunk)
            .zip(b.par_chunks(chunk))
            .for_each(|(x, y)| f(x, y));
    });
}

/// As [`par_elementwise`] for one slice.
pub(crate) fn par_elementwise1(threads: usize, a: &mut [f32], f: impl Fn(&mut [f32]) + Sync) {
    if threads <= 1 || a.len() < (1 << 15) {
        return f(a);
    }
    let chunk = a.len().div_ceil(threads * 4).max(1024);
    pool(threads).install(|| {
        use rayon::prelude::*;
        a.par_chunks_mut(chunk).for_each(&f);
    });
}

fn widen_row(src: &[u16], brain: bool, out: &mut [f32]) {
    ws_quant::simd::widen_row(src, brain, out);
}

fn widen(bits: u16, brain: bool) -> f32 {
    if brain {
        half::bf16::from_bits(bits).to_f32()
    } else {
        half::f16::from_bits(bits).to_f32()
    }
}

/// A weight matrix, float or block-quantized.
#[derive(Clone, Debug)]
pub enum Matrix {
    F32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    Quant(QuantMatrix),
    /// Q8_0 or Q4_0 rearranged for this CPU's int8 instructions; always takes quantized activations.
    Packed(ws_quant::prepack::PackedMatrix),
    /// ggml K-quants (Q2_K … Q8_K), decoded block by block.
    K(KMatrix),
    /// BitNet weights of -1, 0 and +1. Rounding the inputs is part of the model.
    Bits(ws_quant::ternary::BitMatrix),
    /// 16-bit floats kept as stored (half the memory of `F32`), widened as they are used.
    Half {
        rows: usize,
        cols: usize,
        data: ws_quant::blob::Halves,
        brain: bool,
    },
    /// 8- or 4-bit floats with block scales, kept as published.
    Mini(Box<ws_quant::mini::MiniMatrix>),
    /// A base matrix with a LoRA update applied alongside it.
    Adapted {
        base: Box<Matrix>,
        lora: Box<crate::lora::Lora>,
    },
    /// Resident on a GPU for matrix products. `cpu` is the same matrix on the host: row lookups
    /// (embeddings) and a fallback if the device fails read it, so it must stay. When the weights
    /// are a mapped file this costs no extra resident memory until those rows are touched.
    Gpu {
        gpu: std::sync::Arc<ws_gpu::GpuMatrix>,
        cpu: Box<Matrix>,
    },
    /// One of another layer's matrices, so that a variant of a model (an adapter) shares its base's weights.
    Of(std::sync::Arc<crate::model::Layer>, crate::model::Role),
}

/// The device and size threshold used by [`Matrix::offload`].
struct GpuSetting {
    gpu: std::sync::Arc<ws_gpu::Gpu>,
    min_elems: usize,
}

static GPU: std::sync::RwLock<Option<GpuSetting>> = std::sync::RwLock::new(None);

/// Offloads matrices of at least `min_elems` weights to `gpu` from now on, as the loader builds
/// them. Process-wide, like the CPU thread pool.
pub fn enable_gpu(gpu: std::sync::Arc<ws_gpu::Gpu>, min_elems: usize) {
    *GPU.write().unwrap() = Some(GpuSetting { gpu, min_elems });
}

/// Stops offloading new matrices (ones already on the device stay there).
pub fn disable_gpu() {
    *GPU.write().unwrap() = None;
}

/// The device matrices are offloaded to, if any.
pub fn gpu_device() -> Option<std::sync::Arc<ws_gpu::Gpu>> {
    GPU.read().unwrap().as_ref().map(|s| s.gpu.clone())
}

impl Matrix {
    /// Keeps little-endian 16-bit floats (`brain` selects bfloat16 over IEEE half) without widening them.
    pub fn from_half_bytes(rows: usize, cols: usize, bytes: &[u8], brain: bool) -> Option<Matrix> {
        (bytes.len() == rows * cols * 2).then(|| Matrix::Half {
            rows,
            cols,
            data: ws_quant::blob::Halves::copied(bytes),
            brain,
        })
    }

    /// Like [`Matrix::from_half_bytes`], but reads the words where they lie when the blob is a
    /// suitably aligned window (a mapped file), so nothing is copied.
    pub fn from_half_blob(
        rows: usize,
        cols: usize,
        blob: &ws_quant::blob::Blob,
        brain: bool,
    ) -> Option<Matrix> {
        (blob.len() == rows * cols * 2).then(|| Matrix::Half {
            rows,
            cols,
            data: ws_quant::blob::Halves::from_le_bytes(blob),
            brain,
        })
    }

    pub fn from_f32(rows: usize, cols: usize, data: Vec<f32>) -> Matrix {
        assert_eq!(data.len(), rows * cols);
        Matrix::F32 { rows, cols, data }
    }

    /// Quantizes to `fmt` when the width allows it, otherwise keeps floats.
    pub fn quantized(rows: usize, cols: usize, data: &[f32], fmt: Format) -> Matrix {
        if cols.is_multiple_of(BLOCK) && !matches!(fmt, Format::F32 | Format::F16) {
            Matrix::Quant(QuantMatrix::quantize(fmt, data, cols, None))
        } else {
            Matrix::from_f32(rows, cols, data.to_vec())
        }
    }

    /// `self + scale·B·A` folded into one matrix: decoded row by row, updated, and stored again in
    /// `fmt` (or as f32 when `fmt` is `None`). Costs one pass at load time and nothing per token.
    pub fn merge_lora(&self, lora: &crate::lora::Lora, fmt: Option<Format>) -> Matrix {
        let (rows, cols) = (self.rows(), self.cols());
        let mut dense = vec![0.0f32; rows * cols];
        for r in 0..rows {
            self.row(r, &mut dense[r * cols..(r + 1) * cols]);
            for k in 0..lora.rank {
                let w = lora.scale * lora.b[r * lora.rank + k];
                dense[r * cols..(r + 1) * cols]
                    .iter_mut()
                    .zip(&lora.a[k * cols..(k + 1) * cols])
                    .for_each(|(o, a)| *o += w * a);
            }
        }
        match fmt {
            Some(f) => Matrix::quantized(rows, cols, &dense, f),
            None => Matrix::from_f32(rows, cols, dense),
        }
    }

    /// The matrix this one stands for, when it is shared from another layer.
    fn shared(&self) -> Option<&Matrix> {
        match self {
            Matrix::Of(l, s) => l.matrix(*s),
            _ => None,
        }
    }

    pub fn rows(&self) -> usize {
        if let Some(m) = self.shared() {
            return m.rows();
        }
        match self {
            Matrix::F32 { rows, .. } => *rows,
            Matrix::Quant(q) => q.rows,
            Matrix::Packed(p) => p.rows,
            Matrix::K(k) => k.rows,
            Matrix::Bits(b) => b.rows,
            Matrix::Mini(m) => m.rows,
            Matrix::Half { rows, .. } => *rows,
            Matrix::Adapted { base, .. } => base.rows(),
            Matrix::Gpu { gpu, .. } => gpu.rows(),
            Matrix::Of(..) => 0,
        }
    }

    pub fn cols(&self) -> usize {
        if let Some(m) = self.shared() {
            return m.cols();
        }
        match self {
            Matrix::F32 { cols, .. } => *cols,
            Matrix::Quant(q) => q.cols,
            Matrix::Packed(p) => p.cols,
            Matrix::K(k) => k.cols,
            Matrix::Bits(b) => b.cols,
            Matrix::Mini(m) => m.cols,
            Matrix::Half { cols, .. } => *cols,
            Matrix::Adapted { base, .. } => base.cols(),
            Matrix::Gpu { gpu, .. } => gpu.cols(),
            Matrix::Of(..) => 0,
        }
    }

    /// Every weight as `f32`, row by row.
    pub fn dense(&self) -> Vec<f32> {
        let (rows, cols) = (self.rows(), self.cols());
        let mut out = vec![0.0; rows * cols];
        for (i, r) in out.chunks_exact_mut(cols.max(1)).enumerate() {
            self.row(i, r);
        }
        out
    }

    /// Resident bytes.
    pub fn bytes(&self) -> usize {
        match self {
            Matrix::F32 { data, .. } => data.len() * 4,
            Matrix::Quant(q) => q.data.len(),
            Matrix::Packed(p) => p.bytes(),
            Matrix::K(k) => k.data.len(),
            Matrix::Bits(b) => b.bytes(),
            Matrix::Mini(m) => m.bytes(),
            Matrix::Half { data, .. } => data.len() * 2,
            Matrix::Adapted { base, lora } => base.bytes() + lora.bytes(),
            Matrix::Gpu { cpu, .. } => cpu.bytes(),
            // counted where it lives
            Matrix::Of(..) => 0,
        }
    }

    /// Dequantizes row `i` into `out`.
    pub fn row(&self, i: usize, out: &mut [f32]) {
        if let Some(m) = self.shared() {
            return m.row(i, out);
        }
        match self {
            Matrix::F32 { cols, data, .. } => out.copy_from_slice(&data[i * cols..(i + 1) * cols]),
            Matrix::Quant(q) => {
                let rb = q.format.row_bytes(q.cols);
                dequantize_row(q.format, &q.data[i * rb..(i + 1) * rb], out);
            }
            Matrix::Packed(p) => p.row(i, out),
            Matrix::Adapted { base, lora } => {
                base.row(i, out);
                // row i of scale·B·A = scale · Σ_k B[i,k]·A[k,:]
                for k in 0..lora.rank {
                    let w = lora.scale * lora.b[i * lora.rank + k];
                    out.iter_mut()
                        .zip(&lora.a[k * lora.cols..(k + 1) * lora.cols])
                        .for_each(|(o, a)| *o += w * a);
                }
            }
            Matrix::K(k) => k.dequantize_row(i, out),
            Matrix::Bits(b) => b.row(i, out),
            Matrix::Mini(m) => m.row(i, out),
            Matrix::Half {
                cols, data, brain, ..
            } => out
                .iter_mut()
                .zip(&data[i * cols..(i + 1) * cols])
                .for_each(|(o, b)| *o = widen(*b, *brain)),
            Matrix::Gpu { cpu, .. } => cpu.row(i, out),
            Matrix::Of(..) => unreachable!("a shared matrix names one its layer has"),
        }
    }

    /// The device copy of this matrix, when it has one.
    pub fn device_matrix(&self) -> Option<&std::sync::Arc<ws_gpu::GpuMatrix>> {
        if let Some(m) = self.shared() {
            return m.device_matrix();
        }
        match self {
            Matrix::Gpu { gpu, .. } => Some(gpu),
            _ => None,
        }
    }

    /// Moves this matrix onto the device [`enable_gpu`] set, when it is big enough and a kernel
    /// exists for its layout; otherwise returns it unchanged. Formats without a kernel (K-quants,
    /// Q4_1, Q5_x) go up dequantized to `f32`, which trades device memory for speed.
    pub fn offload(self) -> Matrix {
        let guard = GPU.read().unwrap();
        let Some(set) = guard.as_ref() else {
            return self;
        };
        let (rows, cols) = (self.rows(), self.cols());
        if matches!(
            self,
            Matrix::Adapted { .. } | Matrix::Gpu { .. } | Matrix::Of(..)
        ) || rows * cols < set.min_elems
        {
            return self;
        }
        let uploaded = match &self {
            Matrix::F32 { data, .. } => {
                ws_gpu::GpuMatrix::upload(&set.gpu, rows, cols, ws_gpu::Weights::F32(data))
            }
            Matrix::Half { data, brain, .. } => ws_gpu::GpuMatrix::upload(
                &set.gpu,
                rows,
                cols,
                ws_gpu::Weights::Half {
                    bits: data,
                    brain: *brain,
                },
            ),
            Matrix::Quant(q) if q.format == Format::Q8_0 => {
                // a pruned matrix takes less memory and half the work in its own form
                let sparse = ws_gpu::pack_sparse(&q.data);
                let weights = match &sparse {
                    Some(s) => ws_gpu::Weights::Sparse(s),
                    None => ws_gpu::Weights::Q8_0(&q.data),
                };
                ws_gpu::GpuMatrix::upload(&set.gpu, rows, cols, weights)
            }
            Matrix::Bits(b) => {
                ws_gpu::GpuMatrix::upload(&set.gpu, rows, cols, ws_gpu::Weights::Ternary(b.codes()))
            }
            Matrix::Quant(q) if q.format == Format::Q4_0 => {
                ws_gpu::GpuMatrix::upload(&set.gpu, rows, cols, ws_gpu::Weights::Q4_0(&q.data))
            }
            _ => {
                let mut wide = vec![0f32; rows * cols];
                for (r, out) in wide.chunks_mut(cols).enumerate() {
                    self.row(r, out);
                }
                ws_gpu::GpuMatrix::upload(&set.gpu, rows, cols, ws_gpu::Weights::F32(&wide))
            }
        };
        match uploaded {
            Ok(gpu) => Matrix::Gpu {
                gpu: std::sync::Arc::new(gpu),
                cpu: Box::new(self),
            },
            Err(e) => {
                tracing::warn!("GPU upload failed, keeping a {rows}×{cols} matrix on the CPU: {e}");
                self
            }
        }
    }

    fn gpu_matmul(&self, xs: &[f32], batch: usize, ys: &mut [f32], threads: usize) {
        let Matrix::Gpu { gpu, cpu } = self else {
            unreachable!()
        };
        let done = match &**cpu {
            // the device sums whole numbers; rounding the inputs and scaling the sums happen here
            Matrix::Bits(b) => {
                let (whole, worth) = b.round_inputs(xs);
                gpu.matmul(&whole, batch, ys).inspect(|()| {
                    for (y, w) in ys.chunks_exact_mut(b.rows).zip(worth) {
                        y.iter_mut().for_each(|y| *y *= w);
                    }
                })
            }
            _ => gpu.matmul(xs, batch, ys),
        };
        if let Err(e) = done {
            tracing::warn!("GPU matmul failed ({e}); using the CPU for this product");
            cpu.matmul(xs, batch, ys, threads);
        }
    }

    fn rows_into(&self, x: &[f32], first: usize, out: &mut [f32]) {
        if let Some(m) = self.shared() {
            return m.rows_into(x, first, out);
        }
        match self {
            Matrix::F32 { cols, data, .. } => {
                for (r, o) in out.iter_mut().enumerate() {
                    *o = ws_quant::simd::dot(&data[(first + r) * cols..(first + r + 1) * cols], x);
                }
            }
            Matrix::Quant(q) => q.matvec_rows(x, first, out),
            Matrix::Packed(p) => {
                let acts = ws_quant::int8::quantize_batch(x, p.cols, 1);
                p.matmul_rows(&acts, first, out.len(), out)
            }
            Matrix::K(k) => k.matmul_rows(x, 1, first, out.len(), out),
            Matrix::Bits(b) => b.matmul_rows(x, 1, first, out.len(), out),
            Matrix::Mini(m) => m.matmul_rows(x, 1, first, out.len(), out),
            Matrix::Gpu { cpu, .. } => cpu.rows_into(x, first, out),
            Matrix::Of(..) => unreachable!("a shared matrix names one its layer has"),
            Matrix::Adapted { base, lora } => {
                base.rows_into(x, first, out);
                let mut t = vec![0.0f32; lora.rank];
                lora.project(x, &mut t);
                lora.add_rows(&t, first, out);
            }
            Matrix::Half {
                cols, data, brain, ..
            } => {
                let mut tmp = vec![0f32; *cols];
                for (r, o) in out.iter_mut().enumerate() {
                    widen_row(
                        &data[(first + r) * cols..(first + r + 1) * cols],
                        *brain,
                        &mut tmp,
                    );
                    *o = ws_quant::simd::dot(&tmp, x);
                }
            }
        }
    }

    fn matmul_rows(&self, xs: &[f32], batch: usize, first: usize, n: usize, out: &mut [f32]) {
        if let Some(m) = self.shared() {
            return m.matmul_rows(xs, batch, first, n, out);
        }
        match self {
            Matrix::F32 { cols, data, .. } => {
                for r in 0..n {
                    ws_quant::simd::dot_batch(
                        &data[(first + r) * cols..(first + r + 1) * cols],
                        xs,
                        batch,
                        out.get_mut(r..).unwrap_or_default(),
                        n,
                    );
                }
            }
            Matrix::Quant(q) => q.matmul_rows(xs, batch, first, n, out),
            Matrix::Packed(p) => {
                let acts = ws_quant::int8::quantize_batch(xs, p.cols, batch);
                p.matmul_rows(&acts, first, n, out)
            }
            Matrix::K(k) => k.matmul_rows(xs, batch, first, n, out),
            Matrix::Bits(b) => b.matmul_rows(xs, batch, first, n, out),
            Matrix::Mini(m) => m.matmul_rows(xs, batch, first, n, out),
            Matrix::Gpu { cpu, .. } => cpu.matmul_rows(xs, batch, first, n, out),
            Matrix::Of(..) => unreachable!("a shared matrix names one its layer has"),
            Matrix::Adapted { base, lora } => {
                base.matmul_rows(xs, batch, first, n, out);
                let mut t = vec![0.0f32; lora.rank];
                for b in 0..batch {
                    lora.project(&xs[b * lora.cols..(b + 1) * lora.cols], &mut t);
                    lora.add_rows(&t, first, &mut out[b * n..(b + 1) * n]);
                }
            }
            Matrix::Half {
                cols, data, brain, ..
            } => {
                let mut tmp = vec![0f32; *cols];
                for r in 0..n {
                    widen_row(
                        &data[(first + r) * cols..(first + r + 1) * cols],
                        *brain,
                        &mut tmp,
                    );
                    ws_quant::simd::dot_batch(
                        &tmp,
                        xs,
                        batch,
                        out.get_mut(r..).unwrap_or_default(),
                        n,
                    );
                }
            }
        }
    }

    /// `Y = X·Wᵀ` for `batch` input vectors laid out back to back
    /// (`xs: batch × cols`, `ys: batch × rows`). Quantized weights are decoded
    /// once for the whole batch. Each output is bit-identical to what
    /// [`matvec`](Self::matvec) gives for that input alone.
    pub fn matmul(&self, xs: &[f32], batch: usize, ys: &mut [f32], threads: usize) {
        if let Some(m) = self.shared() {
            return m.matmul(xs, batch, ys, threads);
        }
        self.matmul_pre(xs, batch, None, ys, threads)
    }

    /// The int8 inputs for products with `self`, quantized once (in parallel across the batch) so several matrices that read the
    /// same input (query/key/value, gate/up) and every thread splitting the rows can share them. `None` when this matrix does
    /// not take the int8 path.
    pub fn quantize_inputs(
        &self,
        xs: &[f32],
        batch: usize,
        threads: usize,
    ) -> Option<Vec<ws_quant::int8::QuantizedActs>> {
        let cols = self.int8_cols()?;
        Some(if threads > 1 && batch >= 8 {
            pool(threads).install(|| {
                use rayon::prelude::*;
                (0..batch)
                    .into_par_iter()
                    .map(|b| ws_quant::int8::quantize_acts(&xs[b * cols..(b + 1) * cols]))
                    .collect()
            })
        } else {
            ws_quant::int8::quantize_batch(xs, cols, batch)
        })
    }

    /// Several matrices applied to the same inputs (`outs[i] = mats[i] · xs`), quantizing the inputs once for all of them.
    /// Each output is bit-identical to calling [`matmul`](Self::matmul) on that matrix alone.
    pub fn matmul_shared(
        mats: &[&Matrix],
        xs: &[f32],
        batch: usize,
        outs: &mut [&mut [f32]],
        threads: usize,
    ) {
        assert_eq!(mats.len(), outs.len());
        let resolved: Vec<&Matrix> = mats.iter().map(|m| m.shared().unwrap_or(m)).collect();
        let mats = &resolved[..];
        // A single input (decode): one parallel region for the whole group instead of one per matrix.
        let plain = |m: &&Matrix| !matches!(m, Matrix::Gpu { .. } | Matrix::Adapted { .. });
        if batch == 1
            && threads > 1
            && mats.iter().all(plain)
            && mats.iter().map(|m| m.rows() * m.cols()).sum::<usize>() >= (1 << 18)
        {
            let cols = mats[0].cols();
            assert!(mats.iter().all(|m| m.cols() == cols));
            assert_eq!(xs.len(), cols);
            let acts = mats[0].quantize_inputs(xs, 1, 1);
            let mut tasks: Vec<(&Matrix, usize, &mut [f32])> = Vec::new();
            for (m, out) in mats.iter().zip(outs.iter_mut()) {
                assert_eq!(out.len(), m.rows());
                // several chunks per thread, handed out dynamically, so a slow core or a busy neighbour does not stall the rest
                let chunk = out.len().div_ceil(threads * 4).next_multiple_of(16);
                for (i, c) in out.chunks_mut(chunk).enumerate() {
                    tasks.push((m, i * chunk, c));
                }
            }
            pool(threads).install(|| {
                use rayon::prelude::*;
                tasks
                    .into_par_iter()
                    .for_each(|(m, first, out)| match &acts {
                        Some(a) if m.int8_cols().is_some() => {
                            m.rows_from_acts(a, first, out.len(), out)
                        }
                        _ => m.rows_into(xs, first, out),
                    });
            });
            return;
        }
        let acts = mats
            .first()
            .and_then(|m| m.quantize_inputs(xs, batch, threads));
        for (m, out) in mats.iter().zip(outs.iter_mut()) {
            // matrices of one group may differ in format (e.g. a K-quant next to a Q8_0): each takes its own path
            let own = if acts.is_some() && m.int8_cols() == mats[0].int8_cols() {
                acts.as_deref()
            } else {
                None
            };
            m.matmul_pre(xs, batch, own, out, threads);
        }
    }

    /// The width of this matrix when its products take int8 activations.
    fn int8_cols(&self) -> Option<usize> {
        match self.shared().unwrap_or(self) {
            Matrix::Quant(q) if q.uses_int8() => Some(q.cols),
            Matrix::Packed(p) => Some(p.cols),
            _ => None,
        }
    }

    /// Rows `first .. first + n` applied to inputs from [`quantize_inputs`](Self::quantize_inputs). Only for matrices with
    /// [`int8_cols`](Self::int8_cols).
    fn rows_from_acts(
        &self,
        acts: &[ws_quant::int8::QuantizedActs],
        first: usize,
        n: usize,
        out: &mut [f32],
    ) {
        match self.shared().unwrap_or(self) {
            Matrix::Quant(q) => q.matmul_rows_acts(acts, first, n, out),
            Matrix::Packed(p) => p.matmul_rows(acts, first, n, out),
            _ => unreachable!("checked by `int8_cols`"),
        }
    }

    /// Rearranges a Q8_0 or Q4_0 matrix for this CPU's int8 kernels, when that pays and the int8 path is on. The weights are
    /// copied: a matrix that was a view of a mapped file becomes ordinary memory.
    pub fn prepack(&mut self) {
        if let Matrix::Quant(q) = self
            && q.uses_int8()
            && ws_quant::prepack::worthwhile()
            && let Some(p) = ws_quant::prepack::PackedMatrix::new(q)
        {
            *self = Matrix::Packed(p);
        } else if let Matrix::Adapted { base, .. } = self {
            base.prepack();
        }
    }

    /// [`prepack`](Self::prepack) for many matrices, on the thread pool.
    pub fn prepack_all(mats: Vec<&mut Matrix>, threads: usize) {
        pool(threads.max(1)).install(|| {
            use rayon::prelude::*;
            mats.into_par_iter().for_each(Matrix::prepack);
        });
    }

    fn matmul_pre(
        &self,
        xs: &[f32],
        batch: usize,
        pre: Option<&[ws_quant::int8::QuantizedActs]>,
        ys: &mut [f32],
        threads: usize,
    ) {
        if let Some(m) = self.shared() {
            return m.matmul_pre(xs, batch, pre, ys, threads);
        }
        let (rows, cols) = (self.rows(), self.cols());
        assert_eq!(xs.len(), batch * cols);
        assert_eq!(ys.len(), batch * rows);
        if matches!(self, Matrix::Gpu { .. }) {
            return self.gpu_matmul(xs, batch, ys, threads);
        }
        if batch == 1 {
            return self.matvec(xs, ys, threads);
        }
        // quantize the inputs once for every thread (each used to quantize the whole batch itself)
        let own;
        let acts = match pre {
            Some(a) => Some(a),
            None if threads > 1 && batch > 1 => {
                own = self.quantize_inputs(xs, batch, threads);
                own.as_deref()
            }
            None => None,
        };
        let rows_of = |first: usize, n: usize, out: &mut [f32]| match acts {
            Some(a) if self.int8_cols().is_some() => self.rows_from_acts(a, first, n, out),
            _ => self.matmul_rows(xs, batch, first, n, out),
        };
        if threads <= 1 || rows * cols * batch.min(4) < (1 << 18) {
            return rows_of(0, rows, ys);
        }
        // whole groups of packed rows, so no group is computed twice
        let per = rows.div_ceil(threads).next_multiple_of(16);
        let parts: Vec<(usize, Vec<f32>)> = pool(threads).install(|| {
            use rayon::prelude::*;
            (0..rows)
                .step_by(per)
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|first| {
                    let n = per.min(rows - first);
                    let mut local = vec![0.0f32; batch * n];
                    rows_of(first, n, &mut local);
                    (first, local)
                })
                .collect()
        });
        for (first, local) in parts {
            let n = local.len() / batch;
            for b in 0..batch {
                ys[b * rows + first..b * rows + first + n]
                    .copy_from_slice(&local[b * n..(b + 1) * n]);
            }
        }
    }

    /// `y = W·x`, split across `threads` when the matrix is big enough to pay for it.
    pub fn matvec(&self, x: &[f32], y: &mut [f32], threads: usize) {
        if let Some(m) = self.shared() {
            return m.matvec(x, y, threads);
        }
        assert_eq!(x.len(), self.cols());
        assert_eq!(y.len(), self.rows());
        if matches!(self, Matrix::Gpu { .. }) {
            return self.gpu_matmul(x, 1, y, threads);
        }
        let work = self.rows() * self.cols();
        if threads <= 1 || work < (1 << 18) {
            self.rows_into(x, 0, y);
            return;
        }
        // several chunks per thread, handed out dynamically (see `matmul_shared`); the input is quantized once for all of them
        let per = y.len().div_ceil(threads * 4).next_multiple_of(16);
        let acts = self.quantize_inputs(x, 1, 1);
        pool(threads).install(|| {
            use rayon::prelude::*;
            y.par_chunks_mut(per)
                .enumerate()
                .for_each(|(i, chunk)| match &acts {
                    Some(a) => self.rows_from_acts(a, i * per, chunk.len(), chunk),
                    _ => self.rows_into(x, i * per, chunk),
                });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn threaded_and_serial_matvec_agree_for_float_and_quantized() {
        let (rows, cols) = (700, 512); // large enough to take the threaded path
        let w = data(rows * cols, 1);
        let x = data(cols, 2);
        for m in [
            Matrix::from_f32(rows, cols, w.clone()),
            Matrix::quantized(rows, cols, &w, Format::Q8_0),
        ] {
            let (mut a, mut b) = (vec![0.0; rows], vec![0.0; rows]);
            m.matvec(&x, &mut a, 1);
            m.matvec(&x, &mut b, 4);
            assert_eq!(a, b, "splitting rows must not change a single bit");
        }
    }

    #[test]
    fn batched_matmul_matches_independent_matvecs_bit_for_bit() {
        let (rows, cols, batch) = (600, 512, 6);
        let w = data(rows * cols, 5);
        let xs = data(batch * cols, 6);
        for m in [
            Matrix::from_f32(rows, cols, w.clone()),
            Matrix::quantized(rows, cols, &w, Format::Q8_0),
            Matrix::quantized(rows, cols, &w, Format::Q4_0),
        ] {
            for threads in [1, 4] {
                let mut ys = vec![0.0; batch * rows];
                m.matmul(&xs, batch, &mut ys, threads);
                for b in 0..batch {
                    let mut y = vec![0.0; rows];
                    m.matvec(&xs[b * cols..(b + 1) * cols], &mut y, 1);
                    assert_eq!(
                        &ys[b * rows..(b + 1) * rows],
                        &y[..],
                        "input {b}, {threads} threads"
                    );
                }
            }
        }
    }

    #[test]
    fn an_adapted_matrix_equals_the_merged_dense_matrix_and_zero_scale_changes_nothing() {
        use crate::lora::Lora;
        let (rows, cols, rank, batch) = (50, 64, 4, 3);
        let w = data(rows * cols, 21);
        let (a, b) = (data(rank * cols, 22), data(rows * rank, 23));
        let xs = data(batch * cols, 24);
        for base in [
            Matrix::from_f32(rows, cols, w.clone()),
            Matrix::quantized(rows, cols, &w, Format::Q8_0),
        ] {
            let lora = Lora::new(a.clone(), b.clone(), rank, rows, cols, 0.7).unwrap();
            let adapted = Matrix::Adapted {
                base: Box::new(base.clone()),
                lora: Box::new(lora.clone()),
            };
            // reference: dequantized base + dense update, applied as one matrix
            let mut merged = vec![0.0f32; rows * cols];
            for r in 0..rows {
                base.row(r, &mut merged[r * cols..(r + 1) * cols]);
            }
            merged
                .iter_mut()
                .zip(lora.dense())
                .for_each(|(m, d)| *m += d);
            let reference = Matrix::from_f32(rows, cols, merged);
            for threads in [1, 3] {
                let (mut y1, mut y2) = (vec![0.0; batch * rows], vec![0.0; batch * rows]);
                adapted.matmul(&xs, batch, &mut y1, threads);
                reference.matmul(&xs, batch, &mut y2, threads);
                assert!(
                    y1.iter()
                        .zip(&y2)
                        .all(|(p, q)| (p - q).abs() < 1e-4 * q.abs().max(1.0)),
                    "threads {threads}"
                );
            }
            let (mut r1, mut r2) = (vec![0.0; cols], vec![0.0; cols]);
            adapted.row(9, &mut r1);
            reference.row(9, &mut r2);
            assert!(r1.iter().zip(&r2).all(|(p, q)| (p - q).abs() < 1e-5));
            // scale 0: exactly the base
            let off = Matrix::Adapted {
                base: Box::new(base.clone()),
                lora: Box::new(Lora::new(a.clone(), b.clone(), rank, rows, cols, 0.0).unwrap()),
            };
            let (mut y3, mut y4) = (vec![0.0; batch * rows], vec![0.0; batch * rows]);
            off.matmul(&xs, batch, &mut y3, 1);
            base.matmul(&xs, batch, &mut y4, 1);
            assert_eq!(y3, y4);
            assert!(adapted.bytes() > base.bytes());
        }
    }

    #[test]
    fn half_precision_matrices_compute_exactly_what_their_widened_values_would() {
        let (rows, cols, batch) = (40, 96, 3);
        let w = data(rows * cols, 8);
        let xs = data(batch * cols, 9);
        for brain in [false, true] {
            let bytes: Vec<u8> = w
                .iter()
                .flat_map(|v| {
                    if brain {
                        half::bf16::from_f32(*v).to_le_bytes()
                    } else {
                        half::f16::from_f32(*v).to_le_bytes()
                    }
                })
                .collect();
            let h = Matrix::from_half_bytes(rows, cols, &bytes, brain).unwrap();
            let widened: Vec<f32> = bytes
                .chunks_exact(2)
                .map(|c| widen(u16::from_le_bytes([c[0], c[1]]), brain))
                .collect();
            let f = Matrix::from_f32(rows, cols, widened.clone());
            assert_eq!(h.bytes() * 2, f.bytes());
            let (mut a, mut b) = (vec![0.0; batch * rows], vec![0.0; batch * rows]);
            h.matmul(&xs, batch, &mut a, 2);
            f.matmul(&xs, batch, &mut b, 2);
            assert_eq!(a, b, "brain={brain}");
            let (mut r1, mut r2) = (vec![0.0; cols], vec![0.0; cols]);
            h.row(7, &mut r1);
            f.row(7, &mut r2);
            assert_eq!(r1, r2);
        }
        assert!(Matrix::from_half_bytes(2, 2, &[0; 7], false).is_none());
    }

    #[test]
    fn row_access_matches_the_stored_values_and_quantization_saves_memory() {
        let w = data(4 * 64, 3);
        let f = Matrix::from_f32(4, 64, w.clone());
        let q = Matrix::quantized(4, 64, &w, Format::Q8_0);
        let (mut r1, mut r2) = (vec![0.0; 64], vec![0.0; 64]);
        f.row(2, &mut r1);
        q.row(2, &mut r2);
        assert_eq!(r1, w[128..192]);
        assert!(r1.iter().zip(&r2).all(|(a, b)| (a - b).abs() < 0.01));
        assert!(q.bytes() < f.bytes() / 3);
        // widths that do not fit a block stay float
        assert!(matches!(
            Matrix::quantized(2, 10, &data(20, 4), Format::Q4_0),
            Matrix::F32 { .. }
        ));
    }
}
