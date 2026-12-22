use ws_quant::formats::{BLOCK, Format, QuantMatrix, dequantize_row};
use ws_quant::kquants::KMatrix;

/// A persistent worker pool per thread count, so a matrix product costs a hand-off, not thread creation.
fn pool(threads: usize) -> std::sync::Arc<rayon::ThreadPool> {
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
    /// ggml K-quants (Q2_K … Q8_K), decoded block by block.
    K(KMatrix),
    /// 16-bit floats kept as stored (half the memory of `F32`), widened as they are used.
    Half {
        rows: usize,
        cols: usize,
        data: ws_quant::blob::Halves,
        brain: bool,
    },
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

    pub fn rows(&self) -> usize {
        match self {
            Matrix::F32 { rows, .. } => *rows,
            Matrix::Quant(q) => q.rows,
            Matrix::K(k) => k.rows,
            Matrix::Half { rows, .. } => *rows,
            Matrix::Adapted { base, .. } => base.rows(),
            Matrix::Gpu { gpu, .. } => gpu.rows(),
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Matrix::F32 { cols, .. } => *cols,
            Matrix::Quant(q) => q.cols,
            Matrix::K(k) => k.cols,
            Matrix::Half { cols, .. } => *cols,
            Matrix::Adapted { base, .. } => base.cols(),
            Matrix::Gpu { gpu, .. } => gpu.cols(),
        }
    }

    /// Resident bytes.
    pub fn bytes(&self) -> usize {
        match self {
            Matrix::F32 { data, .. } => data.len() * 4,
            Matrix::Quant(q) => q.data.len(),
            Matrix::K(k) => k.data.len(),
            Matrix::Half { data, .. } => data.len() * 2,
            Matrix::Adapted { base, lora } => base.bytes() + lora.bytes(),
            Matrix::Gpu { cpu, .. } => cpu.bytes(),
        }
    }

    /// Dequantizes row `i` into `out`.
    pub fn row(&self, i: usize, out: &mut [f32]) {
        match self {
            Matrix::F32 { cols, data, .. } => out.copy_from_slice(&data[i * cols..(i + 1) * cols]),
            Matrix::Quant(q) => {
                let rb = q.format.row_bytes(q.cols);
                dequantize_row(q.format, &q.data[i * rb..(i + 1) * rb], out);
            }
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
            Matrix::Half {
                cols, data, brain, ..
            } => out
                .iter_mut()
                .zip(&data[i * cols..(i + 1) * cols])
                .for_each(|(o, b)| *o = widen(*b, *brain)),
            Matrix::Gpu { cpu, .. } => cpu.row(i, out),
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
        if matches!(self, Matrix::Adapted { .. } | Matrix::Gpu { .. })
            || rows * cols < set.min_elems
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
                ws_gpu::GpuMatrix::upload(&set.gpu, rows, cols, ws_gpu::Weights::Q8_0(&q.data))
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
        if let Err(e) = gpu.matmul(xs, batch, ys) {
            tracing::warn!("GPU matmul failed ({e}); using the CPU for this product");
            cpu.matmul(xs, batch, ys, threads);
        }
    }

    fn rows_into(&self, x: &[f32], first: usize, out: &mut [f32]) {
        match self {
            Matrix::F32 { cols, data, .. } => {
                for (r, o) in out.iter_mut().enumerate() {
                    *o = ws_quant::simd::dot(&data[(first + r) * cols..(first + r + 1) * cols], x);
                }
            }
            Matrix::Quant(q) => q.matvec_rows(x, first, out),
            Matrix::K(k) => k.matmul_rows(x, 1, first, out.len(), out),
            Matrix::Gpu { cpu, .. } => cpu.rows_into(x, first, out),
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
            Matrix::K(k) => k.matmul_rows(xs, batch, first, n, out),
            Matrix::Gpu { cpu, .. } => cpu.matmul_rows(xs, batch, first, n, out),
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
        let (rows, cols) = (self.rows(), self.cols());
        assert_eq!(xs.len(), batch * cols);
        assert_eq!(ys.len(), batch * rows);
        if matches!(self, Matrix::Gpu { .. }) {
            return self.gpu_matmul(xs, batch, ys, threads);
        }
        if batch == 1 {
            return self.matvec(xs, ys, threads);
        }
        if threads <= 1 || rows * cols * batch.min(4) < (1 << 18) {
            return self.matmul_rows(xs, batch, 0, rows, ys);
        }
        let per = rows.div_ceil(threads);
        let parts: Vec<(usize, Vec<f32>)> = pool(threads).install(|| {
            use rayon::prelude::*;
            (0..rows)
                .step_by(per)
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|first| {
                    let n = per.min(rows - first);
                    let mut local = vec![0.0f32; batch * n];
                    self.matmul_rows(xs, batch, first, n, &mut local);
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
        let per = y.len().div_ceil(threads);
        pool(threads).install(|| {
            use rayon::prelude::*;
            y.par_chunks_mut(per)
                .enumerate()
                .for_each(|(i, chunk)| self.rows_into(x, i * per, chunk));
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
