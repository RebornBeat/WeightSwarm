//! Block quantization formats with the exact ggml byte layouts, so the
//! produced tensors are readable by llama.cpp-compatible loaders.

use half::f16;

pub const BLOCK: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Format {
    F32,
    F16,
    Q8_0,
    Q5_1,
    Q5_0,
    Q4_1,
    Q4_0,
}

impl Format {
    pub const ALL: [Format; 7] = [
        Format::F32,
        Format::F16,
        Format::Q8_0,
        Format::Q5_1,
        Format::Q5_0,
        Format::Q4_1,
        Format::Q4_0,
    ];
    pub const QUANTISED: [Format; 5] = [
        Format::Q8_0,
        Format::Q5_1,
        Format::Q5_0,
        Format::Q4_1,
        Format::Q4_0,
    ];

    /// Elements per block.
    pub fn block_elems(self) -> usize {
        match self {
            Format::F32 | Format::F16 => 1,
            _ => BLOCK,
        }
    }

    /// Bytes per block.
    pub fn block_bytes(self) -> usize {
        match self {
            Format::F32 => 4,
            Format::F16 => 2,
            Format::Q8_0 => 34,
            Format::Q5_1 => 24,
            Format::Q5_0 => 22,
            Format::Q4_1 => 20,
            Format::Q4_0 => 18,
        }
    }

    /// The GGUF/ggml type id.
    pub fn ggml_type(self) -> u32 {
        match self {
            Format::F32 => 0,
            Format::F16 => 1,
            Format::Q4_0 => 2,
            Format::Q4_1 => 3,
            Format::Q5_0 => 6,
            Format::Q5_1 => 7,
            Format::Q8_0 => 8,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Format::F32 => "F32",
            Format::F16 => "F16",
            Format::Q8_0 => "Q8_0",
            Format::Q5_1 => "Q5_1",
            Format::Q5_0 => "Q5_0",
            Format::Q4_1 => "Q4_1",
            Format::Q4_0 => "Q4_0",
        }
    }

    pub fn parse(s: &str) -> Option<Format> {
        Format::ALL
            .into_iter()
            .find(|f| f.name().eq_ignore_ascii_case(s))
    }

    /// Bits per weight including the per-block scales (the figure that
    /// matters for memory traffic; "Q4" alone says nothing).
    pub fn bits_per_weight(self) -> f64 {
        self.block_bytes() as f64 * 8.0 / self.block_elems() as f64
    }

    pub fn row_bytes(self, cols: usize) -> usize {
        cols / self.block_elems() * self.block_bytes()
    }
}

fn round_ties_away(x: f32) -> f32 {
    x.round()
}

/// Quantizes one block of 32 values. `w` are optional per-element
/// importance weights (e.g. squared activation magnitudes of the input
/// channel); when given, the scale is searched to minimise weighted error.
fn quantize_block(fmt: Format, v: &[f32], w: Option<&[f32]>, out: &mut Vec<u8>) {
    debug_assert!(v.len() == fmt.block_elems());
    match fmt {
        Format::Q8_0 => {
            let amax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
            let mut best_d = amax / 127.0;
            if let Some(w) = w {
                best_d = search_scale(v, w, best_d, 127.0, -127.0, |x, d| {
                    round_ties_away(x / d).clamp(-127.0, 127.0) * d
                });
            }
            let d16 = f16::from_f32(best_d);
            let d = d16.to_f32();
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&d16.to_le_bytes());
            out.extend(
                v.iter()
                    .map(|x| round_ties_away(x * id).clamp(-127.0, 127.0) as i8 as u8),
            );
        }
        Format::Q4_0 | Format::Q5_0 => {
            let (levels, offset) = if fmt == Format::Q4_0 {
                (15.0f32, 8.0f32)
            } else {
                (31.0, 16.0)
            };
            // the signed element of largest magnitude defines the scale
            let mut maxv = 0f32;
            let mut amax = 0f32;
            for &x in v {
                if x.abs() > amax {
                    amax = x.abs();
                    maxv = x;
                }
            }
            let mut d = maxv / -offset;
            if let Some(w) = w {
                d = search_scale(v, w, d, 0.0, 0.0, move |x, d| {
                    ((x / d + offset + 0.5).floor().clamp(0.0, levels) - offset) * d
                });
            }
            let d16 = f16::from_f32(d);
            let d = d16.to_f32();
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&d16.to_le_bytes());
            let q: Vec<u8> = v
                .iter()
                .map(|x| ((x * id + offset + 0.5).floor().clamp(0.0, levels)) as u8)
                .collect();
            if fmt == Format::Q4_0 {
                out.extend((0..16).map(|j| (q[j] & 0xF) | ((q[j + 16] & 0xF) << 4)));
            } else {
                let mut qh = 0u32;
                for j in 0..16 {
                    qh |= (((q[j] >> 4) & 1) as u32) << j;
                    qh |= (((q[j + 16] >> 4) & 1) as u32) << (j + 16);
                }
                out.extend_from_slice(&qh.to_le_bytes());
                out.extend((0..16).map(|j| (q[j] & 0xF) | ((q[j + 16] & 0xF) << 4)));
            }
        }
        Format::Q4_1 | Format::Q5_1 => {
            let levels = if fmt == Format::Q4_1 { 15.0f32 } else { 31.0 };
            let (mn, mx) = v
                .iter()
                .fold((f32::MAX, f32::MIN), |(a, b), x| (a.min(*x), b.max(*x)));
            let d = (mx - mn) / levels;
            let d16 = f16::from_f32(d);
            let m16 = f16::from_f32(mn);
            let (d, m) = (d16.to_f32(), m16.to_f32());
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&d16.to_le_bytes());
            out.extend_from_slice(&m16.to_le_bytes());
            let q: Vec<u8> = v
                .iter()
                .map(|x| ((x - m) * id + 0.5).floor().clamp(0.0, levels) as u8)
                .collect();
            if fmt == Format::Q5_1 {
                let mut qh = 0u32;
                for j in 0..16 {
                    qh |= (((q[j] >> 4) & 1) as u32) << j;
                    qh |= (((q[j + 16] >> 4) & 1) as u32) << (j + 16);
                }
                out.extend_from_slice(&qh.to_le_bytes());
            }
            out.extend((0..16).map(|j| (q[j] & 0xF) | ((q[j + 16] & 0xF) << 4)));
        }
        Format::F32 => {
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        Format::F16 => {
            for x in v {
                out.extend_from_slice(&f16::from_f32(*x).to_le_bytes());
            }
        }
    }
}

/// Searches a multiplier around `d0` that minimises importance-weighted
/// squared error under the supplied reconstruction function.
fn search_scale(
    v: &[f32],
    w: &[f32],
    d0: f32,
    _hi: f32,
    _lo: f32,
    recon: impl Fn(f32, f32) -> f32,
) -> f32 {
    if d0 == 0.0 || !d0.is_finite() {
        return d0;
    }
    let err = |d: f32| -> f32 {
        v.iter()
            .zip(w)
            .map(|(x, wi)| wi * (x - recon(*x, d)).powi(2))
            .sum()
    };
    let mut best = (err(d0), d0);
    for k in -24i32..=24 {
        if k == 0 {
            continue;
        }
        let d = d0 * (1.0 + k as f32 * 0.01);
        let e = err(d);
        if e < best.0 {
            best = (e, d);
        }
    }
    best.1
}

/// Quantizes a row-major `rows × cols` matrix (`cols` a multiple of 32 for
/// block formats). `importance` has one weight per column (input channel).
pub fn quantize_weighted(
    fmt: Format,
    data: &[f32],
    cols: usize,
    importance: Option<&[f32]>,
) -> Vec<u8> {
    assert!(
        cols > 0 && data.len().is_multiple_of(cols),
        "data must be whole rows"
    );
    assert!(
        cols.is_multiple_of(fmt.block_elems()),
        "cols must be a multiple of the block size"
    );
    if let Some(i) = importance {
        assert_eq!(i.len(), cols);
    }
    let mut out = Vec::with_capacity(data.len() / fmt.block_elems() * fmt.block_bytes());
    for row in data.chunks(cols) {
        match fmt {
            Format::F32 | Format::F16 => {
                for x in row {
                    quantize_block(fmt, std::slice::from_ref(x), None, &mut out);
                }
            }
            _ => {
                for (bi, block) in row.chunks(BLOCK).enumerate() {
                    let w = importance.map(|i| &i[bi * BLOCK..(bi + 1) * BLOCK]);
                    quantize_block(fmt, block, w, &mut out);
                }
            }
        }
    }
    out
}

#[inline(always)]
pub fn dequantize_row(fmt: Format, bytes: &[u8], out: &mut [f32]) {
    match fmt {
        Format::F32 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        Format::F16 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *o = f16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        _ => {
            #[cfg(target_arch = "x86_64")]
            if crate::simd::use_avx2() {
                // SAFETY: AVX2 verified; slices are trimmed to whole blocks (a ragged tail would otherwise be dropped silently)
                let blocks = bytes.len() / fmt.block_bytes();
                let (bytes, out) = (
                    &bytes[..blocks * fmt.block_bytes()],
                    &mut out[..blocks * BLOCK],
                );
                unsafe {
                    match fmt {
                        Format::Q8_0 => crate::simd::decode::q8_0_row(bytes, out),
                        Format::Q4_0 => crate::simd::decode::q4_0_row(bytes, out),
                        Format::Q4_1 => crate::simd::decode::q4_1_row(bytes, out),
                        Format::Q5_0 => crate::simd::decode::q5_0_row(bytes, out),
                        Format::Q5_1 => crate::simd::decode::q5_1_row(bytes, out),
                        Format::F32 | Format::F16 => unreachable!("handled above"),
                    }
                }
                return;
            }
            for (blk, o) in bytes
                .chunks_exact(fmt.block_bytes())
                .zip(out.chunks_exact_mut(BLOCK))
            {
                dequantize_block(fmt, blk, o);
            }
        }
    }
}

/// Decode a row once into a cache-resident buffer, then one dot per input.
#[inline(always)]
fn matmul_rows_body(
    m: &QuantMatrix,
    xs: &[f32],
    batch: usize,
    first_row: usize,
    n_rows: usize,
    out: &mut [f32],
) {
    let rb = m.format.row_bytes(m.cols);
    let mut row = vec![0f32; m.cols];
    for r in 0..n_rows {
        dequantize_row(
            m.format,
            &m.data[(first_row + r) * rb..(first_row + r + 1) * rb],
            &mut row,
        );
        crate::simd::dot_batch(
            &row,
            xs,
            batch,
            out.get_mut(r..).unwrap_or_default(),
            n_rows,
        );
    }
}

/// The same body compiled with AVX2 enabled, so the decode loops vectorise too.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_rows_avx2(
    m: &QuantMatrix,
    xs: &[f32],
    batch: usize,
    first_row: usize,
    n_rows: usize,
    out: &mut [f32],
) {
    matmul_rows_body(m, xs, batch, first_row, n_rows, out)
}

#[inline(always)]
fn dequantize_block(fmt: Format, b: &[u8], o: &mut [f32]) {
    let d = crate::simd::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    match fmt {
        Format::Q8_0 => {
            for (x, q) in o.iter_mut().zip(&b[2..34]) {
                *x = (*q as i8) as f32 * d;
            }
        }
        Format::Q4_0 => {
            for j in 0..16 {
                o[j] = ((b[2 + j] & 0xF) as i32 - 8) as f32 * d;
                o[j + 16] = ((b[2 + j] >> 4) as i32 - 8) as f32 * d;
            }
        }
        Format::Q4_1 => {
            let m = crate::simd::f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
            for j in 0..16 {
                o[j] = (b[4 + j] & 0xF) as f32 * d + m;
                o[j + 16] = (b[4 + j] >> 4) as f32 * d + m;
            }
        }
        Format::Q5_0 => {
            let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
            for j in 0..16 {
                let lo = ((b[6 + j] & 0xF) as u32 | (((qh >> j) & 1) << 4)) as i32 - 16;
                let hi = ((b[6 + j] >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4)) as i32 - 16;
                o[j] = lo as f32 * d;
                o[j + 16] = hi as f32 * d;
            }
        }
        Format::Q5_1 => {
            let m = crate::simd::f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
            let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            for j in 0..16 {
                let lo = (b[8 + j] & 0xF) as u32 | (((qh >> j) & 1) << 4);
                let hi = (b[8 + j] >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4);
                o[j] = lo as f32 * d + m;
                o[j + 16] = hi as f32 * d + m;
            }
        }
        Format::F32 | Format::F16 => unreachable!("handled by dequantize_row"),
    }
}

/// A quantized row-major matrix.
#[derive(Clone, Debug)]
pub struct QuantMatrix {
    pub format: Format,
    pub rows: usize,
    pub cols: usize,
    pub data: crate::blob::Blob,
}

impl QuantMatrix {
    pub fn quantize(
        fmt: Format,
        data: &[f32],
        cols: usize,
        importance: Option<&[f32]>,
    ) -> QuantMatrix {
        QuantMatrix {
            format: fmt,
            rows: data.len() / cols,
            cols,
            data: quantize_weighted(fmt, data, cols, importance).into(),
        }
    }

    pub fn from_bytes(
        fmt: Format,
        rows: usize,
        cols: usize,
        data: impl Into<crate::blob::Blob>,
    ) -> Option<QuantMatrix> {
        let data = data.into();
        (data.len() == rows * fmt.row_bytes(cols)).then_some(QuantMatrix {
            format: fmt,
            rows,
            cols,
            data,
        })
    }

    pub fn dequantize(&self) -> Vec<f32> {
        let rb = self.format.row_bytes(self.cols);
        let mut out = vec![0f32; self.rows * self.cols];
        for (r, o) in self
            .data
            .chunks_exact(rb)
            .zip(out.chunks_exact_mut(self.cols))
        {
            dequantize_row(self.format, r, o);
        }
        out
    }

    /// `y = W · x` computed directly on the quantized blocks (no full
    /// dequantization), the way an inference kernel consumes them.
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        assert_eq!(y.len(), self.rows);
        self.matvec_rows(x, 0, y);
    }

    /// Computes rows `first_row .. first_row + out.len()` of `W·x` into
    /// `out`, so callers can split the work across threads.
    pub fn matvec_rows(&self, x: &[f32], first_row: usize, out: &mut [f32]) {
        // one implementation for any batch size, so batched and single results are identical
        self.matmul_rows(x, 1, first_row, out.len(), out);
    }
}

impl QuantMatrix {
    /// Whether products with this matrix take the int8 path (and so can share quantized inputs).
    pub fn uses_int8(&self) -> bool {
        crate::int8::enabled()
            && crate::int8::supports(self.format)
            && self.cols.is_multiple_of(BLOCK)
    }

    /// [`matmul_rows`](Self::matmul_rows) for inputs already quantized with [`crate::int8::quantize_batch`]; only valid
    /// when [`uses_int8`](Self::uses_int8). Same bits as quantizing inside the call.
    pub fn matmul_rows_acts(
        &self,
        acts: &[crate::int8::QuantizedActs],
        first_row: usize,
        n_rows: usize,
        out: &mut [f32],
    ) {
        assert!(self.uses_int8());
        assert_eq!(out.len(), acts.len() * n_rows);
        assert!(first_row + n_rows <= self.rows, "row range out of bounds");
        crate::int8::matmul_rows_acts(
            self.format,
            &self.data,
            self.cols,
            acts,
            first_row,
            n_rows,
            out,
        );
    }

    /// Batched `Y = X·Wᵀ` for rows `first_row .. first_row + n_rows`: `xs` holds
    /// `batch` input vectors back to back (`batch × cols`) and `out` receives
    /// `batch × n_rows` values (`out[b * n_rows + r]`). Each weight block is
    /// decoded once and applied to every input, so the cost of reading and
    /// unpacking the weights is shared across the batch. Per-input results are
    /// bit-identical to [`matvec_rows`](Self::matvec_rows).
    pub fn matmul_rows(
        &self,
        xs: &[f32],
        batch: usize,
        first_row: usize,
        n_rows: usize,
        out: &mut [f32],
    ) {
        assert_eq!(xs.len(), batch * self.cols);
        assert_eq!(out.len(), batch * n_rows);
        assert!(first_row + n_rows <= self.rows, "row range out of bounds");
        if crate::int8::enabled()
            && crate::int8::supports(self.format)
            && self.cols.is_multiple_of(BLOCK)
        {
            return crate::int8::matmul_rows(
                self.format,
                &self.data,
                self.cols,
                xs,
                batch,
                first_row,
                n_rows,
                out,
            );
        }
        #[cfg(target_arch = "x86_64")]
        if crate::simd::use_avx2() {
            // SAFETY: `use_avx2` verified AVX2 and FMA support.
            return unsafe { matmul_rows_avx2(self, xs, batch, first_row, n_rows, out) };
        }
        matmul_rows_body(self, xs, batch, first_row, n_rows, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gaussian(n: usize, seed: u64) -> Vec<f32> {
        let mut rng = ws_telemetry::stats::Rng::new(seed);
        (0..n)
            .map(|_| {
                let (u1, u2) = (rng.unit().max(1e-12), rng.unit());
                ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32 * 0.02
            })
            .collect()
    }

    #[test]
    fn sizes_match_ggml_and_the_gguf_parser() {
        for f in Format::QUANTISED {
            let m = QuantMatrix::quantize(f, &gaussian(4 * 64, 1), 64, None);
            assert_eq!(m.data.len(), 4 * f.row_bytes(64), "{f:?}");
        }
        // cross-check against the independent size table in ws-core's GGUF parser
        use ws_core::format::testing::*;
        for f in Format::ALL {
            let elems = 64usize;
            let data = vec![0u8; elems / f.block_elems() * f.block_bytes()];
            let file = gguf(
                &[GgufTensor {
                    name: "t",
                    ggml_type: f.ggml_type(),
                    dims: vec![elems as u64],
                    data,
                }],
                &[],
                &[],
                32,
            );
            let p = ws_core::format::parse_gguf(&file[..], file.len() as u64, "t").unwrap();
            assert_eq!(p.tensors[0].dtype, f.name(), "{f:?}");
        }
    }

    #[test]
    fn bits_per_weight_are_the_real_effective_figures() {
        assert!((Format::Q4_0.bits_per_weight() - 4.5).abs() < 1e-9);
        assert!((Format::Q4_1.bits_per_weight() - 5.0).abs() < 1e-9);
        assert!((Format::Q5_0.bits_per_weight() - 5.5).abs() < 1e-9);
        assert!((Format::Q5_1.bits_per_weight() - 6.0).abs() < 1e-9);
        assert!((Format::Q8_0.bits_per_weight() - 8.5).abs() < 1e-9);
        assert_eq!(Format::F16.bits_per_weight(), 16.0);
    }

    #[test]
    fn roundtrip_error_is_bounded_by_the_step_size_and_orders_by_precision() {
        let data = gaussian(64 * 256, 3);
        let mut prev = f32::MAX;
        for f in [Format::Q4_0, Format::Q5_0, Format::Q8_0] {
            let m = QuantMatrix::quantize(f, &data, 256, None);
            let back = m.dequantize();
            let mse = data
                .iter()
                .zip(&back)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                / data.len() as f32;
            assert!(
                mse < prev,
                "{f:?} should be more accurate than the previous format"
            );
            prev = mse;
        }
        // Q8_0: per-element error bounded by half a step (+ f16 scale rounding)
        let m = QuantMatrix::quantize(Format::Q8_0, &data, 256, None);
        let back = m.dequantize();
        for (blk, (a, b)) in data.chunks(32).zip(back.chunks(32)).enumerate() {
            let amax = a.iter().fold(0f32, |m, x| m.max(x.abs()));
            let step = amax / 127.0;
            for (x, y) in a.iter().zip(b) {
                assert!(
                    (x - y).abs() <= step * 0.51 + 1e-6,
                    "block {blk}: {x} vs {y}"
                );
            }
        }
        // lossless-ish formats
        let f16m = QuantMatrix::quantize(Format::F16, &data, 256, None).dequantize();
        assert!(data.iter().zip(&f16m).all(|(a, b)| (a - b).abs() < 1e-4));
        assert_eq!(
            QuantMatrix::quantize(Format::F32, &data, 256, None).dequantize(),
            data
        );
    }

    #[test]
    fn asymmetric_formats_beat_symmetric_on_skewed_data() {
        let data: Vec<f32> = gaussian(32 * 128, 4)
            .iter()
            .map(|x| x.abs() + 0.1)
            .collect(); // all positive
        let err = |f| {
            let b = QuantMatrix::quantize(f, &data, 128, None).dequantize();
            data.iter()
                .zip(&b)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
        };
        assert!(err(Format::Q4_1) < err(Format::Q4_0));
        assert!(err(Format::Q5_1) < err(Format::Q5_0));
    }

    #[test]
    fn zeros_and_constant_blocks_are_safe() {
        for f in Format::QUANTISED {
            let z = QuantMatrix::quantize(f, &vec![0.0; 64], 64, None).dequantize();
            assert!(z.iter().all(|x| *x == 0.0), "{f:?}");
            let c = QuantMatrix::quantize(f, &vec![0.5; 64], 64, None).dequantize();
            assert!(
                c.iter().all(|x| (x - 0.5).abs() < 0.06),
                "{f:?}: {:?}",
                &c[..4]
            );
        }
    }

    #[test]
    #[ignore = "timing; run with --release -- --ignored --nocapture"]
    fn bench_matvec_throughput() {
        let (rows, cols) = (4096, 4096);
        let w = gaussian(rows * cols, 1);
        let x = gaussian(cols, 2);
        for fmt in [Format::Q8_0, Format::Q4_0] {
            let m = QuantMatrix::quantize(fmt, &w, cols, None);
            let mut y = vec![0.0; rows];
            m.matvec(&x, &mut y);
            let t = std::time::Instant::now();
            for _ in 0..5 {
                m.matvec(&x, &mut y);
            }
            let per = t.elapsed().as_secs_f64() / 5.0;
            let mut row = vec![0f32; cols];
            let rb = fmt.row_bytes(cols);
            let t = std::time::Instant::now();
            for _ in 0..5 {
                for r in 0..rows {
                    dequantize_row(fmt, &m.data[r * rb..(r + 1) * rb], &mut row);
                }
            }
            println!(
                "{fmt:?}: decode alone {:.1} ms",
                t.elapsed().as_secs_f64() / 5.0 * 1e3
            );
            let t = std::time::Instant::now();
            let mut sink = 0.0;
            for _ in 0..5 {
                for _ in 0..rows {
                    sink += crate::simd::dot(&row, &x);
                }
            }
            println!(
                "{fmt:?}: dot alone {:.1} ms ({sink})",
                t.elapsed().as_secs_f64() / 5.0 * 1e3
            );
            println!(
                "{fmt:?}: {:.1} ms per 4096x4096 matvec, {:.2} GB/s of weights, {:.2} GFLOP/s",
                per * 1e3,
                m.data.len() as f64 / per / 1e9,
                2.0 * (rows * cols) as f64 / per / 1e9
            );
        }
    }

    #[test]
    fn the_fast_row_decoders_are_bit_identical_to_the_scalar_ones() {
        let (rows, cols) = (7, 224);
        let mut w = gaussian(rows * cols, 31);
        w[5] = 0.0; // exact zeros and a few extreme magnitudes
        w[77] = 1e-6;
        w[300] = -500.0;
        for fmt in [
            Format::Q8_0,
            Format::Q4_0,
            Format::Q4_1,
            Format::Q5_0,
            Format::Q5_1,
        ] {
            let m = QuantMatrix::quantize(fmt, &w, cols, None);
            let rb = fmt.row_bytes(cols);
            for r in 0..rows {
                let (mut fast, mut slow) = (vec![0.0; cols], vec![0.0; cols]);
                dequantize_row(fmt, &m.data[r * rb..(r + 1) * rb], &mut fast);
                for (blk, o) in m.data[r * rb..(r + 1) * rb]
                    .chunks_exact(fmt.block_bytes())
                    .zip(slow.chunks_exact_mut(BLOCK))
                {
                    dequantize_block(fmt, blk, o);
                }
                assert_eq!(fast, slow, "{fmt:?} row {r} ({})", crate::simd::backend());
            }
        }
    }

    #[test]
    fn batched_matmul_is_bit_identical_to_repeated_matvec() {
        let (rows, cols, batch) = (9, 96, 5);
        let w = gaussian(rows * cols, 11);
        let xs = gaussian(batch * cols, 12);
        for fmt in [
            Format::Q8_0,
            Format::Q5_1,
            Format::Q5_0,
            Format::Q4_1,
            Format::Q4_0,
        ] {
            let m = QuantMatrix::quantize(fmt, &w, cols, None);
            let mut out = vec![0.0; batch * 7];
            m.matmul_rows(&xs, batch, 2, 7, &mut out);
            for b in 0..batch {
                let mut y = vec![0.0; 7];
                m.matvec_rows(&xs[b * cols..(b + 1) * cols], 2, &mut y);
                assert_eq!(&out[b * 7..(b + 1) * 7], &y[..], "{fmt:?} input {b}");
            }
        }
    }

    #[test]
    fn importance_weighting_protects_the_channels_that_matter() {
        let cols = 64;
        let data = gaussian(256 * cols, 5);
        // a few input channels are hugely important (activation outliers)
        let importance: Vec<f32> = (0..cols)
            .map(|c| if c % 16 == 0 { 400.0 } else { 1.0 })
            .collect();
        let weighted_err = |m: &QuantMatrix| -> f32 {
            m.dequantize()
                .iter()
                .zip(&data)
                .enumerate()
                .map(|(i, (a, b))| importance[i % cols] * (a - b).powi(2))
                .sum()
        };
        for f in [Format::Q4_0, Format::Q8_0] {
            let plain = QuantMatrix::quantize(f, &data, cols, None);
            let tuned = QuantMatrix::quantize(f, &data, cols, Some(&importance));
            assert_eq!(
                plain.data.len(),
                tuned.data.len(),
                "same layout, so still a valid file"
            );
            assert!(
                weighted_err(&tuned) <= weighted_err(&plain) * 1.0001,
                "{f:?}"
            );
        }
        let plain = QuantMatrix::quantize(Format::Q4_0, &data, cols, None);
        let tuned = QuantMatrix::quantize(Format::Q4_0, &data, cols, Some(&importance));
        assert!(
            weighted_err(&tuned) < weighted_err(&plain) * 0.97,
            "search should find a measurably better scale"
        );
    }

    #[test]
    fn fused_matvec_equals_dequantize_then_multiply() {
        let (rows, cols) = (24, 128);
        let w = gaussian(rows * cols, 6);
        let x = gaussian(cols, 7);
        for f in Format::ALL {
            let m = QuantMatrix::quantize(f, &w, cols, None);
            let deq = m.dequantize();
            let mut y = vec![0f32; rows];
            m.matvec(&x, &mut y);
            for r in 0..rows {
                let expect: f32 = deq[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(&x)
                    .map(|(a, b)| a * b)
                    .sum();
                assert!(
                    (y[r] - expect).abs() < 1e-4,
                    "{f:?} row {r}: {} vs {expect}",
                    y[r]
                );
            }
        }
    }

    #[test]
    fn from_bytes_validates_length() {
        let m = QuantMatrix::quantize(Format::Q4_0, &gaussian(64, 8), 64, None);
        assert!(QuantMatrix::from_bytes(Format::Q4_0, 1, 64, m.data.clone()).is_some());
        assert!(QuantMatrix::from_bytes(Format::Q4_0, 2, 64, m.data).is_none());
        assert_eq!(Format::parse("q4_0"), Some(Format::Q4_0));
        assert_eq!(Format::parse("nope"), None);
    }
}
