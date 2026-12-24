//! Ternary (1.58-bit) weights as used by BitNet-class models: every weight
//! is -1, 0 or +1 with one scale per row. Packed four to a byte (2 bits
//! each), a matrix-vector product needs only additions and subtractions.

/// Row-scaled ternary matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Ternary {
    pub rows: usize,
    pub cols: usize,
    pub scales: Vec<f32>,
    /// 2 bits per weight: 0b00 → 0, 0b01 → +1, 0b10 → −1. `row_bytes` per row.
    pub packed: Vec<u8>,
}

fn row_bytes(cols: usize) -> usize {
    cols.div_ceil(4)
}

/// Absmean ternarisation: scale = mean(|w|) per row, then round(w/scale) clamped to ±1.
pub fn quantize(data: &[f32], rows: usize, cols: usize) -> Option<Ternary> {
    if data.len() != rows * cols || cols == 0 {
        return None;
    }
    let rb = row_bytes(cols);
    let mut scales = Vec::with_capacity(rows);
    let mut packed = vec![0u8; rows * rb];
    for r in 0..rows {
        let row = &data[r * cols..(r + 1) * cols];
        let scale = row.iter().map(|w| w.abs()).sum::<f32>() / cols as f32;
        scales.push(scale);
        if scale == 0.0 {
            continue;
        }
        for (c, w) in row.iter().enumerate() {
            let q = (w / scale).round().clamp(-1.0, 1.0) as i32;
            let code = match q {
                1 => 0b01,
                -1 => 0b10,
                _ => 0b00,
            };
            packed[r * rb + c / 4] |= code << ((c % 4) * 2);
        }
    }
    Some(Ternary {
        rows,
        cols,
        scales,
        packed,
    })
}

impl Ternary {
    pub fn weight(&self, r: usize, c: usize) -> i8 {
        match self.packed[r * row_bytes(self.cols) + c / 4] >> ((c % 4) * 2) & 3 {
            0b01 => 1,
            0b10 => -1,
            _ => 0,
        }
    }

    pub fn dequantize(&self) -> Vec<f32> {
        (0..self.rows * self.cols)
            .map(|i| self.weight(i / self.cols, i % self.cols) as f32 * self.scales[i / self.cols])
            .collect()
    }

    /// `y = W·x` with additions and subtractions only; the single multiply per row is the scale.
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(y.len(), self.rows);
        let rb = row_bytes(self.cols);
        for (r, yr) in y.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for (bi, byte) in self.packed[r * rb..(r + 1) * rb].iter().enumerate() {
                if *byte == 0 {
                    continue; // four zero weights
                }
                for k in 0..4 {
                    let c = bi * 4 + k;
                    if c >= self.cols {
                        break;
                    }
                    match byte >> (k * 2) & 3 {
                        0b01 => acc += x[c],
                        0b10 => acc -= x[c],
                        _ => {}
                    }
                }
            }
            *yr = acc * self.scales[r];
        }
    }

    pub fn bytes(&self) -> usize {
        self.packed.len() + self.scales.len() * 4
    }
}

/// Weights held side by side in one 32-byte step of a row: byte `i` has weights `i`, `i + 32`, `i + 64` and `i + 96`.
const STEP: usize = 128;

/// A BitNet matrix: weights of -1, 0 and +1 under one scale, multiplied with inputs rounded to int8 the way these models
/// were trained (one scale per input vector).
#[derive(Clone, Debug, PartialEq)]
pub struct BitMatrix {
    pub rows: usize,
    pub cols: usize,
    pub scale: f32,
    /// Weight + 1 in two bits, `STEP` weights in every 32 bytes; rows are padded to whole steps.
    data: Vec<u8>,
}

/// Inputs of a [`BitMatrix`] product: int8 values padded to whole steps, their sum, and what one unit is worth.
struct BitInput {
    x: Vec<i8>,
    sum: i32,
    unit: f32,
}

fn bit_input(x: &[f32]) -> BitInput {
    let max = x.iter().fold(1e-5f32, |m, v| m.max(v.abs()));
    let scale = 127.0 / max;
    let mut q = vec![0i8; x.len().next_multiple_of(STEP)];
    let mut sum = 0i32;
    for (q, v) in q.iter_mut().zip(x) {
        *q = (v * scale).round_ties_even().clamp(-128.0, 127.0) as i8;
        sum += i32::from(*q);
    }
    BitInput {
        x: q,
        sum,
        unit: 1.0 / scale,
    }
}

impl BitMatrix {
    fn stride(cols: usize) -> usize {
        cols.div_ceil(STEP) * (STEP / 4)
    }

    fn build(rows: usize, cols: usize, scale: f32, code: impl Fn(usize, usize) -> u8) -> BitMatrix {
        let stride = Self::stride(cols);
        let mut data = vec![0u8; rows * stride];
        for (r, row) in data.chunks_exact_mut(stride.max(1)).enumerate() {
            for c in 0..cols {
                let (step, i) = (c / STEP, c % STEP);
                row[step * (STEP / 4) + i % 32] |= code(r, c) << (2 * (i / 32));
            }
        }
        BitMatrix {
            rows,
            cols,
            scale,
            data,
        }
    }

    /// Reads the layout Hugging Face BitNet checkpoints use: a quarter of the rows, each byte holding the weights of four
    /// rows that lie a quarter of the matrix apart. `None` when the size is wrong or a code is not a ternary weight.
    pub fn from_packed(rows: usize, cols: usize, bytes: &[u8], scale: f32) -> Option<BitMatrix> {
        let quarter = rows.div_ceil(4);
        if bytes.len() != quarter.checked_mul(cols)? || cols == 0 || !scale.is_finite() {
            return None;
        }
        // 0b11 in any of the four places
        if bytes.iter().any(|b| b & (b >> 1) & 0x55 != 0) {
            return None;
        }
        Some(Self::build(rows, cols, scale, |r, c| {
            bytes[(r % quarter) * cols + c] >> (2 * (r / quarter)) & 3
        }))
    }

    /// Rounds float weights as BitNet training does: to multiples of their mean magnitude, at most one of it.
    pub fn from_dense(rows: usize, cols: usize, w: &[f32]) -> Option<BitMatrix> {
        if w.len() != rows.checked_mul(cols)? || w.is_empty() {
            return None;
        }
        let mean = w.iter().map(|w| f64::from(w.abs())).sum::<f64>() / w.len() as f64;
        let inv = 1.0 / (mean as f32).max(1e-5);
        Some(Self::build(rows, cols, 1.0 / inv, |r, c| {
            ((w[r * cols + c] * inv).round_ties_even().clamp(-1.0, 1.0) + 1.0) as u8
        }))
    }

    fn code(&self, r: usize, c: usize) -> u8 {
        let (step, i) = (c / STEP, c % STEP);
        let at = r * Self::stride(self.cols) + step * (STEP / 4) + i % 32;
        self.data[at] >> (2 * (i / 32)) & 3
    }

    /// Row `r` as floats.
    pub fn row(&self, r: usize, out: &mut [f32]) {
        for (c, o) in out.iter_mut().enumerate() {
            *o = (f32::from(self.code(r, c)) - 1.0) * self.scale;
        }
    }

    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    /// The codes as stored, for a device that multiplies them: `cols.div_ceil(128) * 32` bytes per row.
    pub fn codes(&self) -> &[u8] {
        &self.data
    }

    /// The whole numbers this matrix is multiplied with for `xs`, and for every input what one unit of the result is worth.
    pub fn round_inputs(&self, xs: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (mut whole, mut worth) = (Vec::with_capacity(xs.len()), Vec::new());
        for x in xs.chunks_exact(self.cols) {
            let q = bit_input(x);
            whole.extend(q.x[..self.cols].iter().map(|v| f32::from(*v)));
            worth.push(q.unit * self.scale);
        }
        (whole, worth)
    }

    /// Rows `first .. first + n` applied to `batch` inputs; output `b` starts at `out[b * n]`.
    pub fn matmul_rows(&self, xs: &[f32], batch: usize, first: usize, n: usize, out: &mut [f32]) {
        assert_eq!(xs.len(), batch * self.cols);
        assert_eq!(out.len(), batch * n);
        assert!(first + n <= self.rows);
        let stride = Self::stride(self.cols);
        let rows = &self.data[first * stride..(first + n) * stride];
        for (x, out) in xs
            .chunks_exact(self.cols)
            .zip(out.chunks_exact_mut(n.max(1)))
        {
            let x = bit_input(x);
            let by = x.unit * self.scale;
            for (row, o) in rows.chunks_exact(stride).zip(out) {
                *o = (codes_dot(row, &x.x) - x.sum) as f32 * by;
            }
        }
    }
}

/// Sum of code × input over whole steps.
fn codes_dot(row: &[u8], x: &[i8]) -> i32 {
    assert_eq!(row.len() * 4, x.len());
    #[cfg(target_arch = "x86_64")]
    if crate::simd::use_avx2() {
        // SAFETY: AVX2 was detected; the slices hold the same number of whole steps.
        return unsafe { codes_dot_avx2(row, x) };
    }
    codes_dot_plain(row, x)
}

fn codes_dot_plain(row: &[u8], x: &[i8]) -> i32 {
    let mut sum = 0i32;
    for (r, x) in row.chunks_exact(STEP / 4).zip(x.chunks_exact(STEP)) {
        for (plane, x) in x.chunks_exact(32).enumerate() {
            for (b, x) in r.iter().zip(x) {
                sum += i32::from(b >> (2 * plane) & 3) * i32::from(*x);
            }
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn codes_dot_avx2(row: &[u8], x: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    // one step adds at most 4 planes × 2 products × 2 × 128 = 2048 to a 16-bit lane, so 15 steps fit
    const STEPS: usize = 15;
    // SAFETY: every load reads 32 bytes inside a chunk whose length is a whole number of steps.
    unsafe {
        let low = _mm256_set1_epi8(3);
        let ones = _mm256_set1_epi16(1);
        let mut total = _mm256_setzero_si256();
        for (r, x) in row.chunks(STEPS * STEP / 4).zip(x.chunks(STEPS * STEP)) {
            let mut acc = _mm256_setzero_si256();
            for s in 0..r.len() / 32 {
                let codes = _mm256_loadu_si256(r.as_ptr().add(32 * s).cast());
                let at = |p: usize| _mm256_loadu_si256(x.as_ptr().add(STEP * s + 32 * p).cast());
                let c0 = _mm256_and_si256(codes, low);
                let c1 = _mm256_and_si256(_mm256_srli_epi16::<2>(codes), low);
                let c2 = _mm256_and_si256(_mm256_srli_epi16::<4>(codes), low);
                let c3 = _mm256_and_si256(_mm256_srli_epi16::<6>(codes), low);
                let a = _mm256_add_epi16(
                    _mm256_maddubs_epi16(c0, at(0)),
                    _mm256_maddubs_epi16(c1, at(1)),
                );
                let b = _mm256_add_epi16(
                    _mm256_maddubs_epi16(c2, at(2)),
                    _mm256_maddubs_epi16(c3, at(3)),
                );
                acc = _mm256_add_epi16(acc, _mm256_add_epi16(a, b));
            }
            total = _mm256_add_epi32(total, _mm256_madd_epi16(acc, ones));
        }
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), total);
        lanes.iter().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    #[test]
    fn weights_round_trip_through_two_bit_packing() {
        let t = quantize(&[0.9, -1.1, 0.05, 1.0, -0.02, 0.0, 2.0, -2.0, 0.4], 1, 9).unwrap();
        let got: Vec<i8> = (0..9).map(|c| t.weight(0, c)).collect();
        assert!(got.iter().filter(|v| **v == 0).count() >= 2);
        assert_eq!(got[1], -1);
        assert_eq!(got[6], 1);
        assert_eq!(got[7], -1);
        assert_eq!(t.packed.len(), 3, "9 weights → 3 bytes");
    }

    #[test]
    fn the_multiplication_free_matvec_equals_the_dequantized_dense_one() {
        let mut g = lcg(1);
        let (rows, cols) = (17, 70); // cols not a multiple of 4
        let w: Vec<f32> = (0..rows * cols).map(|_| g()).collect();
        let x: Vec<f32> = (0..cols).map(|_| g()).collect();
        let t = quantize(&w, rows, cols).unwrap();
        let dense = t.dequantize();
        let mut y = vec![0.0; rows];
        t.matvec(&x, &mut y);
        for r in 0..rows {
            let want: f32 = (0..cols).map(|c| dense[r * cols + c] * x[c]).sum();
            assert!((y[r] - want).abs() < 1e-3, "row {r}: {} vs {want}", y[r]);
        }
        assert!(
            t.bytes() * 10 < rows * cols * 4 * 2,
            "about 16× smaller than f32"
        );
    }

    #[test]
    fn already_ternary_weights_are_represented_exactly_and_degenerate_input_is_safe() {
        let w: Vec<f32> = (0..64).map(|i| [0.5, -0.5, 0.0, 0.5][i % 4]).collect();
        let t = quantize(&w, 2, 32).unwrap();
        let d = t.dequantize();
        // scale = mean |w| = 0.375; values land on ±0.375 / 0, i.e. the sign pattern is exact
        for (a, b) in w.iter().zip(&d) {
            assert_eq!(
                a.signum() * (a.abs() > 0.0) as i32 as f32,
                b.signum() * (b.abs() > 0.0) as i32 as f32
            );
        }
        let z = quantize(&[0.0; 8], 2, 4).unwrap();
        let mut y = vec![1.0; 2];
        z.matvec(&[1.0; 4], &mut y);
        assert_eq!(y, vec![0.0, 0.0]);
        assert!(quantize(&[1.0; 5], 2, 3).is_none() && quantize(&[], 0, 0).is_none());
    }

    #[test]
    fn bitnet_products_equal_the_rounded_dense_ones_on_every_path() {
        let mut g = lcg(9);
        // more than 15 steps wide, and not a whole number of them
        for (rows, cols) in [(7, 2100), (5, 128), (8, 33)] {
            let w: Vec<f32> = (0..rows * cols).map(|_| g()).collect();
            let m = BitMatrix::from_dense(rows, cols, &w).unwrap();
            let batch = 2;
            let mut xs: Vec<f32> = (0..batch * cols).map(|_| g()).collect();
            // the largest values, all of one sign, stress the 16-bit sums
            xs[..cols].fill(-3.0);
            let mut out = vec![0.0; batch * rows];
            m.matmul_rows(&xs, batch, 0, rows, &mut out);
            let mut row = vec![0.0; cols];
            for b in 0..batch {
                let x = &xs[b * cols..(b + 1) * cols];
                let q = bit_input(x);
                for r in 0..rows {
                    m.row(r, &mut row);
                    let want: f64 = row
                        .iter()
                        .zip(&q.x)
                        .map(|(w, x)| f64::from(*w) * f64::from(*x))
                        .sum::<f64>()
                        * f64::from(q.unit);
                    let got = f64::from(out[b * rows + r]);
                    assert!(
                        (want - got).abs() < 1e-3 * want.abs().max(1.0),
                        "{want} {got}"
                    );
                    let stride = BitMatrix::stride(cols);
                    let codes = &m.data[r * stride..(r + 1) * stride];
                    assert_eq!(codes_dot(codes, &q.x), codes_dot_plain(codes, &q.x));
                }
            }
        }
    }

    #[test]
    fn packed_checkpoints_are_read_and_bad_ones_refused() {
        // 6 rows of 2: two stored rows, whose bytes hold rows r, r + 2, r + 4
        let w = [1i8, 0, -1, -1, 0, 1, 1, 1, -1, 0, 0, -1];
        let (rows, cols) = (6usize, 2usize);
        let mut bytes = vec![0u8; 4];
        for r in 0..rows {
            for c in 0..cols {
                bytes[(r % 2) * cols + c] |= ((w[r * cols + c] + 1) as u8) << (2 * (r / 2));
            }
        }
        let m = BitMatrix::from_packed(rows, cols, &bytes, 0.5).unwrap();
        let mut row = [0.0; 2];
        for r in 0..rows {
            m.row(r, &mut row);
            for c in 0..cols {
                assert_eq!(row[c], f32::from(w[r * cols + c]) * 0.5);
            }
        }
        assert!(BitMatrix::from_packed(rows, cols, &bytes[..3], 0.5).is_none());
        assert!(BitMatrix::from_packed(rows, cols, &[3, 0, 0, 0], 0.5).is_none());
        assert!(BitMatrix::from_packed(rows, cols, &bytes, f32::NAN).is_none());
    }
}
