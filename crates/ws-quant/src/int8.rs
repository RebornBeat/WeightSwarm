//! W8A8 matrix products on the CPU: Q8_0 and Q4_0 weights multiplied by activations that are
//! quantized to int8 per 32-element block, with the products summed in integers (AVX2
//! `maddubs`/`madd`) and only the block scales applied in floating point (lever 78's CPU analogue).
//!
//! This is an opt-in speed path. It is **not** bit-identical to the float path: rounding the
//! activations to 8 bits adds roughly 0.4 % relative error per block. What it does keep is the other
//! invariant: every result depends only on the weight row and that one input vector, so batched,
//! single and chunked calls agree bit for bit, and the portable kernel gives the same bits as the AVX2
//! one. To make the second property hold the float accumulation order is part of the definition:
//! eight lane accumulators, lane `l` summing the integer partial sums of bytes `4l..4l+4` of every
//! block, each fused-multiply-added with the f32 product `weight scale × activation scale`,
//! then reduced as `((l0+l1)+(l2+l3)) + ((l4+l5)+(l6+l7))`.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::formats::Format;

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Turns the int8 path on for Q8_0 and Q4_0 matrices process-wide.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Formats this path can multiply.
pub fn supports(fmt: Format) -> bool {
    matches!(fmt, Format::Q8_0 | Format::Q4_0)
}

const BLOCK: usize = 32;

/// Activations of one input vector: int8 values and one scale per 32-block.
pub struct QuantizedActs {
    pub q: Vec<i8>,
    pub scales: Vec<f32>,
}

/// Rounds each 32-block to int8 with scale `max|x| / 127` (round half away from zero, as ggml does).
pub fn quantize_acts(x: &[f32]) -> QuantizedActs {
    assert_eq!(
        x.len() % BLOCK,
        0,
        "activations must be a whole number of 32-blocks"
    );
    let mut q = vec![0i8; x.len()];
    let mut scales = vec![0f32; x.len() / BLOCK];
    for ((blk, qb), s) in x
        .chunks_exact(BLOCK)
        .zip(q.chunks_exact_mut(BLOCK))
        .zip(scales.iter_mut())
    {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        *s = d;
        let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
        for (o, v) in qb.iter_mut().zip(blk) {
            *o = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
    QuantizedActs { q, scales }
}

fn weight_scale(blk: &[u8]) -> f32 {
    crate::simd::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]))
}

/// The 32 signed weight values of one stored block (Q8_0 stores them; Q4_0 stores nibbles biased by 8).
#[inline(always)]
fn block_values(fmt: Format, blk: &[u8], out: &mut [i8; BLOCK]) {
    match fmt {
        Format::Q8_0 => out
            .iter_mut()
            .zip(&blk[2..34])
            .for_each(|(o, v)| *o = *v as i8),
        Format::Q4_0 => {
            for j in 0..16 {
                out[j] = (blk[2 + j] & 0xF) as i8 - 8;
                out[j + 16] = (blk[2 + j] >> 4) as i8 - 8;
            }
        }
        _ => unreachable!("checked by `supports`"),
    }
}

fn reduce(l: &[f32; 8]) -> f32 {
    ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))
}

/// The portable kernel: the definition the AVX2 one must reproduce. Per block the combined scale is
/// `weight scale × activation scale` (one f32 product); each lane's integer partial sum is converted and
/// fused-multiply-added into the lane accumulator.
fn dot_portable(fmt: Format, row: &[u8], a: &QuantizedActs) -> f32 {
    let mut acc = [0f32; 8];
    let mut w = [0i8; BLOCK];
    for (b, blk) in row.chunks_exact(fmt.block_bytes()).enumerate() {
        block_values(fmt, blk, &mut w);
        let aq = &a.q[b * BLOCK..(b + 1) * BLOCK];
        let d = weight_scale(blk) * a.scales[b];
        for (l, lane) in acc.iter_mut().enumerate() {
            let p: i32 = (4 * l..4 * l + 4).map(|i| w[i] as i32 * aq[i] as i32).sum();
            *lane = (p as f32).mul_add(d, *lane);
        }
    }
    reduce(&acc)
}

#[cfg(target_arch = "x86_64")]
macro_rules! int8_kernels {
    ($m:ident, $feat:literal, |$w:ident, $aw:ident, $x:ident| $sums:expr) => {
        pub(super) mod $m {
            use super::*;
            use std::arch::x86_64::*;

            /// A binary16 scale as f32 (exact; hardware conversion).
            ///
            /// # Safety
            /// F16C must be available.
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn f16c(h: u16) -> f32 {
                _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
            }

            /// The weight bytes of one block as 32 signed values (Q8_0 as stored, Q4_0 unpacked and recentred).
            ///
            /// # Safety
            /// AVX2 must be available and `blk` must point at a whole block of `fmt`.
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn load_block(fmt: Format, blk: *const u8) -> __m256i {
                // SAFETY: the caller guarantees a whole block at `blk`.
                unsafe {
                    if fmt == Format::Q8_0 {
                        _mm256_loadu_si256(blk.add(2) as *const __m256i)
                    } else {
                        let v = _mm_loadu_si128(blk.add(2) as *const __m128i);
                        let lowmask = _mm_set1_epi8(0x0F);
                        let lo = _mm_and_si128(v, lowmask);
                        let hi = _mm_and_si128(_mm_srli_epi16(v, 4), lowmask);
                        _mm256_sub_epi8(_mm256_set_m128i(hi, lo), _mm256_set1_epi8(8))
                    }
                }
            }

            /// 32 weight·activation products summed into eight i32 lanes, as f32 (`|w|` and `x` carrying `w`'s sign, as the
            /// unsigned/signed operands of the byte multiply).
            ///
            /// # Safety
            /// AVX2 must be available.
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn block_sums($w: __m256i, $aw: __m256i, $x: __m256i) -> __m256 {
                $sums
            }

            /// Eight lanes to one value in the portable kernel's order.
            ///
            /// # Safety
            /// AVX2 must be available.
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn finish(acc: __m256) -> f32 {
                // hadd twice gives (l0+l1)+(l2+l3) in the low half and (l4+l5)+(l6+l7) in the high half: the order of `reduce`
                let h = _mm256_hadd_ps(_mm256_hadd_ps(acc, acc), _mm256_setzero_ps());
                _mm_cvtss_f32(_mm_add_ss(
                    _mm256_castps256_ps128(h),
                    _mm256_extractf128_ps(h, 1),
                ))
            }

            /// `N` inputs against two stored weight rows at once: each activation block is loaded once and used for both rows,
            /// and every pointer is hoisted out of the block loop. Each (row, input) pair performs exactly the operations of
            /// [`dot_portable`], so the bits are the same as one-row-at-a-time.
            ///
            /// # Safety
            /// AVX2 and FMA must be available; both rows hold whole blocks of `fmt` and every input has one block per row block.
            #[target_feature(enable = $feat)]
            pub unsafe fn dot_2xn<const N: usize>(
                fmt: Format,
                rows: [&[u8]; 2],
                a: [&QuantizedActs; N],
            ) -> [[f32; N]; 2] {
                let bb = fmt.block_bytes();
                let nb = rows[0].len() / bb;
                let qp: [*const i8; N] = std::array::from_fn(|i| a[i].q.as_ptr());
                let sp: [*const f32; N] = std::array::from_fn(|i| a[i].scales.as_ptr());
                let (r0, r1) = (rows[0].as_ptr(), rows[1].as_ptr());
                // SAFETY: loads stay inside both rows (whole blocks) and each input (32 bytes and one scale per block).
                unsafe {
                    let mut acc = [[_mm256_setzero_ps(); N]; 2];
                    for b in 0..nb {
                        let (b0, b1) = (r0.add(b * bb), r1.add(b * bb));
                        let wd = [
                            f16c(u16::from_le_bytes([*b0, *b0.add(1)])),
                            f16c(u16::from_le_bytes([*b1, *b1.add(1)])),
                        ];
                        let w0 = load_block(fmt, b0);
                        let w1 = load_block(fmt, b1);
                        let (aw0, aw1) = (_mm256_sign_epi8(w0, w0), _mm256_sign_epi8(w1, w1));
                        for i in 0..N {
                            let x = _mm256_loadu_si256(qp[i].add(b * BLOCK) as *const __m256i);
                            let s = *sp[i].add(b);
                            acc[0][i] = _mm256_fmadd_ps(
                                block_sums(w0, aw0, x),
                                _mm256_set1_ps(wd[0] * s),
                                acc[0][i],
                            );
                            acc[1][i] = _mm256_fmadd_ps(
                                block_sums(w1, aw1, x),
                                _mm256_set1_ps(wd[1] * s),
                                acc[1][i],
                            );
                        }
                    }
                    let mut out = [[0f32; N]; 2];
                    for r in 0..2 {
                        for i in 0..N {
                            out[r][i] = finish(acc[r][i]);
                        }
                    }
                    out
                }
            }

            /// `N` inputs against one stored weight row, read straight from the quantized bytes (no decoded copy).
            ///
            /// # Safety
            /// AVX2 and FMA must be available; `row` holds whole blocks of `fmt` and every input has one block per row block.
            #[target_feature(enable = $feat)]
            pub unsafe fn dot_n<const N: usize>(
                fmt: Format,
                row: &[u8],
                a: [&QuantizedActs; N],
            ) -> [f32; N] {
                let bb = fmt.block_bytes();
                let nb = row.len() / bb;
                let qp: [*const i8; N] = std::array::from_fn(|i| a[i].q.as_ptr());
                let sp: [*const f32; N] = std::array::from_fn(|i| a[i].scales.as_ptr());
                let r0 = row.as_ptr();
                // SAFETY: loads stay inside `row` (whole blocks) and each input (32 bytes and one scale per block).
                unsafe {
                    let mut acc = [_mm256_setzero_ps(); N];
                    for b in 0..nb {
                        let blk = r0.add(b * bb);
                        let wd = f16c(u16::from_le_bytes([*blk, *blk.add(1)]));
                        let wv = load_block(fmt, blk);
                        let aw = _mm256_sign_epi8(wv, wv);
                        for i in 0..N {
                            let x = _mm256_loadu_si256(qp[i].add(b * BLOCK) as *const __m256i);
                            acc[i] = _mm256_fmadd_ps(
                                block_sums(wv, aw, x),
                                _mm256_set1_ps(wd * *sp[i].add(b)),
                                acc[i],
                            );
                        }
                    }
                    let mut out = [0f32; N];
                    for i in 0..N {
                        out[i] = finish(acc[i]);
                    }
                    out
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
int8_kernels!(avx2, "avx2,fma,f16c", |w, aw, x| {
    // |w| · (x with w's sign) = w · x per byte; pairs sum to i16 without overflow (2·128·127)
    _mm256_cvtepi32_ps(_mm256_madd_epi16(
        _mm256_maddubs_epi16(aw, _mm256_sign_epi8(x, w)),
        _mm256_set1_epi16(1),
    ))
});

#[cfg(target_arch = "x86_64")]
int8_kernels!(vnni, "avx2,fma,f16c,avx512vnni,avx512vl", |w, aw, x| {
    // the same products and the same exact integer sums, accumulated by one VNNI instruction
    _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(
        _mm256_setzero_si256(),
        aw,
        _mm256_sign_epi8(x, w),
    ))
});

#[cfg(target_arch = "x86_64")]
fn use_vnni() -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("f16c")
            && std::env::var_os("WEIGHTSWARM_NO_VNNI").is_none()
    })
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;

    /// Two weight rows against `N` inputs (see the kernel macro); VNNI when the CPU has it.
    ///
    /// # Safety
    /// AVX2, FMA and F16C must be available; rows and inputs span whole blocks.
    pub unsafe fn dot_2xn<const N: usize>(
        fmt: Format,
        rows: [&[u8]; 2],
        a: [&QuantizedActs; N],
    ) -> [[f32; N]; 2] {
        // SAFETY: the features checked by `use_vnni` / the caller's contract.
        unsafe {
            if use_vnni() {
                vnni::dot_2xn::<N>(fmt, rows, a)
            } else {
                avx2::dot_2xn::<N>(fmt, rows, a)
            }
        }
    }

    /// One weight row against `N` inputs.
    ///
    /// # Safety
    /// As [`dot_2xn`].
    pub unsafe fn dot_n<const N: usize>(
        fmt: Format,
        row: &[u8],
        a: [&QuantizedActs; N],
    ) -> [f32; N] {
        // SAFETY: as above.
        unsafe {
            if use_vnni() {
                vnni::dot_n::<N>(fmt, row, a)
            } else {
                avx2::dot_n::<N>(fmt, row, a)
            }
        }
    }
}

/// `out[b * n_rows + r] = row(first_row + r) · x_b` for a quantized matrix, with every input quantized once.
/// Weights are read directly from their stored blocks.
#[allow(clippy::too_many_arguments)]
pub fn matmul_rows(
    fmt: Format,
    data: &[u8],
    cols: usize,
    xs: &[f32],
    batch: usize,
    first_row: usize,
    n_rows: usize,
    out: &mut [f32],
) {
    matmul_impl(
        fmt,
        data,
        cols,
        xs,
        batch,
        first_row,
        n_rows,
        out,
        crate::simd::use_avx2(),
    )
}

#[allow(clippy::too_many_arguments)]
fn matmul_impl(
    fmt: Format,
    data: &[u8],
    cols: usize,
    xs: &[f32],
    batch: usize,
    first_row: usize,
    n_rows: usize,
    out: &mut [f32],
    simd: bool,
) {
    let rb = fmt.row_bytes(cols);
    let acts: Vec<QuantizedActs> = (0..batch)
        .map(|b| quantize_acts(&xs[b * cols..(b + 1) * cols]))
        .collect();
    let row_of = |r: usize| &data[(first_row + r) * rb..(first_row + r + 1) * rb];
    #[cfg(target_arch = "x86_64")]
    if simd {
        // Inputs are taken `TILE` at a time so their quantized values stay in cache while every weight row streams past;
        // each (row, input) result is computed by the same operations whatever the tiling, so the bits do not change.
        const TILE: usize = 64;
        for tile in (0..batch).step_by(TILE) {
            let tile_end = (tile + TILE).min(batch);
            let mut r = 0;
            while r < n_rows {
                let pair = r + 1 < n_rows;
                let mut b = tile;
                while b < tile_end {
                    let n = (tile_end - b).min(4);
                    let a = &acts[b..b + n];
                    // SAFETY: `simd` is only true when AVX2+FMA were detected; every row and input spans `cols / 32` blocks.
                    let got: [[f32; 4]; 2] = unsafe {
                        if pair {
                            let rows = [row_of(r), row_of(r + 1)];
                            match n {
                                4 => x86::dot_2xn::<4>(fmt, rows, [&a[0], &a[1], &a[2], &a[3]])
                                    .map(|g| [g[0], g[1], g[2], g[3]]),
                                3 => x86::dot_2xn::<3>(fmt, rows, [&a[0], &a[1], &a[2]])
                                    .map(|g| [g[0], g[1], g[2], 0.0]),
                                2 => x86::dot_2xn::<2>(fmt, rows, [&a[0], &a[1]])
                                    .map(|g| [g[0], g[1], 0.0, 0.0]),
                                _ => x86::dot_2xn::<1>(fmt, rows, [&a[0]])
                                    .map(|g| [g[0], 0.0, 0.0, 0.0]),
                            }
                        } else {
                            let row = row_of(r);
                            let g = match n {
                                4 => x86::dot_n::<4>(fmt, row, [&a[0], &a[1], &a[2], &a[3]]),
                                3 => {
                                    let g = x86::dot_n::<3>(fmt, row, [&a[0], &a[1], &a[2]]);
                                    [g[0], g[1], g[2], 0.0]
                                }
                                2 => {
                                    let g = x86::dot_n::<2>(fmt, row, [&a[0], &a[1]]);
                                    [g[0], g[1], 0.0, 0.0]
                                }
                                _ => [x86::dot_n::<1>(fmt, row, [&a[0]])[0], 0.0, 0.0, 0.0],
                            };
                            [g, [0.0; 4]]
                        }
                    };
                    for i in 0..n {
                        out[(b + i) * n_rows + r] = got[0][i];
                        if pair {
                            out[(b + i) * n_rows + r + 1] = got[1][i];
                        }
                    }
                    b += n;
                }
                r += if pair { 2 } else { 1 };
            }
        }
        return;
    }
    let _ = simd;
    for r in 0..n_rows {
        let row = row_of(r);
        for (b, act) in acts.iter().enumerate() {
            out[b * n_rows + r] = dot_portable(fmt, row, act);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gaussian(n: usize, seed: u64, sd: f32) -> Vec<f32> {
        let mut rng = ws_telemetry::stats::Rng::new(seed);
        (0..n)
            .map(|_| {
                let (u1, u2) = (rng.unit().max(1e-12), rng.unit());
                ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32 * sd
            })
            .collect()
    }

    fn matrix(fmt: Format, rows: usize, cols: usize, seed: u64) -> crate::formats::QuantMatrix {
        crate::formats::QuantMatrix::quantize(fmt, &gaussian(rows * cols, seed, 0.05), cols, None)
    }

    fn run(
        fmt: Format,
        m: &crate::formats::QuantMatrix,
        xs: &[f32],
        batch: usize,
        first: usize,
        n: usize,
        simd: bool,
    ) -> Vec<f32> {
        let mut out = vec![0f32; batch * n];
        matmul_impl(fmt, &m.data, m.cols, xs, batch, first, n, &mut out, simd);
        out
    }

    #[test]
    fn the_avx2_kernel_gives_the_portable_kernels_bits_for_every_batch_remainder() {
        if !crate::simd::use_avx2() {
            return;
        }
        for fmt in [Format::Q8_0, Format::Q4_0] {
            let m = matrix(fmt, 24, 288, 1);
            for batch in 1..=9 {
                let xs = gaussian(batch * 288, 100 + batch as u64, 1.0 + batch as f32);
                let (fast, slow) = (
                    run(fmt, &m, &xs, batch, 0, 24, true),
                    run(fmt, &m, &xs, batch, 0, 24, false),
                );
                assert!(
                    fast.iter()
                        .zip(&slow)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{fmt:?} batch {batch}"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_vnni_kernel_gives_the_avx2_kernels_bits() {
        if !super::use_vnni() {
            return; // the CPU lacks AVX512-VNNI: nothing to compare here
        }
        for fmt in [Format::Q8_0, Format::Q4_0] {
            let m = matrix(fmt, 7, 256, 5);
            let xs = gaussian(4 * 256, 6, 1.0);
            let acts: Vec<QuantizedActs> = (0..4)
                .map(|b| quantize_acts(&xs[b * 256..(b + 1) * 256]))
                .collect();
            let rb = fmt.row_bytes(256);
            let rows = [&m.data[0..rb], &m.data[rb..2 * rb]];
            // SAFETY: AVX2/FMA/F16C/VNNI were detected; rows and inputs span 8 blocks.
            let (a, v) = unsafe {
                let r = [&acts[0], &acts[1], &acts[2], &acts[3]];
                (
                    super::avx2::dot_2xn::<4>(fmt, rows, r),
                    super::vnni::dot_2xn::<4>(fmt, rows, r),
                )
            };
            for r in 0..2 {
                for i in 0..4 {
                    assert_eq!(a[r][i].to_bits(), v[r][i].to_bits());
                }
            }
        }
    }

    #[test]
    fn the_extreme_int8_values_do_not_saturate() {
        // weights of -128 and activations of ±127 are the largest products maddubs sees
        let mut row = vec![0u8; 34];
        row[0..2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        row[2..34].iter_mut().for_each(|b| *b = (-128i8) as u8);
        let m = crate::formats::QuantMatrix::from_bytes(Format::Q8_0, 1, 32, row).unwrap();
        // activations whose block maximum is 127 quantize to exactly ±127 with scale 1
        let x = vec![127.0f32; 32];
        let want = -128.0 * 127.0 * 32.0;
        for simd in [true, false] {
            assert_eq!(
                run(Format::Q8_0, &m, &x, 1, 0, 1, simd)[0],
                want,
                "simd {simd}"
            );
            let neg: Vec<f32> = x.iter().map(|v| -v).collect();
            assert_eq!(
                run(Format::Q8_0, &m, &neg, 1, 0, 1, simd)[0],
                -want,
                "simd {simd}"
            );
        }
    }

    #[test]
    fn batched_single_and_chunked_calls_agree_bit_for_bit() {
        for fmt in [Format::Q8_0, Format::Q4_0] {
            let (rows, cols, batch) = (37, 160, 7);
            let m = matrix(fmt, rows, cols, 7);
            let xs = gaussian(batch * cols, 8, 1.0);
            let whole = run(fmt, &m, &xs, batch, 0, rows, true);
            for b in 0..batch {
                let one = run(fmt, &m, &xs[b * cols..(b + 1) * cols], 1, 0, rows, true);
                assert!(
                    (0..rows).all(|r| one[r].to_bits() == whole[b * rows + r].to_bits()),
                    "{fmt:?} input {b}"
                );
            }
            let part = run(fmt, &m, &xs, batch, 20, 10, true);
            assert!(
                (0..batch).all(|b| (0..10)
                    .all(|r| part[b * 10 + r].to_bits() == whole[b * rows + 20 + r].to_bits())),
                "{fmt:?} chunk"
            );
        }
    }

    #[test]
    fn the_result_is_close_to_the_float_path_and_the_error_is_the_activation_rounding() {
        for fmt in [Format::Q8_0, Format::Q4_0] {
            let (rows, cols) = (64, 512);
            let m = matrix(fmt, rows, cols, 3);
            let x = gaussian(cols, 4, 1.0);
            let mut exact = vec![0f32; rows];
            m.matvec(&x, &mut exact);
            let fast = run(fmt, &m, &x, 1, 0, rows, true);
            let norm = exact.iter().map(|v| v * v).sum::<f32>().sqrt();
            let err = exact
                .iter()
                .zip(&fast)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt();
            assert!(err / norm < 0.01, "{fmt:?}: relative error {}", err / norm);
            assert!(
                err > 0.0,
                "the activations really are rounded, so the results differ a little"
            );
        }
    }

    #[test]
    fn a_zero_block_and_a_zero_scale_give_zero_not_nan() {
        let a = quantize_acts(&[0.0; 64]);
        assert!(a.scales.iter().all(|s| *s == 0.0) && a.q.iter().all(|q| *q == 0));
        let m = matrix(Format::Q8_0, 2, 64, 5);
        assert_eq!(run(Format::Q8_0, &m, &[0.0; 64], 1, 0, 2, true), [0.0, 0.0]);
    }
}
