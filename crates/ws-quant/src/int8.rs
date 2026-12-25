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
    #[cfg(target_arch = "x86_64")]
    if crate::simd::use_avx2() {
        // SAFETY: AVX2 was detected; `q` and `scales` hold one i8 per element and one f32 per 32-block.
        unsafe { quantize_avx2(x, &mut q, &mut scales) };
        return QuantizedActs { q, scales };
    }
    quantize_portable(x, &mut q, &mut scales);
    QuantizedActs { q, scales }
}

/// The definition of the quantization: the AVX2 version reproduces it bit for bit (NaN becomes 0, ties round away from zero).
fn quantize_portable(x: &[f32], q: &mut [i8], scales: &mut [f32]) {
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
}

/// Quantizes `batch` consecutive input vectors of `cols` values each.
pub fn quantize_batch(xs: &[f32], cols: usize, batch: usize) -> Vec<QuantizedActs> {
    (0..batch)
        .map(|b| quantize_acts(&xs[b * cols..(b + 1) * cols]))
        .collect()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_avx2(x: &[f32], q: &mut [i8], scales: &mut [f32]) {
    use std::arch::x86_64::*;
    // SAFETY: every load/store below stays inside the 32-element block being processed.
    unsafe {
        let sign_off = _mm256_set1_ps(-0.0);
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
        for (bi, (blk, s)) in x.chunks_exact(BLOCK).zip(scales.iter_mut()).enumerate() {
            let p = blk.as_ptr();
            let v = [
                _mm256_loadu_ps(p),
                _mm256_loadu_ps(p.add(8)),
                _mm256_loadu_ps(p.add(16)),
                _mm256_loadu_ps(p.add(24)),
            ];
            // max with the running value as the second operand: a NaN input leaves it unchanged, like `f32::max`
            let mut m = _mm256_setzero_ps();
            for vi in &v {
                m = _mm256_max_ps(_mm256_and_ps(*vi, abs_mask), m);
            }
            let m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
            let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            let m1 = _mm_max_ss(m2, _mm_shuffle_ps::<1>(m2, m2));
            let amax = _mm_cvtss_f32(m1);
            let d = amax / 127.0;
            *s = d;
            let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
            let invv = _mm256_set1_ps(inv);
            let (lo, hi) = (_mm256_set1_ps(-127.0), _mm256_set1_ps(127.0));
            let half = _mm256_set1_ps(0.5);
            let one = _mm256_set1_ps(1.0);
            let mut ints = [_mm256_setzero_si256(); 4];
            for (k, vi) in v.iter().enumerate() {
                let y = _mm256_mul_ps(*vi, invv);
                // round half away from zero: truncate, then step one away when the discarded part is at least a half
                let t = _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(y);
                let diff = _mm256_and_ps(_mm256_sub_ps(y, t), abs_mask);
                let step = _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_GE_OQ>(diff, half),
                    _mm256_or_ps(one, _mm256_and_ps(y, sign_off)),
                );
                let r = _mm256_add_ps(t, step);
                // NaN compares false everywhere: map it to zero as `NaN as i8` does
                let ord = _mm256_cmp_ps::<_CMP_ORD_Q>(r, r);
                let r = _mm256_and_ps(r, ord);
                let r = _mm256_min_ps(_mm256_max_ps(r, lo), hi);
                ints[k] = _mm256_cvtps_epi32(r);
            }
            let a = _mm256_packs_epi32(ints[0], ints[1]);
            let b = _mm256_packs_epi32(ints[2], ints[3]);
            let c = _mm256_packs_epi16(a, b);
            // packs works per 128-bit lane: restore element order
            let c = _mm256_permutevar8x32_epi32(c, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm256_storeu_si256(q.as_mut_ptr().add(bi * BLOCK) as *mut __m256i, c);
        }
    }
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

/// How far ahead of the block being multiplied the weight stream is prefetched (bytes). Prefetching past the end of a row is
/// harmless (it is a hint, and rows are consecutive in the matrix); past the end of the allocation it is also only a hint.
#[cfg(target_arch = "x86_64")]
const PREFETCH_AHEAD: usize = 8192;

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
                        _mm_prefetch::<_MM_HINT_T0>(b0.add(PREFETCH_AHEAD) as *const i8);
                        _mm_prefetch::<_MM_HINT_T0>(b1.add(PREFETCH_AHEAD) as *const i8);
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

            /// Four finished rows at once: `hadd` twice over (a,b) and (c,d) leaves each row's four low/high pair sums in the order
            /// [`finish`] uses, so every lane of the result is the same bit pattern as `finish` on that row alone.
            ///
            /// # Safety
            /// AVX2 must be available.
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn finish4(a: __m256, b: __m256, c: __m256, d: __m256) -> [f32; 4] {
                let u = _mm256_hadd_ps(_mm256_hadd_ps(a, b), _mm256_hadd_ps(c, d));
                let r = _mm_add_ps(_mm256_castps256_ps128(u), _mm256_extractf128_ps(u, 1));
                let mut out = [0f32; 4];
                // SAFETY: `out` holds four floats.
                unsafe { _mm_storeu_ps(out.as_mut_ptr(), r) };
                out
            }

            /// `N` inputs (at most two) against four stored weight rows: one pass over the activations feeds four weight
            /// streams, the block count is passed in (no division), and the four results are reduced together. Each
            /// (row, input) pair performs exactly the operations of [`dot_portable`], so the bits equal the two-row kernel's.
            ///
            /// # Safety
            /// AVX2 and FMA must be available; the four rows hold the same whole number of blocks of `fmt` and every input has
            /// one block per row block.
            #[target_feature(enable = $feat)]
            pub unsafe fn dot_4xn<const N: usize>(
                fmt: Format,
                rows: [&[u8]; 4],
                a: [&QuantizedActs; N],
            ) -> [[f32; 4]; N] {
                let bb = fmt.block_bytes();
                let nb = rows[0].len() / bb;
                let qp: [*const i8; N] = std::array::from_fn(|i| a[i].q.as_ptr());
                let sp: [*const f32; N] = std::array::from_fn(|i| a[i].scales.as_ptr());
                let rp: [*const u8; 4] = std::array::from_fn(|r| rows[r].as_ptr());
                // SAFETY: loads stay inside the four rows (whole blocks) and each input (32 bytes and one scale per block).
                unsafe {
                    let mut acc = [[_mm256_setzero_ps(); N]; 4];
                    for b in 0..nb {
                        let off = b * bb;
                        let mut w = [_mm256_setzero_si256(); 4];
                        let mut aw = [_mm256_setzero_si256(); 4];
                        let mut wd = [0f32; 4];
                        for r in 0..4 {
                            let p = rp[r].add(off);
                            _mm_prefetch::<_MM_HINT_T0>(p.add(PREFETCH_AHEAD) as *const i8);
                            wd[r] = f16c(u16::from_le_bytes([*p, *p.add(1)]));
                            w[r] = load_block(fmt, p);
                            aw[r] = _mm256_sign_epi8(w[r], w[r]);
                        }
                        for i in 0..N {
                            let x = _mm256_loadu_si256(qp[i].add(b * BLOCK) as *const __m256i);
                            let s = *sp[i].add(b);
                            for r in 0..4 {
                                acc[r][i] = _mm256_fmadd_ps(
                                    block_sums(w[r], aw[r], x),
                                    _mm256_set1_ps(wd[r] * s),
                                    acc[r][i],
                                );
                            }
                        }
                    }
                    let mut out = [[0f32; 4]; N];
                    for i in 0..N {
                        out[i] = finish4(acc[0][i], acc[1][i], acc[2][i], acc[3][i]);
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

/// 512-bit variant of the two-row kernel: the two rows share one register (row 0 in the low 256 bits, row 1 in the high 256), so
/// each (row, input) pair still accumulates its blocks into eight f32 lanes in the same order as every other kernel. Activations
/// are offset to unsigned (`x ^ 0x80 = x + 128`) and the accumulator starts at `-128 · Σw` per lane, which makes the VNNI byte
/// product exactly the signed product (the same integers, hence the same bits) without the per-pair sign instruction.
#[cfg(target_arch = "x86_64")]
mod vnni512 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn scale(blk: *const u8) -> f32 {
        // SAFETY: the caller guarantees a whole block at `blk`.
        unsafe {
            _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([*blk, *blk.add(1)]) as i32,
            )))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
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

    /// Eight lanes to one value in the portable kernel's order.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn finish(acc: __m256) -> f32 {
        let h = _mm256_hadd_ps(_mm256_hadd_ps(acc, acc), _mm256_setzero_ps());
        _mm_cvtss_f32(_mm_add_ss(
            _mm256_castps256_ps128(h),
            _mm256_extractf128_ps(h, 1),
        ))
    }

    /// # Safety
    /// AVX2, FMA, F16C, AVX512F/BW/VL/VNNI must be available; both rows hold whole blocks of `fmt` and every input has one block
    /// per row block.
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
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
            let zero = _mm512_setzero_si512();
            let ones = _mm512_set1_epi8(1);
            let flip = _mm256_set1_epi8(-128);
            let mut acc = [_mm512_setzero_ps(); N];
            for b in 0..nb {
                let (b0, b1) = (r0.add(b * bb), r1.add(b * bb));
                _mm_prefetch::<_MM_HINT_T0>(b0.add(PREFETCH_AHEAD) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(b1.add(PREFETCH_AHEAD) as *const i8);
                let wd = _mm512_insertf32x8::<1>(
                    _mm512_castps256_ps512(_mm256_set1_ps(scale(b0))),
                    _mm256_set1_ps(scale(b1)),
                );
                let w = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(load_block(fmt, b0)),
                    load_block(fmt, b1),
                );
                // -128 · (sum of each lane's four weights): the correction that turns the unsigned-by-signed product into the signed one
                let init = _mm512_sub_epi32(
                    zero,
                    _mm512_slli_epi32::<7>(_mm512_dpbusd_epi32(zero, ones, w)),
                );
                for i in 0..N {
                    let x = _mm256_xor_si256(
                        _mm256_loadu_si256(qp[i].add(b * BLOCK) as *const __m256i),
                        flip,
                    );
                    let sums =
                        _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(init, _mm512_broadcast_i64x4(x), w));
                    let sc = _mm512_mul_ps(wd, _mm512_set1_ps(*sp[i].add(b)));
                    acc[i] = _mm512_fmadd_ps(sums, sc, acc[i]);
                }
            }
            let mut out = [[0f32; N]; 2];
            for i in 0..N {
                out[0][i] = finish(_mm512_castps512_ps256(acc[i]));
                out[1][i] = finish(_mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(
                    _mm512_castps_si512(acc[i]),
                )));
            }
            out
        }
    }

    /// Four rows against `N` inputs: two registers of two rows each share every activation load, which halves the activation
    /// traffic per multiply-add compared with [`dot_2xn`]. Each (row, input) pair is computed exactly as in `dot_2xn`.
    ///
    /// # Safety
    /// As [`dot_2xn`], for all four rows.
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn dot_4rows<const N: usize>(
        fmt: Format,
        rows: [&[u8]; 4],
        a: [&QuantizedActs; N],
    ) -> [[f32; N]; 4] {
        let bb = fmt.block_bytes();
        let nb = rows[0].len() / bb;
        let qp: [*const i8; N] = std::array::from_fn(|i| a[i].q.as_ptr());
        let sp: [*const f32; N] = std::array::from_fn(|i| a[i].scales.as_ptr());
        let rp: [*const u8; 4] = std::array::from_fn(|k| rows[k].as_ptr());
        // SAFETY: loads stay inside the four rows (whole blocks) and each input (32 bytes and one scale per block).
        unsafe {
            let zero = _mm512_setzero_si512();
            let ones = _mm512_set1_epi8(1);
            let flip = _mm256_set1_epi8(-128);
            let mut acc = [[_mm512_setzero_ps(); N]; 2];
            for b in 0..nb {
                let bp: [*const u8; 4] = std::array::from_fn(|k| rp[k].add(b * bb));
                for p in bp {
                    _mm_prefetch::<_MM_HINT_T0>(p.add(PREFETCH_AHEAD) as *const i8);
                }
                let wd: [__m512; 2] = std::array::from_fn(|h| {
                    _mm512_insertf32x8::<1>(
                        _mm512_castps256_ps512(_mm256_set1_ps(scale(bp[2 * h]))),
                        _mm256_set1_ps(scale(bp[2 * h + 1])),
                    )
                });
                let w: [__m512i; 2] = std::array::from_fn(|h| {
                    _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(load_block(fmt, bp[2 * h])),
                        load_block(fmt, bp[2 * h + 1]),
                    )
                });
                let init: [__m512i; 2] = std::array::from_fn(|h| {
                    _mm512_sub_epi32(
                        zero,
                        _mm512_slli_epi32::<7>(_mm512_dpbusd_epi32(zero, ones, w[h])),
                    )
                });
                for i in 0..N {
                    let x = _mm512_broadcast_i64x4(_mm256_xor_si256(
                        _mm256_loadu_si256(qp[i].add(b * BLOCK) as *const __m256i),
                        flip,
                    ));
                    let s = _mm512_set1_ps(*sp[i].add(b));
                    for h in 0..2 {
                        let sums = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(init[h], x, w[h]));
                        acc[h][i] = _mm512_fmadd_ps(sums, _mm512_mul_ps(wd[h], s), acc[h][i]);
                    }
                }
            }
            let mut out = [[0f32; N]; 4];
            for h in 0..2 {
                for i in 0..N {
                    out[2 * h][i] = finish(_mm512_castps512_ps256(acc[h][i]));
                    out[2 * h + 1][i] = finish(_mm256_castsi256_ps(
                        _mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(acc[h][i])),
                    ));
                }
            }
            out
        }
    }
}

/// The CPU can run the 512-bit kernels.
#[cfg(target_arch = "x86_64")]
fn has_avx512_vnni() -> bool {
    use_vnni() && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw")
}

/// The 512-bit kernels are used only when asked for (`WEIGHTSWARM_AVX512=1`): on the one virtualised Xeon they were measured on they
/// were 6-10% *slower* than the 256-bit VNNI kernels (see docs/BENCHMARKS.md), so the default is the faster one. They are exact
/// (tested bit-for-bit against the others), and testers on other CPUs are asked to compare (docs/TESTING_GUIDE.md).
#[cfg(target_arch = "x86_64")]
fn use_vnni512() -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        has_avx512_vnni() && std::env::var_os("WEIGHTSWARM_AVX512").is_some_and(|v| v != "0")
    })
}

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
            if use_vnni512() {
                vnni512::dot_2xn::<N>(fmt, rows, a)
            } else if use_vnni() {
                vnni::dot_2xn::<N>(fmt, rows, a)
            } else {
                avx2::dot_2xn::<N>(fmt, rows, a)
            }
        }
    }

    /// True when the 512-bit four-row kernel is available.
    pub fn has_four_rows() -> bool {
        use_vnni512()
    }

    /// Four weight rows against `N` inputs, 512-bit.
    ///
    /// # Safety
    /// Only when [`has_four_rows`]; rows and inputs span whole blocks.
    pub unsafe fn dot_4rows<const N: usize>(
        fmt: Format,
        rows: [&[u8]; 4],
        a: [&QuantizedActs; N],
    ) -> [[f32; N]; 4] {
        // SAFETY: the caller checked the features.
        unsafe { vnni512::dot_4rows::<N>(fmt, rows, a) }
    }

    /// Four weight rows against `N` (at most two) inputs.
    ///
    /// # Safety
    /// As [`dot_2xn`].
    pub unsafe fn dot_4xn<const N: usize>(
        fmt: Format,
        rows: [&[u8]; 4],
        a: [&QuantizedActs; N],
    ) -> [[f32; 4]; N] {
        // SAFETY: as above.
        unsafe {
            if use_vnni() {
                vnni::dot_4xn::<N>(fmt, rows, a)
            } else {
                avx2::dot_4xn::<N>(fmt, rows, a)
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
    let acts = quantize_batch(xs, cols, batch);
    matmul_acts_impl(fmt, data, cols, &acts, first_row, n_rows, out, simd)
}

/// Like [`matmul_rows`] for inputs that are already quantized (so one quantization can serve several matrices and
/// every thread that splits the rows); `out[b * n_rows + r]` as there. Identical bits to quantizing inside.
#[allow(clippy::too_many_arguments)]
pub fn matmul_rows_acts(
    fmt: Format,
    data: &[u8],
    cols: usize,
    acts: &[QuantizedActs],
    first_row: usize,
    n_rows: usize,
    out: &mut [f32],
) {
    matmul_acts_impl(
        fmt,
        data,
        cols,
        acts,
        first_row,
        n_rows,
        out,
        crate::simd::use_avx2(),
    )
}

#[allow(clippy::too_many_arguments)]
fn matmul_acts_impl(
    fmt: Format,
    data: &[u8],
    cols: usize,
    acts: &[QuantizedActs],
    first_row: usize,
    n_rows: usize,
    out: &mut [f32],
    simd: bool,
) {
    #[cfg(target_arch = "x86_64")]
    let batch = acts.len();
    let rb = fmt.row_bytes(cols);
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
                // a tile of one or two inputs (decode, small speculative batches) reads four weight rows per pass
                if tile_end - tile <= 2 && r + 4 <= n_rows {
                    let rows = [row_of(r), row_of(r + 1), row_of(r + 2), row_of(r + 3)];
                    // SAFETY: `simd` implies AVX2+FMA; every row and input spans `cols / 32` blocks.
                    unsafe {
                        if tile_end - tile == 1 {
                            let g = x86::dot_4xn::<1>(fmt, rows, [&acts[tile]]);
                            for k in 0..4 {
                                out[tile * n_rows + r + k] = g[0][k];
                            }
                        } else {
                            let g = x86::dot_4xn::<2>(fmt, rows, [&acts[tile], &acts[tile + 1]]);
                            for k in 0..4 {
                                out[tile * n_rows + r + k] = g[0][k];
                                out[(tile + 1) * n_rows + r + k] = g[1][k];
                            }
                        }
                    }
                    r += 4;
                    continue;
                }
                // with AVX-512 four rows share each activation load (larger tiles of inputs, where decode's four-row path does not apply)
                if x86::has_four_rows() && r + 4 <= n_rows {
                    let rows = [row_of(r), row_of(r + 1), row_of(r + 2), row_of(r + 3)];
                    let mut b = tile;
                    while b < tile_end {
                        let n = (tile_end - b).min(4);
                        let a = &acts[b..b + n];
                        // SAFETY: `has_four_rows` implies AVX-512 BW/VNNI; every row and input spans `cols / 32` blocks.
                        let got: [[f32; 4]; 4] = unsafe {
                            match n {
                                4 => x86::dot_4rows::<4>(fmt, rows, [&a[0], &a[1], &a[2], &a[3]]),
                                3 => x86::dot_4rows::<3>(fmt, rows, [&a[0], &a[1], &a[2]])
                                    .map(|g| [g[0], g[1], g[2], 0.0]),
                                2 => x86::dot_4rows::<2>(fmt, rows, [&a[0], &a[1]])
                                    .map(|g| [g[0], g[1], 0.0, 0.0]),
                                _ => x86::dot_4rows::<1>(fmt, rows, [&a[0]])
                                    .map(|g| [g[0], 0.0, 0.0, 0.0]),
                            }
                        };
                        for k in 0..4 {
                            for i in 0..n {
                                out[(b + i) * n_rows + r + k] = got[k][i];
                            }
                        }
                        b += n;
                    }
                    r += 4;
                    continue;
                }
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

    #[test]
    fn the_vector_quantizer_matches_the_portable_one_on_ties_extremes_and_non_finite_values() {
        let mut xs = gaussian(32 * 40, 77, 2.5);
        // exact half-way cases at several scales, both signs, zeros, subnormals, and non-finite values
        for (i, v) in [
            0.5f32,
            -0.5,
            1.5,
            -1.5,
            126.5,
            -126.5,
            127.0,
            -127.0,
            0.49999997,
            -0.49999997,
            0.0,
            -0.0,
            1e-40,
            -1e-40,
            3.4e38,
        ]
        .iter()
        .enumerate()
        {
            xs[i] = *v;
        }
        // blocks with a known max so the scale makes the others land exactly on .5
        for k in 0..32 {
            xs[32 * 20 + k] = if k == 0 {
                127.0
            } else {
                (k as f32 - 16.0) * 0.5
            };
        }
        xs[32 * 30 + 3] = f32::NAN;
        xs[32 * 31 + 5] = f32::INFINITY;
        xs[32 * 32 + 7] = f32::NEG_INFINITY;
        for k in 0..32 {
            xs[32 * 33 + k] = 0.0;
        }
        let (mut q1, mut s1) = (vec![0i8; xs.len()], vec![0f32; xs.len() / 32]);
        quantize_portable(&xs, &mut q1, &mut s1);
        let fast = quantize_acts(&xs);
        assert_eq!(q1, fast.q);
        assert!(
            s1.iter()
                .zip(&fast.scales)
                .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()))
        );
    }

    #[test]
    fn the_four_row_path_gives_the_portable_bits_for_row_counts_offsets_and_tile_remainders() {
        if !crate::simd::use_avx2() {
            return;
        }
        for fmt in [Format::Q8_0, Format::Q4_0] {
            let m = matrix(fmt, 31, 352, 9);
            // batch 1 and 2 take the four-row path whole; 65 and 66 leave a one- or two-input remainder tile after a full one
            for batch in [1usize, 2, 3, 65, 66] {
                let xs = gaussian(batch * 352, 300 + batch as u64, 3.0);
                for (first, n) in [(0usize, 31usize), (1, 30), (3, 13), (2, 4), (5, 3)] {
                    let (fast, slow) = (
                        run(fmt, &m, &xs, batch, first, n, true),
                        run(fmt, &m, &xs, batch, first, n, false),
                    );
                    assert!(
                        fast.iter()
                            .zip(&slow)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{fmt:?} batch {batch} rows {first}+{n}"
                    );
                }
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

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_512_bit_two_row_kernel_gives_the_avx2_kernels_bits() {
        if !super::has_avx512_vnni() {
            return; // no AVX-512 + VNNI here: nothing to compare
        }
        for fmt in [Format::Q8_0, Format::Q4_0] {
            for cols in [32usize, 96, 288, 1024] {
                let m = matrix(fmt, 6, cols, 11 + cols as u64);
                // inputs include the extremes, whose products are the largest the byte multiply sees
                let mut xs = gaussian(4 * cols, 12, 3.0);
                for v in xs.iter_mut().step_by(7) {
                    *v *= 40.0;
                }
                let acts: Vec<QuantizedActs> = (0..4)
                    .map(|b| quantize_acts(&xs[b * cols..(b + 1) * cols]))
                    .collect();
                let rb = fmt.row_bytes(cols);
                for first in 0..5 {
                    let rows = [
                        &m.data[first * rb..(first + 1) * rb],
                        &m.data[(first + 1) * rb..(first + 2) * rb],
                    ];
                    // SAFETY: AVX512 + VNNI + AVX2 were detected; rows and inputs span whole blocks.
                    unsafe {
                        let r = [&acts[0], &acts[1], &acts[2], &acts[3]];
                        let (a, v) = (
                            super::avx2::dot_2xn::<4>(fmt, rows, r),
                            super::vnni512::dot_2xn::<4>(fmt, rows, r),
                        );
                        let (a1, v1) = (
                            super::avx2::dot_2xn::<1>(fmt, rows, [r[0]]),
                            super::vnni512::dot_2xn::<1>(fmt, rows, [r[0]]),
                        );
                        let (a3, v3) = (
                            super::avx2::dot_2xn::<3>(fmt, rows, [r[0], r[1], r[2]]),
                            super::vnni512::dot_2xn::<3>(fmt, rows, [r[0], r[1], r[2]]),
                        );
                        if first + 4 <= 6 {
                            let rows4 = [
                                rows[0],
                                rows[1],
                                &m.data[(first + 2) * rb..(first + 3) * rb],
                                &m.data[(first + 3) * rb..(first + 4) * rb],
                            ];
                            let q = super::vnni512::dot_4rows::<4>(fmt, rows4, r);
                            let q2 = super::vnni512::dot_4rows::<2>(fmt, rows4, [r[1], r[3]]);
                            for k in 0..4 {
                                let want = super::avx2::dot_2xn::<4>(fmt, [rows4[k], rows4[k]], r);
                                for i in 0..4 {
                                    assert_eq!(
                                        q[k][i].to_bits(),
                                        want[0][i].to_bits(),
                                        "4rows {fmt:?} cols {cols} row {k} input {i}"
                                    );
                                }
                                assert_eq!(q2[k][0].to_bits(), want[0][1].to_bits());
                                assert_eq!(q2[k][1].to_bits(), want[0][3].to_bits());
                            }
                        }
                        for k in 0..2 {
                            for i in 0..4 {
                                assert_eq!(
                                    a[k][i].to_bits(),
                                    v[k][i].to_bits(),
                                    "{fmt:?} cols {cols} row {first}+{k} input {i}"
                                );
                            }
                            assert_eq!(a1[k][0].to_bits(), v1[k][0].to_bits());
                            for i in 0..3 {
                                assert_eq!(a3[k][i].to_bits(), v3[k][i].to_bits());
                            }
                        }
                    }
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
