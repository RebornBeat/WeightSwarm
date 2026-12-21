//! The dot product every matrix kernel ends in.
//!
//! One canonical definition is used everywhere (float rows, decoded
//! quantized rows, attention scores, LoRA projections), so results never
//! depend on *which* kernel computed them — only on the machine's chosen
//! instruction set, fixed for the life of the process. Lane `l` of 32
//! accumulates elements `l, l+32, l+64, …`; the lanes are then summed in
//! index order and any tail (< 32 elements) is added sequentially. The
//! AVX2+FMA path and the portable path follow exactly this structure and
//! differ only in the rounding of fused multiply-adds.

const LANES: usize = 32;

fn reduce(acc: &[f32; LANES]) -> f32 {
    acc.iter().sum()
}

/// Portable implementation (the compiler vectorises the independent lanes).
pub fn dot_portable(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len() / LANES * LANES;
    let mut acc = [0f32; LANES];
    for (ca, cb) in a[..n].chunks_exact(LANES).zip(b[..n].chunks_exact(LANES)) {
        for i in 0..LANES {
            acc[i] += ca[i] * cb[i];
        }
    }
    let mut s = reduce(&acc);
    for i in n..a.len() {
        s += a[i] * b[i];
    }
    s
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{LANES, reduce};
    use std::arch::x86_64::*;

    /// # Safety
    /// The CPU must support AVX2 and FMA (checked by the caller).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let n = a.len() / LANES * LANES;
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        // SAFETY: every load below reads 8 f32s at offsets < n <= len, inside both slices.
        unsafe {
            let (mut a0, mut a1, mut a2, mut a3) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
            let mut i = 0;
            while i < n {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 8)), _mm256_loadu_ps(pb.add(i + 8)), a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 16)), _mm256_loadu_ps(pb.add(i + 16)), a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 24)), _mm256_loadu_ps(pb.add(i + 24)), a3);
                i += LANES;
            }
            let mut lanes = [0f32; LANES];
            _mm256_storeu_ps(lanes.as_mut_ptr(), a0);
            _mm256_storeu_ps(lanes.as_mut_ptr().add(8), a1);
            _mm256_storeu_ps(lanes.as_mut_ptr().add(16), a2);
            _mm256_storeu_ps(lanes.as_mut_ptr().add(24), a3);
            let mut s = reduce(&lanes);
            for j in n..a.len() {
                s += a[j] * b[j];
            }
            s
        }
    }
}

/// Whether the AVX2+FMA kernels are in use (false on other CPUs or with `WEIGHTSWARM_NO_SIMD=1`).
pub fn simd_active() -> bool {
    use_avx2()
}

pub(crate) fn use_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && std::env::var_os("WEIGHTSWARM_NO_SIMD").is_none())
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Dot product of two equal-length slices.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot of unequal lengths");
    #[cfg(target_arch = "x86_64")]
    if a.len() >= LANES && use_avx2() {
        // SAFETY: `use_avx2` verified AVX2 and FMA support.
        return unsafe { x86::dot_avx2(a, b) };
    }
    dot_portable(a, b)
}

/// IEEE half → single. Normal numbers (every real quantization scale) take a
/// few integer operations; zeros, subnormals, infinities and NaNs go through
/// the exact library path. Bit-for-bit equal to `half::f16::to_f32`.
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let w = h as u32;
    let exp = (w >> 10) & 0x1f;
    if exp == 0 || exp == 0x1f {
        return half::f16::from_bits(h).to_f32();
    }
    f32::from_bits(((w & 0x8000) << 16) | ((exp + 112) << 23) | ((w & 0x3ff) << 13))
}

/// AVX2 row decoders for the two most common block formats. Conversions from
/// small integers are exact and the scale is one multiply, so the output is
/// bit-identical to the scalar decoder.
#[cfg(target_arch = "x86_64")]
pub(crate) mod decode {
    use std::arch::x86_64::*;

    /// Decodes whole Q8_0 blocks (`34` bytes → `32` floats).
    ///
    /// # Safety
    /// AVX2 must be available; `bytes.len()` must be `34 * out.len() / 32`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn q8_0_row(bytes: &[u8], out: &mut [f32]) {
        debug_assert_eq!(bytes.len() / 34 * 32, out.len());
        // SAFETY: each block reads bytes [34b, 34b+34) and writes floats [32b, 32b+32), both in range by the contract.
        unsafe {
            for (b, blk) in bytes.chunks_exact(34).enumerate() {
                let dv = _mm256_set1_ps(super::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                let p = blk.as_ptr().add(2);
                let o = out.as_mut_ptr().add(b * 32);
                for g in 0..4 {
                    let q = _mm_loadl_epi64(p.add(8 * g) as *const __m128i);
                    let f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
                    _mm256_storeu_ps(o.add(8 * g), _mm256_mul_ps(f, dv));
                }
            }
        }
    }

    /// Decodes whole Q4_0 blocks (`18` bytes → `32` floats; low nibbles first).
    ///
    /// # Safety
    /// As for [`q8_0_row`].
    #[target_feature(enable = "avx2")]
    pub unsafe fn q4_0_row(bytes: &[u8], out: &mut [f32]) {
        debug_assert_eq!(bytes.len() / 18 * 32, out.len());
        // SAFETY: as above; the 16 nibble bytes of a block are bytes [2, 18).
        unsafe {
            let (mask, eight) = (_mm_set1_epi8(0x0F), _mm_set1_epi8(8));
            for (b, blk) in bytes.chunks_exact(18).enumerate() {
                let dv = _mm256_set1_ps(super::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                let v = _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i);
                let lo = _mm_sub_epi8(_mm_and_si128(v, mask), eight);
                let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(v, 4), mask), eight);
                let o = out.as_mut_ptr().add(b * 32);
                let conv = |x: __m128i| _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(x)), dv);
                _mm256_storeu_ps(o, conv(lo));
                _mm256_storeu_ps(o.add(8), conv(_mm_srli_si128(lo, 8)));
                _mm256_storeu_ps(o.add(16), conv(hi));
                _mm256_storeu_ps(o.add(24), conv(_mm_srli_si128(hi, 8)));
            }
        }
    }
}

/// Widens a row of bfloat16 (`brain`) or IEEE half values to f32. Exact in both cases.
pub fn widen_row(src: &[u16], brain: bool, out: &mut [f32]) {
    debug_assert!(out.len() >= src.len());
    #[cfg(target_arch = "x86_64")]
    if use_avx2() && is_x86_feature_detected!("f16c") {
        // SAFETY: AVX2 and F16C verified above; the loops stay within `src.len()` elements.
        unsafe { x86_widen::widen(src, brain, out) };
        return;
    }
    if brain {
        for (o, b) in out.iter_mut().zip(src) {
            *o = f32::from_bits((*b as u32) << 16);
        }
    } else {
        for (o, b) in out.iter_mut().zip(src) {
            *o = f16_to_f32(*b);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_widen {
    use std::arch::x86_64::*;

    /// # Safety
    /// Requires AVX2 and F16C.
    #[target_feature(enable = "avx2,f16c")]
    pub unsafe fn widen(src: &[u16], brain: bool, out: &mut [f32]) {
        let n = src.len() / 8 * 8;
        // SAFETY: each iteration reads 8 u16 and writes 8 f32 at offsets below `n <= len`.
        unsafe {
            for i in (0..n).step_by(8) {
                let v = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
                let f = if brain { _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16)) } else { _mm256_cvtph_ps(v) };
                _mm256_storeu_ps(out.as_mut_ptr().add(i), f);
            }
        }
        for i in n..src.len() {
            out[i] = if brain { f32::from_bits((src[i] as u32) << 16) } else { super::f16_to_f32(src[i]) };
        }
    }
}

/// Which implementation `dot` uses on this machine.
pub fn backend() -> &'static str {
    if use_avx2() { "avx2+fma" } else { "portable" }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn exact(a: &[f32], b: &[f32]) -> f64 {
        a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum()
    }

    #[test]
    fn fast_half_conversion_matches_the_library_for_every_bit_pattern() {
        for h in 0..=u16::MAX {
            let (a, b) = (f16_to_f32(h), half::f16::from_bits(h).to_f32());
            assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()), "{h:#06x}: {a} vs {b}");
        }
    }

    #[test]
    fn widening_sixteen_bit_rows_is_exact_for_every_bit_pattern() {
        let all: Vec<u16> = (0..=u16::MAX).collect();
        let mut out = vec![0f32; all.len()];
        for brain in [false, true] {
            widen_row(&all, brain, &mut out);
            for (b, o) in all.iter().zip(&out) {
                let want = if brain { half::bf16::from_bits(*b).to_f32() } else { half::f16::from_bits(*b).to_f32() };
                assert!(o.to_bits() == want.to_bits() || (o.is_nan() && want.is_nan()), "brain={brain} {b:#06x}");
            }
        }
        let mut short = [0f32; 5];
        widen_row(&[0x3c00, 0x4000, 0, 0xbc00, 0x7bff], false, &mut short);
        assert_eq!(short, [1.0, 2.0, 0.0, -1.0, 65504.0]);
    }

    #[test]
    fn every_length_is_accurate_including_tails() {
        for n in [0usize, 1, 7, 31, 32, 33, 63, 64, 65, 100, 255, 256, 1000, 4097] {
            let (a, b) = (data(n, 1), data(n, 2));
            let want = exact(&a, &b);
            let tol = 1e-4 * (n as f64).sqrt().max(1.0);
            assert!((dot(&a, &b) as f64 - want).abs() < tol, "n={n}: {} vs {want}", dot(&a, &b));
            assert!((dot_portable(&a, &b) as f64 - want).abs() < tol, "portable n={n}");
        }
    }

    #[test]
    fn the_fast_path_agrees_with_the_portable_one_to_rounding() {
        let (a, b) = (data(8192, 3), data(8192, 4));
        let (x, y) = (dot(&a, &b), dot_portable(&a, &b));
        assert!((x - y).abs() < 1e-3, "{x} vs {y} ({})", backend());
    }

    #[test]
    fn results_are_deterministic_and_nan_propagates() {
        let (a, b) = (data(500, 5), data(500, 6));
        assert_eq!(dot(&a, &b), dot(&a, &b));
        let mut c = a.clone();
        c[123] = f32::NAN;
        assert!(dot(&c, &b).is_nan());
        assert_eq!(dot(&[], &[]), 0.0);
    }

    #[test]
    #[should_panic(expected = "unequal lengths")]
    fn mismatched_lengths_are_a_bug_not_a_silent_truncation() {
        dot(&[1.0, 2.0], &[1.0]);
    }
}
