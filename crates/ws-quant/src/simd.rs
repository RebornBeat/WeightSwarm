//! The dot product every matrix kernel ends in.
//!
//! One canonical definition is used everywhere (float rows, decoded
//! quantized rows, attention scores, LoRA projections), so results never
//! depend on *which* kernel computed them — only on the machine's chosen
//! instruction set, fixed for the life of the process. Lane `l` of 32
//! accumulates elements `l, l+32, l+64, …`; the lanes are then summed as
//! a fixed tree (`reduce`) and any tail (< 32 elements) is added sequentially. The
//! AVX2+FMA path and the portable path follow exactly this structure and
//! differ only in the rounding of fused multiply-adds.

const LANES: usize = 32;

/// The 32 lanes as a tree of additions: `(a0 + a8) + (a16 + a24)` per eighth, then pairs, then halves. A vector unit does
/// this in a handful of instructions, where adding in index order costs more than a short dot product itself.
fn reduce(acc: &[f32; LANES]) -> f32 {
    let t: [f32; 8] = std::array::from_fn(|i| (acc[i] + acc[i + 8]) + (acc[i + 16] + acc[i + 24]));
    ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]))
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
    use super::LANES;
    use std::arch::x86_64::*;

    /// `super::reduce` on registers.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn reduce(a: [__m256; 4]) -> f32 {
        let t = _mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3]));
        let h = _mm256_hadd_ps(_mm256_hadd_ps(t, t), _mm256_setzero_ps());
        _mm_cvtss_f32(_mm_add_ss(
            _mm256_castps256_ps128(h),
            _mm256_extractf128_ps::<1>(h),
        ))
    }

    /// # Safety
    /// The CPU must support AVX2 and FMA (checked by the caller).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let n = a.len() / LANES * LANES;
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        // SAFETY: every load below reads 8 f32s at offsets < n <= len, inside both slices.
        unsafe {
            let (mut a0, mut a1, mut a2, mut a3) = (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            );
            let mut i = 0;
            while i < n {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), a0);
                a1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 8)),
                    _mm256_loadu_ps(pb.add(i + 8)),
                    a1,
                );
                a2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 16)),
                    _mm256_loadu_ps(pb.add(i + 16)),
                    a2,
                );
                a3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 24)),
                    _mm256_loadu_ps(pb.add(i + 24)),
                    a3,
                );
                i += LANES;
            }
            let mut s = reduce([a0, a1, a2, a3]);
            for j in n..a.len() {
                s += a[j] * b[j];
            }
            s
        }
    }

    /// [`dot_avx2`] with its four 8-lane accumulators held in two registers: the same operations on the same lanes.
    ///
    /// # Safety
    /// The CPU must support AVX-512 F, AVX2 and FMA.
    #[target_feature(enable = "avx2,fma,avx512f")]
    pub unsafe fn dot_avx512(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let n = a.len() / LANES * LANES;
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        // SAFETY: every load below reads 16 f32s at offsets < n <= len, inside both slices.
        unsafe {
            let (mut lo, mut hi) = (_mm512_setzero_ps(), _mm512_setzero_ps());
            let mut i = 0;
            while i < n {
                lo = _mm512_fmadd_ps(_mm512_loadu_ps(pa.add(i)), _mm512_loadu_ps(pb.add(i)), lo);
                let (x, y) = (
                    _mm512_loadu_ps(pa.add(i + 16)),
                    _mm512_loadu_ps(pb.add(i + 16)),
                );
                hi = _mm512_fmadd_ps(x, y, hi);
                i += LANES;
            }
            let half = |v: __m512| {
                let top = _mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v));
                [_mm512_castps512_ps256(v), _mm256_castpd_ps(top)]
            };
            let ([a0, a1], [a2, a3]) = (half(lo), half(hi));
            let mut s = reduce([a0, a1, a2, a3]);
            for j in n..a.len() {
                s += a[j] * b[j];
            }
            s
        }
    }

    /// `N` dot products of one row against `N` inputs at once (`xs[j]` points at input `j`, all `a.len()` long). Each
    /// result is computed with exactly the operations of [`dot_avx2`] — same lanes, same fused multiply-adds, same
    /// reduction and tail — so it is bit-identical to calling `dot` per input; the gain is that the row is loaded once
    /// and `4·N` independent accumulator chains hide the FMA latency that a single dot (4 chains) cannot.
    ///
    /// # Safety
    /// AVX2 and FMA must be available; every `xs[j]` must be valid for `a.len()` reads.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::needless_range_loop)] // index loops mirror dot_avx2 lane for lane
    pub unsafe fn dot_n<const N: usize>(a: &[f32], xs: [*const f32; N], out: &mut [f32; N]) {
        let n = a.len() / LANES * LANES;
        let pa = a.as_ptr();
        // SAFETY: loads stay below n <= len for the row and, by the caller's contract, for every input.
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); 4]; N];
            let mut i = 0;
            while i < n {
                for q in 0..4 {
                    let r = _mm256_loadu_ps(pa.add(i + 8 * q));
                    for j in 0..N {
                        acc[j][q] =
                            _mm256_fmadd_ps(r, _mm256_loadu_ps(xs[j].add(i + 8 * q)), acc[j][q]);
                    }
                }
                i += LANES;
            }
            for j in 0..N {
                let mut s = reduce(acc[j]);
                for t in n..a.len() {
                    s += a[t] * *xs[j].add(t);
                }
                out[j] = s;
            }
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
        *ON.get_or_init(|| {
            is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("f16c")
                && is_x86_feature_detected!("fma")
                && std::env::var_os("WEIGHTSWARM_NO_SIMD").is_none()
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// AVX-512 F on top of [`use_avx2`] (`WEIGHTSWARM_NO_AVX512=1` turns it off).
#[cfg(target_arch = "x86_64")]
pub(crate) fn use_avx512() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        use_avx2()
            && is_x86_feature_detected!("avx512f")
            && std::env::var_os("WEIGHTSWARM_NO_AVX512").is_none()
    })
}

/// Dot product of two equal-length slices.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot of unequal lengths");
    #[cfg(target_arch = "x86_64")]
    if a.len() >= LANES && use_avx512() {
        // SAFETY: `use_avx512` verified AVX-512 F, AVX2 and FMA support.
        return unsafe { x86::dot_avx512(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    if a.len() >= LANES && use_avx2() {
        // SAFETY: `use_avx2` verified AVX2 and FMA support.
        return unsafe { x86::dot_avx2(a, b) };
    }
    dot_portable(a, b)
}

/// `out[b·stride] = dot(row, xs[b·cols .. (b+1)·cols])` for every `b < batch`, bit-identical to calling [`dot`] for each
/// input but several at a time (see `x86::dot_n`). `cols` is `row.len()`.
pub fn dot_batch(row: &[f32], xs: &[f32], batch: usize, out: &mut [f32], stride: usize) {
    let cols = row.len();
    assert!(xs.len() >= batch * cols && (batch == 0 || out.len() > (batch - 1) * stride));
    #[cfg(target_arch = "x86_64")]
    if cols >= LANES && use_avx2() {
        let mut b = 0;
        let base = xs.as_ptr();
        while b < batch {
            let left = batch - b;
            // SAFETY: AVX2/FMA verified above; input pointers are within `xs` (asserted) for `cols` reads each.
            unsafe {
                if left >= 3 {
                    let mut r = [0f32; 3];
                    x86::dot_n::<3>(
                        row,
                        [
                            base.add(b * cols),
                            base.add((b + 1) * cols),
                            base.add((b + 2) * cols),
                        ],
                        &mut r,
                    );
                    for (j, v) in r.iter().enumerate() {
                        out[(b + j) * stride] = *v;
                    }
                    b += 3;
                } else if left == 2 {
                    let mut r = [0f32; 2];
                    x86::dot_n::<2>(row, [base.add(b * cols), base.add((b + 1) * cols)], &mut r);
                    out[b * stride] = r[0];
                    out[(b + 1) * stride] = r[1];
                    b += 2;
                } else {
                    out[b * stride] = x86::dot_avx2(row, &xs[b * cols..(b + 1) * cols]);
                    b += 1;
                }
            }
        }
        return;
    }
    for b in 0..batch {
        out[b * stride] = dot(row, &xs[b * cols..(b + 1) * cols]);
    }
}

/// Scores of one query against 8 keys stored as a tile: `tile[d * 8 + lane]` is dimension `d` of key `lane`.
/// Each lane accumulates `q[d] · k[d]` in order of `d`, a multiply and then an add per step (no fused
/// multiply-add), so the AVX2 and portable versions agree bit for bit with each other and with
/// [`tile_score_one`] for every lane.
pub fn tile_scores8(q: &[f32], tile: &[f32], out: &mut [f32; 8]) {
    assert_eq!(
        tile.len(),
        q.len() * 8,
        "a tile holds 8 keys of the query's width"
    );
    #[cfg(target_arch = "x86_64")]
    if use_avx2() {
        // SAFETY: `use_avx2` verified AVX2; the length was checked above.
        unsafe { x86_tile::scores8(q, tile, out) };
        return;
    }
    *out = [0.0; 8];
    for (d, qd) in q.iter().enumerate() {
        for l in 0..8 {
            out[l] += qd * tile[d * 8 + l];
        }
    }
}

/// One lane of [`tile_scores8`], for reading single positions out of a tile (token trees, tails).
pub fn tile_score_one(q: &[f32], tile: &[f32], lane: usize) -> f32 {
    let mut acc = 0f32;
    for (d, qd) in q.iter().enumerate() {
        acc += qd * tile[d * 8 + lane];
    }
    acc
}

#[cfg(target_arch = "x86_64")]
mod x86_tile {
    use std::arch::x86_64::*;

    /// # Safety
    /// The CPU must support AVX2 and `tile.len() == q.len() * 8`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn scores8(q: &[f32], tile: &[f32], out: &mut [f32; 8]) {
        let mut acc = _mm256_setzero_ps();
        for (d, qd) in q.iter().enumerate() {
            // SAFETY: d < q.len(), so the 8 floats at d * 8 lie inside the tile.
            acc = _mm256_add_ps(
                acc,
                _mm256_mul_ps(_mm256_set1_ps(*qd), unsafe {
                    _mm256_loadu_ps(tile.as_ptr().add(d * 8))
                }),
            );
        }
        // SAFETY: `out` is 8 floats.
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), acc) };
    }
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
                let conv =
                    |x: __m128i| _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(x)), dv);
                _mm256_storeu_ps(o, conv(lo));
                _mm256_storeu_ps(o.add(8), conv(_mm_srli_si128(lo, 8)));
                _mm256_storeu_ps(o.add(16), conv(hi));
                _mm256_storeu_ps(o.add(24), conv(_mm_srli_si128(hi, 8)));
            }
        }
    }
    /// Decodes whole Q4_1 blocks (`20` bytes → `32` floats): `q·d + m`, multiply then add (no fusing), as the scalar code does.
    ///
    /// # Safety
    /// As for [`q8_0_row`], with `bytes.len() == 20 * out.len() / 32`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn q4_1_row(bytes: &[u8], out: &mut [f32]) {
        debug_assert_eq!(bytes.len() / 20 * 32, out.len());
        // SAFETY: each block reads bytes [20b, 20b+20) and writes floats [32b, 32b+32); the nibble bytes are [4, 20).
        unsafe {
            let mask = _mm_set1_epi8(0x0F);
            for (b, blk) in bytes.chunks_exact(20).enumerate() {
                let dv = _mm256_set1_ps(super::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                let mv = _mm256_set1_ps(super::f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])));
                let v = _mm_loadu_si128(blk.as_ptr().add(4) as *const __m128i);
                let lo = _mm_and_si128(v, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
                let o = out.as_mut_ptr().add(b * 32);
                let conv = |x: __m128i| {
                    _mm256_add_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(x)), dv),
                        mv,
                    )
                };
                _mm256_storeu_ps(o, conv(lo));
                _mm256_storeu_ps(o.add(8), conv(_mm_srli_si128(lo, 8)));
                _mm256_storeu_ps(o.add(16), conv(hi));
                _mm256_storeu_ps(o.add(24), conv(_mm_srli_si128(hi, 8)));
            }
        }
    }

    /// The fifth bits of a Q5 block: byte `i` of the result is `0x10` when bit `i` of `qh` is set, else `0`.
    #[inline(always)]
    unsafe fn fifth_bits(qh: u32) -> __m256i {
        // SAFETY: register-only operations; AVX2 is enabled by every caller.
        unsafe {
            let v = _mm256_set1_epi32(qh as i32);
            // lane 0 needs byte 0 for bits 0..8 and byte 1 for 8..16; lane 1 needs bytes 2 and 3
            let spread = _mm256_setr_epi8(
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3,
                3, 3, 3, 3,
            );
            let sel = _mm256_setr_epi8(
                1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
                -128, 1, 2, 4, 8, 16, 32, 64, -128,
            );
            let picked = _mm256_and_si256(_mm256_shuffle_epi8(v, spread), sel);
            _mm256_and_si256(_mm256_cmpeq_epi8(picked, sel), _mm256_set1_epi8(0x10))
        }
    }

    /// Decodes whole Q5_0 blocks (`22` bytes → `32` floats).
    ///
    /// # Safety
    /// As for [`q8_0_row`], with `bytes.len() == 22 * out.len() / 32`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn q5_0_row(bytes: &[u8], out: &mut [f32]) {
        debug_assert_eq!(bytes.len() / 22 * 32, out.len());
        // SAFETY: each block reads bytes [22b, 22b+22) (nibbles at [6, 22)) and writes 32 floats.
        unsafe {
            let (mask, sixteen) = (_mm_set1_epi8(0x0F), _mm_set1_epi8(16));
            for (b, blk) in bytes.chunks_exact(22).enumerate() {
                let dv = _mm256_set1_ps(super::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                let fifth = fifth_bits(u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]));
                let v = _mm_loadu_si128(blk.as_ptr().add(6) as *const __m128i);
                let lo = _mm_sub_epi8(
                    _mm_or_si128(_mm_and_si128(v, mask), _mm256_castsi256_si128(fifth)),
                    sixteen,
                );
                let hi = _mm_sub_epi8(
                    _mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16(v, 4), mask),
                        _mm256_extracti128_si256(fifth, 1),
                    ),
                    sixteen,
                );
                let o = out.as_mut_ptr().add(b * 32);
                let conv =
                    |x: __m128i| _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(x)), dv);
                _mm256_storeu_ps(o, conv(lo));
                _mm256_storeu_ps(o.add(8), conv(_mm_srli_si128(lo, 8)));
                _mm256_storeu_ps(o.add(16), conv(hi));
                _mm256_storeu_ps(o.add(24), conv(_mm_srli_si128(hi, 8)));
            }
        }
    }

    /// Decodes whole Q5_1 blocks (`24` bytes → `32` floats).
    ///
    /// # Safety
    /// As for [`q8_0_row`], with `bytes.len() == 24 * out.len() / 32`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn q5_1_row(bytes: &[u8], out: &mut [f32]) {
        debug_assert_eq!(bytes.len() / 24 * 32, out.len());
        // SAFETY: each block reads bytes [24b, 24b+24) (nibbles at [8, 24)) and writes 32 floats.
        unsafe {
            let mask = _mm_set1_epi8(0x0F);
            for (b, blk) in bytes.chunks_exact(24).enumerate() {
                let dv = _mm256_set1_ps(super::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                let mv = _mm256_set1_ps(super::f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])));
                let fifth = fifth_bits(u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]));
                let v = _mm_loadu_si128(blk.as_ptr().add(8) as *const __m128i);
                let lo = _mm_or_si128(_mm_and_si128(v, mask), _mm256_castsi256_si128(fifth));
                let hi = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16(v, 4), mask),
                    _mm256_extracti128_si256(fifth, 1),
                );
                let o = out.as_mut_ptr().add(b * 32);
                let conv = |x: __m128i| {
                    _mm256_add_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(x)), dv),
                        mv,
                    )
                };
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
                let f = if brain {
                    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16))
                } else {
                    _mm256_cvtph_ps(v)
                };
                _mm256_storeu_ps(out.as_mut_ptr().add(i), f);
            }
        }
        for i in n..src.len() {
            out[i] = if brain {
                f32::from_bits((src[i] as u32) << 16)
            } else {
                super::f16_to_f32(src[i])
            };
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
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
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
            assert!(
                a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                "{h:#06x}: {a} vs {b}"
            );
        }
    }

    #[test]
    fn widening_sixteen_bit_rows_is_exact_for_every_bit_pattern() {
        let all: Vec<u16> = (0..=u16::MAX).collect();
        let mut out = vec![0f32; all.len()];
        for brain in [false, true] {
            widen_row(&all, brain, &mut out);
            for (b, o) in all.iter().zip(&out) {
                let want = if brain {
                    half::bf16::from_bits(*b).to_f32()
                } else {
                    half::f16::from_bits(*b).to_f32()
                };
                assert!(
                    o.to_bits() == want.to_bits() || (o.is_nan() && want.is_nan()),
                    "brain={brain} {b:#06x}"
                );
            }
        }
        let mut short = [0f32; 5];
        widen_row(&[0x3c00, 0x4000, 0, 0xbc00, 0x7bff], false, &mut short);
        assert_eq!(short, [1.0, 2.0, 0.0, -1.0, 65504.0]);
    }

    #[test]
    fn every_length_is_accurate_including_tails() {
        for n in [
            0usize, 1, 7, 31, 32, 33, 63, 64, 65, 100, 255, 256, 1000, 4097,
        ] {
            let (a, b) = (data(n, 1), data(n, 2));
            let want = exact(&a, &b);
            let tol = 1e-4 * (n as f64).sqrt().max(1.0);
            assert!(
                (dot(&a, &b) as f64 - want).abs() < tol,
                "n={n}: {} vs {want}",
                dot(&a, &b)
            );
            assert!(
                (dot_portable(&a, &b) as f64 - want).abs() < tol,
                "portable n={n}"
            );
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

#[cfg(test)]
mod tile_tests {
    use super::*;

    #[test]
    fn tile_scores_are_bit_identical_across_implementations_and_lanes() {
        let mut st = 9u32;
        let mut r = || {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            (st >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        for hd in [1usize, 7, 8, 64, 80, 128] {
            let q: Vec<f32> = (0..hd).map(|_| r() * 40.0).collect();
            let tile: Vec<f32> = (0..hd * 8).map(|_| r() * 40.0).collect();
            let mut out = [0f32; 8];
            tile_scores8(&q, &tile, &mut out);
            let mut portable = [0f32; 8];
            for (d, qd) in q.iter().enumerate() {
                for l in 0..8 {
                    portable[l] += qd * tile[d * 8 + l];
                }
            }
            for l in 0..8 {
                assert_eq!(out[l].to_bits(), portable[l].to_bits(), "hd {hd} lane {l}");
                assert_eq!(tile_score_one(&q, &tile, l).to_bits(), out[l].to_bits());
            }
        }
    }

    #[test]
    fn dot_batch_is_bit_identical_to_dot_for_every_length_and_batch() {
        let mut seed = 3u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        };
        for cols in [1usize, 7, 31, 32, 33, 64, 95, 96, 128, 1000, 2048] {
            let row: Vec<f32> = (0..cols).map(|_| next()).collect();
            for batch in 0..9usize {
                let xs: Vec<f32> = (0..batch * cols).map(|_| next()).collect();
                for stride in [1usize, 5] {
                    let mut out = vec![f32::NAN; batch.max(1) * stride];
                    dot_batch(&row, &xs, batch, &mut out, stride);
                    for b in 0..batch {
                        let want = dot(&row, &xs[b * cols..(b + 1) * cols]);
                        assert_eq!(
                            out[b * stride].to_bits(),
                            want.to_bits(),
                            "cols {cols} batch {batch} b {b}"
                        );
                    }
                }
            }
        }
    }
}
