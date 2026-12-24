//! Block decoders for the IQ1 / IQ2 / IQ3 families (ggml types IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
//! IQ1_S, IQ1_M). They are lattice codebooks: each small group of weights is one entry of a grid
//! (see [`crate::iq_tables`]), with a sign pattern and a scale. The arithmetic order matches ggml's
//! reference dequantisers (`db * grid * ±1`), so results are bit-identical to them.

use crate::iq_tables::*;
use crate::simd::f16_to_f32;

const IQ1S_DELTA: f32 = 0.125;

fn h(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

fn u32le(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn u16le(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

#[inline(always)]
fn sign(signs: u8, j: usize) -> f32 {
    if signs & KMASK_IQ2XS[j] != 0 {
        -1.0
    } else {
        1.0
    }
}

/// Writes eight weights at a time. The two implementations are bit-identical: ggml's order is
/// `(scale * grid) * ±1`, and multiplying by ±1 only sets the sign bit.
trait Put {
    /// `scale · grid[j] · (−1)^sign[j]`
    fn grid8(out: &mut [f32], grid: u64, signs: u8, scale: f32);
    /// `scale · (grid[j] + delta)` with signed grid bytes
    fn shift8(out: &mut [f32], grid: u64, delta: f32, scale: f32);
}

struct Scalar;

impl Put for Scalar {
    #[inline(always)]
    fn grid8(out: &mut [f32], grid: u64, signs: u8, scale: f32) {
        for (j, g) in grid.to_le_bytes().into_iter().enumerate() {
            out[j] = scale * g as f32 * sign(signs, j);
        }
    }
    #[inline(always)]
    fn shift8(out: &mut [f32], grid: u64, delta: f32, scale: f32) {
        for (j, g) in grid.to_le_bytes().into_iter().enumerate() {
            out[j] = scale * (g as i8 as f32 + delta);
        }
    }
}

/// Only used inside the `#[target_feature(enable = "avx2")]` wrappers below.
#[cfg(target_arch = "x86_64")]
struct Avx2;

#[cfg(target_arch = "x86_64")]
impl Put for Avx2 {
    #[inline(always)]
    fn grid8(out: &mut [f32], grid: u64, signs: u8, scale: f32) {
        use std::arch::x86_64::*;
        let out = &mut out[..8];
        // SAFETY: only reached through the AVX2 wrappers; `out` holds eight floats.
        unsafe {
            let g = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(grid as i64)));
            // bit j of `signs` moved to the sign bit of lane j
            let s = _mm256_sllv_epi32(
                _mm256_set1_epi32(signs as i32),
                _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24),
            );
            let s = _mm256_and_si256(s, _mm256_set1_epi32(i32::MIN));
            let v = _mm256_mul_ps(_mm256_set1_ps(scale), g);
            _mm256_storeu_ps(out.as_mut_ptr(), _mm256_xor_ps(v, _mm256_castsi256_ps(s)));
        }
    }
    #[inline(always)]
    fn shift8(out: &mut [f32], grid: u64, delta: f32, scale: f32) {
        use std::arch::x86_64::*;
        let out = &mut out[..8];
        // SAFETY: only reached through the AVX2 wrappers; `out` holds eight floats.
        unsafe {
            let g = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(grid as i64)));
            let v = _mm256_mul_ps(
                _mm256_set1_ps(scale),
                _mm256_add_ps(g, _mm256_set1_ps(delta)),
            );
            _mm256_storeu_ps(out.as_mut_ptr(), v);
        }
    }
}

/// 66-byte block: `d`, then 8 groups of (4 grid-index bytes, one u32 of four 7-bit sign codes and a 4-bit scale).
#[inline(always)]
fn iq2_xxs_with<P: Put>(b: &[u8], out: &mut [f32]) {
    let d = h(b, 0);
    for ib32 in 0..8 {
        let at = 2 + 8 * ib32;
        let aux1 = u32le(b, at + 4);
        let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            P::grid8(
                &mut out[ib32 * 32 + l * 8..],
                IQ2XXS_GRID[b[at + l] as usize],
                signs,
                db,
            );
        }
    }
}

/// 74-byte block: `d`, 32 u16 codes (9-bit grid index, 7-bit sign code), 8 scale bytes (two 4-bit scales each).
#[inline(always)]
fn iq2_xs_with<P: Put>(b: &[u8], out: &mut [f32]) {
    let d = h(b, 0);
    for ib32 in 0..8 {
        let sc = b[66 + ib32];
        let db = [
            d * (0.5 + (sc & 0xf) as f32) * 0.25,
            d * (0.5 + (sc >> 4) as f32) * 0.25,
        ];
        for l in 0..4 {
            let q = u16le(b, 2 + 2 * (4 * ib32 + l));
            let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
            P::grid8(
                &mut out[ib32 * 32 + l * 8..],
                IQ2XS_GRID[(q & 511) as usize],
                signs,
                db[l / 2],
            );
        }
    }
}

/// 82-byte block: `d`, 32 index bytes, 32 sign bytes, 8 high-bit bytes, 8 scale bytes.
#[inline(always)]
fn iq2_s_with<P: Put>(b: &[u8], out: &mut [f32]) {
    let d = h(b, 0);
    let (qs, signs, qh, scales) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
    for ib32 in 0..8 {
        let db = [
            d * (0.5 + (scales[ib32] & 0xf) as f32) * 0.25,
            d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25,
        ];
        for l in 0..4 {
            let idx = qs[4 * ib32 + l] as usize | ((qh[ib32] as usize) << (8 - 2 * l) & 0x300);
            P::grid8(
                &mut out[ib32 * 32 + l * 8..],
                IQ2S_GRID[idx],
                signs[4 * ib32 + l],
                db[l / 2],
            );
        }
    }
}

/// 98-byte block: `d`, 64 grid-index bytes (4 weights each), then 8 u32 words of four sign codes and a 4-bit scale.
#[inline(always)]
fn iq3_xxs_with<P: Put>(b: &[u8], out: &mut [f32]) {
    let d = h(b, 0);
    let (qs, sas) = (&b[2..66], &b[66..98]);
    for ib32 in 0..8 {
        let aux32 = u32le(sas, 4 * ib32);
        let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
            let q = &qs[8 * ib32..];
            P::grid8(
                &mut out[ib32 * 32 + l * 8..],
                IQ3XXS_GRID[q[2 * l] as usize] as u64
                    | (IQ3XXS_GRID[q[2 * l + 1] as usize] as u64) << 32,
                signs,
                db,
            );
        }
    }
}

/// 110-byte block: `d`, 64 index bytes, 8 high-bit bytes, 32 sign bytes, 4 scale bytes.
#[inline(always)]
fn iq3_s_with<P: Put>(b: &[u8], out: &mut [f32]) {
    let d = h(b, 0);
    let (qs, qh, signs, scales) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
    for pair in 0..4 {
        let ib32 = pair * 2;
        let dbs = [
            d * (1 + 2 * (scales[ib32 / 2] & 0xf) as u32) as f32,
            d * (1 + 2 * (scales[ib32 / 2] >> 4) as u32) as f32,
        ];
        for (half, db) in dbs.into_iter().enumerate() {
            let q = &qs[(ib32 + half) * 8..];
            let s = &signs[(ib32 + half) * 4..];
            let hq = qh[ib32 + half] as usize;
            for l in 0..4 {
                let g1 = IQ3S_GRID[q[2 * l] as usize | ((hq << (8 - 2 * l)) & 256)];
                let g2 = IQ3S_GRID[q[2 * l + 1] as usize | ((hq << (7 - 2 * l)) & 256)];
                P::grid8(
                    &mut out[(ib32 + half) * 32 + l * 8..],
                    g1 as u64 | (g2 as u64) << 32,
                    s[l],
                    db,
                );
            }
        }
    }
}

/// 50-byte block: `d`, 32 index bytes, 8 u16 words (3 high index bits per group, a 3-bit scale, a delta sign).
#[inline(always)]
fn iq1_s_with<P: Put>(b: &[u8], out: &mut [f32]) {
    let d = h(b, 0);
    for ib in 0..8 {
        let qh = u16le(b, 34 + 2 * ib);
        let dl = d * (2 * ((qh >> 12) & 7) as u32 + 1) as f32;
        let delta = if qh & 0x8000 != 0 {
            -IQ1S_DELTA
        } else {
            IQ1S_DELTA
        };
        for l in 0..4 {
            let idx = b[2 + 4 * ib + l] as usize | ((((qh >> (3 * l)) & 7) as usize) << 8);
            P::shift8(&mut out[ib * 32 + l * 8..], IQ1S_GRID[idx], delta, dl);
        }
    }
}

/// 56-byte block with no `d` field: 32 index bytes, 16 high-bit bytes, 8 scale bytes whose top nibbles
/// together spell the f16 super-scale.
#[inline(always)]
fn iq1_m_with<P: Put>(b: &[u8], out: &mut [f32]) {
    let sc: [u16; 4] = [u16le(b, 48), u16le(b, 50), u16le(b, 52), u16le(b, 54)];
    let bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    let d = f16_to_f32(bits);
    for ib in 0..8 {
        let (qs, qh) = (&b[4 * ib..], &b[32 + 2 * ib..]);
        let dl = [
            d * (2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 7) as u32 + 1) as f32,
            d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) as u32 + 1) as f32,
        ];
        let idx = [
            qs[0] as usize | ((qh[0] as usize) << 8 & 0x700),
            qs[1] as usize | ((qh[0] as usize) << 4 & 0x700),
            qs[2] as usize | ((qh[1] as usize) << 8 & 0x700),
            qs[3] as usize | ((qh[1] as usize) << 4 & 0x700),
        ];
        let delta = [qh[0] & 0x08, qh[0] & 0x80, qh[1] & 0x08, qh[1] & 0x80]
            .map(|m| if m != 0 { -IQ1S_DELTA } else { IQ1S_DELTA });
        for l in 0..4 {
            P::shift8(
                &mut out[ib * 32 + l * 8..],
                IQ1S_GRID[idx[l]],
                delta[l],
                dl[l / 2],
            );
        }
    }
}

macro_rules! decoders {
    ($($name:ident, $with:ident, $avx2:ident;)*) => {
        $(
            /// One block: `b` and `out` have the format's block sizes.
            pub fn $name(b: &[u8], out: &mut [f32]) {
                #[cfg(target_arch = "x86_64")]
                if crate::simd::use_avx2() {
                    // SAFETY: AVX2 support verified by `use_avx2`.
                    return unsafe { $avx2(b, out) };
                }
                $with::<Scalar>(b, out)
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2")]
            unsafe fn $avx2(b: &[u8], out: &mut [f32]) {
                $with::<Avx2>(b, out)
            }
        )*
        #[cfg(all(test, target_arch = "x86_64"))]
        const PAIRS: &[(&str, usize, Decode, unsafe fn(&[u8], &mut [f32]))] =
            &[$((stringify!($name), BYTES, $with::<Scalar>, $avx2),)*];
    };
}

decoders! {
    iq2_xxs, iq2_xxs_with, iq2_xxs_avx2;
    iq2_xs, iq2_xs_with, iq2_xs_avx2;
    iq2_s, iq2_s_with, iq2_s_avx2;
    iq3_xxs, iq3_xxs_with, iq3_xxs_avx2;
    iq3_s, iq3_s_with, iq3_s_avx2;
    iq1_s, iq1_s_with, iq1_s_avx2;
    iq1_m, iq1_m_with, iq1_m_avx2;
}

#[cfg(all(test, target_arch = "x86_64"))]
type Decode = fn(&[u8], &mut [f32]);
#[cfg(all(test, target_arch = "x86_64"))]
const BYTES: usize = 128; // at least every format's block

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn the_avx2_decoders_equal_the_scalar_ones_bit_for_bit() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut s = 7u64;
        for (name, bytes, scalar, avx2) in PAIRS {
            for round in 0..200 {
                let mut b: Vec<u8> = (0..*bytes)
                    .map(|_| {
                        s = s
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        (s >> 40) as u8
                    })
                    .collect();
                if *name == "iq1_m" {
                    b[49] = (b[49] & 0x0f) | 0x30; // a finite scale, spread over four words
                    b[55] = (b[55] & 0x0f) | 0x20;
                } else {
                    b[..2].copy_from_slice(&half::f16::from_f32(0.0123).to_le_bytes());
                }
                let (mut x, mut y) = (vec![0f32; 256], vec![1f32; 256]);
                scalar(&b, &mut x);
                // SAFETY: AVX2 detected above; both buffers have the block sizes.
                unsafe { avx2(&b, &mut y) };
                assert!(
                    x.iter().zip(&y).all(|(p, q)| p.to_bits() == q.to_bits()),
                    "{name} round {round}"
                );
            }
        }
    }
}
