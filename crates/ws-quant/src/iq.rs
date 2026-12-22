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

/// Eight weights from an 8-byte grid entry, a sign byte and a scale.
#[inline(always)]
fn put8(out: &mut [f32], grid: u64, signs: u8, scale: f32) {
    let g = grid.to_le_bytes();
    for j in 0..8 {
        out[j] = scale * g[j] as f32 * sign(signs, j);
    }
}

/// 66-byte block: `d`, then 8 groups of (4 grid-index bytes, one u32 of four 7-bit sign codes and a 4-bit scale).
pub fn iq2_xxs(b: &[u8], out: &mut [f32]) {
    let d = h(b, 0);
    for ib32 in 0..8 {
        let at = 2 + 8 * ib32;
        let aux1 = u32le(b, at + 4);
        let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            put8(
                &mut out[ib32 * 32 + l * 8..],
                IQ2XXS_GRID[b[at + l] as usize],
                signs,
                db,
            );
        }
    }
}

/// 74-byte block: `d`, 32 u16 codes (9-bit grid index, 7-bit sign code), 8 scale bytes (two 4-bit scales each).
pub fn iq2_xs(b: &[u8], out: &mut [f32]) {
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
            put8(
                &mut out[ib32 * 32 + l * 8..],
                IQ2XS_GRID[(q & 511) as usize],
                signs,
                db[l / 2],
            );
        }
    }
}

/// 82-byte block: `d`, 32 index bytes, 32 sign bytes, 8 high-bit bytes, 8 scale bytes.
pub fn iq2_s(b: &[u8], out: &mut [f32]) {
    let d = h(b, 0);
    let (qs, signs, qh, scales) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
    for ib32 in 0..8 {
        let db = [
            d * (0.5 + (scales[ib32] & 0xf) as f32) * 0.25,
            d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25,
        ];
        for l in 0..4 {
            let idx = qs[4 * ib32 + l] as usize | ((qh[ib32] as usize) << (8 - 2 * l) & 0x300);
            put8(
                &mut out[ib32 * 32 + l * 8..],
                IQ2S_GRID[idx],
                signs[4 * ib32 + l],
                db[l / 2],
            );
        }
    }
}

#[inline(always)]
fn put4x2(out: &mut [f32], g1: u32, g2: u32, signs: u8, scale: f32) {
    let (a, c) = (g1.to_le_bytes(), g2.to_le_bytes());
    for j in 0..4 {
        out[j] = scale * a[j] as f32 * sign(signs, j);
        out[j + 4] = scale * c[j] as f32 * sign(signs, j + 4);
    }
}

/// 98-byte block: `d`, 64 grid-index bytes (4 weights each), then 8 u32 words of four sign codes and a 4-bit scale.
pub fn iq3_xxs(b: &[u8], out: &mut [f32]) {
    let d = h(b, 0);
    let (qs, sas) = (&b[2..66], &b[66..98]);
    for ib32 in 0..8 {
        let aux32 = u32le(sas, 4 * ib32);
        let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
            let q = &qs[8 * ib32..];
            put4x2(
                &mut out[ib32 * 32 + l * 8..],
                IQ3XXS_GRID[q[2 * l] as usize],
                IQ3XXS_GRID[q[2 * l + 1] as usize],
                signs,
                db,
            );
        }
    }
}

/// 110-byte block: `d`, 64 index bytes, 8 high-bit bytes, 32 sign bytes, 4 scale bytes.
pub fn iq3_s(b: &[u8], out: &mut [f32]) {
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
                put4x2(&mut out[(ib32 + half) * 32 + l * 8..], g1, g2, s[l], db);
            }
        }
    }
}

#[inline(always)]
fn put1(out: &mut [f32], grid: u64, delta: f32, scale: f32) {
    let g = grid.to_le_bytes();
    for j in 0..8 {
        out[j] = scale * (g[j] as i8 as f32 + delta);
    }
}

/// 50-byte block: `d`, 32 index bytes, 8 u16 words (3 high index bits per group, a 3-bit scale, a delta sign).
pub fn iq1_s(b: &[u8], out: &mut [f32]) {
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
            put1(&mut out[ib * 32 + l * 8..], IQ1S_GRID[idx], delta, dl);
        }
    }
}

/// 56-byte block with no `d` field: 32 index bytes, 16 high-bit bytes, 8 scale bytes whose top nibbles
/// together spell the f16 super-scale.
pub fn iq1_m(b: &[u8], out: &mut [f32]) {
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
            put1(
                &mut out[ib * 32 + l * 8..],
                IQ1S_GRID[idx[l]],
                delta[l],
                dl[l / 2],
            );
        }
    }
}
