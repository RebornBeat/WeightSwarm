//! 8-bit floating point (OCP E4M3 "FN" and E5M2) with a per-row scale.
//!
//! A row of `n` values is stored as a little-endian `f32` scale followed by `n` bytes. The scale is
//! `max|x| / MAX` so the row uses the format's whole range (E4M3 tops out at 448, E5M2 at 57344),
//! which keeps outliers representable instead of saturating. Encoding rounds to nearest, ties to
//! even; the encoder never produces NaN or infinity codes (non-finite inputs are clamped to ±MAX
//! after scaling, and NaN encodes as zero), so a decoded row is always finite.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp8 {
    /// 4 exponent bits (bias 7), 3 mantissa bits; no infinities, max 448. More precision.
    E4M3,
    /// 5 exponent bits (bias 15), 2 mantissa bits; max 57344. More range.
    E5M2,
}

impl Fp8 {
    fn params(self) -> (u32, u32, i32, usize) {
        // (exponent bits, mantissa bits, bias, largest finite magnitude code)
        match self {
            Fp8::E4M3 => (4, 3, 7, 0x7E),
            Fp8::E5M2 => (5, 2, 15, 0x7B),
        }
    }

    /// Largest finite magnitude.
    pub fn max(self) -> f32 {
        match self {
            Fp8::E4M3 => 448.0,
            Fp8::E5M2 => 57344.0,
        }
    }

    /// Bytes a row of `n` values occupies.
    pub fn row_bytes(n: usize) -> usize {
        4 + n
    }

    fn table(self) -> &'static [f32; 128] {
        static T: [OnceLock<[f32; 128]>; 2] = [OnceLock::new(), OnceLock::new()];
        let i = self as usize;
        T[i].get_or_init(|| {
            let (eb, mb, bias, _) = self.params();
            let mut t = [0f32; 128];
            for (c, slot) in t.iter_mut().enumerate() {
                let (e, m) = (
                    (c as u32 >> mb) & ((1 << eb) - 1),
                    c as u32 & ((1 << mb) - 1),
                );
                let frac = m as f64 / (1u32 << mb) as f64;
                *slot = if e == 0 {
                    (frac * 2f64.powi(1 - bias)) as f32
                } else {
                    ((1.0 + frac) * 2f64.powi(e as i32 - bias)) as f32
                };
            }
            t
        })
    }

    /// Decodes one byte (without a scale). The reserved NaN/infinity codes decode to zero so a
    /// corrupted cache cannot inject non-finite values.
    pub fn decode(self, b: u8) -> f32 {
        let mag = (b & 0x7F) as usize;
        if mag > self.params().3 {
            return 0.0;
        }
        let v = self.table()[mag];
        if b & 0x80 != 0 { -v } else { v }
    }

    /// Encodes one already-scaled value, rounding to nearest with ties to the even code.
    pub fn encode(self, x: f32) -> u8 {
        if x.is_nan() {
            return 0;
        }
        let max_code = self.params().3;
        let t = self.table();
        let a = x.abs().min(self.max());
        // first code whose magnitude is >= a
        let hi = t[..=max_code].partition_point(|&m| m < a);
        let code = if hi == 0 {
            0
        } else if hi > max_code {
            max_code
        } else {
            let (lo, up) = (t[hi - 1], t[hi]);
            let (dl, du) = (a - lo, up - a);
            if dl < du || (dl == du && (hi - 1) % 2 == 0) {
                hi - 1
            } else {
                hi
            }
        };
        code as u8
            | if x.is_sign_negative() && code != 0 {
                0x80
            } else {
                0
            }
    }

    /// Appends the encoded row (`scale` then bytes) to `out`.
    pub fn quantize_row(self, x: &[f32], out: &mut Vec<u8>) {
        let amax = x
            .iter()
            .filter(|v| v.is_finite())
            .fold(0f32, |m, v| m.max(v.abs()));
        let scale = if amax > 0.0 { amax / self.max() } else { 1.0 };
        let inv = 1.0 / scale;
        out.extend_from_slice(&scale.to_le_bytes());
        out.extend(x.iter().map(|&v| {
            self.encode(if v.is_finite() {
                v * inv
            } else if v.is_nan() {
                0.0
            } else {
                v.signum() * self.max()
            })
        }));
    }

    /// Decodes a row produced by [`quantize_row`](Self::quantize_row).
    pub fn dequantize_row(self, row: &[u8], out: &mut [f32]) {
        let scale = f32::from_le_bytes([row[0], row[1], row[2], row[3]]);
        // a corrupted scale must not poison attention with NaN
        let scale = if scale.is_finite() { scale } else { 0.0 };
        for (o, &b) in out.iter_mut().zip(&row[4..]) {
            *o = self.decode(b) * scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_finite_code_round_trips_and_tables_are_monotonic() {
        for f in [Fp8::E4M3, Fp8::E5M2] {
            let max_code = f.params().3;
            let t = f.table();
            assert!(
                t[..=max_code].windows(2).all(|w| w[0] < w[1]),
                "{f:?} codes are strictly increasing"
            );
            assert_eq!(t[max_code], f.max());
            for c in 0..=max_code as u8 {
                assert_eq!(f.encode(f.decode(c)), c, "{f:?} code {c:#x}");
                if c != 0 {
                    assert_eq!(f.encode(f.decode(c | 0x80)), c | 0x80);
                }
            }
        }
    }

    #[test]
    fn known_values_match_the_ocp_definition() {
        let f = Fp8::E4M3;
        assert_eq!(f.decode(0x38), 1.0);
        assert_eq!(f.decode(0x7E), 448.0);
        assert_eq!(f.decode(0x01), 2f32.powi(-9));
        assert_eq!(f.decode(0x7F), 0.0, "NaN code never decodes to NaN");
        let g = Fp8::E5M2;
        assert_eq!(g.decode(0x3C), 1.0);
        assert_eq!(g.decode(0x7B), 57344.0);
        assert_eq!(g.decode(0x7C), 0.0, "infinity code decodes to zero");
    }

    #[test]
    fn rounds_to_nearest_with_ties_to_even_and_saturates() {
        let f = Fp8::E4M3;
        // between 1.0 (0x38) and 1.125 (0x39): midpoint ties to the even code
        assert_eq!(f.encode(1.0625), 0x38);
        assert_eq!(f.encode(1.0626), 0x39);
        // between 1.125 (0x39) and 1.25 (0x3A): midpoint ties to 0x3A
        assert_eq!(f.encode(1.1875), 0x3A);
        assert_eq!(f.decode(f.encode(1e9)), 448.0);
        assert_eq!(f.decode(f.encode(-1e9)), -448.0);
        assert_eq!(f.encode(f32::NAN), 0);
        assert_eq!(f.encode(-0.0), 0);
    }

    #[test]
    fn row_error_is_bounded_by_the_format_precision() {
        let mut s = 7u32;
        let mut r = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1 << 24) as f32 * 2.0 - 1.0
        };
        let x: Vec<f32> = (0..128)
            .map(|i| r() * if i == 5 { 300.0 } else { 3.0 })
            .collect();
        for (f, rel) in [(Fp8::E4M3, 0.0625f32), (Fp8::E5M2, 0.125)] {
            let mut enc = Vec::new();
            f.quantize_row(&x, &mut enc);
            assert_eq!(enc.len(), Fp8::row_bytes(x.len()));
            let mut y = vec![0f32; x.len()];
            f.dequantize_row(&enc, &mut y);
            let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (a, b) in x.iter().zip(&y) {
                // half-ulp relative error for normals, plus the subnormal floor relative to the row scale
                assert!(
                    (a - b).abs() <= a.abs() * rel + amax / f.max() * 2f32.powi(-8),
                    "{f:?}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn corrupted_scale_and_reserved_codes_never_yield_non_finite_values() {
        let mut row = vec![0xFF, 0xFF, 0xFF, 0xFF]; // NaN scale
        row.extend([0x7F, 0xFF, 0x38]);
        let mut out = [1f32; 3];
        Fp8::E4M3.dequantize_row(&row, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
    }
}
