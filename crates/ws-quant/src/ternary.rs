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
}
