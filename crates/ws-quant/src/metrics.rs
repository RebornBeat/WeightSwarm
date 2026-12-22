//! Error measures. Reconstruction error alone is not quality; output error
//! on realistic activations is the figure that tracks model behaviour.

use serde::{Deserialize, Serialize};

use crate::formats::QuantMatrix;

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ErrorReport {
    pub mse: f64,
    pub rmse: f64,
    /// Signal-to-quantization-noise ratio in dB (higher is better).
    pub snr_db: f64,
    pub cosine: f64,
    pub max_abs: f64,
}

pub fn tensor_error(orig: &[f32], deq: &[f32]) -> ErrorReport {
    assert_eq!(orig.len(), deq.len());
    let n = orig.len().max(1) as f64;
    let (mut se, mut sig, mut dot, mut nb, mut max) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (a, b) in orig.iter().zip(deq) {
        let (a, b) = (*a as f64, *b as f64);
        se += (a - b).powi(2);
        sig += a * a;
        dot += a * b;
        nb += b * b;
        max = max.max((a - b).abs());
    }
    let mse = se / n;
    ErrorReport {
        mse,
        rmse: mse.sqrt(),
        snr_db: if se == 0.0 {
            f64::INFINITY
        } else {
            10.0 * (sig / se).log10()
        },
        cosine: if sig == 0.0 || nb == 0.0 {
            1.0
        } else {
            dot / (sig.sqrt() * nb.sqrt())
        },
        max_abs: max,
    }
}

/// Relative L2 error of `W·x` over a set of activation vectors:
/// `‖Wx − Ŵx‖ / ‖Wx‖`, averaged. This is what layer-output drift looks like.
pub fn output_error(orig: &[f32], q: &QuantMatrix, activations: &[Vec<f32>]) -> f64 {
    let (rows, cols) = (q.rows, q.cols);
    let mut total = 0.0;
    let mut count = 0;
    let mut yq = vec![0f32; rows];
    for x in activations {
        let mut num = 0f64;
        let mut den = 0f64;
        q.matvec(x, &mut yq);
        for r in 0..rows {
            let exact: f32 = orig[r * cols..(r + 1) * cols]
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum();
            num += ((exact - yq[r]) as f64).powi(2);
            den += (exact as f64).powi(2);
        }
        if den > 0.0 {
            total += (num / den).sqrt();
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        total / count as f64
    }
}

/// Per-input-channel importance from sample activations (mean square), the
/// same statistic llama.cpp's imatrix gathers.
pub fn importance_from_activations(activations: &[Vec<f32>], cols: usize) -> Vec<f32> {
    let mut imp = vec![0f32; cols];
    for x in activations {
        for (i, v) in imp.iter_mut().zip(x) {
            *i += v * v;
        }
    }
    let n = activations.len().max(1) as f32;
    imp.iter_mut().for_each(|v| *v = (*v / n).max(1e-12));
    imp
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::Format;

    #[test]
    fn perfect_reconstruction_has_infinite_snr_and_unit_cosine() {
        let r = tensor_error(&[1.0, -2.0, 3.0], &[1.0, -2.0, 3.0]);
        assert_eq!((r.mse, r.max_abs, r.cosine), (0.0, 0.0, 1.0));
        assert!(r.snr_db.is_infinite());
    }

    #[test]
    fn known_error_values() {
        let r = tensor_error(&[1.0, 1.0], &[1.5, 0.5]);
        assert!(
            (r.mse - 0.25).abs() < 1e-12
                && (r.rmse - 0.5).abs() < 1e-12
                && (r.max_abs - 0.5).abs() < 1e-12
        );
        assert!((r.snr_db - 10.0 * (2.0f64 / 0.5).log10()).abs() < 1e-9);
    }

    #[test]
    fn output_error_shrinks_with_precision() {
        let (rows, cols) = (16, 64);
        let mut rng = ws_telemetry::stats::Rng::new(3);
        let w: Vec<f32> = (0..rows * cols)
            .map(|_| (rng.unit() as f32 - 0.5) * 0.1)
            .collect();
        let xs: Vec<Vec<f32>> = (0..8)
            .map(|_| (0..cols).map(|_| rng.unit() as f32 - 0.5).collect())
            .collect();
        let e = |f| output_error(&w, &QuantMatrix::quantize(f, &w, cols, None), &xs);
        assert!(e(Format::Q8_0) < e(Format::Q5_0) && e(Format::Q5_0) < e(Format::Q4_0));
        assert!(e(Format::F32) < 1e-6);
        let imp = importance_from_activations(&xs, cols);
        assert_eq!(imp.len(), cols);
        assert!(imp.iter().all(|v| *v > 0.0));
    }
}
