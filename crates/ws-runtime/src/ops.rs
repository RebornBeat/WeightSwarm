//! Numerical building blocks. All operate on `f32` slices.

/// `out = x / rms(x) * weight`.
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    debug_assert!(out.len() == x.len() && x.len() == weight.len());
    let ss = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / ((ss + eps as f64).sqrt() as f32);
    for ((o, v), w) in out.iter_mut().zip(x).zip(weight) {
        *o = v * inv * w;
    }
}

/// `out = (x − mean) / sqrt(var + eps) · weight + bias` (LayerNorm).
pub fn layernorm(out: &mut [f32], x: &[f32], weight: &[f32], bias: Option<&[f32]>, eps: f32) {
    debug_assert!(out.len() == x.len() && x.len() == weight.len());
    let n = x.len() as f64;
    let mean = x.iter().map(|v| *v as f64).sum::<f64>() / n;
    let var = x
        .iter()
        .map(|v| (*v as f64 - mean) * (*v as f64 - mean))
        .sum::<f64>()
        / n;
    let inv = 1.0 / ((var + eps as f64).sqrt() as f32);
    let mean = mean as f32;
    for (i, ((o, v), w)) in out.iter_mut().zip(x).zip(weight).enumerate() {
        *o = (v - mean) * inv * w + bias.map_or(0.0, |b| b[i]);
    }
}

/// RMS normalisation without a learned weight.
pub fn rmsnorm_plain(out: &mut [f32], x: &[f32], eps: f32) {
    let ss = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / ((ss + eps as f64).sqrt() as f32);
    for (o, v) in out.iter_mut().zip(x) {
        *o = v * inv;
    }
}

/// In-place softmax with the usual max subtraction.
pub fn softmax(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    if !m.is_finite() {
        let n = x.len() as f32;
        x.iter_mut().for_each(|v| *v = 1.0 / n);
        return;
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    x.iter_mut().for_each(|v| *v *= inv);
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// The tanh approximation of GELU (`gelu_pytorch_tanh`).
pub fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

/// Exact GELU, `x · Φ(x)`.
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// Per-pair rotation frequencies `theta^(-2i/head_dim)`.
pub fn rope_freqs(head_dim: usize, theta: f32) -> Vec<f32> {
    (0..head_dim / 2)
        .map(|i| theta.powf(-2.0 * i as f32 / head_dim as f32))
        .collect()
}

/// Rotates every head of `x` (`heads × head_dim`) to position `pos`.
pub fn rope(
    x: &mut [f32],
    heads: usize,
    head_dim: usize,
    pos: usize,
    freqs: &[f32],
    interleaved: bool,
) {
    // `freqs.len()` pairs are rotated; when it is less than `head_dim / 2` only the first
    // `2 * freqs.len()` dimensions of each head rotate (partial rotary embeddings)
    let half = if interleaved {
        head_dim / 2
    } else {
        freqs.len().min(head_dim / 2)
    };
    for h in 0..heads {
        let v = &mut x[h * head_dim..(h + 1) * head_dim];
        for (i, f) in freqs.iter().enumerate().take(head_dim / 2) {
            let (s, c) = (pos as f32 * f).sin_cos();
            let (a, b) = if interleaved {
                (2 * i, 2 * i + 1)
            } else {
                (i, i + half)
            };
            let (x0, x1) = (v[a], v[b]);
            v[a] = x0 * c - x1 * s;
            v[b] = x0 * s + x1 * c;
        }
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    ws_quant::simd::dot(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layernorm_centres_scales_and_adds_the_bias() {
        let x = [1.0f32, 2.0, 3.0, 6.0];
        let mut out = [0.0; 4];
        layernorm(&mut out, &x, &[1.0; 4], None, 0.0);
        assert!(out.iter().sum::<f32>().abs() < 1e-5, "zero mean");
        let var = out.iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!((var - 1.0).abs() < 1e-5, "unit variance");
        let mut shifted = [0.0; 4];
        layernorm(
            &mut shifted,
            &x,
            &[2.0; 4],
            Some(&[1.0, 0.0, 0.0, -1.0]),
            0.0,
        );
        assert!(
            (shifted[0] - (2.0 * out[0] + 1.0)).abs() < 1e-5
                && (shifted[3] - (2.0 * out[3] - 1.0)).abs() < 1e-5
        );
    }

    #[test]
    fn rmsnorm_matches_a_hand_computed_case() {
        let mut out = [0.0; 2];
        rmsnorm(&mut out, &[3.0, 4.0], &[1.0, 2.0], 0.0);
        let rms = (12.5f32).sqrt();
        assert!((out[0] - 3.0 / rms).abs() < 1e-6 && (out[1] - 8.0 / rms).abs() < 1e-6);
    }

    #[test]
    fn softmax_is_a_stable_distribution() {
        let mut x = [1000.0, 1001.0, 999.0];
        softmax(&mut x);
        assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6 && x[1] > x[0] && x[0] > x[2]);
        let mut all_inf = [f32::NEG_INFINITY; 4];
        softmax(&mut all_inf);
        assert!(
            all_inf.iter().all(|v| (*v - 0.25).abs() < 1e-6),
            "degenerate input becomes uniform, not NaN"
        );
    }

    #[test]
    fn rope_preserves_norm_and_depends_only_on_relative_position() {
        let hd = 8;
        let f = rope_freqs(hd, 10_000.0);
        for interleaved in [false, true] {
            let q: Vec<f32> = (0..hd).map(|i| (i as f32 * 0.37).sin() + 0.5).collect();
            let k: Vec<f32> = (0..hd).map(|i| (i as f32 * 0.91).cos() - 0.2).collect();
            let rot = |v: &[f32], pos| {
                let mut o = v.to_vec();
                rope(&mut o, 1, hd, pos, &f, interleaved);
                o
            };
            let n0: f32 = q.iter().map(|x| x * x).sum();
            let n1: f32 = rot(&q, 57).iter().map(|x| x * x).sum();
            assert!((n0 - n1).abs() < 1e-4, "rotation preserves length");
            let a = dot(&rot(&q, 10), &rot(&k, 4));
            let b = dot(&rot(&q, 110), &rot(&k, 104));
            assert!(
                (a - b).abs() < 1e-3,
                "score depends on the offset (6) only: {a} vs {b}"
            );
            assert!(
                (rot(&q, 0).iter().zip(&q).all(|(x, y)| (x - y).abs() < 1e-6)),
                "position 0 is the identity"
            );
        }
    }

    #[test]
    fn gelu_tanh_known_values() {
        assert!(gelu_tanh(0.0).abs() < 1e-9);
        assert!(
            (gelu_tanh(1.0) - 0.841_192).abs() < 1e-4,
            "{}",
            gelu_tanh(1.0)
        );
        assert!((gelu_tanh(-1.0) + 0.158_808).abs() < 1e-4);
        assert!((gelu_tanh(6.0) - 6.0).abs() < 1e-3 && gelu_tanh(-6.0).abs() < 1e-3);
    }

    #[test]
    fn partial_rotary_embeddings_leave_the_remaining_dimensions_untouched() {
        let hd = 8;
        let freqs = rope_freqs(4, 10_000.0); // rotate only the first 4 dimensions
        let q: Vec<f32> = (0..hd).map(|i| 1.0 + i as f32).collect();
        let mut r = q.clone();
        rope(&mut r, 1, hd, 9, &freqs, false);
        assert_eq!(
            r[4..],
            q[4..],
            "dimensions past the rotary part are unchanged"
        );
        assert!(
            r[..4]
                .iter()
                .zip(&q[..4])
                .any(|(a, b)| (a - b).abs() > 1e-3)
        );
        let n0: f32 = q[..4].iter().map(|x| x * x).sum();
        let n1: f32 = r[..4].iter().map(|x| x * x).sum();
        assert!((n0 - n1).abs() < 1e-4);
    }

    #[test]
    fn exact_gelu_known_values() {
        assert!(gelu(0.0).abs() < 1e-9);
        assert!((gelu(1.0) - 0.841_344_7).abs() < 1e-6, "{}", gelu(1.0));
        assert!((gelu(-1.0) + 0.158_655_3).abs() < 1e-6);
        assert!((gelu(3.0) - 2.995_949).abs() < 1e-5);
    }

    #[test]
    fn silu_known_values() {
        assert!(
            silu(0.0).abs() < 1e-9 && (silu(10.0) - 10.0).abs() < 1e-3 && silu(-10.0).abs() < 1e-3
        );
    }
}
