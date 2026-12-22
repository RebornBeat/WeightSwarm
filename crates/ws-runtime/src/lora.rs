//! LoRA adapters (PEFT layout). An adapter adds a low-rank update to chosen
//! weight matrices: `W' = W + scale · B·A`. Rather than rewriting `W` (which
//! may be quantized, shared, or streamed), the update is applied alongside it:
//! `y = W·x + scale · B·(A·x)`. That works over any base format, costs
//! `rank · (rows + cols)` extra multiplies per token, and leaves the base
//! weights untouched so the same base serves many adapters.

use crate::{Error, Result};
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct Lora {
    /// `rank × cols`
    pub a: Vec<f32>,
    /// `rows × rank`
    pub b: Vec<f32>,
    pub rank: usize,
    pub rows: usize,
    pub cols: usize,
    pub scale: f32,
}

impl Lora {
    pub fn new(
        a: Vec<f32>,
        b: Vec<f32>,
        rank: usize,
        rows: usize,
        cols: usize,
        scale: f32,
    ) -> Result<Lora> {
        if rank == 0 || a.len() != rank * cols || b.len() != rows * rank {
            return Err(Error::Config(format!(
                "LoRA factors do not fit: A has {} values (want {rank}×{cols}), B has {} (want {rows}×{rank})",
                a.len(),
                b.len()
            )));
        }
        Ok(Lora {
            a,
            b,
            rank,
            rows,
            cols,
            scale,
        })
    }

    pub fn bytes(&self) -> usize {
        (self.a.len() + self.b.len()) * 4
    }

    /// `t = A·x` for one input vector.
    pub fn project(&self, x: &[f32], t: &mut [f32]) {
        for (k, tk) in t.iter_mut().enumerate() {
            *tk = ws_quant::simd::dot(&self.a[k * self.cols..(k + 1) * self.cols], x);
        }
    }

    /// Adds `scale · B[row]·t` to `out[row - first]` for rows `first .. first + out.len()`.
    pub fn add_rows(&self, t: &[f32], first: usize, out: &mut [f32]) {
        for (r, o) in out.iter_mut().enumerate() {
            let brow = &self.b[(first + r) * self.rank..(first + r + 1) * self.rank];
            *o += self.scale * ws_quant::simd::dot(brow, t);
        }
    }

    /// The dense update `scale · B·A` (rows × cols), for checking and merging.
    pub fn dense(&self) -> Vec<f32> {
        let mut m = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            for k in 0..self.rank {
                let w = self.scale * self.b[r * self.rank + k];
                for c in 0..self.cols {
                    m[r * self.cols + c] += w * self.a[k * self.cols + c];
                }
            }
        }
        m
    }
}

/// All the low-rank updates of one adapter, keyed by the base tensor they modify
/// (e.g. `model.layers.3.self_attn.q_proj.weight`).
#[derive(Clone, Debug, Default)]
pub struct Adapter {
    pub updates: HashMap<String, Lora>,
    pub rank: usize,
    pub scale: f32,
    /// Fold each update into its base matrix at load time (no per-token adapter cost; the layer is
    /// re-quantized to the load's `--quantize` format, or held as f32 without one).
    pub merge: bool,
}

impl Adapter {
    pub fn merged(mut self) -> Adapter {
        self.merge = true;
        self
    }

    pub fn bytes(&self) -> usize {
        self.updates.values().map(|l| l.bytes()).sum()
    }
}

/// `rank` and the scaling from a PEFT `adapter_config.json`: `lora_alpha / r`,
/// or `lora_alpha / √r` for rank-stabilised LoRA.
pub fn parse_adapter_config(text: &str) -> Result<(usize, f32)> {
    let v: serde_json::Value = serde_json::from_str(text)
        .map_err(|e| Error::Config(format!("adapter_config.json: {e}")))?;
    let r = v
        .get("r")
        .and_then(|x| x.as_u64())
        .filter(|r| *r > 0)
        .ok_or_else(|| Error::Config("adapter_config.json lacks a positive 'r'".into()))?
        as usize;
    let alpha = v
        .get("lora_alpha")
        .and_then(|x| x.as_f64())
        .unwrap_or(r as f64);
    let scale = if v
        .get("use_rslora")
        .and_then(|x| x.as_bool())
        .unwrap_or(false)
    {
        alpha / (r as f64).sqrt()
    } else {
        alpha / r as f64
    };
    Ok((r, scale as f32))
}

/// Maps a PEFT tensor name to `(base weight name, is_A)`:
/// `base_model.model.<path>.lora_A.weight` → `<path>.weight`.
pub fn peft_target(name: &str) -> Option<(String, bool)> {
    let rest = name.strip_prefix("base_model.model.")?;
    if let Some(path) = rest.strip_suffix(".lora_A.weight") {
        Some((format!("{path}.weight"), true))
    } else {
        rest.strip_suffix(".lora_B.weight")
            .map(|path| (format!("{path}.weight"), false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_scaling_follows_the_peft_conventions() {
        assert_eq!(
            parse_adapter_config(r#"{"r":8,"lora_alpha":16}"#).unwrap(),
            (8, 2.0)
        );
        let (r, s) = parse_adapter_config(r#"{"r":16,"lora_alpha":32,"use_rslora":true}"#).unwrap();
        assert_eq!(r, 16);
        assert!((s - 8.0).abs() < 1e-6, "alpha / sqrt(r)");
        assert_eq!(
            parse_adapter_config(r#"{"r":4}"#).unwrap().1,
            1.0,
            "alpha defaults to r"
        );
        assert!(
            parse_adapter_config(r#"{"lora_alpha":4}"#).is_err()
                && parse_adapter_config(r#"{"r":0}"#).is_err()
                && parse_adapter_config("nope").is_err()
        );
    }

    #[test]
    fn tensor_names_map_to_the_weights_they_modify() {
        assert_eq!(
            peft_target("base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight"),
            Some(("model.layers.3.self_attn.q_proj.weight".into(), true))
        );
        assert_eq!(
            peft_target("base_model.model.model.layers.0.mlp.down_proj.lora_B.weight"),
            Some(("model.layers.0.mlp.down_proj.weight".into(), false))
        );
        assert_eq!(peft_target("model.layers.0.mlp.down_proj.weight"), None);
        assert_eq!(
            peft_target("base_model.model.lm_head.lora_embedding_A"),
            None
        );
    }

    #[test]
    fn shapes_are_validated_and_the_dense_update_is_b_times_a_scaled() {
        assert!(Lora::new(vec![0.0; 5], vec![0.0; 6], 2, 3, 3, 1.0).is_err());
        let l = Lora::new(
            vec![1.0, 2.0, 3.0, 0.0, 1.0, 0.0],
            vec![1.0, 0.0, 0.0, 1.0],
            2,
            2,
            3,
            0.5,
        )
        .unwrap();
        // B = [[1,0],[0,1]] so B·A = A; scaled by 0.5
        assert_eq!(l.dense(), vec![0.5, 1.0, 1.5, 0.0, 0.5, 0.0]);
        let mut t = [0.0; 2];
        l.project(&[1.0, 1.0, 1.0], &mut t);
        assert_eq!(t, [6.0, 1.0]);
        let mut out = [10.0, 20.0];
        l.add_rows(&t, 0, &mut out);
        assert_eq!(out, [13.0, 20.5]);
    }
}
