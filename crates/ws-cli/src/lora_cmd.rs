//! `delta lora`: turn a fine-tune into a LoRA adapter (PEFT layout) by factorising `target − base`.
//!
//! A fine-tune that was trained as LoRA and merged is exactly low-rank, so the adapter reproduces it; a full
//! fine-tune usually is not, and then this command says so instead of writing a poor copy. The adapter can be
//! used by `--adapter`, `serve --adapter-as`, and any engine that reads PEFT adapters.

use std::path::Path;

use ws_core::format::{StTensor, safetensors};
use ws_core::{Error, Result};
use ws_provider::{Lane, ReadOptions, WeightProvider};
use ws_quant::lowrank::{LowRank, choose_rank};

pub struct Report {
    /// `(tensor, rank)` of every update written.
    pub updates: Vec<(String, usize)>,
    /// Changed tensors the adapter does not cover, with the reason.
    pub missed: Vec<(String, String)>,
    pub unchanged: usize,
    pub bytes: u64,
}

async fn floats(p: &WeightProvider, name: &str) -> Result<Vec<f32>> {
    let dtype = p.tensor_info(name)?.dtype.clone();
    let v = p
        .read_tensor(name, ReadOptions::lane(Lane::Background))
        .await?;
    ws_quant::convert::decode_float(&dtype, &v.data.to_bytes())
        .ok_or_else(|| Error::Store(format!("'{name}': cannot read dtype {dtype} as numbers")))
}

pub async fn extract(
    base: &WeightProvider,
    target: &WeightProvider,
    out: &Path,
    max_rank: usize,
    tolerance: f64,
    partial: bool,
) -> Result<Report> {
    let mut updates: Vec<(String, LowRank)> = Vec::new();
    let mut missed = Vec::new();
    let mut unchanged = 0;
    for t in &target.manifest().tensors {
        let Ok(b) = base.tensor_info(&t.name) else {
            missed.push((t.name.clone(), "not in the base".into()));
            continue;
        };
        if b.shape != t.shape {
            missed.push((t.name.clone(), "a different shape in the base".into()));
            continue;
        }
        let (was, now) = (floats(base, &t.name).await?, floats(target, &t.name).await?);
        let delta: Vec<f32> = now.iter().zip(&was).map(|(n, w)| n - w).collect();
        if delta.iter().all(|d| *d == 0.0) {
            unchanged += 1;
            continue;
        }
        let ([rows, cols], true) = (t.shape.as_slice(), t.name.ends_with(".weight")) else {
            missed.push((t.name.clone(), "changed, but not a weight matrix".into()));
            continue;
        };
        let (rows, cols) = (*rows as usize, *cols as usize);
        // storing the fine-tune in 16 bits rounds every weight, so no low rank reaches a residual below that
        let step = match t.dtype.as_str() {
            "BF16" => 1.0 / 256.0,
            "F16" => 1.0 / 2048.0,
            _ => 0.0f64,
        };
        let energy = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        let floor = step / 3f64.sqrt() * energy(&now) / energy(&delta);
        let found = tokio::task::spawn_blocking(move || {
            choose_rank(&delta, rows, cols, max_rank, tolerance.max(floor * 1.1))
        })
        .await
        .map_err(|e| Error::Store(e.to_string()))?;
        match found {
            Some(f) if floor < 0.9 => updates.push((t.name.clone(), f)),
            Some(_) => missed.push((
                t.name.clone(),
                format!("the change is within the rounding of {}", t.dtype),
            )),
            None => missed.push((
                t.name.clone(),
                format!("no rank up to {max_rank} reproduces the change within {tolerance}"),
            )),
        }
    }
    if updates.is_empty() {
        return Err(Error::Store(format!(
            "nothing in this fine-tune is low-rank ({} changed tensors, {unchanged} unchanged); use `delta create`",
            missed.len()
        )));
    }
    if !missed.is_empty() && !partial {
        let shown: Vec<String> = missed
            .iter()
            .take(5)
            .map(|(n, why)| format!("  {n}: {why}"))
            .collect();
        return Err(Error::Store(format!(
            "an adapter would leave {} changed tensors out:\n{}\nuse `delta create` for an exact copy, or --partial to write the {} low-rank updates anyway",
            missed.len(),
            shown.join("\n"),
            updates.len()
        )));
    }
    // ΔW = U·V, and PEFT computes scale · B·A: B = U, A = V, and alpha = r gives scale 1.
    let top = updates.iter().map(|(_, f)| f.rank).max().unwrap_or(1);
    let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let named: Vec<(String, Vec<u64>, Vec<u8>)> = updates
        .iter()
        .flat_map(|(n, f)| {
            let path = n.strip_suffix(".weight").unwrap_or(n);
            let (r, rows, cols) = (f.rank as u64, f.rows as u64, f.cols as u64);
            [
                (
                    format!("base_model.model.{path}.lora_A.weight"),
                    vec![r, cols],
                    bytes(&f.v),
                ),
                (
                    format!("base_model.model.{path}.lora_B.weight"),
                    vec![rows, r],
                    bytes(&f.u),
                ),
            ]
        })
        .collect();
    let tensors: Vec<StTensor<'_>> = named
        .iter()
        .map(|(name, shape, data)| StTensor {
            name,
            dtype: "F32",
            shape: shape.clone(),
            data: data.clone(),
        })
        .collect();
    let file = safetensors(&tensors, &[("format", "pt")]);
    let mut modules: Vec<&str> = updates
        .iter()
        .filter_map(|(n, _)| n.strip_suffix(".weight")?.rsplit('.').next())
        .collect();
    modules.sort_unstable();
    modules.dedup();
    let odd: serde_json::Map<String, serde_json::Value> = updates
        .iter()
        .filter(|(_, f)| f.rank != top)
        .map(|(n, f)| {
            (
                n.strip_suffix(".weight").unwrap_or(n).to_string(),
                f.rank.into(),
            )
        })
        .collect();
    let config = serde_json::json!({
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "bias": "none", "inference_mode": true,
        "base_model_name_or_path": base.manifest().name, "r": top, "lora_alpha": top,
        "target_modules": modules, "rank_pattern": odd, "alpha_pattern": odd,
    });
    std::fs::create_dir_all(out)?;
    std::fs::write(out.join("adapter_model.safetensors"), &file)?;
    std::fs::write(
        out.join("adapter_config.json"),
        serde_json::to_vec_pretty(&config)?,
    )?;
    Ok(Report {
        updates: updates.into_iter().map(|(n, f)| (n, f.rank)).collect(),
        missed,
        unchanged,
        bytes: file.len() as u64,
    })
}
