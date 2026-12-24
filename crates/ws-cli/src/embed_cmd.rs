//! `embed`: vectors for texts, from an embedding model or from any decoder's hidden states.

use ws_core::{Error, Result};
use ws_provider::WeightProvider;
use ws_runtime::encoder::{Pooling, finish, is_encoder};

use crate::run_cmd::{self, LoadArgs};

pub struct EmbedArgs {
    pub texts: Vec<String>,
    pub pooling: Option<String>,
    pub dimensions: Option<usize>,
    pub similarity: bool,
    pub load: LoadArgs,
}

fn e(m: impl std::fmt::Display) -> Error {
    Error::Store(m.to_string())
}

pub async fn run(p: &WeightProvider, a: EmbedArgs) -> Result<()> {
    run_cmd::set_quiet();
    let pooling = match a.pooling.as_deref() {
        None => None,
        Some(s) => Some(Pooling::parse(s).ok_or_else(|| e("--pooling must be mean, cls or last"))?),
    };
    let vectors: Vec<Vec<f32>> = if is_encoder(p) {
        let (m, t) = run_cmd::load_encoder(p, &a.load).await?;
        a.texts
            .iter()
            .map(|s| {
                let rows = m.forward(&t.encode(s, m.cfg.max_tokens())).map_err(e)?;
                Ok(pooling.unwrap_or(m.pooling).apply(&rows))
            })
            .collect::<Result<_>>()?
    } else {
        let l = run_cmd::load(p, &a.load).await?;
        let t = l
            .tokenizer
            .as_ref()
            .ok_or_else(|| e("no tokenizer found"))?;
        a.texts
            .iter()
            .map(|s| {
                let mut cache = ws_runtime::KvCache::new(&l.cfg, ws_runtime::KvFormat::F32);
                let rows = l
                    .model
                    .forward_hidden(&t.encode_prompt(s), &mut cache)
                    .map_err(e)?;
                Ok(pooling.unwrap_or_default().apply(&rows))
            })
            .collect::<Result<_>>()?
    };
    let vectors: Vec<Vec<f32>> = vectors
        .into_iter()
        .map(|v| finish(v, a.dimensions, true))
        .collect();
    if a.similarity {
        for (x, s) in vectors.iter().zip(&a.texts) {
            let row: Vec<String> = vectors
                .iter()
                .map(|y| format!("{:7.4}", ws_quant::simd::dot(x, y)))
                .collect();
            let short: String = s.chars().take(48).collect();
            println!("{}  {short}", row.join(" "));
        }
    } else {
        for v in &vectors {
            println!("{}", serde_json::to_string(v)?);
        }
    }
    Ok(())
}
