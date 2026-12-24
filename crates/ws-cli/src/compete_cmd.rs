//! `compete`: prebuilt variants of one model measured against their full-precision reference on this machine.
//!
//! Two files that both say "Q4" can differ in quality and speed (Review §9.5), so nothing here goes by the label:
//! each contender's next-token distributions are compared with the reference's on the same tokens, its decoding is
//! timed, and the fastest one inside the stated limits wins.

use std::path::PathBuf;
use std::time::Instant;

use serde::Serialize;
use ws_core::{Error, Result};
use ws_provider::{ProviderConfig, WeightProvider};
use ws_quant::tournament::{Constraints, Rated, pareto_front, select};
use ws_runtime::kv::KvFormat;
use ws_store::ObjectStore;

use crate::run_cmd::{self, LoadArgs};

pub struct CompeteArgs {
    pub reference: String,
    pub contenders: Vec<String>,
    pub text: Option<PathBuf>,
    pub tokens: Vec<u32>,
    pub max_tokens: usize,
    pub limits: Constraints,
    pub heads: Option<usize>,
    pub config: Option<PathBuf>,
    pub tokenizer: Option<PathBuf>,
    pub threads: Option<usize>,
    pub ctx: Option<usize>,
    pub json: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct Entry {
    pub name: String,
    pub bytes: u64,
    /// Mean KL divergence of the next-token distribution from the reference's, in nats.
    pub kl: f64,
    /// How often the most likely token is the reference's.
    pub top1_agreement: f64,
    pub perplexity: f64,
    pub decode_tok_s: f64,
}

impl Rated for Entry {
    fn bytes(&self) -> u64 {
        self.bytes
    }
    fn error(&self) -> f64 {
        self.kl
    }
    fn time(&self) -> f64 {
        1.0 / self.decode_tok_s.max(1e-9)
    }
}

fn e(m: impl std::fmt::Display) -> Error {
    Error::Store(m.to_string())
}

fn log_softmax(l: &[f32]) -> Vec<f64> {
    let top = l.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v)) as f64;
    let z = l.iter().map(|v| (*v as f64 - top).exp()).sum::<f64>().ln() + top;
    l.iter().map(|v| *v as f64 - z).collect()
}

fn argmax(l: &[f64]) -> usize {
    (0..l.len())
        .max_by(|a, b| l[*a].total_cmp(&l[*b]).then(b.cmp(a)))
        .unwrap_or(0)
}

const CHUNK: usize = 16;

/// The log-probabilities (for the reference only), KL divergence, top-1 agreement, perplexity and tokens per second.
type Score = (Vec<Vec<f32>>, f64, f64, f64, f64);

/// Score every position of `ids` against the reference's log-probabilities, a chunk at a time. The reference is
/// kept in memory as f32 (`tokens × vocabulary × 4` bytes).
fn rate(
    model: &ws_runtime::Model,
    ids: &[u32],
    want: Option<&[Vec<f32>]>,
) -> ws_runtime::Result<Score> {
    let mut cache = ws_runtime::KvCache::new(&model.cfg, KvFormat::F32);
    let (mut kl, mut same, mut nll) = (0.0, 0usize, 0.0);
    let mut kept = Vec::new();
    let mut at = 0;
    for chunk in ids.chunks(CHUNK) {
        for l in model.forward(chunk, &mut cache, ws_runtime::Want::All)? {
            let p = log_softmax(&l);
            if let Some(next) = ids.get(at + 1) {
                nll -= p[*next as usize];
            }
            match want {
                Some(w) => {
                    let r = &w[at];
                    kl += r
                        .iter()
                        .zip(&p)
                        .map(|(a, b)| (*a as f64).exp() * (*a as f64 - b))
                        .sum::<f64>();
                    let first = r
                        .iter()
                        .enumerate()
                        .fold(0, |m, (i, v)| if *v > r[m] { i } else { m });
                    same += usize::from(first == argmax(&p));
                }
                None => kept.push(p.iter().map(|v| *v as f32).collect()),
            }
            at += 1;
        }
    }
    // decoding speed: one token at a time after the same text, best of three runs of 8
    let mut best = f64::MAX;
    let room = model.cfg.max_seq.saturating_sub(ids.len()).min(24) / 8;
    for _ in 0..room.max(1) {
        if room == 0 {
            cache = ws_runtime::KvCache::new(&model.cfg, KvFormat::F32);
        }
        let t = Instant::now();
        for id in ids.iter().cycle().take(8) {
            model.forward(&[*id], &mut cache, ws_runtime::Want::Last)?;
        }
        best = best.min(t.elapsed().as_secs_f64() / 8.0);
    }
    let n = ids.len() as f64;
    let ppl = (nll / (n - 1.0).max(1.0)).exp();
    Ok((kept, (kl / n).max(0.0), same as f64 / n, ppl, 1.0 / best))
}

pub async fn run(store: &ObjectStore, a: CompeteArgs) -> Result<()> {
    let open = |spec: &str| -> Result<(WeightProvider, Option<String>)> {
        // `ref` or `ref=format`: the latter quantizes the stored weights while loading
        let (r, f) = match spec.rsplit_once('=') {
            Some((r, f)) => (r, Some(f.to_string())),
            None => (spec, None),
        };
        let root = store.resolve(r)?;
        Ok((
            WeightProvider::open_local(store, &root, ProviderConfig::default())?,
            f,
        ))
    };
    let args = |quantize: Option<String>| LoadArgs {
        heads: a.heads,
        quantize,
        tokenizer: a.tokenizer.clone(),
        config: a.config.clone(),
        threads: a.threads,
        stream_budget: None,
        prefetch: 0,
        adapter: None,
        ctx: a.ctx,
        expert_budget: None,
    };
    run_cmd::set_quiet();
    // the kernels `run`, `chat` and `serve` would use
    ws_quant::int8::set_enabled(true);
    let mut want: Option<Vec<Vec<f32>>> = None;
    let mut ids: Vec<u32> = a.tokens.clone();
    let mut entries: Vec<Entry> = Vec::new();
    for (i, spec) in std::iter::once(&a.reference)
        .chain(&a.contenders)
        .enumerate()
    {
        let (p, quantize) = open(spec)?;
        let l = run_cmd::load(&p, &args(quantize))
            .await
            .map_err(|x| e(format!("{spec}: {x}")))?;
        if i == 0 {
            if let Some(f) = &a.text {
                let tok = l
                    .tokenizer
                    .as_ref()
                    .ok_or_else(|| e("--text needs a tokenizer; give --tokens or --tokenizer"))?;
                ids = tok.encode_prompt(&std::fs::read_to_string(f)?);
            }
            ids.truncate(a.max_tokens.min(l.cfg.max_seq.saturating_sub(8)));
            if ids.len() < 2 || ids.iter().any(|t| *t as usize >= l.cfg.vocab) {
                return Err(e(format!(
                    "at least two token ids below {} are needed",
                    l.cfg.vocab
                )));
            }
            eprintln!("scoring on {} tokens", ids.len());
        }
        let bytes = l.model.bytes() as u64;
        let (model, toks, w) = (l.model.clone(), ids.clone(), want.take());
        let (kept, kl, same, perplexity, tok_s, w) = tokio::task::spawn_blocking(move || {
            rate(&model, &toks, w.as_deref()).map(|(k, a, b, c, d)| (k, a, b, c, d, w))
        })
        .await
        .map_err(e)?
        .map_err(|x| e(format!("{spec}: {x}")))?;
        want = Some(w.unwrap_or(kept));
        entries.push(Entry {
            name: spec.clone(),
            bytes,
            kl,
            top1_agreement: if i == 0 { 1.0 } else { same },
            perplexity,
            decode_tok_s: tok_s,
        });
    }
    let field = &entries[1..];
    let front: Vec<&str> = pareto_front(field)
        .iter()
        .map(|x| x.name.as_str())
        .collect();
    let winner = select(field, &a.limits).map(|x| x.name.clone());
    if a.json {
        let v = serde_json::json!({
            "tokens": ids.len(), "reference": entries[0], "contenders": field,
            "pareto_front": front, "winner": winner,
        });
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(());
    }
    println!(
        "{:<32} {:>10} {:>9} {:>7} {:>11} {:>9}",
        "contender", "weights", "KL", "top-1", "perplexity", "tok/s"
    );
    for x in &entries {
        println!(
            "{:<32} {:>10} {:>9.5} {:>6.1}% {:>11.3} {:>9.2}{}",
            x.name,
            crate::human(x.bytes),
            x.kl,
            100.0 * x.top1_agreement,
            x.perplexity,
            x.decode_tok_s,
            if x.name == entries[0].name {
                "  reference"
            } else if front.contains(&x.name.as_str()) {
                ""
            } else {
                "  beaten on every count"
            }
        );
    }
    match winner {
        Some(w) => println!("winner      {w}: the fastest within the limits"),
        None => println!("winner      none of them meets the limits"),
    }
    Ok(())
}
