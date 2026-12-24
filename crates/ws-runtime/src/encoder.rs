//! Text-embedding encoders: BERT and RoBERTa/XLM-R checkpoints in the Hugging Face layout (all-MiniLM, BGE, E5, GTE, …).
//!
//! These read a whole text at once, attend in both directions and return one vector per token; a pooling rule turns those into
//! one vector per text. Checked against `transformers` on random checkpoints (`scripts/verify_encoder.py`). Not here: encoders
//! with other block designs (ModernBERT, Nomic), cross-encoder rerankers, and sparse or multi-vector outputs.

use serde_json::Value;
use ws_provider::{ReadOptions, WeightProvider};

use crate::loader::{LoadOptions, Scheme, bad, matrix, read, vector};
use crate::matrix::Matrix;
use crate::ops::{dot, gelu, gelu_tanh, layernorm, silu, softmax};
use crate::{Error, Result};

/// How token vectors become a text's vector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pooling {
    #[default]
    Mean,
    /// The first token's.
    First,
    /// The last token's (decoder models trained for it).
    Last,
}

impl Pooling {
    pub fn parse(s: &str) -> Option<Pooling> {
        Some(match s {
            "mean" => Pooling::Mean,
            "cls" | "first" => Pooling::First,
            "last" => Pooling::Last,
            _ => return None,
        })
    }

    /// One vector from a text's token vectors.
    pub fn apply(self, tokens: &[Vec<f32>]) -> Vec<f32> {
        match self {
            Pooling::First => tokens.first().cloned().unwrap_or_default(),
            Pooling::Last => tokens.last().cloned().unwrap_or_default(),
            Pooling::Mean => {
                let mut out = vec![0f32; tokens.first().map_or(0, Vec::len)];
                for t in tokens {
                    out.iter_mut().zip(t).for_each(|(o, v)| *o += v);
                }
                let k = 1.0 / tokens.len().max(1) as f32;
                out.iter_mut().for_each(|v| *v *= k);
                out
            }
        }
    }
}

/// Keeps the first `dimensions` values, if given, and scales the vector to length one.
pub fn finish(mut v: Vec<f32>, dimensions: Option<usize>, normalise: bool) -> Vec<f32> {
    if let Some(d) = dimensions {
        v.truncate(d);
    }
    let n = ws_quant::vmath::sum_squares(&v).sqrt() as f32;
    if normalise && n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
    v
}

#[derive(Clone, Debug)]
pub struct EncoderConfig {
    pub vocab: usize,
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
    pub ffn: usize,
    pub positions: usize,
    pub token_types: usize,
    pub eps: f32,
    pub activation: fn(f32) -> f32,
    /// The position number of the first token: 0 for BERT, padding index + 1 for RoBERTa.
    pub first_position: usize,
}

impl EncoderConfig {
    pub fn from_hf_json(text: &str) -> Result<EncoderConfig> {
        let v: Value =
            serde_json::from_str(text).map_err(|e| Error::Config(format!("config.json: {e}")))?;
        let kind = v.get("model_type").and_then(Value::as_str).unwrap_or("");
        let roberta = matches!(kind, "roberta" | "xlm-roberta" | "camembert");
        if !(roberta || kind == "bert") {
            return Err(Error::Config(format!(
                "'{kind}' is not an encoder this runtime has (bert, roberta, xlm-roberta, camembert)"
            )));
        }
        let size = |k: &str, default: Option<usize>, max: usize| {
            v.get(k)
                .and_then(Value::as_u64)
                .map(|n| n as usize)
                .or(default)
                .filter(|n| (1..=max).contains(n))
                .ok_or_else(|| {
                    Error::Config(format!("config.json: '{k}' is missing or out of range"))
                })
        };
        let positions = v
            .get("position_embedding_type")
            .and_then(Value::as_str)
            .unwrap_or("absolute");
        if positions != "absolute" {
            return Err(Error::Config(format!(
                "{positions} position embeddings are not supported"
            )));
        }
        let c = EncoderConfig {
            vocab: size("vocab_size", None, 1 << 24)?,
            dim: size("hidden_size", None, 1 << 14)?,
            layers: size("num_hidden_layers", None, 1 << 10)?,
            heads: size("num_attention_heads", None, 1 << 10)?,
            ffn: size("intermediate_size", None, 1 << 17)?,
            positions: size("max_position_embeddings", Some(512), 1 << 20)?,
            token_types: size("type_vocab_size", Some(2), 1 << 10)?,
            eps: v
                .get("layer_norm_eps")
                .and_then(Value::as_f64)
                .unwrap_or(1e-12) as f32,
            activation: match v
                .get("hidden_act")
                .and_then(Value::as_str)
                .unwrap_or("gelu")
            {
                "gelu" => gelu,
                "gelu_new" | "gelu_pytorch_tanh" => gelu_tanh,
                "relu" => |x| x.max(0.0),
                "silu" | "swish" => silu,
                a => return Err(Error::Config(format!("unknown activation '{a}'"))),
            },
            first_position: if roberta {
                v.get("pad_token_id").and_then(Value::as_u64).unwrap_or(1) as usize + 1
            } else {
                0
            },
        };
        if !c.dim.is_multiple_of(c.heads) || c.first_position >= c.positions {
            return Err(Error::Config(
                "config.json: sizes do not fit together".into(),
            ));
        }
        Ok(c)
    }

    /// The longest text, in tokens.
    pub fn max_tokens(&self) -> usize {
        self.positions - self.first_position
    }
}

struct Dense {
    w: Matrix,
    b: Vec<f32>,
}

impl Dense {
    fn apply(&self, xs: &[f32], n: usize, threads: usize) -> Vec<f32> {
        let mut out = vec![0f32; n * self.w.rows()];
        self.w.matmul(xs, n, &mut out, threads);
        for row in out.chunks_exact_mut(self.b.len()) {
            row.iter_mut().zip(&self.b).for_each(|(o, b)| *o += b);
        }
        out
    }
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

struct EncoderLayer {
    q: Dense,
    k: Dense,
    v: Dense,
    out: Dense,
    out_norm: Norm,
    up: Dense,
    down: Dense,
    ffn_norm: Norm,
}

pub struct EncoderModel {
    pub cfg: EncoderConfig,
    words: Matrix,
    positions: Matrix,
    /// The first row of the token-type table, which every single text uses.
    kind: Vec<f32>,
    norm: Norm,
    layers: Vec<EncoderLayer>,
    pub threads: usize,
    /// What the model's own files ask for.
    pub pooling: Pooling,
}

impl EncoderModel {
    pub fn bytes(&self) -> usize {
        self.words.bytes()
            + self.positions.bytes()
            + self
                .layers
                .iter()
                .flat_map(|l| [&l.q, &l.k, &l.v, &l.out, &l.up, &l.down])
                .map(|d| d.w.bytes() + d.b.len() * 4)
                .sum::<usize>()
    }

    /// One vector per token.
    pub fn forward(&self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let (c, n) = (&self.cfg, tokens.len());
        if n == 0 || n > c.max_tokens() {
            return Err(Error::Context(format!(
                "a text needs 1 to {} tokens, not {n}",
                c.max_tokens()
            )));
        }
        let (dim, hd) = (c.dim, c.dim / c.heads);
        let mut x = vec![0f32; n * dim];
        let (mut e, mut p) = (vec![0f32; dim], vec![0f32; dim]);
        for (i, (t, row)) in tokens.iter().zip(x.chunks_exact_mut(dim)).enumerate() {
            if *t as usize >= c.vocab {
                return Err(Error::Context(format!(
                    "token {t} is outside the vocabulary of {}",
                    c.vocab
                )));
            }
            self.words.row(*t as usize, &mut e);
            self.positions.row(c.first_position + i, &mut p);
            for d in 0..dim {
                e[d] += p[d] + self.kind[d];
            }
            layernorm(row, &e, &self.norm.w, Some(&self.norm.b), c.eps);
        }
        // x ← norm(x + y), row by row
        let add_norm = |x: &mut [f32], y: &[f32], norm: &Norm| {
            let mut sum = vec![0f32; dim];
            for (row, add) in x.chunks_exact_mut(dim).zip(y.chunks_exact(dim)) {
                for d in 0..dim {
                    sum[d] = row[d] + add[d];
                }
                layernorm(row, &sum, &norm.w, Some(&norm.b), c.eps);
            }
        };
        let scale = 1.0 / (hd as f32).sqrt();
        for l in &self.layers {
            let (q, k, v) = (
                l.q.apply(&x, n, self.threads),
                l.k.apply(&x, n, self.threads),
                l.v.apply(&x, n, self.threads),
            );
            let mut att = vec![0f32; n * dim];
            let head = |(i, out): (usize, &mut [f32])| {
                let (t, h) = (i / c.heads, i % c.heads);
                let qh = &q[t * dim + h * hd..][..hd];
                let mut s: Vec<f32> = (0..n)
                    .map(|j| dot(qh, &k[j * dim + h * hd..][..hd]) * scale)
                    .collect();
                softmax(&mut s);
                ws_quant::vmath::add_weighted(out, &s, &v[h * hd..], dim);
            };
            if self.threads > 1 && n * n * dim >= 1 << 17 {
                crate::matrix::pool(self.threads).install(|| {
                    use rayon::prelude::*;
                    att.par_chunks_mut(hd).enumerate().for_each(head);
                });
            } else {
                att.chunks_exact_mut(hd).enumerate().for_each(head);
            }
            add_norm(&mut x, &l.out.apply(&att, n, self.threads), &l.out_norm);
            let mut h = l.up.apply(&x, n, self.threads);
            let act = c.activation;
            crate::matrix::par_elementwise1(self.threads, &mut h, |s| {
                s.iter_mut().for_each(|v| *v = act(*v))
            });
            add_norm(&mut x, &l.down.apply(&h, n, self.threads), &l.ffn_norm);
        }
        Ok(x.chunks_exact(dim).map(<[f32]>::to_vec).collect())
    }
}

/// The prefix this checkpoint puts before `embeddings.` and `encoder.`, if it is an encoder checkpoint.
fn prefix(p: &WeightProvider) -> Option<&'static str> {
    ["", "bert.", "roberta."].into_iter().find(|x| {
        p.manifest()
            .tensor(&format!("{x}encoder.layer.0.attention.self.query.weight"))
            .is_some()
    })
}

pub fn is_encoder(p: &WeightProvider) -> bool {
    prefix(p).is_some()
}

/// A small text file of the model: one of its files, or one that `quantize` put into the artifact.
pub async fn side_file(p: &WeightProvider, path: &str) -> Option<String> {
    let files = &p.manifest().files;
    let Some(f) = files.iter().find(|f| f.path == path && f.size < 1 << 28) else {
        let gguf = files.iter().find(|f| f.path.ends_with(".gguf"))?;
        let h = crate::loader::gguf_header(p, gguf).await.ok()?;
        let key = format!("{}{path}", ws_core::format::EMBEDDED_FILE);
        return h.str(&key).map(str::to_string);
    };
    let b = p
        .read_range(&f.path, 0, f.size, ReadOptions::default())
        .await
        .ok()?;
    String::from_utf8(b.to_bytes().to_vec()).ok()
}

pub async fn load_encoder(p: &WeightProvider, opts: &LoadOptions) -> Result<EncoderModel> {
    let pre = prefix(p).ok_or_else(|| Error::Config("not a BERT-style checkpoint".into()))?;
    let text = side_file(p, "config.json")
        .await
        .ok_or_else(|| Error::Config("the model has no config.json".into()))?;
    let cfg = EncoderConfig::from_hf_json(&text)?;
    let mat = |name: String, rows: usize, cols: usize, layer: bool| async move {
        let (e, b) = read(p, &name).await?;
        let q = if layer { opts.quantize } else { None };
        let mut m = matrix(&name, &e, &b, Scheme::Hf, q, layer)?;
        if (m.rows(), m.cols()) != (rows, cols) {
            return Err(bad(
                &name,
                format!("is {}×{}, expected {rows}×{cols}", m.rows(), m.cols()),
            ));
        }
        if layer && opts.prepack {
            m.prepack();
        }
        Ok::<Matrix, Error>(m)
    };
    let vec_of = |name: String, len: usize| async move {
        let (e, b) = read(p, &name).await?;
        vector(&name, &e, &b, len)
    };
    let dense = |name: String, rows: usize, cols: usize| async move {
        Ok::<Dense, Error>(Dense {
            w: mat(format!("{name}.weight"), rows, cols, true).await?,
            b: vec_of(format!("{name}.bias"), rows).await?,
        })
    };
    let dim = cfg.dim;
    let norm = |name: String| async move {
        // very old checkpoints call the two parts gamma and beta
        let old = p.manifest().tensor(&format!("{name}.weight")).is_none();
        let (w, b) = if old {
            ("gamma", "beta")
        } else {
            ("weight", "bias")
        };
        Ok::<Norm, Error>(Norm {
            w: vec_of(format!("{name}.{w}"), dim).await?,
            b: vec_of(format!("{name}.{b}"), dim).await?,
        })
    };
    let em = |s: &str| format!("{pre}embeddings.{s}");
    let mut kind = vec![0f32; dim];
    mat(
        em("token_type_embeddings.weight"),
        cfg.token_types,
        dim,
        false,
    )
    .await?
    .row(0, &mut kind);
    let mut layers = Vec::with_capacity(cfg.layers);
    for i in 0..cfg.layers {
        let n = |s: &str| format!("{pre}encoder.layer.{i}.{s}");
        layers.push(EncoderLayer {
            q: dense(n("attention.self.query"), dim, dim).await?,
            k: dense(n("attention.self.key"), dim, dim).await?,
            v: dense(n("attention.self.value"), dim, dim).await?,
            out: dense(n("attention.output.dense"), dim, dim).await?,
            out_norm: norm(n("attention.output.LayerNorm")).await?,
            up: dense(n("intermediate.dense"), cfg.ffn, dim).await?,
            down: dense(n("output.dense"), dim, cfg.ffn).await?,
            ffn_norm: norm(n("output.LayerNorm")).await?,
        });
    }
    // sentence-transformers keeps its pooling choice in a file of its own
    let pooling = side_file(p, "1_Pooling/config.json")
        .await
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .map_or(Pooling::Mean, |v| {
            let on = |k: &str| v.get(k).and_then(Value::as_bool) == Some(true);
            if on("pooling_mode_cls_token") {
                Pooling::First
            } else if on("pooling_mode_lasttoken") {
                Pooling::Last
            } else {
                Pooling::Mean
            }
        });
    Ok(EncoderModel {
        words: mat(em("word_embeddings.weight"), cfg.vocab, dim, false).await?,
        positions: mat(em("position_embeddings.weight"), cfg.positions, dim, false).await?,
        kind,
        norm: norm(em("LayerNorm")).await?,
        layers,
        threads: opts.threads,
        pooling,
        cfg,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooling_and_finishing() {
        let t = vec![vec![1.0, 2.0], vec![3.0, 6.0]];
        assert_eq!(Pooling::Mean.apply(&t), [2.0, 4.0]);
        assert_eq!(Pooling::First.apply(&t), [1.0, 2.0]);
        assert_eq!(Pooling::Last.apply(&t), [3.0, 6.0]);
        assert_eq!(finish(vec![3.0, 4.0, 9.0], Some(2), true), [0.6, 0.8]);
        assert_eq!(finish(vec![0.0; 2], None, true), [0.0; 2]);
    }

    #[test]
    fn hostile_configs_are_errors() {
        let ok = r#"{"model_type":"bert","vocab_size":10,"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":16}"#;
        assert_eq!(EncoderConfig::from_hf_json(ok).unwrap().max_tokens(), 512);
        for (a, b) in [
            ("\"bert\"", "\"gpt2\""),
            (":8", ":0"),
            (":8", ":99999999999"),
            ("heads\":2", "heads\":3"),
            ("\"vocab_size\":10", "\"x\":1"),
        ] {
            assert!(
                EncoderConfig::from_hf_json(&ok.replacen(a, b, 1)).is_err(),
                "{a}→{b}"
            );
        }
    }
}
