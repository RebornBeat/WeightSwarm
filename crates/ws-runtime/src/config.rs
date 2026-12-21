use crate::{Error, Result};
use ws_core::manifest::Manifest;

/// Architecture of a Llama-family decoder (RMSNorm, RoPE, GQA, SwiGLU).
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub vocab: usize,
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub norm_eps: f32,
    pub rope_theta: f32,
    pub max_seq: usize,
    /// Rotate adjacent pairs (ggml layout) instead of split halves (Hugging Face layout).
    pub rope_interleaved: bool,
    /// The output projection reuses the embedding matrix.
    pub tie_embeddings: bool,
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        let bad = |m: &str| Err(Error::Config(m.to_string()));
        if self.vocab == 0 || self.dim == 0 || self.layers == 0 || self.heads == 0 || self.kv_heads == 0 || self.ffn == 0 {
            return bad("every dimension must be positive");
        }
        if !self.heads.is_multiple_of(self.kv_heads) {
            return bad("heads must be a multiple of kv_heads");
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return bad("head_dim must be even and positive");
        }
        if !(self.norm_eps > 0.0 && self.rope_theta > 0.0) || self.max_seq == 0 {
            return bad("norm_eps, rope_theta and max_seq must be positive");
        }
        Ok(())
    }

    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Reads a Hugging Face `config.json`.
    pub fn from_hf_json(text: &str) -> Result<Config> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| Error::Config(format!("config.json: {e}")))?;
        let num = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize);
        let need = |k: &str| num(k).ok_or_else(|| Error::Config(format!("config.json lacks '{k}'")));
        let dim = need("hidden_size")?;
        let heads = need("num_attention_heads")?;
        let cfg = Config {
            vocab: need("vocab_size")?,
            dim,
            layers: need("num_hidden_layers")?,
            heads,
            kv_heads: num("num_key_value_heads").unwrap_or(heads),
            head_dim: num("head_dim").unwrap_or(dim / heads.max(1)),
            ffn: need("intermediate_size")?,
            norm_eps: v.get("rms_norm_eps").and_then(|x| x.as_f64()).unwrap_or(1e-5) as f32,
            rope_theta: v.get("rope_theta").and_then(|x| x.as_f64()).unwrap_or(10_000.0) as f32,
            max_seq: num("max_position_embeddings").unwrap_or(4096),
            rope_interleaved: false,
            tie_embeddings: v.get("tie_word_embeddings").and_then(|x| x.as_bool()).unwrap_or(false),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Infers the shape from tensor names and shapes. `heads` cannot be read
    /// from weights, so the caller supplies it (or the manifest's
    /// `num_attention_heads` architecture parameter is used).
    pub fn infer(manifest: &Manifest, heads: Option<usize>) -> Result<Config> {
        let scheme = crate::loader::detect_scheme(manifest).ok_or_else(|| Error::Config("no Llama-style tensor names found".into()))?;
        let names = scheme.names();
        let shape = |n: &str| manifest.tensor(n).map(|t| crate::loader::shape_2d(t, scheme));
        let (vocab, dim) = shape(names.embed).and_then(|s| s.ok()).ok_or_else(|| Error::MissingTensor(names.embed.into()))?;
        let layers = (0..).take_while(|i| manifest.tensor(&names.layer(*i, names.q)).is_some()).count();
        let params = &manifest.architecture.parameters;
        let param = |k: &str| params.get(k).and_then(|s| s.parse::<f64>().ok());
        let heads = heads.or(param("num_attention_heads").map(|x| x as usize)).ok_or_else(|| Error::Config("number of attention heads is required (not derivable from weights)".into()))?;
        if heads == 0 || !dim.is_multiple_of(heads) {
            return Err(Error::Config(format!("dim {dim} is not divisible by {heads} heads")));
        }
        let head_dim = dim / heads;
        let (kv_rows, _) = shape(&names.layer(0, names.k)).and_then(|s| s.ok()).ok_or_else(|| Error::MissingTensor(names.layer(0, names.k)))?;
        let (ffn, _) = shape(&names.layer(0, names.gate)).and_then(|s| s.ok()).ok_or_else(|| Error::MissingTensor(names.layer(0, names.gate)))?;
        let cfg = Config {
            vocab,
            dim,
            layers,
            heads,
            kv_heads: kv_rows / head_dim,
            head_dim,
            ffn,
            norm_eps: param("rms_norm_eps").unwrap_or(1e-5) as f32,
            rope_theta: param("rope_theta").unwrap_or(10_000.0) as f32,
            max_seq: param("max_position_embeddings").map(|x| x as usize).unwrap_or(4096),
            rope_interleaved: scheme == crate::loader::Scheme::Gguf,
            tie_embeddings: manifest.tensor(names.output).is_none(),
        };
        if layers == 0 {
            return Err(Error::Config("no transformer layers found".into()));
        }
        cfg.validate()?;
        Ok(cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hf_config_parses_with_defaults() {
        let c = Config::from_hf_json(r#"{"vocab_size":32000,"hidden_size":4096,"num_hidden_layers":32,"num_attention_heads":32,"intermediate_size":11008,"rms_norm_eps":1e-6,"rope_theta":500000.0}"#).unwrap();
        assert_eq!((c.vocab, c.dim, c.layers, c.heads, c.kv_heads, c.head_dim, c.ffn), (32000, 4096, 32, 32, 32, 128, 11008));
        assert_eq!(c.rope_theta, 500000.0);
        let g = Config::from_hf_json(r#"{"vocab_size":10,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":8,"num_key_value_heads":2,"intermediate_size":128,"tie_word_embeddings":true}"#).unwrap();
        assert_eq!((g.kv_heads, g.q_dim(), g.kv_dim(), g.tie_embeddings), (2, 64, 16, true));
    }

    #[test]
    fn invalid_configs_are_refused() {
        assert!(Config::from_hf_json("{}").is_err());
        assert!(Config::from_hf_json("not json").is_err());
        let bad = r#"{"vocab_size":10,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":8,"num_key_value_heads":3,"intermediate_size":128}"#;
        assert!(Config::from_hf_json(bad).is_err(), "8 heads cannot share 3 kv heads");
    }
}
