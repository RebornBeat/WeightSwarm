//! Mamba (selective state-space) language models: Hugging Face `model_type: "mamba"` and `"mamba2"`.
//!
//! There is no attention and no KV cache. Each layer keeps a fixed-size state — the last `conv_kernel` inputs of a
//! depthwise causal convolution and a `d_inner × d_state` recurrent state — so memory per sequence is constant in the
//! context length. One token is processed as
//!
//! ```text
//! h        = rmsnorm(x)
//! (u, z)   = in_proj(h)                       two halves of d_inner
//! u        = silu(causal_conv(u) + bias)      uses and then shifts the conv window
//! (dt, B, C) = x_proj(u)                      dt_rank, d_state, d_state
//! dt       = softplus(dt_proj(dt))            per channel
//! H        = exp(dt·A)·H + dt·B·u             A = -exp(A_log), per channel and state
//! y        = H·C + D·u
//! x        = x + out_proj(y · silu(z))
//! ```
//!
//! Prompts are processed token by token through the same recurrence; the result is the Hugging Face reference's
//! sequential scan. Verified against `transformers` on tiny random checkpoints (`scripts/verify_mamba.py`).
//! Mamba-2 (`model_type: "mamba2"`) differs in the mixer: per-head scalar `A`, `dt` and `D`, B and C shared by head
//! groups, one convolution over the concatenated `[x, B, C]`, and a group-wise gated RMS norm before `out_proj`; it is
//! computed with the same per-token recurrence (the chunked SSD scan is an algebraic regrouping of it).
//! Not built here: hybrid models that mix attention or MLP layers with Mamba layers, batching/serving, and the GGUF layout.

use crate::matrix::Matrix;
use crate::ops::{rmsnorm, silu};
use crate::{Error, Result};

#[derive(Clone, Debug)]
pub struct MambaConfig {
    pub vocab: usize,
    pub dim: usize,
    pub state: usize,
    pub layers: usize,
    pub conv_kernel: usize,
    pub inner: usize,
    pub dt_rank: usize,
    pub eps: f32,
    pub conv_bias: bool,
    pub proj_bias: bool,
    pub tie_embeddings: bool,
    /// Present for Mamba-2.
    pub v2: Option<V2>,
}

#[derive(Clone, Copy, Debug)]
pub struct V2 {
    pub heads: usize,
    pub head_dim: usize,
    pub groups: usize,
}

impl MambaConfig {
    /// Channels the convolution runs over: `inner` for Mamba, `inner + 2·groups·state` for Mamba-2.
    pub fn conv_dim(&self) -> usize {
        self.inner + self.v2.map_or(0, |v| 2 * v.groups * self.state)
    }

    /// Parses a Hugging Face `config.json` of `model_type: "mamba"`. Every size is bounded so a hostile file cannot
    /// ask for absurd allocations.
    pub fn from_hf_json(text: &str) -> Result<MambaConfig> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| Error::Config(format!("config.json: {e}")))?;
        let mt = v.get("model_type").and_then(|m| m.as_str());
        if !matches!(mt, Some("mamba" | "mamba2")) {
            return Err(Error::Config(
                "model_type is not 'mamba' or 'mamba2'".into(),
            ));
        }
        if let Some(types) = v.get("layer_types").and_then(|t| t.as_array())
            && types
                .iter()
                .any(|t| t.as_str().is_some_and(|t| t != "mamba" && t != "mamba2"))
        {
            return Err(Error::Config(
                "hybrid models (attention or MLP layers among the Mamba layers) are not supported"
                    .into(),
            ));
        }
        let get = |k: &str, default: Option<u64>| -> Result<usize> {
            let n = match v.get(k).and_then(|x| x.as_u64()) {
                Some(n) => n,
                None => {
                    default.ok_or_else(|| Error::Config(format!("config.json has no '{k}'")))?
                }
            };
            if n == 0 || n > 1 << 24 {
                return Err(Error::Config(format!("'{k}' = {n} is out of range")));
            }
            Ok(n as usize)
        };
        let dim = get("hidden_size", None)?;
        let expand = get("expand", Some(2))?;
        let dt_rank = match v.get("time_step_rank") {
            Some(serde_json::Value::String(s)) if s == "auto" => dim.div_ceil(16),
            Some(x) => match x.as_u64() {
                Some(n) if n > 0 && n <= 1 << 20 => n as usize,
                _ => {
                    return Err(Error::Config(
                        "'time_step_rank' must be a positive integer or \"auto\"".into(),
                    ));
                }
            },
            None => dim.div_ceil(16),
        };
        let v2 = if mt == Some("mamba2") {
            let (heads, head_dim, groups) = (
                get("num_heads", None)?,
                get("head_dim", None)?,
                get("n_groups", Some(1))?,
            );
            if heads.checked_mul(head_dim) != Some(dim * expand)
                && v.get("intermediate_size").is_none()
            {
                return Err(Error::Config(format!(
                    "num_heads {heads} × head_dim {head_dim} must equal expand × hidden_size = {}",
                    dim * expand
                )));
            }
            if heads % groups != 0 {
                return Err(Error::Config(
                    "num_heads must be a multiple of n_groups".into(),
                ));
            }
            Some(V2 {
                heads,
                head_dim,
                groups,
            })
        } else {
            None
        };
        let flag = |k: &str, d: bool| v.get(k).and_then(|x| x.as_bool()).unwrap_or(d);
        let cfg = MambaConfig {
            vocab: get("vocab_size", None)?,
            dim,
            state: get("state_size", Some(16))?,
            layers: get("num_hidden_layers", None)?,
            conv_kernel: get("conv_kernel", Some(4))?,
            inner: v.get("intermediate_size").and_then(|x| x.as_u64()).map_or(
                Ok(dim * expand),
                |n| {
                    if n > 0 && n <= 1 << 26 {
                        Ok(n as usize)
                    } else {
                        Err(Error::Config("'intermediate_size' is out of range".into()))
                    }
                },
            )?,
            dt_rank,
            eps: v
                .get("layer_norm_epsilon")
                .and_then(|x| x.as_f64())
                .unwrap_or(1e-5) as f32,
            conv_bias: flag("use_conv_bias", true),
            proj_bias: flag("use_bias", false),
            tie_embeddings: flag("tie_word_embeddings", true),
            v2,
        };
        if let Some(v2) = cfg.v2
            && (v2.heads * v2.head_dim != cfg.inner || !cfg.inner.is_multiple_of(v2.groups))
        {
            return Err(Error::Config(
                "Mamba-2 needs num_heads × head_dim = the inner size, divisible by n_groups".into(),
            ));
        }
        if cfg.layers > 4096 || cfg.conv_kernel > 64 || cfg.state > 1024 {
            return Err(Error::Config("a Mamba size is out of range".into()));
        }
        Ok(cfg)
    }
}

pub struct MambaLayer {
    pub norm: Vec<f32>,
    pub in_proj: Matrix,
    pub in_bias: Option<Vec<f32>>,
    /// `[inner × conv_kernel]`, channel-major
    pub conv_w: Vec<f32>,
    pub conv_b: Option<Vec<f32>>,
    pub x_proj: Matrix,
    pub dt_proj: Matrix,
    pub dt_bias: Vec<f32>,
    /// `-exp(A_log)`, `[inner × state]`
    pub a: Vec<f32>,
    pub d: Vec<f32>,
    pub out_proj: Matrix,
    pub out_bias: Option<Vec<f32>>,
}

pub struct Mamba2Layer {
    pub norm: Vec<f32>,
    /// `[inner + conv_dim + heads, dim]`: gate, conv input (x, B, C), dt
    pub in_proj: Matrix,
    pub in_bias: Option<Vec<f32>>,
    /// `[conv_dim × conv_kernel]`
    pub conv_w: Vec<f32>,
    pub conv_b: Option<Vec<f32>>,
    pub dt_bias: Vec<f32>,
    /// `-exp(A_log)`, one per head
    pub a: Vec<f32>,
    pub d: Vec<f32>,
    /// gated-norm weight, `[inner]`
    pub gate_norm: Vec<f32>,
    pub out_proj: Matrix,
    pub out_bias: Option<Vec<f32>>,
}

pub struct MambaModel {
    pub cfg: MambaConfig,
    pub embed: Matrix,
    pub layers: Vec<MambaLayer>,
    /// Mamba-2 layers (empty for Mamba)
    pub layers2: Vec<Mamba2Layer>,
    pub norm_f: Vec<f32>,
    pub head: Option<Matrix>,
    pub threads: usize,
}

/// The recurrent state of one sequence. Cloning it is a complete snapshot (and rollback is restoring one).
#[derive(Clone, Debug)]
pub struct MambaState {
    conv: Vec<Vec<f32>>,
    ssm: Vec<Vec<f32>>,
    pub tokens: usize,
}

impl MambaState {
    pub fn bytes(&self) -> usize {
        4 * (self.conv.iter().map(Vec::len).sum::<usize>()
            + self.ssm.iter().map(Vec::len).sum::<usize>())
    }
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

impl MambaModel {
    pub fn new_state(&self) -> MambaState {
        let c = &self.cfg;
        MambaState {
            conv: vec![vec![0.0; c.conv_dim() * c.conv_kernel]; c.layers],
            ssm: vec![vec![0.0; c.inner * c.state]; c.layers],
            tokens: 0,
        }
    }

    pub fn bytes(&self) -> usize {
        self.embed.bytes()
            + self.head.as_ref().map_or(0, Matrix::bytes)
            + self
                .layers
                .iter()
                .map(|l| {
                    l.in_proj.bytes()
                        + l.x_proj.bytes()
                        + l.dt_proj.bytes()
                        + l.out_proj.bytes()
                        + 4 * (l.conv_w.len() + l.a.len())
                })
                .sum::<usize>()
            + self
                .layers2
                .iter()
                .map(|l| l.in_proj.bytes() + l.out_proj.bytes() + 4 * l.conv_w.len())
                .sum::<usize>()
    }

    fn step(&self, token: u32, st: &mut MambaState, want_logits: bool) -> Result<Option<Vec<f32>>> {
        let c = &self.cfg;
        if token as usize >= c.vocab {
            return Err(Error::Config(format!(
                "token {token} is outside the vocabulary of {}",
                c.vocab
            )));
        }
        let (dim, inner, state, k) = (c.dim, c.inner, c.state, c.conv_kernel);
        let mut x = vec![0.0f32; dim];
        self.embed.row(token as usize, &mut x);
        let (mut h, mut xz, mut xdb, mut dt, mut y, mut o) = (
            vec![0.0; dim],
            vec![0.0; 2 * inner],
            vec![0.0; c.dt_rank + 2 * state],
            vec![0.0; inner],
            vec![0.0; inner],
            vec![0.0; dim],
        );
        let mut u = vec![0.0f32; inner];
        if let Some(v2) = c.v2 {
            self.step_v2(&mut x, st, v2);
        }
        for (li, l) in self.layers.iter().enumerate() {
            rmsnorm(&mut h, &x, &l.norm, c.eps);
            l.in_proj.matvec(&h, &mut xz, self.threads);
            if let Some(b) = &l.in_bias {
                xz.iter_mut().zip(b).for_each(|(a, b)| *a += b);
            }
            // causal depthwise convolution over the last `k` inputs, newest last
            let conv = &mut st.conv[li];
            for ch in 0..inner {
                let win = &mut conv[ch * k..(ch + 1) * k];
                win.copy_within(1.., 0);
                win[k - 1] = xz[ch];
                let mut acc = l.conv_b.as_ref().map_or(0.0, |b| b[ch]);
                for (w, cw) in win.iter().zip(&l.conv_w[ch * k..(ch + 1) * k]) {
                    acc += w * cw;
                }
                u[ch] = silu(acc);
            }
            l.x_proj.matvec(&u, &mut xdb, self.threads);
            l.dt_proj.matvec(&xdb[..c.dt_rank], &mut dt, self.threads);
            let (bs, cs) = (
                &xdb[c.dt_rank..c.dt_rank + state],
                &xdb[c.dt_rank + state..],
            );
            let h_state = &mut st.ssm[li];
            for ch in 0..inner {
                let d = softplus(dt[ch] + l.dt_bias[ch]);
                let (row, a) = (
                    &mut h_state[ch * state..(ch + 1) * state],
                    &l.a[ch * state..(ch + 1) * state],
                );
                let mut acc = 0.0f32;
                for s in 0..state {
                    row[s] = (d * a[s]).exp() * row[s] + d * bs[s] * u[ch];
                    acc += row[s] * cs[s];
                }
                y[ch] = (acc + l.d[ch] * u[ch]) * silu(xz[inner + ch]);
            }
            l.out_proj.matvec(&y, &mut o, self.threads);
            for i in 0..dim {
                x[i] += o[i] + l.out_bias.as_ref().map_or(0.0, |b| b[i]);
            }
        }
        st.tokens += 1;
        if !want_logits {
            return Ok(None);
        }
        let mut normed = vec![0.0; dim];
        rmsnorm(&mut normed, &x, &self.norm_f, c.eps);
        let head = self.head.as_ref().unwrap_or(&self.embed);
        let mut logits = vec![0.0; c.vocab];
        head.matvec(&normed, &mut logits, self.threads);
        Ok(Some(logits))
    }

    /// All Mamba-2 layers for one token's residual stream `x`.
    fn step_v2(&self, x: &mut [f32], st: &mut MambaState, v2: V2) {
        let c = &self.cfg;
        let (dim, inner, state, k, conv_dim) =
            (c.dim, c.inner, c.state, c.conv_kernel, c.conv_dim());
        let (heads, hd, groups) = (v2.heads, v2.head_dim, v2.groups);
        let per_group = heads / groups;
        let gsize = inner / groups;
        let (mut h, mut proj, mut o) = (
            vec![0.0; dim],
            vec![0.0; inner + conv_dim + heads],
            vec![0.0; dim],
        );
        let (mut act, mut y) = (vec![0.0f32; conv_dim], vec![0.0f32; inner]);
        for (li, l) in self.layers2.iter().enumerate() {
            rmsnorm(&mut h, x, &l.norm, c.eps);
            l.in_proj.matvec(&h, &mut proj, self.threads);
            if let Some(b) = &l.in_bias {
                proj.iter_mut().zip(b).for_each(|(a, b)| *a += b);
            }
            let (gate, rest) = proj.split_at(inner);
            let (xbc, dt) = rest.split_at(conv_dim);
            let conv = &mut st.conv[li];
            for ch in 0..conv_dim {
                let win = &mut conv[ch * k..(ch + 1) * k];
                win.copy_within(1.., 0);
                win[k - 1] = xbc[ch];
                let mut acc = l.conv_b.as_ref().map_or(0.0, |b| b[ch]);
                for (w, cw) in win.iter().zip(&l.conv_w[ch * k..(ch + 1) * k]) {
                    acc += w * cw;
                }
                act[ch] = silu(acc);
            }
            let (xs, bc) = act.split_at(inner);
            let (bs, cs) = bc.split_at(groups * state);
            let ssm = &mut st.ssm[li];
            for head in 0..heads {
                let d = softplus(dt[head] + l.dt_bias[head]);
                let da = (d * l.a[head]).exp();
                let g = head / per_group;
                let (bg, cg) = (
                    &bs[g * state..(g + 1) * state],
                    &cs[g * state..(g + 1) * state],
                );
                for p in 0..hd {
                    let xv = xs[head * hd + p];
                    let row = &mut ssm[(head * hd + p) * state..(head * hd + p + 1) * state];
                    let mut acc = 0.0f32;
                    for n in 0..state {
                        row[n] = row[n] * da + d * bg[n] * xv;
                        acc += row[n] * cg[n];
                    }
                    y[head * hd + p] = acc + l.d[head] * xv;
                }
            }
            // gated, group-wise RMS norm: silu(gate) multiplies first, then each group of `gsize` is normalised
            for (v, g) in y.iter_mut().zip(gate) {
                *v *= silu(*g);
            }
            for grp in 0..groups {
                let seg = &mut y[grp * gsize..(grp + 1) * gsize];
                let var = seg.iter().map(|v| v * v).sum::<f32>() / gsize as f32;
                let inv = 1.0 / (var + c.eps).sqrt();
                for (i, v) in seg.iter_mut().enumerate() {
                    *v = *v * inv * l.gate_norm[grp * gsize + i];
                }
            }
            l.out_proj.matvec(&y, &mut o, self.threads);
            for i in 0..dim {
                x[i] += o[i] + l.out_bias.as_ref().map_or(0.0, |b| b[i]);
            }
        }
    }

    /// Feeds `tokens` into `state` and returns the logits after the last one.
    pub fn forward(&self, tokens: &[u32], state: &mut MambaState) -> Result<Vec<f32>> {
        let Some((last, rest)) = tokens.split_last() else {
            return Err(Error::Config("no tokens given".into()));
        };
        for t in rest {
            self.step(*t, state, false)?;
        }
        Ok(self
            .step(*last, state, true)?
            .expect("logits were requested"))
    }
}

/// Greedy/sampled generation for a Mamba model. `on_token` returning false stops early.
pub fn generate(
    model: &MambaModel,
    prompt: &[u32],
    max_new: usize,
    stop: &[u32],
    sampler: &mut crate::sampler::Sampler,
    on_token: &mut dyn FnMut(u32) -> bool,
) -> Result<(Vec<u32>, MambaState)> {
    let mut st = model.new_state();
    let mut history = prompt.to_vec();
    let mut logits = model.forward(prompt, &mut st)?;
    let mut out = Vec::new();
    while out.len() < max_new {
        let t = sampler.sample(&logits, &history);
        history.push(t);
        out.push(t);
        if stop.contains(&t) || !on_token(t) {
            break;
        }
        if out.len() < max_new {
            logits = model.forward(&[t], &mut st)?;
        }
    }
    Ok((out, st))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg_json(extra: &str) -> String {
        format!(
            r#"{{"model_type":"mamba","vocab_size":50,"hidden_size":16,"state_size":4,"num_hidden_layers":2,"conv_kernel":4,"expand":2{extra}}}"#
        )
    }

    #[test]
    fn config_parses_with_defaults_and_auto_rank() {
        let c = MambaConfig::from_hf_json(&cfg_json(r#","time_step_rank":"auto""#)).unwrap();
        assert_eq!(
            (c.dim, c.inner, c.dt_rank, c.state, c.conv_kernel),
            (16, 32, 1, 4, 4)
        );
        assert!(c.conv_bias && !c.proj_bias && c.tie_embeddings);
        let c = MambaConfig::from_hf_json(&cfg_json(
            r#","time_step_rank":3,"use_bias":true,"intermediate_size":24"#,
        ))
        .unwrap();
        assert_eq!((c.dt_rank, c.inner, c.proj_bias), (3, 24, true));
    }

    #[test]
    fn hostile_configs_are_errors() {
        for bad in [
            r#"{"model_type":"llama"}"#.to_string(),
            r#"{"model_type":"mamba"}"#.to_string(),
            cfg_json(r#","time_step_rank":-1"#),
            cfg_json(r#","time_step_rank":"big""#),
            cfg_json(r#","state_size":99999999"#),
            cfg_json(r#","conv_kernel":1000"#),
            cfg_json(r#","intermediate_size":0"#),
            "not json".into(),
        ] {
            assert!(MambaConfig::from_hf_json(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn mutated_configs_never_panic() {
        let base = r#"{"model_type":"mamba2","vocab_size":50,"hidden_size":16,"state_size":4,"num_hidden_layers":2,"conv_kernel":4,"expand":2,"num_heads":4,"head_dim":8,"n_groups":2,"time_step_rank":"auto"}"#;
        assert!(MambaConfig::from_hf_json(base).is_ok());
        let mut seed = 77u64;
        for _ in 0..4000 {
            let mut b = base.as_bytes().to_vec();
            for _ in 0..1 + (seed % 4) {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let i = (seed >> 33) as usize % b.len();
                b[i] = (seed >> 20) as u8;
            }
            let _ = MambaConfig::from_hf_json(&String::from_utf8_lossy(&b));
        }
    }

    #[test]
    fn mamba2_shape_rules_are_enforced() {
        let mk = |extra: &str| {
            format!(
                r#"{{"model_type":"mamba2","vocab_size":50,"hidden_size":16,"state_size":4,"num_hidden_layers":2,"expand":2{extra}}}"#
            )
        };
        assert!(
            MambaConfig::from_hf_json(&mk(r#","num_heads":4,"head_dim":8,"n_groups":2"#)).is_ok()
        );
        assert!(MambaConfig::from_hf_json(&mk(r#","num_heads":4,"head_dim":7"#)).is_err());
        assert!(
            MambaConfig::from_hf_json(&mk(r#","num_heads":4,"head_dim":8,"n_groups":3"#)).is_err()
        );
        assert!(
            MambaConfig::from_hf_json(&mk(
                r#","num_heads":4,"head_dim":8,"layer_types":["mamba","attention"]"#
            ))
            .is_err()
        );
    }

    #[test]
    fn softplus_is_stable_and_matches_the_definition() {
        assert!((softplus(0.0) - 2f32.ln()).abs() < 1e-6);
        assert_eq!(softplus(50.0), 50.0);
        assert!(softplus(-50.0) >= 0.0 && softplus(-50.0) < 1e-20);
    }
}

#[cfg(test)]
mod model_tests {
    use super::*;

    fn rnd(n: usize, seed: &mut u64, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * scale
            })
            .collect()
    }

    fn tiny() -> MambaModel {
        let cfg = MambaConfig {
            vocab: 40,
            dim: 16,
            state: 4,
            layers: 2,
            conv_kernel: 4,
            inner: 24,
            dt_rank: 2,
            eps: 1e-5,
            conv_bias: true,
            proj_bias: false,
            tie_embeddings: true,
            v2: None,
        };
        let mut s = 5u64;
        let m = |r: usize, c: usize, s: &mut u64| Matrix::from_f32(r, c, rnd(r * c, s, 0.6));
        let layers = (0..cfg.layers)
            .map(|_| MambaLayer {
                norm: rnd(cfg.dim, &mut s, 0.2).iter().map(|v| 1.0 + v).collect(),
                in_proj: m(2 * cfg.inner, cfg.dim, &mut s),
                in_bias: None,
                conv_w: rnd(cfg.inner * cfg.conv_kernel, &mut s, 0.8),
                conv_b: Some(rnd(cfg.inner, &mut s, 0.2)),
                x_proj: m(cfg.dt_rank + 2 * cfg.state, cfg.inner, &mut s),
                dt_proj: m(cfg.inner, cfg.dt_rank, &mut s),
                dt_bias: rnd(cfg.inner, &mut s, 0.5),
                a: (0..cfg.inner * cfg.state)
                    .map(|i| -((i % cfg.state + 1) as f32))
                    .collect(),
                d: rnd(cfg.inner, &mut s, 1.0),
                out_proj: m(cfg.dim, cfg.inner, &mut s),
                out_bias: None,
            })
            .collect();
        let embed = m(cfg.vocab, cfg.dim, &mut s);
        MambaModel {
            norm_f: vec![1.0; cfg.dim],
            cfg,
            embed,
            layers,
            layers2: Vec::new(),
            head: None,
            threads: 1,
        }
    }

    #[test]
    fn feeding_tokens_in_any_split_gives_the_same_logits_and_state() {
        let model = tiny();
        let toks: Vec<u32> = (0..13).map(|i| (i * 7 + 3) % 40).collect();
        let mut whole = model.new_state();
        let want = model.forward(&toks, &mut whole).unwrap();
        for cut in [1usize, 5, 12] {
            let mut st = model.new_state();
            model.forward(&toks[..cut], &mut st).unwrap();
            let got = model.forward(&toks[cut..], &mut st).unwrap();
            assert_eq!(got, want, "split at {cut}");
            assert_eq!(st.tokens, toks.len());
        }
    }

    #[test]
    fn a_cloned_state_is_a_rollback_point_and_states_do_not_interfere() {
        let model = tiny();
        let mut st = model.new_state();
        model.forward(&[1, 2, 3], &mut st).unwrap();
        let snap = st.clone();
        let a = model.forward(&[9, 8], &mut st).unwrap();
        let mut back = snap.clone();
        assert_eq!(model.forward(&[9, 8], &mut back).unwrap(), a);
        // a different continuation from the same snapshot differs, and leaves the snapshot alone
        let mut other = snap.clone();
        assert_ne!(model.forward(&[4, 4], &mut other).unwrap(), a);
        assert_eq!(snap.tokens, 3);
        assert!(snap.bytes() > 0);
    }

    #[test]
    fn state_size_does_not_grow_with_context() {
        let model = tiny();
        let mut st = model.new_state();
        let before = st.bytes();
        model.forward(&vec![5u32; 300], &mut st).unwrap();
        assert_eq!(st.bytes(), before);
    }

    #[test]
    fn invalid_input_is_an_error() {
        let model = tiny();
        assert!(model.forward(&[], &mut model.new_state()).is_err());
        assert!(model.forward(&[40], &mut model.new_state()).is_err());
    }

    #[test]
    fn generation_is_deterministic_and_stops_on_the_stop_token() {
        let model = tiny();
        let mk = || {
            crate::sampler::Sampler::new(crate::sampler::SamplerConfig {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                repetition_penalty: 1.0,
                seed: 1,
            })
        };
        let (a, _) = generate(&model, &[1, 2], 10, &[], &mut mk(), &mut |_| true).unwrap();
        let (b, _) = generate(&model, &[1, 2], 10, &[], &mut mk(), &mut |_| true).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.len(), 10);
        let (c, _) = generate(&model, &[1, 2], 10, &[a[2]], &mut mk(), &mut |_| true).unwrap();
        assert_eq!(c.len(), a.iter().position(|t| *t == a[2]).unwrap() + 1);
    }
}
