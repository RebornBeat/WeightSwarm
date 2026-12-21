use crate::kv::KvCache;
use crate::matrix::Matrix;
use crate::ops::{dot, rmsnorm, rope, rope_freqs, silu, softmax};
use crate::{Config, Error, Result};

pub struct Layer {
    pub attn_norm: Vec<f32>,
    pub wq: Matrix,
    pub wk: Matrix,
    pub wv: Matrix,
    pub wo: Matrix,
    pub ffn_norm: Vec<f32>,
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}

pub struct Model {
    pub cfg: Config,
    pub embed: Matrix,
    pub layers: Vec<Layer>,
    pub final_norm: Vec<f32>,
    /// `None` when the embedding matrix is tied to the output.
    pub output: Option<Matrix>,
    pub threads: usize,
    freqs: Vec<f32>,
}

/// Which positions' logits to compute (the output projection is the
/// largest single matvec, so skipping it for prompt tokens matters).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    None,
    Last,
    All,
}

impl Model {
    pub fn new(cfg: Config, embed: Matrix, layers: Vec<Layer>, final_norm: Vec<f32>, output: Option<Matrix>, threads: usize) -> Result<Model> {
        cfg.validate()?;
        let shape = |m: &Matrix, r: usize, c: usize, n: &str| if m.rows() == r && m.cols() == c { Ok(()) } else { Err(Error::Config(format!("{n} is {}×{}, expected {r}×{c}", m.rows(), m.cols()))) };
        shape(&embed, cfg.vocab, cfg.dim, "embedding")?;
        if layers.len() != cfg.layers {
            return Err(Error::Config(format!("{} layers supplied, config says {}", layers.len(), cfg.layers)));
        }
        for (i, l) in layers.iter().enumerate() {
            shape(&l.wq, cfg.q_dim(), cfg.dim, &format!("layer {i} wq"))?;
            shape(&l.wk, cfg.kv_dim(), cfg.dim, &format!("layer {i} wk"))?;
            shape(&l.wv, cfg.kv_dim(), cfg.dim, &format!("layer {i} wv"))?;
            shape(&l.wo, cfg.dim, cfg.q_dim(), &format!("layer {i} wo"))?;
            shape(&l.gate, cfg.ffn, cfg.dim, &format!("layer {i} gate"))?;
            shape(&l.up, cfg.ffn, cfg.dim, &format!("layer {i} up"))?;
            shape(&l.down, cfg.dim, cfg.ffn, &format!("layer {i} down"))?;
            if l.attn_norm.len() != cfg.dim || l.ffn_norm.len() != cfg.dim {
                return Err(Error::Config(format!("layer {i} norm weights have the wrong length")));
            }
        }
        if final_norm.len() != cfg.dim {
            return Err(Error::Config("final norm has the wrong length".into()));
        }
        match (&output, cfg.tie_embeddings) {
            (Some(o), _) => shape(o, cfg.vocab, cfg.dim, "output")?,
            (None, true) => {}
            (None, false) => return Err(Error::Config("no output matrix and embeddings are not tied".into())),
        }
        let freqs = rope_freqs(cfg.head_dim, cfg.rope_theta);
        Ok(Model { cfg, embed, layers, final_norm, output, threads: threads.max(1), freqs })
    }

    /// Resident weight bytes.
    pub fn bytes(&self) -> usize {
        let l: usize = self.layers.iter().map(|l| [&l.wq, &l.wk, &l.wv, &l.wo, &l.gate, &l.up, &l.down].iter().map(|m| m.bytes()).sum::<usize>()).sum();
        l + self.embed.bytes() + self.output.as_ref().map_or(0, |m| m.bytes())
    }

    /// Runs one token through every layer at position `cache.len()`,
    /// leaving the final hidden state in `x`.
    fn step(&self, token: u32, cache: &mut KvCache, s: &mut Scratch) -> Result<()> {
        let c = &self.cfg;
        let pos = cache.len();
        if pos >= c.max_seq.min(cache.capacity()) {
            return Err(Error::Context(format!("context is full ({pos} positions)")));
        }
        if token as usize >= c.vocab {
            return Err(Error::Context(format!("token {token} is outside the vocabulary of {}", c.vocab)));
        }
        self.embed.row(token as usize, &mut s.x);
        let group = c.heads / c.kv_heads;
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        for (li, l) in self.layers.iter().enumerate() {
            // attention
            rmsnorm(&mut s.xb, &s.x, &l.attn_norm, c.norm_eps);
            l.wq.matvec(&s.xb, &mut s.q, self.threads);
            l.wk.matvec(&s.xb, &mut s.k, self.threads);
            l.wv.matvec(&s.xb, &mut s.v, self.threads);
            rope(&mut s.q, c.heads, c.head_dim, pos, &self.freqs, c.rope_interleaved);
            rope(&mut s.k, c.kv_heads, c.head_dim, pos, &self.freqs, c.rope_interleaved);
            cache.push(li, &s.k, &s.v);
            let n = pos + 1;
            for h in 0..c.heads {
                let kvh = h / group;
                let q = &s.q[h * c.head_dim..(h + 1) * c.head_dim];
                let scores = &mut s.scores[..n];
                for (t, sc) in scores.iter_mut().enumerate() {
                    *sc = match cache.row_f32(li, true, t, kvh) {
                        Some(k) => dot(q, k),
                        None => {
                            cache.read(li, true, t, kvh, &mut s.row);
                            dot(q, &s.row)
                        }
                    } * scale;
                }
                softmax(scores);
                let out = &mut s.att[h * c.head_dim..(h + 1) * c.head_dim];
                out.fill(0.0);
                for (t, w) in scores.iter().enumerate() {
                    match cache.row_f32(li, false, t, kvh) {
                        Some(v) => out.iter_mut().zip(v).for_each(|(o, x)| *o += w * x),
                        None => {
                            cache.read(li, false, t, kvh, &mut s.row);
                            out.iter_mut().zip(&s.row).for_each(|(o, x)| *o += w * x);
                        }
                    }
                }
            }
            l.wo.matvec(&s.att, &mut s.xb, self.threads);
            s.x.iter_mut().zip(&s.xb).for_each(|(a, b)| *a += b);
            // feed-forward (SwiGLU)
            rmsnorm(&mut s.xb, &s.x, &l.ffn_norm, c.norm_eps);
            l.gate.matvec(&s.xb, &mut s.hb, self.threads);
            l.up.matvec(&s.xb, &mut s.hb2, self.threads);
            s.hb.iter_mut().zip(&s.hb2).for_each(|(g, u)| *g = silu(*g) * u);
            l.down.matvec(&s.hb, &mut s.xb, self.threads);
            s.x.iter_mut().zip(&s.xb).for_each(|(a, b)| *a += b);
        }
        cache.commit();
        Ok(())
    }

    fn logits(&self, s: &mut Scratch) -> Vec<f32> {
        rmsnorm(&mut s.xb, &s.x, &self.final_norm, self.cfg.norm_eps);
        let mut out = vec![0.0; self.cfg.vocab];
        self.output.as_ref().unwrap_or(&self.embed).matvec(&s.xb, &mut out, self.threads);
        out
    }

    /// Feeds `tokens` after whatever the cache holds and returns the logits
    /// requested by `want` (none, the last position, or one per token).
    pub fn forward(&self, tokens: &[u32], cache: &mut KvCache, want: Want) -> Result<Vec<Vec<f32>>> {
        let mut s = Scratch::new(&self.cfg);
        let mut out = Vec::new();
        for (i, t) in tokens.iter().enumerate() {
            self.step(*t, cache, &mut s)?;
            let last = i + 1 == tokens.len();
            if want == Want::All || (want == Want::Last && last) {
                out.push(self.logits(&mut s));
            }
        }
        Ok(out)
    }
}

struct Scratch {
    x: Vec<f32>,
    xb: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    scores: Vec<f32>,
    row: Vec<f32>,
}

impl Scratch {
    fn new(c: &Config) -> Scratch {
        Scratch {
            x: vec![0.0; c.dim],
            xb: vec![0.0; c.dim],
            q: vec![0.0; c.q_dim()],
            k: vec![0.0; c.kv_dim()],
            v: vec![0.0; c.kv_dim()],
            att: vec![0.0; c.q_dim()],
            hb: vec![0.0; c.ffn],
            hb2: vec![0.0; c.ffn],
            scores: vec![0.0; c.max_seq],
            row: vec![0.0; c.head_dim],
        }
    }
}
