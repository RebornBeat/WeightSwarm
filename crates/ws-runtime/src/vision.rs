//! Pictures as input: a vision tower (CLIP or SigLIP) and the projection into the language model's embedding space, as the
//! LLaVA family puts them together (Roadmap "VLM/multimodal").
//!
//! A picture becomes a run of rows that stand where the text has `<image>`. Inside the engine each row has a token number of
//! its own at [`IMAGE_BASE`] or above, so batching, caching and speculation treat pictures like any other text; the numbers
//! are never used twice in a process, so cached context cannot be mistaken for that of another picture.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, Weak};

use serde_json::Value;
use ws_provider::WeightProvider;

use crate::encoder::side_file;
use crate::loader::{LoadOptions, Scheme, bad, matrix, read, vector};
use crate::matrix::Matrix;
use crate::ops::{dot, layernorm, softmax};
use crate::{Error, Model, Result, Tokenizer};

/// Token numbers from here on stand for rows of pictures.
pub const IMAGE_BASE: u32 = 1 << 31;
/// Where a picture goes in a prompt.
pub const PLACEHOLDER: &str = "<image>";
/// Pictures kept after their request, so that the next turn of a conversation need not look at them again.
const RECENT: usize = 16;
const MAX_SIDE: u32 = 16_384;

/// One picture as the language model sees it.
pub struct ImageRows {
    pub first: u32,
    pub count: usize,
    rows: Vec<f32>,
}

impl ImageRows {
    pub fn tokens(&self) -> impl Iterator<Item = u32> + '_ {
        self.first..self.first + self.count as u32
    }
}

/// The pictures a model currently knows.
#[derive(Default)]
pub struct Images(Mutex<(u32, BTreeMap<u32, Weak<ImageRows>>)>);

impl Images {
    /// Gives `rows` token numbers for as long as the result lives.
    pub fn add(&self, rows: Vec<f32>, dim: usize) -> Result<Arc<ImageRows>> {
        let count = rows.len() / dim;
        let mut g = self.0.lock().unwrap_or_else(|p| p.into_inner());
        g.1.retain(|_, r| r.strong_count() > 0);
        let first = IMAGE_BASE + g.0;
        // two billion rows: millions of pictures in one run of the program
        g.0 = u32::try_from(count)
            .ok()
            .and_then(|n| g.0.checked_add(n))
            .filter(|n| *n < IMAGE_BASE)
            .ok_or_else(|| Error::Context("no numbers left for pictures; restart".into()))?;
        let r = Arc::new(ImageRows { first, count, rows });
        g.1.insert(first, Arc::downgrade(&r));
        Ok(r)
    }

    /// Copies the row a token number stands for. False for numbers that stand for nothing (any more).
    pub(crate) fn row(&self, token: u32, out: &mut [f32]) -> bool {
        let g = self.0.lock().unwrap_or_else(|p| p.into_inner());
        let Some(r) =
            g.1.range(..=token)
                .next_back()
                .and_then(|(_, r)| r.upgrade())
        else {
            return false;
        };
        let i = (token - r.first) as usize * out.len();
        match r.rows.get(i..i + out.len()) {
            Some(row) => {
                out.copy_from_slice(row);
                true
            }
            None => false,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Clip,
    Siglip,
}

/// How a file is turned into the numbers the tower was trained on.
#[derive(Clone, Debug, PartialEq)]
struct Prepare {
    /// Scale the shorter side to this, then cut out the middle; or scale both sides (`None`).
    shortest: Option<u32>,
    height: u32,
    width: u32,
    cubic: bool,
    mean: [f32; 3],
    std: [f32; 3],
}

#[derive(Clone, Debug)]
pub struct VisionConfig {
    kind: Kind,
    dim: usize,
    heads: usize,
    ffn: usize,
    layers: usize,
    image: usize,
    patch: usize,
    eps: f32,
    act: fn(f32) -> f32,
    /// Layers after which the rows are taken (several are joined side by side).
    take: Vec<usize>,
    /// Leave out the summary row CLIP puts first.
    skip_first: bool,
    projector_act: fn(f32) -> f32,
    projector_bias: bool,
    /// The token that marks a picture in a prompt.
    pub image_token: u32,
    out: usize,
}

fn activation(name: &str) -> Result<fn(f32) -> f32> {
    Ok(match name {
        "gelu" => crate::ops::gelu,
        "gelu_pytorch_tanh" => crate::ops::gelu_tanh,
        "quick_gelu" => |x| x / (1.0 + (-1.702 * x).exp()),
        "relu" => |x| x.max(0.0),
        other => return Err(Error::Config(format!("vision activation '{other}'"))),
    })
}

impl VisionConfig {
    /// Reads a LLaVA-style `config.json`. `None` when it describes no such model.
    pub fn from_hf_json(text: &str) -> Result<Option<VisionConfig>> {
        let v: Value =
            serde_json::from_str(text).map_err(|e| Error::Config(format!("config.json: {e}")))?;
        if v.get("model_type").and_then(Value::as_str) != Some("llava") {
            return Ok(None);
        }
        let t = v
            .get("vision_config")
            .ok_or_else(|| Error::Config("config.json lacks 'vision_config'".into()))?;
        let kind = match t.get("model_type").and_then(Value::as_str) {
            Some("clip_vision_model" | "clip") => Kind::Clip,
            Some("siglip_vision_model") => Kind::Siglip,
            other => {
                return Err(Error::Config(format!(
                    "vision tower {other:?} is not supported (CLIP and SigLIP are)"
                )));
            }
        };
        // what the reference implementation assumes when a file leaves it out
        let size = |k: &str, default: u64| -> Result<usize> {
            let n = t.get(k).and_then(Value::as_u64).unwrap_or(default);
            if n == 0 || n > 1 << 20 {
                return Err(Error::Config(format!("vision_config: '{k}' = {n}")));
            }
            Ok(n as usize)
        };
        let clip = kind == Kind::Clip;
        let layers = size("num_hidden_layers", 12)?;
        let levels = match v.get("vision_feature_layer") {
            None => vec![-2],
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_i64).collect(),
            Some(x) => vec![x.as_i64().unwrap_or(-2)],
        };
        let take = levels
            .iter()
            .map(|l| {
                // counted from the input of the first layer, or back from the output of the last
                let i = if *l < 0 { layers as i64 + 1 + l } else { *l };
                usize::try_from(i).ok().filter(|i| *i <= layers)
            })
            .collect::<Option<Vec<_>>>()
            .filter(|t| !t.is_empty())
            .ok_or_else(|| Error::Config("'vision_feature_layer' is out of range".into()))?;
        let skip_first = match v
            .get("vision_feature_select_strategy")
            .and_then(Value::as_str)
        {
            None | Some("default") => true,
            Some("full") => false,
            Some(o) => {
                return Err(Error::Config(format!(
                    "vision_feature_select_strategy '{o}'"
                )));
            }
        };
        let name = |x: &Value, k: &str, d: &'static str| {
            activation(x.get(k).and_then(Value::as_str).unwrap_or(d))
        };
        let c = VisionConfig {
            kind,
            dim: size("hidden_size", 768)?,
            heads: size("num_attention_heads", 12)?,
            ffn: size("intermediate_size", 3072)?,
            layers,
            image: size("image_size", 224)?,
            patch: size("patch_size", if clip { 32 } else { 16 })?,
            eps: t
                .get("layer_norm_eps")
                .and_then(Value::as_f64)
                .unwrap_or(if clip { 1e-5 } else { 1e-6 }) as f32,
            act: name(
                t,
                "hidden_act",
                if clip {
                    "quick_gelu"
                } else {
                    "gelu_pytorch_tanh"
                },
            )?,
            take,
            skip_first,
            projector_act: name(&v, "projector_hidden_act", "gelu")?,
            projector_bias: v
                .get("multimodal_projector_bias")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            image_token: v
                .get("image_token_index")
                .or_else(|| v.get("image_token_id"))
                .and_then(Value::as_u64)
                .and_then(|t| u32::try_from(t).ok())
                .unwrap_or(32000),
            out: 0,
        };
        if !c.dim.is_multiple_of(c.heads)
            || c.patch > c.image
            || c.image > 4096
            || c.layers > 512
            || c.image / c.patch > 256
        {
            return Err(Error::Config("vision_config: the sizes do not fit".into()));
        }
        Ok(Some(c))
    }

    fn patches(&self) -> usize {
        (self.image / self.patch).pow(2)
    }

    /// Rows one picture takes in a prompt.
    pub fn rows(&self) -> usize {
        // SigLIP has no summary row, but the default strategy leaves out the first one all the same
        let all = self.patches() + usize::from(self.kind == Kind::Clip);
        all - usize::from(self.skip_first)
    }
}

impl Prepare {
    /// From `preprocessor_config.json` (or the part of `processor_config.json` about pictures).
    fn parse(text: Option<&str>, c: &VisionConfig) -> Result<Prepare> {
        let v: Value = match text {
            Some(t) => serde_json::from_str(t)
                .map_err(|e| Error::Config(format!("preprocessor_config.json: {e}")))?,
            None => Value::Null,
        };
        let v = v.get("image_processor").unwrap_or(&v);
        let three = |k: &str, d: [f32; 3]| -> [f32; 3] {
            let a = v.get(k).and_then(Value::as_array);
            let a: Option<Vec<f32>> =
                a.and_then(|a| a.iter().map(|x| x.as_f64().map(|x| x as f32)).collect());
            a.and_then(|a| a.try_into().ok()).unwrap_or(d)
        };
        let clip = c.kind == Kind::Clip;
        let side = |x: Option<&Value>, k: &str| -> Option<u32> {
            let x = x?;
            // older files give one number for a square
            x.get(k)
                .or(Some(x))
                .and_then(Value::as_u64)
                .map(|n| n as u32)
        };
        let (size, crop) = (v.get("size"), v.get("crop_size"));
        let square = c.image as u32;
        let cuts = v
            .get("do_center_crop")
            .and_then(Value::as_bool)
            .unwrap_or(clip);
        let shortest = side(size, "shortest_edge").filter(|_| {
            size.is_some_and(|s| s.get("shortest_edge").is_some() || (s.is_number() && cuts))
        });
        let shortest = shortest.or((size.is_none() && cuts).then_some(square));
        let target = if cuts { crop } else { size };
        let p = Prepare {
            shortest,
            height: side(target, "height").unwrap_or(square),
            width: side(target, "width").unwrap_or(square),
            cubic: v.get("resample").and_then(Value::as_u64).unwrap_or(3) == 3,
            mean: three(
                "image_mean",
                if clip {
                    [0.481_454_66, 0.457_827_5, 0.408_210_73]
                } else {
                    [0.5; 3]
                },
            ),
            std: three(
                "image_std",
                if clip {
                    [0.268_629_54, 0.261_302_6, 0.275_777_1]
                } else {
                    [0.5; 3]
                },
            ),
        };
        if (p.height, p.width) != (square, square)
            || p.std.iter().any(|s| *s <= 0.0)
            || p.shortest.is_some_and(|s| s < square || s > 4096)
        {
            return Err(Error::Config(
                "the picture preparation does not fit the vision tower".into(),
            ));
        }
        Ok(p)
    }

    /// The picture as `3 × height × width` normalised values.
    fn run(&self, bytes: &[u8]) -> Result<Vec<f32>> {
        let unreadable = |e: String| Error::Context(format!("the picture cannot be read: {e}"));
        let mut r = image::ImageReader::new(std::io::Cursor::new(bytes))
            .with_guessed_format()
            .map_err(|e| unreadable(e.to_string()))?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(MAX_SIDE);
        limits.max_image_height = Some(MAX_SIDE);
        limits.max_alloc = Some(512 << 20);
        r.limits(limits);
        let img = r.decode().map_err(|e| unreadable(e.to_string()))?.to_rgb8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        if w == 0 || h == 0 {
            return Err(unreadable("it is empty".into()));
        }
        let (nw, nh) = match self.shortest {
            Some(s) => {
                let s = s as usize;
                // the longer side is rounded down, like the reference does
                if w <= h {
                    (s, s * h / w)
                } else {
                    (s * w / h, s)
                }
            }
            None => (self.width as usize, self.height as usize),
        };
        if nw.max(nh) > MAX_SIDE as usize {
            return Err(unreadable("it is far too long for its width".into()));
        }
        let px = resize(img.as_raw(), w, h, nw, nh, self.cubic);
        let (cw, ch) = (self.width as usize, self.height as usize);
        let (left, top) = ((nw - cw) / 2, (nh - ch) / 2);
        let mut out = Vec::with_capacity(3 * cw * ch);
        for c in 0..3 {
            for y in 0..ch {
                for x in 0..cw {
                    let v = px[((top + y) * nw + left + x) * 3 + c];
                    out.push((f32::from(v) / 255.0 - self.mean[c]) / self.std[c]);
                }
            }
        }
        Ok(out)
    }
}

/// Scales RGB pixels the way Pillow does, which models were trained with: a bicubic (or linear) filter as wide as the
/// reduction, with 8-bit values and fixed-point weights in between. Widths come first unless the height shrinks by more
/// than twice as much, as in Pillow 13 (earlier versions always start with the width; a pixel may differ by a level or so).
fn resize(src: &[u8], w: usize, h: usize, nw: usize, nh: usize, cubic: bool) -> Vec<u8> {
    const BITS: u32 = 32 - 8 - 2;
    let filter = |x: f64| -> f64 {
        let x = x.abs();
        if cubic {
            const A: f64 = -0.5;
            if x < 1.0 {
                ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
            } else if x < 2.0 {
                (((x - 5.0) * x + 8.0) * x - 4.0) * A
            } else {
                0.0
            }
        } else {
            (1.0 - x).max(0.0)
        }
    };
    let weights = |from: usize, to: usize| -> Vec<(usize, Vec<i64>)> {
        let scale = from as f64 / to as f64;
        let wide = scale.max(1.0);
        let support = if cubic { 2.0 } else { 1.0 } * wide;
        (0..to)
            .map(|i| {
                let centre = (i as f64 + 0.5) * scale;
                let lo = ((centre - support + 0.5).max(0.0)) as usize;
                let hi = ((centre + support + 0.5) as usize).min(from);
                let k: Vec<f64> = (lo..hi)
                    // in this order, or the last bit of a weight differs now and then
                    .map(|x| filter(((x - lo) as f64 + lo as f64 - centre + 0.5) * (1.0 / wide)))
                    .collect();
                let sum: f64 = k.iter().sum();
                let fixed = |v: f64| (v * (1.0 / sum) * f64::from(1u32 << BITS)).round() as i64;
                (lo, k.into_iter().map(fixed).collect())
            })
            .collect()
    };
    let pass = |src: &[u8], w: usize, h: usize, to: usize| -> Vec<u8> {
        // along rows of `w` pixels, `h` of them; the result has its axes swapped, so two passes restore them
        let table = weights(w, to);
        let mut out = vec![0u8; to * h * 3];
        for y in 0..h {
            for (x, (lo, k)) in table.iter().enumerate() {
                for c in 0..3 {
                    let mut acc = 1i64 << (BITS - 1);
                    for (i, k) in k.iter().enumerate() {
                        acc += k * i64::from(src[(y * w + lo + i) * 3 + c]);
                    }
                    out[(x * h + y) * 3 + c] = (acc >> BITS).clamp(0, 255) as u8;
                }
            }
        }
        out
    };
    let swap = |src: &[u8], w: usize, h: usize| -> Vec<u8> {
        let mut out = vec![0u8; src.len()];
        for y in 0..h {
            for x in 0..w {
                out[(x * h + y) * 3..][..3].copy_from_slice(&src[(y * w + x) * 3..][..3]);
            }
        }
        out
    };
    let first = (h as i64 - nh as i64, (w as i64 - nw as i64) * 2);
    if first.0 > 0 && first.0 > first.1 {
        let down = pass(&swap(src, w, h), h, w, nh);
        // `down` is upright again: `w` wide and `nh` high
        return if nw == w {
            down
        } else {
            swap(&pass(&down, w, nh, nw), nh, nw)
        };
    }
    // a side that keeps its length is not filtered
    let across = if nw == w {
        swap(src, w, h)
    } else {
        pass(src, w, h, nw)
    };
    if nh == h {
        swap(&across, h, nw)
    } else {
        pass(&across, h, nw, nh)
    }
}

struct Dense {
    w: Matrix,
    b: Option<Vec<f32>>,
}

impl Dense {
    fn apply(&self, xs: &[f32], n: usize, threads: usize) -> Vec<f32> {
        let mut out = vec![0f32; n * self.w.rows()];
        self.w.matmul(xs, n, &mut out, threads);
        if let Some(b) = &self.b {
            for row in out.chunks_exact_mut(b.len()) {
                row.iter_mut().zip(b).for_each(|(o, b)| *o += b);
            }
        }
        out
    }
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

struct TowerLayer {
    norm1: Norm,
    q: Dense,
    k: Dense,
    v: Dense,
    out: Dense,
    norm2: Norm,
    up: Dense,
    down: Dense,
}

pub struct VisionModel {
    pub cfg: VisionConfig,
    prepare: Prepare,
    /// `dim × (3·patch·patch)`
    patch: Dense,
    class: Option<Vec<f32>>,
    /// One row per position.
    positions: Vec<f32>,
    pre_norm: Option<Norm>,
    layers: Vec<TowerLayer>,
    first: Dense,
    second: Dense,
    threads: usize,
    recent: Mutex<VecDeque<([u8; 32], Arc<ImageRows>)>>,
}

impl std::fmt::Debug for VisionModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VisionModel({:?})", self.cfg.kind)
    }
}

impl VisionModel {
    /// What the language model gets for this picture: [`VisionConfig::rows`] rows.
    pub fn look(&self, bytes: &[u8]) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let px = self.prepare.run(bytes)?;
        let (side, p, dim) = (c.image / c.patch, c.patch, c.dim);
        // one row per patch: its pixels, colour by colour
        let mut cells = Vec::with_capacity(side * side * 3 * p * p);
        for py in 0..side {
            for px0 in 0..side {
                for ch in 0..3 {
                    for y in 0..p {
                        let at = (ch * c.image + py * p + y) * c.image + px0 * p;
                        cells.extend_from_slice(&px[at..at + p]);
                    }
                }
            }
        }
        let mut x = self.class.clone().unwrap_or_default();
        x.extend(self.patch.apply(&cells, side * side, self.threads));
        x.iter_mut().zip(&self.positions).for_each(|(x, p)| *x += p);
        let n = x.len() / dim;
        let normed = |x: &[f32], norm: &Norm| {
            let mut out = vec![0f32; x.len()];
            for (o, i) in out.chunks_exact_mut(dim).zip(x.chunks_exact(dim)) {
                layernorm(o, i, &norm.w, Some(&norm.b), c.eps);
            }
            out
        };
        if let Some(pre) = &self.pre_norm {
            x = normed(&x, pre);
        }
        let mut taken: Vec<Option<Vec<f32>>> = vec![None; c.take.len()];
        for i in 0..=self.layers.len() {
            for (t, slot) in c.take.iter().zip(&mut taken) {
                if *t == i {
                    *slot = Some(x.clone());
                }
            }
            if let Some(l) = self.layers.get(i) {
                let att = self.attend(l, &normed(&x, &l.norm1), n);
                x.iter_mut().zip(att).for_each(|(x, a)| *x += a);
                let mut h = l.up.apply(&normed(&x, &l.norm2), n, self.threads);
                let act = c.act;
                crate::matrix::par_elementwise1(self.threads, &mut h, |s| {
                    s.iter_mut().for_each(|v| *v = act(*v))
                });
                let h = l.down.apply(&h, n, self.threads);
                x.iter_mut().zip(h).for_each(|(x, h)| *x += h);
            }
        }
        let skip = usize::from(c.skip_first);
        let mut joined = Vec::with_capacity((n - skip) * dim * taken.len());
        for row in skip..n {
            for t in taken.iter().flatten() {
                joined.extend_from_slice(&t[row * dim..(row + 1) * dim]);
            }
        }
        let mut h = self.first.apply(&joined, n - skip, self.threads);
        let act = c.projector_act;
        h.iter_mut().for_each(|v| *v = act(*v));
        Ok(self.second.apply(&h, n - skip, self.threads))
    }

    fn attend(&self, l: &TowerLayer, x: &[f32], n: usize) -> Vec<f32> {
        let (dim, heads) = (self.cfg.dim, self.cfg.heads);
        let hd = dim / heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let (q, k, v) = (
            l.q.apply(x, n, self.threads),
            l.k.apply(x, n, self.threads),
            l.v.apply(x, n, self.threads),
        );
        let mut att = vec![0f32; n * dim];
        crate::matrix::pool(self.threads).install(|| {
            use rayon::prelude::*;
            att.par_chunks_mut(hd).enumerate().for_each(|(i, out)| {
                let (t, h) = (i / heads, i % heads);
                let qh = &q[t * dim + h * hd..][..hd];
                let mut s: Vec<f32> = (0..n)
                    .map(|j| dot(qh, &k[j * dim + h * hd..][..hd]) * scale)
                    .collect();
                softmax(&mut s);
                ws_quant::vmath::add_weighted(out, &s, &v[h * hd..], dim);
            });
        });
        l.out.apply(&att, n, self.threads)
    }

    /// Looks at a picture for `model`, or remembers it from a recent request.
    pub fn image(&self, model: &Model, bytes: &[u8]) -> Result<Arc<ImageRows>> {
        let key = *blake3::hash(bytes).as_bytes();
        let lock = || self.recent.lock().unwrap_or_else(|p| p.into_inner());
        {
            let mut r = lock();
            if let Some(i) = r.iter().position(|(k, _)| *k == key) {
                let e = r.remove(i).expect("found just now");
                let rows = e.1.clone();
                r.push_back(e);
                return Ok(rows);
            }
        }
        let rows = model.images.add(self.look(bytes)?, model.cfg.dim)?;
        let mut r = lock();
        r.push_back((key, rows.clone()));
        if r.len() > RECENT {
            r.pop_front();
        }
        Ok(rows)
    }

    /// Tokens of a prompt in which every `mark` stands for the next picture. Pictures without a mark come first.
    pub fn prompt(
        &self,
        tok: &Tokenizer,
        text: &str,
        mark: &str,
        images: &[Arc<ImageRows>],
    ) -> Result<Vec<u32>> {
        let marks = text.matches(mark).count();
        if marks > images.len() {
            return Err(Error::Context(format!(
                "the prompt has {marks} places for pictures, but {} were given",
                images.len()
            )));
        }
        let ahead = images.len() - marks;
        let mut out = Vec::new();
        if tok.add_bos {
            out.extend(tok.bos);
        }
        for i in &images[..ahead] {
            out.extend(i.tokens());
            out.extend(tok.encode("\n"));
        }
        for (i, part) in text.split(mark).enumerate() {
            if i > 0 {
                out.extend(images[ahead + i - 1].tokens());
            }
            out.extend(tok.encode(part));
        }
        Ok(out)
    }
}

/// Where this checkpoint keeps its vision tower and projector.
fn places(p: &WeightProvider) -> Option<(String, String)> {
    let has = |n: String| p.manifest().tensor(&n).is_some();
    for outer in ["", "model."] {
        for inner in ["vision_model.", ""] {
            let tower = format!("{outer}vision_tower.{inner}");
            if has(format!("{tower}embeddings.patch_embedding.weight")) {
                return Some((tower, format!("{outer}multi_modal_projector.")));
            }
        }
    }
    None
}

/// The vision part of a LLaVA-style checkpoint whose language model is `dim` wide. `None` when it has none.
pub async fn load_vision(
    p: &WeightProvider,
    dim_out: usize,
    opts: &LoadOptions,
) -> Result<Option<VisionModel>> {
    let Some((tower, projector)) = places(p) else {
        return Ok(None);
    };
    let text = side_file(p, "config.json")
        .await
        .ok_or_else(|| Error::Config("the model has no config.json".into()))?;
    let Some(mut cfg) = VisionConfig::from_hf_json(&text)? else {
        return Ok(None);
    };
    cfg.out = dim_out;
    let mut notes = side_file(p, "preprocessor_config.json").await;
    if notes.is_none() {
        notes = side_file(p, "processor_config.json").await;
    }
    let prepare = Prepare::parse(notes.as_deref(), &cfg)?;
    let vec_of = |name: String, len: usize| async move {
        let (e, b) = read(p, &name).await?;
        vector(&name, &e, &b, len)
    };
    let dense = |name: String, rows: usize, cols: usize, bias: bool| async move {
        let w = format!("{name}.weight");
        let (e, b) = read(p, &w).await?;
        let mut m = matrix(&w, &e, &b, Scheme::Hf, opts.quantize, true)?;
        if (m.rows(), m.cols()) != (rows, cols) {
            return Err(bad(
                &w,
                format!("is {}×{}, expected {rows}×{cols}", m.rows(), m.cols()),
            ));
        }
        if opts.prepack {
            m.prepack();
        }
        let b = if bias {
            Some(vec_of(format!("{name}.bias"), rows).await?)
        } else {
            None
        };
        Ok::<Dense, Error>(Dense { w: m, b })
    };
    let (dim, ffn, clip) = (cfg.dim, cfg.ffn, cfg.kind == Kind::Clip);
    let norm = |name: String| async move {
        Ok::<Norm, Error>(Norm {
            w: vec_of(format!("{name}.weight"), dim).await?,
            b: vec_of(format!("{name}.bias"), dim).await?,
        })
    };
    let em = |s: &str| format!("{tower}embeddings.{s}");
    let cells = 3 * cfg.patch * cfg.patch;
    let patch = Dense {
        w: Matrix::from_f32(
            dim,
            cells,
            vec_of(em("patch_embedding.weight"), dim * cells).await?,
        ),
        b: if clip {
            None
        } else {
            Some(vec_of(em("patch_embedding.bias"), dim).await?)
        },
    };
    let count = cfg.patches() + usize::from(clip);
    // layers past the last one looked at are never run
    let used = cfg.take.iter().copied().max().unwrap_or(0);
    let mut layers = Vec::with_capacity(used);
    for i in 0..used {
        let n = |s: &str| format!("{tower}encoder.layers.{i}.{s}");
        layers.push(TowerLayer {
            norm1: norm(n("layer_norm1")).await?,
            q: dense(n("self_attn.q_proj"), dim, dim, true).await?,
            k: dense(n("self_attn.k_proj"), dim, dim, true).await?,
            v: dense(n("self_attn.v_proj"), dim, dim, true).await?,
            out: dense(n("self_attn.out_proj"), dim, dim, true).await?,
            norm2: norm(n("layer_norm2")).await?,
            up: dense(n("mlp.fc1"), ffn, dim, true).await?,
            down: dense(n("mlp.fc2"), dim, ffn, true).await?,
        });
    }
    let (inp, bias) = (dim * cfg.take.len(), cfg.projector_bias);
    Ok(Some(VisionModel {
        prepare,
        patch,
        class: if clip {
            Some(vec_of(em("class_embedding"), dim).await?)
        } else {
            None
        },
        positions: vec_of_table(p, &em("position_embedding.weight"), count, dim).await?,
        pre_norm: if clip {
            Some(norm(format!("{tower}pre_layrnorm")).await?)
        } else {
            None
        },
        layers,
        first: dense(format!("{projector}linear_1"), dim_out, inp, bias).await?,
        second: dense(format!("{projector}linear_2"), dim_out, dim_out, bias).await?,
        threads: opts.threads,
        recent: Mutex::default(),
        cfg,
    }))
}

async fn vec_of_table(
    p: &WeightProvider,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    let (e, b) = read(p, name).await?;
    let m = matrix(name, &e, &b, Scheme::Hf, None, false)?;
    if (m.rows(), m.cols()) == (rows, cols) {
        Ok(m.dense())
    } else {
        Err(bad(name, format!("expected {rows}×{cols}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_of_pictures_keep_their_numbers_only_while_someone_holds_them() {
        let t = Images::default();
        let a = t.add(vec![1.0, 2.0, 3.0, 4.0], 2).unwrap();
        let b = t.add(vec![5.0, 6.0], 2).unwrap();
        assert_eq!(a.tokens().collect::<Vec<_>>(), [IMAGE_BASE, IMAGE_BASE + 1]);
        let mut row = [0.0; 2];
        assert!(t.row(IMAGE_BASE + 1, &mut row) && row == [3.0, 4.0]);
        assert!(t.row(IMAGE_BASE + 2, &mut row) && row == [5.0, 6.0]);
        assert!(!t.row(IMAGE_BASE + 3, &mut row) && !t.row(7, &mut row));
        drop(a);
        assert!(!t.row(IMAGE_BASE, &mut row));
        let c = t.add(vec![7.0, 8.0], 2).unwrap();
        assert_eq!(c.first, b.first + 1, "numbers are not used again");
    }

    #[test]
    fn hostile_configs_and_pictures_are_errors() {
        let ok = r#"{"model_type":"llava","vision_config":{"model_type":"clip_vision_model","hidden_size":8,"num_attention_heads":2,"num_hidden_layers":3,"image_size":28,"patch_size":14}}"#;
        let c = VisionConfig::from_hf_json(ok).unwrap().unwrap();
        assert_eq!((c.rows(), c.take.as_slice()), (4, [2].as_slice()));
        assert!(
            VisionConfig::from_hf_json(r#"{"model_type":"llama"}"#)
                .unwrap()
                .is_none()
        );
        for (a, b) in [
            ("clip_vision_model", "other"),
            ("heads\":2", "heads\":3"),
            ("\"patch_size\":14", "\"patch_size\":0"),
            ("\"patch_size\":14", "\"patch_size\":99"),
            ("\"image_size\":28", "\"image_size\":999999"),
            (
                "\"vision_config\"",
                "\"vision_feature_layer\":-9,\"vision_config\"",
            ),
        ] {
            assert!(
                VisionConfig::from_hf_json(&ok.replacen(a, b, 1)).is_err(),
                "{a}→{b}"
            );
        }
        let p = Prepare::parse(None, &c).unwrap();
        assert_eq!((p.shortest, p.width), (Some(28), 28));
        assert!(p.run(b"not a picture").is_err());
        assert!(Prepare::parse(Some(r#"{"crop_size":{"height":9,"width":9}}"#), &c).is_err());
    }
}
