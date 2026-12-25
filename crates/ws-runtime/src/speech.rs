//! Speech recognition with Whisper checkpoints (`model_type: "whisper"`): recorded sound becomes text with times.
//!
//! Sound is resampled to 16 kHz and turned into log-mel frames, an encoder reads 30 seconds of them at a time, and a decoder
//! with cross-attention writes the text greedily under the rules the models were trained with (times come in pairs and never
//! go back). Longer recordings are read window by window, each starting where the last finished sentence ended.
//!
//! Not built: sampling again at a higher temperature when a window goes wrong, carrying text from one window into the next,
//! and word-level times.

use ws_provider::WeightProvider;

use crate::encoder::side_file;
use crate::loader::{LoadOptions, sized, sized_vec};
use crate::matrix::Matrix;
use crate::ops::{dot, gelu, layernorm, softmax};
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};

pub const RATE: usize = 16_000;
const WINDOW: usize = 400;
const HOP: usize = 160;
/// Frames of one 30-second window.
const FRAMES: usize = 3000;
/// Seconds between two time tokens.
const TICK: f64 = 0.02;
/// Longest recording accepted, seconds: a day.
const LONGEST: usize = 86_400;

/// Sound as one channel at [`RATE`].
#[derive(Clone, Debug, PartialEq)]
pub struct Sound(pub Vec<f32>);

impl Sound {
    /// Reads a recording: WAV, or MP3, FLAC, Ogg Vorbis, AAC in M4A or MP4. Opus, which browsers record, is not among them.
    pub fn from_bytes(b: &[u8]) -> Result<Sound> {
        if b.len() >= 12 && &b[..4] == b"RIFF" {
            return Sound::from_wav(b);
        }
        // a damaged file must not end the program that reads it
        std::panic::catch_unwind(|| decode_other(b))
            .unwrap_or_else(|_| Err(Error::Context("the sound file is damaged".into())))
    }

    /// Reads a WAV file: 8 to 32-bit integer or float samples, any rate, channels averaged.
    pub fn from_wav(b: &[u8]) -> Result<Sound> {
        let bad = |m: &str| Error::Context(format!("the sound file: {m}"));
        if b.len() < 12 || &b[..4] != b"RIFF" || &b[8..12] != b"WAVE" {
            return Err(bad("it is not a WAV file"));
        }
        let word = |at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
        let (mut at, mut shape, mut data) = (12usize, None, None);
        while at + 8 <= b.len() {
            let size = u32::from_le_bytes([b[at + 4], b[at + 5], b[at + 6], b[at + 7]]) as usize;
            // a recorder that was cut off leaves a size past the end
            let body = at + 8..(at + 8).saturating_add(size).min(b.len());
            match &b[at..at + 4] {
                b"fmt " if body.len() >= 16 => {
                    let s = body.start;
                    let mut kind = word(s);
                    if kind == 0xFFFE && body.len() >= 26 {
                        kind = word(s + 24);
                    }
                    let rate = u32::from_le_bytes([b[s + 4], b[s + 5], b[s + 6], b[s + 7]]);
                    shape = Some((kind, word(s + 2) as usize, rate as usize, word(s + 14)));
                }
                b"data" => data = Some(body.clone()),
                _ => {}
            }
            at = body.start.saturating_add(size).saturating_add(size % 2);
        }
        let (kind, channels, rate, bits) = shape.ok_or_else(|| bad("it has no format"))?;
        let data = &b[data.ok_or_else(|| bad("it has no samples"))?];
        if channels == 0 || channels > 64 || !(1000..=768_000).contains(&rate) {
            return Err(bad("its channels or rate are out of range"));
        }
        let read: fn(&[u8]) -> f32 = match (kind, bits) {
            (1, 8) => |s| (f32::from(s[0]) - 128.0) / 128.0,
            (1, 16) => |s| f32::from(i16::from_le_bytes([s[0], s[1]])) / 32768.0,
            (1, 24) => |s| i32::from_le_bytes([0, s[0], s[1], s[2]]) as f32 / 2_147_483_648.0,
            (1, 32) => |s| i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0,
            (3, 32) => |s| f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
            _ => return Err(bad("its sample format is not supported")),
        };
        let width = usize::from(bits / 8);
        if data.len() / (width * channels) / rate > LONGEST {
            return Err(bad("it is longer than a day"));
        }
        let mono: Vec<f32> = data
            .chunks_exact(width * channels)
            .map(|f| f.chunks_exact(width).map(read).sum::<f32>() / channels as f32)
            .map(|v| if v.is_finite() { v } else { 0.0 })
            .collect();
        Ok(Sound(resample(&mono, rate, RATE)))
    }

    pub fn seconds(&self) -> f64 {
        self.0.len() as f64 / RATE as f64
    }
}

fn decode_other(b: &[u8]) -> Result<Sound> {
    use symphonia::core::{audio::SampleBuffer, codecs::CODEC_TYPE_NULL, errors::Error as Se};
    let bad = |m: String| Error::Context(format!("the sound file: {m}"));
    let unknown = |e: Se| {
        bad(format!(
            "{e}. WAV, MP3, FLAC, Ogg Vorbis and AAC are read; convert others first (ffmpeg -i in.webm out.wav)"
        ))
    };
    let source = symphonia::core::io::MediaSourceStream::new(
        Box::new(std::io::Cursor::new(b.to_vec())),
        Default::default(),
    );
    let mut format = symphonia::default::get_probe()
        .format(
            &Default::default(),
            source,
            &Default::default(),
            &Default::default(),
        )
        .map_err(unknown)?
        .format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| bad("it has no sound".into()))?
        .clone();
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &Default::default())
        .map_err(unknown)?;
    let (mut mono, mut rate) = (Vec::new(), 0usize);
    while let Ok(packet) = format.next_packet() {
        if packet.track_id() != track.id {
            continue;
        }
        let sound = match decoder.decode(&packet) {
            Ok(s) => s,
            // a damaged piece is left out
            Err(Se::DecodeError(_)) => continue,
            Err(_) => break,
        };
        let spec = *sound.spec();
        let channels = spec.channels.count();
        if channels == 0
            || (rate != 0 && rate != spec.rate as usize)
            || !(1000..=768_000).contains(&spec.rate)
        {
            return Err(bad("its channels or rate are out of range or change".into()));
        }
        rate = spec.rate as usize;
        let mut all = SampleBuffer::<f32>::new(sound.capacity() as u64, spec);
        all.copy_interleaved_ref(sound);
        mono.extend(all.samples().chunks_exact(channels).map(|f| {
            let v = f.iter().sum::<f32>() / channels as f32;
            if v.is_finite() { v } else { 0.0 }
        }));
        if mono.len() / rate > LONGEST {
            return Err(bad("it is longer than a day".into()));
        }
    }
    if mono.is_empty() {
        return Err(bad("nothing in it could be read".into()));
    }
    Ok(Sound(resample(&mono, rate, RATE)))
}

/// Windowed-sinc resampling: every output sample is a weighted sum of the inputs around it.
fn resample(x: &[f32], from: usize, to: usize) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    const ZEROS: f64 = 16.0;
    let step = from as f64 / to as f64;
    // below the lower of the two rates' limits, with room for the filter to fall off
    let cut = (to as f64 / from as f64).min(1.0) * 0.95;
    let reach = ZEROS / cut;
    let n = (x.len() as f64 / step).ceil() as usize;
    (0..n)
        .map(|i| {
            let at = i as f64 * step;
            let (lo, hi) = (
                (at - reach).ceil().max(0.0) as usize,
                ((at + reach).floor() as usize).min(x.len() - 1),
            );
            (lo..=hi)
                .map(|j| {
                    let d = j as f64 - at;
                    let p = std::f64::consts::PI * d * cut;
                    let sinc = if p.abs() < 1e-9 { 1.0 } else { p.sin() / p };
                    let hann = 0.5 + 0.5 * (std::f64::consts::PI * d / reach).cos();
                    f64::from(x[j]) * cut * sinc * hann
                })
                .sum::<f64>() as f32
        })
        .collect()
}

/// Mixed-radix Fourier transform of `x[0], x[stride], …` (`n` values).
fn fft(x: &[(f64, f64)], n: usize, stride: usize, out: &mut [(f64, f64)]) {
    if n == 1 {
        out[0] = x[0];
        return;
    }
    let p = (2..=n).find(|p| n.is_multiple_of(*p)).unwrap_or(n);
    let m = n / p;
    for r in 0..p {
        fft(
            &x[r * stride..],
            m,
            stride * p,
            &mut out[r * m..(r + 1) * m],
        );
    }
    let turn = |k: usize| {
        let a = -2.0 * std::f64::consts::PI * (k % n) as f64 / n as f64;
        (a.cos(), a.sin())
    };
    let mut col = vec![(0.0, 0.0); p];
    for k in 0..m {
        for (r, c) in col.iter_mut().enumerate() {
            *c = out[r * m + k];
        }
        for q in 0..p {
            let mut s = (0.0, 0.0);
            for (r, c) in col.iter().enumerate() {
                let w = turn(r * (k + q * m));
                s.0 += c.0 * w.0 - c.1 * w.1;
                s.1 += c.0 * w.1 + c.1 * w.0;
            }
            out[q * m + k] = s;
        }
    }
}

/// Triangular filters on the Slaney mel scale, `mels × (WINDOW/2 + 1)`.
fn mel_filters(mels: usize) -> Vec<Vec<(usize, f64)>> {
    let step = 27.0 / 6.4f64.ln();
    let to_mel = |f: f64| {
        if f >= 1000.0 {
            15.0 + (f / 1000.0).ln() * step
        } else {
            3.0 * f / 200.0
        }
    };
    let to_hz = |m: f64| {
        if m >= 15.0 {
            1000.0 * ((m - 15.0) / step).exp()
        } else {
            200.0 * m / 3.0
        }
    };
    let top = to_mel(RATE as f64 / 2.0);
    let edge: Vec<f64> = (0..mels + 2)
        .map(|i| to_hz(top * i as f64 / (mels + 1) as f64))
        .collect();
    (0..mels)
        .map(|m| {
            let (a, b, c) = (edge[m], edge[m + 1], edge[m + 2]);
            (0..=WINDOW / 2)
                .filter_map(|k| {
                    let f = k as f64 * RATE as f64 / WINDOW as f64;
                    let w = ((f - a) / (b - a)).min((c - f) / (c - b));
                    (w > 0.0).then_some((k, w * 2.0 / (c - a)))
                })
                .collect()
        })
        .collect()
}

/// Log-mel frames of a recording followed by 30 seconds of silence: `mels` values per frame, one frame per 10 ms.
fn log_mel(sound: &Sound, mels: usize, threads: usize) -> Vec<f32> {
    let half = WINDOW / 2;
    let len = sound.0.len() + RATE * 30;
    let at = |i: isize| -> f64 {
        // the ends are mirrored
        let i = i.unsigned_abs();
        let i = if i >= len { 2 * (len - 1) - i } else { i };
        sound.0.get(i).copied().unwrap_or(0.0).into()
    };
    let hann: Vec<f64> = (0..WINDOW)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / WINDOW as f64).cos())
        .collect();
    let filters = mel_filters(mels);
    let frames = len / HOP;
    let mut out = vec![0f32; frames * mels];
    crate::matrix::pool(threads).install(|| {
        use rayon::prelude::*;
        out.par_chunks_mut(mels).enumerate().for_each(|(t, row)| {
            let start = (t * HOP) as isize - half as isize;
            let x: Vec<(f64, f64)> = (0..WINDOW)
                .map(|i| (at(start + i as isize) * hann[i], 0.0))
                .collect();
            let mut f = vec![(0.0, 0.0); WINDOW];
            fft(&x, WINDOW, 1, &mut f);
            for (o, m) in row.iter_mut().zip(&filters) {
                let e: f64 = m
                    .iter()
                    .map(|(k, w)| w * (f[*k].0 * f[*k].0 + f[*k].1 * f[*k].1))
                    .sum();
                *o = e.max(1e-10).log10() as f32;
            }
        });
    });
    let floor = out.iter().copied().fold(f32::MIN, f32::max) - 8.0;
    out.iter_mut().for_each(|v| *v = (v.max(floor) + 4.0) / 4.0);
    out
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpeechConfig {
    pub mels: usize,
    pub dim: usize,
    pub vocab: usize,
    /// Layers, heads and feed-forward width of the encoder and of the decoder.
    pub encoder: [usize; 3],
    pub decoder: [usize; 3],
    pub max_text: usize,
}

impl SpeechConfig {
    pub fn from_hf_json(text: &str) -> Result<SpeechConfig> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| Error::Config(format!("config.json: {e}")))?;
        let bad = |m: String| Error::Config(format!("config.json: {m}"));
        if v.get("model_type").and_then(|m| m.as_str()) != Some("whisper") {
            return Err(bad("model_type is not whisper".into()));
        }
        let get = |k: &str, most: u64| {
            v.get(k)
                .and_then(|x| x.as_u64())
                .filter(|n| (1..=most).contains(n))
                .map(|n| n as usize)
                .ok_or_else(|| bad(format!("'{k}' is missing or out of range")))
        };
        if v.get("activation_function")
            .and_then(|a| a.as_str())
            .unwrap_or("gelu")
            != "gelu"
            || v.get("scale_embedding").and_then(|s| s.as_bool()) == Some(true)
        {
            return Err(bad("this variant of Whisper is not supported".into()));
        }
        let c = SpeechConfig {
            mels: get("num_mel_bins", 512)?,
            dim: get("d_model", 1 << 14)?,
            vocab: get("vocab_size", 1 << 20)?,
            encoder: [
                get("encoder_layers", 256)?,
                get("encoder_attention_heads", 256)?,
                get("encoder_ffn_dim", 1 << 16)?,
            ],
            decoder: [
                get("decoder_layers", 256)?,
                get("decoder_attention_heads", 256)?,
                get("decoder_ffn_dim", 1 << 16)?,
            ],
            max_text: get("max_target_positions", 1 << 14)?,
        };
        if get("max_source_positions", 1 << 14)? != FRAMES / 2 {
            return Err(bad("the encoder must read 30-second windows".into()));
        }
        if !c.dim.is_multiple_of(c.encoder[1]) || !c.dim.is_multiple_of(c.decoder[1]) {
            return Err(bad("the heads do not divide the width".into()));
        }
        Ok(c)
    }
}

/// The special tokens of a checkpoint and the ones it must not write (`generation_config.json`).
#[derive(Clone, Debug)]
struct Marks {
    start: u32,
    end: u32,
    plain: u32,
    transcribe: Option<u32>,
    translate: Option<u32>,
    silence: Option<u32>,
    /// Token and code of every language; empty for English-only models.
    languages: Vec<(u32, String)>,
    never: Vec<u32>,
    not_first: Vec<u32>,
    latest_first: Option<u32>,
}

impl Marks {
    fn new(tok: &Tokenizer, notes: Option<&str>, vocab: usize) -> Result<Marks> {
        let v: serde_json::Value = notes
            .and_then(|n| serde_json::from_str(n).ok())
            .unwrap_or_default();
        let need = |s: &str| {
            tok.token_id(s)
                .filter(|t| (*t as usize) < vocab)
                .ok_or_else(|| Error::Config(format!("the tokenizer has no {s}")))
        };
        let list = |k: &str| -> Vec<u32> {
            v.get(k)
                .and_then(|a| a.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_u64())
                        .map(|x| x as u32)
                        .collect()
                })
                .unwrap_or_default()
        };
        let mut languages: Vec<(u32, String)> = v
            .get("lang_to_id")
            .and_then(|l| l.as_object())
            .map(|l| {
                l.iter()
                    .filter_map(|(k, id)| {
                        let code = k.strip_prefix("<|")?.strip_suffix("|>")?;
                        Some((id.as_u64()? as u32, code.to_string()))
                    })
                    .filter(|(id, _)| (*id as usize) < vocab)
                    .collect()
            })
            .unwrap_or_default();
        if v.get("is_multilingual").and_then(|m| m.as_bool()) == Some(false) {
            languages.clear();
        }
        languages.sort();
        let several = !languages.is_empty();
        Ok(Marks {
            start: need("<|startoftranscript|>")?,
            end: need("<|endoftext|>")?,
            plain: need("<|notimestamps|>")?,
            transcribe: several.then(|| need("<|transcribe|>")).transpose()?,
            translate: several.then(|| need("<|translate|>")).transpose()?,
            silence: tok
                .token_id("<|nospeech|>")
                .or_else(|| tok.token_id("<|nocaptions|>"))
                .filter(|t| (*t as usize) < vocab),
            languages,
            never: list("suppress_tokens"),
            not_first: list("begin_suppress_tokens"),
            latest_first: v
                .get("max_initial_timestamp_index")
                .and_then(|x| x.as_u64())
                .map(|x| x as u32),
        })
    }
}

struct Linear {
    w: Matrix,
    b: Option<Vec<f32>>,
}

impl Linear {
    fn apply(&self, xs: &[f32], threads: usize) -> Vec<f32> {
        let n = xs.len() / self.w.cols();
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

struct Norm([Vec<f32>; 2]);

impl Norm {
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; x.len()];
        let dim = self.0[0].len();
        for (o, i) in out.chunks_exact_mut(dim).zip(x.chunks_exact(dim)) {
            layernorm(o, i, &self.0[0], Some(&self.0[1]), 1e-5);
        }
        out
    }
}

struct Attention {
    norm: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    heads: usize,
}

impl Attention {
    /// Queries from `x`, keys and values as given. With `causal`, query `i` sees the keys up to `causal + i`.
    fn attend(
        &self,
        x: &[f32],
        keys: &[f32],
        values: &[f32],
        causal: Option<usize>,
        threads: usize,
    ) -> Vec<f32> {
        let dim = self.q.w.rows();
        let (hd, seen) = (dim / self.heads, keys.len() / dim);
        let q = self.q.apply(x, threads);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut att = vec![0f32; q.len()];
        let head = |(i, out): (usize, &mut [f32])| {
            let (t, h) = (i / self.heads, i % self.heads);
            let qh = &q[t * dim + h * hd..][..hd];
            let n = causal.map_or(seen, |c| c + t + 1);
            let mut s: Vec<f32> = (0..n)
                .map(|j| dot(qh, &keys[j * dim + h * hd..][..hd]) * scale)
                .collect();
            softmax(&mut s);
            ws_quant::vmath::add_weighted(out, &s, &values[h * hd..], dim);
        };
        if threads > 1 && q.len() * seen > 1 << 17 {
            crate::matrix::pool(threads).install(|| {
                use rayon::prelude::*;
                att.par_chunks_mut(hd).enumerate().for_each(head);
            });
        } else {
            att.chunks_mut(hd).enumerate().for_each(head);
        }
        self.out.apply(&att, threads)
    }
}

struct Block {
    own: Attention,
    /// Attention to the encoder's output, in the decoder.
    cross: Option<Attention>,
    norm: Norm,
    up: Linear,
    down: Linear,
}

impl Block {
    fn feed(&self, x: &mut [f32], threads: usize) {
        let mut h = self.up.apply(&self.norm.apply(x), threads);
        crate::matrix::par_elementwise1(threads, &mut h, |s| {
            s.iter_mut().for_each(|v| *v = gelu(*v))
        });
        add(x, &self.down.apply(&h, threads));
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
}

pub struct SpeechModel {
    pub cfg: SpeechConfig,
    marks: Marks,
    tok: Tokenizer,
    conv: [Linear; 2],
    sound_positions: Vec<f32>,
    encoder: Vec<Block>,
    encoder_norm: Norm,
    embed: Matrix,
    text_positions: Vec<f32>,
    decoder: Vec<Block>,
    decoder_norm: Norm,
    threads: usize,
}

/// What the decoder keeps while it reads one window: per layer the keys and values of the text so far and of the sound.
struct Reading {
    text: Vec<[Vec<f32>; 2]>,
    sound: Vec<[Vec<f32>; 2]>,
    len: usize,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Segment {
    /// Seconds from the beginning of the recording.
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub tokens: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Transcript {
    /// Code such as `en`; `None` for English-only models.
    pub language: Option<String>,
    pub text: String,
    pub segments: Vec<Segment>,
}

/// How to transcribe.
#[derive(Clone, Debug, Default)]
pub struct Listen {
    /// The language spoken, as its code; detected from the first window when not given.
    pub language: Option<String>,
    /// Write English whatever is spoken.
    pub translate: bool,
}

/// A convolution over three neighbouring frames, as a matrix over their joined values.
fn convolve(l: &Linear, x: &[f32], width: usize, stride: usize, threads: usize) -> Vec<f32> {
    let n = x.len() / width;
    let mut joined = vec![0f32; n.div_ceil(stride) * 3 * width];
    for (row, t) in joined
        .chunks_exact_mut(3 * width)
        .zip((0..n).step_by(stride))
    {
        for k in 0..3 {
            if let Some(from) = (t + k).checked_sub(1).filter(|f| *f < n) {
                row[k * width..(k + 1) * width]
                    .copy_from_slice(&x[from * width..(from + 1) * width]);
            }
        }
    }
    let mut out = l.apply(&joined, threads);
    out.iter_mut().for_each(|v| *v = gelu(*v));
    out
}

impl SpeechModel {
    /// Encodes one window of [`FRAMES`] log-mel frames.
    fn encode(&self, mel: &[f32]) -> Vec<f32> {
        let (dim, th) = (self.cfg.dim, self.threads);
        let x = convolve(&self.conv[0], mel, self.cfg.mels, 1, th);
        let mut x = convolve(&self.conv[1], &x, dim, 2, th);
        add(&mut x, &self.sound_positions);
        for b in &self.encoder {
            let h = b.own.norm.apply(&x);
            let (k, v) = (b.own.k.apply(&h, th), b.own.v.apply(&h, th));
            let y = b.own.attend(&h, &k, &v, None, th);
            add(&mut x, &y);
            b.feed(&mut x, th);
        }
        self.encoder_norm.apply(&x)
    }

    fn read(&self, sound: &[f32]) -> Reading {
        Reading {
            text: vec![Default::default(); self.decoder.len()],
            sound: self
                .decoder
                .iter()
                .filter_map(|b| b.cross.as_ref())
                .map(|c| {
                    [
                        c.k.apply(sound, self.threads),
                        c.v.apply(sound, self.threads),
                    ]
                })
                .collect(),
            len: 0,
        }
    }

    /// Feeds tokens to the decoder; the logits after each of them.
    fn write(&self, r: &mut Reading, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let (dim, th) = (self.cfg.dim, self.threads);
        if r.len + tokens.len() > self.cfg.max_text {
            return Err(Error::Context("the text of one window is too long".into()));
        }
        let mut x = vec![0f32; tokens.len() * dim];
        for (i, (row, t)) in x.chunks_exact_mut(dim).zip(tokens).enumerate() {
            self.embed.row(*t as usize, row);
            add(row, &self.text_positions[(r.len + i) * dim..][..dim]);
        }
        for ((b, own), sound) in self.decoder.iter().zip(&mut r.text).zip(&r.sound) {
            let h = b.own.norm.apply(&x);
            own[0].extend(b.own.k.apply(&h, th));
            own[1].extend(b.own.v.apply(&h, th));
            let y = b.own.attend(&h, &own[0], &own[1], Some(r.len), th);
            add(&mut x, &y);
            if let Some(c) = &b.cross {
                let y = c.attend(&c.norm.apply(&x), &sound[0], &sound[1], None, th);
                add(&mut x, &y);
            }
            b.feed(&mut x, th);
        }
        r.len += tokens.len();
        let x = self.decoder_norm.apply(&x);
        let mut out = vec![0f32; tokens.len() * self.cfg.vocab];
        self.embed.matmul(&x, tokens.len(), &mut out, th);
        Ok(out
            .chunks_exact(self.cfg.vocab)
            .map(<[f32]>::to_vec)
            .collect())
    }

    /// Transcribes a recording. `on_segment` hears of every segment as it is finished.
    pub fn transcribe(
        &self,
        sound: &Sound,
        how: &Listen,
        on_segment: &mut dyn FnMut(&Segment),
    ) -> Result<Transcript> {
        let mk = &self.marks;
        let mut language = match (&how.language, mk.languages.is_empty()) {
            (None, _) => None,
            (Some(l), true) if l == "en" => None,
            (Some(l), _) => Some(
                mk.languages
                    .iter()
                    .find(|(_, c)| c == l)
                    .cloned()
                    .ok_or_else(|| Error::Context(format!("the model has no language '{l}'")))?,
            ),
        };
        if how.translate && mk.translate.is_none() {
            return Err(Error::Context("this model cannot translate".into()));
        }
        let mels = self.cfg.mels;
        let mel = log_mel(sound, mels, self.threads);
        let frames = sound.0.len().div_ceil(HOP);
        let (mut seek, mut segments) = (0usize, Vec::new());
        while seek < frames {
            let size = FRAMES.min(frames - seek);
            let heard = self.encode(&mel[seek * mels..(seek + FRAMES) * mels]);
            if language.is_none() && !mk.languages.is_empty() {
                let l = self.write(&mut self.read(&heard), &[mk.start])?.remove(0);
                language = mk
                    .languages
                    .iter()
                    .max_by(|a, b| l[a.0 as usize].total_cmp(&l[b.0 as usize]))
                    .cloned();
            }
            let mut prompt = vec![mk.start];
            if let Some((t, _)) = &language {
                prompt.push(*t);
                prompt.extend(if how.translate {
                    mk.translate
                } else {
                    mk.transcribe
                });
            }
            let (tokens, quiet) = self.window(&heard, &prompt)?;
            if quiet {
                seek += size;
                continue;
            }
            let at = seek as f64 * HOP as f64 / RATE as f64;
            let whole = size as f64 * HOP as f64 / RATE as f64;
            let (parts, next) = split(&tokens, mk.plain + 1, size);
            for (from, to, body) in parts {
                let body: Vec<u32> = body.into_iter().filter(|t| *t < mk.end).collect();
                let text = self.tok.decode(&body);
                if text.trim().is_empty() {
                    continue;
                }
                let s = Segment {
                    start: at + from,
                    end: at + to.unwrap_or(whole),
                    text,
                    tokens: body,
                };
                on_segment(&s);
                segments.push(s);
            }
            seek += next;
        }
        Ok(Transcript {
            language: language.map(|(_, c)| c),
            text: segments
                .iter()
                .map(|s| s.text.as_str())
                .collect::<String>()
                .trim()
                .to_string(),
            segments,
        })
    }

    /// The tokens of one window, and whether there is nothing to hear in it.
    fn window(&self, heard: &[f32], prompt: &[u32]) -> Result<(Vec<u32>, bool)> {
        let mk = &self.marks;
        let mut r = self.read(heard);
        let mut all = self.write(&mut r, prompt)?;
        let silence = mk.silence.map_or(0.0, |t| {
            let mut p = all[0].clone();
            softmax(&mut p);
            p[t as usize]
        });
        let mut l = all.pop().expect("the prompt is not empty");
        let (mut out, mut sure) = (Vec::new(), 0f64);
        let most = self.cfg.max_text / 2;
        while out.len() < most {
            mk.rule(&mut l, &out);
            softmax(&mut l);
            let (t, p) = l
                .iter()
                .enumerate()
                .fold((0, 0f32), |a, (i, p)| if *p > a.1 { (i, *p) } else { a });
            sure += f64::from(p).max(1e-30).ln();
            if t as u32 == mk.end {
                break;
            }
            out.push(t as u32);
            l = self.write(&mut r, &[t as u32])?.remove(0);
        }
        // as the original: silence only when the model also doubts what it wrote
        let quiet = silence > 0.6 && sure / (out.len() + 1) as f64 <= -1.0;
        Ok((out, quiet))
    }
}

impl Marks {
    /// Rules out what may not follow `out`. Tokens from `plain + 1` on are times.
    fn rule(&self, l: &mut [f32], out: &[u32]) {
        const NO: f32 = f32::NEG_INFINITY;
        let times = self.plain as usize + 1;
        let end = self.end as usize;
        let mut ban = |t: &[u32]| {
            for t in t {
                if let Some(x) = l.get_mut(*t as usize) {
                    *x = NO;
                }
            }
        };
        ban(&self.never);
        ban(&[self.plain]);
        if out.is_empty() {
            ban(&self.not_first);
        }
        let is_time = |t: &u32| *t as usize >= times;
        let last = out.last().is_some_and(is_time);
        let before = out.len() < 2 || is_time(&out[out.len() - 2]);
        if last && before {
            l[times..].fill(NO);
        } else if last {
            l[..end].fill(NO);
        }
        if let Some(t) = out.iter().rev().find(|t| is_time(t)) {
            // the end of a segment may repeat as the start of the next, nothing else may
            let from = *t as usize + usize::from(!(last && !before));
            let from = from.min(l.len());
            l[times..from].fill(NO);
        }
        if out.is_empty() {
            l[..times].fill(NO);
            if let Some(m) = self.latest_first {
                let from = (times + m as usize + 1).min(l.len());
                l[from..].fill(NO);
            }
        }
        // a time is due when all times together are likelier than any one word
        let top = l.iter().copied().fold(NO, f32::max);
        let sum: f64 = l[times..].iter().map(|v| f64::from(v - top).exp()).sum();
        let word = l[..times].iter().copied().fold(NO, f32::max);
        if sum > f64::from(word - top).exp() {
            l[..times].fill(NO);
        }
    }
}

type Part = (f64, Option<f64>, Vec<u32>);

/// Cuts a window's tokens at their times: start, end and tokens of each part, and by how many frames to move on.
fn split(tokens: &[u32], times: u32, size: usize) -> (Vec<Part>, usize) {
    let is_time = |t: u32| t >= times;
    let when = |t: u32| f64::from(t - times) * TICK;
    let n = tokens.len();
    // where one segment's end is directly followed by the next one's start
    let mut cuts: Vec<usize> = (1..n)
        .filter(|i| is_time(tokens[*i]) && is_time(tokens[i - 1]))
        .collect();
    let closed = n >= 2 && is_time(tokens[n - 1]) && !is_time(tokens[n - 2]);
    if cuts.is_empty() {
        let end = tokens
            .iter()
            .rev()
            .find(|t| is_time(**t) && **t != times)
            .filter(|_| tokens.len() > 1)
            .map(|t| when(*t));
        let start = tokens
            .first()
            .filter(|t| is_time(**t))
            .map_or(0.0, |t| when(*t));
        return (
            vec![(start, end.filter(|e| *e > start), tokens.to_vec())],
            size,
        );
    }
    if closed {
        cuts.push(n);
    }
    let (mut parts, mut from) = (Vec::new(), 0);
    for c in &cuts {
        let p = &tokens[from..*c];
        if let (Some(a), Some(b)) = (p.first(), p.last())
            && is_time(*a)
            && is_time(*b)
        {
            parts.push((when(*a), Some(when(*b)), p.to_vec()));
        }
        from = *c;
    }
    let next = if closed {
        size
    } else {
        // an unfinished sentence is heard again from its beginning; two frames per tick
        ((tokens[from - 1] - times) as usize * 2).clamp(1, size)
    };
    (parts, next)
}

pub fn is_speech(p: &WeightProvider) -> bool {
    p.manifest().tensor("model.encoder.conv1.weight").is_some()
}

/// Loads a Whisper checkpoint with its tokenizer.
pub async fn load_speech(p: &WeightProvider, opts: &LoadOptions) -> Result<SpeechModel> {
    let file = async |name: &str| {
        side_file(p, name)
            .await
            .ok_or_else(|| Error::Config(format!("the model has no {name}")))
    };
    let cfg = SpeechConfig::from_hf_json(&file("config.json").await?)?;
    let tok = Tokenizer::from_hf_json(&file("tokenizer.json").await?)?;
    let marks = Marks::new(
        &tok,
        side_file(p, "generation_config.json").await.as_deref(),
        cfg.vocab,
    )?;
    let dim = cfg.dim;
    let exact = LoadOptions {
        quantize: None,
        ..opts.clone()
    };
    let linear = async |name: String, rows: usize, cols: usize, bias: bool| -> Result<Linear> {
        let mut w = sized(p, &format!("{name}.weight"), rows, cols, opts).await?;
        if opts.prepack {
            w.prepack();
        }
        let b = match bias {
            true => Some(sized_vec(p, &format!("{name}.bias"), rows).await?),
            false => None,
        };
        Ok(Linear { w, b })
    };
    let norm = async |name: String| -> Result<Norm> {
        Ok(Norm([
            sized_vec(p, &format!("{name}.weight"), dim).await?,
            sized_vec(p, &format!("{name}.bias"), dim).await?,
        ]))
    };
    let conv = async |name: &str, width: usize| -> Result<Linear> {
        // stored as output × input × three frames; multiplied with three joined frames
        let w = sized_vec(p, &format!("{name}.weight"), dim * width * 3).await?;
        let mut m = vec![0f32; w.len()];
        for o in 0..dim {
            for i in 0..width {
                for k in 0..3 {
                    m[(o * 3 + k) * width + i] = w[(o * width + i) * 3 + k];
                }
            }
        }
        Ok(Linear {
            w: Matrix::from_f32(dim, 3 * width, m),
            b: Some(sized_vec(p, &format!("{name}.bias"), dim).await?),
        })
    };
    let attention = async |at: String, heads: usize| -> Result<Attention> {
        Ok(Attention {
            norm: norm(format!("{at}_layer_norm")).await?,
            q: linear(format!("{at}.q_proj"), dim, dim, true).await?,
            k: linear(format!("{at}.k_proj"), dim, dim, false).await?,
            v: linear(format!("{at}.v_proj"), dim, dim, true).await?,
            out: linear(format!("{at}.out_proj"), dim, dim, true).await?,
            heads,
        })
    };
    let stack = async |side: &str, [layers, heads, ffn]: [usize; 3]| -> Result<Vec<Block>> {
        let mut v = Vec::with_capacity(layers);
        for i in 0..layers {
            let at = format!("model.{side}.layers.{i}");
            v.push(Block {
                own: attention(format!("{at}.self_attn"), heads).await?,
                cross: match side {
                    "decoder" => Some(attention(format!("{at}.encoder_attn"), heads).await?),
                    _ => None,
                },
                norm: norm(format!("{at}.final_layer_norm")).await?,
                up: linear(format!("{at}.fc1"), ffn, dim, true).await?,
                down: linear(format!("{at}.fc2"), dim, ffn, true).await?,
            });
        }
        Ok(v)
    };
    let positions = async |side: &str, n: usize| -> Result<Vec<f32>> {
        let name = format!("model.{side}.embed_positions.weight");
        Ok(sized(p, &name, n, dim, &exact).await?.dense())
    };
    Ok(SpeechModel {
        marks,
        tok,
        conv: [
            conv("model.encoder.conv1", cfg.mels).await?,
            conv("model.encoder.conv2", dim).await?,
        ],
        sound_positions: positions("encoder", FRAMES / 2).await?,
        encoder: stack("encoder", cfg.encoder).await?,
        encoder_norm: norm("model.encoder.layer_norm".into()).await?,
        embed: sized(
            p,
            "model.decoder.embed_tokens.weight",
            cfg.vocab,
            dim,
            &exact,
        )
        .await?,
        text_positions: positions("decoder", cfg.max_text).await?,
        decoder: stack("decoder", cfg.decoder).await?,
        decoder_norm: norm("model.decoder.layer_norm".into()).await?,
        threads: opts.threads,
        cfg,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(kind: u16, bits: u16, channels: u16, rate: u32, data: &[u8]) -> Vec<u8> {
        let mut b = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0".to_vec();
        b.extend(kind.to_le_bytes());
        b.extend(channels.to_le_bytes());
        b.extend(rate.to_le_bytes());
        b.extend([0; 6]);
        b.extend(bits.to_le_bytes());
        b.extend(b"data");
        b.extend((data.len() as u32).to_le_bytes());
        b.extend(data);
        b
    }

    #[test]
    fn wav_files_of_every_kind_become_the_same_sound() {
        let two = |a: i16, b: i16| [a.to_le_bytes(), b.to_le_bytes()].concat();
        let s = Sound::from_wav(&wav(1, 16, 2, 16_000, &two(16384, -8192))).unwrap();
        assert_eq!(s.0, [0.125]);
        for (kind, bits, data) in [
            (1, 8, vec![192]),
            (1, 24, vec![0, 0, 64]),
            (1, 32, vec![0, 0, 0, 64]),
            (3, 32, 0.5f32.to_le_bytes().to_vec()),
        ] {
            let s = Sound::from_wav(&wav(kind, bits, 1, 16_000, &data)).unwrap();
            assert_eq!(s.0, [0.5], "{kind} {bits}");
        }
        assert!(Sound::from_wav(b"ID3 not a wave").is_err());
        assert!(Sound::from_wav(&wav(1, 16, 0, 16_000, &[0; 4])).is_err());
        assert!(Sound::from_wav(&wav(7, 8, 1, 8_000, &[0; 4])).is_err());
        let whole = wav(1, 16, 1, 16_000, &[0; 64]);
        for cut in 0..whole.len() {
            let _ = Sound::from_wav(&whole[..cut]);
        }
    }

    #[test]
    fn resampling_keeps_a_tone_and_drops_what_the_new_rate_cannot_hold() {
        let tone = |hz: f64, rate: usize| -> Vec<f32> {
            (0..rate)
                .map(|i| (2.0 * std::f64::consts::PI * hz * i as f64 / rate as f64).sin() as f32)
                .collect()
        };
        for from in [8_000, 44_100, 48_000] {
            let got = resample(&tone(440.0, from), from, RATE);
            assert_eq!(got.len(), RATE);
            for (a, b) in got.iter().zip(tone(440.0, RATE)).skip(500).take(15_000) {
                assert!((a - b).abs() < 0.01, "{from}: {a} {b}");
            }
        }
        let gone = resample(&tone(12_000.0, 48_000), 48_000, RATE);
        assert!(gone[500..15_500].iter().all(|v| v.abs() < 0.01));
    }

    #[test]
    fn the_transform_equals_its_definition() {
        let x: Vec<(f64, f64)> = (0..60)
            .map(|i| ((i as f64 * 0.9).sin(), (i as f64 * 0.4).cos()))
            .collect();
        let mut got = vec![(0.0, 0.0); 60];
        fft(&x, 60, 1, &mut got);
        for (k, g) in got.iter().enumerate() {
            let mut want = (0.0, 0.0);
            for (i, v) in x.iter().enumerate() {
                let a = -2.0 * std::f64::consts::PI * (i * k) as f64 / 60.0;
                want.0 += v.0 * a.cos() - v.1 * a.sin();
                want.1 += v.0 * a.sin() + v.1 * a.cos();
            }
            assert!((want.0 - g.0).abs() + (want.1 - g.1).abs() < 1e-9);
        }
    }

    #[test]
    fn windows_are_cut_at_their_times() {
        let t = |tick: u32| 100 + tick;
        // two finished sentences, then one that is cut off: it is heard again from 3.0 s
        let w = [t(0), 5, 6, t(100), t(100), 7, t(150), t(150), 8];
        let (parts, next) = split(&w, 100, 3000);
        assert_eq!(parts.len(), 2);
        assert_eq!((parts[1].0, parts[1].1), (2.0, Some(3.0)));
        assert_eq!(next, 300);
        // a single time at the end closes the window
        let w = [t(0), 5, t(100), t(100), 6, t(120)];
        let (parts, next) = split(&w, 100, 3000);
        assert_eq!((parts.len(), next), (2, 3000));
        let (parts, next) = split(&[t(0), 5, 6], 100, 700);
        assert_eq!((parts[0].0, parts[0].1, next), (0.0, None, 700));
        assert_eq!(split(&[], 100, 700).1, 700);
    }

    #[test]
    fn times_come_in_pairs_and_never_go_back() {
        let m = Marks {
            start: 11,
            end: 10,
            plain: 12,
            transcribe: None,
            translate: None,
            silence: None,
            languages: Vec::new(),
            never: vec![3, 900],
            not_first: vec![10],
            latest_first: Some(2),
        };
        let open = |out: &[u32]| -> Vec<usize> {
            let mut l = vec![0.0f32; 20];
            // words so likely that the last rule does not hide them
            l[..11].fill(9.0);
            m.rule(&mut l, out);
            (0..20).filter(|i| l[*i].is_finite()).collect()
        };
        assert_eq!(open(&[]), [13, 14, 15], "the first is an early time");
        assert_eq!(open(&[13]), [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11]);
        assert_eq!(open(&[13, 1, 15]), [10, 11, 15, 16, 17, 18, 19][..]);
        assert!(open(&[13, 1]).contains(&14) && !open(&[13, 1]).contains(&13));
    }
}
