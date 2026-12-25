//! `transcribe`: text and times from recorded speech.

use std::path::PathBuf;

use ws_core::{Error, Result};
use ws_provider::WeightProvider;
use ws_runtime::speech::{Listen, Sound, is_speech, load_speech};
use ws_runtime::speech_server::{caption, clock};

#[derive(clap::Args, Debug)]
pub struct TranscribeArgs {
    pub reference: String,
    /// WAV, MP3, FLAC, Ogg Vorbis or M4A files. Convert others first: ffmpeg -i in.webm out.wav
    #[arg(required = true)]
    pub files: Vec<PathBuf>,
    /// Language spoken, such as `en` or `es`. Default: detected.
    #[arg(long)]
    pub language: Option<String>,
    /// Write English whatever is spoken.
    #[arg(long)]
    pub translate: bool,
    /// text, segments (one line each, with times), srt (subtitles) or json.
    #[arg(long, default_value = "text", value_parser = ["text", "segments", "srt", "json"])]
    pub format: String,
    /// Convert the weights while loading: q8_0, q4_0, …
    #[arg(long)]
    pub quantize: Option<String>,
    #[arg(long)]
    pub threads: Option<usize>,
}

fn e(m: impl std::fmt::Display) -> Error {
    Error::Store(m.to_string())
}

pub async fn run(p: &WeightProvider, a: TranscribeArgs) -> Result<()> {
    if !is_speech(p) {
        return Err(e(
            "this model does not transcribe speech; Whisper models do",
        ));
    }
    let opts = ws_runtime::loader::LoadOptions {
        prepack: a.quantize.is_some(),
        quantize: match a.quantize.as_deref() {
            None | Some("none") => None,
            Some(s) => {
                Some(ws_quant::Format::parse(s).ok_or_else(|| e(format!("unknown format '{s}'")))?)
            }
        },
        threads: a
            .threads
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())),
        adapter: None,
    };
    let model = load_speech(p, &opts).await.map_err(e)?;
    let how = Listen {
        language: a.language.clone(),
        translate: a.translate,
    };
    for f in &a.files {
        let named = |m: ws_runtime::Error| e(format!("{}: {m}", f.display()));
        let sound = Sound::from_bytes(&std::fs::read(f)?).map_err(named)?;
        let began = std::time::Instant::now();
        let mut n = 0;
        let t = model
            .transcribe(&sound, &how, &mut |s| {
                n += 1;
                let text = s.text.trim();
                match a.format.as_str() {
                    "segments" => {
                        println!("[{} → {}] {text}", clock(s.start, '.'), clock(s.end, '.'))
                    }
                    "srt" => print!("{}", caption(n, s, ',')),
                    _ => {}
                }
            })
            .map_err(named)?;
        match a.format.as_str() {
            "text" => println!("{}", t.text),
            "json" => println!("{}", serde_json::to_string(&t)?),
            _ => {}
        }
        let took = began.elapsed().as_secs_f64();
        eprintln!(
            "{}: {:.1} s of sound in {took:.1} s{}",
            f.display(),
            sound.seconds(),
            t.language
                .map_or(String::new(), |l| format!(", language {l}"))
        );
    }
    Ok(())
}
