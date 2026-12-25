//! A tiny random Whisper checkpoint through the store: it loads, writes under the time rules, and does not depend on the
//! number of threads. Real checkpoints are compared with transformers by scripts/verify_whisper.py.

use std::sync::Arc;

use ws_core::builder::{ImportOptions, import_path};
use ws_core::format::testing::{StTensor, safetensors};
use ws_provider::{ProviderConfig, WeightProvider};
use ws_runtime::Tokenizer;
use ws_runtime::loader::LoadOptions;
use ws_runtime::speech::{Listen, RATE, Sound, SpeechConfig, is_speech, load_speech};

const DIM: u64 = 32;

fn checkpoint(dir: &std::path::Path) {
    let times: Vec<String> = (0..=1500)
        .map(|i| format!("<|{:.2}|>", i as f64 * 0.02))
        .collect();
    let mut specials = vec![
        "<|endoftext|>",
        "<|startoftranscript|>",
        "<|en|>",
        "<|es|>",
        "<|translate|>",
        "<|transcribe|>",
        "<|nospeech|>",
        "<|notimestamps|>",
    ];
    specials.extend(times.iter().map(String::as_str));
    let tok = Tokenizer::train(
        &"a small house by the sea ".repeat(20),
        280 + 1509,
        &specials,
    )
    .unwrap();
    let vocab = tok.vocab_size() as u64;
    assert_eq!(
        tok.token_id("<|0.00|>").unwrap(),
        tok.token_id("<|notimestamps|>").unwrap() + 1
    );
    let mut s = 1u64;
    let mut floats = |n: u64| -> Vec<u8> {
        (0..n)
            .flat_map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.4).to_le_bytes()
            })
            .collect()
    };
    let mut names: Vec<(String, Vec<u64>)> = vec![
        ("model.encoder.conv1.weight".into(), vec![DIM, 80, 3]),
        ("model.encoder.conv1.bias".into(), vec![DIM]),
        ("model.encoder.conv2.weight".into(), vec![DIM, DIM, 3]),
        ("model.encoder.conv2.bias".into(), vec![DIM]),
        (
            "model.encoder.embed_positions.weight".into(),
            vec![1500, DIM],
        ),
        ("model.decoder.embed_positions.weight".into(), vec![40, DIM]),
        ("model.decoder.embed_tokens.weight".into(), vec![vocab, DIM]),
    ];
    for side in ["encoder", "decoder"] {
        let at = format!("model.{side}.layers.0");
        let mut norms = vec![
            format!("model.{side}.layer_norm"),
            format!("{at}.self_attn_layer_norm"),
            format!("{at}.final_layer_norm"),
        ];
        let mut attention = vec!["self_attn"];
        if side == "decoder" {
            attention.push("encoder_attn");
            norms.push(format!("{at}.encoder_attn_layer_norm"));
        }
        for a in attention {
            for p in ["q", "k", "v", "out"] {
                names.push((format!("{at}.{a}.{p}_proj.weight"), vec![DIM, DIM]));
                if p != "k" {
                    names.push((format!("{at}.{a}.{p}_proj.bias"), vec![DIM]));
                }
            }
        }
        for n in norms {
            names.push((format!("{n}.weight"), vec![DIM]));
            names.push((format!("{n}.bias"), vec![DIM]));
        }
        names.push((format!("{at}.fc1.weight"), vec![48, DIM]));
        names.push((format!("{at}.fc1.bias"), vec![48]));
        names.push((format!("{at}.fc2.weight"), vec![DIM, 48]));
        names.push((format!("{at}.fc2.bias"), vec![DIM]));
    }
    let tensors: Vec<StTensor> = names
        .iter()
        .map(|(n, shape)| StTensor {
            name: n,
            dtype: "F32",
            shape: shape.clone(),
            data: floats(shape.iter().product()),
        })
        .collect();
    std::fs::write(dir.join("model.safetensors"), safetensors(&tensors, &[])).unwrap();
    std::fs::write(dir.join("tokenizer.json"), tok.to_hf_json()).unwrap();
    std::fs::write(dir.join("config.json"), config(vocab)).unwrap();
    let lang = |l: &str| tok.token_id(&format!("<|{l}|>")).unwrap();
    std::fs::write(
        dir.join("generation_config.json"),
        format!(
            r#"{{"lang_to_id":{{"<|en|>":{},"<|es|>":{}}},"is_multilingual":true,"max_initial_timestamp_index":50,"suppress_tokens":[1,4000000000]}}"#,
            lang("en"),
            lang("es")
        ),
    )
    .unwrap();
}

fn config(vocab: u64) -> String {
    format!(
        r#"{{"model_type":"whisper","num_mel_bins":80,"d_model":{DIM},"vocab_size":{vocab},"encoder_layers":1,"encoder_attention_heads":4,"encoder_ffn_dim":48,"decoder_layers":1,"decoder_attention_heads":2,"decoder_ffn_dim":48,"max_target_positions":40,"max_source_positions":1500}}"#
    )
}

#[tokio::test]
async fn a_checkpoint_from_the_store_transcribes_the_same_on_any_number_of_threads() {
    let home = tempfile::tempdir().unwrap();
    let dir = home.path().join("m");
    std::fs::create_dir_all(&dir).unwrap();
    checkpoint(&dir);
    let store = ws_store::ObjectStore::open(home.path().join("store")).unwrap();
    let opts = ImportOptions {
        name: "w".into(),
        revision: "1".into(),
        license: None,
        source: None,
        created_unix: 1,
        base: None,
    };
    let mut sink = ws_store::StoreSink(&store);
    let imp = import_path(&dir, &opts, &mut sink).unwrap();
    let p = WeightProvider::new(
        imp.manifest,
        ws_store::local_sources(&store).unwrap(),
        Some(store.clone()),
        ProviderConfig::default(),
    )
    .unwrap();
    assert!(is_speech(&p));
    // 31 seconds: two windows
    let sound = Arc::new(Sound(
        (0..RATE * 31)
            .map(|i| ((i as f32 * 0.05).sin() * (i as f32 * 0.0007).cos()) * 0.3)
            .collect(),
    ));
    let mut seen = Vec::new();
    for threads in [1, 3] {
        let m = load_speech(
            &p,
            &LoadOptions {
                prepack: false,
                quantize: None,
                threads,
                adapter: None,
            },
        )
        .await
        .unwrap();
        let mut heard = Vec::new();
        let t = m
            .transcribe(&sound, &Listen::default(), &mut |s| heard.push(s.clone()))
            .unwrap();
        assert_eq!(heard, t.segments);
        assert!(matches!(t.language.as_deref(), Some("en" | "es")));
        for s in &t.segments {
            assert!(
                s.start <= s.end && s.end <= 60.0 && !s.tokens.contains(&1),
                "{s:?}"
            );
        }
        seen.push(t);
        let how = |language: Option<&str>| Listen {
            language: language.map(String::from),
            translate: true,
        };
        let short = Sound(sound.0[..RATE].to_vec());
        assert_eq!(
            m.transcribe(&short, &how(Some("es")), &mut |_| {})
                .unwrap()
                .language
                .as_deref(),
            Some("es")
        );
        assert!(m.transcribe(&short, &how(Some("xx")), &mut |_| {}).is_err());
        assert!(
            m.transcribe(&Sound(Vec::new()), &how(None), &mut |_| {})
                .unwrap()
                .segments
                .is_empty()
        );
    }
    assert_eq!(seen[0], seen[1]);
}

/// A 16-bit WAV file of one second.
fn wav() -> Vec<u8> {
    let data: Vec<u8> = (0..RATE)
        .flat_map(|i| (((i as f32 * 0.05).sin() * 9000.0) as i16).to_le_bytes())
        .collect();
    let mut w = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
    w.extend(16u32.to_le_bytes());
    w.extend([1, 0, 1, 0]);
    w.extend((RATE as u32).to_le_bytes());
    w.extend((RATE as u32 * 2).to_le_bytes());
    w.extend([2, 0, 16, 0]);
    w.extend(b"data");
    w.extend((data.len() as u32).to_le_bytes());
    w.extend(data);
    w
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn recordings_are_transcribed_over_http_as_the_openai_service_does() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use ws_runtime::speech_server::{SpeechServer, SpeechServerConfig, serve};
    let home = tempfile::tempdir().unwrap();
    let dir = home.path().join("m");
    std::fs::create_dir_all(&dir).unwrap();
    checkpoint(&dir);
    let store = ws_store::ObjectStore::open(home.path().join("store")).unwrap();
    let opts = ImportOptions {
        name: "w".into(),
        revision: "1".into(),
        license: None,
        source: None,
        created_unix: 1,
        base: None,
    };
    let m = import_path(&dir, &opts, &mut ws_store::StoreSink(&store))
        .unwrap()
        .manifest;
    let sources = ws_store::local_sources(&store).unwrap();
    let p = WeightProvider::new(m, sources, Some(store), ProviderConfig::default()).unwrap();
    let model = Arc::new(load_speech(&p, &LoadOptions::default()).await.unwrap());
    let want = model
        .transcribe(
            &Sound::from_bytes(&wav()).unwrap(),
            &Listen {
                language: Some("es".into()),
                translate: false,
            },
            &mut |_| {},
        )
        .unwrap();
    let cfg = SpeechServerConfig {
        model_name: "w".into(),
        api_key: Some("k".into()),
        ..Default::default()
    };
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    tokio::spawn(serve(
        l,
        SpeechServer::new(model, cfg),
        std::future::pending(),
    ));
    let ask = |path: &str, key: &str, fields: &[(&str, &[u8])]| {
        let mut body = Vec::new();
        for (name, v) in fields {
            body.extend(
                format!("--B\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n").bytes(),
            );
            body.extend(*v);
            body.extend(b"\r\n");
        }
        body.extend(b"--B--\r\n");
        let mut raw = format!(
            "POST {path} HTTP/1.1\r\nhost: x\r\nauthorization: Bearer {key}\r\ncontent-type: multipart/form-data; boundary=B\r\ncontent-length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        raw.extend(body);
        async move {
            let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
            s.write_all(&raw).await.unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).await.unwrap();
            let (head, body) = out.split_once("\r\n\r\n").unwrap();
            (
                head.split(' ').nth(1).unwrap().parse::<u16>().unwrap(),
                body.to_string(),
            )
        }
    };
    let at = "/v1/audio/transcriptions";
    let sound = wav();
    let es: (&str, &[u8]) = ("language", b"es");
    let (st, b) = ask(at, "k", &[("file", &sound), ("model", b"whisper-1"), es]).await;
    assert_eq!(st, 200, "{b}");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&b).unwrap()["text"],
        want.text.as_str()
    );
    let (_, b) = ask(
        at,
        "k",
        &[("file", &sound), es, ("response_format", b"verbose_json")],
    )
    .await;
    let v: serde_json::Value = serde_json::from_str(&b).unwrap();
    assert_eq!(
        (&v["language"], &v["duration"]),
        (&"es".into(), &1.0.into())
    );
    assert_eq!(v["segments"].as_array().unwrap().len(), want.segments.len());
    let (_, b) = ask(
        at,
        "k",
        &[("file", &sound), es, ("response_format", b"vtt")],
    )
    .await;
    assert!(b.starts_with("WEBVTT\n\n"), "{b}");
    assert_eq!(
        ask("/v1/audio/translations", "k", &[("file", &sound)])
            .await
            .0,
        200
    );
    for (fields, status, key) in [
        (vec![("model", &b"w"[..])], 400, "k"),
        (vec![("file", &b"not a sound at all"[..])], 400, "k"),
        (
            vec![("file", &sound[..]), ("response_format", b"docx")],
            400,
            "k",
        ),
        (vec![("file", &sound[..]), ("language", b"xx")], 400, "k"),
        (vec![("file", &sound[..])], 401, "wrong"),
    ] {
        let (st, b) = ask(at, key, &fields).await;
        assert_eq!(st, status, "{b}");
        assert!(b.contains("\"error\""), "{b}");
    }
    assert_eq!(ask("/v1/chat/completions", "k", &[]).await.0, 404);
}

#[test]
fn unusable_configs_are_errors() {
    let ok = config(500);
    assert!(SpeechConfig::from_hf_json(&ok).is_ok());
    for (a, b) in [
        ("whisper", "llama"),
        ("\"num_mel_bins\":80", "\"num_mel_bins\":0"),
        ("encoder_attention_heads\":4", "encoder_attention_heads\":5"),
        (
            "\"max_source_positions\":1500",
            "\"max_source_positions\":750",
        ),
        ("\"d_model\":32", "\"d_model\":99999999"),
    ] {
        assert!(
            SpeechConfig::from_hf_json(&ok.replacen(a, b, 1)).is_err(),
            "{b}"
        );
    }
}
