//! Compares tokenization with llama.cpp's reference vocabularies: `vocab_check DIR`, where DIR holds
//! `ggml-vocab-NAME.gguf` with `.inp` (texts) and `.out` (token ids) beside it (`scripts/verify_tokenizers.py` fetches them).

use ws_runtime::{Tokenizer, gguf::parse_header};

fn main() {
    let dir = std::env::args().nth(1).expect("a directory");
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .expect("a readable directory")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    files.sort();
    let mut failed = false;
    for f in files {
        let name = f
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let side = |e: &str| std::fs::read_to_string(format!("{}.{e}", f.display()));
        let (Ok(texts), Ok(ids)) = (side("inp"), side("out")) else {
            continue;
        };
        let bytes = std::fs::read(&f).expect("readable");
        let t = match parse_header(&bytes).and_then(|h| Tokenizer::from_gguf(&h)) {
            Ok(t) => t,
            Err(e) => {
                println!("{name:<28} not supported: {e}");
                continue;
            }
        };
        let texts: Vec<&str> = texts.split("\n__ggml_vocab_test__\n").collect();
        let mut wrong = 0;
        for (text, want) in texts.iter().zip(ids.lines()) {
            let want: Vec<u32> = want
                .split_whitespace()
                .filter_map(|x| x.parse().ok())
                .collect();
            let got = t.encode(text);
            if got != want {
                wrong += 1;
                if wrong == 1 {
                    println!("  {text:?}\n    want {want:?}\n    got  {got:?}");
                }
            }
        }
        failed |= wrong > 0;
        println!(
            "{name:<28} {} of {} texts give the same tokens",
            texts.len() - wrong,
            texts.len()
        );
    }
    std::process::exit(i32::from(failed));
}
