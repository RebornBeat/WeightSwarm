//! Hostile-input tests: every parser that reads untrusted bytes (model files from the network,
//! tokenizer and config JSON, HTTP requests) must refuse bad input with an error — never panic,
//! hang or allocate without bound. Inputs are valid documents mutated at random, seeded for repeatability.

use std::panic::{AssertUnwindSafe, catch_unwind};
use ws_runtime::gguf::{Value, parse_header, writer};
use ws_runtime::{Config, Tokenizer};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

/// Flips, deletes, inserts and truncates bytes.
fn mutate(input: &[u8], r: &mut Rng) -> Vec<u8> {
    let mut v = input.to_vec();
    for _ in 0..1 + r.below(6) {
        if v.is_empty() {
            v.push(r.next() as u8);
            continue;
        }
        let at = r.below(v.len());
        match r.below(5) {
            0 => v[at] ^= 1 << r.below(8),
            1 => v[at] = r.next() as u8,
            2 => {
                v.remove(at);
            }
            3 => v.insert(at, r.next() as u8),
            _ => v.truncate(at.max(1)),
        }
    }
    v
}

fn never_panics<T>(what: &str, f: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| panic!("{what} panicked on hostile input"))
}

fn valid_gguf_header() -> Vec<u8> {
    let s = |x: &str| Value::Str(x.into());
    writer::write(
        &[
            ("general.architecture", s("llama")),
            ("llama.block_count", Value::U64(4)),
            ("llama.embedding_length", Value::U64(64)),
            ("llama.attention.head_count", Value::U64(8)),
            ("llama.attention.head_count_kv", Value::U64(2)),
            ("llama.feed_forward_length", Value::U64(128)),
            ("tokenizer.ggml.model", s("llama")),
            (
                "tokenizer.ggml.tokens",
                Value::Array(vec![s("<unk>"), s("▁a"), s("b")]),
            ),
            (
                "tokenizer.ggml.scores",
                Value::Array(vec![Value::F64(0.0), Value::F64(-1.0), Value::F64(-2.0)]),
            ),
            (
                "tokenizer.ggml.token_type",
                Value::Array(vec![Value::I64(2), Value::I64(1), Value::I64(1)]),
            ),
        ],
        &[],
    )
}

#[test]
fn gguf_headers_survive_random_corruption() {
    let good = valid_gguf_header();
    let mut r = Rng(0xC0FFEE);
    let mut accepted = 0;
    for _ in 0..4000 {
        let bad = mutate(&good, &mut r);
        let h = never_panics("parse_header", || parse_header(&bad));
        if let Ok(h) = h {
            accepted += 1;
            let _ = never_panics("header → config", || h.config(100));
            let _ = never_panics("header → tokenizer", || Tokenizer::from_gguf(&h));
        }
    }
    assert!(
        accepted > 100,
        "some mutations are harmless, which keeps the test honest ({accepted})"
    );
    // absurd declared sizes must be refused, not allocated
    let mut huge = good.clone();
    huge[8..16].copy_from_slice(&u64::MAX.to_le_bytes()); // tensor count
    huge[16..24].copy_from_slice(&u64::MAX.to_le_bytes()); // metadata count
    assert!(never_panics("huge counts", || parse_header(&huge)).is_err());
}

#[test]
fn config_and_tokenizer_json_survive_random_corruption() {
    let config = br#"{"model_type":"qwen2_moe","vocab_size":1000,"hidden_size":64,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"intermediate_size":128,"moe_intermediate_size":32,"num_experts":8,"num_experts_per_tok":2,"shared_expert_intermediate_size":64,"rope_scaling":{"rope_type":"linear","factor":2.0},"hidden_act":"silu"}"#;
    let tok = Tokenizer::train(&"the quick brown fox ".repeat(30), 300, &["<|e|>"])
        .unwrap()
        .to_hf_json()
        .into_bytes();
    let mut r = Rng(0xFACE);
    let (mut ok_cfg, mut ok_tok) = (0, 0);
    for _ in 0..3000 {
        let c = mutate(config, &mut r);
        if never_panics("Config::from_hf_json", || {
            Config::from_hf_json(&String::from_utf8_lossy(&c))
        })
        .is_ok()
        {
            ok_cfg += 1;
        }
        let t = mutate(&tok, &mut r);
        if let Ok(t) = never_panics("Tokenizer::from_hf_json", || {
            Tokenizer::from_hf_json(&String::from_utf8_lossy(&t))
        }) {
            ok_tok += 1;
            never_panics("encode/decode", || {
                t.decode(&t.encode("the quick brown fox \u{1F600} 123"))
            });
        }
    }
    assert!(ok_cfg > 50 && ok_tok > 10, "{ok_cfg} {ok_tok}");
    // a config that declares nonsense is refused with an error
    for bad in [
        r#"{"vocab_size":0,"hidden_size":0,"num_hidden_layers":0,"num_attention_heads":0,"intermediate_size":0}"#,
        r#"{"vocab_size":1,"hidden_size":3,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":1}"#,
        r#"{"model_type":"qwen2_moe","vocab_size":9,"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":8,"moe_intermediate_size":8,"num_experts":2,"num_experts_per_tok":9}"#,
    ] {
        assert!(
            never_panics("bad config", || Config::from_hf_json(bad)).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn text_of_any_shape_round_trips_through_every_tokenizer_kind() {
    let bpe = Tokenizer::train(
        &"the quick brown fox jumps over the lazy dog ".repeat(40),
        320,
        &["<|e|>"],
    )
    .unwrap();
    let mut r = Rng(7);
    for _ in 0..500 {
        let n = r.below(60);
        let text: String = (0..n)
            .map(|_| {
                char::from_u32(
                    [0x20, 0x41, 0x61, 0xE9, 0x4E2D, 0x1F600, 0x0A, 0x09, 0x30][r.below(9)]
                        + r.below(5) as u32,
                )
                .unwrap_or('?')
            })
            .collect();
        assert_eq!(bpe.decode(&bpe.encode(&text)), text, "{text:?}");
    }
}

#[test]
fn http_requests_of_every_malformed_kind_leave_the_server_healthy() {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .worker_threads(2)
        .build()
        .unwrap();
    rt.block_on(async {
        use std::sync::Arc;
        use ws_runtime::loader::Scheme;
        use ws_runtime::server::{Server, ServerConfig, serve};
        use ws_runtime::testing::{random_tensors, tiny_config};
        let tok = Arc::new(Tokenizer::train(&"hello world ".repeat(30), 280, &["<|endoftext|>"]).unwrap());
        let cfg = Config { vocab: tok.vocab_size(), ..tiny_config() };
        let model = Arc::new(random_tensors(&cfg, 2, Scheme::Hf).model(None, 1));
        let server = Server::new(model, tok, ServerConfig { read_timeout: std::time::Duration::from_millis(300), max_body_bytes: 4096, ..Default::default() });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(serve(listener, server, std::future::pending()));
        let good = b"POST /v1/completions HTTP/1.1\r\nhost: x\r\ncontent-length: 41\r\n\r\n{\"prompt\":\"hello\",\"max_tokens\":2,\"seed\":1}".to_vec();
        let mut r = Rng(99);
        let probes: Vec<Vec<u8>> = (0..300).map(|_| mutate(&good, &mut r)).chain([b"".to_vec(), vec![0u8; 20_000], b"GET / HTTP/1.1\r\n".to_vec(), b"\r\n\r\n".to_vec(), b"POST /v1/completions HTTP/1.1\r\ncontent-length: 99999999999999999999\r\n\r\n".to_vec()]).collect();
        let outcome = tokio::task::spawn_blocking(move || {
            for p in probes {
                if let Ok(mut s) = TcpStream::connect(addr) {
                    s.set_read_timeout(Some(std::time::Duration::from_secs(5))).ok();
                    let _ = s.write_all(&p);
                    let _ = s.shutdown(std::net::Shutdown::Write);
                    let mut sink = Vec::new();
                    let _ = s.read_to_end(&mut sink);
                }
            }
            let mut s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(std::time::Duration::from_secs(5))).ok();
            s.write_all(b"GET /health HTTP/1.1\r\nhost: x\r\n\r\n").unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).unwrap();
            out
        })
        .await
        .unwrap();
        assert!(outcome.starts_with("HTTP/1.1 200"), "the server must still answer after the abuse: {outcome}");
    });
}
