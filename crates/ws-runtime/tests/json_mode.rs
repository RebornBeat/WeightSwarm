//! JSON-constrained decoding end to end: whatever the (random) model prefers,
//! the output is always a valid JSON prefix and a finished one parses.

use std::sync::{Arc, Mutex};
use ws_runtime::batch::{BatchConfig, BatchEngine, Ev, Finish, Request, Sent, Sink};
use ws_runtime::json::{JsonConstraint, JsonState};
use ws_runtime::loader::Scheme;
use ws_runtime::testing::{random_tensors, tiny_config};
use ws_runtime::{Config, GenParams, SamplerConfig, Tokenizer};

#[derive(Clone, Default)]
struct Collect(Arc<Mutex<Vec<Ev>>>);
impl Sink for Collect {
    fn ready(&self) -> bool {
        true
    }
    fn send(&mut self, ev: Ev) -> Sent {
        self.0.lock().unwrap().push(ev);
        Sent::Ok
    }
}

fn tokenizer() -> Arc<Tokenizer> {
    let corpus = r#"{"name": "Ada", "age": 36, "tags": ["a", "b"], "ok": true, "none": null, "nested": {"x": 1.5, "y": [1, 2, 3]}} "#.repeat(40);
    Arc::new(Tokenizer::train(&corpus, 330, &["<|endoftext|>"]).unwrap())
}

#[test]
fn constrained_generation_always_yields_valid_json_prefixes_and_finished_documents_parse() {
    let tok = tokenizer();
    let cfg = Config {
        vocab: tok.vocab_size(),
        ..tiny_config()
    };
    let model = Arc::new(random_tensors(&cfg, 77, Scheme::Hf).model(None, 1));
    let texts = Arc::new(tok.token_texts());
    let (mut finished_docs, mut runs) = (0, 0);
    for seed in 0..24u64 {
        for temperature in [0.0f32, 1.0] {
            let out = Collect::default();
            let mut be = BatchEngine::new(model.clone(), BatchConfig::default());
            be.submit(Request {
                prompt: tok.encode("Reply with JSON: "),
                params: GenParams {
                    max_new: 300,
                    stop: vec![],
                },
                sampler: SamplerConfig {
                    temperature,
                    top_k: 0,
                    top_p: 1.0,
                    repetition_penalty: 1.0,
                    seed,
                },
                sink: Box::new(out.clone()),
                constraint: Some(Box::new(JsonConstraint::new(texts.clone(), true))),
                meta: Default::default(),
            });
            be.run_to_completion();
            let events = out.0.lock().unwrap().clone();
            let ids: Vec<u32> = events
                .iter()
                .filter_map(|e| if let Ev::Token(t) = e { Some(*t) } else { None })
                .collect();
            let text = tok.decode(&ids);
            runs += 1;
            assert!(
                JsonState::object_or_array().accepts(&text),
                "seed {seed} temp {temperature}: not a valid JSON prefix: {text:?}"
            );
            let done = events
                .iter()
                .find_map(|e| if let Ev::Done(f) = e { Some(*f) } else { None });
            assert!(
                !events.iter().any(|e| matches!(e, Ev::Failed(_))),
                "{events:?}"
            );
            if done == Some(Finish::Stop) {
                // grammatically complete; a random model may write a number too large for f64, which
                // serde_json refuses on range (not syntax) grounds
                let mut st = JsonState::object_or_array();
                assert!(st.advance(&text) && st.is_complete(), "{text:?}");
                match serde_json::from_str::<serde_json::Value>(&text) {
                    Ok(v) => assert!(v.is_object() || v.is_array()),
                    Err(e) => assert!(
                        e.to_string().contains("number out of range"),
                        "finished but does not parse ({e}): {text:?}"
                    ),
                }
                finished_docs += 1;
            }
        }
    }
    assert!(
        finished_docs >= 6,
        "only {finished_docs} of {runs} constrained runs finished a document"
    );
}

#[test]
fn unconstrained_requests_are_unaffected_by_constrained_neighbours() {
    let tok = tokenizer();
    let cfg = Config {
        vocab: tok.vocab_size(),
        ..tiny_config()
    };
    let model = Arc::new(random_tensors(&cfg, 78, Scheme::Hf).model(None, 1));
    let texts = Arc::new(tok.token_texts());
    let prompt = tok.encode("plain request");
    let (free, json) = (Collect::default(), Collect::default());
    let mut be = BatchEngine::new(model.clone(), BatchConfig::default());
    be.submit(Request {
        prompt: prompt.clone(),
        params: GenParams {
            max_new: 20,
            stop: vec![],
        },
        sampler: SamplerConfig::greedy(),
        sink: Box::new(free.clone()),
        constraint: None,
        meta: Default::default(),
    });
    be.submit(Request {
        prompt: prompt.clone(),
        params: GenParams {
            max_new: 20,
            stop: vec![],
        },
        sampler: SamplerConfig::greedy(),
        sink: Box::new(json.clone()),
        constraint: Some(Box::new(JsonConstraint::new(texts, true))),
        meta: Default::default(),
    });
    be.run_to_completion();
    let alone = {
        let out = Collect::default();
        let mut be = BatchEngine::new(model, BatchConfig::default());
        be.submit(Request {
            prompt,
            params: GenParams {
                max_new: 20,
                stop: vec![],
            },
            sampler: SamplerConfig::greedy(),
            sink: Box::new(out.clone()),
            constraint: None,
            meta: Default::default(),
        });
        be.run_to_completion();
        out
    };
    let toks = |c: &Collect| {
        c.0.lock()
            .unwrap()
            .iter()
            .filter_map(|e| if let Ev::Token(t) = e { Some(*t) } else { None })
            .collect::<Vec<_>>()
    };
    assert_eq!(toks(&free), toks(&alone));
    assert_ne!(
        toks(&free),
        toks(&json),
        "the constraint changed what the other request produced"
    );
}

#[test]
fn token_texts_cover_byte_level_and_sentencepiece_vocabularies() {
    let tok = tokenizer();
    let texts = tok.token_texts();
    assert_eq!(texts.len(), tok.vocab_size());
    let brace = tok.encode("{");
    assert_eq!(texts[brace[0] as usize].as_deref(), Some("{"));
    let eot = tok.token_id("<|endoftext|>").unwrap();
    assert_eq!(
        texts[eot as usize], None,
        "special tokens are never allowed inside JSON"
    );
    // a continuation byte of a multi-byte character is not text on its own
    assert!(
        texts.iter().any(|t| t.is_none()),
        "partial UTF-8 byte tokens are excluded"
    );
}
