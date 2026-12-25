//! Several models behind one address: routing, eviction within a memory budget, early loading, adapters, cascades.

use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use ws_core::ObjectId;
use ws_runtime::fleet::{CascadeConfig, Fleet, FleetConfig, Spec, serve};
use ws_runtime::loader::{Scheme, adapt};
use ws_runtime::lora::{Adapter, Lora};
use ws_runtime::server::{Server, ServerConfig};
use ws_runtime::testing::{random_tensors, tiny_config};
use ws_runtime::{Config, Engine, GenParams, KvFormat, Model, Sampler, SamplerConfig, Tokenizer};

fn tok() -> Arc<Tokenizer> {
    let text = "the quick brown fox jumps over the lazy dog. ".repeat(20);
    Arc::new(Tokenizer::train(&text, 300, &[]).unwrap())
}

fn cfg() -> Config {
    Config {
        vocab: 300,
        max_seq: 256,
        ..tiny_config()
    }
}

fn model(seed: u64) -> Arc<Model> {
    Arc::new(random_tensors(&cfg(), seed, Scheme::Hf).model(None, 1))
}

/// A spec of 100 "bytes" whose loads are counted.
fn spec(name: &str, seed: u64, loads: Arc<AtomicUsize>) -> Spec {
    let n = name.to_string();
    Spec {
        name: name.into(),
        bytes: 100,
        adapter: None,
        load: Arc::new(move |_| {
            let (n, loads) = (n.clone(), loads.clone());
            Box::pin(async move {
                loads.fetch_add(1, Ordering::SeqCst);
                Ok(Server::new(
                    model(seed),
                    tok(),
                    ServerConfig {
                        model_name: n,
                        ..Default::default()
                    },
                ))
            })
        }),
    }
}

async fn start(specs: Vec<Spec>, cfg: FleetConfig) -> (std::net::SocketAddr, Arc<Fleet>) {
    let fleet = Fleet::new(specs, cfg).unwrap();
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    tokio::spawn(serve(l, fleet.clone(), std::future::pending()));
    (addr, fleet)
}

async fn call(addr: std::net::SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let raw = format!(
        "{method} {path} HTTP/1.1\r\nhost: x\r\ncontent-length: {}\r\n\r\n{body}",
        body.len()
    );
    s.write_all(raw.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    tokio::time::timeout(Duration::from_secs(60), s.read_to_end(&mut buf))
        .await
        .expect("answered")
        .unwrap();
    let t = String::from_utf8_lossy(&buf).to_string();
    let (h, b) = t.split_once("\r\n\r\n").unwrap();
    (h.split(' ').nth(1).unwrap().parse().unwrap(), b.to_string())
}

async fn complete(addr: std::net::SocketAddr, model: &str) -> Value {
    let body = json!({"model": model, "prompt": "the quick", "max_tokens": 12, "temperature": 0});
    let (st, b) = call(addr, "POST", "/v1/completions", &body.to_string()).await;
    assert_eq!(st, 200, "{b}");
    serde_json::from_str(&b).unwrap()
}

fn direct(m: Arc<Model>) -> String {
    let t = tok();
    let ids = Engine::new(m, KvFormat::F32)
        .generate(
            &t.encode_prompt("the quick"),
            &GenParams {
                max_new: 12,
                stop: t.eos.clone(),
            },
            &mut Sampler::new(SamplerConfig::greedy()),
        )
        .unwrap();
    t.decode(&ids)
}

#[tokio::test(flavor = "multi_thread")]
async fn requests_reach_the_model_they_name_and_the_budget_holds() {
    let loads = Arc::new(AtomicUsize::new(0));
    let (addr, fleet) = start(
        vec![
            spec("a", 1, loads.clone()),
            spec("b", 2, loads.clone()),
            spec("c", 3, loads.clone()),
        ],
        FleetConfig {
            memory: 200,
            prewarm: false,
            ..Default::default()
        },
    )
    .await;
    assert!(
        fleet.loaded().is_empty(),
        "nothing loads before it is asked for"
    );
    for (name, seed) in [("a", 1), ("b", 2), ("a", 1), ("a", 1)] {
        let v = complete(addr, name).await;
        assert_eq!(v["model"], name);
        assert_eq!(v["choices"][0]["text"], direct(model(seed)).as_str());
    }
    assert_eq!(loads.load(Ordering::SeqCst), 2, "loaded models are kept");
    // c does not fit beside both: the less used one goes
    let v = complete(addr, "c").await;
    assert_eq!(v["choices"][0]["text"], direct(model(3)).as_str());
    assert_eq!(fleet.loaded(), ["a", "c"]);
    assert_eq!(fleet.counters().evictions, 1);
    // no name: the first model
    let (st, b) = call(
        addr,
        "POST",
        "/v1/completions",
        r#"{"prompt":"the","max_tokens":2}"#,
    )
    .await;
    assert_eq!(st, 200);
    assert_eq!(serde_json::from_str::<Value>(&b).unwrap()["model"], "a");
    let (st, b) = call(
        addr,
        "POST",
        "/v1/completions",
        r#"{"model":"zz","prompt":"the"}"#,
    )
    .await;
    assert_eq!(st, 404, "{b}");
    // and in Ollama's language
    let ask = r#"{"model":"c:latest","prompt":"the","raw":true,"stream":false,"options":{"num_predict":2}}"#;
    let (st, b) = call(addr, "POST", "/api/generate", ask).await;
    assert_eq!(st, 200, "{b}");
    assert_eq!(
        serde_json::from_str::<Value>(&b).unwrap()["model"],
        "c:latest"
    );
    let (st, b) = call(
        addr,
        "POST",
        "/api/generate",
        r#"{"model":"zz","prompt":"the"}"#,
    )
    .await;
    assert_eq!(
        (
            st,
            serde_json::from_str::<Value>(&b).unwrap()["error"].is_string()
        ),
        (404, true)
    );
    let (_, b) = call(addr, "GET", "/api/tags", "").await;
    assert_eq!(
        serde_json::from_str::<Value>(&b).unwrap()["models"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    let (_, b) = call(addr, "GET", "/v1/models", "").await;
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["data"].as_array().unwrap().len(), 3);
    assert_eq!(v["data"][1]["loaded"], false);
    let (_, b) = call(addr, "GET", "/metrics/prometheus", "").await;
    assert!(
        b.contains("weightswarm_requests_total{model=\"a\"} 4"),
        "{b}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn simultaneous_requests_load_a_model_once_and_a_busy_model_is_not_cut_off() {
    let loads = Arc::new(AtomicUsize::new(0));
    let (addr, fleet) = start(
        vec![spec("a", 1, loads.clone()), spec("b", 2, loads.clone())],
        FleetConfig {
            memory: 100,
            prewarm: false,
            ..Default::default()
        },
    )
    .await;
    let same = futures::future::join_all((0..4).map(|_| complete(addr, "a"))).await;
    assert!(same.iter().all(|v| v["choices"] == same[0]["choices"]));
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    // both models at once with room for one: every answer is still right
    let mixed = futures::future::join_all(
        (0..6)
            .map(|i| async move { (i, complete(addr, if i % 2 == 0 { "a" } else { "b" }).await) }),
    )
    .await;
    let want = [direct(model(1)), direct(model(2))];
    for (i, v) in mixed {
        assert_eq!(v["choices"][0]["text"], want[i % 2].as_str());
    }
    assert_eq!(fleet.loaded().len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_learned_sequence_loads_the_next_model_before_it_is_asked_for() {
    let loads = Arc::new(AtomicUsize::new(0));
    let slow = |name: &str, seed| {
        let mut s = spec(name, seed, loads.clone());
        let inner = s.load.clone();
        s.load = Arc::new(move |b| {
            let f = inner(b);
            Box::pin(async move {
                tokio::time::sleep(Duration::from_millis(30)).await;
                f.await
            })
        });
        s
    };
    // router, coder, router, coder... then two others push the coder out
    let (addr, fleet) = start(
        vec![slow("router", 1), slow("coder", 2), slow("x", 3)],
        FleetConfig {
            memory: 200,
            ..Default::default()
        },
    )
    .await;
    for _ in 0..5 {
        complete(addr, "router").await;
        tokio::time::sleep(Duration::from_millis(40)).await;
        complete(addr, "coder").await;
    }
    assert_eq!(fleet.counters().prewarmed, 0, "both were loaded all along");
    complete(addr, "x").await;
    let before = fleet.loaded();
    assert_eq!(before.len(), 2);
    assert!(before.contains(&"x".to_string()));
    // an early load never displaces a loaded model, so nothing more happens while memory is full
    complete(addr, &before[0]).await;
    assert_eq!(fleet.counters().prewarmed, 0);

    let (addr, fleet) = start(
        vec![slow("router", 1), slow("coder", 2), slow("x", 3)],
        FleetConfig {
            memory: 300,
            ..Default::default()
        },
    )
    .await;
    for _ in 0..4 {
        fleet.get("router").await.unwrap();
        complete(addr, "router").await;
        tokio::time::sleep(Duration::from_millis(40)).await;
        complete(addr, "coder").await;
    }
    fleet.unload("coder").await;
    complete(addr, "router").await;
    tokio::time::timeout(Duration::from_secs(10), async {
        while !fleet.loaded().contains(&"coder".to_string()) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the coder is loaded without a request");
    complete(addr, "coder").await;
    let c = fleet.counters();
    assert_eq!((c.prewarmed, c.prewarm_hits), (1, 1));
}

fn lora(m: &Model, seed: u64) -> Adapter {
    let mut s = seed;
    let mut r = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / 16777216.0 - 0.5) * 0.8
            })
            .collect()
    };
    let l = m.layer(0).unwrap();
    let (rows, cols) = (l.wq.rows(), l.wq.cols());
    let up = Lora::new(r(2 * cols), r(rows * 2), 2, rows, cols, 1.0).unwrap();
    Adapter {
        updates: HashMap::from([("model.layers.0.self_attn.q_proj.weight".to_string(), up)]),
        rank: 2,
        scale: 1.0,
        merge: false,
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn adapters_share_the_base_and_each_answers_as_if_loaded_alone() {
    let base = model(1);
    let mut specs = vec![spec("base", 1, Arc::default())];
    let mut want = vec![("base".to_string(), direct(base.clone()))];
    for seed in [7u64, 8] {
        let ad = Arc::new(lora(&base, seed));
        let name = format!("base:{seed}");
        want.push((
            name.clone(),
            direct(Arc::new(adapt(&base, Scheme::Hf, &ad).unwrap())),
        ));
        let n = name.clone();
        specs.push(Spec {
            bytes: ad.bytes() as u64,
            adapter: Some((
                "base".into(),
                ws_workflow::adapters::Adapter {
                    id: name.clone(),
                    base: ObjectId::of(b"base"),
                    rank: 2,
                    target_modules: BTreeSet::from(["q_proj".to_string()]),
                    bytes: ad.bytes() as u64,
                },
            )),
            name,
            load: Arc::new(move |b| {
                let (ad, n) = (ad.clone(), n.clone());
                Box::pin(async move {
                    b.expect("a base")
                        .variant(&n, |m| adapt(m, Scheme::Hf, &ad))
                        .map_err(|e| e.to_string())
                })
            }),
        });
    }
    assert!(
        want[0].1 != want[1].1 && want[1].1 != want[2].1,
        "the adapters change the output"
    );
    let (addr, fleet) = start(specs, FleetConfig::default()).await;
    let got = futures::future::join_all(want.iter().map(|(n, _)| complete(addr, n))).await;
    for ((n, w), v) in want.iter().zip(&got) {
        assert_eq!(v["choices"][0]["text"], w.as_str(), "{n}");
        assert_eq!(v["model"], n.as_str());
    }
    assert_eq!(fleet.loaded().len(), 3);
}

#[test]
fn a_variant_equals_an_adapter_loaded_the_ordinary_way_and_rejects_strangers() {
    let t = random_tensors(&cfg(), 1, Scheme::Hf);
    for q in [None, Some(ws_quant::Format::Q8_0)] {
        let base = t.model(q, 2);
        let ad = lora(&base, 9);
        let v = adapt(&base, Scheme::Hf, &ad).unwrap();
        let mut plain = t.model(q, 2);
        // the ordinary way: the update sits on the layer's own matrix
        let mut layers = Vec::new();
        for i in 0..plain.cfg.layers {
            layers.push(plain.layer(i).unwrap());
        }
        plain.source = Box::new(Swap(layers, ad.clone()));
        let (mut a, mut b) = (
            ws_runtime::kv::KvCache::new(&base.cfg, KvFormat::F32),
            ws_runtime::kv::KvCache::new(&base.cfg, KvFormat::F32),
        );
        let ids = [3u32, 9, 27, 81, 5, 44, 12, 7, 99];
        let want = ws_runtime::model::Want::All;
        assert_eq!(
            v.forward(&ids, &mut a, want).unwrap(),
            plain.forward(&ids, &mut b, want).unwrap()
        );
        assert!(
            v.bytes() < base.bytes() + ad.bytes() + 1,
            "weights are shared, not copied"
        );
    }
    let base = t.model(None, 1);
    let mut ad = lora(&base, 9);
    let l = ad.updates.values().next().unwrap().clone();
    ad.updates
        .insert("model.layers.0.self_attn.zz.weight".into(), l);
    let e = adapt(&base, Scheme::Hf, &ad).err().expect("unknown target");
    assert!(e.to_string().contains("name no matrix"), "{e}");
}

/// Layer 0's query matrix replaced by an adapted deep copy.
struct Swap(Vec<Arc<ws_runtime::model::Layer>>, Adapter);

impl ws_runtime::model::LayerSource for Swap {
    fn count(&self) -> usize {
        self.0.len()
    }
    fn get(&self, i: usize) -> ws_runtime::Result<Arc<ws_runtime::model::Layer>> {
        if i > 0 {
            return Ok(self.0[i].clone());
        }
        let b = &self.0[0];
        let ws_runtime::model::Ffn::Dense { gate, up, down } = &b.ffn else {
            unreachable!()
        };
        Ok(Arc::new(ws_runtime::model::Layer {
            attn_norm: b.attn_norm.clone(),
            wq: ws_runtime::Matrix::Adapted {
                base: Box::new(b.wq.clone()),
                lora: Box::new(self.1.updates.values().next().unwrap().clone()),
            },
            wk: b.wk.clone(),
            wv: b.wv.clone(),
            wo: b.wo.clone(),
            ffn_norm: b.ffn_norm.clone(),
            attn_norm_bias: None,
            ffn_norm_bias: None,
            bo: None,
            b_up: None,
            b_down: None,
            ffn: ws_runtime::model::Ffn::Dense {
                gate: gate.clone(),
                up: up.clone(),
                down: down.clone(),
            },
            post_attn_norm: None,
            post_ffn_norm: None,
            q_norm: None,
            k_norm: None,
            q_norm_bias: None,
            k_norm_bias: None,
            bq: None,
            bk: None,
            bv: None,
            attn_gate: None,
            mla: None,
            sub_norms: None,
        }))
    }
    fn resident_bytes(&self) -> usize {
        0
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cascade_answers_small_when_sure_and_large_when_not() {
    let run = |threshold, check_every| async move {
        let (addr, fleet) = start(
            vec![
                spec("small", 1, Arc::default()),
                spec("large", 2, Arc::default()),
            ],
            FleetConfig {
                prewarm: false,
                cascade: Some(CascadeConfig {
                    name: "auto".into(),
                    small: "small".into(),
                    large: "large".into(),
                    threshold,
                    target_quality: 0.9,
                    check_every,
                }),
                ..Default::default()
            },
        )
        .await;
        (complete(addr, "auto").await, fleet, addr)
    };
    let (v, fleet, addr) = run(0.0, 0).await;
    assert_eq!(v["cascade"]["answered_by"], "small");
    assert_eq!(v["choices"][0]["text"], direct(model(1)).as_str());
    let sure = v["cascade"]["confidence"].as_f64().unwrap();
    assert!(sure > 0.0 && sure <= 1.0, "{sure}");
    assert_eq!(fleet.loaded(), ["small"], "the large model was not needed");
    let body = json!({"model": "auto", "prompt": "the quick", "max_tokens": 12, "temperature": 0, "stream": true});
    let (st, b) = call(addr, "POST", "/v1/completions", &body.to_string()).await;
    assert!(
        st == 200 && b.contains("answered_by") && b.ends_with("data: [DONE]\n\n\r\n0\r\n\r\n"),
        "{b}"
    );

    let (v, fleet, _) = run(1.1, 0).await;
    assert_eq!(v["cascade"]["answered_by"], "large");
    assert_eq!(v["choices"][0]["text"], direct(model(2)).as_str());
    assert_eq!(fleet.counters().cascade_large, 1);

    // a check asks the large model in the background
    let (v, fleet, _) = run(0.0, 1).await;
    assert_eq!(v["cascade"]["answered_by"], "small");
    tokio::time::timeout(Duration::from_secs(10), async {
        while fleet.loaded().len() < 2 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the large model was consulted");
}

#[test]
fn impossible_setups_are_refused() {
    let s = |n: &str| spec(n, 1, Arc::default());
    let e = |r: Result<Arc<Fleet>, String>| r.err().expect("refused");
    assert!(e(Fleet::new(vec![], FleetConfig::default())).contains("no models"));
    assert!(e(Fleet::new(vec![s("a"), s("a")], FleetConfig::default())).contains("two models"));
    let small = FleetConfig {
        memory: 50,
        ..Default::default()
    };
    assert!(e(Fleet::new(vec![s("a")], small)).contains("memory limit"));
}

#[tokio::test]
async fn a_declared_workflow_prepares_the_next_model_on_the_first_run_and_keeps_what_it_says() {
    let loads = Arc::new(AtomicUsize::new(0));
    let flow = ws_workflow::graph::Workflow::parse(
        r#"{"steps": [{"model": "router", "keep": true, "seconds": 5, "next": ["coder"]}, {"model": "coder", "next": ["x"]}, {"model": "x"}]}"#,
    )
    .unwrap();
    let specs = || {
        vec![
            spec("router", 1, loads.clone()),
            spec("coder", 2, loads.clone()),
            spec("x", 3, loads.clone()),
        ]
    };
    let config = |memory| FleetConfig {
        memory,
        workflow: Some(flow.clone()),
        ..Default::default()
    };
    let (addr, fleet) = start(specs(), config(200)).await;
    fleet.prepare().await.unwrap();
    assert_eq!(fleet.loaded(), ["router"]);
    // nothing was observed yet, and still the coder is on its way
    complete(addr, "router").await;
    tokio::time::timeout(Duration::from_secs(10), async {
        while !fleet.loaded().contains(&"coder".to_string()) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the coder is loaded without a request");
    // much used or not, the coder makes room and the router stays
    for _ in 0..4 {
        complete(addr, "coder").await;
    }
    complete(addr, "x").await;
    assert_eq!(fleet.loaded(), ["router", "x"]);
    assert!(Fleet::new(specs(), config(150)).is_err());
}
