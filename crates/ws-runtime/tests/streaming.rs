//! Running a model whose layers do not all fit in memory: they stream from
//! the provider (and so, in production, from disk or the swarm) as needed.

use std::sync::Arc;
use std::time::{Duration, Instant};
use ws_core::builder::{ImportOptions, import_path};
use ws_provider::{ProviderConfig, WeightProvider};
use ws_runtime::batch::{BatchConfig, BatchEngine, Ev, Request, Sent, Sink};
use ws_runtime::loader::{LoadOptions, Scheme, load_model, load_streamed};
use ws_runtime::testing::{random_tensors, tiny_config};
use ws_runtime::{Config, Engine, GenParams, KvFormat, Sampler, SamplerConfig};
use ws_store::source::{ObjectSource, Tier};

/// Wraps a source and makes every fetch take `delay`, like a network.
struct Slow {
    inner: Arc<dyn ObjectSource>,
    delay: Duration,
}

#[async_trait::async_trait]
impl ObjectSource for Slow {
    fn name(&self) -> &str {
        "slow"
    }
    fn tier(&self) -> Tier {
        Tier::Lan
    }
    fn contains(&self, id: &ws_core::ObjectId) -> bool {
        self.inner.contains(id)
    }
    async fn fetch(
        &self,
        id: &ws_core::ObjectId,
        len: u32,
    ) -> ws_core::Result<Option<bytes::Bytes>> {
        tokio::time::sleep(self.delay).await;
        self.inner.fetch(id, len).await
    }
}

fn cfg() -> Config {
    Config {
        layers: 8,
        ..tiny_config()
    }
}

fn provider(delay: Duration) -> (WeightProvider, tempfile::TempDir) {
    let home = tempfile::tempdir().unwrap();
    let store = ws_store::ObjectStore::open(home.path().join("store")).unwrap();
    let dir = home.path().join("m");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("model.safetensors"),
        random_tensors(&cfg(), 5, Scheme::Hf).safetensors("F32"),
    )
    .unwrap();
    let mut sink = ws_store::StoreSink(&store);
    let opts = ImportOptions {
        name: "m".into(),
        revision: "1".into(),
        license: None,
        source: None,
        created_unix: 1,
        base: None,
    };
    let imp = import_path(&dir, &opts, &mut sink).unwrap();
    let sources: Vec<Arc<dyn ObjectSource>> = ws_store::local_sources(&store)
        .unwrap()
        .into_iter()
        .map(|s| Arc::new(Slow { inner: s, delay }) as Arc<dyn ObjectSource>)
        .collect();
    // a tiny RAM cache, so layers really are re-fetched when they are evicted
    let p = WeightProvider::new(
        imp.manifest,
        sources,
        None,
        ProviderConfig {
            ram_budget: 1,
            ..Default::default()
        },
    )
    .unwrap();
    (p, home)
}

fn greedy(model: Arc<ws_runtime::Model>, prompt: &[u32], n: usize) -> Vec<u32> {
    Engine::new(model, KvFormat::F32)
        .generate(
            prompt,
            &GenParams {
                max_new: n,
                stop: vec![],
            },
            &mut Sampler::new(SamplerConfig::greedy()),
        )
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_streamed_model_gives_the_same_answers_as_a_resident_one_in_a_fraction_of_the_memory() {
    let (p, _h) = provider(Duration::ZERO);
    let resident = load_model(
        &p,
        &cfg(),
        &LoadOptions {
            prepack: false,
            quantize: None,
            threads: 1,
            adapter: None,
        },
    )
    .await
    .unwrap();
    let one_layer = resident.layer(0).unwrap().bytes();
    let (streamed, handle) = load_streamed(
        &p,
        &cfg(),
        &LoadOptions {
            prepack: false,
            quantize: None,
            threads: 1,
            adapter: None,
        },
        3 * one_layer,
        1,
    )
    .await
    .unwrap();
    let (resident, streamed) = (Arc::new(resident), Arc::new(streamed));
    let prompt = vec![3, 14, 15, 92, 6];
    let (a, b) = tokio::task::spawn_blocking({
        let (r, s, pr) = (resident.clone(), streamed.clone(), prompt.clone());
        move || (greedy(r, &pr, 10), greedy(s, &pr, 10))
    })
    .await
    .unwrap();
    assert_eq!(
        a, b,
        "streaming changes where weights live, not what the model computes"
    );
    assert!(
        handle.peak_bytes() <= 5 * one_layer,
        "peak {} bytes vs a layer of {one_layer}: the window must stay near the budget",
        handle.peak_bytes()
    );
    assert!(
        handle.peak_bytes() < 8 * one_layer,
        "never the whole model at once"
    );
    assert!(
        handle.loads() > 8 * 3,
        "layers are re-fetched every token once evicted: {}",
        handle.loads()
    );
    assert!(
        streamed.bytes() < resident.bytes(),
        "{} vs {}",
        streamed.bytes(),
        resident.bytes()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn prefetching_ahead_hides_fetch_latency() {
    let (p, _h) = provider(Duration::from_millis(15));
    let opts = LoadOptions {
        prepack: false,
        quantize: None,
        threads: 1,
        adapter: None,
    };
    let one_layer = load_model(&p, &cfg(), &opts)
        .await
        .unwrap()
        .layer(0)
        .unwrap()
        .bytes();
    let run = |depth: usize| {
        let p = p.clone();
        let opts = opts.clone();
        async move {
            let (m, h) = load_streamed(&p, &cfg(), &opts, 4 * one_layer, depth)
                .await
                .unwrap();
            let m = Arc::new(m);
            let started = Instant::now();
            let out = tokio::task::spawn_blocking(move || greedy(m, &[1, 2, 3], 4))
                .await
                .unwrap();
            (started.elapsed(), out, h.loads())
        }
    };
    let (slow, out_slow, _) = run(0).await;
    let (fast, out_fast, _) = run(3).await;
    assert_eq!(out_slow, out_fast);
    assert!(
        fast < slow.mul_f64(0.7),
        "prefetch depth 3 took {fast:?}, no prefetch {slow:?}"
    );
}

struct Collect(Arc<std::sync::Mutex<Vec<Ev>>>);
impl Sink for Collect {
    fn ready(&self) -> bool {
        true
    }
    fn send(&mut self, ev: Ev) -> Sent {
        self.0.lock().unwrap().push(ev);
        Sent::Ok
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn batching_amortises_streaming_one_pass_of_layers_serves_every_sequence() {
    let (p, _h) = provider(Duration::ZERO);
    let opts = LoadOptions {
        prepack: false,
        quantize: None,
        threads: 1,
        adapter: None,
    };
    let one_layer = load_model(&p, &cfg(), &opts)
        .await
        .unwrap()
        .layer(0)
        .unwrap()
        .bytes();
    let (m, h) = load_streamed(&p, &cfg(), &opts, 2 * one_layer, 1)
        .await
        .unwrap();
    let m = Arc::new(m);
    let prompts: Vec<Vec<u32>> = vec![
        vec![1, 2, 3],
        vec![4, 5, 6],
        vec![7, 8, 9],
        vec![10, 11, 12],
    ];
    let outs: Vec<Arc<std::sync::Mutex<Vec<Ev>>>> =
        prompts.iter().map(|_| Default::default()).collect();
    let loads = tokio::task::spawn_blocking({
        let (m, h, outs, prompts) = (m.clone(), h.clone(), outs.clone(), prompts.clone());
        move || {
            let mut be = BatchEngine::new(
                m,
                BatchConfig {
                    max_seqs: 4,
                    prefill_budget: 64,
                    ..Default::default()
                },
            );
            for (pr, o) in prompts.iter().zip(&outs) {
                be.submit(Request {
                    prompt: pr.clone(),
                    params: GenParams {
                        max_new: 6,
                        stop: vec![],
                    },
                    sampler: SamplerConfig::greedy(),
                    sink: Box::new(Collect(o.clone())),
                    constraint: None,
                    meta: Default::default(),
                });
            }
            be.run_to_completion();
            h.loads()
        }
    })
    .await
    .unwrap();
    // the same four prompts run one after another need four times as many layer loads
    let (m2, h2) = load_streamed(&p, &cfg(), &opts, 2 * one_layer, 1)
        .await
        .unwrap();
    let m2 = Arc::new(m2);
    tokio::task::spawn_blocking({
        let (m2, prompts) = (m2.clone(), prompts.clone());
        move || {
            for pr in &prompts {
                greedy(m2.clone(), pr, 6);
            }
        }
    })
    .await
    .unwrap();
    assert!(
        loads * 3 < h2.loads() * 2,
        "batched {loads} layer loads vs {} one at a time",
        h2.loads()
    );
    // and the answers agree with a resident model
    let resident = Arc::new(load_model(&p, &cfg(), &opts).await.unwrap());
    for (pr, o) in prompts.iter().zip(&outs) {
        let toks: Vec<u32> = o
            .lock()
            .unwrap()
            .iter()
            .filter_map(|e| if let Ev::Token(t) = e { Some(*t) } else { None })
            .collect();
        let (r, pr) = (resident.clone(), pr.clone());
        assert_eq!(
            toks,
            tokio::task::spawn_blocking(move || greedy(r, &pr, 6))
                .await
                .unwrap()
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn missing_tensors_are_reported_before_streaming_starts() {
    let (p, _h) = provider(Duration::ZERO);
    let bigger = Config { layers: 9, ..cfg() };
    let err = load_streamed(
        &p,
        &bigger,
        &LoadOptions {
            prepack: false,
            quantize: None,
            threads: 1,
            adapter: None,
        },
        1 << 20,
        1,
    )
    .await
    .err()
    .expect("layer 8 does not exist");
    assert!(err.to_string().contains("model.layers.8"), "{err}");
}
