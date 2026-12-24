//! Layer streaming overlaps fetching with computing, shown from a recorded timeline rather than inferred
//! from configuration. A source with a fixed per-chunk latency stands in for a network.

use async_trait::async_trait;
use bytes::Bytes;
use std::sync::Arc;
use std::time::{Duration, Instant};
use ws_core::ObjectId;
use ws_core::builder::{ImportOptions, import_path};
use ws_provider::{ProviderConfig, WeightProvider};
use ws_runtime::loader::{LoadOptions, Scheme, TraceKind, load_streamed, overlap_of};
use ws_runtime::testing::{random_tensors, tiny_config};
use ws_runtime::{Config, KvCache, KvFormat, Want};
use ws_store::{ObjectSource, ObjectStore, StoreSink, Tier};

/// Wraps a source and makes every fetch take at least `delay`.
struct Delayed {
    inner: Arc<dyn ObjectSource>,
    delay: Duration,
}

#[async_trait]
impl ObjectSource for Delayed {
    fn name(&self) -> &str {
        "delayed"
    }
    fn tier(&self) -> Tier {
        Tier::Swarm
    }
    fn contains(&self, id: &ObjectId) -> bool {
        self.inner.contains(id)
    }
    async fn fetch(&self, id: &ObjectId, len: u32) -> ws_core::Result<Option<Bytes>> {
        tokio::time::sleep(self.delay).await;
        self.inner.fetch(id, len).await
    }
}

fn config() -> Config {
    Config {
        layers: 6,
        ..tiny_config()
    }
}

fn provider(delay: Duration) -> (tempfile::TempDir, WeightProvider) {
    let home = tempfile::tempdir().unwrap();
    let store = ObjectStore::open(home.path().join("store")).unwrap();
    let src = home.path().join("model");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        src.join("model.safetensors"),
        random_tensors(&config(), 5, Scheme::Hf).safetensors("F32"),
    )
    .unwrap();
    let opts = ImportOptions {
        name: "m".into(),
        revision: "1".into(),
        license: None,
        source: None,
        created_unix: 1,
        base: None,
    };
    let imp = import_path(&src, &opts, &mut StoreSink(&store)).unwrap();
    let sources: Vec<Arc<dyn ObjectSource>> = ws_store::local_sources(&store)
        .unwrap()
        .into_iter()
        .map(|s| Arc::new(Delayed { inner: s, delay }) as Arc<dyn ObjectSource>)
        .collect();
    let p = WeightProvider::new(imp.manifest, sources, None, ProviderConfig::default()).unwrap();
    (home, p)
}

async fn one_pass(depth: usize) -> (Duration, ws_runtime::loader::OverlapReport, Vec<Vec<f32>>) {
    let (_home, p) = provider(Duration::from_millis(30));
    let cfg = config();
    let (model, layers) = load_streamed(
        &p,
        &cfg,
        &LoadOptions {
            prepack: false,
            quantize: None,
            threads: 1,
            adapter: None,
        },
        1 << 30,
        depth,
    )
    .await
    .unwrap();
    let mut cache = KvCache::new(&cfg, KvFormat::F32);
    let toks: Vec<u32> = (0..5).map(|i| (i * 7 + 1) % cfg.vocab as u32).collect();
    let t = Instant::now();
    let logits =
        tokio::task::spawn_blocking(move || model.forward(&toks, &mut cache, Want::Last).unwrap())
            .await
            .unwrap();
    (t.elapsed(), layers.overlap_report(), logits)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn read_ahead_overlaps_loading_with_the_model_and_the_trace_shows_it() {
    let (slow, none, a) = one_pass(0).await;
    let (fast, ahead, b) = one_pass(5).await;
    assert_eq!(a, b, "read-ahead changes timing, never the result");
    eprintln!("depth 0: {slow:?} {none:?}\ndepth 5: {fast:?} {ahead:?}");
    // without read-ahead every load starts only once the model is already waiting for it
    assert_eq!(none.prefetched_loads, 0, "{none:?}");
    assert_eq!(none.demand_loads, 6);
    assert!(none.hidden_fraction < 0.2, "{none:?}");
    // with read-ahead the later layers are being loaded before the model asks for them
    assert!(ahead.prefetched_loads >= 4, "{ahead:?}");
    assert!(
        ahead.hidden_fraction > 0.5,
        "most loading time is hidden: {ahead:?}"
    );
    assert!(
        fast < slow * 6 / 10,
        "the pass is much faster with read-ahead ({fast:?} vs {slow:?})"
    );
}

#[test]
fn overlap_is_computed_from_intervals_not_assumed() {
    use TraceKind::*;
    let e = |layer, kind, at_us| ws_runtime::loader::TraceEvent { layer, kind, at_us };
    // layer 0 is fetched on demand (the model waits 100 µs), layer 1 is loaded while the model computes on layer 0
    let t = [
        e(0, GetCall, 0),
        e(0, LoadStart, 5),
        e(0, LoadEnd, 100),
        e(0, GetReturn, 105),
        e(1, LoadStart, 110),
        e(1, LoadEnd, 400),
        e(1, GetCall, 300),
        e(1, GetReturn, 402),
    ];
    let r = overlap_of(&t);
    assert_eq!((r.demand_loads, r.prefetched_loads), (1, 1));
    assert_eq!(
        r.loads_overlapping_compute, 1,
        "layer 1's load ran while the model computed on layer 0"
    );
    assert!((r.wait_ms - (0.105 + 0.102)).abs() < 1e-9, "{r:?}");
    assert!((r.load_ms - (0.095 + 0.290)).abs() < 1e-9, "{r:?}");
    // no events, no report
    assert_eq!(overlap_of(&[]).hidden_fraction, 0.0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn background_completion_loads_the_rest_while_the_model_runs_and_later_passes_never_wait() {
    let (_home, p) = provider(Duration::from_millis(30));
    let cfg = config();
    let opts = LoadOptions {
        prepack: false,
        quantize: None,
        threads: 1,
        adapter: None,
    };
    // no read-ahead at all: only background completion brings the layers in
    let (model, layers) = load_streamed(&p, &cfg, &opts, 1 << 30, 0).await.unwrap();
    assert_eq!(
        layers.complete_in_background(),
        6,
        "every layer fits the budget and is started"
    );
    layers.complete_in_background(); // asking again while they are in flight must not load anything twice
    let toks: Vec<u32> = (0..5).map(|i| (i * 7 + 1) % cfg.vocab as u32).collect();
    let model = Arc::new(model);
    let (m, t) = (model.clone(), toks.clone());
    let cfg2 = cfg.clone();
    let first = tokio::task::spawn_blocking(move || {
        let start = Instant::now();
        let mut cache = KvCache::new(&cfg2, KvFormat::F32);
        let out = m.forward(&t, &mut cache, Want::Last).unwrap();
        (start.elapsed(), out)
    })
    .await
    .unwrap();
    assert_eq!(layers.loads(), 6, "each layer was loaded exactly once");
    // the first pass overlapped all six 30 ms loads (serially they would take 180 ms)
    assert!(
        first.0 < Duration::from_millis(130),
        "first pass {:?}",
        first.0
    );
    let waited_before = layers.overlap_report().wait_ms;
    let (m, cfg3) = (model.clone(), cfg.clone());
    let second = tokio::task::spawn_blocking(move || {
        let start = Instant::now();
        let mut cache = KvCache::new(&cfg3, KvFormat::F32);
        let out = m.forward(&toks, &mut cache, Want::Last).unwrap();
        (start.elapsed(), out)
    })
    .await
    .unwrap();
    assert_eq!(layers.loads(), 6, "nothing is fetched again");
    // measured from the timeline: the second pass spent next to no time blocked in `get` (a fetch would cost 30 ms a layer)
    let waited = layers.overlap_report().wait_ms - waited_before;
    assert!(
        waited < 5.0,
        "a pass with everything resident does not wait for layers: waited {waited} ms of {:?}",
        second.0
    );
    assert_eq!(first.1, second.1);
    // a budget too small for the model starts only what fits
    let (_model, small) = load_streamed(&p, &cfg, &opts, 1, 0).await.unwrap();
    assert_eq!(
        small.complete_in_background(),
        0,
        "layers that do not fit the budget are not preloaded"
    );
}
