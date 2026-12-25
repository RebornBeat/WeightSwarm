//! Several models behind one address: a router, planner and verifier, a small and a large model, or one base with many
//! adapters. The request's `model` field chooses.
//!
//! Models load when first asked for and stay while the memory budget allows. When a new one does not fit, the
//! resident-set solver ([`ws_workflow::residency`]) keeps the set worth most (how often each model is used × how long
//! it takes to load); the rest finish the requests they are serving and are released. Every change goes through the
//! staged handover ([`ws_workflow::handover`]): the new model is built beside the old ones when it fits, and only
//! otherwise after they are gone. Which model follows which is learned from this server's own requests, kept in
//! memory only, and used to load the likely next one early when it fits without displacing anything.
//!
//! A cascade ([`CascadeConfig`]) is a further name that answers with a small model when that model is sure of its answer
//! and with a large one when it is not.

use crate::server::{Answer, ApiError, Req, Server, api_err, authorize, read_request, write_error};
use crate::server::{send_sse, write_head, write_json};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;
use tokio::net::{TcpListener, TcpStream};
use ws_infer::cascade::{Cascade, Costs, Sample};
use ws_workflow::adapters::{Adapter, AdapterCache, BaseInfo};
use ws_workflow::graph::Workflow;
use ws_workflow::handover::{Handover, Resources, State as Stage, Strategy};
use ws_workflow::predict::{Prewarm, TransitionModel, should_prewarm};
use ws_workflow::residency::{Asset, Budget, Placement, solve};

type Loading = Pin<Box<dyn Future<Output = Result<Arc<Server>, String>> + Send>>;

/// Builds a model's server. Adapters get their base's server.
pub type Loader = Arc<dyn Fn(Option<Arc<Server>>) -> Loading + Send + Sync>;

/// One name a request can ask for.
#[derive(Clone)]
pub struct Spec {
    pub name: String,
    /// Memory the model needs beyond its base.
    pub bytes: u64,
    /// For an adapter: what it is and the name of the model it belongs to.
    pub adapter: Option<(String, Adapter)>,
    pub load: Loader,
}

#[derive(Clone, Debug)]
pub struct CascadeConfig {
    pub name: String,
    pub small: String,
    pub large: String,
    /// Escalate when the small model's confidence is below this.
    pub threshold: f64,
    /// Share of answers that should be as good as the large model's, once the threshold is recalibrated.
    pub target_quality: f64,
    /// Every this many accepted answers, ask the large model too and compare, to recalibrate the threshold. 0 = never.
    pub check_every: u64,
}

#[derive(Clone, Debug)]
pub struct FleetConfig {
    /// Memory all loaded models may use together, bytes.
    pub memory: u64,
    /// Memory for loaded adapters of one base, bytes.
    pub adapter_memory: u64,
    pub api_key: Option<String>,
    /// Load the likely next model early.
    pub prewarm: bool,
    pub cascade: Option<CascadeConfig>,
    /// Which model is expected to follow which, and which stay loaded.
    pub workflow: Option<Workflow>,
    pub read_timeout: Duration,
    pub max_body_bytes: usize,
    pub max_connections: usize,
}

impl Default for FleetConfig {
    fn default() -> Self {
        FleetConfig {
            memory: u64::MAX,
            adapter_memory: 1 << 30,
            api_key: None,
            prewarm: true,
            cascade: None,
            workflow: None,
            read_timeout: Duration::from_secs(10),
            max_body_bytes: 1 << 20,
            max_connections: 256,
        }
    }
}

struct Live {
    server: Arc<Server>,
    uses: f64,
}

#[derive(Default)]
struct State {
    live: BTreeMap<String, Live>,
    /// Measured load time of each model, seconds.
    load_s: HashMap<String, f64>,
    adapters: HashMap<String, AdapterCache>,
    last: Option<(String, Instant)>,
    /// Typical time between a request and the next one for another model.
    gap_s: f64,
    counters: Counters,
}

/// What the fleet has done so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub loads: u64,
    pub evictions: u64,
    /// Loads started before anybody asked.
    pub prewarmed: u64,
    /// Requests that found their model already loaded because of that.
    pub prewarm_hits: u64,
    pub cascade_small: u64,
    pub cascade_large: u64,
}

pub struct Fleet {
    specs: BTreeMap<String, Spec>,
    default: String,
    cfg: FleetConfig,
    state: Mutex<State>,
    transitions: Mutex<TransitionModel>,
    cascade: Option<Mutex<(Cascade, u64)>>,
    /// One change of the loaded set at a time.
    changing: tokio::sync::Mutex<()>,
    warmed: Mutex<Option<String>>,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

impl Fleet {
    /// `specs[0]` answers requests that name no model.
    pub fn new(specs: Vec<Spec>, cfg: FleetConfig) -> Result<Arc<Fleet>, String> {
        let default = specs.first().ok_or("no models to serve")?.name.clone();
        let mut by_name = BTreeMap::new();
        for s in specs {
            if by_name.contains_key(&s.name) {
                return Err(format!("two models are called '{}'", s.name));
            }
            by_name.insert(s.name.clone(), s);
        }
        for s in by_name.values() {
            if let Some((base, _)) = &s.adapter
                && by_name.get(base).is_none_or(|b| b.adapter.is_some())
            {
                return Err(format!(
                    "adapter '{}' names no loaded base '{base}'",
                    s.name
                ));
            }
            if s.bytes > cfg.memory {
                return Err(format!(
                    "'{}' needs {} bytes, more than the memory limit of {}",
                    s.name, s.bytes, cfg.memory
                ));
            }
        }
        if let Some(c) = &cfg.cascade {
            for m in [&c.small, &c.large] {
                if !by_name.contains_key(m) {
                    return Err(format!("the cascade uses '{m}', which is not served"));
                }
            }
            if by_name.contains_key(&c.name) || c.small == c.large {
                return Err("a cascade needs its own name and two different models".into());
            }
        }
        let mut transitions = TransitionModel::new(0.98);
        if let Some(w) = &cfg.workflow {
            w.check(cfg.memory, |m| {
                let s = by_name.get(m)?;
                // an adapter needs its base too
                let base = s.adapter.as_ref().map_or(0, |(b, _)| by_name[b].bytes);
                Some(s.bytes.saturating_add(base))
            })
            .map_err(|e| format!("the workflow: {e}"))?;
            w.declare(&mut transitions);
        }
        let cost = |n: &str| by_name[n].bytes.max(1) as f64;
        let cascade = cfg.cascade.as_ref().map(|c| {
            Mutex::new((
                Cascade::new(
                    Costs {
                        small: cost(&c.small),
                        large: cost(&c.large),
                    },
                    c.threshold,
                    c.target_quality,
                    100,
                ),
                0,
            ))
        });
        Ok(Arc::new(Fleet {
            specs: by_name,
            default,
            cascade,
            cfg,
            state: Mutex::default(),
            transitions: Mutex::new(transitions),
            changing: tokio::sync::Mutex::new(()),
            warmed: Mutex::new(None),
        }))
    }

    pub fn counters(&self) -> Counters {
        lock(&self.state).counters
    }

    /// Requests being answered.
    pub fn in_flight(&self) -> usize {
        lock(&self.state)
            .live
            .values()
            .map(|l| l.server.in_flight())
            .sum()
    }

    /// Names of the models in memory.
    pub fn loaded(&self) -> Vec<String> {
        lock(&self.state).live.keys().cloned().collect()
    }

    fn live(&self, name: &str) -> Option<Arc<Server>> {
        lock(&self.state).live.get(name).map(|l| l.server.clone())
    }

    fn load_time(&self, st: &State, name: &str) -> f64 {
        // before the first load: assume a 1 GB/s disk
        st.load_s
            .get(name)
            .copied()
            .unwrap_or(self.specs[name].bytes as f64 / 1e9)
    }

    fn keeps(&self, name: &str) -> bool {
        self.cfg
            .workflow
            .as_ref()
            .and_then(|w| w.step(name))
            .is_some_and(|s| s.keep)
    }

    /// Loads the models the workflow keeps in memory.
    pub async fn prepare(self: &Arc<Self>) -> Result<(), String> {
        let names: Vec<String> = match &self.cfg.workflow {
            Some(w) => w.kept().map(str::to_string).collect(),
            None => return Ok(()),
        };
        for n in names {
            self.get(&n).await?;
        }
        Ok(())
    }

    /// The loaded models to give up so that `name` fits.
    fn victims(&self, name: &str) -> Vec<String> {
        let st = lock(&self.state);
        let used: u64 = st.live.keys().map(|n| self.specs[n].bytes).sum();
        let need = self.specs[name].bytes;
        if used.saturating_add(need) <= self.cfg.memory {
            return Vec::new();
        }
        let base = self.specs[name].adapter.as_ref().map(|(b, _)| b.as_str());
        let assets: Vec<Asset> = st
            .live
            .iter()
            .map(|(n, l)| {
                let s = &self.specs[n];
                // the base of the model being loaded must stay, and so must what the workflow keeps
                let value = if Some(n.as_str()) == base || self.keeps(n) {
                    1e12
                } else {
                    l.uses * self.load_time(&st, n).max(1e-6)
                };
                Asset {
                    id: n.clone(),
                    vram_bytes: s.bytes,
                    ram_bytes: s.bytes,
                    value_vram: value,
                    value_ram: 0.0,
                    requires: s.adapter.iter().map(|(b, _)| b.clone()).collect(),
                }
            })
            .collect();
        let budget = Budget {
            vram: self.cfg.memory - need,
            ram: 0,
        };
        match solve(&assets, budget) {
            Ok(plan) => plan
                .placements
                .into_iter()
                .filter(|(_, p)| *p != Placement::Vram)
                .map(|(n, _)| n)
                .collect(),
            Err(e) => {
                tracing::warn!("resident-set planning failed ({e}); releasing every idle model");
                st.live
                    .keys()
                    .filter(|n| Some(n.as_str()) != base)
                    .cloned()
                    .collect()
            }
        }
    }

    /// Stops routing to these models and returns when their weights are out of memory.
    async fn release(&self, names: &[String]) {
        let mut going = Vec::new();
        {
            let mut st = lock(&self.state);
            for n in names {
                if let Some(l) = st.live.remove(n) {
                    st.counters.evictions += 1;
                    going.push(Arc::downgrade(l.server.model()));
                }
            }
        }
        // requests being answered hold their model; it goes when the last one ends
        while going.iter().any(|w: &Weak<_>| w.strong_count() > 0) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// Releases a loaded model (and its adapters) once the requests it is serving end. The next request loads it again.
    pub async fn unload(&self, name: &str) {
        let _one = self.changing.lock().await;
        let mut names = vec![name.to_string()];
        names.extend(
            self.specs
                .values()
                .filter(|s| s.adapter.as_ref().is_some_and(|(b, _)| b == name))
                .map(|s| s.name.clone()),
        );
        self.release(&names).await;
    }

    /// The server for `name`, loading it (and making room) if needed.
    pub fn get(
        self: &Arc<Self>,
        name: &str,
    ) -> Pin<Box<dyn Future<Output = Result<Arc<Server>, String>> + Send + '_>> {
        let name = name.to_string();
        Box::pin(async move {
            if let Some(s) = self.live(&name) {
                return Ok(s);
            }
            let spec = self
                .specs
                .get(&name)
                .ok_or_else(|| format!("no model '{name}'"))?;
            // before taking the lock: loading the base takes it too
            let base = match &spec.adapter {
                Some((b, _)) => Some((b.clone(), self.get(b).await?)),
                None => None,
            };
            let _one = self.changing.lock().await;
            if let Some(s) = self.live(&name) {
                return Ok(s);
            }
            let victims = self.victims(&name);
            let mut change = Handover::new(victims.first().map(String::as_str));
            let step = |r: Result<(), ws_workflow::handover::HandoverError>| {
                r.map_err(|e| format!("handover to '{name}': {e}"))
            };
            step(change.select(&name))?;
            let used: u64 = {
                let st = lock(&self.state);
                st.live.keys().map(|n| self.specs[n].bytes).sum()
            };
            let released: u64 = victims.iter().map(|n| self.specs[n].bytes).sum();
            let strategy = change
                .plan(&Resources {
                    free_vram: self.cfg.memory.saturating_sub(used),
                    old_model_bytes: released,
                    new_model_bytes: spec.bytes,
                    free_ram: 0,
                    h2d_bps: f64::INFINITY,
                    disk_bps: 1e9,
                    spare_device: false,
                })
                .map_err(|e| e.to_string())?;
            tracing::info!(model = %name, ?strategy, ?victims, "loading");
            if !matches!(strategy, Strategy::DualResident { .. }) {
                self.release(&victims).await;
            }
            let evicted = self.admit_adapter(&name, spec)?;
            self.release(&evicted).await;
            step(change.start_acquiring())?;
            let started = Instant::now();
            let server = match (spec.load)(base.map(|(_, s)| s)).await {
                Ok(s) => s,
                Err(e) => {
                    let _ = change.abort();
                    return Err(format!("could not load '{name}': {e}"));
                }
            };
            step(change.acquired(spec.bytes.max(1)))?;
            if change.state() == Stage::Prepared {
                step(change.prepared())?;
            }
            step(change.commit())?;
            {
                let mut st = lock(&self.state);
                st.load_s
                    .insert(name.clone(), started.elapsed().as_secs_f64());
                st.counters.loads += 1;
                st.live.insert(
                    name.clone(),
                    Live {
                        server: server.clone(),
                        uses: 1.0,
                    },
                );
            }
            step(change.retire())?;
            Ok(server)
        })
    }

    /// Checks an adapter against its base and the adapter budget; returns the ones it displaces.
    fn admit_adapter(&self, name: &str, spec: &Spec) -> Result<Vec<String>, String> {
        let Some((base, a)) = &spec.adapter else {
            return Ok(Vec::new());
        };
        let mut st = lock(&self.state);
        let live: Vec<String> = st.live.keys().cloned().collect();
        let cache = st.adapters.entry(base.clone()).or_insert_with(|| {
            AdapterCache::new(
                BaseInfo {
                    root: a.base,
                    // the loader checks the exact matrices; here every known target is allowed
                    modules: self
                        .specs
                        .values()
                        .filter_map(|s| s.adapter.as_ref())
                        .filter(|(b, _)| b == base)
                        .flat_map(|(_, a)| a.target_modules.iter().cloned())
                        .collect(),
                    max_rank: 1024,
                },
                self.cfg.adapter_memory,
            )
        });
        let (evicted, _) = cache
            .activate(a)
            .map_err(|e| format!("adapter '{name}': {e}"))?;
        Ok(evicted.into_iter().filter(|n| live.contains(n)).collect())
    }

    /// Learns from a request for `name` and loads the likely next model early when that is worth it.
    fn note(self: &Arc<Self>, name: &str) {
        let now = Instant::now();
        let mut st = lock(&self.state);
        for (n, l) in st.live.iter_mut() {
            l.uses = l.uses * 0.95 + f64::from(u8::from(n == name));
        }
        if let Some((last, at)) = st.last.replace((name.to_string(), now))
            && last != name
        {
            let gap = (now - at).as_secs_f64();
            st.gap_s = if st.gap_s == 0.0 {
                gap
            } else {
                st.gap_s * 0.8 + gap * 0.2
            };
            lock(&self.transitions).observe(&last, name);
        }
        if lock(&self.warmed).take_if(|w| w == name).is_some() {
            st.counters.prewarm_hits += 1;
        }
        if !self.cfg.prewarm {
            return;
        }
        let (next, seen) = lock(&self.transitions).predict(name);
        let Some((next, p)) = next.into_iter().next() else {
            return;
        };
        if st.live.contains_key(&next) || !self.specs.contains_key(&next) {
            return;
        }
        let used: u64 = st.live.keys().map(|n| self.specs[n].bytes).sum();
        let bet = Prewarm {
            load_s: self.load_time(&st, &next),
            slack_s: self
                .cfg
                .workflow
                .as_ref()
                .and_then(|w| w.step(name)?.seconds)
                .unwrap_or(st.gap_s),
            memory_fits: used.saturating_add(self.specs[&next].bytes) <= self.cfg.memory,
            waste_weight: 0.5,
        };
        if should_prewarm(p, seen, &bet) {
            st.counters.prewarmed += 1;
            *lock(&self.warmed) = Some(next.clone());
            let me = self.clone();
            tokio::spawn(async move {
                if let Err(e) = me.get(&next).await {
                    tracing::warn!("early load failed: {e}");
                }
            });
        }
    }

    async fn serving(self: &Arc<Self>, name: &str) -> Result<Arc<Server>, ApiError> {
        let s = self
            .get(name)
            .await
            .map_err(|e| api_err(503, "model_unavailable", e))?;
        s.count_request();
        self.note(name);
        Ok(s)
    }

    /// Answers with the small model when it is sure, else with the large one.
    async fn cascade(
        self: &Arc<Self>,
        c: &CascadeConfig,
        chat: bool,
        v: &Value,
    ) -> Result<Answer, ApiError> {
        let rule = self.cascade.as_ref().expect("configured with the cascade");
        let first = self.serving(&c.small).await?.answer(chat, v).await?;
        // no measurement (the small model drafts speculatively): treat as unsure
        let sure = f64::from(first.confidence.unwrap_or(0.0));
        let tag = |mut a: Answer, by: &str| {
            a.body["cascade"] = json!({"answered_by": by, "confidence": sure});
            a
        };
        if lock(rule).0.should_escalate(sure) {
            lock(&self.state).counters.cascade_large += 1;
            let a = self.serving(&c.large).await?.answer(chat, v).await?;
            return Ok(tag(a, &c.large));
        }
        lock(&self.state).counters.cascade_small += 1;
        let check = {
            let mut g = lock(rule);
            g.1 += 1;
            c.check_every > 0 && g.1.is_multiple_of(c.check_every)
        };
        if check {
            // in the background: the user already has an answer
            let (me, c, v, text) = (self.clone(), c.clone(), v.clone(), first.text.clone());
            tokio::spawn(async move {
                if let Ok(s) = me.serving(&c.large).await
                    && let Ok(a) = s.answer(chat, &v).await
                {
                    let sample = Sample {
                        confidence: sure,
                        small_correct: a.text.trim() == text.trim(),
                    };
                    if let Some(r) = &me.cascade {
                        lock(r).0.observe(sample);
                    }
                }
            });
        }
        Ok(tag(first, &c.small))
    }

    async fn handle(self: &Arc<Self>, req: Req, stream: &mut TcpStream) -> Result<(), ApiError> {
        let path = req.path.split('?').next().unwrap_or("").to_string();
        if path != "/health" {
            authorize(&req, self.cfg.api_key.as_deref(), stream)?;
        }
        if crate::ollama::is_path(&path) {
            let models: Vec<Value> = if path == "/api/ps" {
                self.loaded()
                    .iter()
                    .map(|n| crate::ollama::tag(n, 0))
                    .collect()
            } else {
                self.specs
                    .values()
                    .map(|s| crate::ollama::tag(&s.name, 0))
                    .collect()
            };
            if crate::ollama::general(&req.method, &path, &models, stream).await {
                return Ok(());
            }
            let v: Value = serde_json::from_slice(&req.body).unwrap_or_default();
            let asked = v.get("model").or(v.get("name")).and_then(Value::as_str);
            let name = asked.map_or(self.default.as_str(), crate::ollama::plain_name);
            if !self.specs.contains_key(name) {
                return Err(
                    api_err(404, "model_not_found", format!("model '{name}' not found")).plain(),
                );
            }
            return self.serving(name).await?.handle(req, stream).await;
        }
        match (req.method.as_str(), path.as_str()) {
            ("GET", "/health") => {
                write_json(stream, 200, &json!({"status": "ok"})).await;
                Ok(())
            }
            ("GET", "/v1/models") => {
                let loaded = self.loaded();
                let mut data: Vec<Value> = self
                    .specs
                    .values()
                    .map(|s| json!({"id": s.name, "object": "model", "owned_by": "weightswarm", "loaded": loaded.contains(&s.name), "parent": s.adapter.as_ref().map(|(b, _)| b)}))
                    .collect();
                if let Some(c) = &self.cfg.cascade {
                    data.push(json!({"id": c.name, "object": "model", "owned_by": "weightswarm", "cascade": [c.small, c.large]}));
                }
                write_json(stream, 200, &json!({"object": "list", "data": data})).await;
                Ok(())
            }
            ("GET", "/metrics") => {
                let c = self.counters();
                let models: serde_json::Map<String, Value> = {
                    let st = lock(&self.state);
                    st.live
                        .iter()
                        .map(|(n, l)| {
                            let m = l.server.metrics();
                            (n.clone(), json!({"requests": m.requests, "prompt_tokens": m.prompt_tokens, "reused_prefix_tokens": m.reused_prefix_tokens, "generated_tokens": m.generated_tokens, "in_flight": l.server.in_flight(), "latency": l.server.latency.summary()}))
                        })
                        .collect()
                };
                let mut v = json!({"models": models, "loads": c.loads, "evictions": c.evictions, "prewarmed": c.prewarmed, "prewarm_hits": c.prewarm_hits});
                if let Some(r) = &self.cascade {
                    v["cascade"] = json!({"small": c.cascade_small, "large": c.cascade_large, "threshold": lock(r).0.threshold});
                }
                write_json(stream, 200, &v).await;
                Ok(())
            }
            ("GET", "/metrics/prometheus") => {
                let body = self.prometheus();
                write_head(
                    stream,
                    200,
                    &[
                        ("content-type", "text/plain; version=0.0.4"),
                        ("content-length", &body.len().to_string()),
                    ],
                )
                .await;
                let _ = stream.write_all(body.as_bytes()).await;
                Ok(())
            }
            ("POST", _) => {
                let v: Value = serde_json::from_slice(&req.body).map_err(|e| {
                    api_err(400, "invalid_request_error", format!("invalid JSON: {e}"))
                })?;
                let name = match v.get("model") {
                    None | Some(Value::Null) => self.default.clone(),
                    Some(Value::String(s)) => s.clone(),
                    _ => {
                        return Err(api_err(
                            400,
                            "invalid_request_error",
                            "model must be a string",
                        ));
                    }
                };
                if let Some(c) = self.cfg.cascade.as_ref().filter(|c| c.name == name) {
                    let chat = match path.as_str() {
                        "/v1/chat/completions" => true,
                        "/v1/completions" => false,
                        _ => {
                            return Err(api_err(
                                404,
                                "invalid_request_error",
                                "a cascade answers completions only",
                            ));
                        }
                    };
                    let a = self.cascade(c, chat, &v).await?;
                    if v.get("stream").and_then(Value::as_bool) != Some(true) {
                        write_json(stream, 200, &a.body).await;
                        return Ok(());
                    }
                    // the answer has to be complete before it can be judged, so a stream is one piece
                    return stream_whole(stream, chat, &a).await;
                }
                if !self.specs.contains_key(&name) {
                    return Err(api_err(
                        404,
                        "model_not_found",
                        format!(
                            "no model '{name}'; this server has {}",
                            self.specs.keys().cloned().collect::<Vec<_>>().join(", ")
                        ),
                    ));
                }
                self.serving(&name).await?.handle(req, stream).await
            }
            _ => Err(api_err(
                404,
                "invalid_request_error",
                format!("no such endpoint: {path}"),
            )),
        }
    }

    fn prometheus(&self) -> String {
        use std::fmt::Write;
        let c = self.counters();
        let mut out = String::new();
        for (name, help, v) in [
            ("loads", "Models loaded.", c.loads),
            ("evictions", "Models released to make room.", c.evictions),
            (
                "prewarmed",
                "Models loaded before they were asked for.",
                c.prewarmed,
            ),
            (
                "prewarm_hits",
                "Requests an early load was right about.",
                c.prewarm_hits,
            ),
            (
                "cascade_small",
                "Cascade answers from the small model.",
                c.cascade_small,
            ),
            (
                "cascade_large",
                "Cascade answers from the large model.",
                c.cascade_large,
            ),
        ] {
            let _ = writeln!(
                out,
                "# HELP weightswarm_fleet_{name}_total {help}\n# TYPE weightswarm_fleet_{name}_total counter\nweightswarm_fleet_{name}_total {v}"
            );
        }
        let esc = |s: &str| {
            s.replace('\\', "\\\\")
                .replace('"', "\\\"")
                .replace('\n', "\\n")
        };
        let st = lock(&self.state);
        for (metric, kind, f) in [
            (
                "requests_total",
                "counter",
                (|s: &Server| s.metrics().requests) as fn(&Server) -> u64,
            ),
            ("generated_tokens_total", "counter", |s| {
                s.metrics().generated_tokens
            }),
            ("requests_in_flight", "gauge", |s| s.in_flight() as u64),
        ] {
            let _ = writeln!(out, "# TYPE weightswarm_{metric} {kind}");
            for (n, l) in &st.live {
                let _ = writeln!(
                    out,
                    "weightswarm_{metric}{{model=\"{}\"}} {}",
                    esc(n),
                    f(&l.server)
                );
            }
        }
        out
    }

    async fn connection(self: Arc<Self>, mut stream: TcpStream) {
        let read = read_request(&mut stream, self.cfg.max_body_bytes);
        match tokio::time::timeout(self.cfg.read_timeout, read).await {
            Ok(Ok(req)) => {
                if let Err(e) = self.handle(req, &mut stream).await {
                    write_error(&mut stream, e).await;
                }
                let _ = stream.shutdown().await;
            }
            Ok(Err(e)) => write_error(&mut stream, e).await,
            Err(_) => {
                let e = api_err(
                    408,
                    "invalid_request_error",
                    "timed out reading the request",
                );
                write_error(&mut stream, e).await
            }
        }
    }
}

async fn stream_whole(stream: &mut TcpStream, chat: bool, a: &Answer) -> Result<(), ApiError> {
    write_head(
        stream,
        200,
        &[
            ("content-type", "text/event-stream"),
            ("cache-control", "no-cache"),
            ("transfer-encoding", "chunked"),
        ],
    )
    .await;
    let finish = a.body["choices"][0]["finish_reason"].clone();
    for (text, finish) in [(a.text.as_str(), Value::Null), ("", finish)] {
        let mut c = a.body.clone();
        if chat {
            c["object"] = json!("chat.completion.chunk");
            let delta = if finish.is_null() {
                json!({"role": "assistant", "content": text})
            } else {
                json!({})
            };
            c["choices"] = json!([{"index": 0, "delta": delta, "finish_reason": finish}]);
        } else {
            c["choices"] = json!([{"index": 0, "text": text, "finish_reason": finish}]);
        }
        if !send_sse(stream, &c).await {
            return Ok(());
        }
    }
    let _ = stream
        .write_all(b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n")
        .await;
    Ok(())
}

/// Accepts connections until `shutdown` completes, then lets running ones finish (at most 30 s).
pub async fn serve(listener: TcpListener, fleet: Arc<Fleet>, shutdown: impl Future<Output = ()>) {
    let mut tasks = tokio::task::JoinSet::new();
    tokio::pin!(shutdown);
    loop {
        tokio::select! {
            _ = &mut shutdown => break,
            accepted = listener.accept() => {
                if let Ok((mut stream, _)) = accepted {
                    if tasks.len() >= fleet.cfg.max_connections.max(1) {
                        tasks.spawn(async move { write_error(&mut stream, api_err(503, "server_busy", "too many open connections")).await });
                    } else {
                        tasks.spawn(fleet.clone().connection(stream));
                    }
                }
            }
            Some(_) = tasks.join_next(), if !tasks.is_empty() => {}
        }
    }
    let _ = tokio::time::timeout(Duration::from_secs(30), async {
        while tasks.join_next().await.is_some() {}
    })
    .await;
}
