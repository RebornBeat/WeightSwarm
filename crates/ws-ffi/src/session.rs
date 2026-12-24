//! The session half of the C ABI: recommend a configuration, hold the model an engine is running, replace it without a
//! gap, attach a draft model, and learn from the router's choices which experts to read ahead.

use std::collections::HashMap;
use std::sync::Mutex;

use ws_moe::controller::{Controller, Routes};
use ws_moe::naming::{Kind, classify};

use super::*;

/// The names of a mixture's per-expert tensors, and what its routes taught us.
struct Experts {
    tensors: HashMap<(u32, u32), Vec<String>>,
    learned: Mutex<Controller>,
}

impl Experts {
    fn of(p: &WeightProvider) -> Option<Experts> {
        let mut tensors: HashMap<(u32, u32), Vec<String>> = HashMap::new();
        for t in &p.manifest().tensors {
            if let Some(c) = classify(&t.name)
                && let Kind::PerExpert { expert, .. } = c.kind
            {
                tensors
                    .entry((c.layer, expert))
                    .or_default()
                    .push(t.name.clone());
            }
        }
        let layers = tensors.keys().map(|k| k.0).max()? as usize + 1;
        let experts = tensors.keys().map(|k| k.1).max()? as usize + 1;
        // the numbers come from tensor names in a file somebody else wrote
        if layers > 4096 || experts > 65_536 {
            return None;
        }
        Some(Experts {
            tensors,
            learned: Mutex::new(Controller::new(layers, experts)),
        })
    }
}

struct Loaded {
    provider: WeightProvider,
    root: String,
    experts: Option<Experts>,
}

pub struct WsSession {
    store: ObjectStore,
    rt: Arc<Runtime>,
    ram_budget: u64,
    model: Mutex<Arc<Loaded>>,
    speculator: Mutex<Option<Arc<Loaded>>>,
    /// Read-ahead started by the last route report. The next one cancels what of it is still waiting.
    ahead: Mutex<Option<PrefetchHandle>>,
}

impl WsSession {
    fn read_ahead(&self, next: Option<PrefetchHandle>) {
        let old = std::mem::replace(
            &mut *self.ahead.lock().unwrap_or_else(|e| e.into_inner()),
            next,
        );
        if let Some(o) = old {
            o.cancel();
        }
    }
    fn open(&self, reference: &str) -> Result<Loaded, Error> {
        open(&self.store, reference, self.ram_budget)
    }
    fn current(&self) -> Arc<Loaded> {
        self.model.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

fn open(store: &ObjectStore, reference: &str, ram_budget: u64) -> Result<Loaded, Error> {
    let root = store.resolve(reference)?;
    let mut cfg = ProviderConfig::default();
    if ram_budget > 0 {
        cfg.ram_budget = ram_budget;
    }
    let provider = WeightProvider::open_local(store, &root, cfg)?;
    let experts = Experts::of(&provider);
    Ok(Loaded {
        provider,
        root: root.to_hex(),
        experts,
    })
}

fn describe(p: &WeightProvider) -> serde_json::Value {
    let m = p.manifest();
    serde_json::json!({
        "name": m.name,
        "revision": m.revision,
        "license": m.license,
        "architecture": m.architecture,
        "files": m.files.iter().map(|f| serde_json::json!({"path": f.path, "size": f.size})).collect::<Vec<_>>(),
        "total_size": m.total_size(),
        "tensors": m.tensors.len(),
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_manifest_json(p: *const WsProvider) -> *mut c_char {
    guarded(std::ptr::null_mut(), || {
        let Some(p) = (unsafe { p.as_ref() }) else {
            invalid("null provider");
            return std::ptr::null_mut();
        };
        json_out(&describe(&p.provider))
    })
}

/// How a machine like this one should run a stored model: the planner's choice among the stored variants.
fn recommend(
    s: &ObjectStore,
    reference: &str,
    profile: &str,
    context: u32,
) -> Result<serde_json::Value, Error> {
    use ws_infer::Profile;
    let profile = match profile {
        "interactive" => Profile::Interactive,
        "max_speed" => Profile::MaxSpeed,
        "throughput" => Profile::Throughput,
        "quality_first" => Profile::QualityFirst,
        "memory_constrained" => Profile::MemoryConstrained,
        "balanced" => Profile::Balanced,
        other => return Err(Error::NotFound(format!("profile '{other}'"))),
    };
    let root = s.resolve(reference)?;
    let spec = ws_foundry::spec::spec_from_store(s, &root, Default::default(), &[])?;
    let hw = ws_infer::hardware::probe();
    let backends = ws_foundry::spec::installed_backends();
    let measured = ws_telemetry::ProfileStore::open(&s.root().join("profiles.jsonl"))?;
    let priors = ws_telemetry::ProfileStore::open(&s.root().join("priors.jsonl"))?;
    let plan = ws_infer::plan(&ws_infer::PlanRequest {
        model: &spec,
        hw: &hw,
        workload: ws_infer::perf::Workload {
            prompt_tokens: (context / 4).max(1),
            output_tokens: 256,
            concurrency: 1,
            context_len: context,
        },
        profile,
        quality_floor: None,
        backends: &backends,
        methods: &[],
        bytes_to_fetch: &[],
        fetch_bps: 50e6,
        vram_reserve: 1 << 30,
        measured: Some(&measured),
        priors: Some(&priors),
        require_exact_speculation: true,
    });
    Ok(serde_json::to_value(&plan)?)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_recommend_config_json(
    s: *const WsStore,
    reference: *const c_char,
    profile: *const c_char,
    context: u32,
) -> *mut c_char {
    guarded(std::ptr::null_mut(), || {
        let (Some(s), Some(r)) = (unsafe { s.as_ref() }, unsafe { cstr(reference) }) else {
            invalid("null store or invalid reference");
            return std::ptr::null_mut();
        };
        let profile = unsafe { cstr(profile) }.unwrap_or("interactive");
        let context = if context == 0 { 4096 } else { context };
        match recommend(&s.store, r, profile, context) {
            Ok(v) => json_out(&v),
            Err(e) => {
                fail(e);
                std::ptr::null_mut()
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_session_begin(
    s: *const WsStore,
    reference: *const c_char,
    ram_budget: u64,
) -> *mut WsSession {
    guarded(std::ptr::null_mut(), || {
        let (Some(s), Some(r)) = (unsafe { s.as_ref() }, unsafe { cstr(reference) }) else {
            invalid("null store or invalid reference");
            return std::ptr::null_mut();
        };
        match open(&s.store, r, ram_budget).and_then(|m| Ok((m, runtime()?))) {
            Ok((m, rt)) => Box::into_raw(Box::new(WsSession {
                store: s.store.clone(),
                rt,
                ram_budget,
                model: Mutex::new(Arc::new(m)),
                speculator: Mutex::new(None),
                ahead: Mutex::new(None),
            })),
            Err(e) => {
                fail(e);
                std::ptr::null_mut()
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_session_end(h: *mut WsSession) {
    if !h.is_null() {
        let h = unsafe { Box::from_raw(h) };
        let rt = h.rt.clone();
        let _enter = rt.enter();
        drop(h);
    }
}

fn unavailable(msg: &str) -> WsStatus {
    set_error(msg);
    WsStatus::Unavailable
}

fn handle(rt: &Arc<Runtime>, l: &Loaded) -> *mut WsProvider {
    Box::into_raw(Box::new(WsProvider {
        rt: rt.clone(),
        provider: l.provider.clone(),
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_session_provider(h: *const WsSession) -> *mut WsProvider {
    guarded(std::ptr::null_mut(), || {
        let Some(h) = (unsafe { h.as_ref() }) else {
            invalid("null session");
            return std::ptr::null_mut();
        };
        handle(&h.rt, &h.current())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_session_swap(
    h: *const WsSession,
    reference: *const c_char,
    warm: c_int,
) -> WsStatus {
    guarded(WsStatus::Internal, || {
        let (Some(h), Some(r)) = (unsafe { h.as_ref() }, unsafe { cstr(reference) }) else {
            return invalid("null session or invalid reference");
        };
        let next = match h.open(r) {
            Ok(n) => n,
            Err(e) => return fail(e),
        };
        if warm != 0 {
            // bring the next model near before anyone switches to it; the old one keeps serving meanwhile
            let _enter = h.rt.enter();
            let ahead = next.provider.prefetch_all(Lane::Prefetch);
            let r = match h.rt.block_on(ahead.join()) {
                Ok(r) => r,
                Err(e) => return fail(e),
            };
            if r.failed > 0 {
                return unavailable(&format!(
                    "{} chunks of the next model could not be read; the session keeps its current one",
                    r.failed
                ));
            }
        }
        h.read_ahead(None);
        *h.model.lock().unwrap_or_else(|e| e.into_inner()) = Arc::new(next);
        WsStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_session_attach_speculator(
    h: *const WsSession,
    reference: *const c_char,
) -> WsStatus {
    guarded(WsStatus::Internal, || {
        let Some(h) = (unsafe { h.as_ref() }) else {
            return invalid("null session");
        };
        let next = if reference.is_null() {
            None
        } else {
            let Some(r) = (unsafe { cstr(reference) }) else {
                return invalid("invalid reference");
            };
            match h.open(r) {
                Ok(l) => Some(Arc::new(l)),
                Err(e) => return fail(e),
            }
        };
        *h.speculator.lock().unwrap_or_else(|e| e.into_inner()) = next;
        WsStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_session_speculator(h: *const WsSession) -> *mut WsProvider {
    guarded(std::ptr::null_mut(), || {
        let Some(h) = (unsafe { h.as_ref() }) else {
            invalid("null session");
            return std::ptr::null_mut();
        };
        let s = h.speculator.lock().unwrap_or_else(|e| e.into_inner());
        match &*s {
            Some(l) => handle(&h.rt, l),
            None => {
                fail(Error::NotFound("the session has no speculator".into()));
                std::ptr::null_mut()
            }
        }
    })
}

/// Announces a pass over `n` tokens; NULL for tokens an engine does not expose.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_route_begin(h: *const WsSession, tokens: *const u32, n: usize) {
    guarded((), || {
        let Some(h) = (unsafe { h.as_ref() }) else {
            return;
        };
        if let Some(x) = &h.current().experts {
            let t = if tokens.is_null() || n == 0 {
                &[][..]
            } else {
                unsafe { std::slice::from_raw_parts(tokens, n) }
            };
            x.learned.lock().unwrap_or_else(|e| e.into_inner()).begin(t);
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_route_stats(
    h: *const WsSession,
    layer: u32,
    experts: *const u32,
    tokens: usize,
    per_token: usize,
    read_ahead: usize,
) -> WsStatus {
    guarded(WsStatus::Internal, || {
        let Some(h) = (unsafe { h.as_ref() }) else {
            return invalid("null session");
        };
        let Some(count) = tokens.checked_mul(per_token).filter(|c| *c > 0) else {
            return invalid("no routes");
        };
        if experts.is_null() {
            return invalid("null experts");
        }
        let m = h.current();
        let Some(x) = &m.experts else {
            return invalid("this model has no per-expert tensors to track");
        };
        let ids = unsafe { std::slice::from_raw_parts(experts, count) };
        if ids.iter().any(|e| !x.tensors.contains_key(&(layer, *e))) {
            return invalid("a layer or expert the model does not have");
        }
        let routes: Routes = ids
            .chunks_exact(per_token)
            .map(|t| {
                t.iter()
                    .map(|e| (*e as usize, 1.0 / per_token as f32))
                    .collect()
            })
            .collect();
        let next = {
            let mut c = x.learned.lock().unwrap_or_else(|e| e.into_inner());
            c.observe(layer as usize, &routes, &[]);
            if read_ahead == 0 {
                Vec::new()
            } else {
                c.predict(layer as usize + 1, read_ahead)
            }
        };
        let names: Vec<&str> = next
            .iter()
            .filter_map(|(e, _)| x.tensors.get(&(layer + 1, *e as u32)))
            .flatten()
            .map(String::as_str)
            .collect();
        if !names.is_empty() {
            let _enter = h.rt.enter();
            match m.provider.prefetch_tensors(&names, Lane::Prefetch) {
                Ok(p) => h.read_ahead(Some(p)),
                Err(e) => return fail(e),
            }
        }
        WsStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ws_session_json(h: *const WsSession) -> *mut c_char {
    guarded(std::ptr::null_mut(), || {
        let Some(h) = (unsafe { h.as_ref() }) else {
            invalid("null session");
            return std::ptr::null_mut();
        };
        let m = h.current();
        let s = h
            .speculator
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let experts = m.experts.as_ref().map(|x| {
            let c = x.learned.lock().unwrap_or_else(|e| e.into_inner());
            serde_json::json!({"usage": c.learned(), "predictor_skill": c.skill()})
        });
        json_out(&serde_json::json!({
            "root": m.root,
            "model": describe(&m.provider),
            "speculator": s.map(|l| l.root.clone()),
            "experts": experts,
        }))
    })
}
