//! Mid-session precision replacement: layers whose weights can be swapped for a higher-precision
//! (or different-format) copy while the model is serving.
//!
//! A model loaded through [`load_model_swappable`] starts in whatever format `LoadOptions::quantize` asks
//! for (say Q4_0, which loads fast and fits in little memory) and a [`PrecisionSwap`] handle then
//! re-reads the layers from the provider in a better format, one layer at a time, replacing each
//! atomically. Requests never stall: a forward pass takes an `Arc` to the layer it is using, so a
//! swap only affects the *next* time a layer is fetched; passes already running finish on the old copy.
//!
//! What this does and does not change:
//! * Only the per-layer weights are swapped. The embedding and output matrices keep their load format,
//!   and mixture-of-experts experts are shared by all layers and are not re-read.
//! * Positions already in a KV cache keep the keys and values the old precision produced; only later
//!   positions use the new weights. A pass that straddles a swap sees some layers in each format.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use crate::{Error, Result};
use ws_provider::WeightProvider;
use ws_quant::Format;

use crate::config::Config;
use crate::loader::{LoadOptions, Scheme, detect_scheme, load_layer, load_model_parts};
use crate::model::{Layer, LayerSource, Model};

/// Layers behind a lock so they can be replaced while other threads read them.
pub struct SwappableLayers {
    layers: RwLock<Vec<Arc<Layer>>>,
    swaps: AtomicUsize,
    cfg: Config,
}

impl SwappableLayers {
    pub fn new(layers: Vec<Layer>, cfg: Config) -> SwappableLayers {
        SwappableLayers {
            layers: RwLock::new(layers.into_iter().map(Arc::new).collect()),
            swaps: AtomicUsize::new(0),
            cfg,
        }
    }

    /// Replaces layer `i` (which must already be validated against the model's config by the caller's
    /// loader; this checks shapes and folds the norm offset).
    pub fn swap(&self, i: usize, mut layer: Layer) -> Result<()> {
        layer.validate(&self.cfg, i)?;
        if self.cfg.arch.norm_plus_one {
            layer.fold_norm_offset();
        }
        let mut layers = self.layers.write().unwrap_or_else(|p| p.into_inner());
        let slot = layers
            .get_mut(i)
            .ok_or_else(|| Error::Config(format!("no layer {i}")))?;
        *slot = Arc::new(layer);
        self.swaps.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Layers replaced so far.
    pub fn swaps(&self) -> usize {
        self.swaps.load(Ordering::Relaxed)
    }
}

impl LayerSource for SwappableLayers {
    fn count(&self) -> usize {
        self.layers.read().unwrap_or_else(|p| p.into_inner()).len()
    }
    fn get(&self, i: usize) -> Result<Arc<Layer>> {
        self.layers
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(i)
            .cloned()
            .ok_or_else(|| Error::Config(format!("no layer {i}")))
    }
    fn resident_bytes(&self) -> usize {
        self.layers
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .map(|l| l.bytes())
            .sum()
    }
}

/// Forwards to a shared [`SwappableLayers`], so the model and the swap handle can both hold it.
struct Shared(Arc<SwappableLayers>);

impl LayerSource for Shared {
    fn count(&self) -> usize {
        self.0.count()
    }
    fn get(&self, i: usize) -> Result<Arc<Layer>> {
        self.0.get(i)
    }
    fn resident_bytes(&self) -> usize {
        self.0.resident_bytes()
    }
}

/// The means of upgrading a loaded model's layers in place.
pub struct PrecisionSwap {
    layers: Arc<SwappableLayers>,
    provider: WeightProvider,
    cfg: Config,
    scheme: Scheme,
    adapter: Option<Arc<crate::lora::Adapter>>,
    experts: Option<Arc<dyn crate::model::ExpertSource>>,
}

impl PrecisionSwap {
    /// Layers replaced so far.
    pub fn swaps(&self) -> usize {
        self.layers.swaps()
    }

    /// Bytes of layer weights currently resident.
    pub fn resident_bytes(&self) -> usize {
        self.layers.resident_bytes()
    }

    /// Re-reads layer `i` from the provider as `to` (`None` keeps the stored precision) and swaps it in.
    pub async fn upgrade_layer(&self, i: usize, to: Option<Format>) -> Result<()> {
        let layer = load_layer(
            &self.provider,
            &self.cfg,
            self.scheme,
            to,
            i,
            self.adapter.as_deref(),
            self.experts.as_ref(),
        )
        .await?;
        self.layers.swap(i, layer)
    }

    /// Upgrades every layer, front to back, and returns how many were replaced. `on_layer` runs after each
    /// swap (progress reporting, or a test pausing to run a request between swaps).
    pub async fn upgrade_all(
        &self,
        to: Option<Format>,
        mut on_layer: impl FnMut(usize),
    ) -> Result<usize> {
        for i in 0..self.cfg.layers {
            self.upgrade_layer(i, to).await?;
            on_layer(i);
        }
        Ok(self.cfg.layers)
    }
}

/// Loads `model` like [`crate::loader::load_model`] but with swappable layers, returning the model and its upgrade handle.
pub async fn load_model_swappable(
    p: &WeightProvider,
    cfg: &Config,
    opts: &LoadOptions,
) -> Result<(Model, PrecisionSwap)> {
    let parts = load_model_parts(p, cfg, opts).await?;
    let scheme = detect_scheme(p.manifest())
        .ok_or_else(|| Error::Config("no Llama-style tensor names found".into()))?;
    for (i, l) in parts.layers.iter().enumerate() {
        l.validate(&parts.cfg, i)?;
    }
    let mut layers = parts.layers;
    if parts.cfg.arch.norm_plus_one {
        layers.iter_mut().for_each(Layer::fold_norm_offset);
    }
    let shared = Arc::new(SwappableLayers::new(layers, parts.cfg.clone()));
    let mut model = Model::with_source(
        parts.cfg.clone(),
        parts.embed,
        Box::new(Shared(shared.clone())),
        parts.final_norm,
        parts.output,
        opts.threads,
    )?;
    model.final_norm_bias = parts.final_norm_bias;
    model.output_bias = parts.output_bias;
    model.loop_gates = Arc::new(crate::loader::load_loop_gates(p, &parts.cfg).await?);
    let experts = parts.experts;
    let model = match experts.clone() {
        Some(e) => model.with_experts(e),
        None => model,
    };
    Ok((
        model,
        PrecisionSwap {
            layers: shared,
            provider: p.clone(),
            cfg: parts.cfg,
            scheme,
            adapter: opts.adapter.clone(),
            experts,
        },
    ))
}
