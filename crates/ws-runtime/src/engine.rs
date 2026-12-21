//! Generation: prompt prefill with prefix reuse, token-by-token decoding, and
//! exact speculative decoding.
//!
//! Invariant: the cache always holds every context token except the last
//! (the *pending* token), so each decode round feeds the pending token — and
//! any drafted continuation after it — and reads the next distribution off
//! the output.

use crate::kv::{KvCache, KvFormat};
use crate::model::{Model, Want};
use crate::sampler::Sampler;
use crate::{Error, Result};
use std::sync::{Arc, Mutex};
use ws_spec::Dist;
use ws_spec::draft::{Drafter, LanguageModel};
use ws_spec::verify::{verify_greedy, verify_sampling};

#[derive(Clone, Debug)]
pub struct GenParams {
    pub max_new: usize,
    /// Generation ends after emitting any of these.
    pub stop: Vec<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub prompt_tokens: usize,
    /// Prompt tokens served from the existing cache instead of recomputed.
    pub reused_prefix: usize,
    pub generated: usize,
    /// Model passes over the context (each feeds one or more tokens).
    pub forwards: usize,
    pub drafted: usize,
    pub accepted: usize,
}

pub struct Engine {
    model: Arc<Model>,
    cache: KvCache,
    tokens: Vec<u32>,
    pub stats: Stats,
}

impl Engine {
    pub fn new(model: Arc<Model>, kv: KvFormat) -> Engine {
        let cache = KvCache::new(&model.cfg, kv);
        Engine { model, cache, tokens: Vec::new(), stats: Stats::default() }
    }

    pub fn cache(&self) -> &KvCache {
        &self.cache
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Makes the cache hold `prompt[..n-1]`, reusing whatever prefix it
    /// already shares with the previous context.
    pub fn prepare(&mut self, prompt: &[u32]) -> Result<()> {
        if prompt.is_empty() {
            return Err(Error::Context("the prompt must contain at least one token".into()));
        }
        let n = prompt.len();
        let common = self.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let keep = common.min(n - 1).min(self.cache.len());
        self.cache.truncate(keep);
        if n - 1 > keep {
            self.model.forward(&prompt[keep..n - 1], &mut self.cache, Want::None)?;
            self.stats.forwards += 1;
        }
        self.stats.prompt_tokens += n;
        self.stats.reused_prefix += keep;
        self.tokens = prompt.to_vec();
        Ok(())
    }

    fn room(&self) -> usize {
        self.model.cfg.max_seq.min(self.cache.capacity()).saturating_sub(self.cache.len() + 1)
    }

    /// Plain autoregressive generation.
    pub fn generate(&mut self, prompt: &[u32], params: &GenParams, sampler: &mut Sampler) -> Result<Vec<u32>> {
        self.generate_streaming(prompt, params, sampler, &mut |_| true)
    }

    /// Like [`generate`](Self::generate) but reports each token as it is
    /// produced; returning `false` from `on_token` stops generation (e.g. the
    /// client went away).
    pub fn generate_streaming(&mut self, prompt: &[u32], params: &GenParams, sampler: &mut Sampler, on_token: &mut dyn FnMut(u32) -> bool) -> Result<Vec<u32>> {
        self.prepare(prompt)?;
        let mut out = Vec::new();
        while out.len() < params.max_new && self.room() > 0 {
            let pending = *self.tokens.last().expect("prepared");
            let logits = self.model.forward(&[pending], &mut self.cache, Want::Last)?.remove(0);
            self.stats.forwards += 1;
            let t = sampler.sample(&logits, &self.tokens);
            self.tokens.push(t);
            out.push(t);
            self.stats.generated += 1;
            if params.stop.contains(&t) || !on_token(t) {
                break;
            }
        }
        Ok(out)
    }

    /// Speculative generation: `drafter` proposes up to `gamma` tokens, the
    /// model checks them all in one pass, and exact verification keeps the
    /// output distributed as if the model had sampled alone.
    pub fn generate_speculative(&mut self, prompt: &[u32], params: &GenParams, sampler: &mut Sampler, drafter: &mut dyn Drafter, gamma: usize) -> Result<Vec<u32>> {
        self.generate_speculative_streaming(prompt, params, sampler, drafter, gamma, &mut |_| true)
    }

    /// Speculative generation with a per-token callback (see
    /// [`generate_streaming`](Self::generate_streaming)).
    pub fn generate_speculative_streaming(&mut self, prompt: &[u32], params: &GenParams, sampler: &mut Sampler, drafter: &mut dyn Drafter, gamma: usize, on_token: &mut dyn FnMut(u32) -> bool) -> Result<Vec<u32>> {
        self.prepare(prompt)?;
        let vocab = self.model.cfg.vocab;
        let greedy = sampler.cfg.temperature <= 0.0;
        let mut out = Vec::new();
        'rounds: while out.len() < params.max_new && self.room() > 0 {
            // leave space for the drafts, the pending token and the final correction
            let g = gamma.min(self.room().saturating_sub(1)).min(params.max_new - out.len());
            let proposals = if g > 0 { drafter.propose(&self.tokens, g, vocab, &mut sampler.rng) } else { Vec::new() };
            let proposals: Vec<_> = proposals.into_iter().take(g).collect();
            let pending = *self.tokens.last().expect("prepared");
            let base = self.cache.len();
            let mut inputs = vec![pending];
            inputs.extend(proposals.iter().map(|p| p.token));
            let logits = self.model.forward(&inputs, &mut self.cache, Want::All)?;
            self.stats.forwards += 1;
            // target distribution at each position, with the right history for repetition penalties
            let mut history = self.tokens.clone();
            let mut targets: Vec<Dist> = Vec::with_capacity(logits.len());
            for (j, l) in logits.iter().enumerate() {
                targets.push(sampler.distribution(l, &history));
                if let Some(p) = proposals.get(j) {
                    history.push(p.token);
                }
            }
            let outcome = if greedy { verify_greedy(&proposals, &targets) } else { verify_sampling(&proposals, &targets, &mut sampler.rng) };
            self.stats.drafted += proposals.len();
            self.stats.accepted += outcome.accepted;
            for t in outcome.tokens {
                self.tokens.push(t);
                out.push(t);
                self.stats.generated += 1;
                if params.stop.contains(&t) || out.len() >= params.max_new || !on_token(t) {
                    self.cache.truncate((self.tokens.len() - 1).min(base + 1 + proposals.len()));
                    break 'rounds;
                }
            }
            self.cache.truncate(self.tokens.len() - 1);
        }
        Ok(out)
    }
}

/// Wraps a (small) model as a [`LanguageModel`] so it can draft for a larger
/// one. It keeps its own cache and reuses the prefix between calls.
pub struct ModelLm {
    model: Arc<Model>,
    /// Layers to run before the output head (`usize::MAX` = all).
    depth: usize,
    state: Mutex<(KvCache, Vec<u32>)>,
    sampler: crate::sampler::SamplerConfig,
}

impl ModelLm {
    pub fn new(model: Arc<Model>, sampler: crate::sampler::SamplerConfig) -> ModelLm {
        let cache = KvCache::new(&model.cfg, KvFormat::F32);
        ModelLm { model, depth: usize::MAX, state: Mutex::new((cache, Vec::new())), sampler }
    }

    /// A self-speculative drafter: the *same* weights run only through their first `depth` layers and
    /// then the output head. No second model is needed; acceptance depends on how well early layers
    /// already predict the next token (verification keeps the output exact either way).
    pub fn early_exit(model: Arc<Model>, depth: usize, sampler: crate::sampler::SamplerConfig) -> ModelLm {
        let mut m = ModelLm::new(model, sampler);
        m.depth = depth.max(1);
        m
    }
}

impl LanguageModel for ModelLm {
    fn dist(&self, context: &[u32]) -> Dist {
        let mut g = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let (cache, seen) = &mut *g;
        let common = seen.iter().zip(context).take_while(|(a, b)| a == b).count().min(context.len().saturating_sub(1)).min(cache.len());
        cache.truncate(common);
        let logits = self.model.forward_depth(&context[common..], cache, Want::Last, self.depth).ok().and_then(|mut v| v.pop());
        *seen = context.to_vec();
        match logits {
            Some(l) => Sampler::new(self.sampler.clone()).distribution(&l, context),
            None => vec![1.0 / self.model.cfg.vocab as f32; self.model.cfg.vocab],
        }
    }

    fn vocab(&self) -> usize {
        self.model.cfg.vocab
    }
}
