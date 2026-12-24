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
use ws_spec::lookahead::{self, Lookahead};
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
    /// Adjust the draft length of the speculative methods to how many drafts are accepted (on by default); the length
    /// given to them is then the maximum. Never changes greedy output, and depends on no clock, so sampled output stays
    /// reproducible for a seed.
    pub adaptive: bool,
    /// What drafting one token costs, as a share of a full decode step (0 for n-gram lookup).
    pub draft_cost: f64,
}

/// Chooses each round's draft length from the acceptance seen so far ([`ws_spec::adaptive`]).
pub(crate) struct Pace {
    ctl: Option<ws_spec::adaptive::AdaptiveGamma>,
    rounds_without: u32,
}

impl Pace {
    /// Checking one more position in the same pass costs about a third of a decode step on the CPU kernels.
    const TARGET: ws_spec::portfolio::Target = ws_spec::portfolio::Target {
        step_s: 1.0,
        verify_slope: 0.33,
    };
    /// A method that stopped paying is tried again after this many plain steps, in case the text changed.
    const RETRY: u32 = 16;

    pub(crate) fn new(on: bool, max: usize, draft_cost: f64) -> Pace {
        Pace {
            ctl: (on && max > 0)
                .then(|| ws_spec::adaptive::AdaptiveGamma::new(max, 0.6, draft_cost.max(0.0))),
            rounds_without: 0,
        }
    }

    pub(crate) fn next(&mut self, max: usize) -> usize {
        let Some(c) = &self.ctl else { return max };
        let g = c.choose(&Self::TARGET);
        if g > 0 {
            return g.min(max);
        }
        self.rounds_without += 1;
        if self.rounds_without >= Self::RETRY {
            self.rounds_without = 0;
            return max.min(1);
        }
        0
    }

    pub(crate) fn observe(&mut self, proposed: usize, accepted: usize) {
        if let Some(c) = self.ctl.as_mut().filter(|_| proposed > 0) {
            c.observe(proposed, accepted);
        }
    }
}

impl Engine {
    pub fn new(model: Arc<Model>, kv: KvFormat) -> Engine {
        let cache = KvCache::new(&model.cfg, kv);
        Engine {
            model,
            cache,
            tokens: Vec::new(),
            stats: Stats::default(),
            adaptive: true,
            draft_cost: 0.0,
        }
    }

    pub fn model(&self) -> &Arc<Model> {
        &self.model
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
            return Err(Error::Context(
                "the prompt must contain at least one token".into(),
            ));
        }
        let n = prompt.len();
        let common = self
            .tokens
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let keep = common.min(n - 1).min(self.cache.len());
        self.cache.truncate(keep);
        if n - 1 > keep {
            self.model
                .forward(&prompt[keep..n - 1], &mut self.cache, Want::None)?;
            self.stats.forwards += 1;
        }
        self.stats.prompt_tokens += n;
        self.stats.reused_prefix += keep;
        self.tokens = prompt.to_vec();
        Ok(())
    }

    fn room(&self) -> usize {
        self.model
            .cfg
            .max_seq
            .min(self.cache.capacity())
            .saturating_sub(self.cache.len() + 1)
    }

    /// Plain autoregressive generation.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        sampler: &mut Sampler,
    ) -> Result<Vec<u32>> {
        self.generate_streaming(prompt, params, sampler, &mut |_| true)
    }

    /// Like [`generate`](Self::generate) but reports each token as it is
    /// produced; returning `false` from `on_token` stops generation (e.g. the
    /// client went away).
    pub fn generate_streaming(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        sampler: &mut Sampler,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        self.prepare(prompt)?;
        let mut out = Vec::new();
        while out.len() < params.max_new && self.room() > 0 {
            let pending = *self.tokens.last().expect("prepared");
            let logits = self
                .model
                .forward(&[pending], &mut self.cache, Want::Last)?
                .remove(0);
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
    pub fn generate_speculative(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        sampler: &mut Sampler,
        drafter: &mut dyn Drafter,
        gamma: usize,
    ) -> Result<Vec<u32>> {
        self.generate_speculative_streaming(prompt, params, sampler, drafter, gamma, &mut |_| true)
    }

    /// Speculative generation with a per-token callback (see
    /// [`generate_streaming`](Self::generate_streaming)).
    pub fn generate_speculative_streaming(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        sampler: &mut Sampler,
        drafter: &mut dyn Drafter,
        gamma: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        self.prepare(prompt)?;
        let vocab = self.model.cfg.vocab;
        let greedy = sampler.cfg.temperature <= 0.0;
        let mut out = Vec::new();
        let mut pace = Pace::new(self.adaptive, gamma, self.draft_cost);
        'rounds: while out.len() < params.max_new && self.room() > 0 {
            // leave space for the drafts, the pending token and the final correction
            let g = gamma
                .min(self.room().saturating_sub(1))
                .min(params.max_new - out.len());
            let g = pace.next(g);
            let proposals = if g > 0 {
                drafter.propose(&self.tokens, g, vocab, &mut sampler.rng)
            } else {
                Vec::new()
            };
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
            let outcome = if greedy {
                verify_greedy(&proposals, &targets)
            } else {
                verify_sampling(&proposals, &targets, &mut sampler.rng)
            };
            self.stats.drafted += proposals.len();
            self.stats.accepted += outcome.accepted;
            pace.observe(proposals.len(), outcome.accepted);
            for t in outcome.tokens {
                self.tokens.push(t);
                out.push(t);
                self.stats.generated += 1;
                if params.stop.contains(&t) || !on_token(t) || out.len() >= params.max_new {
                    self.cache
                        .truncate((self.tokens.len() - 1).min(base + 1 + proposals.len()));
                    break 'rounds;
                }
            }
            self.cache.truncate(self.tokens.len() - 1);
        }
        Ok(out)
    }
}

impl Engine {
    /// Generation with Medusa draft heads: after every verification pass the heads read the hidden state at
    /// the last accepted position and propose the next `gamma` tokens, which the following pass checks.
    /// Verification is the speculative-decoding verification, so greedy output is **identical to
    /// [`generate`](Self::generate)** and sampled output has the model's distribution; only the number of
    /// passes changes (and with it the speed, when the heads guess well).
    pub fn generate_medusa(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        sampler: &mut Sampler,
        heads: &crate::medusa::MedusaHeads,
        gamma: usize,
    ) -> Result<Vec<u32>> {
        self.generate_medusa_streaming(prompt, params, sampler, heads, gamma, &mut |_| true)
    }

    pub fn generate_medusa_streaming(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        sampler: &mut Sampler,
        heads: &crate::medusa::MedusaHeads,
        gamma: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        self.prepare(prompt)?;
        let vocab = self.model.cfg.vocab;
        let greedy = sampler.cfg.temperature <= 0.0;
        let mut out = Vec::new();
        // hidden state whose heads propose the tokens after the next one; none until a pass has run
        let mut carry: Option<Vec<f32>> = None;
        let mut pace = Pace::new(self.adaptive, gamma, self.draft_cost);
        'rounds: while out.len() < params.max_new && self.room() > 0 {
            let g = gamma
                .min(heads.len())
                .min(self.room().saturating_sub(1))
                .min(params.max_new - out.len());
            let g = pace.next(g);
            let proposals: Vec<ws_spec::verify::Proposal> = match (&carry, g > 0) {
                (Some(h), true) => heads
                    .propose(&self.model, h, g)
                    .into_iter()
                    .map(|t| ws_spec::verify::Proposal::deterministic(t, vocab))
                    .collect(),
                _ => Vec::new(),
            };
            let pending = *self.tokens.last().expect("prepared");
            let base = self.cache.len();
            let mut inputs = vec![pending];
            inputs.extend(proposals.iter().map(|p| p.token));
            let (hidden, logits) = self.model.forward_with_hidden(&inputs, &mut self.cache)?;
            self.stats.forwards += 1;
            let mut history = self.tokens.clone();
            let mut targets: Vec<Dist> = Vec::with_capacity(logits.len());
            for (j, l) in logits.iter().enumerate() {
                targets.push(sampler.distribution(l, &history));
                if let Some(p) = proposals.get(j) {
                    history.push(p.token);
                }
            }
            let outcome = if greedy {
                verify_greedy(&proposals, &targets)
            } else {
                verify_sampling(&proposals, &targets, &mut sampler.rng)
            };
            self.stats.drafted += proposals.len();
            self.stats.accepted += outcome.accepted;
            pace.observe(proposals.len(), outcome.accepted);
            carry = hidden.into_iter().nth(outcome.accepted);
            for t in outcome.tokens {
                self.tokens.push(t);
                out.push(t);
                self.stats.generated += 1;
                if params.stop.contains(&t) || !on_token(t) || out.len() >= params.max_new {
                    self.cache
                        .truncate((self.tokens.len() - 1).min(base + 1 + proposals.len()));
                    break 'rounds;
                }
            }
            self.cache.truncate(self.tokens.len() - 1);
        }
        Ok(out)
    }
}

impl Engine {
    /// Generation with a DFlash block-diffusion drafter (lever 92): each round the drafter fills a whole block in one
    /// pass from the target's own features, the target checks the block in one pass. Greedy output is **identical to
    /// [`generate`](Self::generate)**. The prompt is processed whole (the drafter needs features at every position), so
    /// no cached prefix is reused.
    pub fn generate_dflash(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        sampler: &mut Sampler,
        draft: &crate::dflash::DFlashDraft,
    ) -> Result<Vec<u32>> {
        self.generate_dflash_streaming(prompt, params, sampler, draft, &mut |_| true)
    }

    pub fn generate_dflash_streaming(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        sampler: &mut Sampler,
        draft: &crate::dflash::DFlashDraft,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        if prompt.is_empty() {
            return Err(Error::Context(
                "the prompt must contain at least one token".into(),
            ));
        }
        self.cache.truncate(0);
        self.tokens = prompt.to_vec();
        self.stats.prompt_tokens += prompt.len();
        let mut out = Vec::new();
        if params.max_new == 0 || self.model.cfg.max_seq.min(self.cache.capacity()) <= prompt.len()
        {
            return Ok(out);
        }
        let ids = &draft.target_layer_ids;
        let (mut feats, logits) = self.model.forward_features(prompt, &mut self.cache, ids)?;
        self.stats.forwards += 1;
        let first = sampler.sample(logits.last().expect("a non-empty prompt"), &self.tokens);
        self.tokens.push(first);
        out.push(first);
        self.stats.generated += 1;
        if params.stop.contains(&first) || !on_token(first) {
            return Ok(out);
        }
        let mut st = draft.new_state();
        let vocab = self.model.cfg.vocab;
        let greedy = sampler.cfg.temperature <= 0.0;
        'rounds: while out.len() < params.max_new && self.room() > 0 {
            let pending = *self.tokens.last().expect("prepared");
            let g = (draft.block_size - 1)
                .min(self.room().saturating_sub(1))
                .min(params.max_new - out.len());
            let proposals: Vec<ws_spec::verify::Proposal> = if g > 0 {
                draft
                    .draft(&self.model, &mut st, &std::mem::take(&mut feats), pending)?
                    .into_iter()
                    .take(g)
                    .map(|t| ws_spec::verify::Proposal::deterministic(t, vocab))
                    .collect()
            } else {
                Vec::new()
            };
            let base = self.cache.len();
            let mut inputs = vec![pending];
            inputs.extend(proposals.iter().map(|p| p.token));
            let (round_feats, logits) =
                self.model.forward_features(&inputs, &mut self.cache, ids)?;
            self.stats.forwards += 1;
            let mut history = self.tokens.clone();
            let mut targets: Vec<Dist> = Vec::with_capacity(logits.len());
            for (j, l) in logits.iter().enumerate() {
                targets.push(sampler.distribution(l, &history));
                if let Some(p) = proposals.get(j) {
                    history.push(p.token);
                }
            }
            let outcome = if greedy {
                verify_greedy(&proposals, &targets)
            } else {
                verify_sampling(&proposals, &targets, &mut sampler.rng)
            };
            self.stats.drafted += proposals.len();
            self.stats.accepted += outcome.accepted;
            // features of the positions the target has now confirmed (the pending token and the accepted drafts)
            let keep = (outcome.accepted + 1).min(round_feats.len());
            feats.extend(round_feats.into_iter().take(keep));
            for t in outcome.tokens {
                self.tokens.push(t);
                out.push(t);
                self.stats.generated += 1;
                if params.stop.contains(&t) || !on_token(t) || out.len() >= params.max_new {
                    self.cache
                        .truncate((self.tokens.len() - 1).min(base + 1 + proposals.len()));
                    break 'rounds;
                }
            }
            self.cache.truncate(self.tokens.len() - 1);
        }
        Ok(out)
    }

    /// Generation with the checkpoint's own MTP head as the drafter (lever 91). Same verification as speculative
    /// decoding, so greedy output is **identical to [`generate`](Self::generate)**; the head only changes how many
    /// main-model passes it takes. The prompt is processed with hidden states kept (the head needs them), so no
    /// cached prefix is reused.
    pub fn generate_mtp(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        sampler: &mut Sampler,
        head: &crate::mtp::MtpHead,
        gamma: usize,
    ) -> Result<Vec<u32>> {
        self.generate_mtp_streaming(prompt, params, sampler, head, gamma, &mut |_| true)
    }

    pub fn generate_mtp_streaming(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        sampler: &mut Sampler,
        head: &crate::mtp::MtpHead,
        gamma: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        if prompt.is_empty() {
            return Err(Error::Context(
                "the prompt must contain at least one token".into(),
            ));
        }
        let n = prompt.len();
        self.cache.truncate(0);
        let mut carry: Vec<(Vec<f32>, u32)> = Vec::new();
        if n > 1 {
            let hidden = self
                .model
                .forward_hidden(&prompt[..n - 1], &mut self.cache)?;
            self.stats.forwards += 1;
            // pair p is (h_{p-1}, x_p) for p = 1..n-1
            carry = (1..n).map(|p| (hidden[p - 1].clone(), prompt[p])).collect();
        }
        self.stats.prompt_tokens += n;
        self.tokens = prompt.to_vec();
        let mut st = head.new_state();
        let vocab = self.model.cfg.vocab;
        let greedy = sampler.cfg.temperature <= 0.0;
        let mut out = Vec::new();
        let mut pace = Pace::new(self.adaptive, gamma, self.draft_cost);
        'rounds: while out.len() < params.max_new && self.room() > 0 {
            let g = gamma
                .min(self.room().saturating_sub(1))
                .min(params.max_new - out.len());
            // the head reads the tokens as it drafts, so it always drafts at least one
            let g = pace.next(g).max(1).min(g);
            let proposals: Vec<ws_spec::verify::Proposal> = if g > 0 && !carry.is_empty() {
                head.draft(&self.model, &mut st, &carry, g)?
                    .into_iter()
                    .map(|t| ws_spec::verify::Proposal::deterministic(t, vocab))
                    .collect()
            } else {
                Vec::new()
            };
            if !proposals.is_empty() {
                carry.clear();
            }
            let pending = *self.tokens.last().expect("prepared");
            let base = self.cache.len();
            let mut inputs = vec![pending];
            inputs.extend(proposals.iter().map(|p| p.token));
            let (hidden, logits) = self.model.forward_with_hidden(&inputs, &mut self.cache)?;
            self.stats.forwards += 1;
            let mut history = self.tokens.clone();
            let mut targets: Vec<Dist> = Vec::with_capacity(logits.len());
            for (j, l) in logits.iter().enumerate() {
                targets.push(sampler.distribution(l, &history));
                if let Some(p) = proposals.get(j) {
                    history.push(p.token);
                }
            }
            let outcome = if greedy {
                verify_greedy(&proposals, &targets)
            } else {
                verify_sampling(&proposals, &targets, &mut sampler.rng)
            };
            self.stats.drafted += proposals.len();
            self.stats.accepted += outcome.accepted;
            pace.observe(proposals.len(), outcome.accepted);
            // the pairs the head has not seen: emitted token at position p pairs with the hidden state of position p-1
            let first_pos = self.tokens.len();
            for (j, t) in outcome.tokens.iter().enumerate() {
                if let Some(h) = hidden.get(j) {
                    carry.push((h.clone(), *t));
                }
                let _ = first_pos;
            }
            for t in outcome.tokens {
                self.tokens.push(t);
                out.push(t);
                self.stats.generated += 1;
                if params.stop.contains(&t) || !on_token(t) || out.len() >= params.max_new {
                    self.cache
                        .truncate((self.tokens.len() - 1).min(base + 1 + proposals.len()));
                    break 'rounds;
                }
            }
            self.cache.truncate(self.tokens.len() - 1);
        }
        Ok(out)
    }
}

impl Engine {
    /// Lookahead (Jacobi) decoding: each round feeds a token tree (the pending token, a Jacobi chain of
    /// guesses and pooled n-gram continuations, see [`ws_spec::lookahead`]) in one pass, then emits what the
    /// model itself would emit, following a branch only while it holds exactly that token.
    ///
    /// The output is **identical to [`generate`](Self::generate)** for the same sampler and seed, at any
    /// temperature: every node's logits equal those of its branch run alone, and tokens are drawn from them
    /// one at a time in the same order, so the sampler consumes its randomness exactly as plain decoding does.
    /// Only the number of model passes changes.
    pub fn generate_lookahead(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        sampler: &mut Sampler,
        la: &mut Lookahead,
    ) -> Result<Vec<u32>> {
        self.generate_lookahead_streaming(prompt, params, sampler, la, &mut |_| true)
    }

    pub fn generate_lookahead_streaming(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        sampler: &mut Sampler,
        la: &mut Lookahead,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        self.prepare(prompt)?;
        la.reset();
        la.seed(prompt);
        let mut out = Vec::new();
        while out.len() < params.max_new && self.room() > 0 {
            let base = self.cache.len();
            let plan = la.plan(&self.tokens, self.room() - 1);
            let mut pass = self.model.forward_tree_lazy(
                &plan.tree.tokens,
                &plan.tree.parents,
                &mut self.cache,
            )?;
            self.stats.forwards += 1;
            let want = params.max_new - out.len();
            let mut history = self.tokens.clone();
            let mut stopped = false;
            // the output head runs only where it is needed: the root and the Jacobi chain up front, one
            // matrix product for all of them, and any other node only if the walk reaches it
            let mut logits: Vec<Option<Vec<f32>>> = vec![None; plan.tree.len()];
            let eager: Vec<usize> = std::iter::once(0)
                .chain(plan.chain.iter().copied())
                .collect();
            for (n, l) in eager.iter().zip(pass.logits(&eager)) {
                logits[*n] = Some(l);
            }
            let walk = lookahead::walk(&plan.tree, |node| {
                let l = logits[node].get_or_insert_with(|| pass.logits(&[node]).remove(0));
                let t = sampler.sample(l, &history);
                history.push(t);
                let last = history.len() - self.tokens.len() >= want || params.stop.contains(&t);
                (t, last)
            });
            // the model's own best guess at the root and chain nodes feeds the Jacobi iteration (it never
            // decides what is emitted); other nodes' entries are not read
            let mut argmax = vec![0u32; plan.tree.len()];
            for n in &eager {
                if let Some(l) = &logits[*n] {
                    argmax[*n] = l
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
                        .map_or(0, |x| x.0 as u32);
                }
            }
            la.observe(&plan, &argmax, &walk);
            self.stats.drafted += plan.tree.len() - 1;
            self.stats.accepted += walk.path.len();
            // keep the root and the matched branch: the cache holds every context token but the newest
            let mut keep = vec![0];
            keep.extend(&walk.path);
            self.cache.keep_path(base, &keep);
            for t in walk.emitted {
                self.tokens.push(t);
                out.push(t);
                self.stats.generated += 1;
                if params.stop.contains(&t) || !on_token(t) {
                    stopped = true;
                    break;
                }
            }
            if stopped {
                self.cache.truncate(self.tokens.len() - 1);
                break;
            }
        }
        Ok(out)
    }
}

/// Drafting with a model: another, smaller one, or the target itself cut off after `depth` layers.
#[derive(Clone)]
pub struct DraftModel {
    pub model: Arc<Model>,
    /// Layers to run before the output head; `None` runs them all.
    pub depth: Option<usize>,
    pub gamma: usize,
}

impl DraftModel {
    /// Checks that `self` can draft for `target`.
    pub fn check(&self, target: &Model) -> Result<()> {
        if self.model.cfg.vocab != target.cfg.vocab {
            return Err(Error::Config(format!(
                "the draft model has {} tokens in its vocabulary, the target {}; they must share a tokenizer",
                self.model.cfg.vocab, target.cfg.vocab
            )));
        }
        if let Some(d) = self.depth
            && (d == 0 || d >= self.model.cfg.layers)
        {
            return Err(Error::Config(format!(
                "early exit after {d} layers: choose between 1 and {}",
                self.model.cfg.layers.saturating_sub(1)
            )));
        }
        if let (Some(d), Some(l)) = (self.depth, self.model.cfg.arch.looped)
            && d > l.first
        {
            return Err(Error::Config(format!(
                "this model repeats layers {} to {}; early exit has to come before them",
                l.first + 1,
                l.first + l.layers
            )));
        }
        Ok(())
    }

    /// Cost of a drafted token relative to a step of `target`, by weight bytes read.
    pub fn cost(&self, target: &Model) -> f64 {
        let share = self
            .depth
            .map_or(1.0, |d| d as f64 / self.model.cfg.layers.max(1) as f64);
        share * self.model.bytes() as f64 / target.bytes().max(1) as f64
    }

    pub fn drafter(
        &self,
        sampler: &crate::sampler::SamplerConfig,
    ) -> ws_spec::draft::ModelDrafter<ModelLm> {
        match self.depth {
            Some(d) => {
                ModelLm::early_exit(self.model.clone(), d, sampler.clone()).drafter("early exit")
            }
            None => ModelLm::new(self.model.clone(), sampler.clone()).drafter("draft model"),
        }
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
        ModelLm {
            model,
            depth: usize::MAX,
            state: Mutex::new((cache, Vec::new())),
            sampler,
        }
    }

    /// A self-speculative drafter: the *same* weights run only through their first `depth` layers and
    /// then the output head. No second model is needed; acceptance depends on how well early layers
    /// already predict the next token (verification keeps the output exact either way).
    pub fn early_exit(
        model: Arc<Model>,
        depth: usize,
        sampler: crate::sampler::SamplerConfig,
    ) -> ModelLm {
        let mut m = ModelLm::new(model, sampler);
        m.depth = depth.max(1);
        m
    }

    /// A drafter around this model.
    pub fn drafter(self, label: &str) -> ws_spec::draft::ModelDrafter<ModelLm> {
        ws_spec::draft::ModelDrafter {
            model: self,
            label: label.to_string(),
        }
    }
}

impl LanguageModel for ModelLm {
    fn dist(&self, context: &[u32]) -> Dist {
        let mut g = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let (cache, seen) = &mut *g;
        let common = seen
            .iter()
            .zip(context)
            .take_while(|(a, b)| a == b)
            .count()
            .min(context.len().saturating_sub(1))
            .min(cache.len());
        cache.truncate(common);
        let logits = self
            .model
            .forward_depth(&context[common..], cache, Want::Last, self.depth)
            .ok()
            .and_then(|mut v| v.pop());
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

#[cfg(test)]
mod pace_tests {
    use super::*;
    use crate::loader::Scheme;
    use crate::sampler::SamplerConfig;
    use crate::testing::{random_tensors, tiny_config};
    use ws_spec::verify::Proposal;

    /// Proposes the same token every time.
    struct Always(u32);
    impl Drafter for Always {
        fn name(&self) -> &str {
            "always"
        }
        fn propose(
            &mut self,
            _: &[u32],
            gamma: usize,
            vocab: usize,
            _: &mut ws_telemetry::stats::Rng,
        ) -> Vec<Proposal> {
            vec![Proposal::deterministic(self.0, vocab); gamma]
        }
    }

    fn drafted(adaptive: bool, sampler: SamplerConfig) -> (Vec<u32>, usize, usize) {
        let m = Arc::new(random_tensors(&tiny_config(), 3, Scheme::Hf).model(None, 1));
        let mut e = Engine::new(m, KvFormat::F32);
        e.adaptive = adaptive;
        let params = GenParams {
            max_new: 80,
            stop: vec![],
        };
        let out = e
            .generate_speculative(
                &[1, 2, 3],
                &params,
                &mut Sampler::new(sampler),
                &mut Always(95),
                4,
            )
            .unwrap();
        (out, e.stats.drafted, e.stats.accepted)
    }

    #[test]
    fn a_drafter_that_is_never_right_is_soon_left_alone_without_changing_the_output() {
        let (fixed, many, _) = drafted(false, SamplerConfig::greedy());
        let (adaptive, few, accepted) = drafted(true, SamplerConfig::greedy());
        assert_eq!(fixed, adaptive);
        assert!(accepted < 10, "the drafts were meant to be bad: {accepted}");
        assert!(
            few * 4 < many,
            "{few} drafted with adaptation, {many} without"
        );
        assert!(few > 4, "it is still tried now and then");
    }

    #[test]
    fn a_perfect_drafter_keeps_its_full_length() {
        let mut p = Pace::new(true, 6, 0.0);
        for _ in 0..30 {
            let g = p.next(6);
            p.observe(g, g);
        }
        assert_eq!(p.next(6), 6);
        assert_eq!(p.next(2), 2, "never more than there is room for");
        assert_eq!(Pace::new(false, 5, 0.0).next(5), 5);
    }

    #[test]
    fn sampled_output_is_reproducible_with_adaptation() {
        let s = SamplerConfig {
            temperature: 0.9,
            seed: 7,
            ..SamplerConfig::greedy()
        };
        assert_eq!(drafted(true, s.clone()), drafted(true, s));
    }
}
