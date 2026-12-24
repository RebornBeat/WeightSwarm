//! Continuous batching: many requests share every pass over the weights.
//!
//! Decoding is memory-bound — each token streams the whole model — so
//! advancing several sequences in one pass multiplies throughput. Each
//! [`BatchEngine::step`]:
//!
//! 1. admits queued requests up to `max_seqs`, reusing the cached prefix of a
//!    finished conversation when the new prompt extends it;
//! 2. feeds a bounded number of prompt tokens (`prefill_budget`), oldest
//!    prompt first, so a long prompt delays running streams by at most one
//!    bounded slice per step instead of stalling them for its whole length;
//! 3. advances every ready sequence by one token in a single batched pass;
//! 4. retires finished sequences, keeping their caches for reuse.
//!
//! A client that stops listening is dropped as soon as its sink reports it,
//! and a sink that is momentarily full pauses its sequence (back-pressure)
//! without holding up the others.

use crate::engine::{GenParams, Pace};
use crate::kv::{BLOCK, KvCache, KvFormat};
use crate::model::{Model, Run, Want};
use crate::sampler::{Sampler, SamplerConfig};
use crate::spill::{Held, SpillDir};
use std::collections::VecDeque;
use std::sync::Arc;
use ws_core::ObjectId;
use ws_kv::{CacheScope, PrefixCache, TierSpec};
pub use ws_workflow::sched::Class;
use ws_workflow::sched::{self, CostModel, Limits, Policy, Scheduler};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// A stop token was produced.
    Stop,
    /// `max_new` tokens were produced or the context window filled.
    Length,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Ev {
    Token(u32),
    /// Geometric mean of the probabilities the model gave the tokens it produced; sent before `Done` to requests that
    /// asked for it ([`Meta::confidence`]).
    Confidence(f32),
    Done(Finish),
    Failed(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sent {
    Ok,
    /// The receiver cannot take more right now; try again later.
    Full,
    /// The receiver is gone; the sequence should be abandoned.
    Closed,
}

/// Where a sequence's output goes.
pub trait Sink: Send {
    /// Whether an event could be delivered right now.
    fn ready(&self) -> bool;
    /// How many events could be, at least.
    fn room(&self) -> usize {
        if self.ready() { usize::MAX } else { 0 }
    }
    /// Whether the receiver is gone for good (checked every step, so a
    /// vanished client is noticed even while its sequence is paused).
    fn closed(&self) -> bool {
        false
    }
    fn send(&mut self, ev: Ev) -> Sent;
}

pub struct Request {
    pub prompt: Vec<u32>,
    pub params: GenParams,
    pub sampler: SamplerConfig,
    pub sink: Box<dyn Sink>,
    /// Restricts which tokens may be produced (e.g. JSON mode).
    pub constraint: Option<Box<dyn crate::json::Constraint>>,
    pub meta: Meta,
}

/// Who asks and how urgently.
#[derive(Clone, Copy, Debug)]
pub struct Meta {
    /// Cached context is only ever reused between requests with the same salt (see [`ws_kv::CacheScope`]).
    pub salt: [u8; 16],
    pub class: Class,
    /// Report how sure the model was of its output.
    pub confidence: bool,
}

impl Default for Meta {
    fn default() -> Self {
        Meta {
            salt: [0; 16],
            class: Class::Interactive,
            confidence: false,
        }
    }
}

/// Latency targets for the scheduler. With them, interactive requests are admitted and prefilled first and the prompt
/// slice of a step is sized so that running streams keep their token rate; without them prompts are served first come,
/// first served in slices of `prefill_budget`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slo {
    /// Time between tokens of a running stream that a step should stay within, seconds.
    pub itl_s: f64,
    /// Time to first token for interactive requests, seconds. Batch requests that have waited ten times this long are
    /// treated as interactive, so they cannot starve.
    pub ttft_s: f64,
}

#[derive(Clone, Debug)]
pub struct BatchConfig {
    pub max_seqs: usize,
    /// Prompt tokens processed per step across all prefilling sequences.
    pub prefill_budget: usize,
    pub kv: KvFormat,
    /// Finished conversations whose caches are kept for prefix reuse.
    pub idle_caches: usize,
    /// Memory for context blocks kept beyond those conversations, shared between requests with the same salt and
    /// evicted by value (hits, recency, position in the prefix). 0 turns the bridge off.
    pub kv_cache_bytes: u64,
    /// Blocks pushed out of that memory go to files under this directory, up to this many bytes ([`crate::spill`]).
    pub kv_cache_disk: Option<(std::path::PathBuf, u64)>,
    /// Other machines that share their context with this one. Needs `kv_cache_bytes`.
    pub group: Option<Arc<crate::workgroup::Group>>,
    pub slo: Option<Slo>,
    /// Guess up to this many tokens per sequence and step from repetitions in its own text, and check them in the shared
    /// pass (0: off). The output does not change; how much is guessed follows how often guesses were right.
    pub speculate: usize,
}

impl Default for BatchConfig {
    fn default() -> Self {
        BatchConfig {
            max_seqs: 8,
            prefill_budget: 256,
            kv: KvFormat::F32,
            idle_caches: 8,
            kv_cache_bytes: 0,
            kv_cache_disk: None,
            group: None,
            slo: None,
            speculate: 0,
        }
    }
}

struct Seq {
    tokens: Vec<u32>,
    cache: KvCache,
    params: GenParams,
    sampler: Sampler,
    sink: Box<dyn Sink>,
    generated: usize,
    constraint: Option<Box<dyn crate::json::Constraint>>,
    meta: Meta,
    /// Sum of log-probabilities of the produced tokens (only kept when asked for).
    logprob: f64,
    pace: Pace,
}

impl Seq {
    fn prefilled(&self) -> bool {
        self.cache.len() + 1 >= self.tokens.len()
    }

    /// Up to `most` tokens that may come next, from repetitions in the text so far.
    fn draft(&mut self, model: &Model, most: usize) -> Vec<u32> {
        use ws_spec::draft::Drafter;
        let limit = model.cfg.max_seq.min(self.cache.capacity());
        let most = most
            // each guess is one more token to deliver, and the ends of an answer take two more events
            .min(self.sink.room().saturating_sub(4))
            .min(self.params.max_new.saturating_sub(self.generated + 1))
            .min(limit.saturating_sub(self.tokens.len() + 1));
        let g = if most == 0 { 0 } else { self.pace.next(most) };
        if g == 0 {
            return Vec::new();
        }
        ws_spec::draft::NgramDrafter::default()
            .propose(&self.tokens, g, model.cfg.vocab, &mut self.sampler.rng)
            .into_iter()
            .take(g)
            .map(|p| p.token)
            .collect()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepInfo {
    pub prefill_tokens: usize,
    /// Sequences advanced by the batched decode pass.
    pub decoded: usize,
    pub finished: usize,
    pub active: usize,
    pub waiting: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BatchStats {
    pub steps: u64,
    pub prompt_tokens: u64,
    pub reused_prefix_tokens: u64,
    pub generated_tokens: u64,
    /// Sum over steps of the batch size, to compute the mean.
    pub batched_sequences: u64,
    pub cancelled: u64,
    /// Prompt tokens answered by the prefix bridge (part of `reused_prefix_tokens`).
    pub bridge_tokens: u64,
    /// Guessed tokens, and those that were right.
    pub drafted: u64,
    pub accepted: u64,
}

/// What the engine has measured about itself, for the scheduler's cost model (exponential moving averages).
#[derive(Clone, Copy, Debug, Default)]
struct Measured {
    decode_s: f64,
    prefill_token_s: f64,
}

/// Log-probability of token `t` under `logits`.
fn log_prob(logits: &[f32], t: u32) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|x| (*x as f64 - max).exp()).sum();
    logits[t as usize] as f64 - max - sum.ln()
}

fn ewma(old: f64, new: f64) -> f64 {
    if old == 0.0 {
        new
    } else {
        old * 0.8 + new * 0.2
    }
}

/// Receives an engine's counters.
pub type Report = Box<dyn FnMut(&BatchStats) + Send>;

pub struct BatchEngine {
    model: Arc<Model>,
    cfg: BatchConfig,
    waiting: VecDeque<(Request, std::time::Instant)>,
    active: Vec<Seq>,
    idle: Vec<(Vec<u32>, KvCache, [u8; 16])>,
    bridge: Option<PrefixCache<Arc<Held>>>,
    spill: Option<SpillDir>,
    scope: CacheScope,
    measured: Measured,
    started: std::time::Instant,
    pub stats: BatchStats,
    /// Records how long each request waited in the queue before it was admitted.
    pub queue_times: Arc<crate::metrics::Histogram>,
    /// Told the counters of every step before a request learns that it is finished, so nobody sees an answer that is not
    /// counted yet.
    pub report: Option<Report>,
}

/// What the context blocks of an engine set up like this are labelled with.
fn scope_of(cfg: &BatchConfig, identity: ObjectId) -> CacheScope {
    let kv_format = format!("{:?}", cfg.kv);
    match &cfg.group {
        Some(g) => g.scope(kv_format),
        None => CacheScope {
            model: identity,
            tokenizer: identity,
            adapter: None,
            positional: String::new(),
            template: String::new(),
            kv_format,
            security_salt: [0; 16],
        },
    }
}

/// Writes the blocks the cache moved to its second tier into files.
fn settle(bridge: &PrefixCache<Arc<Held>>, dir: Option<&SpillDir>) {
    if let Some(dir) = dir {
        for (h, _) in bridge.placement().filter(|(_, tier)| *tier > 0) {
            h.spill(dir);
        }
    }
}

impl BatchEngine {
    pub fn new(model: Arc<Model>, cfg: BatchConfig) -> BatchEngine {
        let c = &model.cfg;
        let identity = ObjectId::of(
            format!(
                "{} {} {} {} {} {}",
                c.dim, c.layers, c.heads, c.kv_heads, c.head_dim, c.vocab
            )
            .as_bytes(),
        );
        let spill = cfg
            .kv_cache_disk
            .as_ref()
            .filter(|(_, bytes)| cfg.kv_cache_bytes > 0 && *bytes > 0)
            .and_then(|(dir, _)| {
                SpillDir::new(dir)
                    .inspect_err(|e| tracing::warn!("no context cache on disk: {e}"))
                    .ok()
            });
        BatchEngine {
            // One engine serves one loaded model, so the bridge can never mix models; the identity only labels it.
            // Between machines it does, and says all that decides the numbers.
            scope: scope_of(&cfg, identity),
            bridge: (cfg.kv_cache_bytes > 0).then(|| {
                let tier = |name: &str, capacity_bytes| TierSpec {
                    name: name.into(),
                    capacity_bytes,
                };
                let mut tiers = vec![tier("ram", cfg.kv_cache_bytes)];
                if let (Some(_), Some((_, bytes))) = (&spill, &cfg.kv_cache_disk) {
                    tiers.push(tier("disk", *bytes));
                }
                PrefixCache::new(BLOCK, tiers)
            }),
            spill,
            measured: Measured::default(),
            started: std::time::Instant::now(),
            model,
            cfg,
            waiting: VecDeque::new(),
            active: Vec::new(),
            idle: Vec::new(),
            stats: BatchStats::default(),
            queue_times: Arc::default(),
            report: None,
        }
    }

    pub fn submit(&mut self, mut r: Request) {
        if r.prompt.is_empty() {
            let _ = r.sink.send(Ev::Failed(
                "the prompt must contain at least one token".into(),
            ));
            return;
        }
        self.waiting.push_back((r, std::time::Instant::now()));
    }

    pub fn has_work(&self) -> bool {
        !self.waiting.is_empty() || !self.active.is_empty()
    }

    pub fn active(&self) -> usize {
        self.active.len()
    }

    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }

    fn scope_for(&self, salt: [u8; 16]) -> CacheScope {
        CacheScope {
            security_salt: salt,
            ..self.scope.clone()
        }
    }

    /// Hit counters of the prefix bridge, when it is on.
    pub fn bridge_stats(&self) -> Option<ws_kv::cache::Stats> {
        self.bridge.as_ref().map(|b| b.stats())
    }

    /// Bytes of context the prefix bridge holds on disk.
    pub fn bridge_disk_bytes(&self) -> u64 {
        match (&self.bridge, &self.spill) {
            (Some(b), Some(_)) => b.used_bytes(1),
            _ => 0,
        }
    }

    /// Bytes of context the prefix bridge holds in memory.
    pub fn bridge_bytes(&self) -> u64 {
        self.bridge.as_ref().map_or(0, |b| b.used_bytes(0))
    }

    fn take_cache(&mut self, prompt: &[u32], salt: [u8; 16]) -> (KvCache, usize) {
        let (cache, keep) = self.take_idle(prompt, salt);
        let scope = self.scope_for(salt);
        self.adopt(&scope, prompt);
        let Some(bridge) = &mut self.bridge else {
            return (cache, keep);
        };
        // at least one prompt token must still be fed to get logits
        let m = bridge.lookup(&scope, &prompt[..prompt.len() - 1]);
        if m.tokens <= keep {
            return (cache, keep);
        }
        let shape = KvCache::new(&self.model.cfg, self.cfg.kv);
        let blocks: Option<Vec<KvCache>> =
            bridge.handles(&m).iter().map(|h| h.load(&shape)).collect();
        if self.spill.is_some() {
            // what was read back belongs in memory again, and something else may have to leave it
            for h in &m.hashes {
                bridge.promote(h);
            }
            settle(bridge, self.spill.as_ref());
        }
        let Some(blocks) = blocks else {
            // a file was damaged: forget this prefix
            bridge.invalidate_from(&scope, prompt, 0);
            return (cache, keep);
        };
        match KvCache::from_blocks(&blocks) {
            Some(c) if c.len() == m.tokens => {
                self.stats.bridge_tokens += m.tokens as u64;
                (c, m.tokens)
            }
            _ => (cache, keep),
        }
    }

    /// Adds the blocks that arrived from the workgroup for this prompt to the bridge.
    fn adopt(&mut self, scope: &CacheScope, prompt: &[u32]) {
        let (Some(group), Some(bridge)) = (self.cfg.group.clone(), &mut self.bridge) else {
            return;
        };
        let chain = ws_kv::chain_hashes(scope, &prompt[..prompt.len() - 1], BLOCK);
        if !chain.iter().any(|h| group.has_mail(h)) {
            return;
        }
        let here = bridge
            .lookup(scope, &prompt[..prompt.len() - 1])
            .hashes
            .len();
        let shape = KvCache::new(&self.model.cfg, self.cfg.kv);
        let mut new: Vec<Option<KvCache>> = chain[here..]
            .iter()
            .map_while(|h| shape.block_from_bytes(&group.take(h)?))
            .map(Some)
            .collect();
        let until = (here + new.len()) * BLOCK;
        bridge.insert(scope, &prompt[..until], |i| {
            let b = new[i - here].take().expect("each block is asked for once");
            let bytes = b.bytes() as u64;
            (Arc::new(Held::new(b)), bytes)
        });
        settle(bridge, self.spill.as_ref());
        self.publish(&chain[..here + new.len()]);
    }

    /// Lets the workgroup fetch these blocks from here.
    fn publish(&self, chain: &[ws_kv::BlockHash]) {
        let (Some(group), Some(bridge)) = (&self.cfg.group, &self.bridge) else {
            return;
        };
        for h in chain {
            match bridge.get(h) {
                Some(b) => group.publish(*h, b),
                None => break,
            }
        }
        group.tidy();
        if self.measured.prefill_token_s > 0.0 {
            group.prefill_speed(1.0 / self.measured.prefill_token_s);
        }
    }

    fn take_idle(&mut self, prompt: &[u32], salt: [u8; 16]) -> (KvCache, usize) {
        let best = self
            .idle
            .iter()
            .enumerate()
            .filter(|(_, e)| e.2 == salt)
            .map(|(i, (t, _, _))| (t.iter().zip(prompt).take_while(|(a, b)| a == b).count(), i))
            .max();
        // an unrelated prompt gets a fresh cache: recycling an idle one would destroy a conversation that may continue
        let (cache, keep) = match best {
            // the prompt continues the cached conversation: take the cache over, nothing is copied
            Some((n, i)) if n > 0 && n == self.idle[i].0.len() => {
                let mut cache = self.idle.swap_remove(i).1;
                let keep = n.min(prompt.len() - 1).min(cache.len());
                cache.truncate(keep);
                (cache, keep)
            }
            // it only shares a prefix (a common system prompt, a branch): copy that prefix and leave the
            // cached conversation intact so it can still be continued
            Some((n, i)) if n > 0 => {
                let keep = n.min(prompt.len() - 1).min(self.idle[i].1.len());
                (self.idle[i].1.prefix(keep), keep)
            }
            _ => (KvCache::new(&self.model.cfg, self.cfg.kv), 0),
        };
        (cache, keep)
    }

    /// The scheduler for the next step, from the configured targets and what the engine has measured so far.
    fn scheduler(&self) -> Scheduler {
        let max_seqs = self.cfg.max_seqs.max(1);
        let chunk = self.cfg.prefill_budget.max(1).min(u32::MAX as usize) as u32;
        let (policy, itl_target_s, ttft_slo_s) = match self.cfg.slo {
            Some(s) if self.measured.prefill_token_s > 0.0 => (Policy::SloAware, s.itl_s, s.ttft_s),
            // nothing measured yet: a fixed slice until there is
            _ => (Policy::Chunked { chunk }, 0.0, 0.0),
        };
        Scheduler::new(
            policy,
            CostModel {
                base_s: self.measured.decode_s,
                per_decode_s: 0.0, // contained in the measured pass time
                per_prefill_token_s: self.measured.prefill_token_s.max(1e-9),
            },
            Limits {
                max_seqs,
                itl_target_s,
                ttft_slo_s,
            },
        )
    }

    /// Admits requests in the scheduler's order; returns the prompt slice of each running sequence for this step.
    fn admit(&mut self) -> Vec<(usize, usize)> {
        let sched = self.scheduler();
        let aged = self.cfg.slo.map_or(f64::INFINITY, |s| s.ttft_s * 10.0);
        let view =
            |id: usize, prompt: usize, out: usize, class: Class, arrival_s: f64| sched::Request {
                id: id as u32,
                arrival_s,
                prompt_tokens: prompt as u32,
                output_tokens: out as u32,
                class,
            };
        let waiting: Vec<sched::Request> = self
            .waiting
            .iter()
            .enumerate()
            .map(|(i, (r, at))| {
                let class = if at.elapsed().as_secs_f64() > aged {
                    Class::Interactive
                } else {
                    r.meta.class
                };
                let arrival = at.duration_since(self.started).as_secs_f64();
                view(i, r.prompt.len(), r.params.max_new, class, arrival)
            })
            .collect();
        let order = sched.plan(&waiting, &self.running_view(&view)).admit;
        self.take_waiting(&order);
        // what each sequence has left is only known after its cached prefix was found
        sched
            .plan(&[], &self.running_view(&view))
            .prefill
            .into_iter()
            .map(|(i, n)| (i, n as usize))
            .collect()
    }

    fn running_view(
        &self,
        view: &dyn Fn(usize, usize, usize, Class, f64) -> sched::Request,
    ) -> Vec<sched::Seq> {
        self.active
            .iter()
            .enumerate()
            .map(|(i, s)| sched::Seq {
                req: view(i, s.tokens.len(), s.params.max_new, s.meta.class, 0.0),
                prompt_left: (s.tokens.len() - 1).saturating_sub(s.cache.len()) as u32,
                output_left: s.params.max_new.saturating_sub(s.generated) as u32,
                admitted_s: 0.0,
            })
            .collect()
    }

    fn take_waiting(&mut self, order: &[usize]) {
        let mut slots: Vec<Option<(Request, std::time::Instant)>> =
            std::mem::take(&mut self.waiting)
                .into_iter()
                .map(Some)
                .collect();
        let chosen: Vec<_> = order.iter().filter_map(|i| slots[*i].take()).collect();
        self.waiting = slots.into_iter().flatten().collect();
        for (r, queued_at) in chosen {
            self.queue_times.observe(queued_at.elapsed());
            let (cache, reused) = self.take_cache(&r.prompt, r.meta.salt);
            self.stats.prompt_tokens += r.prompt.len() as u64;
            self.stats.reused_prefix_tokens += reused as u64;
            self.active.push(Seq {
                tokens: r.prompt,
                cache,
                params: r.params,
                sampler: Sampler::new(r.sampler),
                sink: r.sink,
                generated: 0,
                constraint: r.constraint,
                meta: r.meta,
                logprob: 0.0,
                pace: Pace::new(true, self.cfg.speculate, 0.0),
            });
        }
    }

    fn retire(&mut self, seq: Seq) {
        let scope = self.scope_for(seq.meta.salt);
        if let Some(bridge) = &mut self.bridge {
            let done = seq.cache.len() / BLOCK * BLOCK;
            bridge.insert(&scope, &seq.tokens[..done], |i| {
                let b = seq.cache.block(i).expect("whole blocks only");
                let bytes = b.bytes() as u64;
                (Arc::new(Held::new(b)), bytes)
            });
            settle(bridge, self.spill.as_ref());
            if self.cfg.group.is_some() {
                // up to the first picture: its numbers mean something else on other machines
                let own = seq.tokens[..done]
                    .iter()
                    .position(|t| *t >= crate::vision::IMAGE_BASE);
                let text = &seq.tokens[..own.unwrap_or(done)];
                self.publish(&ws_kv::chain_hashes(&scope, text, BLOCK));
            }
        }
        self.idle.push((seq.tokens, seq.cache, seq.meta.salt));
        while self.idle.len() > self.cfg.idle_caches {
            self.idle.remove(0);
        }
    }

    /// Runs one scheduling step. Call repeatedly while [`has_work`](Self::has_work).
    pub fn step(&mut self) -> StepInfo {
        let mut info = StepInfo::default();
        self.stats.steps += 1;
        let model = self.model.clone();

        // drop clients that went away, queued or running
        self.waiting.retain(|(r, _)| !r.sink.closed());
        for i in (0..self.active.len()).rev() {
            if self.active[i].sink.closed() {
                let s = self.active.remove(i);
                self.stats.cancelled += 1;
                info.finished += 1;
                self.retire(s);
            }
        }

        // 1. admission, 2. bounded prefill in the scheduler's order
        let slices = self.admit();
        let mut failed: Vec<(usize, String)> = Vec::new();
        let prefill_started = std::time::Instant::now();
        for (i, take) in slices {
            let s = &mut self.active[i];
            let have = s.cache.len();
            let take = take.min(s.tokens.len() - 1 - have);
            match model.forward(&s.tokens[have..have + take], &mut s.cache, Want::None) {
                Ok(_) => info.prefill_tokens += take,
                Err(e) => failed.push((i, e.to_string())),
            }
        }
        if info.prefill_tokens > 0 {
            self.measured.prefill_token_s = ewma(
                self.measured.prefill_token_s,
                prefill_started.elapsed().as_secs_f64() / info.prefill_tokens as f64,
            );
        }

        // 3. one batched decode pass over every ready, listening sequence
        let ready: Vec<usize> = (0..self.active.len())
            .filter(|i| {
                self.active[*i].prefilled()
                    && self.active[*i].sink.ready()
                    && !failed.iter().any(|f| f.0 == *i)
            })
            .collect();
        let mut finished: Vec<(usize, Option<Finish>)> = Vec::new(); // None = abandoned
        if !ready.is_empty() {
            let decode_started = std::time::Instant::now();
            let drafts: Vec<Vec<u32>> = ready
                .iter()
                .map(|&i| self.active[i].draft(&model, self.cfg.speculate))
                .collect();
            let logits = {
                let mut runs: Vec<Run<'_>> = Vec::with_capacity(ready.len());
                let mut rest: &mut [Seq] = &mut self.active;
                let mut offset = 0;
                for (&i, d) in ready.iter().zip(&drafts) {
                    let (_, tail) = std::mem::take(&mut rest).split_at_mut(i - offset);
                    let (head, tail) = tail.split_first_mut().expect("index in range");
                    let last = *head.tokens.last().expect("non-empty");
                    runs.push(Run {
                        cache: &mut head.cache,
                        tokens: std::iter::once(last).chain(d.iter().copied()).collect(),
                    });
                    rest = tail;
                    offset = i + 1;
                }
                model.decode_runs(&mut runs)
            };
            match logits {
                Ok(logits) => {
                    info.decoded = ready.len();
                    self.measured.decode_s = ewma(
                        self.measured.decode_s,
                        decode_started.elapsed().as_secs_f64(),
                    );
                    self.stats.batched_sequences += ready.len() as u64;
                    for ((&i, rows), draft) in ready.iter().zip(&logits).zip(&drafts) {
                        let s = &mut self.active[i];
                        let mut right = 0;
                        // each row was computed as if the guesses before it were right: go on while they are
                        for (j, l) in rows.iter().enumerate() {
                            let t = match &mut s.constraint {
                                None => s.sampler.sample(l, &s.tokens),
                                Some(c) => {
                                    match s.sampler.sample_filtered(l, &s.tokens, &|t| c.allows(t))
                                    {
                                        Some(t) => {
                                            c.advance(t);
                                            t
                                        }
                                        None => {
                                            failed.push((
                                                i,
                                                "no token can continue the constrained output"
                                                    .into(),
                                            ));
                                            break;
                                        }
                                    }
                                }
                            };
                            if s.meta.confidence {
                                s.logprob += log_prob(l, t);
                            }
                            s.tokens.push(t);
                            s.generated += 1;
                            self.stats.generated_tokens += 1;
                            let sent = s.sink.send(Ev::Token(t));
                            let room = model
                                .cfg
                                .max_seq
                                .min(s.cache.capacity())
                                .saturating_sub(s.tokens.len());
                            let end = if sent == Sent::Closed {
                                Some(None)
                            } else if s.params.stop.contains(&t)
                                || s.constraint.as_ref().is_some_and(|c| c.finished())
                            {
                                Some(Some(Finish::Stop))
                            } else if s.generated >= s.params.max_new || room == 0 {
                                Some(Some(Finish::Length))
                            } else {
                                None
                            };
                            let hit = draft.get(j) == Some(&t);
                            right += usize::from(hit);
                            if let Some(how) = end {
                                finished.push((i, how));
                                break;
                            }
                            if !hit {
                                break;
                            }
                        }
                        // the cache holds exactly the tokens before the last one
                        s.cache.truncate(s.tokens.len() - 1);
                        s.pace.observe(draft.len(), right);
                        self.stats.drafted += draft.len() as u64;
                        self.stats.accepted += right as u64;
                    }
                }
                Err(e) => failed.extend(ready.iter().map(|i| (*i, e.to_string()))),
            }
        }
        // sequences that outgrew the window while idle (e.g. paused) are ended cleanly
        for (i, s) in self.active.iter().enumerate() {
            if s.prefilled()
                && model.cfg.max_seq.min(s.cache.capacity()) <= s.cache.len() + 1
                && !finished.iter().any(|f| f.0 == i)
                && !failed.iter().any(|f| f.0 == i)
            {
                finished.push((i, Some(Finish::Length)));
            }
        }

        if let Some(report) = &mut self.report {
            report(&self.stats);
        }
        // 4. retire (highest index first so removals keep earlier indices valid)
        let mut ends: Vec<(usize, Result<Option<Finish>, String>)> = finished
            .into_iter()
            .map(|(i, f)| (i, Ok(f)))
            .chain(failed.into_iter().map(|(i, m)| (i, Err(m))))
            .collect();
        ends.sort_by_key(|e| std::cmp::Reverse(e.0));
        ends.dedup_by_key(|e| e.0);
        for (i, how) in ends {
            let mut s = self.active.remove(i);
            match how {
                Ok(Some(f)) => {
                    if s.meta.confidence && s.generated > 0 {
                        let c = (s.logprob / s.generated as f64).exp();
                        let _ = s.sink.send(Ev::Confidence(c as f32));
                    }
                    let _ = s.sink.send(Ev::Done(f));
                }
                Ok(None) => self.stats.cancelled += 1,
                Err(m) => {
                    let _ = s.sink.send(Ev::Failed(m));
                }
            }
            info.finished += 1;
            self.retire(s);
        }
        info.active = self.active.len();
        info.waiting = self.waiting.len();
        info
    }

    /// Steps until nothing is left (a sink that never becomes ready would spin; callers drain their sinks).
    pub fn run_to_completion(&mut self) {
        while self.has_work() {
            self.step();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Engine;
    use crate::loader::Scheme;
    use crate::testing::{random_tensors, tiny_config};
    use std::sync::Mutex;

    #[derive(Clone, Default)]
    pub struct Collect {
        pub events: Arc<Mutex<Vec<Ev>>>,
        pub capacity: Option<usize>,
        pub closed: Arc<std::sync::atomic::AtomicBool>,
    }

    impl Sink for Collect {
        fn ready(&self) -> bool {
            !self.closed.load(std::sync::atomic::Ordering::SeqCst)
                && self
                    .capacity
                    .is_none_or(|c| self.events.lock().unwrap().len() < c)
        }
        fn closed(&self) -> bool {
            self.closed.load(std::sync::atomic::Ordering::SeqCst)
        }
        fn send(&mut self, ev: Ev) -> Sent {
            if self.closed.load(std::sync::atomic::Ordering::SeqCst) {
                return Sent::Closed;
            }
            self.events.lock().unwrap().push(ev);
            Sent::Ok
        }
    }

    impl Collect {
        fn tokens(&self) -> Vec<u32> {
            self.events
                .lock()
                .unwrap()
                .iter()
                .filter_map(|e| if let Ev::Token(t) = e { Some(*t) } else { None })
                .collect()
        }
        fn finish(&self) -> Option<Finish> {
            self.events
                .lock()
                .unwrap()
                .iter()
                .find_map(|e| if let Ev::Done(f) = e { Some(*f) } else { None })
        }
    }

    fn model() -> Arc<Model> {
        Arc::new(random_tensors(&tiny_config(), 3, Scheme::Hf).model(None, 1))
    }

    fn prompt(n: usize, seed: u64) -> Vec<u32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 33) % 96) as u32
            })
            .collect()
    }

    fn alone(m: &Arc<Model>, p: &[u32], max_new: usize) -> Vec<u32> {
        Engine::new(m.clone(), KvFormat::F32)
            .generate(
                p,
                &GenParams {
                    max_new,
                    stop: vec![],
                },
                &mut Sampler::new(SamplerConfig::greedy()),
            )
            .unwrap()
    }

    fn req(p: Vec<u32>, max_new: usize, sink: &Collect) -> Request {
        Request {
            prompt: p,
            params: GenParams {
                max_new,
                stop: vec![],
            },
            sampler: SamplerConfig::greedy(),
            sink: Box::new(sink.clone()),
            constraint: None,
            meta: Meta::default(),
        }
    }

    #[test]
    fn batched_decoding_is_bit_identical_to_decoding_each_sequence_alone() {
        let m = model();
        let prompts: Vec<Vec<u32>> = vec![
            prompt(5, 1),
            prompt(23, 2),
            prompt(1, 3),
            prompt(40, 4),
            prompt(9, 5),
        ];
        let sinks: Vec<Collect> = prompts.iter().map(|_| Collect::default()).collect();
        let mut be = BatchEngine::new(
            m.clone(),
            BatchConfig {
                max_seqs: 8,
                prefill_budget: 16,
                ..Default::default()
            },
        );
        for (p, s) in prompts.iter().zip(&sinks) {
            be.submit(req(p.clone(), 12, s));
        }
        be.run_to_completion();
        for (p, s) in prompts.iter().zip(&sinks) {
            assert_eq!(s.tokens(), alone(&m, p, 12), "prompt of {} tokens", p.len());
            assert_eq!(s.finish(), Some(Finish::Length));
        }
        assert!(
            be.stats.batched_sequences as f64 / be.stats.steps as f64 > 2.0,
            "sequences really shared passes: {:?}",
            be.stats
        );
    }

    #[test]
    fn a_workgroup_member_continues_from_context_another_one_computed() {
        use crate::workgroup::{Group, GroupConfig};
        let m = model();
        let group = |peers: Vec<std::net::SocketAddr>, key: u8, model: &[u8]| {
            Group::start(GroupConfig {
                listen: "127.0.0.1:0".parse().unwrap(),
                peers,
                key: [key; 32],
                identity: ObjectId::of(model),
            })
            .unwrap()
        };
        let engine = |g: &Arc<Group>, kv: KvFormat| {
            BatchEngine::new(
                m.clone(),
                BatchConfig {
                    kv_cache_bytes: 1 << 26,
                    group: Some(g.clone()),
                    kv,
                    ..Default::default()
                },
            )
        };
        for kv in [KvFormat::F32, KvFormat::Q8_0] {
            let a = group(vec![], 1, b"m");
            let mut first = engine(&a, kv);
            let p = prompt(3 * BLOCK + 5, 77);
            let sa = Collect::default();
            first.submit(req(p.clone(), 6, &sa));
            first.run_to_completion();

            let b = group(vec![a.local_addr()], 1, b"m");
            // strangers: another key, another model
            let c = group(vec![a.local_addr()], 2, b"m");
            let d = group(vec![a.local_addr()], 1, b"other");
            std::thread::sleep(std::time::Duration::from_millis(500));
            let bytes = KvCache::new(&m.cfg, kv).block_bytes();
            for (g, salt, want) in [(&b, 0u8, 3u64), (&b, 9, 0), (&c, 0, 0), (&d, 0, 0)] {
                let scope = CacheScope {
                    security_salt: [salt; 16],
                    ..g.scope(format!("{kv:?}"))
                };
                let before = g.stats().fetched_blocks;
                // nothing measured yet: nothing is fetched; a fast machine computes instead
                for (speed, n) in [(0.0, 0), (1e12, 0), (100.0, want)] {
                    g.prefill_speed(speed);
                    g.prefetch(&scope, &p, bytes);
                    assert_eq!(
                        g.stats().fetched_blocks - before,
                        n,
                        "{kv:?} {salt} {speed}"
                    );
                }
            }
            assert_eq!(a.stats().served_blocks, 3);
            assert!(b.stats().declined > 0);
            assert_eq!(b.stats().fetched_bytes, 3 * (bytes + 8));

            let mut second = engine(&b, kv);
            let sb = Collect::default();
            second.submit(req(p.clone(), 6, &sb));
            second.run_to_completion();
            assert_eq!(second.stats.bridge_tokens, 3 * BLOCK as u64);
            assert_eq!(sb.tokens(), sa.tokens(), "{kv:?}: the same answer");
            // a member that is gone costs nothing but the attempt
            drop(first);
            drop(a);
        }
        let outside = GroupConfig {
            listen: "0.0.0.0:0".parse().unwrap(),
            peers: vec![],
            key: [0; 32],
            identity: ObjectId::of(b"m"),
        };
        assert!(
            Group::start(outside.clone()).is_err(),
            "never on every interface"
        );
        let far = GroupConfig {
            listen: "127.0.0.1:0".parse().unwrap(),
            peers: vec!["8.8.8.8:1".parse().unwrap()],
            ..outside
        };
        assert!(Group::start(far).is_err(), "never with a public address");
    }

    #[test]
    fn requests_joining_mid_flight_get_the_same_answers() {
        let m = model();
        let (pa, pb, pc) = (prompt(10, 11), prompt(30, 12), prompt(4, 13));
        let (sa, sb, sc) = (Collect::default(), Collect::default(), Collect::default());
        let mut be = BatchEngine::new(
            m.clone(),
            BatchConfig {
                max_seqs: 4,
                prefill_budget: 8,
                ..Default::default()
            },
        );
        be.submit(req(pa.clone(), 20, &sa));
        for _ in 0..6 {
            be.step();
        }
        be.submit(req(pb.clone(), 10, &sb));
        for _ in 0..3 {
            be.step();
        }
        be.submit(req(pc.clone(), 15, &sc));
        be.run_to_completion();
        assert_eq!(sa.tokens(), alone(&m, &pa, 20));
        assert_eq!(sb.tokens(), alone(&m, &pb, 10));
        assert_eq!(sc.tokens(), alone(&m, &pc, 15));
    }

    #[test]
    fn a_long_prompt_does_not_stall_running_streams() {
        let m = model();
        let (short, long) = (prompt(3, 21), prompt(200, 22));
        let (ss, sl) = (Collect::default(), Collect::default());
        let mut be = BatchEngine::new(
            m.clone(),
            BatchConfig {
                max_seqs: 4,
                prefill_budget: 20,
                ..Default::default()
            },
        );
        be.submit(req(short, 40, &ss));
        be.step();
        be.step();
        be.submit(req(long.clone(), 5, &sl));
        let mut stalled = 0;
        let mut prefill_steps = 0;
        while sl.tokens().is_empty() {
            let before = ss.tokens().len();
            let info = be.step();
            if info.prefill_tokens > 0 {
                prefill_steps += 1;
                assert!(info.prefill_tokens <= 20, "prefill is bounded per step");
            }
            if ss.finish().is_none() && ss.tokens().len() == before {
                stalled += 1;
            }
        }
        assert_eq!(
            stalled, 0,
            "the running stream advanced on every step while the long prompt was prefilled"
        );
        assert!(
            prefill_steps >= 9,
            "a 200-token prompt took {prefill_steps} bounded slices"
        );
        be.run_to_completion();
        assert_eq!(sl.tokens(), alone(&m, &long, 5));
    }

    #[test]
    fn capacity_queues_requests_and_a_follow_up_reuses_a_finished_cache() {
        let m = model();
        let mut be = BatchEngine::new(
            m.clone(),
            BatchConfig {
                max_seqs: 2,
                prefill_budget: 64,
                ..Default::default()
            },
        );
        let prompts: Vec<Vec<u32>> = (0..5).map(|i| prompt(8 + i, 30 + i as u64)).collect();
        let sinks: Vec<Collect> = (0..5).map(|_| Collect::default()).collect();
        for (p, s) in prompts.iter().zip(&sinks) {
            be.submit(req(p.clone(), 6, s));
        }
        let info = be.step();
        assert_eq!(
            (info.active, info.waiting),
            (2, 3),
            "only max_seqs run at once"
        );
        be.run_to_completion();
        for (p, s) in prompts.iter().zip(&sinks) {
            assert_eq!(s.tokens(), alone(&m, p, 6));
        }
        // a conversation continuing the first one reuses its cache
        let mut next = prompts[0].clone();
        next.extend(sinks[0].tokens());
        next.extend([7, 8, 9]);
        let sn = Collect::default();
        let before = be.stats.reused_prefix_tokens;
        be.submit(req(next.clone(), 4, &sn));
        be.run_to_completion();
        assert!(
            be.stats.reused_prefix_tokens - before >= prompts[0].len() as u64,
            "{:?}",
            be.stats
        );
        assert_eq!(
            sn.tokens(),
            alone(&m, &next, 4),
            "reuse never changes the answer"
        );
    }

    #[test]
    fn a_request_sharing_only_a_prefix_does_not_destroy_the_cached_conversation() {
        let m = model();
        let mut be = BatchEngine::new(
            m.clone(),
            BatchConfig {
                max_seqs: 2,
                prefill_budget: 64,
                ..Default::default()
            },
        );
        let system = prompt(12, 90);
        let (mut pa, mut pb) = (system.clone(), system.clone());
        pa.extend([3, 4, 5, 6]);
        pb.extend([9, 8, 7]);
        let (sa, sb) = (Collect::default(), Collect::default());
        be.submit(req(pa.clone(), 5, &sa));
        be.run_to_completion();
        let before = be.stats.reused_prefix_tokens;
        be.submit(req(pb.clone(), 5, &sb));
        be.run_to_completion();
        assert!(
            be.stats.reused_prefix_tokens - before >= system.len() as u64,
            "B starts from the shared system prompt"
        );
        assert_eq!(
            sb.tokens(),
            alone(&m, &pb, 5),
            "starting from a copied prefix never changes the answer"
        );
        // A's cache survived B: its continuation reuses A's whole history, not just the system prompt
        let mut next = pa.clone();
        next.extend(sa.tokens());
        next.extend([1, 2]);
        let (sn, before) = (Collect::default(), be.stats.reused_prefix_tokens);
        be.submit(req(next.clone(), 4, &sn));
        be.run_to_completion();
        assert!(
            be.stats.reused_prefix_tokens - before >= (pa.len() + 4) as u64,
            "{:?}",
            be.stats
        );
        assert_eq!(sn.tokens(), alone(&m, &next, 4));
    }

    #[test]
    fn stop_tokens_end_a_sequence_and_the_rest_carry_on() {
        let m = model();
        let p = prompt(6, 41);
        let free = alone(&m, &p, 10);
        let stop = free[3];
        let first = free.iter().position(|t| *t == stop).unwrap();
        let (sa, sb) = (Collect::default(), Collect::default());
        let mut be = BatchEngine::new(m.clone(), BatchConfig::default());
        be.submit(Request {
            prompt: p.clone(),
            params: GenParams {
                max_new: 10,
                stop: vec![stop],
            },
            sampler: SamplerConfig::greedy(),
            sink: Box::new(sa.clone()),
            constraint: None,
            meta: Meta::default(),
        });
        be.submit(req(p.clone(), 10, &sb));
        be.run_to_completion();
        assert_eq!(sa.tokens(), free[..=first]);
        assert_eq!(sa.finish(), Some(Finish::Stop));
        assert_eq!(sb.tokens(), free);
    }

    #[test]
    fn a_vanished_client_is_dropped_and_a_slow_one_only_pauses_itself() {
        let m = model();
        let (gone, slow, fast) = (
            Collect::default(),
            Collect {
                capacity: Some(3),
                ..Default::default()
            },
            Collect::default(),
        );
        let mut be = BatchEngine::new(m.clone(), BatchConfig::default());
        let p = prompt(5, 51);
        be.submit(req(p.clone(), 30, &gone));
        be.submit(req(p.clone(), 30, &slow));
        be.submit(req(p.clone(), 30, &fast));
        for _ in 0..4 {
            be.step();
        }
        gone.closed.store(true, std::sync::atomic::Ordering::SeqCst);
        for _ in 0..40 {
            be.step();
        }
        assert_eq!(be.stats.cancelled, 1);
        assert_eq!(
            fast.tokens(),
            alone(&m, &p, 30),
            "the healthy stream was unaffected by both"
        );
        assert_eq!(
            slow.tokens().len(),
            3,
            "the full sink paused its sequence at its capacity"
        );
        assert_eq!(
            (be.active(), be.waiting()),
            (1, 0),
            "only the paused sequence remains: {:?} {:?}",
            be.stats,
            slow.events.lock().unwrap()
        );
        // once the slow client drains, it resumes and still gets the right answer
        let mut guard = 0;
        while be.has_work() && guard < 200 {
            slow.events
                .lock()
                .unwrap()
                .retain(|e| !matches!(e, Ev::Token(_)));
            be.step();
            guard += 1;
        }
        assert!(!be.has_work());
        assert_eq!(slow.finish(), Some(Finish::Length));
    }

    #[test]
    fn bad_input_and_context_limits_are_reported_not_fatal() {
        let m = Arc::new(
            random_tensors(
                &crate::Config {
                    max_seq: 16,
                    ..tiny_config()
                },
                3,
                Scheme::Hf,
            )
            .model(None, 1),
        );
        let (empty, oov, long, ok) = (
            Collect::default(),
            Collect::default(),
            Collect::default(),
            Collect::default(),
        );
        let mut be = BatchEngine::new(m.clone(), BatchConfig::default());
        be.submit(req(vec![], 5, &empty));
        be.submit(req(vec![1, 9999, 3], 5, &oov));
        be.submit(req(prompt(10, 61), 100, &long));
        be.submit(req(prompt(4, 62), 3, &ok));
        be.run_to_completion();
        assert!(matches!(empty.events.lock().unwrap()[0], Ev::Failed(_)));
        assert!(
            matches!(oov.events.lock().unwrap().last(), Some(Ev::Failed(_))),
            "{:?}",
            oov.events.lock().unwrap()
        );
        assert_eq!(
            long.finish(),
            Some(Finish::Length),
            "the context window ends generation cleanly"
        );
        assert!(long.tokens().len() <= 16 - 10);
        assert_eq!(
            ok.tokens(),
            alone(&m, &prompt(4, 62), 3),
            "other sequences are untouched"
        );
    }

    #[test]
    fn sharing_passes_makes_decoding_faster_when_weights_dominate() {
        use ws_quant::formats::Format;
        // a quantized model big enough that streaming the weights is the cost
        let cfg = crate::Config {
            dim: 256,
            heads: 4,
            kv_heads: 4,
            head_dim: 64,
            ffn: 768,
            layers: 2,
            vocab: 1024,
            ..tiny_config()
        };
        let m = Arc::new(random_tensors(&cfg, 9, Scheme::Hf).model(Some(Format::Q8_0), 1));
        let prompts: Vec<Vec<u32>> = (0..8)
            .map(|i| (0..4).map(|j| ((i * 31 + j * 7) % 1000) as u32).collect())
            .collect();
        let time = |batched: bool| {
            let started = std::time::Instant::now();
            if batched {
                let sinks: Vec<Collect> = prompts.iter().map(|_| Collect::default()).collect();
                let mut be = BatchEngine::new(
                    m.clone(),
                    BatchConfig {
                        max_seqs: 8,
                        ..Default::default()
                    },
                );
                for (p, s) in prompts.iter().zip(&sinks) {
                    be.submit(req(p.clone(), 12, s));
                }
                be.run_to_completion();
            } else {
                for p in &prompts {
                    alone(&m, p, 12);
                }
            }
            started.elapsed()
        };
        let best = |batched| (0..3).map(|_| time(batched)).min().unwrap();
        let (seq, bat) = (best(false), best(true));
        assert!(
            bat < seq.mul_f64(0.8),
            "batched {bat:?} vs one-by-one {seq:?}"
        );
    }

    fn with_meta(p: Vec<u32>, max_new: usize, sink: &Collect, salt: u8, class: Class) -> Request {
        let mut r = req(p, max_new, sink);
        r.meta = Meta {
            salt: [salt; 16],
            class,
            confidence: false,
        };
        r
    }

    #[test]
    fn the_prefix_bridge_reuses_blocks_exactly_and_never_across_salts() {
        let m = model();
        for kv in [KvFormat::F32, KvFormat::Tiled] {
            let mut e = BatchEngine::new(
                m.clone(),
                BatchConfig {
                    kv,
                    idle_caches: 0, // only the bridge can answer
                    kv_cache_bytes: 1 << 30,
                    ..Default::default()
                },
            );
            let shared = prompt(3 * BLOCK, 5);
            let mut a = shared.clone();
            a.extend(prompt(9, 6));
            let mut b = shared.clone();
            b.extend(prompt(17, 7));
            let run = |e: &mut BatchEngine, p: &[u32], salt| {
                let s = Collect::default();
                e.submit(with_meta(p.to_vec(), 12, &s, salt, Class::Interactive));
                e.run_to_completion();
                s.tokens()
            };
            let fresh = |p: &[u32]| {
                let mut e = BatchEngine::new(
                    m.clone(),
                    BatchConfig {
                        kv,
                        ..Default::default()
                    },
                );
                run(&mut e, p, 1)
            };
            assert_eq!(run(&mut e, &a, 1), fresh(&a));
            assert_eq!(e.stats.bridge_tokens, 0);
            assert_eq!(
                run(&mut e, &b, 1),
                fresh(&b),
                "{kv:?}: reused blocks changed the output"
            );
            assert_eq!(e.stats.bridge_tokens, 3 * BLOCK as u64);
            // another user's identical prompt gets the same answer without touching those blocks
            assert_eq!(run(&mut e, &b, 2), fresh(&b));
            assert_eq!(
                e.stats.bridge_tokens,
                3 * BLOCK as u64,
                "a salt was crossed"
            );
        }
    }

    #[test]
    fn the_prefix_bridge_stays_within_its_budget() {
        let m = model();
        let one = {
            let mut c = KvCache::new(&m.cfg, KvFormat::F32);
            m.forward(&prompt(BLOCK, 1), &mut c, Want::None).unwrap();
            c.bytes() as u64
        };
        let mut e = BatchEngine::new(
            m,
            BatchConfig {
                idle_caches: 0,
                kv_cache_bytes: one * 3,
                ..Default::default()
            },
        );
        for seed in 0..6 {
            let s = Collect::default();
            e.submit(req(prompt(2 * BLOCK + 3, 100 + seed), 2, &s));
            e.run_to_completion();
            assert!(
                e.bridge_bytes() <= one * 3,
                "{} > {}",
                e.bridge_bytes(),
                one * 3
            );
        }
        assert!(e.bridge_bytes() > 0 && e.bridge_stats().unwrap().drops > 0);
    }

    #[test]
    fn guessing_ahead_changes_the_number_of_steps_and_nothing_else() {
        // without attention and feed-forward the next token depends on the last one only, so greedy text soon runs in a
        // circle, which is what guessing feeds on
        let mut t = random_tensors(&tiny_config(), 3, Scheme::Hf);
        for (name, _, v) in &mut t.tensors {
            if name.ends_with("o_proj.weight") || name.ends_with("down_proj.weight") {
                v.fill(0.0);
            }
        }
        let m = Arc::new(t.model(None, 1));
        // the last has its limit in the middle of a run of right guesses
        let mut loops = prompt(12, 3);
        loops.extend(loops.clone());
        loops.extend(loops.clone());
        let cases = [(loops.clone(), 60), (prompt(30, 4), 60), (loops, 17)];
        let run = |speculate, temperature, kv| {
            let mut e = BatchEngine::new(
                m.clone(),
                BatchConfig {
                    speculate,
                    kv,
                    ..Default::default()
                },
            );
            let sinks: Vec<Collect> = cases.iter().map(|_| Collect::default()).collect();
            for ((p, n), s) in cases.iter().zip(&sinks) {
                let mut r = req(p.clone(), *n, s);
                r.sampler.temperature = temperature;
                r.sampler.seed = 9;
                e.submit(r);
            }
            e.run_to_completion();
            let out: Vec<_> = sinks.iter().map(|s| (s.tokens(), s.finish())).collect();
            (out, e.stats.clone())
        };
        for kv in [KvFormat::F32, KvFormat::Q8_0] {
            let (plain, a) = run(0, 0.0, kv);
            let (guessed, b) = run(6, 0.0, kv);
            assert_eq!(plain, guessed, "{kv:?}");
            assert!(b.accepted > 0 && b.steps < a.steps, "{b:?} against {a:?}");
            assert_eq!(a.generated_tokens, b.generated_tokens);
        }
        // sampling draws the same random numbers in the same order
        let (plain, _) = run(0, 0.8, KvFormat::F32);
        let (guessed, _) = run(6, 0.8, KvFormat::F32);
        assert_eq!(plain, guessed);
    }

    #[test]
    fn blocks_that_leave_memory_come_back_from_disk_exactly_and_leave_no_files() {
        let m = model();
        let dir = tempfile::tempdir().unwrap();
        let files = || {
            std::fs::read_dir(dir.path())
                .unwrap()
                .flatten()
                .filter_map(|d| std::fs::read_dir(d.path()).ok())
                .flat_map(|d| d.flatten())
                .map(|f| f.path())
                .collect::<Vec<_>>()
        };
        for kv in [KvFormat::F32, KvFormat::Tiled, KvFormat::Fp8E4M3] {
            let one = {
                let mut c = KvCache::new(&m.cfg, kv);
                m.forward(&prompt(BLOCK, 1), &mut c, Want::None).unwrap();
                c.bytes() as u64
            };
            let mut e = BatchEngine::new(
                m.clone(),
                BatchConfig {
                    kv,
                    idle_caches: 0,
                    kv_cache_bytes: one * 2,
                    kv_cache_disk: Some((dir.path().to_path_buf(), one * 8)),
                    ..Default::default()
                },
            );
            let run = |e: &mut BatchEngine, seed: u64| {
                let s = Collect::default();
                e.submit(req(prompt(2 * BLOCK + 3, seed), 4, &s));
                e.run_to_completion();
                s.tokens()
            };
            let first: Vec<_> = (0..3).map(|i| run(&mut e, 200 + i)).collect();
            assert_eq!(e.stats.bridge_tokens, 0);
            assert_eq!(files().len(), 4, "{kv:?}: two of three prompts are on disk");
            for (i, want) in first.iter().enumerate() {
                assert_eq!(&run(&mut e, 200 + i as u64), want, "{kv:?}");
            }
            assert_eq!(e.stats.bridge_tokens, 6 * BLOCK as u64, "{kv:?}");
            assert!(e.bridge_bytes() <= one * 2 && e.bridge_disk_bytes() <= one * 8);
            // a damaged file costs a recomputation, not a wrong answer
            for f in files() {
                std::fs::write(f, b"damaged").unwrap();
            }
            for (i, want) in first.iter().enumerate() {
                assert_eq!(&run(&mut e, 200 + i as u64), want, "{kv:?}");
            }
            drop(e);
            assert!(files().is_empty());
        }
    }

    #[test]
    fn with_targets_interactive_requests_overtake_batch_ones_and_batch_ones_still_finish() {
        let m = model();
        let order = |slo| {
            let mut e = BatchEngine::new(
                m.clone(),
                BatchConfig {
                    max_seqs: 1,
                    slo,
                    ..Default::default()
                },
            );
            // one finished request so that the cost model has measurements
            let warm = Collect::default();
            e.submit(req(prompt(40, 1), 3, &warm));
            e.run_to_completion();
            let (bulk, person) = (Collect::default(), Collect::default());
            e.submit(with_meta(prompt(30, 2), 4, &bulk, 0, Class::Batch));
            e.submit(with_meta(prompt(30, 3), 4, &person, 0, Class::Interactive));
            let mut first = None;
            while e.has_work() {
                e.step();
                if first.is_none() {
                    first = match (bulk.tokens().is_empty(), person.tokens().is_empty()) {
                        (false, true) => Some("bulk"),
                        (true, false) => Some("person"),
                        _ => None,
                    };
                }
            }
            assert_eq!((bulk.tokens().len(), person.tokens().len()), (4, 4));
            first.unwrap()
        };
        assert_eq!(
            order(None),
            "bulk",
            "first come, first served without targets"
        );
        assert_eq!(
            order(Some(Slo {
                itl_s: 0.05,
                ttft_s: 60.0
            })),
            "person"
        );
        // a batch request that has waited long enough is no longer overtaken
        assert_eq!(
            order(Some(Slo {
                itl_s: 0.05,
                ttft_s: 0.0
            })),
            "bulk"
        );
    }
}
