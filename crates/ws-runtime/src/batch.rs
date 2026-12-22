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

use crate::engine::GenParams;
use crate::kv::{KvCache, KvFormat};
use crate::model::{Model, Slot, Want};
use crate::sampler::{Sampler, SamplerConfig};
use std::collections::VecDeque;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// A stop token was produced.
    Stop,
    /// `max_new` tokens were produced or the context window filled.
    Length,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ev {
    Token(u32),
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
}

#[derive(Clone, Debug)]
pub struct BatchConfig {
    pub max_seqs: usize,
    /// Prompt tokens processed per step across all prefilling sequences.
    pub prefill_budget: usize,
    pub kv: KvFormat,
    /// Finished conversations whose caches are kept for prefix reuse.
    pub idle_caches: usize,
}

impl Default for BatchConfig {
    fn default() -> Self {
        BatchConfig {
            max_seqs: 8,
            prefill_budget: 256,
            kv: KvFormat::F32,
            idle_caches: 8,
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
}

impl Seq {
    fn prefilled(&self) -> bool {
        self.cache.len() + 1 >= self.tokens.len()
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
}

pub struct BatchEngine {
    model: Arc<Model>,
    cfg: BatchConfig,
    waiting: VecDeque<(Request, std::time::Instant)>,
    active: Vec<Seq>,
    idle: Vec<(Vec<u32>, KvCache)>,
    pub stats: BatchStats,
    /// Records how long each request waited in the queue before it was admitted.
    pub queue_times: Arc<crate::metrics::Histogram>,
}

impl BatchEngine {
    pub fn new(model: Arc<Model>, cfg: BatchConfig) -> BatchEngine {
        BatchEngine {
            model,
            cfg,
            waiting: VecDeque::new(),
            active: Vec::new(),
            idle: Vec::new(),
            stats: BatchStats::default(),
            queue_times: Arc::default(),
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

    fn take_cache(&mut self, prompt: &[u32]) -> (KvCache, usize) {
        let best = self
            .idle
            .iter()
            .enumerate()
            .map(|(i, (t, _))| (t.iter().zip(prompt).take_while(|(a, b)| a == b).count(), i))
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

    fn admit(&mut self) {
        while self.active.len() < self.cfg.max_seqs.max(1) {
            let Some((r, queued_at)) = self.waiting.pop_front() else {
                break;
            };
            self.queue_times.observe(queued_at.elapsed());
            let (cache, reused) = self.take_cache(&r.prompt);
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
            });
        }
    }

    fn retire(&mut self, seq: Seq) {
        self.idle.push((seq.tokens, seq.cache));
        while self.idle.len() > self.cfg.idle_caches {
            self.idle.remove(0);
        }
    }

    /// Runs one scheduling step. Call repeatedly while [`has_work`](Self::has_work).
    pub fn step(&mut self) -> StepInfo {
        let mut info = StepInfo::default();
        self.admit();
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

        // 2. bounded prefill, earliest-admitted first
        let mut budget = self.cfg.prefill_budget.max(1);
        let mut failed: Vec<(usize, String)> = Vec::new();
        for (i, s) in self.active.iter_mut().enumerate() {
            if budget == 0 {
                break;
            }
            if s.prefilled() {
                continue;
            }
            let have = s.cache.len();
            let take = (s.tokens.len() - 1 - have).min(budget);
            match model.forward(&s.tokens[have..have + take], &mut s.cache, Want::None) {
                Ok(_) => {
                    budget -= take;
                    info.prefill_tokens += take;
                }
                Err(e) => failed.push((i, e.to_string())),
            }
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
            let logits = {
                let mut slots: Vec<Slot<'_>> = Vec::with_capacity(ready.len());
                let mut rest: &mut [Seq] = &mut self.active;
                let mut offset = 0;
                for &i in &ready {
                    let (_, tail) = std::mem::take(&mut rest).split_at_mut(i - offset);
                    let (head, tail) = tail.split_first_mut().expect("index in range");
                    slots.push(Slot {
                        token: *head.tokens.last().expect("non-empty"),
                        cache: &mut head.cache,
                    });
                    rest = tail;
                    offset = i + 1;
                }
                model.decode_batch(&mut slots)
            };
            match logits {
                Ok(logits) => {
                    info.decoded = ready.len();
                    self.stats.batched_sequences += ready.len() as u64;
                    for (&i, l) in ready.iter().zip(&logits) {
                        let s = &mut self.active[i];
                        let t = match &mut s.constraint {
                            None => s.sampler.sample(l, &s.tokens),
                            Some(c) => {
                                match s.sampler.sample_filtered(l, &s.tokens, &|t| c.allows(t)) {
                                    Some(t) => {
                                        c.advance(t);
                                        t
                                    }
                                    None => {
                                        failed.push((
                                            i,
                                            "no token can continue the constrained output".into(),
                                        ));
                                        continue;
                                    }
                                }
                            }
                        };
                        s.tokens.push(t);
                        s.generated += 1;
                        self.stats.generated_tokens += 1;
                        let sent = s.sink.send(Ev::Token(t));
                        let room = model
                            .cfg
                            .max_seq
                            .min(s.cache.capacity())
                            .saturating_sub(s.cache.len() + 1);
                        if sent == Sent::Closed {
                            finished.push((i, None));
                        } else if s.params.stop.contains(&t)
                            || s.constraint.as_ref().is_some_and(|c| c.finished())
                        {
                            finished.push((i, Some(Finish::Stop)));
                        } else if s.generated >= s.params.max_new || room == 0 {
                            finished.push((i, Some(Finish::Length)));
                        }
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
}
