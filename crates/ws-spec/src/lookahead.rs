//! Lookahead (Jacobi) decoding: speculation without a draft model.
//!
//! Each round the target model is fed one *token tree* in a single pass:
//!
//! * the pending token (the root),
//! * a **Jacobi chain** of `window` guesses for the positions after it, and
//! * up to `candidates` **n-gram continuations** from a pool, keyed by the pending token.
//!
//! Every node's logits are exact for its own branch (see `Model::forward_tree`), so a walk down the tree
//! that emits what the model itself would emit at each step, and follows a child only when it equals that
//! token, produces exactly the sequence plain decoding would. The guesses only decide how many tokens one
//! pass yields; they can never change them.
//!
//! The pool is filled from the model's own outputs. The output at a chain node is the model's successor
//! for the guess fed there; feeding successors back as guesses and repeating is a Jacobi iteration. Tokens
//! that line up across consecutive iterations (each the successor of the one before it) form n-grams, which
//! are kept and offered the next time their first token is pending. The prompt seeds the pool too.

use std::collections::{HashMap, VecDeque};

#[derive(Clone, Debug)]
pub struct LookaheadConfig {
    /// Guesses in the Jacobi chain (0 = n-gram candidates only).
    pub window: usize,
    /// Tokens per pooled n-gram (≥ 2): one key plus `ngram - 1` continuation tokens.
    pub ngram: usize,
    /// Pooled continuations offered per round.
    pub candidates: usize,
    /// Continuations remembered per key.
    pub per_key: usize,
    /// Total continuations remembered.
    pub pool_cap: usize,
    /// Every extra node costs a share of a plain pass (about a fifth on a CPU, more for a Jacobi chain
    /// node, whose output head must run too). When the recent share of extra nodes that were accepted
    /// falls below this, rounds feed the pending token alone, with a full tree every `probe_every`
    /// rounds to notice when the text turns repetitive. 0 turns the gate off.
    pub min_gain: f64,
    pub probe_every: usize,
}

impl Default for LookaheadConfig {
    /// N-gram continuations only: on a CPU the Jacobi chain costs more than it wins, so it is opt-in.
    fn default() -> Self {
        LookaheadConfig {
            window: 0,
            ngram: 4,
            candidates: 2,
            per_key: 8,
            pool_cap: 1 << 16,
            min_gain: 0.2,
            probe_every: 8,
        }
    }
}

/// A tree of tokens: node 0 is the pending token, every other node follows `parents[node]`, an earlier node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tree {
    pub tokens: Vec<u32>,
    /// `usize::MAX` for the root.
    pub parents: Vec<usize>,
}

impl Tree {
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The child of `node` holding `token`.
    pub fn child_with(&self, node: usize, token: u32) -> Option<usize> {
        (node + 1..self.tokens.len()).find(|&c| self.parents[c] == node && self.tokens[c] == token)
    }

    fn add(&mut self, parent: usize, token: u32) -> usize {
        self.tokens.push(token);
        self.parents.push(parent);
        self.tokens.len() - 1
    }
}

/// What one round fed, so the outcome can be fed back.
#[derive(Clone, Debug)]
pub struct Plan {
    pub tree: Tree,
    /// The chain's nodes in order: `chain[i]` holds the guess for the position `i + 1` after the pending token.
    pub chain: Vec<usize>,
    /// Context index of the pending token.
    abs0: usize,
}

/// The result of walking a tree: the matched nodes (root excluded) and every token emitted. The last
/// emitted token is the one that matched no child (or ended generation); it is the next round's pending token.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Walk {
    pub path: Vec<usize>,
    pub emitted: Vec<u32>,
}

/// Walks `tree` from the root. At each node `pick(node)` returns the token the model emits there and
/// whether generation ends with it. The walk descends into a child only when it holds the emitted token.
pub fn walk(tree: &Tree, mut pick: impl FnMut(usize) -> (u32, bool)) -> Walk {
    let mut out = Walk::default();
    let mut node = 0;
    loop {
        let (t, done) = pick(node);
        out.emitted.push(t);
        if done {
            break;
        }
        match tree.child_with(node, t) {
            Some(c) => {
                out.path.push(c);
                node = c;
            }
            None => break,
        }
    }
    out
}

/// The model's outputs for one earlier round, indexed by context position.
#[derive(Clone, Debug)]
struct Level {
    /// Context index of `outs[0]`.
    start: usize,
    outs: Vec<u32>,
    /// `linked[i]`: the input that produced `outs[i]` was itself the previous level's output at its position.
    linked: Vec<bool>,
}

impl Level {
    fn get(&self, abs: usize) -> Option<u32> {
        abs.checked_sub(self.start)
            .and_then(|i| self.outs.get(i))
            .copied()
    }
}

pub struct Lookahead {
    cfg: LookaheadConfig,
    pool: HashMap<u32, VecDeque<Vec<u32>>>,
    pooled: usize,
    /// The next round's chain guesses (positions after the next pending token).
    chain: Vec<u32>,
    levels: VecDeque<Level>,
    /// Smoothed share of extra nodes that were accepted, and rounds since the last full tree.
    gain: f64,
    gated_rounds: usize,
}

impl Lookahead {
    pub fn new(cfg: LookaheadConfig) -> Lookahead {
        let cfg = LookaheadConfig {
            ngram: cfg.ngram.max(2),
            per_key: cfg.per_key.max(1),
            ..cfg
        };
        Lookahead {
            cfg,
            pool: HashMap::new(),
            pooled: 0,
            chain: Vec::new(),
            levels: VecDeque::new(),
            gain: 1.0,
            gated_rounds: 0,
        }
    }

    pub fn config(&self) -> &LookaheadConfig {
        &self.cfg
    }

    pub fn pooled(&self) -> usize {
        self.pooled
    }

    /// Forgets the Jacobi trajectory (a new conversation); pooled n-grams stay, they are still plausible text.
    pub fn reset(&mut self) {
        self.chain.clear();
        self.levels.clear();
        self.gain = 1.0;
        self.gated_rounds = 0;
    }

    /// Adds every n-gram of `tokens` (a prompt, say) to the pool.
    pub fn seed(&mut self, tokens: &[u32]) {
        let n = self.cfg.ngram;
        for w in tokens.windows(n) {
            self.insert(w);
        }
    }

    fn insert(&mut self, gram: &[u32]) {
        let (key, rest) = (gram[0], gram[1..].to_vec());
        let per_key = self.cfg.per_key;
        let list = self.pool.entry(key).or_default();
        if let Some(i) = list.iter().position(|r| *r == rest) {
            list.remove(i); // re-inserting refreshes it
            self.pooled -= 1;
        }
        list.push_front(rest);
        self.pooled += 1;
        if list.len() > per_key {
            list.pop_back();
            self.pooled -= 1;
        }
        if self.pooled > self.cfg.pool_cap {
            // drop an arbitrary other key's oldest entry; the pool is a cache, not a record
            let victim = self
                .pool
                .iter()
                .find(|(k, v)| **k != key && !v.is_empty())
                .map(|(k, _)| *k);
            if let Some(k) = victim
                && let Some(list) = self.pool.get_mut(&k)
            {
                list.pop_back();
                self.pooled -= 1;
                if list.is_empty() {
                    self.pool.remove(&k);
                }
            }
        }
    }

    /// The chain guesses for the pending token `last`: the stored ones, topped up from the pool, then by
    /// repeating the last token (a poor guess costs one wasted node, never a wrong token).
    fn chain_for(&self, last: u32) -> Vec<u32> {
        let mut chain: Vec<u32> = self.chain.iter().copied().take(self.cfg.window).collect();
        while chain.len() < self.cfg.window {
            let tail = chain.last().copied().unwrap_or(last);
            let next = self
                .pool
                .get(&tail)
                .and_then(|l| l.front())
                .and_then(|r| r.first())
                .copied()
                .unwrap_or(tail);
            chain.push(next);
        }
        chain
    }

    /// Builds this round's tree for a context whose last token is the pending one. At most `max_extra`
    /// nodes are added after the root (the room left in the cache).
    pub fn plan(&mut self, context: &[u32], max_extra: usize) -> Plan {
        let last = *context.last().expect("a context has a pending token");
        let mut tree = Tree {
            tokens: vec![last],
            parents: vec![usize::MAX],
        };
        let mut chain_nodes = Vec::new();
        let gated = self.cfg.min_gain > 0.0
            && self.gain < self.cfg.min_gain
            && self.gated_rounds < self.cfg.probe_every;
        if gated {
            self.gated_rounds += 1;
        } else {
            self.gated_rounds = 0;
        }
        let budget = if gated { 0 } else { max_extra };
        if self.cfg.window > 0 && budget > 0 {
            let guesses = self.chain_for(last);
            let mut parent = 0;
            for g in guesses.into_iter().take(budget) {
                parent = tree.add(parent, g);
                chain_nodes.push(parent);
            }
        }
        // pooled continuations hang off the root; shared prefixes (with each other and with the chain) merge
        if let Some(list) = self.pool.get(&last) {
            for rest in list.iter().take(self.cfg.candidates) {
                let mut node = 0;
                for &t in rest {
                    node = match tree.child_with(node, t) {
                        Some(c) => c,
                        None if tree.len() - 1 < budget => tree.add(node, t),
                        None => break,
                    };
                }
            }
        }
        Plan {
            tree,
            chain: chain_nodes,
            abs0: context.len() - 1,
        }
    }

    /// Feeds back what the round produced: `argmax[node]` is the model's most likely next token at the root
    /// and at every chain node of `plan.tree` (other entries are not read), `walk` is the accepted walk. Updates the Jacobi trajectory, harvests n-grams
    /// and prepares the next chain.
    pub fn observe(&mut self, plan: &Plan, argmax: &[u32], walk: &Walk) {
        debug_assert_eq!(argmax.len(), plan.tree.len());
        let extra = plan.tree.len() - 1;
        if extra > 0 {
            self.gain = 0.8 * self.gain + 0.2 * (walk.path.len() as f64 / extra as f64).min(1.0);
        }
        let w = plan.chain.len();
        // outputs along the chain: outs[i] predicts the context position abs0 + 1 + i
        let mut outs = Vec::with_capacity(w + 1);
        outs.push(argmax[0]);
        outs.extend(plan.chain.iter().map(|&n| argmax[n]));
        let inputs: Vec<u32> = std::iter::once(plan.tree.tokens[0])
            .chain(plan.chain.iter().map(|&n| plan.tree.tokens[n]))
            .collect();
        let prev = self.levels.back();
        let linked: Vec<bool> = (0..=w)
            .map(|i| prev.and_then(|p| p.get(plan.abs0 + i)) == Some(inputs[i]))
            .collect();
        self.levels.push_back(Level {
            start: plan.abs0 + 1,
            outs: outs.clone(),
            linked,
        });
        while self.levels.len() > self.cfg.ngram {
            self.levels.pop_front();
        }
        self.harvest();

        // next chain: the outputs for the positions after the new pending token, when the walk stayed on the
        // chain and the model agreed with what it emitted
        let k = walk.path.len();
        let on_chain = k <= w && walk.path.iter().zip(&plan.chain).all(|(a, b)| a == b);
        let bonus = *walk
            .emitted
            .last()
            .expect("a walk emits at least one token");
        self.chain = if on_chain && outs.get(k) == Some(&bonus) {
            outs.iter().skip(k + 1).copied().collect()
        } else {
            Vec::new()
        };
    }

    fn harvest(&mut self) {
        let n = self.cfg.ngram;
        if self.levels.len() < n {
            return;
        }
        let ls: Vec<&Level> = self.levels.iter().skip(self.levels.len() - n).collect();
        let mut grams: Vec<Vec<u32>> = Vec::new();
        for a0 in ls[0].start..ls[0].start + ls[0].outs.len() {
            let mut gram = Vec::with_capacity(n);
            for (j, l) in ls.iter().enumerate() {
                let abs = a0 + j;
                let ok = abs
                    .checked_sub(l.start)
                    .and_then(|i| l.outs.get(i).map(|t| (*t, j == 0 || l.linked[i])));
                match ok {
                    Some((t, true)) => gram.push(t),
                    _ => break,
                }
            }
            if gram.len() == n {
                grams.push(gram);
            }
        }
        for g in grams {
            self.insert(&g);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic "language model" over a small vocabulary: the next token depends on the last two.
    fn next(ctx: &[u32]) -> u32 {
        let n = ctx.len();
        let (a, b) = (ctx[n - 1] as u64, if n > 1 { ctx[n - 2] as u64 } else { 7 });
        ((a * 31 + b * 17 + 5) % 23) as u32
    }

    /// A first-order model: the next token depends on the last one only, so its text is a repeating cycle.
    fn cyclic(ctx: &[u32]) -> u32 {
        ((ctx[ctx.len() - 1] as u64 * 5 + 3) % 23) as u32
    }

    fn plain(prompt: &[u32], n: usize) -> Vec<u32> {
        plain_with(next, prompt, n)
    }

    fn plain_with(model: fn(&[u32]) -> u32, prompt: &[u32], n: usize) -> Vec<u32> {
        let mut ctx = prompt.to_vec();
        for _ in 0..n {
            let t = model(&ctx);
            ctx.push(t);
        }
        ctx[prompt.len()..].to_vec()
    }

    /// One round against the synthetic model: exact outputs for every node of the tree.
    fn lookahead_run(cfg: LookaheadConfig, prompt: &[u32], n: usize) -> (Vec<u32>, usize) {
        lookahead_with(next, cfg, prompt, n)
    }

    fn lookahead_with(
        model: fn(&[u32]) -> u32,
        cfg: LookaheadConfig,
        prompt: &[u32],
        n: usize,
    ) -> (Vec<u32>, usize) {
        let mut la = Lookahead::new(cfg);
        la.seed(prompt);
        let mut ctx = prompt.to_vec();
        let (mut out, mut rounds) = (Vec::new(), 0);
        while out.len() < n {
            let plan = la.plan(&ctx, 64);
            let branch = |node: usize| {
                let mut path = vec![node];
                while plan.tree.parents[*path.last().unwrap()] != usize::MAX {
                    path.push(plan.tree.parents[*path.last().unwrap()]);
                }
                path.reverse();
                [
                    ctx[..ctx.len() - 1].to_vec(),
                    path.iter().map(|&i| plan.tree.tokens[i]).collect(),
                ]
                .concat()
            };
            let argmax: Vec<u32> = (0..plan.tree.len()).map(|i| model(&branch(i))).collect();
            let want = n - out.len();
            let mut emitted_so_far = 0;
            let w = walk(&plan.tree, |node| {
                emitted_so_far += 1;
                (argmax[node], emitted_so_far >= want)
            });
            la.observe(&plan, &argmax, &w);
            ctx.extend(&w.emitted);
            out.extend(&w.emitted);
            rounds += 1;
        }
        (out, rounds)
    }

    #[test]
    fn the_output_is_exactly_plain_decoding_whatever_the_settings() {
        for seed in 0..12u32 {
            let prompt: Vec<u32> = (0..6).map(|i| (seed * 5 + i * 3) % 23).collect();
            let want = plain(&prompt, 80);
            for (window, ngram, candidates) in [
                (0, 2, 3),
                (1, 2, 1),
                (4, 4, 4),
                (7, 5, 8),
                (3, 3, 0),
                (10, 8, 6),
            ] {
                for min_gain in [0.0, 0.2, 0.9] {
                    let cfg = LookaheadConfig {
                        window,
                        ngram,
                        candidates,
                        min_gain,
                        ..LookaheadConfig::default()
                    };
                    let (got, _) = lookahead_run(cfg, &prompt, 80);
                    assert_eq!(
                        got, want,
                        "seed {seed} window {window} ngram {ngram} candidates {candidates} gate {min_gain}"
                    );
                }
            }
        }
    }

    #[test]
    fn repetitive_text_takes_fewer_rounds_than_tokens() {
        // a first-order model cycles; the pool and the chain learn the cycle from the model's own outputs
        for start in [3u32, 9, 4, 20] {
            let prompt = vec![start];
            let (out, rounds) = lookahead_with(cyclic, LookaheadConfig::default(), &prompt, 200);
            assert_eq!(out, plain_with(cyclic, &prompt, 200), "start {start}");
            assert!(
                rounds * 2 < 200,
                "start {start}: {rounds} rounds for 200 tokens; lookahead should at least halve the passes here"
            );
        }
    }

    #[test]
    fn trees_merge_shared_prefixes_and_respect_the_node_budget() {
        let mut la = Lookahead::new(LookaheadConfig {
            window: 0,
            ngram: 4,
            candidates: 8,
            ..LookaheadConfig::default()
        });
        la.seed(&[1, 2, 3, 4, 1, 2, 3, 9, 1, 2, 7, 7]);
        let plan = la.plan(&[5, 1], 64);
        // continuations of key 1: [2,7,7], [2,3,9], [2,3,4] share the leading 2 (and two share 3)
        assert_eq!(plan.tree.tokens[0], 1);
        assert_eq!(
            plan.tree.tokens.iter().filter(|t| **t == 2).count(),
            1,
            "the common prefix is one node"
        );
        assert_eq!(
            plan.tree.len(),
            1 + 1 + 1 + 2 + 2,
            "root, 2, then 7 7 / 3 then 9 and 4"
        );
        for (i, p) in plan.tree.parents.iter().enumerate().skip(1) {
            assert!(*p < i);
        }
        let small = la.plan(&[5, 1], 3);
        assert_eq!(
            small.tree.len(),
            4,
            "at most `max_extra` nodes after the root"
        );
        assert_eq!(la.plan(&[5, 1], 0).tree.len(), 1);
    }

    #[test]
    fn a_useless_tree_is_not_fed_again_until_a_probe() {
        let cfg = LookaheadConfig {
            window: 0,
            ngram: 3,
            candidates: 2,
            min_gain: 0.5,
            probe_every: 4,
            ..LookaheadConfig::default()
        };
        let mut la = Lookahead::new(cfg);
        la.seed(&[1, 2, 3, 1, 2, 3, 1, 2, 3]);
        let ctx = [9u32, 1];
        // every round the model disagrees with the pooled continuation, so nothing is ever accepted
        let mut sizes = Vec::new();
        for _ in 0..14 {
            let plan = la.plan(&ctx, 16);
            sizes.push(plan.tree.len());
            let argmax = vec![77u32; plan.tree.len()];
            let w = walk(&plan.tree, |_| (77, false));
            la.observe(&plan, &argmax, &w);
        }
        assert!(sizes[0] > 1, "the first round explores: {sizes:?}");
        assert!(
            sizes.iter().skip(4).any(|s| *s == 1),
            "after a few useless rounds only the pending token is fed: {sizes:?}"
        );
        assert!(
            sizes.iter().skip(6).any(|s| *s > 1),
            "and a full tree comes back to probe: {sizes:?}"
        );
        let full = sizes.iter().filter(|s| **s > 1).count();
        assert!(full < 8, "most useless rounds are saved: {sizes:?}");
        // a model that agrees reopens the gate
        let mut la = Lookahead::new(LookaheadConfig {
            window: 0,
            ngram: 3,
            candidates: 2,
            min_gain: 0.5,
            probe_every: 2,
            ..LookaheadConfig::default()
        });
        la.seed(&[1, 2, 3, 1, 2, 3, 1, 2, 3]);
        la.gain = 0.0;
        let mut grown = false;
        for _ in 0..12 {
            let plan = la.plan(&ctx, 16);
            let argmax: Vec<u32> = (0..plan.tree.len())
                .map(|n| {
                    if n == 0 {
                        2
                    } else {
                        plan.tree.tokens.get(n + 1).copied().unwrap_or(3)
                    }
                })
                .collect();
            let w = walk(&plan.tree, |node| (if node == 0 { 2 } else { 3 }, false));
            la.observe(&plan, &argmax, &w);
            grown |= la.gain > 0.5;
        }
        assert!(grown, "accepted probes raise the gain again");
    }

    #[test]
    fn walking_stops_at_a_mismatch_and_at_the_end_flag() {
        let tree = Tree {
            tokens: vec![10, 11, 12, 13],
            parents: vec![usize::MAX, 0, 1, 0],
        };
        let w = walk(&tree, |node| {
            (
                if node == 0 {
                    11
                } else if node == 1 {
                    12
                } else {
                    99
                },
                false,
            )
        });
        assert_eq!(
            (w.path.clone(), w.emitted.clone()),
            (vec![1, 2], vec![11, 12, 99])
        );
        let w = walk(&tree, |node| (if node == 0 { 11 } else { 12 }, node == 1));
        assert_eq!(
            (w.path, w.emitted),
            (vec![1], vec![11, 12]),
            "the end flag stops before descending"
        );
        let w = walk(&tree, |_| (42, false));
        assert_eq!((w.path, w.emitted), (vec![], vec![42]));
    }

    #[test]
    fn the_pool_is_bounded() {
        let mut la = Lookahead::new(LookaheadConfig {
            pool_cap: 50,
            per_key: 3,
            ..LookaheadConfig::default()
        });
        let toks: Vec<u32> = (0..5000u32)
            .map(|i| i.wrapping_mul(2654435761).rotate_left(7) % 211)
            .collect();
        la.seed(&toks);
        assert!(la.pooled() <= 50, "{}", la.pooled());
        let counted: usize = la.pool.values().map(VecDeque::len).sum();
        assert_eq!(
            counted,
            la.pooled(),
            "the running count matches the contents"
        );
        assert!(la.pool.values().all(|v| v.len() <= 3));
    }
}
