//! One place that decides which experts to have ready, from everything that can be known before the router runs.
//!
//! Five sources are used, in the order they become available:
//!
//! * how often each expert is used at a layer ([`FrequencyModel`]), started from an earlier session's or the
//!   population's counts when there are any;
//! * which experts the tokens being processed used before ([`TokenRoutes`]): the pending token and any drafted ones are
//!   known before the pass starts, so this covers every layer at once. It is a learned association, not a rule: a token
//!   does not determine its route;
//! * the kind of text this has been so far ([`Domains`]);
//! * what the previous layer's router just chose ([`TransitionModel`]);
//! * the hidden state the previous layer's router saw ([`HiddenStatePredictor`]).
//!
//! After the last layer [`Controller::predict_next`] looks one token further ahead.
//!
//! Each source is scored on what it would have ranked first, against what the router then chose; the blend follows the
//! scores. The router's actual choice always overrides, so predictions change waiting time and never the result.

use crate::domain::Domains;
use crate::hidden::HiddenStatePredictor;
use crate::predict::{Calibrator, FrequencyModel, TransitionModel};
use crate::token_route::TokenRoutes;
use serde::{Deserialize, Serialize};

const SOURCES: usize = 5;
/// Names of the sources, as reported by [`Controller::skill`].
pub const SOURCE_NAMES: [&str; SOURCES] = ["frequency", "token", "domain", "transition", "hidden"];

/// The router's choice for each token of a pass: (expert, gate weight).
pub type Routes = Vec<Vec<(usize, f32)>>;

pub struct Controller {
    layers: usize,
    experts: usize,
    freq: FrequencyModel,
    tokens: TokenRoutes,
    domains: Domains,
    domain: Option<usize>,
    trans: TransitionModel,
    hidden: Vec<Option<HiddenStatePredictor>>,
    /// Share of the experts chosen that each source had ranked among its first k, smoothed.
    skill: [f64; SOURCES],
    calibrator: Calibrator,
    /// The tokens of the current pass.
    current: Vec<u32>,
    /// What followed each token the last time, the last token seen, and how often such a guess was right.
    after: std::collections::HashMap<u32, u32>,
    last: Option<u32>,
    guessed: f64,
    /// The previous MoE layer of this pass: index, routes, hidden states of its first tokens.
    before: Option<(usize, Routes, Vec<Vec<f32>>)>,
    /// Experts used per layer since the text's kind was last judged.
    window: Vec<Vec<usize>>,
    window_tokens: usize,
}

/// Counts worth keeping between sessions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Learned {
    pub experts: usize,
    /// Probability of each expert per layer (empty for layers without experts).
    pub usage: Vec<Vec<f64>>,
}

impl Controller {
    /// Hidden states learned from per pass. Later tokens of a prompt add little and cost as much.
    const LEARN: usize = 4;
    /// Tokens after which the kind of text is judged again.
    const WINDOW: usize = 32;

    pub fn new(layers: usize, experts: usize) -> Controller {
        Controller {
            layers,
            experts,
            freq: FrequencyModel::new(layers, experts, 0.999),
            tokens: TokenRoutes::new(layers, experts, 20_000),
            domains: Domains::new(layers, experts, 0.8, 8),
            domain: None,
            trans: TransitionModel::new(layers, experts, 0.9995),
            hidden: (0..layers).map(|_| None).collect(),
            skill: [0.5, 0.3, 0.3, 0.3, 0.3],
            calibrator: Calibrator::default(),
            current: Vec::new(),
            after: Default::default(),
            last: None,
            guessed: 0.0,
            before: None,
            window: vec![Vec::new(); layers],
            window_tokens: 0,
        }
    }

    /// Starts from counts learned before, as if they were `strength` observations; local ones soon outweigh them.
    /// Ignored if they belong to a differently shaped model.
    pub fn start_from(&mut self, l: &Learned, strength: f64) -> bool {
        if l.experts != self.experts
            || l.usage.len() != self.layers
            || l.usage.iter().any(|u| {
                !(u.is_empty() || u.len() == self.experts)
                    || u.iter().any(|p| !p.is_finite() || *p < 0.0)
            })
        {
            return false;
        }
        for (i, u) in l.usage.iter().enumerate().filter(|(_, u)| !u.is_empty()) {
            self.freq.set_prior(i, u, strength);
        }
        true
    }

    /// What this session has learned, for the next one.
    pub fn learned(&self) -> Learned {
        Learned {
            experts: self.experts,
            usage: (0..self.layers).map(|i| self.freq.probs(i)).collect(),
        }
    }

    /// Smoothed hit share of each source, in the order of [`SOURCE_NAMES`].
    pub fn skill(&self) -> [f64; SOURCES] {
        self.skill
    }

    /// Announces the tokens of the next pass (for speculative decoding: the pending one and the drafts).
    pub fn begin(&mut self, tokens: &[u32]) {
        self.current = tokens.to_vec();
        self.before = None;
        for t in tokens {
            if let Some(l) = self.last.replace(*t) {
                let right = self.after.insert(l, *t) == Some(*t);
                self.guessed += 0.02 * (f64::from(u8::from(right)) - self.guessed);
            }
        }
    }

    /// Experts the pass after this one will probably need at `layer` (the first with experts), before its token is known: the
    /// token is guessed from what followed the present one before, and the guess counts as much as such guesses were right.
    pub fn predict_next(&self, layer: usize, k: usize) -> Vec<(usize, f64)> {
        if layer >= self.layers {
            return Vec::new();
        }
        let base = self.freq.probs(layer);
        let guess = self
            .last
            .and_then(|l| self.after.get(&l))
            .map(|t| self.tokens.probs(layer, *t));
        let share = if guess.is_some() { self.guessed } else { 0.0 };
        let mut v: Vec<(usize, f64)> = (0..self.experts)
            .map(|e| {
                let g = guess.as_ref().map_or(0.0, |g| g[e]);
                let p = share * g + (1.0 - share) * base.get(e).copied().unwrap_or(0.0);
                (e, (p * k as f64).min(1.0))
            })
            .collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        v
    }

    /// Each source's opinion about `layer`: per token where the source can tell tokens apart, else one for all.
    fn opinions(&self, layer: usize) -> [Option<Vec<Vec<f64>>>; SOURCES] {
        let seen = self
            .before
            .as_ref()
            .filter(|(l, r, _)| *l + 1 == layer && !r.is_empty());
        let unique = |t: &[u32]| {
            let mut v = t.to_vec();
            v.sort_unstable();
            v.dedup();
            v.truncate(64);
            v
        };
        [
            Some(vec![self.freq.probs(layer)]),
            (!self.current.is_empty()).then(|| {
                unique(&self.current)
                    .iter()
                    .map(|t| self.tokens.probs(layer, *t))
                    .collect()
            }),
            self.domain.map(|d| vec![self.domains.probs(d, layer)]),
            seen.and_then(|(l, routes, _)| {
                routes
                    .iter()
                    .take(64)
                    .map(|r| self.trans.predict(*l, r))
                    .collect::<Option<Vec<_>>>()
            }),
            seen.and_then(|(_, _, h)| {
                let p = self.hidden[layer].as_ref()?;
                (!h.is_empty()).then(|| {
                    h.iter()
                        .map(|x| p.probs(x).into_iter().map(f64::from).collect())
                        .collect()
                })
            }),
        ]
    }

    /// Chance that at least one token of the pass uses each expert, when every token picks `k`.
    fn any(per_token: &[Vec<f64>], tokens: usize, k: usize, experts: usize) -> Vec<f64> {
        let mut none = vec![1.0f64; experts];
        // one opinion standing for all tokens counts once per token
        let times = if per_token.len() == 1 {
            tokens.max(1)
        } else {
            1
        };
        for p in per_token {
            for (n, p) in none.iter_mut().zip(p) {
                *n *= (1.0 - (p * k as f64).min(1.0)).powi(times.min(1 << 20) as i32);
            }
        }
        none.iter().map(|n| 1.0 - n).collect()
    }

    /// Experts `layer` will probably need in this pass, most likely first, with calibrated chances.
    pub fn predict(&self, layer: usize, k: usize) -> Vec<(usize, f64)> {
        if layer >= self.layers {
            return Vec::new();
        }
        let n = self.current.len().max(1);
        let (mut score, mut weight) = (vec![0.0; self.experts], 0.0);
        for (o, s) in self.opinions(layer).iter().zip(&self.skill) {
            let Some(o) = o else { continue };
            // cubed: a source that is right twice as often should lead, not just be heard twice as loudly
            let w = s.powi(3).max(1e-6);
            weight += w;
            for (a, p) in score.iter_mut().zip(Self::any(o, n, k, self.experts)) {
                *a += w * p;
            }
        }
        let mut v: Vec<(usize, f64)> = score
            .iter()
            .map(|s| s / weight.max(1e-12))
            .enumerate()
            .collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        v.iter()
            .map(|(e, p)| (*e, self.calibrator.calibrate(*p)))
            .collect()
    }

    /// Learns from the router's choice at `layer`. `hidden` holds the router's inputs, one vector per token.
    pub fn observe(&mut self, layer: usize, routes: &Routes, hidden: &[f32]) {
        if layer >= self.layers || routes.is_empty() {
            return;
        }
        let k = routes.iter().map(Vec::len).max().unwrap_or(0);
        let mut used = vec![false; self.experts];
        for (e, _) in routes.iter().flatten().filter(|(e, _)| *e < self.experts) {
            used[*e] = true;
        }
        let n_used = used.iter().filter(|u| **u).count();

        // score the sources and the blend on what they said before this was known
        if n_used > 0 && n_used < self.experts {
            for (i, o) in self.opinions(layer).iter().enumerate() {
                let Some(o) = o else { continue };
                let p = Self::any(o, routes.len(), k, self.experts);
                let mut idx: Vec<usize> = (0..self.experts).collect();
                idx.sort_by(|a, b| p[*b].total_cmp(&p[*a]).then(a.cmp(b)));
                let hit = idx.iter().take(n_used).filter(|e| used[**e]).count();
                self.skill[i] += 0.02 * (hit as f64 / n_used as f64 - self.skill[i]);
            }
            // the calibrator needs the blend's raw chances
            let raw = {
                let keep = std::mem::take(&mut self.calibrator);
                let p = self.predict(layer, k);
                self.calibrator = keep;
                p
            };
            for (e, p) in raw {
                self.calibrator.record(p, used[e]);
            }
        }

        let per_token: Vec<Vec<usize>> = routes
            .iter()
            .map(|r| r.iter().map(|(e, _)| *e).collect())
            .collect();
        let dim = hidden.len() / routes.len();
        if let Some((l, prev, h)) = &self.before
            && l + 1 == layer
        {
            for (a, b) in prev.iter().zip(&per_token) {
                let from: Vec<usize> = a.iter().map(|x| x.0).collect();
                self.trans.observe(*l, &from, b);
            }
            for (x, b) in h.iter().zip(&per_token) {
                self.hidden[layer]
                    .get_or_insert_with(|| HiddenStatePredictor::new(x.len(), self.experts, 0.05))
                    .update(x, b);
            }
        }
        for (i, chosen) in per_token.iter().enumerate() {
            self.freq.observe(layer, chosen);
            if self.current.len() == routes.len() {
                self.tokens.observe(layer, self.current[i], chosen);
            }
            self.window[layer].extend(chosen);
        }
        let keep = if dim == 0 {
            Vec::new()
        } else {
            hidden
                .chunks_exact(dim)
                .take(Self::LEARN)
                .map(normalised)
                .collect()
        };
        self.before = Some((layer, routes.clone(), keep));
        // a new pass reached its first expert layer again
        if self.window.iter().position(|w| !w.is_empty()) == Some(layer) {
            if self.window_tokens >= Self::WINDOW {
                let w = std::mem::replace(&mut self.window, vec![Vec::new(); self.layers]);
                self.domain = Some(self.domains.learn(&w));
                self.window_tokens = 0;
            }
            self.window_tokens += routes.len();
        }
    }
}

/// Scaled to unit length, so that one learning rate suits every model.
fn normalised(x: &[f32]) -> Vec<f32> {
    let n = x.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
    x.iter().map(|v| v / n).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_telemetry::stats::Rng;

    const E: usize = 32;

    fn one(e: usize) -> Vec<(usize, f32)> {
        vec![(e % E, 0.6), ((e + 1) % E, 0.4)]
    }

    /// Hit share of the first `n` predictions for layer 1 over the last quarter of a run in which `route` decides.
    fn hits(
        route: impl Fn(&mut Rng, u32) -> (usize, usize, Vec<f32>),
        n: usize,
    ) -> (f64, Controller) {
        let mut c = Controller::new(2, E);
        let mut r = Rng::new(5);
        let (mut good, mut all) = (0, 0);
        for step in 0..2000 {
            let t = (r.unit() * 50.0) as u32;
            let (a, b, h) = route(&mut r, t);
            c.begin(&[t]);
            c.observe(0, &vec![one(a)], &h);
            let p = c.predict(1, 2);
            if step > 1500 {
                all += 2;
                good += p[..n]
                    .iter()
                    .filter(|x| x.0 == b % E || x.0 == (b + 1) % E)
                    .count();
            }
            c.observe(1, &vec![one(b)], &h);
        }
        (good as f64 / all as f64, c)
    }

    #[test]
    fn it_finds_out_which_signal_predicts_the_route() {
        let noise = |r: &mut Rng| (0..8).map(|_| r.unit() as f32 - 0.5).collect::<Vec<f32>>();
        // the previous layer's choice decides
        let (h, c) = hits(
            |r, _| {
                let a = (r.unit() * 32.0) as usize;
                (a, a * 7 + 3, noise(r))
            },
            2,
        );
        assert!(h > 0.9, "transition: {h} {:?}", c.skill());
        assert!(c.skill()[3] > c.skill()[0] + 0.3, "{:?}", c.skill());
        // the token decides
        let (h, c) = hits(
            |r, t| ((r.unit() * 32.0) as usize, t as usize * 5, noise(r)),
            2,
        );
        assert!(h > 0.9, "token: {h} {:?}", c.skill());
        // the hidden state decides
        let (h, c) = hits(
            |r, _| {
                let d = (r.unit() * 8.0) as usize;
                let mut x = vec![0.0f32; 8];
                x[d] = 1.0;
                ((r.unit() * 32.0) as usize, d * 4, x)
            },
            2,
        );
        assert!(h > 0.9, "hidden: {h} {:?}", c.skill());
        // nothing does: no source may pretend otherwise
        let (h, c) = hits(
            |r, _| {
                (
                    (r.unit() * 32.0) as usize,
                    (r.unit() * 32.0) as usize,
                    noise(r),
                )
            },
            2,
        );
        assert!(h < 0.25, "{h}");
        let sure = c.predict(1, 2)[0].1;
        assert!(sure < 0.4, "calibrated chance under pure noise: {sure}");
    }

    #[test]
    fn a_repeated_text_tells_the_next_tokens_experts_before_the_token() {
        let mut c = Controller::new(2, E);
        let route = |t: u32| (t as usize * 7) % E;
        let (mut good, mut all) = (0, 0);
        for step in 0..600u32 {
            // seven tokens in a fixed order
            let t = [3, 9, 4, 11, 8, 2, 6][(step % 7) as usize];
            c.begin(&[t]);
            c.observe(0, &vec![one(route(t))], &[1.0]);
            c.observe(1, &vec![one(route(t))], &[1.0]);
            let next = [3, 9, 4, 11, 8, 2, 6][((step + 1) % 7) as usize];
            if step > 300 {
                let p = c.predict_next(0, 2);
                all += 2;
                good += p[..2]
                    .iter()
                    .filter(|x| x.0 == route(next) || x.0 == (route(next) + 1) % E)
                    .count();
                assert!(p[0].1 > 0.5, "{:?}", p[0]);
            }
        }
        assert_eq!(good, all);
        // text that never repeats gives no confidence in a guess
        let mut c = Controller::new(1, E);
        for t in 0..300 {
            c.begin(&[t]);
            c.observe(0, &vec![one(route(t))], &[1.0]);
        }
        assert!(c.predict_next(0, 2)[0].1 < 0.3);
        assert!(c.predict_next(5, 2).is_empty());
    }

    #[test]
    fn a_new_session_starts_where_the_last_one_ended() {
        let (_, c) = hits(|r, _| ((r.unit() * 3.0) as usize, 20, vec![1.0; 4]), 2);
        let l: Learned =
            serde_json::from_str(&serde_json::to_string(&c.learned()).unwrap()).unwrap();
        let mut n = Controller::new(2, E);
        assert!(n.start_from(&l, 50.0));
        n.begin(&[1]);
        let top: Vec<usize> = n.predict(1, 2).iter().take(2).map(|x| x.0).collect();
        assert!(top.contains(&20) && top.contains(&21), "{top:?}");
        assert!(
            !Controller::new(3, E).start_from(&l, 50.0),
            "another model's counts"
        );
        let bad = Learned {
            experts: E,
            usage: vec![vec![f64::NAN; E]; 2],
        };
        assert!(!Controller::new(2, E).start_from(&bad, 50.0));
    }

    #[test]
    fn a_batch_needs_the_union_of_its_tokens_experts() {
        let mut c = Controller::new(2, E);
        for _ in 0..200 {
            for t in 0..4u32 {
                c.begin(&[t]);
                c.observe(0, &vec![one(0)], &[1.0, 0.0]);
                c.observe(1, &vec![one(t as usize * 8)], &[1.0, 0.0]);
            }
        }
        c.begin(&[0, 1, 2, 3]);
        let top: Vec<usize> = c.predict(1, 2).iter().take(8).map(|x| x.0).collect();
        for e in [0, 1, 8, 9, 16, 17, 24, 25] {
            assert!(top.contains(&e), "{e} missing from {top:?}");
        }
    }
}
