//! Drafters: cheap proposers of the next few tokens.

use crate::Dist;
use crate::verify::{Proposal, sample};
use ws_telemetry::stats::Rng;

pub trait Drafter {
    fn name(&self) -> &str;
    /// Proposes up to `gamma` tokens continuing `context`.
    fn propose(
        &mut self,
        context: &[u32],
        gamma: usize,
        vocab: usize,
        rng: &mut Rng,
    ) -> Vec<Proposal>;
}

/// Prompt-lookup / n-gram drafting: find the longest recent occurrence of
/// the context's suffix and propose what followed it. Free (no model) and
/// excellent on repetitive text such as code and quoted material.
pub struct NgramDrafter {
    pub max_ngram: usize,
    pub min_ngram: usize,
}

impl Default for NgramDrafter {
    fn default() -> Self {
        NgramDrafter {
            max_ngram: 4,
            min_ngram: 1,
        }
    }
}

impl Drafter for NgramDrafter {
    fn name(&self) -> &str {
        "ngram"
    }

    fn propose(
        &mut self,
        context: &[u32],
        gamma: usize,
        vocab: usize,
        _rng: &mut Rng,
    ) -> Vec<Proposal> {
        let n = context.len();
        for len in (self.min_ngram..=self.max_ngram.min(n.saturating_sub(1))).rev() {
            let suffix = &context[n - len..];
            // most recent earlier occurrence
            if let Some(pos) = (0..n - len).rev().find(|&i| &context[i..i + len] == suffix) {
                let follow = &context[pos + len..];
                let take = follow.len().min(gamma);
                if take > 0 {
                    return follow[..take]
                        .iter()
                        // numbers past the vocabulary stand for parts of pictures: nobody says those
                        .take_while(|t| (**t as usize) < vocab)
                        .map(|t| Proposal::deterministic(*t, vocab))
                        .collect();
                }
            }
        }
        Vec::new()
    }
}

/// A language model: next-token distribution given a context.
pub trait LanguageModel {
    fn dist(&self, context: &[u32]) -> Dist;
    fn vocab(&self) -> usize;
}

/// A draft *model*: samples tokens autoregressively from a small LM and
/// reports the distributions it sampled from (needed for exact verification).
pub struct ModelDrafter<M: LanguageModel> {
    pub model: M,
    pub label: String,
}

impl<M: LanguageModel> Drafter for ModelDrafter<M> {
    fn name(&self) -> &str {
        &self.label
    }

    fn propose(
        &mut self,
        context: &[u32],
        gamma: usize,
        _vocab: usize,
        rng: &mut Rng,
    ) -> Vec<Proposal> {
        let mut ctx = context.to_vec();
        let mut out = Vec::with_capacity(gamma);
        for _ in 0..gamma {
            let q = self.model.dist(&ctx);
            let token = sample(&q, rng);
            ctx.push(token);
            out.push(Proposal { token, q });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_continues_repeated_text() {
        let mut d = NgramDrafter::default();
        let mut rng = Rng::new(1);
        // "… 5 6 7 8 9 … 5 6 7"  → predicts 8 9
        let ctx = [1, 2, 5, 6, 7, 8, 9, 3, 4, 5, 6, 7];
        let p = d.propose(&ctx, 4, 100, &mut rng);
        assert_eq!(
            p.iter().map(|x| x.token).collect::<Vec<_>>(),
            vec![8, 9, 3, 4]
        );
        assert_eq!(d.propose(&ctx, 2, 100, &mut rng).len(), 2);
    }

    #[test]
    fn ngram_prefers_the_longest_match_and_stays_silent_without_one() {
        let mut d = NgramDrafter::default();
        let mut rng = Rng::new(1);
        // the 2-gram "1 2" was followed by 9, the 1-gram "2" once by 7
        let ctx = [2, 7, 0, 1, 2, 9, 0, 1, 2];
        assert_eq!(d.propose(&ctx, 1, 20, &mut rng)[0].token, 9);
        assert!(d.propose(&[1, 2, 3, 4], 3, 20, &mut rng).is_empty());
        assert!(d.propose(&[], 3, 20, &mut rng).is_empty());
        assert!(d.propose(&[5], 3, 20, &mut rng).is_empty());
    }

    struct Fixed(Dist);
    impl LanguageModel for Fixed {
        fn dist(&self, _: &[u32]) -> Dist {
            self.0.clone()
        }
        fn vocab(&self) -> usize {
            self.0.len()
        }
    }

    #[test]
    fn model_drafter_records_the_distributions_it_sampled_from() {
        let mut d = ModelDrafter {
            model: Fixed(vec![0.0, 1.0, 0.0]),
            label: "tiny".into(),
        };
        let p = d.propose(&[0], 3, 3, &mut Rng::new(1));
        assert_eq!(p.len(), 3);
        assert!(p.iter().all(|x| x.token == 1 && x.q == vec![0.0, 1.0, 0.0]));
        assert_eq!(d.name(), "tiny");
        assert_eq!(d.model.vocab(), 3);
    }
}
