//! Expert pruning and merging analysis.
//!
//! Real routers leave some experts almost unused and others nearly
//! duplicated. Given each expert's weights and its observed share of routing
//! mass, this proposes (a) merges of highly similar pairs into a
//! usage-weighted average and (b) removals of the least-used survivors, then
//! reports the damage a proposal would do — the routing mass that must be
//! redirected and the weight error introduced — so the caller can accept or
//! refuse it. Nothing here edits a model; it produces a plan, which
//! `weightswarm quantize --merge-experts` carries out.

#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    /// Fold `from` into `into` (their weights become a usage-weighted mean).
    Merge {
        from: usize,
        into: usize,
        similarity: f64,
    },
    /// Drop `expert`; its traffic goes to `redirect_to`.
    Remove { expert: usize, redirect_to: usize },
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub actions: Vec<Action>,
    /// Experts remaining after the plan.
    pub kept: Vec<usize>,
    /// Fraction of routing mass that lands on a different expert than before.
    pub redirected_mass: f64,
    /// Mass-weighted relative weight error of the experts that were changed.
    pub weight_error: f64,
}

pub struct Options {
    /// Merge pairs at least this similar (cosine).
    pub merge_similarity: f64,
    /// Remove experts whose routing share is below this.
    pub remove_below_share: f64,
    /// Never leave fewer than this many experts.
    pub min_experts: usize,
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        dot += (*x as f64) * (*y as f64);
        na += (*x as f64).powi(2);
        nb += (*y as f64).powi(2);
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn rel_diff(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| ((*x - *y) as f64).powi(2))
        .sum();
    let den: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum();
    if den == 0.0 { 0.0 } else { (num / den).sqrt() }
}

/// `weights[e]` is expert `e`'s flattened weights (all the same length);
/// `mass[e]` its routing mass (any positive scale).
pub fn plan(weights: &[Vec<f32>], mass: &[f64], opt: &Options) -> Option<Plan> {
    let n = weights.len();
    if n == 0 || mass.len() != n || weights.iter().any(|w| w.len() != weights[0].len()) {
        return None;
    }
    let total: f64 = mass.iter().sum();
    if total <= 0.0 {
        return None;
    }
    let share: Vec<f64> = mass.iter().map(|m| m / total).collect();
    let mut alive: Vec<bool> = vec![true; n];
    let mut merged: Vec<Vec<f32>> = weights.to_vec();
    let mut cur_mass: Vec<f64> = share.clone();
    let mut actions = Vec::new();
    let mut redirected = 0.0;
    let mut err_num = 0.0;
    let mut changed_mass = 0.0;
    let count = |alive: &[bool]| alive.iter().filter(|a| **a).count();

    // 1. merges: most similar pair first, repeatedly
    loop {
        if count(&alive) <= opt.min_experts {
            break;
        }
        let mut best: Option<(f64, usize, usize)> = None;
        for i in 0..n {
            if !alive[i] {
                continue;
            }
            for j in i + 1..n {
                if !alive[j] {
                    continue;
                }
                let s = cosine(&merged[i], &merged[j]);
                if s >= opt.merge_similarity && best.is_none_or(|b| s > b.0) {
                    best = Some((s, i, j));
                }
            }
        }
        let Some((sim, i, j)) = best else { break };
        // keep the heavier expert as the survivor
        let (into, from) = if cur_mass[i] >= cur_mass[j] {
            (i, j)
        } else {
            (j, i)
        };
        let (mi, mf) = (cur_mass[into], cur_mass[from]);
        let denom = mi + mf;
        let w: Vec<f32> = merged[into]
            .iter()
            .zip(&merged[from])
            .map(|(a, b)| ((*a as f64 * mi + *b as f64 * mf) / denom) as f32)
            .collect();
        err_num += mi * rel_diff(&merged[into], &w) + mf * rel_diff(&merged[from], &w);
        changed_mass += mi + mf;
        redirected += mf;
        merged[into] = w;
        cur_mass[into] += mf;
        cur_mass[from] = 0.0;
        alive[from] = false;
        actions.push(Action::Merge {
            from,
            into,
            similarity: sim,
        });
    }
    // 2. removals: least-used survivors below the share floor
    let mut order: Vec<usize> = (0..n).filter(|i| alive[*i]).collect();
    order.sort_by(|a, b| cur_mass[*a].total_cmp(&cur_mass[*b]).then(a.cmp(b)));
    for e in order {
        if count(&alive) <= opt.min_experts || cur_mass[e] >= opt.remove_below_share {
            continue;
        }
        let Some(target) = (0..n).filter(|t| alive[*t] && *t != e).max_by(|a, b| {
            cosine(&merged[e], &merged[*a])
                .total_cmp(&cosine(&merged[e], &merged[*b]))
                .then(b.cmp(a))
        }) else {
            continue;
        };
        err_num += cur_mass[e] * rel_diff(&merged[e], &merged[target]);
        changed_mass += cur_mass[e];
        redirected += cur_mass[e];
        cur_mass[target] += cur_mass[e];
        cur_mass[e] = 0.0;
        alive[e] = false;
        actions.push(Action::Remove {
            expert: e,
            redirect_to: target,
        });
    }
    Some(Plan {
        kept: (0..n).filter(|i| alive[*i]).collect(),
        actions,
        redirected_mass: redirected,
        weight_error: if changed_mass > 0.0 {
            err_num / changed_mass
        } else {
            0.0
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_vec(seed: u64, n: usize) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    const OPT: Options = Options {
        merge_similarity: 0.98,
        remove_below_share: 0.02,
        min_experts: 2,
    };

    #[test]
    fn near_duplicates_merge_and_unrelated_experts_are_untouched() {
        let base = rand_vec(1, 64);
        let twin: Vec<f32> = base
            .iter()
            .zip(rand_vec(2, 64))
            .map(|(b, n)| b + n * 0.01)
            .collect();
        let weights = vec![base, twin, rand_vec(3, 64), rand_vec(4, 64)];
        let p = plan(&weights, &[10.0, 6.0, 8.0, 8.0], &OPT).unwrap();
        assert_eq!(p.actions.len(), 1, "{:?}", p.actions);
        assert!(
            matches!(p.actions[0], Action::Merge { from: 1, into: 0, similarity } if similarity > 0.98)
        );
        assert_eq!(p.kept, vec![0, 2, 3]);
        assert!((p.redirected_mass - 6.0 / 32.0).abs() < 1e-9);
        assert!(
            p.weight_error < 0.05,
            "merging near-twins barely changes weights: {}",
            p.weight_error
        );
    }

    #[test]
    fn rarely_used_experts_are_removed_and_redirected_to_their_closest_survivor() {
        let a = rand_vec(5, 32);
        let near_a: Vec<f32> = a
            .iter()
            .zip(rand_vec(6, 32))
            .map(|(x, n)| x + n * 0.4)
            .collect();
        let weights = vec![a, rand_vec(7, 32), rand_vec(8, 32), near_a];
        let p = plan(&weights, &[40.0, 30.0, 29.0, 1.0], &OPT).unwrap();
        assert_eq!(
            p.actions,
            vec![Action::Remove {
                expert: 3,
                redirect_to: 0
            }]
        );
        assert!((p.redirected_mass - 0.01).abs() < 1e-9);
        assert_eq!(p.kept, vec![0, 1, 2]);
    }

    #[test]
    fn the_floor_on_expert_count_is_respected_and_bad_input_is_refused() {
        let w = vec![rand_vec(9, 16); 6]; // six identical experts
        let p = plan(
            &w,
            &[1.0; 6],
            &Options {
                min_experts: 3,
                ..OPT
            },
        )
        .unwrap();
        assert_eq!(p.kept.len(), 3, "never below the floor");
        assert_eq!(p.weight_error, 0.0, "identical experts merge with no error");
        assert!(plan(&[], &[], &OPT).is_none());
        assert!(plan(&[vec![1.0], vec![1.0, 2.0]], &[1.0, 1.0], &OPT).is_none());
        assert!(plan(&[vec![1.0]], &[0.0], &OPT).is_none());
        assert!(plan(&[vec![1.0]], &[1.0, 2.0], &OPT).is_none());
        // a healthy, diverse layer needs no changes
        let diverse: Vec<Vec<f32>> = (0..8).map(|i| rand_vec(20 + i, 48)).collect();
        let none = plan(&diverse, &[1.0; 8], &OPT).unwrap();
        assert!(none.actions.is_empty() && none.kept.len() == 8 && none.redirected_mass == 0.0);
    }
}
