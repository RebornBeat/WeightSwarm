//! Mixed-precision allocation: pick a format per tensor to minimise total
//! (weighted) error within a byte budget.

use serde::{Deserialize, Serialize};

use crate::formats::Format;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TensorOption {
    pub format: Format,
    pub bytes: u64,
    /// Sensitivity-weighted error if this format is chosen (lower is better).
    pub error: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TensorSpec {
    pub name: String,
    pub options: Vec<TensorOption>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Allocation {
    /// Chosen option index per tensor, aligned with the input.
    pub choice: Vec<usize>,
    pub total_bytes: u64,
    pub total_error: f64,
}

#[derive(Debug, PartialEq, thiserror::Error)]
pub enum AllocError {
    #[error("budget {budget} bytes cannot hold even the smallest options ({minimum} bytes)")]
    Infeasible { budget: u64, minimum: u64 },
    #[error("tensor '{0}' has no options")]
    NoOptions(String),
}

/// Upper bound on DP table cells (tensors × byte buckets) so huge models
/// stay within memory; the byte unit grows to fit.
const MAX_CELLS: usize = 40_000_000;
const MAX_BUCKETS: u64 = 16_000_000;

/// Chooses one option per tensor minimising total error within `budget`
/// bytes. This is a multiple-choice knapsack; it is solved exactly by
/// dynamic programming over byte buckets. Option sizes are rounded *up* to
/// the bucket unit, so a solution is always truly feasible; the unit is 1
/// byte (exact) whenever the table fits, and otherwise at most a fraction
/// of a percent of the budget per tensor.
pub fn allocate(specs: &[TensorSpec], budget: u64) -> Result<Allocation, AllocError> {
    for s in specs {
        if s.options.is_empty() {
            return Err(AllocError::NoOptions(s.name.clone()));
        }
    }
    let true_min: u64 = specs
        .iter()
        .map(|s| s.options.iter().map(|o| o.bytes).min().unwrap())
        .sum();
    if true_min > budget {
        return Err(AllocError::Infeasible {
            budget,
            minimum: true_min,
        });
    }
    let n = specs.len();
    if n == 0 {
        return Ok(Allocation {
            choice: vec![],
            total_bytes: 0,
            total_error: 0.0,
        });
    }
    let max_buckets = (MAX_CELLS / n).clamp(1, MAX_BUCKETS as usize) as u64;
    let unit = budget.div_ceil(max_buckets).max(1);
    let cap = (budget / unit) as usize;
    let cost = |o: &TensorOption| o.bytes.div_ceil(unit) as usize;

    // dp[b] = least error using at most b buckets over the tensors so far.
    let mut dp = vec![0f64; cap + 1];
    let mut pick: Vec<Vec<u8>> = Vec::with_capacity(n);
    for s in specs {
        let mut next = vec![f64::INFINITY; cap + 1];
        let mut chosen = vec![u8::MAX; cap + 1];
        for (i, o) in s.options.iter().enumerate() {
            let c = cost(o);
            if c > cap {
                continue;
            }
            for b in c..=cap {
                let e = dp[b - c] + o.error;
                if e < next[b] {
                    next[b] = e;
                    chosen[b] = i as u8;
                }
            }
        }
        dp = next;
        pick.push(chosen);
    }
    let mut choice = vec![0usize; n];
    let mut b = cap;
    if dp[cap].is_finite() {
        for t in (0..n).rev() {
            let i = pick[t][b] as usize;
            choice[t] = i;
            b -= cost(&specs[t].options[i]);
        }
    } else {
        // rounding made the table infeasible although real sizes fit: take
        // each tensor's smallest option, which is feasible by the check above
        for (t, s) in specs.iter().enumerate() {
            choice[t] = (0..s.options.len())
                .min_by_key(|i| s.options[*i].bytes)
                .unwrap();
        }
    }
    let total_bytes = specs
        .iter()
        .zip(&choice)
        .map(|(s, c)| s.options[*c].bytes)
        .sum();
    let total_error = specs
        .iter()
        .zip(&choice)
        .map(|(s, c)| s.options[*c].error)
        .sum();
    debug_assert!(total_bytes <= budget);
    Ok(Allocation {
        choice,
        total_bytes,
        total_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_telemetry::stats::Rng;

    fn opt(f: Format, bytes: u64, error: f64) -> TensorOption {
        TensorOption {
            format: f,
            bytes,
            error,
        }
    }

    fn random_specs(n: usize, seed: u64) -> Vec<TensorSpec> {
        let mut rng = Rng::new(seed);
        (0..n)
            .map(|i| {
                let elems = 1000.0 * (1.0 + rng.unit() * 20.0);
                let sens = 0.1 + rng.unit() * 10.0;
                let options = [
                    (Format::Q4_0, 4.5, 1.0),
                    (Format::Q5_0, 5.5, 0.45),
                    (Format::Q8_0, 8.5, 0.02),
                    (Format::F16, 16.0, 0.0),
                ]
                .iter()
                .map(|(f, bpw, e)| {
                    opt(
                        *f,
                        (elems * bpw / 8.0) as u64,
                        sens * e * elems / 1000.0 * (0.8 + 0.4 * rng.unit()),
                    )
                })
                .collect();
                TensorSpec {
                    name: format!("t{i}"),
                    options,
                }
            })
            .collect()
    }

    fn brute_force(specs: &[TensorSpec], budget: u64) -> f64 {
        fn go(specs: &[TensorSpec], i: usize, left: u64, err: f64, best: &mut f64) {
            if i == specs.len() {
                *best = best.min(err);
                return;
            }
            for o in &specs[i].options {
                if o.bytes <= left {
                    go(specs, i + 1, left - o.bytes, err + o.error, best);
                }
            }
        }
        let mut best = f64::INFINITY;
        go(specs, 0, budget, 0.0, &mut best);
        best
    }

    #[test]
    fn matches_exhaustive_search() {
        let mut exact = 0;
        for seed in 0..120 {
            let specs = random_specs(5, seed);
            let min: u64 = specs
                .iter()
                .map(|s| s.options.iter().map(|o| o.bytes).min().unwrap())
                .sum();
            let max: u64 = specs
                .iter()
                .map(|s| s.options.iter().map(|o| o.bytes).max().unwrap())
                .sum();
            let budget = min + (max - min) * (seed % 9 + 1) / 10;
            let a = allocate(&specs, budget).unwrap();
            assert!(a.total_bytes <= budget);
            let opt = brute_force(&specs, budget);
            assert!(
                a.total_error <= opt * 1.001 + 1e-9,
                "seed {seed}: dp {} vs optimum {opt}",
                a.total_error
            );
            if (a.total_error - opt).abs() < 1e-9 {
                exact += 1;
            }
        }
        assert!(exact >= 118, "only {exact}/120 were exactly optimal");
    }

    #[test]
    fn extremes_and_errors() {
        let specs = random_specs(6, 1);
        let min: u64 = specs
            .iter()
            .map(|s| s.options.iter().map(|o| o.bytes).min().unwrap())
            .sum();
        let max: u64 = specs
            .iter()
            .map(|s| s.options.iter().map(|o| o.bytes).max().unwrap())
            .sum();
        let rich = allocate(&specs, max).unwrap();
        assert!(
            rich.total_error.abs() < 1e-9,
            "unlimited budget picks lossless everywhere"
        );
        let poor = allocate(&specs, min).unwrap();
        assert_eq!(poor.total_bytes, min);
        assert!(matches!(
            allocate(&specs, min - 1),
            Err(AllocError::Infeasible { .. })
        ));
        let bad = vec![TensorSpec {
            name: "x".into(),
            options: vec![],
        }];
        assert_eq!(allocate(&bad, 10), Err(AllocError::NoOptions("x".into())));
        assert_eq!(allocate(&[], 0).unwrap().total_bytes, 0);
    }

    #[test]
    fn sensitive_tensors_get_the_extra_bits() {
        let specs: Vec<TensorSpec> = [("robust", 1.0), ("fragile", 50.0)]
            .iter()
            .map(|(n, sens)| TensorSpec {
                name: n.to_string(),
                options: vec![
                    opt(Format::Q4_0, 450, sens * 1.0),
                    opt(Format::Q8_0, 850, sens * 0.02),
                ],
            })
            .collect();
        let a = allocate(&specs, 450 + 850).unwrap();
        assert_eq!(
            specs[1].options[a.choice[1]].format,
            Format::Q8_0,
            "the fragile tensor is upgraded first"
        );
        assert_eq!(specs[0].options[a.choice[0]].format, Format::Q4_0);
    }
}
