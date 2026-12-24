//! The quantization tournament: candidates compete on bytes, error and
//! kernel time for one weight matrix, and the winner is whatever the stated
//! constraints select — never a label.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::formats::{Format, QuantMatrix};
use crate::metrics::{ErrorReport, importance_from_activations, output_error, tensor_error};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Contender {
    pub name: String,
    pub format: Format,
    /// Use activation-derived importance to choose scales.
    pub importance: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Outcome {
    pub name: String,
    pub format: Format,
    pub importance: bool,
    pub effective_bpw: f64,
    pub bytes: u64,
    pub tensor_error: ErrorReport,
    /// Relative error of `W·x` on the supplied activations.
    pub output_error: f64,
    /// Median time of one full matvec over the matrix, nanoseconds.
    pub matvec_ns: f64,
}

pub fn standard_field() -> Vec<Contender> {
    let mut v = Vec::new();
    for f in Format::ALL {
        v.push(Contender {
            name: f.name().to_string(),
            format: f,
            importance: false,
        });
    }
    for f in Format::QUANTISED {
        v.push(Contender {
            name: format!("{}+imp", f.name()),
            format: f,
            importance: true,
        });
    }
    v
}

pub fn run(
    weights: &[f32],
    cols: usize,
    activations: &[Vec<f32>],
    field: &[Contender],
    timing_reps: usize,
) -> Vec<Outcome> {
    let rows = weights.len() / cols;
    let importance = importance_from_activations(activations, cols);
    field
        .iter()
        .map(|c| {
            let q = QuantMatrix::quantize(
                c.format,
                weights,
                cols,
                c.importance.then_some(importance.as_slice()),
            );
            let deq = q.dequantize();
            let x = activations
                .first()
                .cloned()
                .unwrap_or_else(|| vec![1.0; cols]);
            let mut y = vec![0f32; rows];
            let mut times: Vec<f64> = (0..timing_reps.max(1))
                .map(|_| {
                    let t = Instant::now();
                    q.matvec(&x, &mut y);
                    std::hint::black_box(&y);
                    t.elapsed().as_nanos() as f64
                })
                .collect();
            times.sort_by(|a, b| a.total_cmp(b));
            Outcome {
                name: c.name.clone(),
                format: c.format,
                importance: c.importance,
                effective_bpw: q.data.len() as f64 * 8.0 / weights.len() as f64,
                bytes: q.data.len() as u64,
                tensor_error: tensor_error(weights, &deq),
                output_error: output_error(weights, &q, activations),
                matvec_ns: times[times.len() / 2],
            }
        })
        .collect()
}

/// Anything that competes on size, error and time: one matrix here, a whole model in `weightswarm compete`.
pub trait Rated {
    fn bytes(&self) -> u64;
    fn error(&self) -> f64;
    /// Any unit, the same for every contender; lower is better.
    fn time(&self) -> f64;
}

impl Rated for Outcome {
    fn bytes(&self) -> u64 {
        self.bytes
    }
    fn error(&self) -> f64 {
        self.output_error
    }
    fn time(&self) -> f64 {
        self.matvec_ns
    }
}

/// Outcomes not dominated on (bytes, error, time).
pub fn pareto_front<T: Rated>(outcomes: &[T]) -> Vec<&T> {
    let dominates = |a: &T, b: &T| {
        let (x, y) = (
            (a.bytes(), a.error(), a.time()),
            (b.bytes(), b.error(), b.time()),
        );
        x.0 <= y.0 && x.1 <= y.1 && x.2 <= y.2 && (x.0 < y.0 || x.1 < y.1 || x.2 < y.2)
    };
    outcomes
        .iter()
        .filter(|o| !outcomes.iter().any(|p| dominates(p, o)))
        .collect()
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Constraints {
    pub max_output_error: Option<f64>,
    pub max_bytes: Option<u64>,
}

/// Among outcomes satisfying the constraints, the fastest kernel (ties
/// broken by error). `None` when nothing qualifies.
pub fn select<'a, T: Rated>(outcomes: &'a [T], c: &Constraints) -> Option<&'a T> {
    outcomes
        .iter()
        .filter(|o| {
            c.max_output_error.is_none_or(|e| o.error() <= e)
                && c.max_bytes.is_none_or(|b| o.bytes() <= b)
        })
        .min_by(|a, b| {
            a.time()
                .total_cmp(&b.time())
                .then(a.error().total_cmp(&b.error()))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_telemetry::stats::Rng;

    fn fixture() -> (Vec<f32>, usize, Vec<Vec<f32>>) {
        let (rows, cols) = (64, 256);
        let mut rng = ws_telemetry::stats::Rng::new(11);
        let w: Vec<f32> = (0..rows * cols)
            .map(|_| (rng.unit() as f32 - 0.5) * 0.08)
            .collect();
        let mut acts = Vec::new();
        let mut r2 = Rng::new(12);
        for _ in 0..16 {
            // a few channels carry far more energy, as in real activations
            acts.push(
                (0..cols)
                    .map(|c| (r2.unit() as f32 - 0.5) * if c % 32 == 0 { 8.0 } else { 0.5 })
                    .collect(),
            );
        }
        (w, cols, acts)
    }

    #[test]
    fn bytes_and_error_order_by_precision_and_bpw_is_effective() {
        let (w, cols, acts) = fixture();
        let out = run(&w, cols, &acts, &standard_field(), 3);
        let get = |n: &str| out.iter().find(|o| o.name == n).unwrap();
        assert!((get("Q4_0").effective_bpw - 4.5).abs() < 1e-9);
        assert!(
            get("Q4_0").bytes < get("Q5_0").bytes
                && get("Q5_0").bytes < get("Q8_0").bytes
                && get("Q8_0").bytes < get("F16").bytes
        );
        assert!(
            get("Q4_0").output_error > get("Q5_0").output_error
                && get("Q5_0").output_error > get("Q8_0").output_error
        );
        assert!(get("F32").output_error < 1e-6);
        // importance weighting improves output error at identical size
        assert_eq!(get("Q4_0").bytes, get("Q4_0+imp").bytes);
        assert!(
            get("Q4_0+imp").output_error < get("Q4_0").output_error,
            "{} vs {}",
            get("Q4_0+imp").output_error,
            get("Q4_0").output_error
        );
    }

    #[test]
    fn pareto_front_removes_dominated_entries_and_select_obeys_constraints() {
        let (w, cols, acts) = fixture();
        let out = run(&w, cols, &acts, &standard_field(), 3);
        let front = pareto_front(&out);
        assert!(!front.is_empty() && front.len() < out.len());
        for o in &out {
            let dominated = out.iter().any(|p| {
                p.bytes <= o.bytes
                    && p.output_error <= o.output_error
                    && p.matvec_ns <= o.matvec_ns
                    && (p.bytes < o.bytes
                        || p.output_error < o.output_error
                        || p.matvec_ns < o.matvec_ns)
            });
            assert_eq!(
                front.iter().any(|f| f.name == o.name),
                !dominated,
                "{}",
                o.name
            );
        }
        let tight = select(
            &out,
            &Constraints {
                max_output_error: Some(0.005),
                max_bytes: None,
            },
        )
        .unwrap();
        assert!(tight.output_error <= 0.005);
        let small = select(
            &out,
            &Constraints {
                max_output_error: None,
                max_bytes: Some(out.iter().find(|o| o.name == "Q4_0").unwrap().bytes),
            },
        )
        .unwrap();
        assert!(small.bytes <= out.iter().find(|o| o.name == "Q4_0").unwrap().bytes);
        assert!(
            select(
                &out,
                &Constraints {
                    max_output_error: Some(-1.0),
                    max_bytes: None
                }
            )
            .is_none()
        );
    }
}
