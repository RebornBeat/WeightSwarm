//! Candidate generation, validation and tournament.
//!
//! A *campaign* takes a baseline configuration and a space of alternatives,
//! and keeps an alternative only if it
//!
//! 1. passes a **correctness gate** — a pure re-scheduling of the same
//!    arithmetic must reproduce the baseline output *bit for bit*, and a
//!    lossy change (a different format) must stay within a stated error
//!    budget; and
//! 2. is **significantly and materially faster** on paired, interleaved runs
//!    (bootstrap CI beyond a practical margin).
//!
//! Anything else is reported as parity, slower, or rejected, with the reason.
//! This executes for real on the CPU kernels in `ws-quant`; the same harness
//! drives a GPU executor when one is available.

use std::sync::Mutex;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use ws_quant::formats::{Format, QuantMatrix};
use ws_quant::metrics::output_error;
use ws_telemetry::stats::{Comparison, Rng, compare_paired, summarize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KernelVariant {
    pub format: Format,
    pub threads: usize,
    /// Rows handed to a worker at a time (work granularity).
    pub rows_per_task: usize,
}

impl KernelVariant {
    pub fn label(&self) -> String {
        format!(
            "{}/t{}/r{}",
            self.format.name(),
            self.threads,
            self.rows_per_task
        )
    }
}

/// `y = W·x` scheduled as `variant` prescribes. The arithmetic per row is
/// identical for every schedule, which is what makes bit-exactness a fair
/// correctness gate for threading changes.
pub fn matvec_variant(q: &QuantMatrix, x: &[f32], y: &mut [f32], v: &KernelVariant) {
    if v.threads <= 1 || q.rows <= v.rows_per_task {
        q.matvec(x, y);
        return;
    }
    let rpt = v.rows_per_task.max(1);
    let work: Mutex<std::iter::Enumerate<std::slice::ChunksMut<'_, f32>>> =
        Mutex::new(y.chunks_mut(rpt).enumerate());
    std::thread::scope(|s| {
        for _ in 0..v.threads {
            s.spawn(|| {
                loop {
                    let next = work.lock().unwrap_or_else(|p| p.into_inner()).next();
                    let Some((i, out)) = next else { break };
                    q.matvec_rows(x, i * rpt, out);
                }
            });
        }
    });
}

#[derive(Clone, Debug)]
pub struct Campaign {
    pub rows: usize,
    pub cols: usize,
    pub baseline: KernelVariant,
    pub candidates: Vec<KernelVariant>,
    /// Paired timing rounds (each round runs every variant once, in a
    /// rotating order, so drift hits all variants equally).
    pub rounds: usize,
    /// Allowed relative output error for lossy (different-format) candidates.
    pub max_output_error: f64,
    pub seed: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Verdict {
    /// Faster with confidence, and correct.
    Win,
    /// Correct but not distinguishably faster.
    Parity,
    /// Correct but significantly slower.
    Slower,
    Rejected(String),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Trial {
    pub variant: KernelVariant,
    pub verdict: Verdict,
    /// Geometric-mean throughput ratio vs baseline with CI (None if rejected).
    pub speedup: Option<Comparison>,
    pub output_error: f64,
    pub median_ns: f64,
    pub bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Report {
    pub baseline: Trial,
    pub trials: Vec<Trial>,
    /// The fastest winning variant, if any beat the baseline.
    pub winner: Option<KernelVariant>,
    /// Hardware threads available when the campaign ran.
    pub hardware_threads: usize,
}

fn gauss(rng: &mut Rng) -> f32 {
    let (u1, u2) = (rng.unit().max(1e-12), rng.unit());
    ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
}

/// Runs the campaign with real timing of the real kernels.
pub fn run(c: &Campaign) -> Report {
    run_with(c, None)
}

/// Supplies the duration (ns) of one execution of a variant. Production uses
/// the real kernels; tests inject a synthetic clock to exercise the verdict
/// logic deterministically, independent of machine load.
pub type Timer<'a> = &'a mut dyn FnMut(&KernelVariant) -> f64;

pub fn run_with(c: &Campaign, mut timer: Option<Timer<'_>>) -> Report {
    let mut rng = Rng::new(c.seed);
    let w: Vec<f32> = (0..c.rows * c.cols)
        .map(|_| gauss(&mut rng) * 0.02)
        .collect();
    let x: Vec<f32> = (0..c.cols).map(|_| gauss(&mut rng)).collect();
    let samples: Vec<Vec<f32>> = (0..4)
        .map(|_| (0..c.cols).map(|_| gauss(&mut rng)).collect())
        .collect();

    // quantize once per distinct format
    let mut mats: Vec<(Format, QuantMatrix)> = Vec::new();
    let all: Vec<KernelVariant> = std::iter::once(c.baseline)
        .chain(c.candidates.iter().copied().filter(|v| *v != c.baseline))
        .collect();
    for v in &all {
        if !mats.iter().any(|(f, _)| *f == v.format) {
            mats.push((v.format, QuantMatrix::quantize(v.format, &w, c.cols, None)));
        }
    }
    let mat = |f: Format| {
        &mats
            .iter()
            .find(|(g, _)| *g == f)
            .expect("quantized above")
            .1
    };

    // correctness gate
    let mut reference = vec![0f32; c.rows];
    matvec_variant(mat(c.baseline.format), &x, &mut reference, &c.baseline);
    let mut gate: Vec<Option<String>> = Vec::new();
    let mut errors: Vec<f64> = Vec::new();
    for v in &all {
        let mut y = vec![0f32; c.rows];
        matvec_variant(mat(v.format), &x, &mut y, v);
        let err = output_error(&w, mat(v.format), &samples);
        errors.push(err);
        gate.push(if y.iter().any(|f| !f.is_finite()) {
            Some("produced non-finite output".into())
        } else if v.format == c.baseline.format && y != reference {
            Some("a re-scheduling of the same arithmetic changed the output bits".into())
        } else if v.format != c.baseline.format && err > c.max_output_error {
            Some(format!(
                "output error {err:.4} exceeds the {:.4} budget",
                c.max_output_error
            ))
        } else {
            None
        });
    }

    // paired, interleaved timing of every variant that passed the gate
    let live: Vec<usize> = (0..all.len()).filter(|i| gate[*i].is_none()).collect();
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); all.len()];
    let mut y = vec![0f32; c.rows];
    for round in 0..c.rounds.max(1) + 1 {
        for k in 0..live.len() {
            let i = live[(k + round) % live.len()]; // rotate the order each round
            let ns = match timer.as_deref_mut() {
                Some(t) => t(&all[i]),
                None => {
                    let t = Instant::now();
                    matvec_variant(mat(all[i].format), &x, &mut y, &all[i]);
                    std::hint::black_box(&y);
                    t.elapsed().as_nanos() as f64
                }
            };
            if round > 0 {
                times[i].push(ns); // round 0 is warm-up
            }
        }
    }

    let base_times = times[0].clone();
    let mk = |i: usize| -> Trial {
        let v = all[i];
        let bytes = mat(v.format).data.len() as u64;
        if let Some(why) = &gate[i] {
            return Trial {
                variant: v,
                verdict: Verdict::Rejected(why.clone()),
                speedup: None,
                output_error: errors[i],
                median_ns: f64::NAN,
                bytes,
            };
        }
        let median_ns = summarize(&times[i]).p50;
        // `compare_paired(a, b)` reports b/a. With a = candidate time and
        // b = baseline time that is baseline/candidate: > 1 means faster.
        let speedup = compare_paired(&times[i], &base_times, c.seed ^ i as u64);
        let verdict = match speedup {
            _ if i == 0 => Verdict::Parity,
            Some(s) if s.ci_low > 1.005 => Verdict::Win,
            Some(s) if s.ci_high < 0.995 => Verdict::Slower,
            _ => Verdict::Parity,
        };
        Trial {
            variant: v,
            verdict,
            speedup,
            output_error: errors[i],
            median_ns,
            bytes,
        }
    };
    let baseline = mk(0);
    let trials: Vec<Trial> = (1..all.len()).map(mk).collect();
    let winner = trials
        .iter()
        .filter(|t| t.verdict == Verdict::Win)
        .min_by(|a, b| a.median_ns.total_cmp(&b.median_ns))
        .map(|t| t.variant);
    Report {
        baseline,
        trials,
        winner,
        hardware_threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
    }
}

/// The standard search space for a CPU matvec on this machine.
pub fn default_space(
    baseline_format: Format,
    extra_formats: &[Format],
    hw_threads: usize,
) -> Vec<KernelVariant> {
    let mut threads = vec![1usize];
    let mut t = 2;
    while t <= hw_threads.max(1) {
        threads.push(t);
        t *= 2;
    }
    if !threads.contains(&hw_threads) && hw_threads > 1 {
        threads.push(hw_threads);
    }
    let mut out = Vec::new();
    for f in std::iter::once(baseline_format).chain(extra_formats.iter().copied()) {
        for t in &threads {
            for r in [8usize, 32, 128] {
                out.push(KernelVariant {
                    format: f,
                    threads: *t,
                    rows_per_task: r,
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn campaign(candidates: Vec<KernelVariant>, rows: usize, cols: usize) -> Campaign {
        Campaign {
            rows,
            cols,
            baseline: KernelVariant {
                format: Format::Q4_0,
                threads: 1,
                rows_per_task: 32,
            },
            candidates,
            rounds: 12,
            max_output_error: 0.25,
            seed: 7,
        }
    }

    #[test]
    fn threaded_schedules_reproduce_the_single_thread_bits_exactly() {
        let mut rng = Rng::new(1);
        let (rows, cols) = (257, 128); // ragged against every chunk size
        let w: Vec<f32> = (0..rows * cols).map(|_| gauss(&mut rng) * 0.05).collect();
        let x: Vec<f32> = (0..cols).map(|_| gauss(&mut rng)).collect();
        for f in Format::ALL {
            let q = QuantMatrix::quantize(f, &w, cols, None);
            let mut reference = vec![0f32; rows];
            q.matvec(&x, &mut reference);
            for (threads, rpt) in [(2, 8), (3, 32), (8, 5), (16, 1), (4, 1000)] {
                let mut y = vec![0f32; rows];
                matvec_variant(
                    &q,
                    &x,
                    &mut y,
                    &KernelVariant {
                        format: f,
                        threads,
                        rows_per_task: rpt,
                    },
                );
                assert_eq!(y, reference, "{f:?} t{threads} r{rpt}");
            }
        }
    }

    #[test]
    fn matvec_rows_matches_the_full_product() {
        let mut rng = Rng::new(2);
        let (rows, cols) = (10, 64);
        let w: Vec<f32> = (0..rows * cols).map(|_| gauss(&mut rng)).collect();
        let x: Vec<f32> = (0..cols).map(|_| gauss(&mut rng)).collect();
        let q = QuantMatrix::quantize(Format::Q8_0, &w, cols, None);
        let mut full = vec![0f32; rows];
        q.matvec(&x, &mut full);
        let mut part = vec![0f32; 4];
        q.matvec_rows(&x, 3, &mut part);
        assert_eq!(part, full[3..7]);
    }

    #[test]
    fn lossy_candidates_beyond_the_error_budget_are_rejected_with_a_reason() {
        let strict = Campaign {
            max_output_error: 0.001,
            ..campaign(
                vec![
                    KernelVariant {
                        format: Format::Q4_0,
                        threads: 1,
                        rows_per_task: 32,
                    },
                    KernelVariant {
                        format: Format::Q8_0,
                        threads: 1,
                        rows_per_task: 32,
                    },
                    KernelVariant {
                        format: Format::F32,
                        threads: 1,
                        rows_per_task: 32,
                    },
                ],
                256,
                256,
            )
        };
        let r = run(&strict);
        // Q8_0 (~0.3% error) and F32 (exact) are formats other than the Q4_0 baseline
        let by = |f: Format| r.trials.iter().find(|t| t.variant.format == f).unwrap();
        assert!(
            matches!(by(Format::Q8_0).verdict, Verdict::Rejected(ref why) if why.contains("budget")),
            "{:?}",
            by(Format::Q8_0)
        );
        assert!(
            !matches!(by(Format::F32).verdict, Verdict::Rejected(_)),
            "an exact format cannot exceed the error budget"
        );
        assert!(r.trials.iter().all(|t| t.variant != r.baseline.variant));
    }

    /// A synthetic clock: the baseline takes 1 ms; each variant is a
    /// multiple of that, with a little deterministic jitter.
    fn clock(factor: impl Fn(&KernelVariant) -> f64) -> impl FnMut(&KernelVariant) -> f64 {
        let mut rng = Rng::new(99);
        move |v| 1_000_000.0 * factor(v) * (1.0 + (rng.unit() - 0.5) * 0.02)
    }

    #[test]
    fn verdicts_follow_the_measured_ratio() {
        let fast = KernelVariant {
            format: Format::Q4_0,
            threads: 4,
            rows_per_task: 32,
        };
        let same = KernelVariant {
            format: Format::Q4_0,
            threads: 1,
            rows_per_task: 128,
        };
        let slow = KernelVariant {
            format: Format::Q4_0,
            threads: 2,
            rows_per_task: 8,
        };
        let marginal = KernelVariant {
            format: Format::Q4_0,
            threads: 3,
            rows_per_task: 8,
        }; // 0.2% faster: inside the margin
        let mut t = clock(|v| match v {
            v if *v == fast => 0.40,
            v if *v == slow => 1.60,
            v if *v == marginal => 0.998,
            _ => 1.0,
        });
        let r = run_with(
            &campaign(vec![fast, same, slow, marginal], 128, 128),
            Some(&mut t),
        );
        let get = |v: KernelVariant| r.trials.iter().find(|x| x.variant == v).unwrap();
        assert_eq!(get(fast).verdict, Verdict::Win);
        assert!(
            (get(fast).speedup.unwrap().ratio - 2.5).abs() < 0.1,
            "{:?}",
            get(fast).speedup
        );
        assert_eq!(
            get(same).verdict,
            Verdict::Parity,
            "identical cost is parity, not a win"
        );
        assert_eq!(get(slow).verdict, Verdict::Slower);
        assert_eq!(
            get(marginal).verdict,
            Verdict::Parity,
            "a 0.2% edge is below the practical margin"
        );
        assert_eq!(r.winner, Some(fast));
    }

    #[test]
    fn the_fastest_of_several_winners_is_chosen() {
        let baseline_fmt = Format::Q4_0;
        let a = KernelVariant {
            format: baseline_fmt,
            threads: 2,
            rows_per_task: 32,
        };
        let b = KernelVariant {
            format: baseline_fmt,
            threads: 4,
            rows_per_task: 32,
        };
        let mut t = clock(|v| {
            if *v == a {
                0.6
            } else if *v == b {
                0.3
            } else {
                1.0
            }
        });
        let r = run_with(&campaign(vec![a, b], 64, 64), Some(&mut t));
        assert_eq!(r.winner, Some(b));
        assert!(r.trials.iter().all(|x| x.verdict == Verdict::Win));
    }

    #[test]
    fn the_real_timer_never_contradicts_its_own_confidence_interval() {
        // machine-dependent outcome, machine-independent consistency
        let hw = std::thread::available_parallelism().map_or(1, |n| n.get());
        let cand = KernelVariant {
            format: Format::Q4_0,
            threads: hw.clamp(2, 4),
            rows_per_task: 32,
        };
        let r = run(&Campaign {
            rounds: 6,
            ..campaign(vec![cand], 512, 512)
        });
        let t = &r.trials[0];
        let s = t.speedup.expect("a correct candidate has a measured ratio");
        match t.verdict {
            Verdict::Win => assert!(s.ci_low > 1.005),
            Verdict::Slower => assert!(s.ci_high < 0.995),
            Verdict::Parity => assert!(s.ci_low <= 1.005 && s.ci_high >= 0.995),
            Verdict::Rejected(ref why) => panic!("a pure re-schedule must pass the gate: {why}"),
        }
        assert_eq!(r.winner.is_some(), t.verdict == Verdict::Win);
        assert!(r.hardware_threads >= 1);
    }

    #[test]
    fn a_failing_baseline_comparison_cannot_produce_a_winner() {
        let r = run(&Campaign {
            rounds: 3,
            ..campaign(
                vec![KernelVariant {
                    format: Format::Q4_0,
                    threads: 1,
                    rows_per_task: 32,
                }],
                64,
                64,
            )
        });
        assert!(
            r.trials.is_empty(),
            "a candidate identical to the baseline is not a candidate"
        );
        assert!(r.winner.is_none());
    }

    #[test]
    fn default_space_covers_formats_threads_and_granularity() {
        let s = default_space(Format::Q4_0, &[Format::Q8_0], 8);
        assert!(s.iter().any(|v| v.format == Format::Q8_0 && v.threads == 8));
        assert!(s.iter().any(|v| v.threads == 1 && v.rows_per_task == 8));
        assert_eq!(
            s.len(),
            2 * 4 * 3,
            "2 formats × threads {{1,2,4,8}} × 3 granularities"
        );
        let uniq: std::collections::HashSet<_> = s.iter().collect();
        assert_eq!(uniq.len(), s.len());
        assert!(
            default_space(Format::F16, &[], 1)
                .iter()
                .all(|v| v.threads == 1)
        );
    }
}
