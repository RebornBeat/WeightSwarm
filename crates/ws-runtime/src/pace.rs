//! How many of a model's threads a pass really uses. Results do not depend on it, so it may change between passes:
//!
//! * prompts and single tokens can have different settings, as a prompt is limited by arithmetic and a single token by memory
//!   bandwidth, which few cores exhaust ([`measure`] finds the settings on the running model);
//! * a temperature limit takes cores away while the processor is hot ([`watch_temperature`]).

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use ws_infer::energy::EnergyMeter;
use ws_infer::thermal::{Governor, Sensors};

use crate::kv::{KvCache, KvFormat};
use crate::model::{Model, Want};
use crate::{Error, Result};

/// Passes over at least this many tokens count as prompts.
const PROMPT: usize = 8;

static HEAT: AtomicUsize = AtomicUsize::new(usize::MAX);
static PROMPT_THREADS: AtomicUsize = AtomicUsize::new(usize::MAX);
static TOKEN_THREADS: AtomicUsize = AtomicUsize::new(usize::MAX);

thread_local! {
    static PASS: Cell<usize> = const { Cell::new(usize::MAX) };
}

/// Threads for a hand-off to the pool that asked for `wanted`.
pub(crate) fn allowed(wanted: usize) -> usize {
    wanted.min(HEAT.load(Relaxed)).min(PASS.get()).max(1)
}

/// Holds the setting for one pass on this thread.
pub(crate) struct Pass(usize);

impl Pass {
    pub(crate) fn of(tokens: usize) -> Pass {
        let kind = if tokens >= PROMPT {
            &PROMPT_THREADS
        } else {
            &TOKEN_THREADS
        };
        let before = PASS.replace(kind.load(Relaxed));
        Pass(before)
    }
}

impl Drop for Pass {
    fn drop(&mut self) {
        PASS.set(self.0);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aim {
    Speed,
    /// Fewest joules per token.
    Energy,
}

/// Threads for each kind of pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Threads {
    pub prompt: usize,
    pub token: usize,
}

/// One setting tried on one kind of pass, per token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trial {
    pub threads: usize,
    pub seconds: f64,
    pub joules: Option<f64>,
}

/// Applies `t` to every model of this process.
pub fn set(t: Threads) {
    PROMPT_THREADS.store(t.prompt.max(1), Relaxed);
    TOKEN_THREADS.store(t.token.max(1), Relaxed);
}

/// The fewest threads within 3% of the fastest trial, or the trial that used least energy.
pub fn choose(trials: &[Trial], aim: Aim) -> Option<usize> {
    if aim == Aim::Energy {
        let mut known: Vec<(usize, f64)> = Vec::new();
        for t in trials {
            known.push((t.threads, t.joules.filter(|j| j.is_finite() && *j > 0.0)?));
        }
        return known
            .into_iter()
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
            .map(|(n, _)| n);
    }
    let best = trials.iter().map(|t| t.seconds).min_by(f64::total_cmp)?;
    trials
        .iter()
        .filter(|t| t.seconds <= best * 1.03)
        .map(|t| t.threads)
        .min()
}

/// Times `model` with 1, 2, 4, … threads up to its own number, on a short prompt and on single tokens. Returns the trials of
/// each kind and leaves the settings as they were.
pub fn measure(model: &Model, meter: &EnergyMeter) -> Result<[Vec<Trial>; 2]> {
    const TOKENS: usize = 64;
    const STEPS: usize = 8;
    let mut counts: Vec<usize> = std::iter::successors(Some(1), |n| Some(n * 2))
        .take_while(|n| *n < model.threads)
        .collect();
    counts.push(model.threads);
    if model.cfg.max_seq < TOKENS + STEPS {
        return Err(Error::Context(
            "the context is too short to measure thread settings".into(),
        ));
    }
    let vocab = model.cfg.vocab as u32;
    let prompt: Vec<u32> = (0..TOKENS as u32).map(|i| (i * 7919 + 1) % vocab).collect();
    let before = Threads {
        prompt: PROMPT_THREADS.load(Relaxed),
        token: TOKEN_THREADS.load(Relaxed),
    };
    let mut out = [Vec::new(), Vec::new()];
    let mut run = || -> Result<()> {
        // the first pass reads weights in from disk; it is not a trial
        model.forward(
            &prompt,
            &mut KvCache::new(&model.cfg, KvFormat::F32),
            Want::Last,
        )?;
        for n in &counts {
            set(Threads {
                prompt: *n,
                token: *n,
            });
            let mut cache = KvCache::new(&model.cfg, KvFormat::F32);
            // the better of two, as another program may have disturbed one
            let mut best = [None::<Trial>; 2];
            for _ in 0..2 {
                cache.truncate(0);
                let mut time = |kind: usize, tokens: usize, f: &mut dyn FnMut() -> Result<()>| {
                    let start = Instant::now();
                    let (r, joules) = meter.measure(f);
                    let t = Trial {
                        threads: *n,
                        seconds: start.elapsed().as_secs_f64() / tokens as f64,
                        joules: joules.filter(|j| *j > 0.0).map(|j| j / tokens as f64),
                    };
                    if best[kind].is_none_or(|b| t.seconds < b.seconds) {
                        best[kind] = Some(t);
                    }
                    r
                };
                time(0, TOKENS, &mut || {
                    model.forward(&prompt, &mut cache, Want::Last).map(drop)
                })?;
                time(1, STEPS, &mut || {
                    prompt[..STEPS]
                        .iter()
                        .try_for_each(|t| model.forward(&[*t], &mut cache, Want::Last).map(drop))
                })?;
            }
            for (o, b) in out.iter_mut().zip(best) {
                o.extend(b);
            }
        }
        Ok(())
    };
    let r = run();
    PROMPT_THREADS.store(before.prompt, Relaxed);
    TOKEN_THREADS.store(before.token, Relaxed);
    r.map(|()| out)
}

/// Keeps the processor below `limit` °C from now on by using fewer cores while it is hotter. Fails where no temperature can be
/// read.
pub fn watch_temperature(limit: f64, cores: usize) -> Result<()> {
    let sensors = Sensors::system();
    if !sensors.available() {
        return Err(Error::Config(
            "no processor temperature can be read on this machine".into(),
        ));
    }
    std::thread::Builder::new()
        .name("ws-heat".into())
        .spawn(move || {
            let mut g = Governor::new(limit, cores);
            let mut last = cores;
            loop {
                if let Some(c) = sensors.hottest() {
                    let n = g.update(c);
                    if n != last {
                        tracing::info!("{c:.0} °C: using {n} of {cores} threads");
                        last = n;
                    }
                    HEAT.store(if n == cores { usize::MAX } else { n }, Relaxed);
                }
                std::thread::sleep(Duration::from_secs(2));
            }
        })
        .map_err(|e| Error::Config(format!("cannot watch the temperature: {e}")))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(threads: usize, seconds: f64, joules: Option<f64>) -> Trial {
        Trial {
            threads,
            seconds,
            joules,
        }
    }

    #[test]
    fn speed_prefers_few_threads_when_more_do_not_help_and_energy_needs_every_reading() {
        let trials = [
            t(1, 4.0, Some(20.0)),
            t(2, 2.05, Some(16.0)),
            t(4, 2.0, Some(25.0)),
            t(8, 2.3, Some(50.0)),
        ];
        assert_eq!(choose(&trials, Aim::Speed), Some(2));
        assert_eq!(choose(&trials, Aim::Energy), Some(2));
        assert_eq!(choose(&[trials[0], t(2, 1.0, None)], Aim::Energy), None);
        assert_eq!(choose(&[], Aim::Speed), None);
    }

    #[test]
    fn a_pass_sets_its_own_limit_and_measuring_changes_no_answer() {
        let cfg = crate::testing::tiny_config();
        let m = crate::testing::random_tensors(&cfg, 3, crate::loader::Scheme::Hf).model(None, 3);
        let go = || {
            m.forward(
                &[1, 2, 3],
                &mut KvCache::new(&cfg, KvFormat::F32),
                Want::Last,
            )
            .unwrap()
        };
        let want = go();
        let trials = measure(&m, &EnergyMeter::discover(std::path::Path::new("/none"))).unwrap();
        for kind in &trials {
            assert_eq!(
                kind.iter().map(|t| t.threads).collect::<Vec<_>>(),
                [1, 2, 3]
            );
            assert!(kind.iter().all(|t| t.seconds > 0.0 && t.joules.is_none()));
        }
        assert_eq!(allowed(6), 6);
        set(Threads {
            prompt: 4,
            token: 2,
        });
        {
            let _one = Pass::of(1);
            assert_eq!(allowed(6), 2);
            {
                let _many = Pass::of(100);
                assert_eq!(allowed(6), 4);
            }
            assert_eq!(allowed(6), 2);
            assert_eq!(go(), want);
        }
        set(Threads {
            prompt: usize::MAX,
            token: usize::MAX,
        });
        assert_eq!(allowed(6), 6);
    }
}
