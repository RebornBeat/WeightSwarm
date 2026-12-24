//! A workflow written down by the user: which models take part, which follows which, and which must stay loaded.
//!
//! ```json
//! {"steps": [
//!   {"model": "router", "keep": true, "next": ["coder", {"model": "search", "share": 0.25}]},
//!   {"model": "coder",  "seconds": 20, "next": ["verifier"]},
//!   {"model": "search", "seconds": 5,  "next": ["coder"]},
//!   {"model": "verifier"}
//! ]}
//! ```
//!
//! The graph starts the prediction of the next model off; what is really asked for then moves it ([`TransitionModel`]).

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;

use crate::predict::TransitionModel;

/// How many observed transitions a declared one counts for.
const PRIOR: f64 = 10.0;

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum Next {
    Model(String),
    Share { model: String, share: f64 },
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Step {
    pub model: String,
    /// What may follow. Models without a share divide what the others leave over.
    #[serde(default)]
    pub next: Vec<Next>,
    /// How long the step usually takes: the time there is to load what follows.
    #[serde(default)]
    pub seconds: Option<f64>,
    /// Never unload this model.
    #[serde(default)]
    pub keep: bool,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Workflow {
    pub steps: Vec<Step>,
}

/// Loading time one run of the workflow waits for, seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Waiting {
    /// When every model is loaded only as it is asked for.
    pub on_demand: f64,
    /// When the likely next one is loaded beside the running step.
    pub prepared: f64,
}

impl Workflow {
    pub fn parse(text: &str) -> Result<Workflow, String> {
        let w: Workflow = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let mut names = BTreeSet::new();
        for s in &w.steps {
            if !names.insert(s.model.as_str()) {
                return Err(format!("'{}' is described twice", s.model));
            }
            if s.seconds.is_some_and(|t| !t.is_finite() || t < 0.0) {
                return Err(format!("the time of '{}' is not usable", s.model));
            }
        }
        if names.is_empty() {
            return Err("it has no steps".into());
        }
        for s in &w.steps {
            let mut seen = BTreeSet::new();
            let mut total = 0.0;
            for n in &s.next {
                let (m, share) = match n {
                    Next::Model(m) => (m, 0.0),
                    Next::Share { model, share } => (model, *share),
                };
                if !names.contains(m.as_str()) {
                    return Err(format!("'{m}' follows '{}' but has no step", s.model));
                }
                if !seen.insert(m) || !(0.0..=1.0).contains(&share) {
                    return Err(format!("what follows '{}' is not usable", s.model));
                }
                total += share;
            }
            if total > 1.0 + 1e-9 {
                return Err(format!("the shares after '{}' exceed 1", s.model));
            }
        }
        Ok(w)
    }

    pub fn step(&self, model: &str) -> Option<&Step> {
        self.steps.iter().find(|s| s.model == model)
    }

    /// Successors of a step with their probabilities.
    pub fn after(&self, model: &str) -> Vec<(&str, f64)> {
        let Some(s) = self.step(model) else {
            return Vec::new();
        };
        let given: f64 = s
            .next
            .iter()
            .map(|n| match n {
                Next::Share { share, .. } => *share,
                Next::Model(_) => 0.0,
            })
            .sum();
        let open = s
            .next
            .iter()
            .filter(|n| matches!(n, Next::Model(_)))
            .count()
            .max(1) as f64;
        s.next
            .iter()
            .map(|n| match n {
                Next::Model(m) => (m.as_str(), (1.0 - given).max(0.0) / open),
                Next::Share { model, share } => (model.as_str(), *share),
            })
            .filter(|(_, p)| *p > 0.0)
            .collect()
    }

    /// Starts `m` off with the declared transitions.
    pub fn declare(&self, m: &mut TransitionModel) {
        for s in &self.steps {
            for (to, p) in self.after(&s.model) {
                m.declare(&s.model, to, p * PRIOR);
            }
        }
    }

    pub fn kept(&self) -> impl Iterator<Item = &str> {
        self.steps
            .iter()
            .filter(|s| s.keep)
            .map(|s| s.model.as_str())
    }

    /// Whether every step's model fits beside the ones that must stay. `bytes` gives each model's size.
    pub fn check(&self, memory: u64, bytes: impl Fn(&str) -> Option<u64>) -> Result<(), String> {
        let size = |m: &str| bytes(m).ok_or_else(|| format!("it uses '{m}', which is not served"));
        let mut kept = 0u64;
        for m in self.kept() {
            kept = kept.saturating_add(size(m)?);
        }
        for s in &self.steps {
            let own = if s.keep { 0 } else { size(&s.model)? };
            if kept.saturating_add(own) > memory {
                return Err(format!(
                    "'{}' does not fit beside the models it keeps loaded",
                    s.model
                ));
            }
        }
        Ok(())
    }

    /// Expected loading time of one run that follows the likeliest branch from the first step, with the models marked `keep`
    /// loaded. `load` gives bytes and loading time; the longest-unused model is unloaded for a new one.
    pub fn waiting(&self, memory: u64, load: impl Fn(&str) -> (u64, f64)) -> Waiting {
        let mut path = vec![self.steps[0].model.as_str()];
        while let Some((next, _)) = self
            .after(path[path.len() - 1])
            .into_iter()
            .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(a.0)))
        {
            if path.contains(&next) {
                break;
            }
            path.push(next);
        }
        let run = |ahead: bool| -> f64 {
            // model -> when it was last used; kept ones never leave
            let mut held: BTreeMap<&str, usize> = self.kept().map(|m| (m, usize::MAX)).collect();
            let fits = |held: &BTreeMap<&str, usize>, extra: u64| {
                held.keys().map(|m| load(m).0).sum::<u64>() + extra <= memory
            };
            let (mut wait, mut early) = (0.0, None);
            for (i, m) in path.iter().enumerate() {
                let (bytes, seconds) = load(m);
                if !held.contains_key(m) {
                    while !fits(&held, bytes) {
                        let Some(oldest) = held
                            .iter()
                            .filter(|(_, at)| **at != usize::MAX)
                            .min_by_key(|(_, at)| **at)
                            .map(|(m, _)| *m)
                        else {
                            break;
                        };
                        held.remove(oldest);
                    }
                    wait += seconds;
                } else if early == Some(*m) {
                    // loaded beside the step before, as far as that lasted
                    let slack = self.step(path[i - 1]).and_then(|s| s.seconds);
                    wait += (seconds - slack.unwrap_or(0.0)).max(0.0);
                }
                held.entry(m).and_modify(|at| {
                    if *at != usize::MAX {
                        *at = i
                    }
                });
                held.entry(m).or_insert(i);
                early = path
                    .get(i + 1)
                    .copied()
                    .filter(|n| ahead && !held.contains_key(n) && fits(&held, load(n).0));
                if let Some(n) = early {
                    held.insert(n, i);
                }
            }
            wait
        };
        Waiting {
            on_demand: run(false),
            prepared: run(true),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLOW: &str = r#"{"steps": [
        {"model": "router", "keep": true, "seconds": 1, "next": ["coder", {"model": "search", "share": 0.25}]},
        {"model": "coder", "seconds": 20, "next": ["verifier"]},
        {"model": "search", "seconds": 5, "next": ["coder"]},
        {"model": "verifier"}]}"#;

    #[test]
    fn shares_fill_up_and_start_the_prediction_which_use_then_moves() {
        let w = Workflow::parse(FLOW).unwrap();
        assert_eq!(w.after("router"), vec![("coder", 0.75), ("search", 0.25)]);
        assert!(w.after("verifier").is_empty());
        let mut t = TransitionModel::new(0.98);
        w.declare(&mut t);
        let (next, seen) = t.predict("router");
        assert_eq!(next[0].0, "coder");
        assert!((next[0].1 - 0.75).abs() < 1e-9 && seen >= 3.0);
        for _ in 0..40 {
            t.observe("router", "search");
        }
        assert_eq!(t.predict("router").0[0].0, "search");
    }

    #[test]
    fn preparing_saves_what_the_step_before_leaves_time_for() {
        let w = Workflow::parse(FLOW).unwrap();
        let load = |m: &str| match m {
            "router" => (1, 1.0),
            "coder" => (10, 8.0),
            _ => (5, 4.0),
        };
        // router (kept), coder, verifier: 8 s and 4 s of loading
        let roomy = w.waiting(100, load);
        assert_eq!(roomy.on_demand, 12.0);
        // one second of the router hides one of the coder's eight; the verifier's four fit into the coder's twenty
        assert_eq!(roomy.prepared, 7.0);
        // the verifier no longer fits beside the coder, and nothing in use is unloaded for a guess
        assert_eq!(w.waiting(12, load).prepared, 11.0);
    }

    #[test]
    fn mistakes_are_named() {
        for (text, why) in [
            (r#"{"steps": []}"#, "no steps"),
            (
                r#"{"steps": [{"model": "a", "next": ["b"]}]}"#,
                "'b' follows 'a'",
            ),
            (r#"{"steps": [{"model": "a"}, {"model": "a"}]}"#, "twice"),
            (r#"{"steps": [{"model": "a", "colour": 1}]}"#, "colour"),
            (
                r#"{"steps": [{"model": "a", "next": [{"model": "a", "share": 2}]}]}"#,
                "not usable",
            ),
        ] {
            let e = Workflow::parse(text).unwrap_err();
            assert!(e.contains(why), "{e}");
        }
        let w = Workflow::parse(FLOW).unwrap();
        let size = |m: &str| (m != "search").then_some(5);
        assert!(w.check(100, size).unwrap_err().contains("not served"));
        assert!(w.check(9, |_| Some(5)).unwrap_err().contains("beside"));
        assert!(w.check(10, |_| Some(5)).is_ok());
    }
}
