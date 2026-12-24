//! `quantize --merge-experts`: leaves out experts of a mixture that others can stand in for (lever 55).
//!
//! The router keeps all its outputs. A table in the artifact's configuration says which stored expert answers for each of
//! them ([`ws_runtime::config::EXPERT_ALIAS`]), so layers may keep different numbers of experts.

use std::collections::{BTreeMap, HashMap, HashSet};

use ws_core::{Error, Result, manifest::Manifest};
use ws_moe::prune::{Action, Options, plan};
use ws_provider::{ReadOptions, WeightProvider};

/// Weights looked at per expert to compare them; more would not change which are alike.
const SAMPLE: usize = 1 << 16;

#[derive(Default)]
pub struct Merged {
    /// For every layer the stored expert that answers for each original one; empty for layers without experts.
    pub alias: Vec<Vec<usize>>,
    /// Tensors that are not stored.
    pub gone: HashSet<String>,
    /// Tensors stored as a weighted mean: every contribution, itself included.
    pub mean: HashMap<String, Vec<(String, f64)>>,
    pub summary: String,
}

/// `…layers.L.….experts.E.rest` as (L, E, rest, everything before E).
fn expert_of(name: &str) -> Option<(usize, usize, &str, &str)> {
    let (head, tail) = name.split_once(".experts.")?;
    let (e, rest) = tail.split_once('.')?;
    let layer = head.split_once("layers.")?.1.split('.').next()?;
    Some((layer.parse().ok()?, e.parse().ok()?, rest, head))
}

pub async fn merge(
    provider: &WeightProvider,
    src: &Manifest,
    similarity: f64,
    drop_below: f64,
    usage: Option<&[Vec<f64>]>,
) -> Result<Merged> {
    let bad = |m: &str| Error::Store(format!("--merge-experts: {m}"));
    if !(similarity > 0.0 && similarity <= 1.0) {
        return Err(bad("the similarity must be above 0 and at most 1"));
    }
    if drop_below > 0.0 && usage.is_none() {
        return Err(bad(
            "--drop-experts needs to know how often each is used: run the model with --stream-budget first",
        ));
    }
    // layer -> expert -> its tensors by role
    let mut layers: BTreeMap<usize, BTreeMap<usize, BTreeMap<&str, &str>>> = BTreeMap::new();
    for t in &src.tensors {
        if let Some((l, e, rest, _)) = expert_of(&t.name) {
            layers
                .entry(l)
                .or_default()
                .entry(e)
                .or_default()
                .insert(rest, &t.name);
        }
    }
    let Some(last) = layers.keys().next_back() else {
        return Err(bad("this model has no experts stored one by one"));
    };
    let depth = src
        .tensors
        .iter()
        .filter_map(|t| {
            t.name
                .split_once("layers.")?
                .1
                .split('.')
                .next()?
                .parse()
                .ok()
        })
        .max()
        .unwrap_or(*last)
        + 1;
    let mut out = Merged {
        alias: vec![Vec::new(); depth],
        ..Merged::default()
    };
    let (mut all, mut kept, mut redirected, mut worst) = (0, 0, 0f64, 0f64);
    for (l, experts) in &layers {
        let n = experts.len();
        if experts.keys().copied().ne(0..n) {
            return Err(bad(&format!(
                "layer {l} does not number its experts from 0"
            )));
        }
        let mut sample = Vec::with_capacity(n);
        for parts in experts.values() {
            let mut v = Vec::new();
            for name in parts.values() {
                let t = src.tensor(name).expect("listed above");
                let raw = provider.read_tensor(name, ReadOptions::default()).await?;
                let x = ws_quant::convert::decode_float(&t.dtype, &raw.data.to_bytes())
                    .ok_or_else(|| bad("needs a model that is not quantized yet"))?;
                let step = (x.len() * parts.len() / SAMPLE).max(1);
                v.extend(x.into_iter().step_by(step));
            }
            sample.push(v);
        }
        let mass = match usage.and_then(|u| u.get(*l)).filter(|u| u.len() == n) {
            // an expert never seen may still be used now and then
            Some(u) => u.iter().map(|m| m + 1e-6).collect(),
            None => vec![1.0; n],
        };
        let opt = Options {
            merge_similarity: similarity,
            remove_below_share: drop_below,
            min_experts: 1,
        };
        let p = plan(&sample, &mass, &opt)
            .ok_or_else(|| bad(&format!("the experts of layer {l} differ in shape")))?;
        let mut to: Vec<usize> = (0..n).collect();
        // who was averaged into whom
        let mut members: Vec<Vec<usize>> = (0..n).map(|e| vec![e]).collect();
        for a in &p.actions {
            let (from, into) = match *a {
                Action::Merge { from, into, .. } => {
                    let m = std::mem::take(&mut members[from]);
                    members[into].extend(m);
                    (from, into)
                }
                Action::Remove {
                    expert,
                    redirect_to,
                } => (expert, redirect_to),
            };
            to.iter_mut()
                .filter(|t| **t == from)
                .for_each(|t| *t = into);
        }
        for (e, parts) in experts {
            for (role, name) in parts {
                if to[*e] != *e {
                    out.gone.insert(name.to_string());
                } else if members[*e].len() > 1 {
                    let total: f64 = members[*e].iter().map(|m| mass[*m]).sum();
                    let from = members[*e]
                        .iter()
                        .map(|m| {
                            let other = experts[m].get(role).ok_or_else(|| {
                                bad(&format!("the experts of layer {l} differ in their tensors"))
                            })?;
                            Ok((other.to_string(), mass[*m] / total))
                        })
                        .collect::<Result<_>>()?;
                    out.mean.insert(name.to_string(), from);
                }
            }
        }
        all += n;
        kept += p.kept.len();
        redirected += p.redirected_mass / layers.len() as f64;
        worst = worst.max(p.weight_error);
        out.alias[*l] = to;
    }
    out.summary = format!(
        "\nexperts     {kept} of {all} kept; {:.1}% of the routing goes to a stand-in, weight error of changed experts up to {:.1}%{}",
        100.0 * redirected,
        100.0 * worst,
        if usage.is_some() {
            ""
        } else {
            " (assuming equal use)"
        }
    );
    Ok(out)
}
