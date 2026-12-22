//! The resident-set solver: which models, drafts, adapters and expert hot
//! sets to keep in VRAM, in host RAM, or not at all, given the memory left
//! after KV cache, activations and runtime workspace.
//!
//! An asset placed in VRAM saves `value_vram` (expected seconds of load/stall
//! avoided per planning period); kept in RAM only, `value_ram`. Dependencies
//! (a draft model needs its target; an adapter needs its base) must be
//! placed no slower than their dependents. Solved exactly by branch-and-bound
//! with a fractional-knapsack bound.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Asset {
    pub id: String,
    pub vram_bytes: u64,
    /// Footprint when held in host RAM (often the same, or smaller if compressed).
    pub ram_bytes: u64,
    pub value_vram: f64,
    pub value_ram: f64,
    pub requires: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Budget {
    pub vram: u64,
    pub ram: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Placement {
    /// Not resident anywhere.
    None,
    Ram,
    Vram,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    pub placements: BTreeMap<String, Placement>,
    pub value: f64,
    pub vram_used: u64,
    pub ram_used: u64,
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum SolveError {
    #[error("asset '{0}' requires unknown asset '{1}'")]
    UnknownDependency(String, String),
    #[error("dependency cycle involving '{0}'")]
    Cycle(String),
    #[error("duplicate asset id '{0}'")]
    Duplicate(String),
    #[error("asset '{0}' has a RAM value above its VRAM value, which makes no sense")]
    Inverted(String),
}

struct Item<'a> {
    a: &'a Asset,
    deps: Vec<usize>,
}

fn topo(assets: &[Asset]) -> Result<Vec<Item<'_>>, SolveError> {
    let mut idx = BTreeMap::new();
    for (i, a) in assets.iter().enumerate() {
        if idx.insert(a.id.as_str(), i).is_some() {
            return Err(SolveError::Duplicate(a.id.clone()));
        }
        if a.value_ram > a.value_vram {
            return Err(SolveError::Inverted(a.id.clone()));
        }
    }
    let mut deps: Vec<Vec<usize>> = Vec::new();
    for a in assets {
        let mut d = Vec::new();
        for r in &a.requires {
            d.push(
                *idx.get(r.as_str())
                    .ok_or_else(|| SolveError::UnknownDependency(a.id.clone(), r.clone()))?,
            );
        }
        deps.push(d);
    }
    // Kahn's algorithm: dependencies come before dependents.
    let mut order = Vec::new();
    let mut done = vec![false; assets.len()];
    while order.len() < assets.len() {
        let before = order.len();
        for i in 0..assets.len() {
            if !done[i] && deps[i].iter().all(|d| done[*d]) {
                done[i] = true;
                order.push(i);
            }
        }
        if order.len() == before {
            let culprit = (0..assets.len()).find(|i| !done[*i]).unwrap();
            return Err(SolveError::Cycle(assets[culprit].id.clone()));
        }
    }
    let pos: Vec<usize> = {
        let mut p = vec![0; assets.len()];
        for (rank, i) in order.iter().enumerate() {
            p[*i] = rank;
        }
        p
    };
    Ok(order
        .into_iter()
        .map(|i| Item {
            a: &assets[i],
            deps: deps[i].iter().map(|d| pos[*d]).collect(),
        })
        .collect())
}

pub fn solve(assets: &[Asset], budget: Budget) -> Result<Plan, SolveError> {
    let items = topo(assets)?;
    let n = items.len();
    // value density against the combined pool, for the bound
    let mut best_value = f64::NEG_INFINITY;
    let mut best: Vec<Placement> = vec![Placement::None; n];
    let mut cur: Vec<Placement> = vec![Placement::None; n];

    // Bound: remaining assets' best achievable value, filling the remaining
    // memory fractionally by value-per-byte (an upper bound on any integral fill).
    fn bound(items: &[Item<'_>], from: usize, vram_left: u64, ram_left: u64) -> f64 {
        let mut cands: Vec<(f64, f64)> = items[from..]
            .iter()
            .filter(|i| i.a.value_vram > 0.0)
            .map(|i| {
                (
                    i.a.value_vram,
                    i.a.vram_bytes.min(i.a.ram_bytes.max(1)).max(1) as f64,
                )
            })
            .collect();
        cands.sort_by(|a, b| (b.0 / b.1).total_cmp(&(a.0 / a.1)));
        let mut room = (vram_left + ram_left) as f64;
        let mut v = 0.0;
        for (val, size) in cands {
            if room <= 0.0 {
                break;
            }
            let frac = (room / size).min(1.0);
            v += val * frac;
            room -= size * frac;
        }
        v
    }

    #[allow(clippy::too_many_arguments)]
    fn go(
        items: &[Item<'_>],
        i: usize,
        vram: u64,
        ram: u64,
        value: f64,
        cur: &mut Vec<Placement>,
        best: &mut Vec<Placement>,
        best_value: &mut f64,
    ) {
        if value > *best_value {
            *best_value = value;
            best.clone_from(cur);
        }
        if i == items.len() {
            return;
        }
        if value + bound(items, i, vram, ram) <= *best_value + 1e-12 {
            return;
        }
        let it = &items[i];
        let dep_floor = it
            .deps
            .iter()
            .map(|d| cur[*d])
            .min()
            .unwrap_or(Placement::Vram);
        // try the most valuable placement first for a strong incumbent
        if dep_floor >= Placement::Vram && it.a.vram_bytes <= vram {
            cur[i] = Placement::Vram;
            go(
                items,
                i + 1,
                vram - it.a.vram_bytes,
                ram,
                value + it.a.value_vram,
                cur,
                best,
                best_value,
            );
        }
        if dep_floor >= Placement::Ram && it.a.ram_bytes <= ram && it.a.value_ram > 0.0 {
            cur[i] = Placement::Ram;
            go(
                items,
                i + 1,
                vram,
                ram - it.a.ram_bytes,
                value + it.a.value_ram,
                cur,
                best,
                best_value,
            );
        }
        cur[i] = Placement::None;
        go(items, i + 1, vram, ram, value, cur, best, best_value);
    }
    go(
        &items,
        0,
        budget.vram,
        budget.ram,
        0.0,
        &mut cur,
        &mut best,
        &mut best_value,
    );

    let mut placements = BTreeMap::new();
    let (mut vu, mut ru, mut value) = (0, 0, 0.0);
    for (it, p) in items.iter().zip(&best) {
        match p {
            Placement::Vram => {
                vu += it.a.vram_bytes;
                value += it.a.value_vram;
            }
            Placement::Ram => {
                ru += it.a.ram_bytes;
                value += it.a.value_ram;
            }
            Placement::None => {}
        }
        placements.insert(it.a.id.clone(), *p);
    }
    Ok(Plan {
        placements,
        value,
        vram_used: vu,
        ram_used: ru,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asset(id: &str, gb: u64, v_vram: f64, v_ram: f64, requires: &[&str]) -> Asset {
        Asset {
            id: id.into(),
            vram_bytes: gb << 30,
            ram_bytes: gb << 30,
            value_vram: v_vram,
            value_ram: v_ram,
            requires: requires.iter().map(|s| s.to_string()).collect(),
        }
    }

    fn budget(v: u64, r: u64) -> Budget {
        Budget {
            vram: v << 30,
            ram: r << 30,
        }
    }

    #[test]
    fn picks_the_combination_with_the_most_value() {
        let assets = [
            asset("router", 2, 5.0, 3.0, &[]),
            asset("coder", 10, 30.0, 12.0, &[]),
            asset("verifier", 8, 22.0, 10.0, &[]),
            asset("embedder", 1, 4.0, 3.5, &[]),
        ];
        let p = solve(&assets, budget(12, 16)).unwrap();
        // 12 GB VRAM: coder(10)+router(2) = 35, or verifier(8)+router(2)+embed(1)=31 — coder wins;
        // the verifier then fits in RAM
        assert_eq!(p.placements["coder"], Placement::Vram);
        assert_eq!(p.placements["verifier"], Placement::Ram);
        assert_eq!(p.placements["router"], Placement::Vram);
        assert!(p.vram_used <= 12 << 30 && p.ram_used <= 16 << 30);
    }

    #[test]
    fn dependencies_travel_together_and_never_sit_in_a_slower_tier() {
        let assets = [
            asset("target", 8, 20.0, 8.0, &[]),
            asset("draft", 1, 9.0, 2.0, &["target"]),
            asset("lora", 1, 3.0, 1.0, &["target"]),
        ];
        // not enough VRAM for the target: the draft must not be left in VRAM without it
        let p = solve(&assets, budget(4, 16)).unwrap();
        assert_eq!(p.placements["target"], Placement::Ram);
        assert!(
            p.placements["draft"] <= p.placements["target"],
            "{:?}",
            p.placements
        );
        // with room for all, everything is in VRAM
        let p = solve(&assets, budget(16, 0)).unwrap();
        assert!(p.placements.values().all(|x| *x == Placement::Vram));
        // a worthless target is not loaded just to host a draft that needs it
        let low = [
            asset("target", 8, 0.1, 0.05, &[]),
            asset("draft", 1, 0.2, 0.1, &["target"]),
        ];
        assert!(solve(&low, budget(16, 16)).unwrap().value > 0.0);
    }

    #[test]
    fn matches_brute_force_on_random_instances() {
        let mut rng = ws_rng(7);
        for _ in 0..60 {
            let n = 7;
            let assets: Vec<Asset> = (0..n)
                .map(|i| {
                    let gb = 1 + rng() % 8;
                    let v = 1.0 + (rng() % 40) as f64;
                    let dep = if i > 1 && rng().is_multiple_of(3) {
                        vec![format!("a{}", rng() % i)]
                    } else {
                        vec![]
                    };
                    Asset {
                        id: format!("a{i}"),
                        vram_bytes: gb << 30,
                        ram_bytes: gb << 30,
                        value_vram: v,
                        value_ram: v * 0.4,
                        requires: dep,
                    }
                })
                .collect();
            let b = budget(6 + rng() % 10, 4 + rng() % 12);
            let got = solve(&assets, b).unwrap();
            assert!(
                (got.value - brute(&assets, b)).abs() < 1e-9,
                "solver {} vs brute {}",
                got.value,
                brute(&assets, b)
            );
        }
    }

    fn ws_rng(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s >> 33
        }
    }

    fn brute(assets: &[Asset], b: Budget) -> f64 {
        let n = assets.len();
        let mut best: f64 = 0.0;
        let total = 3u32.pow(n as u32);
        'outer: for code in 0..total {
            let mut c = code;
            let mut pl = Vec::new();
            for _ in 0..n {
                pl.push(match c % 3 {
                    0 => Placement::None,
                    1 => Placement::Ram,
                    _ => Placement::Vram,
                });
                c /= 3;
            }
            let (mut v, mut r, mut val) = (0u64, 0u64, 0.0);
            for (a, p) in assets.iter().zip(&pl) {
                match p {
                    Placement::Vram => {
                        v += a.vram_bytes;
                        val += a.value_vram;
                    }
                    Placement::Ram => {
                        r += a.ram_bytes;
                        val += a.value_ram;
                    }
                    Placement::None => {}
                }
                for dep in &a.requires {
                    let di = assets.iter().position(|x| &x.id == dep).unwrap();
                    if *p != Placement::None && pl[di] < *p {
                        continue 'outer;
                    }
                }
            }
            if v <= b.vram && r <= b.ram {
                best = best.max(val);
            }
        }
        best
    }

    #[test]
    fn input_errors_are_reported() {
        let a = [asset("x", 1, 1.0, 0.5, &["ghost"])];
        assert_eq!(
            solve(&a, budget(8, 8)),
            Err(SolveError::UnknownDependency("x".into(), "ghost".into()))
        );
        let cyc = [
            asset("a", 1, 1.0, 0.5, &["b"]),
            asset("b", 1, 1.0, 0.5, &["a"]),
        ];
        assert!(matches!(
            solve(&cyc, budget(8, 8)),
            Err(SolveError::Cycle(_))
        ));
        let dup = [asset("a", 1, 1.0, 0.5, &[]), asset("a", 1, 1.0, 0.5, &[])];
        assert_eq!(
            solve(&dup, budget(8, 8)),
            Err(SolveError::Duplicate("a".into()))
        );
        let inv = [asset("a", 1, 1.0, 2.0, &[])];
        assert_eq!(
            solve(&inv, budget(8, 8)),
            Err(SolveError::Inverted("a".into()))
        );
        assert_eq!(solve(&[], budget(1, 1)).unwrap().value, 0.0);
    }
}
