//! Route census: what a batch of tokens (or several concurrent requests)
//! collectively needs from one layer, so each expert is fetched once and
//! the most-demanded are staged first.

use std::collections::BTreeMap;

use crate::ExpertKey;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Demand {
    pub key: ExpertKey,
    /// Tokens (or requests) routed to this expert.
    pub tokens: u32,
    /// Sum of gate weights across those tokens.
    pub gate_mass: f64,
}

/// `routes[t]` is token `t`'s selected `(expert, gate weight)` list at `layer`.
pub fn census(layer: usize, routes: &[Vec<(usize, f32)>]) -> Vec<Demand> {
    let mut m: BTreeMap<usize, (u32, f64)> = BTreeMap::new();
    for token in routes {
        for (e, w) in token {
            let x = m.entry(*e).or_default();
            x.0 += 1;
            x.1 += *w as f64;
        }
    }
    let mut v: Vec<Demand> = m
        .into_iter()
        .map(|(e, (tokens, gate_mass))| Demand {
            key: ExpertKey::new(layer, e),
            tokens,
            gate_mass,
        })
        .collect();
    v.sort_by(|a, b| {
        b.tokens
            .cmp(&a.tokens)
            .then(b.gate_mass.total_cmp(&a.gate_mass))
            .then(a.key.cmp(&b.key))
    });
    v
}

/// Merges per-request censuses of the same layer: an expert wanted by many
/// requests is fetched once and ranks first.
pub fn merge(per_request: &[Vec<Demand>]) -> Vec<(ExpertKey, u32, u32)> {
    let mut m: BTreeMap<ExpertKey, (u32, u32)> = BTreeMap::new();
    for req in per_request {
        for d in req {
            let x = m.entry(d.key).or_default();
            x.0 += d.tokens;
            x.1 += 1; // requests
        }
    }
    let mut v: Vec<_> = m.into_iter().map(|(k, (t, r))| (k, t, r)).collect();
    v.sort_by(|a, b| b.2.cmp(&a.2).then(b.1.cmp(&a.1)).then(a.0.cmp(&b.0)));
    v
}

/// The experts to fetch: demanded ones that are not already resident.
pub fn missing(demand: &[Demand], resident: impl Fn(&ExpertKey) -> bool) -> Vec<Demand> {
    demand
        .iter()
        .copied()
        .filter(|d| !resident(&d.key))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn census_counts_unions_and_orders_by_demand() {
        let routes = vec![
            vec![(3, 0.6), (7, 0.4)],
            vec![(3, 0.5), (1, 0.5)],
            vec![(3, 0.9), (7, 0.1)],
            vec![(9, 1.0)],
        ];
        let c = census(4, &routes);
        assert_eq!(
            c.iter().map(|d| d.key.expert).collect::<Vec<_>>(),
            vec![3, 7, 9, 1],
            "ties on token count break by gate mass"
        );
        assert_eq!(c[0].tokens, 3);
        assert!((c[0].gate_mass - 2.0).abs() < 1e-6);
        assert!(c.iter().all(|d| d.key.layer == 4));
        assert!(census(0, &[]).is_empty());
    }

    #[test]
    fn merging_requests_ranks_shared_experts_first() {
        let a = census(0, &[vec![(1, 1.0)], vec![(1, 1.0)], vec![(2, 1.0)]]);
        let b = census(0, &[vec![(2, 1.0)], vec![(5, 1.0)]]);
        let c = census(0, &[vec![(2, 1.0)]]);
        let m = merge(&[a, b, c]);
        assert_eq!(
            m[0],
            (ExpertKey::new(0, 2), 3, 3),
            "wanted by all three requests"
        );
        assert_eq!(m.len(), 3);
        let need = missing(&census(0, &[vec![(1, 1.0), (2, 1.0)]]), |k| k.expert == 1);
        assert_eq!(need.len(), 1);
        assert_eq!(need[0].key.expert, 2);
    }
}
