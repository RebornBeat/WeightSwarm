//! Deterministic placement by weighted rendezvous (highest-random-weight)
//! hashing. Every node computes the same answer from the same peer set, so
//! no coordinator decides who stores what, and a join/leave moves only the
//! minimum of fragments.

use ws_core::ObjectId;
use ws_erasure::Params;
use ws_net::NodeId;

#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub id: NodeId,
    /// Relative capacity weight (> 0), e.g. the node's storage budget.
    pub weight: f64,
}

fn score(chunk: &ObjectId, slot: u32, node: &Candidate) -> f64 {
    let mut h = blake3::Hasher::new();
    h.update(b"weightswarm.placement.v1\0");
    h.update(chunk.as_bytes());
    h.update(&slot.to_le_bytes());
    h.update(&node.id.0);
    let bytes = h.finalize();
    let n = u64::from_le_bytes(bytes.as_bytes()[..8].try_into().expect("8 bytes"));
    // uniform in (0,1)
    let u = (n as f64 + 1.0) / (u64::MAX as f64 + 2.0);
    // weighted HRW: heavier nodes win proportionally more slots
    -node.weight.max(f64::MIN_POSITIVE) / u.ln()
}

fn top(chunk: &ObjectId, slot: u32, nodes: &[Candidate], r: usize) -> Vec<NodeId> {
    let mut v: Vec<(f64, NodeId)> = nodes
        .iter()
        .map(|c| (score(chunk, slot, c), c.id))
        .collect();
    v.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    v.into_iter().take(r).map(|x| x.1).collect()
}

/// The `r` nodes that should hold fragment `index` of `chunk`.
pub fn holders_of_fragment(
    chunk: &ObjectId,
    index: u16,
    nodes: &[Candidate],
    r: usize,
) -> Vec<NodeId> {
    top(chunk, index as u32, nodes, r)
}

/// The `r` nodes that should hold the whole chunk (hot objects).
pub fn holders_of_whole(chunk: &ObjectId, nodes: &[Candidate], r: usize) -> Vec<NodeId> {
    top(chunk, u32::MAX, nodes, r)
}

/// The fragment indexes `me` is responsible for.
pub fn fragments_for(
    me: &NodeId,
    chunk: &ObjectId,
    params: Params,
    nodes: &[Candidate],
    r: usize,
) -> Vec<u16> {
    (0..params.n)
        .filter(|i| holders_of_fragment(chunk, *i, nodes, r).contains(me))
        .collect()
}

/// Assigns every fragment of a chunk to `r` distinct nodes, never giving one
/// node more than `max_per_node` distinct fragments (use `k - 1` so no
/// single peer can reconstruct a chunk by itself). Deterministic: every node
/// computes the same assignment from the same candidate set. If the cap
/// cannot be honoured (too few candidates) it is relaxed rather than leaving
/// fragments unplaced.
pub fn assign_fragments(
    chunk: &ObjectId,
    params: Params,
    nodes: &[Candidate],
    r: usize,
    max_per_node: usize,
) -> Vec<Vec<NodeId>> {
    let r = r.max(1).min(nodes.len().max(1));
    let mut cap = max_per_node.max(1);
    while nodes.len() * cap < params.n as usize * r {
        cap += 1; // relax: availability beats the soft anti-reconstruction rule
    }
    let mut load: std::collections::HashMap<NodeId, usize> = std::collections::HashMap::new();
    let mut out = Vec::with_capacity(params.n as usize);
    for i in 0..params.n {
        let mut ranked: Vec<(f64, NodeId)> = nodes
            .iter()
            .map(|c| (score(chunk, i as u32, c), c.id))
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut chosen = Vec::with_capacity(r);
        for (_, id) in ranked {
            if load.get(&id).copied().unwrap_or(0) < cap {
                *load.entry(id).or_default() += 1;
                chosen.push(id);
                if chosen.len() == r {
                    break;
                }
            }
        }
        out.push(chosen);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cands(n: u8, weight: impl Fn(u8) -> f64) -> Vec<Candidate> {
        (0..n)
            .map(|i| Candidate {
                id: NodeId([i; 32]),
                weight: weight(i),
            })
            .collect()
    }

    #[test]
    fn deterministic_and_independent_of_input_order() {
        let c = cands(20, |_| 1.0);
        let chunk = ObjectId::of(b"c");
        let a = holders_of_fragment(&chunk, 3, &c, 3);
        let mut rev = c.clone();
        rev.reverse();
        assert_eq!(a, holders_of_fragment(&chunk, 3, &rev, 3));
        assert_eq!(a.len(), 3);
        let uniq: std::collections::HashSet<_> = a.iter().collect();
        assert_eq!(uniq.len(), 3);
    }

    #[test]
    fn load_is_balanced_across_equal_nodes() {
        let c = cands(10, |_| 1.0);
        let mut load = [0usize; 10];
        for i in 0..400u32 {
            let chunk = ObjectId::of(&i.to_le_bytes());
            for n in holders_of_fragment(&chunk, 0, &c, 1) {
                load[n.0[0] as usize] += 1;
            }
        }
        for l in load {
            assert!((15..=70).contains(&l), "unbalanced: {load:?}");
        }
    }

    #[test]
    fn heavier_nodes_get_proportionally_more() {
        let c = cands(2, |i| if i == 0 { 1.0 } else { 4.0 });
        let mut heavy = 0;
        for i in 0..2000u32 {
            let chunk = ObjectId::of(&i.to_le_bytes());
            if holders_of_fragment(&chunk, 0, &c, 1)[0] == NodeId([1; 32]) {
                heavy += 1;
            }
        }
        let share = heavy as f64 / 2000.0;
        assert!((0.74..=0.86).contains(&share), "share {share}");
    }

    #[test]
    fn departure_moves_only_that_nodes_fragments() {
        let c = cands(30, |_| 1.0);
        let gone = c[5].id;
        let rest: Vec<_> = c.iter().copied().filter(|x| x.id != gone).collect();
        let mut moved = 0;
        let mut total = 0;
        for i in 0..300u32 {
            let chunk = ObjectId::of(&i.to_le_bytes());
            let before = holders_of_fragment(&chunk, 1, &c, 1)[0];
            let after = holders_of_fragment(&chunk, 1, &rest, 1)[0];
            total += 1;
            if before != after {
                moved += 1;
                assert_eq!(before, gone, "only the departed node's data may move");
            }
        }
        assert!(moved > 0 && moved < total / 5);
    }

    #[test]
    fn capped_assignment_never_lets_one_node_reconstruct() {
        let c = cands(8, |_| 1.0);
        let params = Params::new(4, 8).unwrap();
        for seed in 0..50u32 {
            let chunk = ObjectId::of(&seed.to_le_bytes());
            let a = assign_fragments(&chunk, params, &c, 1, 3);
            assert_eq!(a.len(), 8);
            let mut load: std::collections::HashMap<NodeId, usize> = Default::default();
            for holders in &a {
                assert_eq!(holders.len(), 1);
                *load.entry(holders[0]).or_default() += 1;
            }
            assert!(load.values().all(|l| *l <= 3), "{load:?}");
            assert_eq!(
                a,
                assign_fragments(&chunk, params, &c, 1, 3),
                "must be deterministic"
            );
        }
        // replicas land on distinct nodes
        let a = assign_fragments(&ObjectId::of(b"r"), params, &c, 3, 6);
        for holders in &a {
            let u: std::collections::HashSet<_> = holders.iter().collect();
            assert_eq!(u.len(), 3);
        }
        // too few nodes: the cap relaxes instead of dropping fragments
        let few = cands(2, |_| 1.0);
        let a = assign_fragments(&ObjectId::of(b"f"), params, &few, 1, 3);
        assert!(a.iter().all(|h| h.len() == 1));
    }

    #[test]
    fn fragments_for_partitions_the_chunk() {
        let c = cands(8, |_| 1.0);
        let chunk = ObjectId::of(b"part");
        let params = Params::new(4, 12).unwrap();
        let mut all: Vec<u16> = c
            .iter()
            .flat_map(|n| fragments_for(&n.id, &chunk, params, &c, 1))
            .collect();
        all.sort_unstable();
        assert_eq!(all, (0..12).collect::<Vec<u16>>());
    }
}
