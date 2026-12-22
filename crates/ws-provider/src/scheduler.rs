//! Priority lanes with weighted fair queuing over a global concurrency limit.
//!
//! Inference-critical fetches get the largest share, then prefetch, then
//! background repair, then seeding. Weighted (not strict) priority guarantees
//! lower lanes still make progress under sustained inference load.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use serde::Serialize;
use tokio::sync::oneshot;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Lane {
    /// A runtime is blocked on this data.
    Inference = 0,
    /// Predicted-next data.
    Prefetch = 1,
    /// Replication, repair, rebalancing, verification.
    Background = 2,
    /// Ordinary seeding to other peers.
    Seeding = 3,
}

pub const LANE_COUNT: usize = 4;
pub const DEFAULT_WEIGHTS: [u32; LANE_COUNT] = [8, 4, 2, 1];

struct Waiter {
    id: u64,
    tx: oneshot::Sender<()>,
}

struct State {
    available: usize,
    queues: [VecDeque<Waiter>; LANE_COUNT],
    vtime: [f64; LANE_COUNT],
    vclock: f64,
    weights: [f64; LANE_COUNT],
    next_id: u64,
    granted: [u64; LANE_COUNT],
}

impl State {
    fn dispatch(&mut self) {
        while self.available > 0 {
            let pick = (0..LANE_COUNT)
                .filter(|l| !self.queues[*l].is_empty())
                .min_by(|a, b| self.vtime[*a].total_cmp(&self.vtime[*b]));
            let Some(l) = pick else { break };
            let w = self.queues[l].pop_front().expect("lane checked non-empty");
            self.vclock = self.vtime[l];
            self.vtime[l] += 1.0 / self.weights[l];
            if w.tx.send(()).is_ok() {
                self.available -= 1;
                self.granted[l] += 1;
            }
        }
    }
}

#[derive(Clone)]
pub struct Scheduler {
    state: Arc<Mutex<State>>,
}

/// Proof of a concurrency slot; released on drop.
pub struct Permit {
    state: Arc<Mutex<State>>,
}

impl Drop for Permit {
    fn drop(&mut self) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.available += 1;
        st.dispatch();
    }
}

/// Removes a still-queued waiter, or returns an already-granted slot, when an
/// `acquire` future is dropped before completing.
struct WaitGuard {
    state: Arc<Mutex<State>>,
    lane: usize,
    id: u64,
    armed: bool,
}

impl Drop for WaitGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let q = &mut st.queues[self.lane];
        if let Some(pos) = q.iter().position(|w| w.id == self.id) {
            q.remove(pos);
        } else {
            // Granted but never observed: give the slot back.
            st.available += 1;
            st.dispatch();
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct SchedulerStats {
    pub granted: [u64; LANE_COUNT],
    pub queued: [usize; LANE_COUNT],
    pub available: usize,
}

impl Scheduler {
    pub fn new(limit: usize, weights: [u32; LANE_COUNT]) -> Self {
        let weights = weights.map(|w| w.max(1) as f64);
        Scheduler {
            state: Arc::new(Mutex::new(State {
                available: limit.max(1),
                queues: Default::default(),
                vtime: [0.0; LANE_COUNT],
                vclock: 0.0,
                weights,
                next_id: 0,
                granted: [0; LANE_COUNT],
            })),
        }
    }

    pub async fn acquire(&self, lane: Lane) -> Permit {
        let l = lane as usize;
        // Declared before the guard so the guard (which needs the receiver
        // alive to reason about grants) is dropped first.
        let (tx, rx) = oneshot::channel();
        let id = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let id = st.next_id;
            st.next_id += 1;
            if st.queues[l].is_empty() {
                // A lane that was idle must not bank credit while idle.
                st.vtime[l] = st.vtime[l].max(st.vclock);
            }
            st.queues[l].push_back(Waiter { id, tx });
            st.dispatch();
            id
        };
        let mut guard = WaitGuard {
            state: self.state.clone(),
            lane: l,
            id,
            armed: true,
        };
        // The sender lives in the queue until granted, so this cannot fail
        // while the guard is armed.
        let _ = rx.await;
        guard.armed = false;
        Permit {
            state: self.state.clone(),
        }
    }

    pub fn stats(&self) -> SchedulerStats {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        SchedulerStats {
            granted: st.granted,
            queued: [
                st.queues[0].len(),
                st.queues[1].len(),
                st.queues[2].len(),
                st.queues[3].len(),
            ],
            available: st.available,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn limit_is_enforced_and_released() {
        let s = Scheduler::new(2, DEFAULT_WEIGHTS);
        let a = s.acquire(Lane::Inference).await;
        let b = s.acquire(Lane::Inference).await;
        assert_eq!(s.stats().available, 0);
        let s2 = s.clone();
        let t = tokio::spawn(async move { s2.acquire(Lane::Prefetch).await });
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(!t.is_finished());
        drop(a);
        let c = t.await.unwrap();
        drop((b, c));
        assert_eq!(s.stats().available, 2);
    }

    #[tokio::test]
    async fn weighted_share_favours_inference_without_starving_others() {
        let s = Scheduler::new(1, [8, 4, 2, 1]);
        let hold = s.acquire(Lane::Inference).await;
        let order = Arc::new(Mutex::new(Vec::new()));
        let mut tasks = Vec::new();
        for lane in [
            Lane::Seeding,
            Lane::Background,
            Lane::Prefetch,
            Lane::Inference,
        ] {
            for _ in 0..30 {
                let s = s.clone();
                let order = order.clone();
                tasks.push(tokio::spawn(async move {
                    let p = s.acquire(lane).await;
                    order.lock().unwrap().push(lane);
                    tokio::task::yield_now().await;
                    drop(p);
                }));
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await; // everyone queued
        drop(hold);
        for t in tasks {
            t.await.unwrap();
        }
        let order = order.lock().unwrap();
        assert_eq!(order.len(), 120);
        // Within the first 30 grants inference must dominate…
        let first = &order[..30];
        let inf = first.iter().filter(|l| **l == Lane::Inference).count();
        let seed = first.iter().filter(|l| **l == Lane::Seeding).count();
        assert!(inf >= 14, "inference got only {inf}/30 early grants");
        // …yet seeding is not starved while inference still has work queued.
        assert!(seed >= 1, "seeding starved in the first 30 grants");
        assert!(inf > seed * 3);
    }

    #[tokio::test]
    async fn cancelled_waiters_do_not_leak_slots() {
        let s = Scheduler::new(1, DEFAULT_WEIGHTS);
        let hold = s.acquire(Lane::Inference).await;
        let mut handles = Vec::new();
        for _ in 0..10 {
            let s = s.clone();
            handles.push(tokio::spawn(async move { s.acquire(Lane::Prefetch).await }));
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
        for h in &handles {
            h.abort();
        }
        for h in handles {
            let _ = h.await;
        }
        assert_eq!(s.stats().queued, [0, 0, 0, 0]);
        drop(hold);
        assert_eq!(s.stats().available, 1);
        // and the lane still works
        let p = tokio::time::timeout(Duration::from_secs(1), s.acquire(Lane::Prefetch))
            .await
            .unwrap();
        drop(p);
    }

    #[tokio::test]
    async fn abort_racing_with_grant_never_leaks() {
        for _ in 0..200 {
            let s = Scheduler::new(1, DEFAULT_WEIGHTS);
            let hold = s.acquire(Lane::Inference).await;
            let s2 = s.clone();
            let h = tokio::spawn(async move { s2.acquire(Lane::Background).await });
            tokio::task::yield_now().await;
            drop(hold);
            h.abort();
            let _ = h.await;
            tokio::task::yield_now().await;
            assert_eq!(s.stats().available, 1, "slot leaked");
        }
    }
}
