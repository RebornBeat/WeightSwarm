//! Staged model handover. Switching models is a sequence — acquire, prepare,
//! commit at a safe boundary, retire — not a pointer flip, and "no pause" is
//! only physically possible when memory or a second device allows the new
//! model to be built while the old one keeps serving.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum State {
    Idle,
    Selected,
    Planned,
    Acquiring,
    Prepared,
    Ready,
    Committed,
    Retiring,
    Done,
    Aborted,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Resources {
    pub free_vram: u64,
    pub old_model_bytes: u64,
    pub new_model_bytes: u64,
    /// Host RAM available for staging the new model.
    pub free_ram: u64,
    /// Host→device bandwidth, bytes/s.
    pub h2d_bps: f64,
    /// Local storage read bandwidth, bytes/s.
    pub disk_bps: f64,
    /// A second device could host the new model while the old one serves.
    pub spare_device: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Strategy {
    /// The new model is built next to the old one: only the switch itself pauses.
    DualResident { pause_s: f64 },
    /// The new model is staged in host RAM while the old one serves; at the
    /// commit the old one is released and the staged copy is uploaded.
    StagedViaHost { pause_s: f64 },
    /// Neither fits alongside the old model: unload, then load from storage.
    HardSwap { pause_s: f64 },
}

impl Strategy {
    pub fn pause_s(&self) -> f64 {
        match self {
            Strategy::DualResident { pause_s }
            | Strategy::StagedViaHost { pause_s }
            | Strategy::HardSwap { pause_s } => *pause_s,
        }
    }
}

/// Fixed cost of switching the active session pointer and re-binding state.
const COMMIT_S: f64 = 0.010;

pub fn plan_strategy(r: &Resources) -> Strategy {
    if r.spare_device || r.free_vram >= r.new_model_bytes {
        return Strategy::DualResident { pause_s: COMMIT_S };
    }
    if r.free_ram >= r.new_model_bytes {
        return Strategy::StagedViaHost {
            pause_s: COMMIT_S + r.new_model_bytes as f64 / r.h2d_bps.max(1.0),
        };
    }
    // Could the new model fit if the old one were released?
    Strategy::HardSwap {
        pause_s: COMMIT_S
            + r.new_model_bytes as f64 / r.disk_bps.max(1.0)
            + r.new_model_bytes as f64 / r.h2d_bps.max(1.0),
    }
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum HandoverError {
    #[error("event {event} is not allowed in state {state:?}")]
    Illegal { state: State, event: &'static str },
    #[error("cannot commit: new model is not ready")]
    NotReady,
    #[error("cannot retire the old model while {0} request(s) are still using it")]
    InFlight(u32),
}

#[derive(Debug)]
pub struct Handover {
    state: State,
    old: Option<String>,
    new: Option<String>,
    strategy: Option<Strategy>,
    acquired: u64,
    total: u64,
    in_flight_on_old: u32,
}

impl Handover {
    pub fn new(old: Option<&str>) -> Self {
        Handover {
            state: State::Idle,
            old: old.map(str::to_string),
            new: None,
            strategy: None,
            acquired: 0,
            total: 0,
            in_flight_on_old: 0,
        }
    }

    pub fn state(&self) -> State {
        self.state
    }
    pub fn active(&self) -> Option<&str> {
        // the old model serves until the commit
        if matches!(self.state, State::Committed | State::Retiring | State::Done) {
            self.new.as_deref()
        } else {
            self.old.as_deref()
        }
    }
    pub fn strategy(&self) -> Option<Strategy> {
        self.strategy
    }
    pub fn progress(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.acquired as f64 / self.total as f64
        }
    }

    fn illegal<T>(&self, event: &'static str) -> Result<T, HandoverError> {
        Err(HandoverError::Illegal {
            state: self.state,
            event,
        })
    }

    pub fn select(&mut self, new: &str) -> Result<(), HandoverError> {
        if self.state != State::Idle {
            return self.illegal("select");
        }
        self.new = Some(new.to_string());
        self.state = State::Selected;
        Ok(())
    }

    pub fn plan(&mut self, r: &Resources) -> Result<Strategy, HandoverError> {
        if self.state != State::Selected {
            return self.illegal("plan");
        }
        let s = plan_strategy(r);
        self.strategy = Some(s);
        self.total = r.new_model_bytes;
        self.state = State::Planned;
        Ok(s)
    }

    pub fn start_acquiring(&mut self) -> Result<(), HandoverError> {
        if self.state != State::Planned {
            return self.illegal("start_acquiring");
        }
        self.state = State::Acquiring;
        Ok(())
    }

    pub fn acquired(&mut self, bytes: u64) -> Result<(), HandoverError> {
        if self.state != State::Acquiring {
            return self.illegal("acquired");
        }
        self.acquired = (self.acquired + bytes).min(self.total);
        if self.acquired >= self.total {
            self.state = State::Prepared; // all bytes in hand; runtime state still to build
        }
        Ok(())
    }

    /// Kernels/graphs/allocations for the new model are built and validated.
    pub fn prepared(&mut self) -> Result<(), HandoverError> {
        match self.state {
            State::Prepared => {
                self.state = State::Ready;
                Ok(())
            }
            _ => self.illegal("prepared"),
        }
    }

    pub fn request_started(&mut self) {
        if !matches!(self.state, State::Committed | State::Retiring | State::Done) {
            self.in_flight_on_old += 1;
        }
    }

    pub fn request_finished(&mut self) {
        self.in_flight_on_old = self.in_flight_on_old.saturating_sub(1);
    }

    /// Switches new requests to the new model at a safe boundary.
    pub fn commit(&mut self) -> Result<(), HandoverError> {
        match self.state {
            State::Ready => {
                self.state = State::Committed;
                Ok(())
            }
            State::Selected | State::Planned | State::Acquiring | State::Prepared => {
                Err(HandoverError::NotReady)
            }
            _ => self.illegal("commit"),
        }
    }

    /// Releases the old model once nothing is still running on it.
    pub fn retire(&mut self) -> Result<(), HandoverError> {
        match self.state {
            State::Committed | State::Retiring => {
                if self.in_flight_on_old > 0 {
                    self.state = State::Retiring;
                    return Err(HandoverError::InFlight(self.in_flight_on_old));
                }
                self.state = State::Done;
                Ok(())
            }
            _ => self.illegal("retire"),
        }
    }

    /// Abandons the switch. Only possible before the commit; the old model
    /// keeps serving throughout.
    pub fn abort(&mut self) -> Result<(), HandoverError> {
        match self.state {
            State::Selected
            | State::Planned
            | State::Acquiring
            | State::Prepared
            | State::Ready => {
                self.state = State::Aborted;
                self.new = None;
                Ok(())
            }
            _ => self.illegal("abort"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn res(free_vram_gb: u64, free_ram_gb: u64, spare: bool) -> Resources {
        Resources {
            free_vram: free_vram_gb << 30,
            old_model_bytes: 8 << 30,
            new_model_bytes: 8 << 30,
            free_ram: free_ram_gb << 30,
            h2d_bps: 24e9,
            disk_bps: 3e9,
            spare_device: spare,
        }
    }

    #[test]
    fn strategy_follows_what_physically_fits() {
        assert!(matches!(
            plan_strategy(&res(12, 0, false)),
            Strategy::DualResident { .. }
        ));
        assert!(
            matches!(
                plan_strategy(&res(2, 0, true)),
                Strategy::DualResident { .. }
            ),
            "a second device allows no-pause staging"
        );
        let staged = plan_strategy(&res(2, 16, false));
        assert!(matches!(staged, Strategy::StagedViaHost { .. }));
        let hard = plan_strategy(&res(2, 2, false));
        assert!(matches!(hard, Strategy::HardSwap { .. }));
        assert!(
            hard.pause_s() > staged.pause_s() * 4.0,
            "{} vs {}",
            hard.pause_s(),
            staged.pause_s()
        );
        assert!(staged.pause_s() > plan_strategy(&res(12, 0, false)).pause_s());
        assert!((plan_strategy(&res(12, 0, false)).pause_s() - 0.010).abs() < 1e-9);
    }

    #[test]
    fn the_old_model_serves_until_the_commit() {
        let mut h = Handover::new(Some("model-a"));
        assert_eq!(h.active(), Some("model-a"));
        h.select("model-b").unwrap();
        h.plan(&res(12, 0, false)).unwrap();
        h.start_acquiring().unwrap();
        assert_eq!(h.active(), Some("model-a"));
        h.acquired(4 << 30).unwrap();
        assert!((h.progress() - 0.5).abs() < 1e-9);
        assert_eq!(h.state(), State::Acquiring);
        h.acquired(100 << 30).unwrap();
        assert_eq!(
            h.state(),
            State::Prepared,
            "all bytes arrived; runtime state still to prepare"
        );
        assert_eq!(h.commit(), Err(HandoverError::NotReady));
        h.prepared().unwrap();
        assert_eq!(h.state(), State::Ready);
        assert_eq!(h.active(), Some("model-a"));
        h.commit().unwrap();
        assert_eq!(h.active(), Some("model-b"));
        h.retire().unwrap();
        assert_eq!(h.state(), State::Done);
    }

    #[test]
    fn retirement_waits_for_in_flight_requests() {
        let mut h = Handover::new(Some("a"));
        h.request_started();
        h.request_started();
        h.select("b").unwrap();
        h.plan(&res(12, 0, false)).unwrap();
        h.start_acquiring().unwrap();
        h.acquired(u64::MAX).unwrap();
        h.prepared().unwrap();
        h.commit().unwrap();
        h.request_started(); // after the commit, new requests go to the new model
        assert_eq!(h.retire(), Err(HandoverError::InFlight(2)));
        assert_eq!(h.state(), State::Retiring);
        h.request_finished();
        assert_eq!(h.retire(), Err(HandoverError::InFlight(1)));
        h.request_finished();
        assert_eq!(h.retire(), Ok(()));
        assert_eq!(h.state(), State::Done);
    }

    #[test]
    fn illegal_transitions_are_rejected_and_abort_is_safe_before_commit_only() {
        let mut h = Handover::new(None);
        assert!(matches!(
            h.plan(&res(1, 1, false)),
            Err(HandoverError::Illegal { .. })
        ));
        assert!(h.commit().is_err());
        assert!(h.retire().is_err());
        h.select("b").unwrap();
        assert!(h.select("c").is_err());
        assert!(matches!(
            h.start_acquiring(),
            Err(HandoverError::Illegal { .. })
        ));
        h.plan(&res(12, 0, false)).unwrap();
        assert!(h.plan(&res(12, 0, false)).is_err());
        h.start_acquiring().unwrap();
        h.abort().unwrap();
        assert_eq!(h.state(), State::Aborted);
        assert!(h.abort().is_err());
        assert_eq!(h.active(), None);

        let mut h = Handover::new(Some("a"));
        h.select("b").unwrap();
        h.plan(&res(12, 0, false)).unwrap();
        h.start_acquiring().unwrap();
        h.acquired(u64::MAX).unwrap();
        h.prepared().unwrap();
        h.commit().unwrap();
        assert!(
            h.abort().is_err(),
            "once committed, the old model may already be gone"
        );
    }
}
