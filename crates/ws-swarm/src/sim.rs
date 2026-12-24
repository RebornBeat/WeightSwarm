//! A discrete-event simulator of a swarm's redundancy: peers come and go, some for good, some all at once; coded objects lose
//! fragments and are repaired within a bandwidth budget. It answers what README §4.1 leaves to simulation: does `k` of `n` with
//! a given repair policy keep objects readable, and what does that cost?
//!
//! What it assumes: online and offline spells are exponentially distributed and independent, except for a storm that takes a
//! share of the online peers in one moment; fragments start on distinct random peers; a repair reads `k` fragments and writes
//! the missing ones to peers that hold none of that object; a peer that comes back still has its fragments, unless they were
//! given to another peer meanwhile. It does not model bandwidth differences between peers, lookups, or malicious peers.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use serde::{Deserialize, Serialize};
use ws_telemetry::stats::Rng;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimConfig {
    pub peers: usize,
    pub objects: usize,
    /// Fragments needed and fragments made.
    pub k: usize,
    pub n: usize,
    /// Size of one object before coding, bytes.
    pub object_bytes: u64,
    pub days: f64,
    /// Mean length of an online and of an offline spell, hours.
    pub online_hours: f64,
    pub offline_hours: f64,
    /// Mean time until a peer leaves for good (a new, empty one takes its place), days.
    pub lifetime_days: f64,
    /// Repair starts when fewer than `k + repair_margin · (n − k)` fragments are online.
    pub repair_margin: f64,
    /// How often an object's fragments are counted, hours.
    pub check_hours: f64,
    /// Upload each online peer gives to repair, bytes per second.
    pub repair_bps_per_peer: f64,
    /// At `storm_day`, this share of the online peers goes offline together.
    pub storm_day: Option<f64>,
    pub storm_share: f64,
    pub seed: u64,
}

impl Default for SimConfig {
    fn default() -> Self {
        SimConfig {
            peers: 20_000,
            objects: 1_000,
            k: 150,
            n: 300,
            object_bytes: 64 << 20,
            days: 30.0,
            online_hours: 10.0,
            offline_hours: 6.0,
            lifetime_days: 60.0,
            repair_margin: 0.2,
            check_hours: 1.0,
            repair_bps_per_peer: 250e3,
            storm_day: Some(15.0),
            storm_share: 0.3,
            seed: 1,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SimResult {
    /// Share of object-time during which at least `k` fragments were online.
    pub availability: f64,
    /// Objects that were unreadable at least once.
    pub objects_ever_unreadable: usize,
    /// Objects with fewer than `k` fragments left on any peer, online or not.
    pub objects_lost: usize,
    /// The smallest and the typical number of spare fragments (online − k) seen.
    pub worst_spare: i64,
    pub mean_spare: f64,
    pub repairs: u64,
    /// Repairs that had to wait because too few fragments were online.
    pub repairs_blocked: u64,
    pub repair_bytes: u64,
    /// Average repair traffic per peer, bytes per second.
    pub repair_bps_per_peer: f64,
    pub departures: u64,
    pub events: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Event {
    Toggle(u32),
    Replace(u32),
    Check(u32),
    Repaired(u32),
    Storm,
}

struct Peer {
    online: bool,
    /// Raised on every change, so that events planned before it are recognised as stale.
    epoch: u32,
    /// `(object, fragment)` held.
    holds: Vec<(u32, u16)>,
}

struct Object {
    /// The peer responsible for each fragment; `u32::MAX` once its only copy is gone.
    holder: Vec<u32>,
    online: usize,
    since: f64,
    readable: f64,
    broken: bool,
    repairing: bool,
}

const GONE: u32 = u32::MAX;
const HOUR: f64 = 3600.0;
const DAY: f64 = 86_400.0;

struct Sim<'a> {
    c: &'a SimConfig,
    rng: Rng,
    now: f64,
    peers: Vec<Peer>,
    objects: Vec<Object>,
    /// Time in microseconds, a serial number for a fixed order, the event, and the peer epoch it belongs to.
    queue: BinaryHeap<Reverse<(u64, u64, Event, u32)>>,
    serial: u64,
    /// When the shared repair bandwidth is next free.
    repair_free: f64,
    r: SimResult,
}

pub fn check(c: &SimConfig) -> Result<(), String> {
    let positive = [
        c.days,
        c.online_hours,
        c.offline_hours,
        c.lifetime_days,
        c.check_hours,
        c.repair_bps_per_peer,
    ];
    if !positive.iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err("times and rates must be positive".into());
    }
    if c.k == 0 || c.n < c.k || c.n > u16::MAX as usize || c.n > c.peers {
        return Err("needs 0 < k ≤ n ≤ peers".into());
    }
    if c.peers > 10_000_000 || c.objects == 0 || c.objects.saturating_mul(c.n) > 500_000_000 {
        return Err("too many peers or fragments to simulate".into());
    }
    if !(0.0..=1.0).contains(&c.repair_margin) || !(0.0..=1.0).contains(&c.storm_share) {
        return Err("shares must be between 0 and 1".into());
    }
    Ok(())
}

/// Runs the simulation. The same configuration always gives the same result.
pub fn simulate(c: &SimConfig) -> Result<SimResult, String> {
    check(c)?;
    let mut s = Sim {
        c,
        rng: Rng::new(c.seed),
        now: 0.0,
        peers: Vec::with_capacity(c.peers),
        objects: Vec::with_capacity(c.objects),
        queue: BinaryHeap::new(),
        serial: 0,
        repair_free: 0.0,
        r: SimResult {
            worst_spare: i64::MAX,
            ..Default::default()
        },
    };
    s.setup();
    s.run();
    Ok(s.finish())
}

impl Sim<'_> {
    fn spell(&mut self, mean: f64) -> f64 {
        -mean * self.rng.unit().max(1e-12).ln()
    }

    fn at(&mut self, delay: f64, e: Event, epoch: u32) {
        self.serial += 1;
        let t = ((self.now + delay) * 1e6) as u64;
        self.queue.push(Reverse((t, self.serial, e, epoch)));
    }

    fn below(&mut self, n: usize) -> usize {
        ((self.rng.unit() * n as f64) as usize).min(n - 1)
    }

    fn setup(&mut self) {
        let c = self.c;
        let up = c.online_hours / (c.online_hours + c.offline_hours);
        for p in 0..c.peers {
            let online = self.rng.unit() < up;
            self.peers.push(Peer {
                online,
                epoch: 0,
                holds: Vec::new(),
            });
            let spell = self.spell(
                HOUR * if online {
                    c.online_hours
                } else {
                    c.offline_hours
                },
            );
            self.at(spell, Event::Toggle(p as u32), 0);
            let life = self.spell(DAY * c.lifetime_days);
            self.at(life, Event::Replace(p as u32), 0);
        }
        for o in 0..c.objects {
            let mut holder = Vec::with_capacity(c.n);
            let mut taken = std::collections::HashSet::with_capacity(c.n);
            while holder.len() < c.n {
                let p = self.below(c.peers) as u32;
                if taken.insert(p) {
                    self.peers[p as usize]
                        .holds
                        .push((o as u32, holder.len() as u16));
                    holder.push(p);
                }
            }
            let online = holder
                .iter()
                .filter(|p| self.peers[**p as usize].online)
                .count();
            self.objects.push(Object {
                holder,
                online,
                since: 0.0,
                readable: 0.0,
                broken: online < c.k,
                repairing: false,
            });
            // spread the checks over the interval
            let first = self.rng.unit() * c.check_hours * HOUR;
            self.at(first, Event::Check(o as u32), 0);
        }
        if let Some(d) = c.storm_day {
            self.at(d * DAY, Event::Storm, 0);
        }
    }

    fn run(&mut self) {
        let end = self.c.days * DAY;
        while let Some(Reverse((t, _, e, epoch))) = self.queue.pop() {
            let t = t as f64 / 1e6;
            if t > end {
                break;
            }
            self.now = t;
            self.r.events += 1;
            match e {
                Event::Toggle(p) if self.peers[p as usize].epoch == epoch => self.toggle(p),
                Event::Toggle(_) => {}
                Event::Replace(p) => self.replace(p),
                Event::Check(o) => self.check(o),
                Event::Repaired(o) => self.repaired(o),
                Event::Storm => {
                    for p in 0..self.peers.len() as u32 {
                        if self.peers[p as usize].online && self.rng.unit() < self.c.storm_share {
                            self.toggle(p);
                        }
                    }
                }
            }
        }
        self.now = end;
    }

    /// Changes an object's count of online fragments, keeping its record of readable time.
    fn count(&mut self, o: u32, by: isize) {
        let (now, k) = (self.now, self.c.k);
        let x = &mut self.objects[o as usize];
        if x.online >= k {
            x.readable += now - x.since;
        }
        x.since = now;
        x.online = x.online.saturating_add_signed(by);
        x.broken |= x.online < k;
        self.r.worst_spare = self.r.worst_spare.min(x.online as i64 - k as i64);
    }

    fn toggle(&mut self, p: u32) {
        let peer = &mut self.peers[p as usize];
        peer.online = !peer.online;
        peer.epoch += 1;
        let (online, epoch) = (peer.online, peer.epoch);
        let holds = std::mem::take(&mut peer.holds);
        for (o, _) in &holds {
            self.count(*o, if online { 1 } else { -1 });
        }
        self.peers[p as usize].holds = holds;
        let mean = if online {
            self.c.online_hours
        } else {
            self.c.offline_hours
        };
        let spell = self.spell(mean * HOUR);
        self.at(spell, Event::Toggle(p), epoch);
    }

    /// The peer leaves for good and an empty one takes its number, in the same state.
    fn replace(&mut self, p: u32) {
        self.r.departures += 1;
        let online = self.peers[p as usize].online;
        for (o, f) in std::mem::take(&mut self.peers[p as usize].holds) {
            self.objects[o as usize].holder[f as usize] = GONE;
            if online {
                self.count(o, -1);
            }
        }
        let life = self.spell(DAY * self.c.lifetime_days);
        self.at(life, Event::Replace(p), 0);
    }

    fn check(&mut self, o: u32) {
        let c = self.c;
        let x = &self.objects[o as usize];
        let floor = c.k as f64 + c.repair_margin * (c.n - c.k) as f64;
        if (x.online as f64) < floor && !x.repairing {
            if x.online < c.k {
                self.r.repairs_blocked += 1;
            } else {
                self.objects[o as usize].repairing = true;
                let online = self.peers.iter().filter(|p| p.online).count().max(1);
                // read k fragments, write the missing ones; all repairs share the peers' repair upload
                let fragments = c.k + c.n - self.objects[o as usize].online;
                let bytes = fragments as u64 * c.object_bytes.div_ceil(c.k as u64);
                self.r.repair_bytes += bytes;
                let start = self.repair_free.max(self.now);
                self.repair_free = start + bytes as f64 / (c.repair_bps_per_peer * online as f64);
                self.at(self.repair_free - self.now, Event::Repaired(o), 0);
            }
        }
        self.at(c.check_hours * HOUR, Event::Check(o), 0);
    }

    fn repaired(&mut self, o: u32) {
        self.objects[o as usize].repairing = false;
        if self.objects[o as usize].online < self.c.k {
            // too many left while it waited
            self.r.repairs_blocked += 1;
            return;
        }
        self.r.repairs += 1;
        let mut taken: std::collections::HashSet<u32> =
            self.objects[o as usize].holder.iter().copied().collect();
        for f in 0..self.c.n {
            let old = self.objects[o as usize].holder[f];
            if old != GONE && self.peers[old as usize].online {
                continue;
            }
            let Some(new) = (0..200).find_map(|_| {
                let p = self.below(self.c.peers) as u32;
                (self.peers[p as usize].online && !taken.contains(&p)).then_some(p)
            }) else {
                break;
            };
            if old != GONE {
                // the absent peer's copy is no longer the one that counts
                self.peers[old as usize]
                    .holds
                    .retain(|h| *h != (o, f as u16));
            }
            taken.insert(new);
            self.objects[o as usize].holder[f] = new;
            self.peers[new as usize].holds.push((o, f as u16));
            self.count(o, 1);
        }
    }

    fn finish(mut self) -> SimResult {
        for o in 0..self.objects.len() as u32 {
            self.count(o, 0);
        }
        let (c, n) = (self.c, self.objects.len() as f64);
        let span = c.days * DAY;
        self.r.availability = self.objects.iter().map(|o| o.readable).sum::<f64>() / (n * span);
        self.r.objects_ever_unreadable = self.objects.iter().filter(|o| o.broken).count();
        self.r.objects_lost = self
            .objects
            .iter()
            .filter(|o| o.holder.iter().filter(|h| **h != GONE).count() < c.k)
            .count();
        self.r.mean_spare = self
            .objects
            .iter()
            .map(|o| o.online as f64 - c.k as f64)
            .sum::<f64>()
            / n;
        self.r.repair_bps_per_peer = self.r.repair_bytes as f64 / span / c.peers as f64;
        self.r
    }
}

/// Seconds to fetch `bytes` from `sources` peers at once: bounded by the reader's download and by what the peers upload.
pub fn fetch_seconds(bytes: f64, sources: usize, peer_up_bps: f64, down_bps: f64) -> f64 {
    bytes / (peer_up_bps * sources.max(1) as f64).min(down_bps)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> SimConfig {
        SimConfig {
            peers: 600,
            objects: 60,
            k: 20,
            n: 60,
            days: 20.0,
            storm_day: None,
            ..Default::default()
        }
    }

    #[test]
    fn the_same_seed_gives_the_same_swarm() {
        let (a, b) = (simulate(&small()).unwrap(), simulate(&small()).unwrap());
        assert_eq!(format!("{a:?}"), format!("{b:?}"));
        let c = simulate(&SimConfig { seed: 2, ..small() }).unwrap();
        assert_ne!(a.events, c.events);
    }

    #[test]
    fn without_churn_nothing_happens_and_the_share_online_is_as_configured() {
        let r = simulate(&SimConfig {
            online_hours: 1e9,
            offline_hours: 1.0,
            lifetime_days: 1e9,
            ..small()
        })
        .unwrap();
        assert_eq!((r.availability, r.repairs, r.objects_lost), (1.0, 0, 0));
        assert_eq!(r.worst_spare, 40);
        // no repair wanted: about 62.5% of 60 fragments are online on average
        let r = simulate(&SimConfig {
            repair_margin: 0.0,
            lifetime_days: 1e9,
            objects: 300,
            peers: 6000,
            ..small()
        })
        .unwrap();
        assert!((r.mean_spare + 20.0 - 37.5).abs() < 1.5, "{}", r.mean_spare);
    }

    #[test]
    fn repair_is_what_keeps_objects_alive() {
        let base = SimConfig {
            lifetime_days: 8.0,
            days: 60.0,
            ..small()
        };
        let with = simulate(&base).unwrap();
        let without = simulate(&SimConfig {
            repair_bps_per_peer: 1e-6,
            ..base.clone()
        })
        .unwrap();
        assert_eq!(with.objects_lost, 0, "{with:?}");
        assert!(with.availability > 0.999 && with.repairs > 0);
        assert!(without.objects_lost > 50, "{without:?}");
        // more redundancy rides out a storm that less does not
        let storm = |n| {
            simulate(&SimConfig {
                n,
                storm_day: Some(10.0),
                storm_share: 0.5,
                ..small()
            })
            .unwrap()
            .objects_ever_unreadable
        };
        assert!(storm(60) < storm(34), "{} against {}", storm(60), storm(34));
    }

    #[test]
    fn nonsense_is_refused() {
        for c in [
            SimConfig { k: 0, ..small() },
            SimConfig { n: 10, ..small() },
            SimConfig { n: 601, ..small() },
            SimConfig {
                days: f64::NAN,
                ..small()
            },
            SimConfig {
                storm_share: 2.0,
                ..small()
            },
        ] {
            assert!(simulate(&c).is_err());
        }
        assert_eq!(fetch_seconds(100.0, 4, 5.0, 10.0), 10.0);
        assert_eq!(fetch_seconds(100.0, 1, 5.0, 10.0), 20.0);
    }
}
