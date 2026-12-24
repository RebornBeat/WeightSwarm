//! Curation governance: which models the network commits storage to, and
//! at what redundancy.
//!
//! A *value score* ranks models by real usage; a *tier* maps score to
//! redundancy (A = foundation/most popular, B = secondary, C = valuable
//! long tail); the *inclusion list* fills a storage budget best-first,
//! demoting before excluding. Lists are signed by a committee and recomputed
//! with hysteresis so a model hovering at a threshold does not flap between
//! tiers every week.

use serde::{Deserialize, Serialize};
use ws_core::signing::{Keypair, PublicKey, SignatureEntry, sign_digest, valid_signers_of};
use ws_core::{Error, ObjectId, Result};
use ws_erasure::Tier;

const DOMAIN: &[u8] = b"weightswarm.curation.v1\0";

/// Rolling 30-day usage signals for a model.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ValueInputs {
    pub downloads_30d: u64,
    /// Fine-tunes, quantized packs and adapters built on it.
    pub derivatives: u32,
    /// Fractional growth in likes/stars over the window (0.2 = +20%).
    pub like_growth: f64,
    pub on_leaderboards: bool,
    /// Share of downloads that went through quantized packs (0..1).
    pub quant_share: f64,
}

/// Higher is more valuable. Downloads dominate (logarithmically, so a model
/// 10× as popular is not 10× as valuable), then ecosystem size, momentum,
/// leaderboard presence and quantized-pack demand — the packs consumers
/// actually stream.
pub fn value_score(v: &ValueInputs) -> f64 {
    let downloads = (1.0 + v.downloads_30d as f64).ln();
    let ecosystem = (1.0 + v.derivatives as f64).ln();
    let momentum = v.like_growth.clamp(-1.0, 5.0);
    let board = if v.on_leaderboards { 1.0 } else { 0.0 };
    1.0 * downloads
        + 0.8 * ecosystem
        + 0.5 * momentum
        + 1.5 * board
        + 1.0 * v.quant_share.clamp(0.0, 1.0)
}

/// Whether a licence is known to allow redistributing the weights: open licences and the open-weight model licences
/// that permit it with conditions (which the recipient must read; the manifest carries the name). Anything else, an
/// unknown name included, is not assumed to.
pub fn redistributable(license: &str) -> bool {
    const KNOWN: [&str; 26] = [
        "apache-2.0",
        "mit",
        "bsd-2-clause",
        "bsd-3-clause",
        "isc",
        "unlicense",
        "cc0-1.0",
        "cc-by-4.0",
        "cc-by-sa-4.0",
        "openrail",
        "openrail++",
        "bigscience-openrail-m",
        "bigcode-openrail-m",
        "creativeml-openrail-m",
        "gpl-3.0",
        "lgpl-3.0",
        "agpl-3.0",
        "mpl-2.0",
        "llama2",
        "llama3",
        "llama3.1",
        "llama3.2",
        "llama3.3",
        "gemma",
        "modified-mit",
        "odc-by",
    ];
    let l = license.trim().to_ascii_lowercase();
    KNOWN.contains(&l.as_str())
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Thresholds {
    pub tier_a: f64,
    pub tier_b: f64,
    pub tier_c: f64,
    /// Fractional hysteresis band around a threshold (0.1 = ±10%).
    pub hysteresis: f64,
}

impl Default for Thresholds {
    fn default() -> Self {
        Thresholds {
            tier_a: 18.0,
            tier_b: 12.0,
            tier_c: 7.0,
            hysteresis: 0.10,
        }
    }
}

fn rank(t: Option<Tier>) -> u8 {
    match t {
        Some(Tier::A) => 3,
        Some(Tier::B) => 2,
        Some(Tier::C) => 1,
        None => 0,
    }
}

/// The tier a score earns. With a `previous` tier, a model only moves when
/// the score clears the threshold by the hysteresis margin.
pub fn tier_for(score: f64, th: &Thresholds, previous: Option<Tier>) -> Option<Tier> {
    let raw = |s: f64| {
        if s >= th.tier_a {
            Some(Tier::A)
        } else if s >= th.tier_b {
            Some(Tier::B)
        } else if s >= th.tier_c {
            Some(Tier::C)
        } else {
            None
        }
    };
    let fresh = raw(score);
    let Some(prev) = previous else { return fresh };
    if rank(fresh) == rank(Some(prev)) {
        return Some(prev);
    }
    let m = th.hysteresis;
    if rank(fresh) > rank(Some(prev)) {
        // promotion: must exceed the next threshold up by the margin
        let bar = match prev {
            Tier::C => th.tier_b,
            Tier::B => th.tier_a,
            Tier::A => return Some(Tier::A),
        };
        if score >= bar * (1.0 + m) {
            fresh
        } else {
            Some(prev)
        }
    } else {
        // demotion: must fall below the tier's own threshold by the margin
        let floor = match prev {
            Tier::A => th.tier_a,
            Tier::B => th.tier_b,
            Tier::C => th.tier_c,
        };
        if score < floor * (1.0 - m) {
            fresh
        } else {
            Some(prev)
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub name: String,
    pub manifest: Option<ObjectId>,
    /// Unique post-compression bytes (before redundancy).
    pub size_bytes: u64,
    pub inputs: ValueInputs,
    /// Redistribution rights verified at ingestion.
    pub license_ok: bool,
    pub previous: Option<Tier>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub name: String,
    pub manifest: Option<ObjectId>,
    pub tier: Tier,
    pub score: f64,
    /// Bytes stored across the network including redundancy.
    pub stored_bytes: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Selection {
    pub included: Vec<Entry>,
    pub excluded: Vec<(String, String)>,
    pub stored_bytes: u64,
}

fn stored(size: u64, t: Tier) -> u64 {
    (size as f64 * t.params().overhead()) as u64
}

fn lower(t: Tier) -> Option<Tier> {
    match t {
        Tier::A => Some(Tier::B),
        Tier::B => Some(Tier::C),
        Tier::C => None,
    }
}

/// Fills `budget_bytes` of network storage best-first. A model that does not
/// fit at its earned tier is demoted a tier at a time before being dropped.
pub fn select(cands: &[Candidate], th: &Thresholds, budget_bytes: u64) -> Selection {
    let mut sel = Selection::default();
    let mut scored: Vec<(&Candidate, f64)> = Vec::new();
    for c in cands {
        if !c.license_ok {
            sel.excluded.push((
                c.name.clone(),
                "license does not permit redistribution".into(),
            ));
            continue;
        }
        scored.push((c, value_score(&c.inputs)));
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.name.cmp(&b.0.name)));
    for (c, score) in scored {
        let Some(mut tier) = tier_for(score, th, c.previous) else {
            sel.excluded.push((
                c.name.clone(),
                format!(
                    "score {score:.1} is below the tier-C bar of {:.1}",
                    th.tier_c
                ),
            ));
            continue;
        };
        let earned = tier;
        loop {
            let cost = stored(c.size_bytes, tier);
            if sel.stored_bytes + cost <= budget_bytes {
                sel.stored_bytes += cost;
                sel.included.push(Entry {
                    name: c.name.clone(),
                    manifest: c.manifest,
                    tier,
                    score,
                    stored_bytes: cost,
                });
                break;
            }
            match lower(tier) {
                Some(t) => tier = t,
                None => {
                    sel.excluded.push((c.name.clone(), format!("does not fit the remaining budget even at tier C (earned tier {earned:?})")));
                    break;
                }
            }
        }
    }
    sel
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Change {
    pub name: String,
    pub from: Option<Tier>,
    pub to: Option<Tier>,
}

/// What changed between two weekly lists.
pub fn diff(old: &Selection, new: &Selection) -> Vec<Change> {
    let tier = |s: &Selection, n: &str| s.included.iter().find(|e| e.name == n).map(|e| e.tier);
    let mut names: Vec<&str> = old
        .included
        .iter()
        .chain(&new.included)
        .map(|e| e.name.as_str())
        .collect();
    names.sort();
    names.dedup();
    names
        .into_iter()
        .filter(|n| tier(old, n) != tier(new, n))
        .map(|n| Change {
            name: n.to_string(),
            from: tier(old, n),
            to: tier(new, n),
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CurationList {
    pub created_unix: u64,
    pub selection: Selection,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SignedList {
    pub list: CurationList,
    pub signatures: Vec<SignatureEntry>,
}

impl SignedList {
    fn digest(l: &CurationList) -> Result<ObjectId> {
        Ok(ObjectId::of(&serde_json::to_vec(l)?))
    }

    pub fn sign(list: CurationList, committee: &[&Keypair]) -> Result<SignedList> {
        let d = Self::digest(&list)?;
        Ok(SignedList {
            signatures: committee
                .iter()
                .map(|k| sign_digest(k, DOMAIN, &d))
                .collect(),
            list,
        })
    }

    pub fn verify(&self, trusted: &[PublicKey], threshold: usize) -> Result<()> {
        let signers = valid_signers_of(DOMAIN, &Self::digest(&self.list)?, &self.signatures);
        let good = signers.iter().filter(|k| trusted.contains(k)).count();
        if threshold == 0 || good < threshold {
            return Err(Error::Signature(format!(
                "curation list has {good} committee signature(s), {} required",
                threshold.max(1)
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs(downloads: u64, derivs: u32) -> ValueInputs {
        ValueInputs {
            downloads_30d: downloads,
            derivatives: derivs,
            like_growth: 0.0,
            on_leaderboards: false,
            quant_share: 0.0,
        }
    }

    fn cand(name: &str, gb: u64, i: ValueInputs, prev: Option<Tier>) -> Candidate {
        Candidate {
            name: name.into(),
            manifest: None,
            size_bytes: gb << 30,
            inputs: i,
            license_ok: true,
            previous: prev,
        }
    }

    #[test]
    fn the_score_rewards_usage_ecosystem_and_demand_without_letting_one_signal_run_away() {
        let base = value_score(&inputs(1000, 5));
        assert!(value_score(&inputs(10_000, 5)) > base);
        assert!(value_score(&inputs(1000, 500)) > base);
        let boosted = ValueInputs {
            on_leaderboards: true,
            quant_share: 0.8,
            like_growth: 0.5,
            ..inputs(1000, 5)
        };
        assert!(value_score(&boosted) > base + 2.0);
        // logarithmic: 100× the downloads is worth far less than 100× the score
        assert!(value_score(&inputs(100_000, 5)) < base * 2.5);
        assert!(
            value_score(&ValueInputs {
                like_growth: -9.0,
                ..inputs(1000, 5)
            }) < base,
            "momentum is clamped, not unbounded"
        );
        assert!(value_score(&inputs(0, 0)) >= 0.0);
    }

    #[test]
    fn tiers_follow_thresholds() {
        let th = Thresholds::default();
        assert_eq!(tier_for(20.0, &th, None), Some(Tier::A));
        assert_eq!(tier_for(13.0, &th, None), Some(Tier::B));
        assert_eq!(tier_for(8.0, &th, None), Some(Tier::C));
        assert_eq!(tier_for(3.0, &th, None), None);
    }

    #[test]
    fn hysteresis_stops_models_flapping_at_a_threshold() {
        let th = Thresholds::default(); // A at 18, ±10%
        // a B model scoring 18.5 has crossed the line but not by the margin
        assert_eq!(tier_for(18.5, &th, Some(Tier::B)), Some(Tier::B));
        assert_eq!(
            tier_for(20.5, &th, Some(Tier::B)),
            Some(Tier::A),
            "clear of the band: promoted"
        );
        // an A model dipping to 17 stays A; 15 demotes
        assert_eq!(tier_for(17.0, &th, Some(Tier::A)), Some(Tier::A));
        assert_eq!(tier_for(15.0, &th, Some(Tier::A)), Some(Tier::B));
        // a score oscillating around the threshold never changes tier
        let mut t = Some(Tier::B);
        for s in [18.2, 17.8, 18.4, 17.6, 18.3] {
            t = tier_for(s, &th, t);
            assert_eq!(t, Some(Tier::B));
        }
        // a C model that surges can skip straight to the tier it earned
        assert_eq!(tier_for(25.0, &th, Some(Tier::C)), Some(Tier::A));
        assert_eq!(
            tier_for(2.0, &th, Some(Tier::C)),
            None,
            "falling out entirely"
        );
    }

    #[test]
    fn the_budget_is_filled_best_first_and_demotes_before_excluding() {
        let th = Thresholds::default();
        let popular = ValueInputs {
            on_leaderboards: true,
            quant_share: 0.9,
            ..inputs(5_000_000, 4000)
        };
        let cands = [
            cand("giant", 100, popular, None),
            cand("mid", 40, inputs(60_000, 80), None),
            cand("niche", 30, inputs(2_000, 3), None),
            cand("junk", 10, inputs(5, 0), None),
        ];
        // generous budget: everything that clears the bar is included at its tier
        let all = select(&cands, &th, 10 << 40);
        assert_eq!(
            all.included
                .iter()
                .map(|e| e.name.as_str())
                .collect::<Vec<_>>(),
            vec!["giant", "mid", "niche"]
        );
        assert!(
            all.excluded
                .iter()
                .any(|(n, why)| n == "junk" && why.contains("below"))
        );
        assert_eq!(all.included[0].tier, Tier::A);
        assert_eq!(
            all.included[0].stored_bytes,
            200 << 30,
            "tier A doubles the bytes"
        );

        // a tight budget: the giant keeps priority but is demoted to fit before anything is dropped
        let tight = select(&cands, &th, 150 << 30);
        assert!(tight.stored_bytes <= 150 << 30);
        let giant = tight.included.iter().find(|e| e.name == "giant").unwrap();
        assert_ne!(giant.tier, Tier::A, "demoted to fit");
        // nothing is stored beyond budget and exclusions say why
        assert!(tight.excluded.iter().all(|(_, why)| !why.is_empty()));
        let none = select(&cands, &th, 1 << 20);
        assert!(none.included.is_empty() && none.excluded.len() == 4);
    }

    #[test]
    fn licences_gate_everything() {
        let mut c = cand(
            "closed",
            1,
            ValueInputs {
                on_leaderboards: true,
                ..inputs(10_000_000, 9000)
            },
            None,
        );
        c.license_ok = false;
        let s = select(&[c], &Thresholds::default(), 1 << 40);
        assert!(s.included.is_empty());
        assert!(s.excluded[0].1.contains("license"));
    }

    #[test]
    fn weekly_diffs_and_committee_signatures() {
        let th = Thresholds::default();
        let week1 = select(
            &[
                cand("a", 10, inputs(60_000, 80), None),
                cand("b", 10, inputs(2_000, 3), None),
            ],
            &th,
            1 << 40,
        );
        let week2 = select(
            &[
                cand(
                    "a",
                    10,
                    inputs(60_000, 80),
                    week1.included.first().map(|e| e.tier),
                ),
                cand("c", 10, inputs(2_500, 4), None),
            ],
            &th,
            1 << 40,
        );
        let d = diff(&week1, &week2);
        assert!(d.iter().any(|c| c.name == "b" && c.to.is_none()), "{d:?}");
        assert!(d.iter().any(|c| c.name == "c" && c.from.is_none()));
        assert!(
            !d.iter().any(|c| c.name == "a"),
            "unchanged models are not reported"
        );

        let (k1, k2, outsider) = (
            Keypair::generate(),
            Keypair::generate(),
            Keypair::generate(),
        );
        let signed = SignedList::sign(
            CurationList {
                created_unix: 7,
                selection: week2,
            },
            &[&k1, &k2],
        )
        .unwrap();
        let committee = [k1.public(), k2.public()];
        assert!(signed.verify(&committee, 2).is_ok());
        assert!(
            signed.verify(&[k1.public(), outsider.public()], 2).is_err(),
            "only one trusted signer"
        );
        let mut tampered = signed.clone();
        tampered.list.selection.included[0].tier = Tier::A;
        assert!(tampered.verify(&committee, 1).is_err());
        assert!(signed.verify(&committee, 0).is_err());
    }
}
