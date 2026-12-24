//! Swarm administration from the command line: invitations, curation lists, and the daemon's exchange of measurements.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use clap::Subcommand;
use ws_core::{Error, Keypair, PublicKey, Result};
use ws_swarm::Swarm;
use ws_swarm::curation::{
    Candidate, CurationList, SignedList, Thresholds, diff, redistributable, select,
};
use ws_swarm::trust::Credential;
use ws_telemetry::{Measurement, ProfileStore};

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn text(e: impl std::fmt::Display) -> Error {
    Error::Store(e.to_string())
}

fn key(path: &Path) -> Result<Keypair> {
    Keypair::from_secret_hex(&std::fs::read_to_string(path)?)
}

fn me(id: &ws_net::Identity) -> ws_net::NodeId {
    id.id
}

#[derive(Subcommand, Debug)]
pub enum InviteCmd {
    /// Print this node's id, which an inviter needs.
    Id,
    /// Invite a node. With --key the invitation comes from a root key; without it, from this node, which must itself have
    /// been invited (--credential). Invitations from nodes further from the root carry less standing.
    Create {
        /// The invited node's id (`weightswarm invite id` there).
        node: String,
        #[arg(long)]
        key: Option<PathBuf>,
        /// This node's own invitation, when inviting without a root key.
        #[arg(long)]
        credential: Option<PathBuf>,
        #[arg(long, default_value_t = 365)]
        days: u64,
        #[arg(long, short)]
        out: PathBuf,
    },
    /// Check an invitation against trusted root keys.
    Check {
        file: PathBuf,
        #[arg(long = "trust", required = true)]
        trust: Vec<String>,
    },
}

pub fn invite(home: &Path, cmd: InviteCmd) -> Result<()> {
    let identity = || crate::load_identity(home);
    match cmd {
        InviteCmd::Id => println!("{}", me(&identity()?)),
        InviteCmd::Create {
            node,
            key: root,
            credential,
            days,
            out,
        } => {
            let invitee = ws_net::NodeId::from_hex(&node).map_err(text)?;
            let ttl = days * 86_400;
            let c = match (root, credential) {
                (Some(k), None) => Credential::issue_root(&key(&k)?, invitee, now(), ttl),
                (None, Some(own)) => {
                    let holder = identity()?;
                    let me_id = me(&holder);
                    let own = Credential::from_bytes(&std::fs::read(own)?).map_err(text)?;
                    if own.invitee != me_id {
                        return Err(text("that credential was issued to a different node"));
                    }
                    Credential::delegate(&holder, &own, invitee, now(), ttl)
                }
                _ => {
                    return Err(text(
                        "give either --key (a root key) or --credential (this node's own invitation)",
                    ));
                }
            };
            std::fs::write(&out, c.to_bytes())?;
            println!(
                "invited {invitee}, {} step(s) from the root, until {} (unix); give {} to that node for `node --credential`",
                c.depth(),
                c.expires_unix,
                out.display()
            );
        }
        InviteCmd::Check { file, trust } => {
            let c = Credential::from_bytes(&std::fs::read(file)?).map_err(text)?;
            let roots: Vec<PublicKey> = trust
                .iter()
                .map(|k| PublicKey::from_hex(k))
                .collect::<Result<_>>()?;
            let depth = c
                .verify(&c.invitee, &roots, &Default::default(), now())
                .map_err(text)?;
            println!(
                "valid for {} ({depth} step(s) from a trusted root)",
                c.invitee
            );
        }
    }
    Ok(())
}

#[derive(Subcommand, Debug)]
pub enum CurateCmd {
    /// Score models and choose which to keep in the network and how redundantly, within a storage budget.
    Select {
        /// JSON array of candidates: name, manifest, size_bytes, license, and inputs (downloads_30d, derivatives,
        /// like_growth, on_leaderboards, quant_share).
        candidates: PathBuf,
        /// Bytes the network may store, redundancy included.
        #[arg(long, value_parser = crate::parse_size)]
        budget: u64,
        /// The current list: its tiers change only when a score has clearly moved, and changes are printed.
        #[arg(long)]
        previous: Option<PathBuf>,
        #[arg(long, short)]
        out: PathBuf,
    },
    /// Add a committee member's signature.
    Sign {
        list: PathBuf,
        #[arg(long)]
        key: PathBuf,
    },
    /// Check that enough committee members signed.
    Verify {
        list: PathBuf,
        #[arg(long = "trust", required = true)]
        trust: Vec<String>,
        #[arg(long, default_value_t = 1)]
        threshold: usize,
    },
}

#[derive(serde::Deserialize)]
struct Proposal {
    name: String,
    manifest: Option<ws_core::ObjectId>,
    size_bytes: u64,
    #[serde(default)]
    license: String,
    inputs: ws_swarm::curation::ValueInputs,
}

pub fn curate(cmd: CurateCmd) -> Result<()> {
    match cmd {
        CurateCmd::Select {
            candidates,
            budget,
            previous,
            out,
        } => {
            let proposals: Vec<Proposal> = serde_json::from_slice(&std::fs::read(candidates)?)?;
            let old: Option<SignedList> = match previous {
                Some(p) => Some(serde_json::from_slice(&std::fs::read(p)?)?),
                None => None,
            };
            let old = old.map(|l| l.list.selection).unwrap_or_default();
            let cands: Vec<Candidate> = proposals
                .into_iter()
                .map(|p| Candidate {
                    previous: old
                        .included
                        .iter()
                        .find(|e| e.name == p.name)
                        .map(|e| e.tier),
                    license_ok: redistributable(&p.license),
                    name: p.name,
                    manifest: p.manifest,
                    size_bytes: p.size_bytes,
                    inputs: p.inputs,
                })
                .collect();
            let sel = select(&cands, &Thresholds::default(), budget);
            for e in &sel.included {
                println!(
                    "{:?}  {:<40} score {:.2}, {} stored",
                    e.tier,
                    e.name,
                    e.score,
                    crate::human(e.stored_bytes)
                );
            }
            for (n, why) in &sel.excluded {
                println!("-  {n:<40} {why}");
            }
            for c in diff(&old, &sel) {
                println!("change {}: {:?} -> {:?}", c.name, c.from, c.to);
            }
            let list = SignedList::sign(
                CurationList {
                    created_unix: now(),
                    selection: sel,
                },
                &[],
            )?;
            std::fs::write(&out, serde_json::to_vec_pretty(&list)?)?;
            println!(
                "wrote {}; committee members add signatures with `curate sign`",
                out.display()
            );
        }
        CurateCmd::Sign { list, key: k } => {
            let mut l: SignedList = serde_json::from_slice(&std::fs::read(&list)?)?;
            let one = SignedList::sign(l.list.clone(), &[&key(&k)?])?;
            for s in one.signatures {
                if !l.signatures.iter().any(|x| x.key == s.key) {
                    l.signatures.push(s);
                }
            }
            std::fs::write(&list, serde_json::to_vec_pretty(&l)?)?;
            println!("{} signature(s)", l.signatures.len());
        }
        CurateCmd::Verify {
            list,
            trust,
            threshold,
        } => {
            let l: SignedList = serde_json::from_slice(&std::fs::read(&list)?)?;
            let keys: Vec<PublicKey> = trust
                .iter()
                .map(|k| PublicKey::from_hex(k))
                .collect::<Result<_>>()?;
            l.verify(&keys, threshold)?;
            println!("valid: {} models", l.list.selection.included.len());
        }
    }
    Ok(())
}

/// Sends this machine's own medians and stores what the population reports, once now and then every `every`. Only
/// speeds, latencies and the kind of hardware leave the machine, under the model's public name; see
/// `docs/OPERATOR_GUIDE.md`.
pub fn share_measurements(
    swarm: Arc<Swarm>,
    store: ws_store::ObjectStore,
    home: PathBuf,
    every: Duration,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let hw = match tokio::task::spawn_blocking(ws_infer::hardware::probe).await {
            Ok(h) => h,
            Err(_) => return,
        };
        loop {
            match exchange(&swarm, &store, &home, &hw).await {
                Ok((sent, learned)) => tracing::info!(sent, learned, "measurements exchanged"),
                Err(e) => tracing::warn!("measurements not exchanged: {e}"),
            }
            tokio::time::sleep(every).await;
        }
    })
}

/// Reports which experts of the stored mixtures were used here and stores what is typical for them.
async fn exchange_experts(swarm: &Swarm, store: &ws_store::ObjectStore, home: &Path) -> Result<()> {
    use ws_moe::controller::Learned;
    let dir = home.join("experts");
    for (root, env) in store.list_manifests()? {
        let m = &env.manifest;
        if !m
            .tensors
            .iter()
            .any(|t| t.name.contains("expert") || t.name.contains("_exps"))
        {
            continue;
        }
        // variants of a model route alike
        let model = m.base.as_ref().map_or(root, |b| b.manifest);
        let mine: Option<Learned> = std::fs::read(dir.join(format!("{root}.json")))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok());
        if let Some(l) = mine {
            let usage = l.usage.iter().map(|p| ws_telemetry::shares(p)).collect();
            swarm.submit_usage(&model, usage).await?;
        }
        if let Some((n, u)) = swarm.fetch_usage(&model).await? {
            let typical = Learned {
                experts: u.iter().map(Vec::len).max().unwrap_or(0),
                usage: u
                    .iter()
                    .map(|l| l.iter().map(|x| f64::from(*x) / 65535.0).collect())
                    .collect(),
            };
            std::fs::create_dir_all(&dir)?;
            std::fs::write(dir.join(typical_name(&root)), serde_json::to_vec(&typical)?)?;
            tracing::info!("typical expert use of {} from {n} users", m.name);
        }
    }
    Ok(())
}

/// The file beside a model's own expert statistics that holds what others report.
pub fn typical_name(root: &ws_core::ObjectId) -> String {
    format!("{root}.typical.json")
}

/// One exchange: (configurations reported, priors learned).
pub async fn exchange(
    swarm: &Swarm,
    store: &ws_store::ObjectStore,
    home: &Path,
    hw: &ws_infer::HardwareProfile,
) -> Result<(usize, usize)> {
    let local = ProfileStore::open(&crate::plan_cmd::profiles_path(home))?;
    let mut sent = 0;
    for k in local.keys().cloned().collect::<Vec<_>>() {
        let median = |m: &str| {
            Some(local.summary(&k, m))
                .filter(|s| s.n >= 3)
                .map(|s| s.p50)
        };
        let m = Measurement {
            decode_tps: median("decode_tps"),
            ttft_ms: median("ttft_ms"),
            ..Default::default()
        };
        if m.decode_tps.is_some() && swarm.submit_telemetry(&k, &m).await? > 0 {
            sent += 1;
        }
    }
    exchange_experts(swarm, store, home).await?;
    let mut learned = Vec::new();
    for k in crate::plan_cmd::profile_keys(store, hw)? {
        if let Some(p) = swarm.fetch_prior(&k, "decode_tps").await? {
            learned.push((k, p.median));
        }
    }
    // rebuilt each time, so a prior nobody reports any more disappears
    let path = crate::plan_cmd::priors_path(home);
    match std::fs::remove_file(&path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
        _ => {}
    }
    let mut out = ProfileStore::open(&path)?;
    let n = learned.len();
    for (k, v) in learned {
        out.record(
            k,
            Measurement {
                decode_tps: Some(v),
                ..Default::default()
            },
        )?;
    }
    Ok((sent, n))
}
