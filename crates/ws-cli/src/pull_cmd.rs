//! `pull`: a model from the swarm, by its id or by the place it comes from.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use ws_core::origin::{Claim, OriginKind, Statements, place_id};
use ws_core::{Error, ObjectId, PublicKey, Result};
use ws_hub::import::{hashes, seed_of};
use ws_hub::parse_place;
use ws_store::places::Settings;
use ws_swarm::Swarm;

use crate::human;
use crate::source_cmd::{Found, ImportArgs, Selection, import, look, meter, my_key};

pub struct PullArgs {
    pub what: String,
    pub select: Selection,
    pub plan: bool,
    pub signers: Vec<PublicKey>,
    pub threshold: usize,
    pub manifest_only: bool,
    pub restore: bool,
}

fn err(m: impl std::fmt::Display) -> Error {
    Error::Store(m.to_string())
}

/// Packages said to be at a place, best supported first, with how many say so and whether they may be believed.
fn said_to_be(
    found: &Statements,
    kind: OriginKind,
    place: &str,
    version: Option<&str>,
    s: &Settings,
) -> Vec<(ObjectId, usize, bool, BTreeMap<String, String>)> {
    let c = s.confidence();
    let mut out: BTreeMap<ObjectId, (usize, bool, BTreeMap<String, String>)> = BTreeMap::new();
    for x in found.all() {
        let Claim::At(o) = &x.statement.claim else {
            continue;
        };
        if o.kind != kind
            || !o.place.eq_ignore_ascii_case(place)
            || version.is_some_and(|v| !o.version.starts_with(v))
        {
            continue;
        }
        let signers = x.signers().unwrap_or_default();
        let e = out.entry(x.statement.subject).or_default();
        if signers.len() > e.0 {
            e.0 = signers.len();
            e.2 = o.sha256.clone();
        }
        e.1 |= c.accepts(&signers);
    }
    let mut v: Vec<_> = out
        .into_iter()
        .map(|(r, (n, ok, sha))| (r, n, ok, sha))
        .collect();
    v.sort_by_key(|x| (!x.2, std::cmp::Reverse(x.1)));
    v
}

/// [`pull`] with the choices of an import, which apply if the place has to be read.
pub async fn pull_place(home: &Path, swarm: &Arc<Swarm>, a: ImportArgs) -> Result<()> {
    let p = PullArgs {
        what: a.place.clone(),
        select: a.select.clone(),
        plan: false,
        signers: vec![],
        threshold: 0,
        manifest_only: false,
        restore: true,
    };
    let name = a.name.clone();
    let root = pull_with(home, swarm, p, Some(a)).await?;
    if let (Some(name), Some(root)) = (name, root) {
        let revision = swarm.store.load_envelope(&root)?.manifest.revision;
        swarm
            .store
            .add_name(&root, ws_store::object_store::Alias { name, revision })?;
    }
    Ok(())
}

pub async fn pull(home: &Path, swarm: &Arc<Swarm>, a: PullArgs) -> Result<()> {
    pull_with(home, swarm, a, None).await.map(|_| ())
}

async fn pull_with(
    home: &Path,
    swarm: &Arc<Swarm>,
    a: PullArgs,
    import_as: Option<ImportArgs>,
) -> Result<Option<ObjectId>> {
    let store = &swarm.store;
    if let Ok(root) = ObjectId::from_hex(&a.what) {
        fetch(swarm, &root, &a).await?;
        return Ok(Some(root));
    }
    let key = my_key(home, store)?;
    let settings = Settings::load(store)?;
    let (kind, place, version) = parse_place(&a.what)?;
    // the place itself knows best what it has, while it answers
    let there: std::result::Result<Found, Error> =
        tokio::task::block_in_place(|| look(&a.what, &a.select));
    match there {
        Ok(found) => {
            let l = &found.listing;
            println!(
                "place       {}:{} at commit {}",
                l.kind.tag(),
                l.place,
                l.version
            );
            println!("files       {} ({})", l.files.len(), human(l.total_size()));
            let known = swarm
                .find_statements(&place_id(kind, &place, &l.version))
                .await;
            for (root, n, _, sha) in said_to_be(&known, kind, &place, Some(&l.version), &settings) {
                // only one that claims these very files; whether that is true is found out below
                let same = sha.len() == l.files.len()
                    && l.files.iter().all(|f| match (&f.sha256, sha.get(&f.path)) {
                        (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
                        (None, Some(_)) => true,
                        _ => false,
                    });
                if !same {
                    continue;
                }
                println!("in swarm    {root}, said by {n}");
                let before = store.load_envelope(&root).is_ok();
                if let Err(e) = fetch(swarm, &root, &a).await {
                    println!("note        {e}");
                    continue;
                }
                if a.manifest_only {
                    return Ok(Some(root));
                }
                let size = l.total_size();
                match tokio::task::block_in_place(|| {
                    seed_of(store, &root, l, &key, meter("checking", size))
                }) {
                    Ok(o) => {
                        println!(
                            "checked     {} files match the hashes the place publishes",
                            o.sha256.len()
                        );
                        let _ = swarm.publish_statements(&root).await;
                        return Ok(Some(root));
                    }
                    Err(e) => {
                        println!("REFUSED     {root} is not what {} has: {e}", l.place);
                        if !before {
                            let ids = store.load_envelope(&root)?.manifest.unique_chunk_ids();
                            store.remove_manifest(&root)?;
                            store.remove_unneeded(ids)?;
                        }
                    }
                }
            }
            println!("in swarm    nobody has it yet: bringing it in");
            if a.manifest_only {
                return Err(err(
                    "without the swarm there is no description to fetch alone; leave out --manifest-only",
                ));
            }
            let args = import_as
                .unwrap_or_else(|| ImportArgs::plain(a.what.clone(), a.select.clone(), None, true));
            let root = import(home, store, args).await?;
            let n = swarm.announce_model(&root).await?;
            if swarm.may_be_shared(&root) {
                swarm.publish_statements(&root).await?;
                println!(
                    "announced   {n} records; others find it as {}:{}",
                    kind.tag(),
                    place
                );
            }
            Ok(Some(root))
        }
        Err(e @ Error::NothingChosen(_)) => Err(e),
        Err(e) => {
            println!("note        the place itself does not answer for it: {e}");
            // a branch meant whatever was newest; that can no longer be asked
            let commit = version
                .as_deref()
                .filter(|v| v.len() >= 7 && v.bytes().all(|b| b.is_ascii_hexdigit()));
            let v = commit.filter(|v| v.len() == 40).unwrap_or("*");
            let known = swarm.find_statements(&place_id(kind, &place, v)).await;
            let all = said_to_be(&known, kind, &place, commit, &settings);
            let believed: Vec<_> = all.iter().filter(|x| x.2).collect();
            let Some((root, n, _, sha)) = believed.first().copied() else {
                for (r, n, _, _) in &all {
                    println!("said to be  {r} by {n}: too few to believe");
                }
                return Err(err(format!(
                    "{} cannot be had by its name: {}. If you know its id, pull that; `source trust` names somebody to believe",
                    a.what,
                    if all.is_empty() {
                        "nobody in the swarm says what it was"
                    } else {
                        "nobody trusted says what it was"
                    }
                )));
            };
            if believed.len() > 1 {
                println!(
                    "note        {} packages are said to be from there; taking the one most say",
                    believed.len()
                );
            }
            println!("in swarm    {root}, said by {n}");
            fetch(swarm, root, &a).await?;
            if !a.manifest_only {
                let size = store.load_envelope(root)?.manifest.total_size();
                let got =
                    tokio::task::block_in_place(|| hashes(store, root, meter("checking", size)))?;
                let same = sha
                    .iter()
                    .all(|(p, h)| got.get(p).is_some_and(|g| g.0.eq_ignore_ascii_case(h)));
                println!(
                    "checked     {}",
                    if same {
                        "the files have the hashes they are said to have had there"
                    } else {
                        "WARNING: the files do not have the hashes they are said to have had there"
                    }
                );
            }
            Ok(Some(*root))
        }
    }
}

/// What was removed here on purpose does not come back by itself.
pub fn refuse_removed(store: &ws_store::ObjectStore, root: &ObjectId, restore: bool) -> Result<()> {
    if let Some(t) = store.tombstone(root).filter(|_| !restore) {
        return Err(err(format!(
            "{}@{} was removed from this store; add --restore to fetch it again",
            t.name, t.revision
        )));
    }
    Ok(())
}

/// Fetches a package by its id, from the swarm and, where it lacks something, from the places it is credibly said to be at.
async fn fetch(swarm: &Arc<Swarm>, root: &ObjectId, a: &PullArgs) -> Result<()> {
    let store = &swarm.store;
    refuse_removed(store, root, a.restore)?;
    let signers = (a.threshold > 0).then_some((a.signers.as_slice(), a.threshold));
    let env = swarm.pull_manifest(root, signers).await?;
    let m = &env.manifest;
    println!(
        "manifest    {}@{} ({})",
        m.name,
        m.revision,
        human(m.total_size())
    );
    if a.plan {
        let n = swarm.pull_plan(root).await?;
        println!("plan        {n} chunk commitments accepted");
    }
    swarm.learn_about(root).await?;
    swarm.learn_names(root)?;
    if a.manifest_only {
        return Ok(());
    }
    store.pin(root)?;
    // the owner of this machine wants it: it is no longer held only for others
    let mut holds = ws_swarm::rescue::Holds::load(store)?;
    if holds.0.remove(root).is_some() {
        holds.save(store)?;
    }
    let started = Instant::now();
    let filled = swarm.fill(root, None).await?;
    let rep = &filled.report;
    let secs = started.elapsed().as_secs_f64().max(1e-9);
    println!(
        "downloaded  {} in {secs:.1}s ({:.0} MB/s)",
        human(rep.bytes_checked),
        rep.bytes_checked as f64 / 1e6 / secs
    );
    println!(
        "from        the network {}, the place it comes from {}",
        human(rep.bytes_checked.saturating_sub(filled.from_reserve)),
        human(filled.from_reserve)
    );
    if !rep.unavailable.is_empty() {
        let missing: BTreeSet<&ObjectId> = rep.unavailable.iter().collect();
        println!(
            "missing     {} chunks nobody has now; what came is kept, the same command goes on from there",
            missing.len()
        );
        return Err(Error::Unavailable(rep.unavailable[0]));
    }
    let n = swarm.announce_model(root).await?;
    println!("announced   {n} records (this node now seeds the model)");
    Ok(())
}
