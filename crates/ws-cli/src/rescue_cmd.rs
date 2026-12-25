//! `rescue`: holding models others may lose, for the swarm and for Pirate Face, within a disk budget.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use ws_core::{ObjectId, Result};
use ws_hub::pirateface::{PirateFace, Wanted};
use ws_store::ObjectStore;
use ws_swarm::Swarm;
use ws_swarm::curation::redistributable;
use ws_swarm::rescue::{Hold, Holds, RescueConfig, RescueReport, Standing, decide};

use crate::human;
use crate::source_cmd::{ImportArgs, Selection, TorrentArgs, import, look};

#[derive(clap::Args, Clone, Debug)]
pub struct RescueArgs {
    /// Disk space to give, e.g. 100GB. Only models held for others count, not your own.
    #[arg(long, value_parser = crate::parse_size)]
    pub budget: u64,
    /// Disk space that stays free whatever happens.
    #[arg(long, value_parser = crate::parse_size, default_value = "20GB")]
    pub keep_free: u64,
    /// Copies wanted of every model.
    #[arg(long, default_value_t = 3)]
    pub copies: usize,
    /// Use what the swarm does not need for files Pirate Face asks seeders to hold.
    #[arg(long)]
    pub pirateface: bool,
}

impl RescueArgs {
    pub fn config(&self) -> RescueConfig {
        RescueConfig {
            budget: self.budget,
            keep_free: self.keep_free,
            copies: self.copies.max(1),
            ..Default::default()
        }
    }
}

pub fn show_standing(all: &[Standing]) {
    println!(
        "{:<12} {:>6} {:>7} {:>6} {:>11}  {:<14} MODEL",
        "STATE", "COPIES", "FILLING", "PLACES", "SIZE", "ID"
    );
    for s in all {
        println!(
            "{:<12} {:>6} {:>7} {:>6} {:>11}  {:<14} {}{}",
            s.state.show(),
            s.copies,
            s.filling,
            if s.places_gone > 0 && s.places == 0 {
                "gone".to_string()
            } else {
                s.places.to_string()
            },
            human(s.bytes),
            &s.root.to_hex()[..12],
            s.name,
            if s.license.as_deref().is_some_and(redistributable) {
                ""
            } else {
                "  (licence does not let it be spread)"
            }
        );
    }
}

fn show_report(r: &RescueReport) {
    let states: Vec<String> = r.states.iter().map(|(s, n)| format!("{n} {s}")).collect();
    println!("looked at   {} models: {}", r.looked_at, states.join(", "));
    r.released
        .iter()
        .for_each(|n| println!("given up    {n} (others have enough copies)"));
    r.fetched
        .iter()
        .for_each(|(n, b)| println!("holding     {n}  {}", human(*b)));
    r.failed
        .iter()
        .for_each(|(n, e)| println!("failed      {n}: {e}"));
    println!("held        {} for others", human(r.held_bytes));
}

/// Hashes, as BitTorrent v2 makes them, of the files held of Pirate Face's torrents.
fn holding(store: &ObjectStore) -> Vec<String> {
    let mut out = Vec::new();
    for root in Holds::load(store).unwrap_or_default().0.into_keys() {
        let Ok(env) = store.load_envelope(&root) else {
            continue;
        };
        for (t, o) in crate::source_cmd::known_torrents(store, &root) {
            for f in &env.manifest.files {
                let there = o.renamed.get(&f.path).unwrap_or(&f.path);
                out.extend(t.file(there).and_then(|e| e.root.clone()));
            }
        }
    }
    out
}

/// What Pirate Face would have this machine hold with `budget` more bytes.
fn wanted(store: &ObjectStore, budget: u64) -> Result<Vec<Wanted>> {
    let have = holding(store);
    let mut plan = PirateFace::new().plan(budget, &have)?;
    for w in &mut plan {
        w.files.retain(|f| !have.contains(&f.file_root));
    }
    plan.retain(|w| !w.files.is_empty());
    Ok(plan)
}

fn show_wanted(w: &Wanted) {
    println!(
        "{:<56} {:>3} files {:>11}  {} seeders, {} downloading ({})",
        w.repo_id,
        w.files.len(),
        human(w.files.iter().map(|f| f.size_bytes).sum()),
        w.min_seeders,
        w.leechers,
        w.reason
    );
}

/// Fetches files Pirate Face asks for, as packages of these files alone, until the budget or the disk is used up. Returns what came.
pub async fn hold_for_pirateface(
    home: &Path,
    store: &ObjectStore,
    cfg: &RescueConfig,
    bt: &TorrentArgs,
) -> Result<Vec<(String, ObjectId)>> {
    let mut out = Vec::new();
    let used = Holds::load(store)?.bytes();
    let mut left = cfg.budget.saturating_sub(used);
    if left < 1 << 20 {
        return Ok(out);
    }
    for w in tokio::task::block_in_place(|| wanted(store, left))? {
        let size: u64 = w.files.iter().map(|f| f.size_bytes).sum();
        let free = ws_store::fsutil::free_space(store.root()).unwrap_or(0);
        // a downloaded file lies there twice for the moment in which it is taken into the store
        let largest = w.files.iter().map(|f| f.size_bytes).max().unwrap_or(0);
        if size > left || free < size + largest + cfg.keep_free {
            continue;
        }
        let place = format!("pf:{}", w.repo_id);
        // the card says what the licence is
        let mut include: Vec<String> = w.files.iter().map(|f| f.path.clone()).collect();
        include.push("README.md".into());
        let select = Selection {
            include,
            ..Default::default()
        };
        let found = tokio::task::block_in_place(|| look(&place, &select));
        let license = match &found {
            Ok(f) => f.listing.license.clone().or_else(|| card_license(f)),
            Err(e) => {
                println!("skipped     {place}: {e}");
                continue;
            }
        };
        if !license.as_deref().is_some_and(redistributable) {
            println!(
                "skipped     {place}: its licence ({}) is not known to let it be passed on",
                license.as_deref().unwrap_or("none given")
            );
            continue;
        }
        let mut a = ImportArgs::plain(
            place.clone(),
            select,
            Some(format!("{} (part)", w.repo_id)),
            true,
        );
        a.license = license;
        a.torrent = bt.clone();
        match import(home, store, a).await {
            Ok(root) => {
                let bytes = store.load_envelope(&root)?.manifest.unique_bytes();
                let mut holds = Holds::load(store)?;
                let entry = Hold {
                    since_unix: crate::now_unix(),
                    bytes,
                    whole: true,
                    from: "pirateface".into(),
                };
                holds.0.insert(root, entry);
                holds.save(store)?;
                left = left.saturating_sub(bytes);
                out.push((w.repo_id, root));
            }
            Err(e) => println!("failed      {place}: {e}"),
        }
    }
    Ok(out)
}

fn card_license(f: &crate::source_cmd::Found) -> Option<String> {
    let l = &f.listing;
    let card = l.files.iter().find(|f| f.path == "README.md")?;
    let url = ws_store::places::file_url(l.kind, &l.place, &l.version, &card.path)?;
    let (text, _) = ws_store::web::WebClient::new(None)
        .get_all(&url, 4 << 20)
        .ok()?;
    ws_hub::import::license_in_card(&String::from_utf8_lossy(&text))
}

/// One round for the command line, or only what it would do.
pub async fn once(
    home: &Path,
    store: &ObjectStore,
    swarm: Option<&Arc<Swarm>>,
    a: &RescueArgs,
    bt: &TorrentArgs,
    dry_run: bool,
) -> Result<()> {
    let cfg = a.config();
    if let Some(s) = swarm {
        let all = s.survey(&cfg).await;
        show_standing(&all);
        if dry_run {
            let free = ws_store::fsutil::free_space(store.root()).unwrap_or(0);
            let d = decide(&s.node.id().0, &all, &Holds::load(store)?, &cfg, free);
            let name = |r: &ObjectId| {
                all.iter()
                    .find(|s| s.root == *r)
                    .map_or(String::new(), |s| s.name.clone())
            };
            d.release
                .iter()
                .for_each(|r| println!("would give up  {}", name(r)));
            d.fetch
                .iter()
                .for_each(|(r, b)| println!("would hold     {}  {}", name(r), human(*b)));
        } else {
            show_report(&s.carry_out(&all, &cfg).await?);
        }
    }
    if a.pirateface {
        if dry_run {
            let left = cfg.budget.saturating_sub(Holds::load(store)?.bytes());
            println!("Pirate Face asks for:");
            let w = tokio::task::block_in_place(|| wanted(store, left))?;
            w.iter().for_each(show_wanted);
        } else {
            println!(
                "note        Pirate Face's torrents: peers and trackers see this machine's address"
            );
            for (name, root) in hold_for_pirateface(home, store, &cfg, bt).await? {
                println!("holding     {name} for Pirate Face  {root}");
            }
        }
    }
    Ok(())
}

/// Holders that ask a model's places whether they still have it.
const ASKING: usize = 3;

/// Asks the places of the models it falls to this node to ask about, and tells the network when one is gone or back.
async fn ask_places(home: &Path, swarm: &Arc<Swarm>) {
    let store = &swarm.store;
    let Ok(key) = crate::source_cmd::my_key(home, store) else {
        return;
    };
    for (root, env) in store.list_manifests().unwrap_or_default() {
        let look = ws_net::dht::LookupOptions { paths: 2 };
        let holders = swarm.dht.find_providers(&swarm.node, &root, &look).await;
        let rank = |id: &ws_net::NodeId| ObjectId::of(&[id.0.as_slice(), root.as_bytes()].concat());
        let mine = rank(&swarm.node.id());
        if holders.iter().filter(|h| rank(&h.node) < mine).count() >= ASKING {
            continue;
        }
        match tokio::task::block_in_place(|| crate::source_cmd::check(store, &root, &key)) {
            Ok(all) => {
                for (place, h) in all {
                    tracing::info!(model = env.manifest.name, place, state = ?h, "place asked");
                }
            }
            Err(e) => tracing::warn!("{}: {e}", env.manifest.name),
        }
        if swarm.may_be_shared(&root) {
            let _ = swarm.publish_statements(&root).await;
        }
    }
}

/// Rounds for a running node: hold for the swarm, then for Pirate Face, announce what came, and give all of it to BitTorrent peers if
/// that is on.
pub fn keep_going(
    home: std::path::PathBuf,
    swarm: Arc<Swarm>,
    rescue: Option<RescueArgs>,
    torrents: Option<TorrentArgs>,
    every: Duration,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let store = swarm.store.clone();
        let bt = match &torrents {
            Some(t) => match crate::source_cmd::start_torrents(&home, t).await {
                Ok(b) => Some((b, t.clone())),
                Err(e) => {
                    tracing::error!("BitTorrent does not start: {e}");
                    None
                }
            },
            None => None,
        };
        let mut seeding: Vec<(String, ws_hub::torrent::Seeding)> = Vec::new();
        let mut asked_places: Option<std::time::Instant> = None;
        loop {
            // once a day, and by a few holders for all: whether the places outside still have what they had
            if asked_places.is_none_or(|t| t.elapsed() > Duration::from_secs(86_400)) {
                asked_places = Some(std::time::Instant::now());
                ask_places(&home, &swarm).await;
            }
            if let Some(r) = &rescue {
                match swarm.rescue_once(&r.config()).await {
                    Ok(rep) => {
                        tracing::info!(states = ?rep.states, fetched = ?rep.fetched, released = ?rep.released, failed = ?rep.failed, held = rep.held_bytes, "rescue")
                    }
                    Err(e) => tracing::warn!("rescue: {e}"),
                }
                if let (true, Some((_, t))) = (r.pirateface, &bt) {
                    // connects to others only: the port belongs to the session that seeds
                    let fetching = TorrentArgs {
                        bt_listen: None,
                        ..t.clone()
                    };
                    match hold_for_pirateface(&home, &store, &r.config(), &fetching).await {
                        Ok(got) => {
                            for (name, root) in got {
                                tracing::info!(name, %root, "held for Pirate Face");
                                let _ = swarm.announce_model(&root).await;
                                let _ = swarm.publish_statements(&root).await;
                            }
                        }
                        Err(e) => tracing::warn!("Pirate Face: {e}"),
                    }
                }
            }
            if let Some((b, t)) = &bt {
                // what is gone from the store is given to nobody any more
                let here: BTreeSet<String> = store
                    .list_manifests()
                    .unwrap_or_default()
                    .into_iter()
                    .flat_map(|(r, _)| store.origins(&r).unwrap_or_default())
                    .filter_map(|k| k.origin.infohash)
                    .collect();
                let (keep, stop): (Vec<_>, Vec<_>) = seeding
                    .drain(..)
                    .partition(|(_, s)| here.contains(&s.infohash) && s.error().is_none());
                seeding = keep;
                for (_, s) in stop {
                    b.stop_seeding(s).await;
                }
                let have: Vec<String> = seeding.iter().map(|s| s.1.infohash.clone()).collect();
                match crate::source_cmd::seed_all(&store, b, &[], &t.bt_peers, &have).await {
                    Ok(new) => {
                        for (name, s) in &new {
                            tracing::info!(
                                name,
                                infohash = s.infohash,
                                bytes = s.bytes,
                                "given to BitTorrent peers"
                            );
                        }
                        seeding.extend(new);
                    }
                    Err(e) => tracing::warn!("BitTorrent: {e}"),
                }
            }
            tokio::time::sleep(every).await;
        }
    })
}
