//! `source`: the places models come from and may be fetched from again.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use clap::Subcommand;
use ws_core::origin::{Claim, OriginKind, Signed, Statement};
use ws_core::{Error, Keypair, ObjectId, PublicKey, Result};
use ws_hub::import::{Options, fetch, fetch_torrent, hashes, seed_of};
use ws_hub::metainfo::{self, Metainfo};
use ws_hub::pirateface::PirateFace;
use ws_hub::torrent::{Seeding, TorrentSettings, Torrents};
use ws_hub::{Hub, Listing, parse_place};
use ws_store::places::Settings;
use ws_store::{ObjectStore, PackageReader};

use crate::human;

fn err(m: impl std::fmt::Display) -> Error {
    Error::Store(m.to_string())
}

#[derive(clap::Args, Clone, Debug, Default)]
pub struct Selection {
    /// Files to take: names, in which `*` stands for anything (default: the model without conversions, logs and duplicates of it).
    #[arg(long = "include")]
    pub include: Vec<String>,
    /// Take every file of the repository.
    #[arg(long)]
    pub all: bool,
    /// The terms (as Pirate Face names them) of a licence you have read and accept.
    #[arg(long)]
    pub accept_terms: Option<String>,
}

#[derive(clap::Args, Clone, Debug)]
pub struct TorrentArgs {
    /// Address other BitTorrent peers may connect to. Without it this machine only connects to others.
    #[arg(long)]
    pub bt_listen: Option<SocketAddr>,
    /// Look for peers in BitTorrent's public tables too, not only at the torrent's trackers.
    #[arg(long)]
    pub bt_dht: bool,
    /// A peer to connect to; repeatable.
    #[arg(long = "bt-peer")]
    pub bt_peers: Vec<SocketAddr>,
    /// Ask no tracker: only the peers given.
    #[arg(long)]
    pub bt_closed: bool,
    /// Upload to BitTorrent peers at most this fast, e.g. 2MB (per second).
    #[arg(long, value_parser = crate::parse_size)]
    pub bt_upload_limit: Option<u64>,
}

impl TorrentArgs {
    fn settings(&self) -> TorrentSettings {
        TorrentSettings {
            listen: self.bt_listen,
            upload: self
                .bt_upload_limit
                .map(|b| b.min(u64::from(u32::MAX)) as u32),
            download: None,
            dht: self.bt_dht,
            closed: self.bt_closed,
        }
    }
}

#[derive(Subcommand, Debug)]
pub enum SourceCmd {
    /// Show what a place has: commit, licence, files, and whether it is stored here already.
    Find {
        /// hf:org/name, ms:org/name (ModelScope) or pf:org/name (Pirate Face), each with @revision if wanted; or the page's address.
        place: String,
        #[command(flatten)]
        select: Selection,
    },
    /// Fetch a model from a place, checking every file against the hashes the place publishes.
    Import {
        place: String,
        #[command(flatten)]
        select: Selection,
        /// Name to store it under (default: the repository's).
        #[arg(long)]
        name: Option<String>,
        /// Licence, if the place does not say or says it wrongly.
        #[arg(long)]
        license: Option<String>,
        /// Do not keep the data: read it once to check it, and later from the place as needed.
        #[arg(long)]
        no_keep: bool,
        /// Do not ask the network for it first.
        #[arg(long)]
        direct: bool,
        /// From Pirate Face: do not join the torrent; read from the address the site gives instead.
        #[arg(long)]
        web_only: bool,
        /// Seconds without progress after which files no peer gives are read from the site's address.
        #[arg(long, default_value_t = 60)]
        patience: u64,
        #[command(flatten)]
        torrent: TorrentArgs,
    },
    /// Record that a stored model is also at a place, after comparing the files here with the hashes there. Downloads nothing.
    Add {
        reference: String,
        place: String,
        #[arg(long)]
        accept_terms: Option<String>,
    },
    /// Look for the places of a stored model: by its files' hashes at Pirate Face.
    Search { reference: String },
    /// Ask Pirate Face to take in a model from Hugging Face before it can disappear there.
    Request {
        /// org/name
        repo: String,
    },
    /// The places a stored model is known to be at.
    List {
        reference: String,
        #[arg(long)]
        json: bool,
    },
    /// Ask the known places whether they still have the model, unchanged (default: all models).
    Check { reference: Option<String> },
    /// Believe statements signed by this key (hex) about where models are.
    Trust {
        key: String,
        #[arg(long)]
        remove: bool,
    },
    /// Allow this server to be read from when others say a model is there. The known hubs always are.
    Allow {
        host: String,
        #[arg(long)]
        remove: bool,
    },
    /// Write the torrent file of a stored model: the same one everybody gets who packs these files by Pirate Face's standard.
    Torrent {
        reference: String,
        #[arg(long, short)]
        out: PathBuf,
        /// A tracker to name in it; repeatable.
        #[arg(long = "tracker")]
        trackers: Vec<String>,
    },
    /// Give stored models to BitTorrent peers until stopped (default: all that came from, or were found at, Pirate Face). Peers and
    /// trackers see this machine's address.
    Seed {
        references: Vec<String>,
        /// Seed this torrent file from the one model given.
        #[arg(long, requires = "references")]
        torrent_file: Option<PathBuf>,
        #[command(flatten)]
        torrent: TorrentArgs,
    },
    /// Models made from this one, the one it was made from, and how much data they share.
    Family { reference: String },
    /// Say that a stored model was made from another stored one.
    MadeFrom {
        reference: String,
        base: String,
        /// In a word: quantized, finetune, abliterated, merge, …
        #[arg(long)]
        how: String,
    },
}

/// This machine's key for signing statements, which it believes itself.
pub fn my_key(home: &Path, store: &ObjectStore) -> Result<Keypair> {
    let key = Keypair::from_secret_hex(&crate::load_identity(home)?.secret_hex())?;
    let mut s = Settings::load(store)?;
    if !s.trusted.contains(&key.public()) {
        s.trusted.push(key.public());
        s.save(store)?;
    }
    Ok(key)
}

/// Prints how far something is, at most twice a second and only to a terminal.
pub fn meter(what: &'static str, total: u64) -> impl FnMut(u64) {
    use std::io::{IsTerminal, Write};
    let (mut done, started, mut shown) =
        (0u64, std::time::Instant::now(), std::time::Instant::now());
    let on = std::io::stderr().is_terminal();
    move |n| {
        done += n;
        if on && (shown.elapsed() > Duration::from_millis(500) || done == total) {
            shown = std::time::Instant::now();
            let rate = done as f64 / started.elapsed().as_secs_f64().max(1e-3);
            let end = if done >= total { "\n" } else { "" };
            eprint!(
                "\r{what}  {} of {} ({}/s)   {end}",
                human(done),
                human(total),
                human(rate as u64)
            );
            let _ = std::io::stderr().flush();
        }
    }
}

/// What Hugging Face says about a repository Pirate Face mirrors: its hashes must agree. Also brings the licence and what the model
/// was made from, which Pirate Face does not give.
fn compare_with_hugging_face(l: &mut Listing) -> Result<(bool, String)> {
    let theirs = match Hub::hugging_face().listing(&l.place, Some(&l.version)) {
        Ok(t) => t,
        Err(e) => {
            let s = e.to_string();
            let note = if is_gone(&s) {
                "no longer at Hugging Face: checked against Pirate Face's hashes alone".into()
            } else {
                format!(
                    "Hugging Face could not be asked ({s}): checked against Pirate Face's hashes alone"
                )
            };
            return Ok((false, note));
        }
    };
    let mut n = 0;
    for f in &l.files {
        let Some(t) = theirs.files.iter().find(|t| t.path == f.path) else {
            return Err(err(format!(
                "Pirate Face lists {}, which Hugging Face does not have at that commit",
                f.path
            )));
        };
        if let (Some(a), Some(b)) = (&f.sha256, &t.sha256) {
            if !a.eq_ignore_ascii_case(b) {
                return Err(err(format!(
                    "Pirate Face and Hugging Face give different hashes for {}",
                    f.path
                )));
            }
            n += 1;
        }
    }
    // for small files Hugging Face gives another hash; it is compared once they are read
    for f in &mut l.files {
        f.git_sha1 = theirs
            .files
            .iter()
            .find(|t| t.path == f.path)
            .and_then(|t| t.git_sha1.clone());
    }
    l.license = theirs.license;
    l.made_from = theirs.made_from;
    Ok((
        true,
        format!("same commit at Hugging Face, {n} large files with the same SHA-256 there"),
    ))
}

fn is_gone(e: &str) -> bool {
    [
        "HTTP 404",
        "HTTP 401",
        "HTTP 403",
        "HTTP 410",
        "HTTP 451",
        "not listed",
        "has disabled access",
    ]
    .iter()
    .any(|s| e.contains(s))
}

pub struct Found {
    pub listing: Listing,
    pub torrent: Option<Metainfo>,
    pub notes: Vec<String>,
    /// From Pirate Face, and Hugging Face has the same commit with the same hashes.
    pub at_hugging_face: bool,
}

/// Asks a place what it has, and reduces that to what a package takes.
pub fn look(place: &str, select: &Selection) -> Result<Found> {
    let (kind, repo, rev) = parse_place(place)?;
    let mut notes = Vec::new();
    let mut torrent = None;
    let mut at_hugging_face = false;
    let mut listing = match kind {
        OriginKind::PirateFace => {
            let e = PirateFace::new()
                .accepting(select.accept_terms.clone())
                .torrent(&repo, rev.as_deref(), true)?;
            notes.push(format!("{} seeders, {} downloading", e.seeders, e.leechers));
            let l = e.listing();
            torrent = Some(e.torrent);
            l
        }
        OriginKind::HuggingFace | OriginKind::ModelScope => {
            ws_hub::listing(kind, &repo, rev.as_deref())?
        }
        _ => {
            return Err(err(
                "only hf:, ms: and pf: have listings; use import-url for files at an address",
            ));
        }
    };
    listing.select(&select.include, select.all)?;
    if kind == OriginKind::PirateFace {
        let (same, note) = compare_with_hugging_face(&mut listing)?;
        at_hugging_face = same;
        notes.push(note);
    }
    if listing.gated {
        notes.push("gated: needs an account that accepted its conditions (HF_TOKEN)".into());
    }
    Ok(Found {
        listing,
        torrent,
        notes,
        at_hugging_face,
    })
}

fn print_found(f: &Found) {
    let l = &f.listing;
    println!("place       {}:{}", l.kind.tag(), l.place);
    println!("commit      {}", l.version);
    println!(
        "license     {}",
        l.license.as_deref().unwrap_or("not given")
    );
    println!("files       {} ({})", l.files.len(), human(l.total_size()));
    for (b, how) in &l.made_from {
        println!("made from   {b} ({how})");
    }
    for n in &f.notes {
        println!("note        {n}");
    }
}

/// The stored package that a listing's files are, if this machine knows it.
pub fn already(store: &ObjectStore, l: &Listing) -> Result<Option<ObjectId>> {
    for (root, env) in store.list_manifests()? {
        for s in store.statements(&root).all() {
            if let Claim::At(o) = &s.statement.claim
                && o.kind == l.kind
                && o.place.eq_ignore_ascii_case(&l.place)
                && o.version == l.version
                && env.manifest.files.len() == l.files.len()
                && l.files.iter().all(|f| o.sha256.contains_key(&f.path))
            {
                return Ok(Some(root));
            }
        }
    }
    Ok(None)
}

pub struct ImportArgs {
    pub place: String,
    pub select: Selection,
    pub name: Option<String>,
    pub license: Option<String>,
    pub keep: bool,
    pub web_only: bool,
    pub patience: u64,
    pub torrent: TorrentArgs,
}

impl ImportArgs {
    pub fn plain(place: String, select: Selection, name: Option<String>, keep: bool) -> ImportArgs {
        ImportArgs {
            place,
            select,
            name,
            license: None,
            keep,
            web_only: false,
            patience: 60,
            torrent: TorrentArgs {
                bt_listen: None,
                bt_dht: false,
                bt_peers: vec![],
                bt_closed: false,
                bt_upload_limit: None,
            },
        }
    }
}

/// Gets a model from the network if this store has been on it and somebody there has it, and otherwise from its place, which then
/// brings it into the network. A name or licence of one's own, or not keeping it, is for the place itself.
pub async fn network_first(home: &Path, store: &ObjectStore, a: ImportArgs) -> Result<()> {
    let known = !ws_net::dht::load_routing_hints(&home.join("routing.bin")).is_empty();
    if !known || !a.keep || a.license.is_some() {
        import(home, store, a).await?;
        return Ok(());
    }
    let any = "0.0.0.0:0".parse().expect("valid");
    let swarm = crate::start_swarm(
        home,
        any,
        crate::trust_policy(&[], 0)?,
        false,
        None,
        None,
        false,
    )
    .await?;
    if swarm.join(&[]).await == 0 {
        println!("network     no known peer answers; reading from the place itself");
        swarm.shutdown().await;
        import(home, store, a).await?;
        return Ok(());
    }
    let done = crate::pull_cmd::pull_place(home, &swarm, a).await;
    swarm.shutdown().await;
    done
}

/// Disk space that has to stay free whatever is fetched.
pub const KEEP_FREE: u64 = 2 << 30;

pub async fn import(home: &Path, store: &ObjectStore, a: ImportArgs) -> Result<ObjectId> {
    let found = tokio::task::block_in_place(|| look(&a.place, &a.select))?;
    print_found(&found);
    let l = &found.listing;
    if let Some(root) = already(store, l)?
        && (!a.keep || ws_store::missing_locally(store, &root)? == 0)
    {
        println!("root        {root}");
        println!("this package is stored already; nothing was fetched");
        return Ok(root);
    }
    if a.keep
        && let Some(free) = ws_store::fsutil::free_space(store.root())
        && free < l.total_size() + KEEP_FREE
    {
        return Err(err(format!(
            "not fetched: it is {}, and {} are free here, of which {} must stay so. Use --no-keep to read it from the place as needed",
            human(l.total_size()),
            human(free),
            human(KEEP_FREE)
        )));
    }
    let key = my_key(home, store)?;
    let o = Options {
        name: a.name,
        license: a.license,
        keep: a.keep,
        now: crate::now_unix(),
    };
    let started = std::time::Instant::now();
    let got = match &found.torrent {
        Some(t) if !a.web_only && a.keep => {
            println!(
                "note        joining the torrent: its peers and trackers see this machine's address"
            );
            let bt = Torrents::start(&home.join("torrents"), &a.torrent.settings()).await?;
            let mut show = meter("fetching", l.total_size());
            let mut last = 0;
            let progress = |n: u64, _| {
                show(n.saturating_sub(last));
                last = n;
            };
            let patience = Duration::from_secs(a.patience);
            let r = fetch_torrent(
                store,
                l,
                t,
                &bt,
                a.torrent.bt_peers.clone(),
                patience,
                &o,
                &key,
                progress,
            )
            .await;
            bt.stop().await;
            let (got, from_peers) = r?;
            println!("from peers  {}", human(from_peers));
            println!("from web    {}", human(l.total_size() - from_peers));
            got
        }
        _ => tokio::task::block_in_place(|| {
            fetch(store, l, &o, &key, meter("fetching", l.total_size()))
        })?,
    };
    if found.at_hugging_face {
        // every file was compared with the hashes there as well
        let there = ws_core::origin::Origin {
            kind: OriginKind::HuggingFace,
            infohash: None,
            ..got.origin.clone()
        };
        let statement = Statement {
            subject: got.root,
            claim: Claim::At(there),
        };
        store.add_statements(&got.root, [Signed::new(statement, &key)?])?;
    }
    println!("root        {}", got.root);
    println!(
        "model       {}@{}",
        got.manifest.name, got.manifest.revision
    );
    if let Some(w) = got.manifest.weights_id()? {
        println!("weights     {w}");
    }
    println!("tensors     {}", got.manifest.tensors.len());
    println!(
        "checked     {} files match the hashes the place publishes{}",
        got.manifest.files.len() - got.unchecked.len(),
        if got.unchecked.is_empty() {
            String::new()
        } else {
            format!("; it gives none for {}", got.unchecked.join(", "))
        }
    );
    println!(
        "mode        {}",
        if a.keep {
            "kept here"
        } else {
            "only the description is kept; data is read from the place as needed"
        }
    );
    println!("time        {:.2}s", started.elapsed().as_secs_f64());
    if let Some((name, id, share)) = closest(store, &got.root)? {
        println!(
            "note        {:.0}% of its weights are those of {name}, which are stored once; if it was made from that, say so: source made-from {} {} --how ...",
            share * 100.0,
            &got.root.to_hex()[..12],
            &id.to_hex()[..12]
        );
    }
    Ok(got.root)
}

/// The stored package that shares most with `root`, if that is much and nobody has said how they are related.
fn closest(store: &ObjectStore, root: &ObjectId) -> Result<Option<(String, ObjectId, f64)>> {
    let me = store.load_envelope(root)?.manifest;
    let c = Settings::load(store)?.confidence();
    if me.base.is_some() || store.statements(root).made_from(&c).is_some() {
        return Ok(None);
    }
    let weights = me.weights_id()?;
    let mut best: Option<(String, ObjectId, f64)> = None;
    for (r, env) in store.list_manifests()? {
        let known = |b: Option<(ObjectId, String)>| b.is_some_and(|b| b.0 == *root);
        if r == *root
            || env.manifest.weights_id()? == weights
            || known(store.statements(&r).made_from(&c))
        {
            continue;
        }
        let share = ws_core::origin::shared_fraction(&me, &env.manifest);
        if share >= 0.2 && best.as_ref().is_none_or(|b| share > b.2) {
            best = Some((env.manifest.name.clone(), r, share));
        }
    }
    Ok(best)
}

/// The torrent a stored package can be given to, if one is known: from the file kept here, or from the site.
pub fn known_torrents(
    store: &ObjectStore,
    root: &ObjectId,
) -> Vec<(Metainfo, ws_core::origin::Origin)> {
    let mut out = Vec::new();
    let Ok(known) = store.origins(root) else {
        return out;
    };
    for k in known.into_iter().filter(|k| k.accepted) {
        let Some(h) = k.origin.infohash.clone() else {
            continue;
        };
        let kept = store.root().join("torrents").join(format!("{h}.torrent"));
        let t = std::fs::read(&kept)
            .ok()
            .and_then(|b| Metainfo::parse(&b).ok())
            .filter(|t| t.infohash == h)
            .or_else(|| {
                let t = PirateFace::new()
                    .torrent_file(&h)
                    .map_err(|e| tracing::warn!("torrent {h}: {e}"))
                    .ok()?;
                let _ = std::fs::create_dir_all(kept.parent().expect("has a parent"));
                let _ = std::fs::write(&kept, &t.raw);
                Some(t)
            });
        out.extend(t.map(|t| (t, k.origin)));
    }
    out
}

/// Starts giving everything stored that is in a known torrent (or only `only`) to its peers. What cannot be given is logged, not an
/// error.
pub async fn seed_all(
    store: &ObjectStore,
    bt: &Torrents,
    only: &[ObjectId],
    peers: &[SocketAddr],
    already: &[String],
) -> Result<Vec<(String, Seeding)>> {
    let mut out: Vec<(String, Seeding)> = Vec::new();
    for (root, env) in store.list_manifests()? {
        if !only.is_empty() && !only.contains(&root) {
            continue;
        }
        for (t, origin) in tokio::task::block_in_place(|| known_torrents(store, &root)) {
            if already.contains(&t.infohash) || out.iter().any(|(_, s)| s.infohash == t.infohash) {
                continue;
            }
            let reader = Arc::new(tokio::task::block_in_place(|| {
                PackageReader::open(store, &root)
            })?);
            // in the torrent under the place's names, here under ours
            let ours = move |there: &str| {
                let own = origin.renamed.iter().find(|(_, t)| *t == there);
                own.map_or_else(|| there.to_string(), |(o, _)| o.clone())
            };
            match bt.seed(&t, reader, &ours, peers.to_vec()).await {
                Ok(s) => out.push((env.manifest.name.clone(), s)),
                Err(e) => tracing::warn!("{} is not seeded: {e}", env.manifest.name),
            }
        }
    }
    Ok(out)
}

pub async fn start_torrents(home: &Path, a: &TorrentArgs) -> Result<Torrents> {
    Torrents::start(&home.join("torrents"), &a.settings()).await
}

fn show_known(k: &ws_core::origin::Known) -> String {
    let state = match (k.gone, k.accepted) {
        (true, _) => "gone",
        (_, true) => "accepted",
        _ => "not accepted yet",
    };
    format!(
        "{:<64} {state}, said by {}",
        k.origin.show(),
        k.signers.len()
    )
}

/// One place, asked again.
#[derive(Debug, PartialEq, Eq)]
pub enum Health {
    Same,
    /// Still there, and a newer commit is out.
    Newer(String),
    Gone,
    Changed(String),
    Unknown(String),
}

pub fn ask_again(o: &ws_core::origin::Origin) -> Health {
    let l = match ws_hub::listing(o.kind, &o.place, Some(&o.version)) {
        Ok(l) => l,
        Err(e) => {
            let e = e.to_string();
            // Pirate Face keeps one commit; another one there does not mean that the torrent died
            return if o.kind == OriginKind::PirateFace && e.contains("at commit") {
                Health::Changed(e)
            } else if is_gone(&e) {
                Health::Gone
            } else {
                Health::Unknown(e)
            };
        }
    };
    for (p, sha) in &o.sha256 {
        let there = o.renamed.get(p).unwrap_or(p);
        match l.files.iter().find(|f| f.path == *there) {
            None => return Health::Changed(format!("{there} is missing")),
            Some(f)
                if f.sha256
                    .as_ref()
                    .is_some_and(|s| !s.eq_ignore_ascii_case(sha)) =>
            {
                return Health::Changed(format!("{there} has another hash"));
            }
            _ => {}
        }
    }
    match ws_hub::listing(o.kind, &o.place, None) {
        Ok(n) if n.version != o.version => Health::Newer(n.version),
        _ => Health::Same,
    }
}

/// Asks all places of `root` again and records those that are gone. Returns the lines to show.
pub fn check(store: &ObjectStore, root: &ObjectId, key: &Keypair) -> Result<Vec<(String, Health)>> {
    let mut out = Vec::new();
    for k in store.origins(root)?.into_iter().filter(|k| k.accepted) {
        if matches!(k.origin.kind, OriginKind::Https | OriginKind::Torrent) {
            continue;
        }
        let h = ask_again(&k.origin);
        let o = &k.origin;
        let claim = Claim::Gone(o.kind, o.place.clone(), o.version.clone());
        if matches!(h, Health::Same | Health::Newer(_)) {
            store.retract(root, &claim, &key.public())?;
        }
        if h == Health::Gone {
            let statement = Statement {
                subject: *root,
                claim,
            };
            store.add_statements(root, [Signed::new(statement, key)?])?;
        }
        out.push((k.origin.show(), h));
    }
    Ok(out)
}

pub async fn run(home: &Path, store: &ObjectStore, cmd: SourceCmd) -> Result<()> {
    match cmd {
        SourceCmd::Find { place, select } => {
            let found = tokio::task::block_in_place(|| look(&place, &select))?;
            print_found(&found);
            for f in &found.listing.files {
                println!("  {:<56} {:>11}", f.path, f.size.map_or("?".into(), human));
            }
            match already(store, &found.listing)? {
                Some(r) => println!("stored      {r}"),
                None => println!("stored      no"),
            }
        }
        SourceCmd::Import {
            place,
            select,
            name,
            license,
            no_keep,
            direct,
            web_only,
            patience,
            torrent,
        } => {
            let a = ImportArgs {
                place,
                select,
                name,
                license,
                keep: !no_keep,
                web_only,
                patience,
                torrent,
            };
            if direct {
                import(home, store, a).await?;
            } else {
                network_first(home, store, a).await?;
            }
        }
        SourceCmd::Add {
            reference,
            place,
            accept_terms,
        } => {
            let root = store.resolve(&reference)?;
            let key = my_key(home, store)?;
            let size = store.load_envelope(&root)?.manifest.total_size();
            let select = Selection {
                all: true,
                accept_terms,
                ..Default::default()
            };
            let o = tokio::task::block_in_place(|| {
                let found = look(&place, &select)?;
                seed_of(store, &root, &found.listing, &key, meter("reading", size))
            })?;
            println!(
                "recorded    {} has these files ({} compared)",
                o.show(),
                o.sha256.len()
            );
        }
        SourceCmd::Search { reference } => {
            let root = store.resolve(&reference)?;
            let m = store.load_envelope(&root)?.manifest;
            let r = tokio::task::block_in_place(|| {
                let all = hashes(store, &root, meter("reading", m.total_size()))?;
                let large = m
                    .files
                    .iter()
                    .filter(|f| f.size >= 1 << 20)
                    .map(|f| all[&f.path].0.clone());
                PirateFace::new().by_sha256(&large.collect::<Vec<_>>())
            })?;
            let mut count = std::collections::BTreeMap::<String, usize>::new();
            r.into_iter()
                .for_each(|(_, repo)| *count.entry(repo).or_default() += 1);
            if count.is_empty() {
                println!("no listed model has these files");
            }
            for (repo, n) in count {
                println!(
                    "pf:{repo}  {n} of the large files; record it with: source add {reference} pf:{repo}"
                );
            }
        }
        SourceCmd::Request { repo } => {
            let answer = tokio::task::block_in_place(|| PirateFace::new().request_rescue(&repo))?;
            println!("Pirate Face answers: {answer}");
        }
        SourceCmd::List { reference, json } => {
            let root = store.resolve(&reference)?;
            let known = store.origins(&root)?;
            if json {
                let rows: Vec<_> = known
                    .iter()
                    .map(|k| serde_json::json!({"origin": k.origin, "accepted": k.accepted, "gone": k.gone, "signers": k.signers}))
                    .collect();
                return crate::print_json(&rows);
            }
            if known.is_empty() {
                println!(
                    "no place is known for {reference}; `source add` records one, `source search` looks for some"
                );
            }
            known.iter().for_each(|k| println!("{}", show_known(k)));
        }
        SourceCmd::Check { reference } => {
            let key = my_key(home, store)?;
            let roots: Vec<ObjectId> = match reference {
                Some(r) => vec![store.resolve(&r)?],
                None => store.list_manifests()?.into_iter().map(|m| m.0).collect(),
            };
            for root in roots {
                println!("{}", store.load_envelope(&root)?.manifest.name);
                for (place, h) in tokio::task::block_in_place(|| check(store, &root, &key))? {
                    let what = match h {
                        Health::Same => "there, unchanged".into(),
                        Health::Newer(v) => format!("there, unchanged; a newer commit is out: {v}"),
                        Health::Gone => "GONE".into(),
                        Health::Changed(w) => format!("CHANGED: {w}"),
                        Health::Unknown(w) => format!("could not be asked: {w}"),
                    };
                    println!("  {place:<62} {what}");
                }
            }
        }
        SourceCmd::Trust { key, remove } => {
            let k = PublicKey::from_hex(&key)?;
            let mut s = Settings::load(store)?;
            s.trusted.retain(|x| *x != k);
            if !remove {
                s.trusted.push(k);
            }
            s.save(store)?;
            println!("{} keys are believed", s.trusted.len());
        }
        SourceCmd::Allow { host, remove } => {
            let mut s = Settings::load(store)?;
            s.hosts.retain(|h| !h.eq_ignore_ascii_case(&host));
            if !remove {
                s.hosts.push(host.to_ascii_lowercase());
            }
            s.save(store)?;
            println!(
                "allowed     {}",
                if s.hosts.is_empty() {
                    "only the known hubs".into()
                } else {
                    s.hosts.join(", ")
                }
            );
        }
        SourceCmd::Torrent {
            reference,
            out,
            trackers,
        } => {
            let root = store.resolve(&reference)?;
            let r = PackageReader::open(store, &root)?;
            let m = r.manifest();
            let hub = store
                .origins(&root)?
                .into_iter()
                .find(|k| k.origin.version.len() == 40);
            let name = hub.map_or_else(
                || m.name.replace('/', "--"),
                |k| metainfo::pack_name(&k.origin.place, &k.origin.version),
            );
            let files: Vec<(String, u64)> =
                m.files.iter().map(|f| (f.path.clone(), f.size)).collect();
            let mut show = meter("hashing", m.total_size());
            let t = tokio::task::block_in_place(|| {
                metainfo::pack(&name, &files, &trackers, None, |p, f| {
                    let i = m
                        .files
                        .iter()
                        .position(|x| x.path == p)
                        .expect("a file of the package");
                    r.for_file(i, |d| {
                        show(d.len() as u64);
                        f(d)
                    })
                })
            })?;
            std::fs::write(&out, &t.raw)?;
            println!("info hash   {}", t.infohash);
            println!(
                "magnet      magnet:?xt=urn:btih:{}&dn={}",
                t.infohash, t.name
            );
            println!("wrote       {}", out.display());
        }
        SourceCmd::Seed {
            references,
            torrent_file,
            torrent,
        } => {
            let bt = start_torrents(home, &torrent).await?;
            let only = references
                .iter()
                .map(|r| store.resolve(r))
                .collect::<Result<Vec<_>>>()?;
            let seeding = match torrent_file {
                Some(f) => {
                    let t = Metainfo::parse(&std::fs::read(f)?)?;
                    let reader = Arc::new(PackageReader::open(store, &only[0])?);
                    let s = bt
                        .seed(&t, reader, &|p| p.to_string(), torrent.bt_peers.clone())
                        .await?;
                    vec![(references[0].clone(), s)]
                }
                None => seed_all(store, &bt, &only, &torrent.bt_peers, &[]).await?,
            };
            if seeding.is_empty() {
                return Err(err(
                    "nothing here is in a known torrent; `source add MODEL pf:org/name` finds out whether it is in one",
                ));
            }
            if let Some(a) = bt.address() {
                println!("listening   {a}");
            }
            for (name, s) in &seeding {
                println!("seeding     {name}  {}  {}", s.infohash, human(s.bytes));
            }
            println!("peers and trackers see this machine's address; stop with Ctrl-C");
            crate::run_cmd::shutdown_signal().await;
            for (name, s) in seeding {
                println!("uploaded    {name}  {}", human(s.uploaded()));
            }
            bt.stop().await;
        }
        SourceCmd::Family { reference } => family(store, &store.resolve(&reference)?)?,
        SourceCmd::MadeFrom {
            reference,
            base,
            how,
        } => {
            let (root, base) = (store.resolve(&reference)?, store.resolve(&base)?);
            let claim = Claim::MadeFrom { base, how };
            let s = Signed::new(
                Statement {
                    subject: root,
                    claim,
                },
                &my_key(home, store)?,
            )?;
            store.add_statements(&root, [s])?;
            family(store, &root)?;
        }
    }
    Ok(())
}

/// Lines of `show`: what the package was made from, and the places it is at.
pub fn show_where(store: &ObjectStore, root: &ObjectId) -> Result<()> {
    let c = Settings::load(store)?.confidence();
    if let Some((base, how)) = store.statements(root).made_from(&c) {
        let name = store
            .load_envelope(&base)
            .map_or_else(|_| base.to_string(), |e| e.manifest.name);
        println!("made from   {name} ({how})");
    }
    for k in store.origins(root)?.into_iter().filter(|k| k.accepted) {
        println!(
            "at          {}{}",
            k.origin.show(),
            if k.gone { "  gone" } else { "" }
        );
    }
    Ok(())
}

fn family(store: &ObjectStore, root: &ObjectId) -> Result<()> {
    let all = store.list_manifests()?;
    let c = Settings::load(store)?.confidence();
    let me = store.load_envelope(root)?.manifest;
    let name = |r: &ObjectId| {
        all.iter().find(|x| x.0 == *r).map_or_else(
            || format!("{r} (not stored)"),
            |x| x.1.manifest.name.clone(),
        )
    };
    println!("{}  {root}", me.name);
    if let Some((base, how)) = store.statements(root).made_from(&c) {
        println!("made from   {} ({how})", name(&base));
    } else if let Some(b) = &me.base {
        println!("made from   {} ({:?})", name(&b.manifest), b.relation);
    }
    let weights = me.weights_id()?;
    for (r, env) in &all {
        if r == root {
            continue;
        }
        let m = &env.manifest;
        let child = store.statements(r).made_from(&c).filter(|x| x.0 == *root);
        let declared = m.base.as_ref().is_some_and(|b| b.manifest == *root);
        let shared = ws_core::origin::shared_fraction(m, &me);
        let what = if weights.is_some() && m.weights_id()? == weights {
            "the same weights, packed or described differently".to_string()
        } else if let Some((_, how)) = child {
            format!("made from it ({how})")
        } else if declared {
            "made from it".to_string()
        } else if shared >= 0.2 {
            "not said to be related".to_string()
        } else {
            continue;
        };
        println!("  {:<48} {:>5.1}% shared  {what}", m.name, shared * 100.0);
    }
    Ok(())
}
