//! `weightswarm`: import, inspect, verify, stream and export models through
//! the content-addressed store.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use clap::{Parser, Subcommand};
use serde::Serialize;
use ws_core::builder::{ImportOptions, NullSink, import_path};
use ws_core::signing::{Envelope, Keypair, PublicKey};
use ws_core::{Error, ObjectId, Result};
use ws_provider::{Lane, ProviderConfig, ReadOptions, WeightProvider};
use ws_store::{LinkFile, LinkRecord, ObjectStore, StoreSink};

#[derive(Parser)]
#[command(name = "weightswarm", version, about = "Content-addressed model weight store and streaming provider")]
struct Cli {
    /// Store directory (default: $WEIGHTSWARM_HOME or the XDG data dir).
    #[arg(long, global = true, env = "WEIGHTSWARM_HOME")]
    home: Option<PathBuf>,
    /// Increase log verbosity (-v info, -vv debug).
    #[arg(short, long, global = true, action = clap::ArgAction::Count)]
    verbose: u8,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Index a model file or directory and register its manifest.
    Import {
        path: PathBuf,
        /// Model name (default: file or directory name).
        #[arg(long)]
        name: Option<String>,
        #[arg(long, default_value = "local")]
        revision: String,
        #[arg(long)]
        license: Option<String>,
        /// Provenance note, e.g. the upstream URL.
        #[arg(long)]
        source: Option<String>,
        /// Copy chunks into the store instead of serving them from the original files.
        #[arg(long)]
        copy: bool,
        /// Sign the manifest with this secret-key file.
        #[arg(long)]
        sign: Option<PathBuf>,
        /// Do not pin (copy mode pins by default, making the model non-evictable).
        #[arg(long)]
        no_pin: bool,
    },
    /// List stored manifests.
    List {
        #[arg(long)]
        json: bool,
    },
    /// Show one manifest.
    Show {
        reference: String,
        #[arg(long)]
        tensors: bool,
        #[arg(long)]
        json: bool,
    },
    /// Check signatures (with --trust) and that every chunk is obtainable and intact.
    Verify {
        reference: String,
        /// Trusted signer public key (hex); repeatable.
        #[arg(long = "trust")]
        trust: Vec<String>,
        /// Number of distinct trusted signatures required.
        #[arg(long, default_value_t = 1)]
        threshold: usize,
    },
    /// Reconstruct the model's files into a directory.
    Export { reference: String, dest: PathBuf },
    /// Read one tensor through the provider.
    Tensor {
        reference: String,
        name: String,
        /// Write the raw tensor bytes here.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Time cold and warm sequential reads of every tensor.
    Bench {
        reference: String,
        #[arg(long, default_value_t = 2)]
        passes: usize,
        /// RAM cache budget, e.g. 2GiB.
        #[arg(long, default_value = "1GiB", value_parser = parse_size)]
        ram: u64,
    },
    /// Generate an Ed25519 signing key.
    Keygen { out: PathBuf },
    /// Add a signature to a stored manifest.
    Sign { reference: String, #[arg(long)] key: PathBuf },
    /// Protect a manifest's objects from eviction.
    Pin { reference: String },
    /// Allow a manifest's objects to be evicted.
    Unpin { reference: String },
    /// Remove a manifest (run `gc` to reclaim its objects).
    Rm { reference: String },
    /// Remove orphaned objects; with --budget also evict unpinned objects.
    Gc {
        #[arg(long, value_parser = parse_size)]
        budget: Option<u64>,
    },
    /// Store summary.
    Status,
    /// Run a swarm node: serve what this store holds and help other peers.
    Node {
        /// UDP address to listen on.
        #[arg(long, default_value = "0.0.0.0:7447")]
        listen: std::net::SocketAddr,
        /// Seed peers as `<node-id>@<host:port>`; repeatable.
        #[arg(long = "seed")]
        seeds: Vec<String>,
        /// Discover and serve peers on the local network.
        #[arg(long)]
        lan: bool,
        /// Upload cap, e.g. 20MB (per second). Default: unlimited.
        #[arg(long, value_parser = parse_size)]
        upload_limit: Option<u64>,
        /// Trusted plan-signing key (hex public key); repeatable. Without
        /// any, plans from anyone are accepted (private swarms only).
        #[arg(long = "trust")]
        trust: Vec<String>,
    },
    /// Fetch a model by manifest root from the swarm into the local store.
    Pull {
        /// Manifest root id (hex).
        root: String,
        #[arg(long = "seed", required = true)]
        seeds: Vec<String>,
        /// Also fetch and accept the erasure plan so fragments can be used.
        #[arg(long)]
        plan: bool,
        #[arg(long = "trust")]
        trust: Vec<String>,
        /// Require this many signatures from --trust keys on the manifest.
        #[arg(long, default_value_t = 0)]
        threshold: usize,
        /// Skip downloading the weights; fetch only the manifest (and plan).
        #[arg(long)]
        manifest_only: bool,
    },
    /// Erasure-code a stored model and distribute fragments to peers.
    Publish {
        reference: String,
        #[arg(long = "seed", required = true)]
        seeds: Vec<String>,
        /// Reconstruction threshold k.
        #[arg(long, default_value_t = 4)]
        k: u16,
        /// Total fragments n (≥ k).
        #[arg(long, default_value_t = 8)]
        n: u16,
        /// Copies of each fragment.
        #[arg(long, default_value_t = 1)]
        replication: usize,
        /// Sign the plan with this key file.
        #[arg(long)]
        sign: Option<PathBuf>,
    },
}

fn parse_size(s: &str) -> std::result::Result<u64, String> {
    let t = s.trim().to_ascii_lowercase();
    let t = t.trim_end_matches('b').trim_end_matches('i');
    let (num, mult) = match t.chars().last() {
        Some('k') => (&t[..t.len() - 1], 1u64 << 10),
        Some('m') => (&t[..t.len() - 1], 1 << 20),
        Some('g') => (&t[..t.len() - 1], 1 << 30),
        Some('t') => (&t[..t.len() - 1], 1 << 40),
        _ => (t, 1),
    };
    let n: f64 = num.trim().parse().map_err(|_| format!("invalid size '{s}'"))?;
    if n < 0.0 || !n.is_finite() {
        return Err(format!("invalid size '{s}'"));
    }
    Ok((n * mult as f64) as u64)
}

fn human(bytes: u64) -> String {
    const U: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = bytes as f64;
    let mut i = 0;
    while v >= 1024.0 && i < U.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 { format!("{bytes} B") } else { format!("{v:.2} {}", U[i]) }
}

fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn load_key(path: &Path) -> Result<Keypair> {
    Keypair::from_secret_hex(&std::fs::read_to_string(path)?)
}

fn print_json<T: Serialize>(v: &T) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(v)?);
    Ok(())
}

fn write_secret(path: &Path, contents: &str) -> Result<()> {
    use std::io::Write;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
    let mut f = opts.open(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            Error::Store(format!("{} already exists; refusing to overwrite a key", path.display()))
        } else {
            e.into()
        }
    })?;
    f.write_all(contents.as_bytes())?;
    f.write_all(b"\n")?;
    Ok(())
}

#[derive(Serialize)]
struct ListRow {
    root: String,
    name: String,
    revision: String,
    bytes: u64,
    files: usize,
    tensors: usize,
    signatures: usize,
    pinned: bool,
    missing_chunks: usize,
}

fn parse_contact(s: &str) -> Result<ws_net::Contact> {
    let (id, addr) = s.split_once('@').ok_or_else(|| Error::Store(format!("seed '{s}' must look like <node-id>@<host:port>")))?;
    let raw = hex::decode(id).map_err(|e| Error::Store(format!("bad node id in '{s}': {e}")))?;
    let id: [u8; 32] = raw.try_into().map_err(|_| Error::Store(format!("node id in '{s}' must be 32 bytes")))?;
    let addr = std::net::ToSocketAddrs::to_socket_addrs(addr)
        .map_err(|e| Error::Store(format!("bad address in '{s}': {e}")))?
        .next()
        .ok_or_else(|| Error::Store(format!("'{s}' does not resolve")))?;
    Ok(ws_net::Contact { id: ws_net::NodeId(id), addr })
}

fn load_identity(home: &Path) -> Result<ws_net::Identity> {
    let path = home.join("node.key");
    match std::fs::read_to_string(&path) {
        Ok(s) => ws_net::Identity::from_secret_hex(&s).map_err(|e| Error::Store(e.to_string())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let id = ws_net::Identity::generate().map_err(|e| Error::Store(e.to_string()))?;
            write_secret(&path, &id.secret_hex())?;
            Ok(id)
        }
        Err(e) => Err(e.into()),
    }
}

fn trust_policy(keys: &[String], threshold: usize) -> Result<ws_swarm::TrustPolicy> {
    if keys.is_empty() {
        return Ok(ws_swarm::TrustPolicy::Anyone);
    }
    let keys: Vec<PublicKey> = keys.iter().map(|k| PublicKey::from_hex(k)).collect::<Result<_>>()?;
    Ok(ws_swarm::TrustPolicy::Keys { keys, threshold: threshold.max(1) })
}

async fn start_swarm(home: &Path, listen: std::net::SocketAddr, trust: ws_swarm::TrustPolicy, lan: bool, upload: Option<u64>) -> Result<std::sync::Arc<ws_swarm::Swarm>> {
    let identity = load_identity(home)?;
    let mut cfg = ws_swarm::SwarmConfig::new(home.to_path_buf(), trust);
    cfg.listen = listen;
    if let Some(u) = upload {
        cfg.upload_bps = u;
    }
    if lan {
        cfg.lan = Some(ws_swarm::lan::LanConfig::standard());
    }
    ws_swarm::Swarm::start(identity, cfg).await
}

async fn run(cli: Cli) -> Result<()> {
    let home = cli.home.clone().unwrap_or_else(ws_store::fsutil::default_home);
    let store = ObjectStore::open(&home)?;

    match cli.cmd {
        Cmd::Import { path, name, revision, license, source, copy, sign, no_pin } => {
            let path = path.canonicalize()?;
            let name = name.unwrap_or_else(|| {
                path.file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string()
            });
            let opts = ImportOptions { name, revision, license, source, created_unix: now_unix(), base: None };
            let before = store.stats()?;
            let started = Instant::now();
            let result = if copy {
                import_path(&path, &opts, &mut StoreSink(&store))?
            } else {
                import_path(&path, &opts, &mut NullSink)?
            };
            let mut env = Envelope::unsigned(result.manifest);
            if let Some(k) = sign {
                env.sign(&load_key(&k)?)?;
            }
            let root = store.save_envelope(&env)?;
            if copy {
                if !no_pin {
                    store.pin(&root)?;
                }
            } else {
                let base = if path.is_dir() { path.clone() } else { path.parent().map(Path::to_path_buf).unwrap_or_default() };
                store.save_link(&LinkRecord {
                    manifest: root,
                    base,
                    files: result.files.iter().map(|f| LinkFile { path: f.rel.clone(), size: f.size, mtime_ns: f.mtime_ns }).collect(),
                })?;
            }
            let m = &env.manifest;
            let unique = m.unique_chunk_ids().len();
            let total_chunks = m.chunk_ids().count();
            let after = store.stats()?;
            println!("root        {root}");
            println!("model       {}@{}", m.name, m.revision);
            println!("files       {} ({})", m.files.len(), human(m.total_size()));
            println!("tensors     {}", m.tensors.len());
            println!("chunks      {total_chunks} ({unique} unique, {} deduplicated)", total_chunks - unique);
            if let Some(f) = &m.architecture.family {
                println!("family      {f}");
            }
            println!(
                "mode        {}",
                if copy { format!("copied ({} new)", human(after.bytes - before.bytes)) } else { "linked (zero-copy, served from original files)".into() }
            );
            println!("signatures  {}", env.signatures.len());
            println!("time        {:.2}s", started.elapsed().as_secs_f64());
        }

        Cmd::List { json } => {
            let mut rows = Vec::new();
            for (root, env) in store.list_manifests()? {
                let m = &env.manifest;
                rows.push(ListRow {
                    root: root.to_hex(),
                    name: m.name.clone(),
                    revision: m.revision.clone(),
                    bytes: m.total_size(),
                    files: m.files.len(),
                    tensors: m.tensors.len(),
                    signatures: env.valid_signers()?.len(),
                    pinned: store.is_pinned(&root),
                    missing_chunks: ws_store::missing_locally(&store, &root)?,
                });
            }
            if json {
                print_json(&rows)?;
            } else if rows.is_empty() {
                println!("no models stored in {}", home.display());
            } else {
                println!("{:<14} {:<32} {:>11} {:>8} {:>4} {:>6} {:>8}", "ROOT", "MODEL", "SIZE", "TENSORS", "SIG", "PINNED", "MISSING");
                for r in rows {
                    println!(
                        "{:<14} {:<32} {:>11} {:>8} {:>4} {:>6} {:>8}",
                        &r.root[..12],
                        format!("{}@{}", r.name, r.revision),
                        human(r.bytes),
                        r.tensors,
                        r.signatures,
                        if r.pinned { "yes" } else { "no" },
                        r.missing_chunks
                    );
                }
            }
        }

        Cmd::Show { reference, tensors, json } => {
            let root = store.resolve(&reference)?;
            let env = store.load_envelope(&root)?;
            if json {
                return print_json(&env);
            }
            let m = &env.manifest;
            println!("root        {root}");
            println!("model       {}@{}", m.name, m.revision);
            println!("license     {}", m.license.as_deref().unwrap_or("-"));
            println!("family      {}", m.architecture.family.as_deref().unwrap_or("-"));
            println!("created     {}", m.provenance.created_unix);
            println!("tool        {}", m.provenance.tool);
            if let Some(s) = &m.provenance.source {
                println!("source      {s}");
            }
            println!("pinned      {}", store.is_pinned(&root));
            for k in env.valid_signers()? {
                println!("signed by   {}", k.to_hex());
            }
            println!("files:");
            for f in &m.files {
                println!("  {:<48} {:>11}  {:?}  {} chunks", f.path, human(f.size), f.kind, f.chunks.len());
            }
            if tensors {
                println!("tensors:");
                for t in &m.tensors {
                    println!(
                        "  {:<56} {:<10} {:<24} {:>11}{}",
                        t.name,
                        t.dtype,
                        format!("{:?}", t.shape),
                        human(t.len),
                        t.quant.as_ref().map(|q| format!("  [{q}]")).unwrap_or_default()
                    );
                }
            } else {
                println!("tensors     {} (use --tensors to list)", m.tensors.len());
            }
        }

        Cmd::Verify { reference, trust, threshold } => {
            let root = store.resolve(&reference)?;
            let env = store.load_envelope(&root)?;
            if !trust.is_empty() {
                let keys: Vec<PublicKey> = trust.iter().map(|k| PublicKey::from_hex(k)).collect::<Result<_>>()?;
                let good = env.verify_trusted(&keys, threshold)?;
                println!("signatures  ok ({} trusted)", good.len());
            } else {
                println!("signatures  not checked (no --trust given)");
            }
            let provider = WeightProvider::open_local(&store, &root, ProviderConfig::default())?;
            let rep = provider.verify(Lane::Background).await?;
            println!("chunks      {} checked, {}", rep.chunks_checked, human(rep.bytes_checked));
            if rep.corrupt_replaced > 0 {
                println!("corrupt     {} bad copies were discarded and replaced from another source", rep.corrupt_replaced);
            }
            if !rep.unavailable.is_empty() {
                for id in rep.unavailable.iter().take(10) {
                    println!("missing     {id}");
                }
                return Err(Error::Unavailable(rep.unavailable[0]));
            }
            println!("result      ok");
        }

        Cmd::Export { reference, dest } => {
            let root = store.resolve(&reference)?;
            let provider = WeightProvider::open_local(&store, &root, ProviderConfig::default())?;
            let started = Instant::now();
            let rep = provider.export(&dest, ReadOptions::lane(Lane::Background)).await?;
            let secs = started.elapsed().as_secs_f64().max(1e-9);
            println!("exported {} file(s), {} to {} ({:.0} MB/s)", rep.files, human(rep.bytes), dest.display(), rep.bytes as f64 / 1e6 / secs);
        }

        Cmd::Tensor { reference, name, out } => {
            let root = store.resolve(&reference)?;
            let provider = WeightProvider::open_local(&store, &root, ProviderConfig::default())?;
            let before = provider.residency(&name)?;
            let started = Instant::now();
            let view = provider.read_tensor(&name, ReadOptions::default()).await?;
            let took = started.elapsed();
            let data = view.data.to_bytes();
            println!("tensor      {name}  {} {:?}", view.info.dtype, view.info.shape);
            println!("bytes       {} ({} segment(s))", data.len(), view.data.parts().len());
            println!("blake3      {}", ObjectId::of(&data));
            println!("residency   {:?} -> read in {:.1} ms", before.state, took.as_secs_f64() * 1e3);
            if let Some(out) = out {
                std::fs::write(&out, &data)?;
                println!("written     {}", out.display());
            }
        }

        Cmd::Bench { reference, passes, ram } => {
            let root = store.resolve(&reference)?;
            let provider = WeightProvider::open_local(&store, &root, ProviderConfig { ram_budget: ram, ..Default::default() })?;
            let names: Vec<String> = provider.manifest().tensors.iter().map(|t| t.name.clone()).collect();
            let total: u64 = provider.manifest().tensors.iter().map(|t| t.len).sum();
            println!("{} tensors, {} total, RAM budget {}", names.len(), human(total), human(ram));
            for pass in 1..=passes.max(1) {
                let started = Instant::now();
                for n in &names {
                    provider.read_tensor(n, ReadOptions::default()).await?;
                }
                let secs = started.elapsed().as_secs_f64().max(1e-9);
                let s = provider.stats();
                println!(
                    "pass {pass}: {:>8.2}s  {:>9.0} MB/s   fetched {} chunks, ram hits {}, coalesced {}",
                    secs,
                    total as f64 / 1e6 / secs,
                    s.fetched_chunks,
                    s.ram_hits,
                    s.coalesced
                );
            }
            print_json(&provider.stats().per_source)?;
        }

        Cmd::Keygen { out } => {
            let k = Keypair::generate();
            write_secret(&out, &k.secret_hex())?;
            println!("secret key written to {} (keep it private)", out.display());
            println!("public key  {}", k.public().to_hex());
        }

        Cmd::Sign { reference, key } => {
            let root = store.resolve(&reference)?;
            let mut env = store.load_envelope(&root)?;
            let k = load_key(&key)?;
            env.sign(&k)?;
            store.save_envelope(&env)?;
            println!("signed {root} as {}", k.public().to_hex());
        }

        Cmd::Pin { reference } => {
            let root = store.resolve(&reference)?;
            store.pin(&root)?;
            println!("pinned {root}");
        }
        Cmd::Unpin { reference } => {
            let root = store.resolve(&reference)?;
            store.unpin(&root)?;
            println!("unpinned {root}");
        }
        Cmd::Rm { reference } => {
            let root = store.resolve(&reference)?;
            store.remove_manifest(&root)?;
            println!("removed manifest {root}; run `weightswarm gc` to reclaim unreferenced objects");
        }

        Cmd::Gc { budget } => {
            let r = store.gc(budget)?;
            println!("orphans removed  {} ({})", r.orphans_removed, human(r.orphan_bytes));
            println!("evicted          {} ({})", r.evicted, human(r.evicted_bytes));
            println!("remaining        {}", human(r.remaining_bytes));
        }

        Cmd::Node { listen, seeds, lan, upload_limit, trust } => {
            let seeds: Vec<_> = seeds.iter().map(|s| parse_contact(s)).collect::<Result<_>>()?;
            let swarm = start_swarm(&home, listen, trust_policy(&trust, 1)?, lan, upload_limit).await?;
            let me = swarm.contact();
            println!("listening {}@{}", me.id, me.addr);
            let known = swarm.join(&seeds).await;
            let announced = swarm.announce_all().await?;
            println!("joined: {known} peers known, {announced} announcements");
            let _maintenance = swarm.start_maintenance();
            tokio::signal::ctrl_c().await.map_err(Error::Io)?;
            println!("shutting down");
            swarm.shutdown().await;
        }

        Cmd::Pull { root, seeds, plan, trust, threshold, manifest_only } => {
            let root = ObjectId::from_hex(&root)?;
            let seeds: Vec<_> = seeds.iter().map(|s| parse_contact(s)).collect::<Result<_>>()?;
            let swarm = start_swarm(&home, "0.0.0.0:0".parse().expect("valid"), trust_policy(&[], 0)?, false, None).await?;
            swarm.join(&seeds).await;
            let keys: Vec<PublicKey> = trust.iter().map(|k| PublicKey::from_hex(k)).collect::<Result<_>>()?;
            let signers = (threshold > 0).then_some((keys.as_slice(), threshold));
            let env = swarm.pull_manifest(&root, signers).await?;
            println!("manifest    {}@{} ({})", env.manifest.name, env.manifest.revision, human(env.manifest.total_size()));
            if plan {
                let n = swarm.pull_plan(&root).await?;
                println!("plan        {n} chunk commitments accepted");
            }
            if !manifest_only {
                let provider = WeightProvider::new(env.manifest.clone(), swarm.all_sources()?, Some(swarm.store.clone()), ProviderConfig::default())?;
                let started = Instant::now();
                let rep = provider.verify(Lane::Background).await?;
                let secs = started.elapsed().as_secs_f64().max(1e-9);
                println!("downloaded  {} in {:.1}s ({:.0} MB/s)", human(rep.bytes_checked), secs, rep.bytes_checked as f64 / 1e6 / secs);
                if !rep.unavailable.is_empty() {
                    return Err(Error::Unavailable(rep.unavailable[0]));
                }
                // let write-through finish, then serve what we now hold
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                let n = swarm.announce_model(&root).await?;
                println!("announced   {n} records (this node now seeds the model)");
            }
            swarm.shutdown().await;
        }

        Cmd::Publish { reference, seeds, k, n, replication, sign } => {
            let root = store.resolve(&reference)?;
            let env = store.load_envelope(&root)?;
            let seeds: Vec<_> = seeds.iter().map(|s| parse_contact(s)).collect::<Result<_>>()?;
            let swarm = start_swarm(&home, "0.0.0.0:0".parse().expect("valid"), trust_policy(&[], 0)?, false, None).await?;
            swarm.join(&seeds).await;
            let params = ws_erasure::Params::new(k, n).map_err(|e| Error::Store(e.to_string()))?;
            let key = sign.as_deref().map(load_key).transpose()?;
            let started = Instant::now();
            let plan = swarm.diffuse(&env.manifest, params, replication, key.as_ref()).await?;
            println!("plan        {} ({} chunks, k={k} n={n}, overhead {:.2}x)", plan.plan.digest()?, plan.plan.entries.len(), params.overhead());
            println!("signers     {}", plan.valid_signers()?.len());
            println!("time        {:.1}s", started.elapsed().as_secs_f64());
            tokio::time::sleep(std::time::Duration::from_secs(1)).await; // let holders announce
            swarm.shutdown().await;
        }

        Cmd::Status => {
            let s = store.stats()?;
            println!("home      {}", home.display());
            println!("objects   {} ({})", s.objects, human(s.bytes));
            println!("models    {}", store.list_manifests()?.len());
        }
    }
    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    let level = match cli.verbose {
        0 => "warn",
        1 => "info",
        _ => "debug",
    };
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| level.into()))
        .with_writer(std::io::stderr)
        .init();
    match run(cli).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_parse() {
        assert_eq!(parse_size("1024").unwrap(), 1024);
        assert_eq!(parse_size("1KiB").unwrap(), 1024);
        assert_eq!(parse_size("2g").unwrap(), 2 << 30);
        assert_eq!(parse_size("1.5MB").unwrap(), 1_572_864);
        assert!(parse_size("abc").is_err());
        assert!(parse_size("-1g").is_err());
    }

    #[test]
    fn human_formats() {
        assert_eq!(human(10), "10 B");
        assert_eq!(human(1536), "1.50 KiB");
        assert_eq!(human(3 << 30), "3.00 GiB");
    }
}
