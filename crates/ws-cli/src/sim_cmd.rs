//! `simulate`: what a redundancy choice does under churn, before anyone trusts it with a model.

use ws_core::{Error, Result};
use ws_swarm::sim::{SimConfig, fetch_seconds, simulate};

#[derive(clap::Args)]
pub struct SimArgs {
    /// Fragments needed and made, as K/N; repeatable. Default: the design's tiers 150/300, 150/225 and 100/120.
    #[arg(long = "code", value_parser = code)]
    codes: Vec<(usize, usize)>,
    #[arg(long, default_value_t = 20_000)]
    peers: usize,
    #[arg(long, default_value_t = 500)]
    objects: usize,
    #[arg(long, default_value_t = 30.0)]
    days: f64,
    /// Mean hours a peer stays online, and offline.
    #[arg(long, default_value_t = 10.0)]
    online_hours: f64,
    #[arg(long, default_value_t = 6.0)]
    offline_hours: f64,
    /// Mean days until a peer leaves for good.
    #[arg(long, default_value_t = 60.0)]
    lifetime_days: f64,
    /// Repair when fewer than K + MARGIN x (N - K) fragments are online.
    #[arg(long, default_value_t = 0.2)]
    repair_margin: f64,
    /// Upload each online peer gives to repair, per second.
    #[arg(long, default_value = "250KB", value_parser = crate::parse_size)]
    repair_upload: u64,
    /// Share of the online peers that drops out at once, halfway through (0: none).
    #[arg(long, default_value_t = 0.3)]
    storm: f64,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Also estimate the time to fetch a model of this size.
    #[arg(long, value_parser = crate::parse_size)]
    fetch: Option<u64>,
    /// For --fetch: upload per serving peer, and the reader's download, per second.
    #[arg(long, default_value = "1MB", value_parser = crate::parse_size)]
    peer_upload: u64,
    #[arg(long, default_value = "45MB", value_parser = crate::parse_size)]
    download: u64,
    #[arg(long)]
    json: bool,
}

fn code(s: &str) -> std::result::Result<(usize, usize), String> {
    s.split_once('/')
        .and_then(|(k, n)| Some((k.parse().ok()?, n.parse().ok()?)))
        .ok_or_else(|| "expected K/N, e.g. 150/300".into())
}

pub fn run(a: SimArgs) -> Result<()> {
    let codes = if a.codes.is_empty() {
        vec![(150, 300), (150, 225), (100, 120)]
    } else {
        a.codes.clone()
    };
    let mut rows = Vec::new();
    for (k, n) in codes {
        let c = SimConfig {
            peers: a.peers,
            objects: a.objects,
            k,
            n,
            days: a.days,
            online_hours: a.online_hours,
            offline_hours: a.offline_hours,
            lifetime_days: a.lifetime_days,
            repair_margin: a.repair_margin,
            repair_bps_per_peer: a.repair_upload as f64,
            storm_day: (a.storm > 0.0).then_some(a.days / 2.0),
            storm_share: a.storm,
            seed: a.seed,
            ..Default::default()
        };
        let r = simulate(&c).map_err(Error::Store)?;
        rows.push((c, r));
    }
    let fetch = a
        .fetch
        .map(|b| (b, a.peer_upload as f64, a.download as f64));
    if a.json {
        let v: Vec<_> = rows
            .iter()
            .map(|(c, r)| serde_json::json!({"config": c, "result": r}))
            .collect();
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(());
    }
    println!(
        "{} peers online {:.0}% of the time, {} objects of 64 MiB, {} days{}",
        a.peers,
        100.0 * a.online_hours / (a.online_hours + a.offline_hours),
        a.objects,
        a.days,
        if a.storm > 0.0 {
            format!(
                "; {:.0}% drop out at once on day {}",
                a.storm * 100.0,
                a.days / 2.0
            )
        } else {
            String::new()
        }
    );
    println!(
        "{:>9} {:>9} {:>11} {:>12} {:>6} {:>11} {:>9} {:>16}",
        "code",
        "overhead",
        "readable",
        "ever unread.",
        "lost",
        "worst spare",
        "repairs",
        "repair/peer/day"
    );
    for (c, r) in &rows {
        println!(
            "{:>9} {:>8.2}x {:>10.4}% {:>12} {:>6} {:>11} {:>9} {:>16}",
            format!("{}/{}", c.k, c.n),
            c.n as f64 / c.k as f64,
            100.0 * r.availability,
            r.objects_ever_unreadable,
            r.objects_lost,
            r.worst_spare,
            r.repairs,
            crate::human((r.repair_bps_per_peer * 86_400.0) as u64)
        );
        if let Some((bytes, up, down)) = fetch {
            let sources = (c.k as i64 + r.mean_spare as i64).max(1) as usize;
            println!(
                "          fetching {} from {sources} peers: about {:.0} s",
                crate::human(bytes),
                fetch_seconds(bytes as f64, sources, up, down)
            );
        }
    }
    println!("simulated, not measured; see the assumptions in crates/ws-swarm/src/sim.rs");
    Ok(())
}
