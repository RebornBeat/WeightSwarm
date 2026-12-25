//! Runs a prompt through a published checkpoint that is far too large to download, fetching by byte range only the layers and
//! the experts the prompt needs. Everything after the download is the ordinary path: import, provider, loader, engine.
//!
//! ```text
//! from_hub REPO --prompt TEXT [--next N] [--dir DIR] [--keep GB]
//! ```
//!
//! For every token of the prompt it prints how probable the model found it and the model's five favourites for the next one.
//! With real weights and ordinary text that shows at once whether an architecture is understood; it is no substitute for
//! comparing logits with a reference. Needs `curl`. Works for mixture-of-experts checkpoints in Hugging Face's layout.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ws_core::builder::{ImportOptions, NullSink, import_path};
use ws_provider::{ProviderConfig, ReadOptions, WeightProvider};
use ws_runtime::loader::{Scheme, load_expert, load_layer, load_loop_gates};
use ws_runtime::model::{Expert, ExpertSource, Layer, LayerSource, Model};
use ws_runtime::{Config, Error, KvCache, KvFormat, Matrix, Result, Tokenizer, Want};
use ws_store::{LinkFile, LinkRecord, ObjectStore};

fn bad(e: impl std::fmt::Display) -> Error {
    Error::Config(e.to_string())
}

struct Tensor {
    shard: String,
    dtype: String,
    shape: Vec<u64>,
    start: u64,
    end: u64,
}

struct Hub {
    repo: String,
    dir: PathBuf,
    tensors: BTreeMap<String, Tensor>,
    fetched: Mutex<(u64, f64)>,
    /// Direct addresses of the shards. The hub counts lookups (3000 in five minutes), and they stay valid for a while.
    direct: Mutex<BTreeMap<String, (String, Instant)>>,
}

/// One piece of a remote file and where it goes.
struct Piece {
    shard: String,
    start: u64,
    end: u64,
    to: PathBuf,
}

impl Hub {
    fn url(&self, file: &str) -> String {
        format!("https://huggingface.co/{}/resolve/main/{file}", self.repo)
    }

    fn address(&self, file: &str, fresh: bool) -> Result<String> {
        let mut known = self.direct.lock().unwrap();
        if let Some((url, at)) = known.get(file)
            && !fresh
            && at.elapsed().as_secs() < 1200
        {
            return Ok(url.clone());
        }
        // up to six minutes: longer than the hub's window for counting lookups
        for wait in [0, 2, 10, 30, 60, 120, 130] {
            std::thread::sleep(std::time::Duration::from_secs(wait));
            let out = std::process::Command::new("curl")
                .args(["-s", "-o", "/dev/null", "-w", "%{redirect_url}"])
                .arg(self.url(file))
                .output()
                .map_err(bad)?;
            let url = String::from_utf8(out.stdout).map_err(bad)?;
            if !url.is_empty() {
                known.insert(file.into(), (url.clone(), Instant::now()));
                return Ok(url);
            }
        }
        Err(bad(format!("{file} has no address")))
    }

    /// Downloads all pieces, 12 at a time.
    fn curl(&self, pieces: &[Piece]) -> Result<()> {
        let at = Instant::now();
        const STREAMS: usize = 12;
        let mut missing: Vec<&Piece> = pieces.iter().collect();
        for attempt in 0..5 {
            // a process each: curl's own parallel mode reached a quarter of the speed
            let mut lists = vec![String::new(); STREAMS.min(missing.len())];
            for (i, p) in missing.iter().enumerate() {
                let text = &mut lists[i % STREAMS];
                if !text.is_empty() {
                    *text += "next\n";
                }
                *text += &format!(
                    "url = \"{}\"\noutput = \"{}\"\nrange = \"{}-{}\"\nlocation\nfail\nsilent\nretry = 5\n",
                    self.address(&p.shard, attempt > 1)?,
                    p.to.display(),
                    p.start,
                    p.end - 1
                );
            }
            let mut running = Vec::new();
            for (i, text) in lists.iter().enumerate() {
                let list = self.dir.join(format!("curl{i}.txt"));
                std::fs::write(&list, text).map_err(bad)?;
                let mut c = std::process::Command::new("curl");
                c.arg("-K").arg(&list).stderr(std::process::Stdio::null());
                running.push(c.spawn().map_err(bad)?);
            }
            // a failed transfer shows as a short file below
            for mut c in running {
                c.wait().map_err(bad)?;
            }
            missing.retain(|p| std::fs::metadata(&p.to).map_or(0, |m| m.len()) != p.end - p.start);
            if missing.is_empty() {
                let mut f = self.fetched.lock().unwrap();
                f.0 += pieces.iter().map(|p| p.end - p.start).sum::<u64>();
                f.1 += at.elapsed().as_secs_f64();
                return Ok(());
            }
        }
        Err(bad(format!("{} downloads failed", missing.len())))
    }

    fn open(repo: &str, dir: &Path) -> Result<(Hub, Config, Tokenizer)> {
        let mut hub = Hub {
            repo: repo.into(),
            dir: dir.into(),
            tensors: BTreeMap::new(),
            fetched: Mutex::new((0, 0.0)),
            direct: Mutex::default(),
        };
        let small = |f: &str| -> Result<String> {
            let out = std::process::Command::new("curl")
                .args(["-sfL", "--retry", "5", &hub.url(f)])
                .output()
                .map_err(bad)?;
            if !out.status.success() {
                return Err(bad(format!("{f} could not be downloaded")));
            }
            String::from_utf8(out.stdout).map_err(bad)
        };
        let config = small("config.json")?;
        std::fs::write(dir.join("config.json"), &config).map_err(bad)?;
        let cfg = Config::from_hf_json(&config)?;
        let tokenizer = Tokenizer::from_hf_json(&small("tokenizer.json")?)?;
        let index: serde_json::Value =
            serde_json::from_str(&small("model.safetensors.index.json")?).map_err(bad)?;
        let mut shards: Vec<String> = index["weight_map"]
            .as_object()
            .ok_or_else(|| bad("no weight map"))?
            .values()
            .filter_map(|v| v.as_str().map(String::from))
            .collect();
        shards.sort();
        shards.dedup();
        // the headers: 8 bytes of length, then that much JSON
        let part = |s: &str| dir.join(format!("{s}.part"));
        let piece = |s: &String, start: u64, end: u64| Piece {
            shard: s.clone(),
            start,
            end,
            to: part(s),
        };
        hub.curl(&shards.iter().map(|s| piece(s, 0, 8)).collect::<Vec<_>>())?;
        let mut sizes = Vec::new();
        for s in &shards {
            let b = std::fs::read(part(s)).map_err(bad)?;
            sizes.push(u64::from_le_bytes(b[..8].try_into().map_err(bad)?));
        }
        let heads: Vec<Piece> = shards
            .iter()
            .zip(&sizes)
            .map(|(s, n)| piece(s, 8, 8 + n))
            .collect();
        hub.curl(&heads)?;
        for (s, n) in shards.iter().zip(&sizes) {
            let b = std::fs::read(part(s)).map_err(bad)?;
            std::fs::remove_file(part(s)).map_err(bad)?;
            let v: serde_json::Value = serde_json::from_slice(&b).map_err(bad)?;
            for (name, t) in v.as_object().ok_or_else(|| bad("a bad header"))? {
                if name == "__metadata__" {
                    continue;
                }
                let at = |i: usize| t["data_offsets"][i].as_u64().unwrap_or(0) + 8 + n;
                let shape = t["shape"].as_array().into_iter().flatten();
                let tensor = Tensor {
                    shard: s.clone(),
                    dtype: t["dtype"].as_str().unwrap_or_default().into(),
                    shape: shape.filter_map(|d| d.as_u64()).collect(),
                    start: at(0),
                    end: at(1),
                };
                hub.tensors.insert(name.clone(), tensor);
            }
        }
        Ok((hub, cfg, tokenizer))
    }

    /// Fetches the tensors `keep` selects into a small checkpoint of their own in `dir`, imports it and opens it.
    fn part(&self, dir: &str, keep: impl Fn(&str) -> bool) -> Result<Part> {
        let dir = self.dir.join(dir);
        let mut names: Vec<&String> = self.tensors.keys().filter(|n| keep(n)).collect();
        let place = |n: &String| (&self.tensors[n].shard, self.tensors[n].start);
        names.sort_by(|a, b| place(a).cmp(&place(b)));
        // neighbours travel together, up to 32 MB
        let mut runs: Vec<Vec<&String>> = Vec::new();
        for n in names {
            let t = &self.tensors[n];
            match runs.last_mut() {
                Some(r)
                    if self.tensors[r[r.len() - 1]].end == t.start
                        && self.tensors[r[0]].shard == t.shard
                        && t.end - self.tensors[r[0]].start < 32 << 20 =>
                {
                    r.push(n);
                }
                _ => runs.push(vec![n]),
            }
        }
        let (mut head, mut at) = (serde_json::Map::new(), 0);
        for n in runs.iter().flatten() {
            let t = &self.tensors[*n];
            let end = at + t.end - t.start;
            head.insert(
                (*n).clone(),
                serde_json::json!({ "dtype": t.dtype, "shape": t.shape, "data_offsets": [at, end] }),
            );
            at = end;
        }
        let mut head = serde_json::to_vec(&head).map_err(bad)?;
        head.resize(head.len().next_multiple_of(8), b' ');
        let mut start = (head.len() as u64).to_le_bytes().to_vec();
        start.extend(&head);
        // an interrupted run left it complete?
        let file = dir.join("m/model.safetensors");
        let mut there = vec![0; start.len()];
        if std::fs::metadata(&file).is_ok_and(|m| m.len() == start.len() as u64 + at)
            && std::fs::File::open(&file)
                .and_then(|mut f| f.read_exact(&mut there))
                .is_ok()
            && there == start
        {
            let _ = std::fs::remove_dir_all(dir.join("home"));
            return Part::open(dir, at);
        }
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("m")).map_err(bad)?;
        const MOST: u64 = 32 << 20;
        let mut pieces = Vec::new();
        for r in &runs {
            let (first, end) = (&self.tensors[r[0]], self.tensors[r[r.len() - 1]].end);
            let mut start = first.start;
            while start < end {
                pieces.push(Piece {
                    shard: first.shard.clone(),
                    start,
                    end: end.min(start + MOST),
                    to: dir.join(format!("{}.part", pieces.len())),
                });
                start += MOST;
            }
        }
        self.curl(&pieces)?;
        let mut out = std::fs::File::create(&file).map_err(bad)?;
        out.write_all(&start).map_err(bad)?;
        for p in &pieces {
            std::io::copy(&mut std::fs::File::open(&p.to).map_err(bad)?, &mut out).map_err(bad)?;
            std::fs::remove_file(&p.to).map_err(bad)?;
        }
        std::fs::copy(self.dir.join("config.json"), dir.join("m/config.json")).map_err(bad)?;
        Part::open(dir, at)
    }
}

/// A piece of the checkpoint on disk. The files of experts go when it does.
struct Part {
    provider: WeightProvider,
    dir: PathBuf,
    bytes: u64,
}

impl Part {
    fn open(dir: PathBuf, bytes: u64) -> Result<Part> {
        let store = ObjectStore::open(dir.join("home")).map_err(bad)?;
        let opts = ImportOptions {
            name: "part".into(),
            revision: "1".into(),
            license: None,
            source: None,
            created_unix: 1,
            base: None,
        };
        let base = dir.join("m").canonicalize().map_err(bad)?;
        let r = import_path(&base, &opts, &mut NullSink).map_err(bad)?;
        let root = store
            .save_envelope(&ws_core::Envelope::unsigned(r.manifest))
            .map_err(bad)?;
        let files = r
            .files
            .iter()
            .map(|f| LinkFile {
                path: f.rel.clone(),
                size: f.size,
                mtime_ns: f.mtime_ns,
                at: None,
            })
            .collect();
        let link = LinkRecord {
            manifest: root,
            base,
            files,
        };
        store.save_link(&link).map_err(bad)?;
        // many are open at once
        let small = ProviderConfig {
            ram_budget: 16 << 20,
            ..Default::default()
        };
        let provider = WeightProvider::open_local(&store, &root, small).map_err(bad)?;
        Ok(Part {
            provider,
            dir,
            bytes,
        })
    }
}

impl Drop for Part {
    fn drop(&mut self) {
        let name = self.dir.file_name().unwrap_or_default();
        if name.to_string_lossy().starts_with("experts") {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

struct Remote {
    hub: Hub,
    cfg: Config,
    scheme: Scheme,
    prefix: String,
    rt: tokio::runtime::Runtime,
    keep: u64,
    layers: Mutex<BTreeMap<usize, Part>>,
    /// Expert files by layer, with the experts in each.
    experts: Mutex<Vec<(usize, Vec<usize>, Part)>>,
    made: Mutex<usize>,
    started: Instant,
}

struct Shared(Arc<Remote>);

impl LayerSource for Shared {
    fn count(&self) -> usize {
        self.0.cfg.layers
    }

    fn get(&self, i: usize) -> Result<Arc<Layer>> {
        let r = &*self.0;
        let mut layers = r.layers.lock().unwrap();
        if let std::collections::btree_map::Entry::Vacant(slot) = layers.entry(i) {
            let at = format!("{}{i}.", r.prefix);
            let part = r.hub.part(&format!("layer{i}"), |n| {
                n.starts_with(&at) && !n.contains(".mlp.experts.")
            })?;
            slot.insert(part);
        }
        let experts: Arc<dyn ExpertSource> = Arc::new(Shared(self.0.clone()));
        let l = r.rt.block_on(load_layer(
            &layers[&i].provider,
            &r.cfg,
            r.scheme,
            None,
            i,
            None,
            Some(&experts),
        ))?;
        l.validate(&r.cfg, i)?;
        let (bytes, secs) = *r.hub.fetched.lock().unwrap();
        eprintln!(
            "[{:6.0} s] layer {i:3}, {:6.1} GB fetched at {:.0} MB/s",
            r.started.elapsed().as_secs_f64(),
            bytes as f64 / 1e9,
            bytes as f64 / 1e6 / secs
        );
        Ok(Arc::new(l))
    }

    fn resident_bytes(&self) -> usize {
        0
    }
}

impl ExpertSource for Shared {
    fn routed(&self, layer: usize, routes: &[Vec<(usize, f32)>], _hidden: &[f32]) {
        let r = &*self.0;
        let mut want: Vec<usize> = routes.iter().flatten().map(|(e, _)| *e).collect();
        want.sort_unstable();
        want.dedup();
        let mut held = r.experts.lock().unwrap();
        want.retain(|e| !held.iter().any(|(l, h, _)| *l == layer && h.contains(e)));
        if want.is_empty() {
            return;
        }
        let looped = |l: usize| {
            r.cfg
                .arch
                .looped
                .is_some_and(|b| (b.first..b.first + b.layers).contains(&l))
        };
        // experts of repeated layers are likely to be asked for again
        while held.iter().map(|h| h.2.bytes).sum::<u64>() > r.keep {
            let i = held.iter().position(|h| !looped(h.0));
            let last = held.len() - 1;
            held.remove(i.unwrap_or(last));
        }
        let at: Vec<String> = want
            .iter()
            .map(|e| format!("{}{layer}.mlp.experts.{e}.", r.prefix))
            .collect();
        let dir = {
            let mut n = r.made.lock().unwrap();
            *n += 1;
            format!("experts{n}")
        };
        let part = r
            .hub
            .part(&dir, |n| at.iter().any(|a| n.starts_with(a.as_str())));
        match part {
            Ok(p) => held.push((layer, want, p)),
            Err(e) => eprintln!("layer {layer}: {e}"), // `get` reports the experts as missing
        }
    }

    fn get(&self, layer: usize, expert: usize) -> Result<Arc<Expert>> {
        let r = &*self.0;
        let provider = r
            .experts
            .lock()
            .unwrap()
            .iter()
            .find(|(l, h, _)| *l == layer && h.contains(&expert))
            .map(|h| h.2.provider.clone())
            .ok_or_else(|| bad(format!("layer {layer} expert {expert} was not fetched")))?;
        let e = load_expert(&provider, &r.cfg, r.scheme, None, layer, expert);
        r.rt.block_on(e).map(Arc::new)
    }

    fn resident_bytes(&self) -> usize {
        0
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |f: &str| {
        let i = args.iter().position(|a| a == f)?;
        args.get(i + 1).cloned()
    };
    let (Some(repo), Some(prompt)) = (args.first(), flag("--prompt")) else {
        eprintln!("from_hub REPO --prompt TEXT [--next N] [--dir DIR] [--keep GB]");
        std::process::exit(2);
    };
    let count = |f: &str, d: u64| flag(f).and_then(|v| v.parse().ok()).unwrap_or(d);
    let dir = PathBuf::from(flag("--dir").unwrap_or("from-hub".into()));
    std::fs::create_dir_all(&dir).map_err(bad)?;
    let (hub, mut cfg, tok) = Hub::open(repo, &dir)?;
    cfg.max_seq = cfg.max_seq.min(1024);
    let nested = hub
        .tensors
        .keys()
        .any(|n| n.starts_with("model.language_model.layers."));
    let (scheme, root) = if nested {
        (Scheme::HfNested, "model.language_model.")
    } else {
        (Scheme::Hf, "model.")
    };
    let prefix = format!("{root}layers.");
    let top = hub.part("top", |n| {
        !n.contains(".layers.") && !n.contains("visual") && !n.contains("vision")
    })?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .build()
        .map_err(bad)?;
    let read = |name: String| {
        rt.block_on(top.provider.read_tensor(&name, ReadOptions::default()))
            .map_err(bad)
    };
    let brain = |name: String| -> Result<Matrix> {
        // mapped rather than read: two of these are half the memory of a small machine
        let t = rt
            .block_on(top.provider.map_tensor(&name))
            .map_err(bad)?
            .ok_or_else(|| bad(format!("{name} cannot be mapped")))?;
        let blob = ws_quant::blob::Blob::window(t.map.clone(), t.offset, t.len);
        blob.filter(|_| t.info.dtype == "BF16")
            .and_then(|b| Matrix::from_half_blob(cfg.vocab, cfg.dim, &b, true))
            .ok_or_else(|| bad("embeddings and head must be BF16"))
    };
    let embed = brain(format!("{root}embed_tokens.weight"))?;
    let head = match cfg.tie_embeddings {
        true => None,
        false => Some(brain("lm_head.weight".into())?),
    };
    let norm = read(format!("{root}norm.weight"))?;
    let norm: Vec<f32> = match norm.info.dtype.as_str() {
        "BF16" => norm
            .data
            .to_bytes()
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect(),
        "F32" => norm
            .data
            .to_bytes()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        d => return Err(bad(format!("the final norm is {d}"))),
    };
    let gates = rt.block_on(load_loop_gates(&top.provider, &cfg))?;
    let remote = Arc::new(Remote {
        hub,
        cfg: cfg.clone(),
        scheme,
        prefix,
        rt,
        keep: count("--keep", 10) << 30,
        layers: Mutex::default(),
        experts: Mutex::default(),
        made: Mutex::default(),
        started: Instant::now(),
    });
    let source = Box::new(Shared(remote.clone()));
    let mut model = Model::with_source(cfg.clone(), embed, source, norm, head, 2)?;
    model.loop_gates = Arc::new(gates);
    let model = model.with_experts(Arc::new(Shared(remote.clone())));

    let mut ids = tok.encode_prompt(&prompt);
    println!(
        "{} layers, {} executions; tokens {ids:?}",
        cfg.layers,
        cfg.slots()
    );
    let mut cache = KvCache::new(&cfg, KvFormat::F32);
    let mut rows = model.forward(&ids, &mut cache, Want::All)?;
    let show = |row: &[f32], next: Option<u32>| -> f64 {
        let most = row.iter().copied().fold(f32::MIN, f32::max);
        let sum: f64 = row.iter().map(|v| f64::from(v - most).exp()).sum();
        let p = |i: usize| f64::from(row[i] - most).exp() / sum;
        let mut order: Vec<usize> = (0..row.len()).collect();
        order.select_nth_unstable_by(5, |a, b| row[*b].total_cmp(&row[*a]));
        order.truncate(5);
        order.sort_by(|a, b| row[*b].total_cmp(&row[*a]));
        let best: Vec<String> = order
            .iter()
            .map(|i| format!("{:?} {:.0}%", tok.decode(&[*i as u32]), p(*i) * 100.0))
            .collect();
        let real = next.map(|t| {
            let rank = row.iter().filter(|v| **v > row[t as usize]).count() + 1;
            let p = p(t as usize);
            (
                p,
                format!(
                    "next is {:?}: {:.2}%, rank {rank}; ",
                    tok.decode(&[t]),
                    p * 100.0
                ),
            )
        });
        let (p, text) = real.unwrap_or((1.0, String::new()));
        println!("  {text}favourites {}", best.join(", "));
        -p.ln()
    };
    let mut loss = 0.0;
    for (i, row) in rows.iter().enumerate() {
        println!("{:?}", tok.decode(&ids[..=i]));
        loss += show(row, ids.get(i + 1).copied());
    }
    if ids.len() > 1 {
        let n = (ids.len() - 1) as f64;
        println!(
            "mean surprise {:.3} nats per token (guessing: {:.1})",
            loss / n,
            (cfg.vocab as f64).ln()
        );
    }
    std::io::stdout().flush().map_err(bad)?;
    for _ in 0..count("--next", 0) {
        let row = rows.last().ok_or_else(|| bad("an empty prompt"))?;
        let best = (0..row.len()).max_by(|a, b| row[*a].total_cmp(&row[*b]));
        let t = best.unwrap_or(0) as u32;
        ids.push(t);
        println!("→ {:?}", tok.decode(&ids));
        std::io::stdout().flush().map_err(bad)?;
        rows = model.forward(&[t], &mut cache, Want::Last)?;
        show(&rows[0], None);
    }
    let (bytes, secs) = *remote.hub.fetched.lock().unwrap();
    println!(
        "{:.1} GB fetched in {secs:.0} s, {:.0} s in all",
        bytes as f64 / 1e9,
        remote.started.elapsed().as_secs_f64()
    );
    Ok(())
}
