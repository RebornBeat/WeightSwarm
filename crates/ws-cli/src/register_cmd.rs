//! `register`, `versions`, `use`, `settings`: files that stay where they are, and other programs on this computer.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use ws_core::builder::{ImportOptions, NullSink};
use ws_core::origin::{Claim, Origin, Signed, Statement};
use ws_core::{Error, ObjectId, Result};
use ws_hub::Checked;
use ws_hub::import::verify_stored;
use ws_store::{ObjectStore, PackageReader};
use ws_swarm::curation::redistributable;
use ws_swarm::heartbeat::{FileState, load_beats, register};

use crate::apps::{self, AppModel};
use crate::human;
use crate::source_cmd::{meter, my_key};

fn err(m: impl std::fmt::Display) -> Error {
    Error::Store(m.to_string())
}

/// What a running node does unless its flags say otherwise. `settings.json` in the store.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NodeSettings {
    /// Bytes given to models others may lose. Not set: 20 GB.
    pub hold: Option<u64>,
    /// Whether to take part in Pirate Face's torrents. Not set: yes.
    pub torrents: Option<bool>,
    /// Nodes to ask first instead of the built-in ones.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub seeds: Vec<String>,
}

pub const DEFAULT_HOLD: u64 = 20 << 30;

impl NodeSettings {
    pub fn load(home: &Path) -> Result<NodeSettings> {
        match std::fs::read(home.join("settings.json")) {
            Ok(b) => Ok(serde_json::from_slice(&b)?),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(NodeSettings::default()),
            Err(e) => Err(e.into()),
        }
    }

    pub fn save(&self, home: &Path) -> Result<()> {
        std::fs::create_dir_all(home)?;
        std::fs::write(home.join("settings.json"), serde_json::to_vec_pretty(self)?)?;
        Ok(())
    }

    /// `WEIGHTSWARM_NO_BT` turns torrents off for one run, as `--no-bt` does.
    pub fn torrents(&self) -> bool {
        self.torrents.unwrap_or(true) && std::env::var_os("WEIGHTSWARM_NO_BT").is_none()
    }

    pub fn show(&self) {
        println!(
            "hold        {} for models others may lose",
            human(self.hold.unwrap_or(DEFAULT_HOLD))
        );
        println!(
            "torrents    {}",
            if self.torrents.unwrap_or(true) {
                "on: Pirate Face's torrents are joined; their peers and trackers see this machine's address"
            } else {
                "off"
            }
        );
        if self.seeds.is_empty() {
            println!("asks first  the nodes this program comes with");
        }
        for s in &self.seeds {
            println!("asks first  {s}");
        }
    }
}

#[derive(clap::Args, Debug)]
pub struct RegisterArgs {
    /// Files or folders. They stay where they are.
    pub paths: Vec<PathBuf>,
    /// Look for models other programs have: Ollama, the Hugging Face cache, LM Studio, llama.cpp, GPT4All, Jan.
    #[arg(long)]
    pub scan: bool,
    /// With --scan: only this program; repeatable.
    #[arg(long = "app", value_parser = clap::builder::PossibleValuesParser::new(apps::APPS))]
    pub apps: Vec<String>,
    /// Only list what would be registered.
    #[arg(long)]
    pub dry_run: bool,
    #[arg(long)]
    pub name: Option<String>,
    #[arg(long)]
    pub revision: Option<String>,
    /// Licence, for example apache-2.0. Models whose licence is not known to let anyone pass them on stay private.
    #[arg(long)]
    pub license: Option<String>,
    /// Where they are from: hf:org/name[@commit]. The files are compared with that place.
    #[arg(long)]
    pub from: Option<String>,
    /// For this machine only: tell the network nothing.
    #[arg(long)]
    pub private: bool,
    /// Do not ask any website.
    #[arg(long)]
    pub offline: bool,
}

fn from_path(p: &Path, a: &RegisterArgs) -> Result<Vec<AppModel>> {
    let abs = p
        .canonicalize()
        .map_err(|e| err(format!("{}: {e}", p.display())))?;
    let stem = abs
        .file_stem()
        .map_or("model".into(), |s| s.to_string_lossy().into_owned());
    let folder = abs
        .file_name()
        .map_or("model".into(), |s| s.to_string_lossy().into_owned());
    let (name, files) = if abs.is_dir() {
        (folder, apps::files_below(&abs, 8))
    } else {
        let mut name = ws_hub::gguf_name(&format!("{stem}.gguf")).to_string();
        let mut files = vec![(file_name(&abs), abs.clone())];
        // a split file is all its parts
        if abs.extension().is_some_and(|e| e == "gguf") && name != stem {
            let parts = apps::files_below(abs.parent().unwrap_or(Path::new(".")), 1);
            files = parts
                .into_iter()
                .filter(|(p, _)| p.ends_with(".gguf") && ws_hub::gguf_name(p) == name)
                .collect();
        } else {
            name = stem;
        }
        (name, files)
    };
    let place = a.from.as_deref().map(ws_hub::parse_place).transpose()?;
    if abs.is_dir() && !files.iter().any(|f| f.0.ends_with(".safetensors")) {
        // a folder of GGUF files holds one model for each
        let mut each = Vec::new();
        apps::ggufs(
            "file",
            files.clone(),
            Some((name.clone(), place.clone())),
            &mut each,
        );
        if each.len() > 1 {
            return Ok(each);
        }
    }
    Ok(vec![AppModel {
        app: "file",
        name,
        revision: "local".into(),
        files,
        place,
        license: None,
    }])
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Takes what a package takes, by the same rule as from a website, so that the same model gives the same package.
fn standard_files(m: &mut AppModel) -> Result<()> {
    let mut l = ws_hub::Listing::local(m.files.iter().map(|f| f.0.clone()));
    if l.select(&[], false).is_ok() {
        m.files.retain(|f| l.files.iter().any(|k| k.path == f.0));
    }
    if m.files.is_empty() {
        return Err(err(format!("{}: no files of a model", m.name)));
    }
    Ok(())
}

/// Registers one model, compares it with where it is from, and writes down what was found.
pub fn register_one(
    home: &Path,
    store: &ObjectStore,
    mut m: AppModel,
    a: &RegisterArgs,
) -> Result<()> {
    standard_files(&mut m)?;
    let key = my_key(home, store)?;
    let size = m.bytes();
    let opts = ImportOptions {
        name: a.name.clone().unwrap_or(m.name.clone()),
        revision: a.revision.clone().unwrap_or(m.revision.clone()),
        license: a
            .license
            .clone()
            .or(m.license.clone())
            .or_else(|| card_license(&m.files)),
        source: None,
        created_unix: crate::now_unix(),
        base: None,
    };
    let mut none = NullSink;
    let mut sink = Checked::new(&mut none, &[]).on_progress(meter("reading", size));
    let (root, manifest) = register(store, m.files.clone(), &opts, &mut sink)?;
    let sha256 = std::mem::take(&mut sink.sha256);
    let git = std::mem::take(&mut sink.git);
    drop(sink);
    println!(
        "model       {}@{}  ({}, {})",
        manifest.name,
        manifest.revision,
        m.app,
        human(size)
    );
    println!("root        {root}");
    let mut license = manifest.license.clone();
    let mut claims = Vec::new();
    if let Some((kind, place, version)) = m.place.clone().filter(|_| !a.offline) {
        let both: BTreeMap<String, (String, String)> = sha256
            .iter()
            .map(|(p, s)| {
                (
                    p.clone(),
                    (s.clone(), git.get(p).cloned().unwrap_or_default()),
                )
            })
            .collect();
        let shown = format!("{}:{place}", kind.tag());
        match ws_hub::listing(kind, &place, version.as_deref()) {
            Ok(l) => match verify_stored(&manifest, &l, &both) {
                Ok(o) => {
                    println!("compared    the same as {}", o.show());
                    license = license.or(l.license.clone());
                    claims.push(Claim::At(o));
                }
                Err(e) if version.is_none() => {
                    println!(
                        "compared    not what {shown} has now: {e}. It may be an earlier version"
                    );
                }
                Err(e) => println!(
                    "compared    NOT the same as {shown}: {e}. Kept as a version of its own"
                ),
            },
            Err(e) => println!("compared    {shown} could not be asked: {e}"),
        }
    }
    let shareable = license.as_deref().is_some_and(redistributable);
    let private = a.private || !shareable;
    store.set_private(&root, private)?;
    if license != manifest.license {
        let mut env = store.load_envelope(&root)?;
        env.manifest.license = license.clone();
        store.save_envelope(&env)?;
    }
    claims.push(Claim::Files { sha256 });
    claims.push(Claim::Named {
        name: manifest.name.clone(),
        revision: manifest.revision.clone(),
        license: license.clone(),
    });
    let signed = claims.into_iter().map(|claim| {
        Signed::new(
            Statement {
                subject: root,
                claim,
            },
            &key,
        )
    });
    store.add_statements(&root, signed.collect::<Result<Vec<_>>>()?)?;
    println!("license     {}", license.as_deref().unwrap_or("not known"));
    println!(
        "offered     {}",
        if a.private {
            "no, as you asked"
        } else if private {
            "no: its licence is not known to let anyone pass it on. If it does, register it again with --license"
        } else {
            "yes, by `weightswarm node`, from where the files are"
        }
    );
    Ok(())
}

fn card_license(files: &[(String, PathBuf)]) -> Option<String> {
    let read = |name: &str| {
        let p = &files.iter().find(|f| f.0 == name)?.1;
        std::fs::read(p)
            .ok()
            .map(|b| String::from_utf8_lossy(&b[..b.len().min(64 << 10)]).into_owned())
    };
    read("README.md")
        .and_then(|t| ws_hub::import::license_in_card(&t))
        .or_else(|| {
            ["LICENSE", "LICENSE.txt", "LICENSE.md"]
                .iter()
                .find_map(|n| apps::license_of_text(&read(n)?))
        })
}

pub fn run_register(home: &Path, store: &ObjectStore, a: RegisterArgs) -> Result<()> {
    let mut found: Vec<AppModel> = Vec::new();
    for p in &a.paths {
        found.extend(from_path(p, &a)?);
    }
    if a.scan || !a.apps.is_empty() {
        let names: Vec<&str> = if a.apps.is_empty() {
            apps::APPS.to_vec()
        } else {
            a.apps.iter().map(String::as_str).collect()
        };
        found.extend(apps::scan(&names));
    }
    if found.is_empty() {
        return Err(err(if a.scan || !a.apps.is_empty() {
            "no models of other programs were found; give the folder instead"
        } else {
            "give files or folders, or --scan to look for models other programs have"
        }));
    }
    if found.len() > 1 && (a.name.is_some() || a.from.is_some()) {
        return Err(err("--name and --from are for one model at a time"));
    }
    if a.dry_run {
        for m in &found {
            println!(
                "{:<12} {:>11}  {}@{}",
                m.app,
                human(m.bytes()),
                m.name,
                m.revision
            );
        }
        return Ok(());
    }
    let (n, mut failed) = (found.len(), 0);
    for (i, m) in found.into_iter().enumerate() {
        if i > 0 {
            println!();
        }
        let name = m.name.clone();
        if let Err(e) = register_one(home, store, m, &a) {
            println!("failed      {name}: {e}");
            failed += 1;
        }
    }
    println!(
        "\nThe files stay yours and where they are. A running node looks at them every few minutes and offers them only while they are there, unchanged."
    );
    if failed == n {
        return Err(err("nothing was registered"));
    }
    Ok(())
}

/// Lines of `status` about registered files.
pub fn show_beats(store: &ObjectStore) -> Result<()> {
    let beats = load_beats(store);
    for l in store.load_links()? {
        let Ok(env) = store.load_envelope(&l.manifest) else {
            continue;
        };
        let state = match beats.get(&l.manifest) {
            None => "not looked at yet: `weightswarm node` does".to_string(),
            Some(b) => {
                let ago = crate::now_unix().saturating_sub(b.checked_unix) / 60;
                match &b.state {
                    FileState::Here => format!(
                        "here and unchanged {ago} min ago, {} parts compared",
                        b.parts_checked
                    ),
                    FileState::Away(f) => {
                        format!("AWAY {ago} min ago: {f} is not there; not offered")
                    }
                    FileState::Changed(f) => format!("CHANGED: {f}"),
                }
            }
        };
        let private = if store.is_private(&l.manifest) {
            "  (private)"
        } else {
            ""
        };
        println!(
            "registered  {}@{}  {state}{private}",
            env.manifest.name, env.manifest.revision
        );
    }
    Ok(())
}

pub fn show_versions(name: &str, all: &[ws_swarm::heartbeat::Version]) {
    if all.is_empty() {
        println!("nobody in the network says anything about {name} or its files");
        return;
    }
    println!(
        "{:<14} {:>7}  {:<44} COMPARED WITH THIS ONE",
        "ID", "SAID BY", "VERSION"
    );
    for v in all {
        println!(
            "{:<14} {:>7}  {:<44} {}{}",
            &v.root.to_hex()[..12],
            v.said_by,
            v.version,
            v.label,
            if v.conflict {
                "  <- said to be the same version, and is not"
            } else {
                ""
            }
        );
    }
}

#[derive(clap::Args, Debug)]
pub struct UseArgs {
    pub reference: String,
    /// ollama, lmstudio, or a folder.
    #[arg(long = "in", value_name = "PROGRAM or FOLDER")]
    pub target: String,
    /// The name it gets there.
    #[arg(long)]
    pub name: Option<String>,
    /// Address of Ollama.
    #[arg(long, env = "OLLAMA_HOST", default_value = "127.0.0.1:11434")]
    pub ollama: String,
    /// Keep this store's own copy as well.
    #[arg(long)]
    pub keep_copy: bool,
}

/// SHA-256 of a package's files, from what was written down about it, or by reading them.
fn sha_of(store: &ObjectStore, root: &ObjectId) -> Result<BTreeMap<String, String>> {
    let m = store.load_envelope(root)?.manifest;
    for s in store.statements(root).all() {
        if let Claim::Files { sha256 } | Claim::At(Origin { sha256, .. }) = &s.statement.claim
            && m.files.iter().all(|f| sha256.contains_key(&f.path))
        {
            return Ok(sha256.clone());
        }
    }
    let all = ws_hub::import::hashes(store, root, meter("reading", m.total_size()))?;
    Ok(all.into_iter().map(|(p, h)| (p, h.0)).collect())
}

pub fn run_use(store: &ObjectStore, a: UseArgs) -> Result<()> {
    let root = store.resolve(&a.reference)?;
    let r = PackageReader::open(store, &root)?;
    let m = r.manifest().clone();
    if let Some(i) = (0..m.files.len()).find(|i| !r.has_file(*i)) {
        return Err(err(format!(
            "{} is not here completely; fetch the model first",
            m.files[i].path
        )));
    }
    let linked: BTreeMap<String, PathBuf> = store
        .load_links()?
        .iter()
        .filter(|l| l.manifest == root)
        .flat_map(|l| {
            l.files
                .iter()
                .map(|f| (f.path.clone(), l.path_of(f)))
                .collect::<Vec<_>>()
        })
        .collect();
    let short = m.name.rsplit('/').next().unwrap_or(&m.name).to_string();
    let mut there: BTreeMap<String, PathBuf> = BTreeMap::new();
    if a.target == "ollama" {
        let ggufs: Vec<usize> = (0..m.files.len())
            .filter(|i| m.files[*i].path.ends_with(".gguf"))
            .collect();
        let safetensors = m.files.iter().any(|f| f.path.ends_with(".safetensors"));
        if ggufs.is_empty() && !safetensors {
            return Err(err(
                "Ollama takes GGUF or safetensors files, and this model has neither",
            ));
        }
        let sha = sha_of(store, &root)?;
        let base = if a.ollama.contains("://") {
            a.ollama.clone()
        } else {
            format!("http://{}", a.ollama)
        };
        let base = base.trim_end_matches('/').replace("0.0.0.0", "127.0.0.1");
        let name = a.name.clone().unwrap_or_else(|| short.to_ascii_lowercase());
        let mut files = serde_json::Map::new();
        for (i, f) in m.files.iter().enumerate() {
            let wanted = if ggufs.is_empty() {
                f.path.ends_with(".safetensors")
                    || f.path.ends_with(".json")
                    || f.path.ends_with(".model")
            } else {
                ggufs.contains(&i)
            };
            if !wanted {
                continue;
            }
            let digest = format!("sha256:{}", sha[&f.path]);
            let url = format!("{base}/api/blobs/{digest}");
            if ollama_has(&url)? {
                println!("{:<44} there already", f.path);
            } else {
                send_blob(&url, &r, i)?;
                println!("{:<44} {}", f.path, human(f.size));
            }
            files.insert(file_name(Path::new(&f.path)), digest.into());
        }
        let body = serde_json::json!({"model": name, "files": files, "stream": false});
        let answer = post(&format!("{base}/api/create"), &body)?;
        if !answer.contains("success") {
            return Err(err(format!("Ollama answers: {}", answer.trim())));
        }
        println!("ready       ollama run {name}");
        // where Ollama put them, if it is on this machine and lets us read
        for dir in apps::folders("ollama") {
            for f in &m.files {
                let p = dir.join("blobs").join(format!("sha256-{}", sha[&f.path]));
                if std::fs::File::open(&p).is_ok() {
                    there.insert(f.path.clone(), p);
                }
            }
        }
    } else {
        let base = if a.target == "lmstudio" {
            let dir = apps::folders("lmstudio").into_iter().next();
            let dir = dir.ok_or_else(|| {
                err("LM Studio's model folder was not found; give a folder instead")
            })?;
            let name = a.name.clone().unwrap_or(m.name.clone());
            dir.join(if name.contains('/') {
                name
            } else {
                format!("weightswarm/{name}")
            })
        } else {
            let dir = PathBuf::from(&a.target);
            if !dir.is_dir() {
                return Err(err(format!(
                    "'{}' is neither a program known here (ollama, lmstudio) nor a folder",
                    a.target
                )));
            }
            dir.join(a.name.clone().unwrap_or(short))
        };
        let base = std::path::absolute(base)?;
        for (i, f) in m.files.iter().enumerate() {
            let to = base.join(&f.path);
            let how = apps::place_file(&r, i, linked.get(&f.path).map(PathBuf::as_path), &to)?;
            println!("{:<44} {how}", f.path);
            if how == "written" {
                there.insert(f.path.clone(), to);
            }
        }
        println!("ready       {}", base.display());
    }
    if !a.keep_copy && !there.is_empty() && linked.is_empty() {
        let freed = apps::adopt(store, &root, &there)?;
        println!(
            "one copy    {} freed here; the model is now served from those files",
            human(freed)
        );
    }
    Ok(())
}

fn ollama_has(url: &str) -> Result<bool> {
    match ureq::head(url).call() {
        Ok(_) => Ok(true),
        Err(ureq::Error::Status(404, _)) => Ok(false),
        Err(e) => Err(err(format!(
            "Ollama does not answer: {e}. Is it running? `ollama serve` starts it"
        ))),
    }
}

/// The bytes of one file, chunk by chunk.
struct FileBytes<'a> {
    r: &'a PackageReader,
    file: usize,
    at: u64,
    size: u64,
}

impl std::io::Read for FileBytes<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = (buf.len() as u64).min(self.size - self.at) as usize;
        self.r
            .read_exact_at(self.file, self.at, &mut buf[..n])
            .map_err(std::io::Error::other)?;
        self.at += n as u64;
        Ok(n)
    }
}

fn send_blob(url: &str, r: &PackageReader, file: usize) -> Result<()> {
    let size = r.manifest().files[file].size;
    let body = FileBytes {
        r,
        file,
        at: 0,
        size,
    };
    let answer = ureq::post(url)
        .set("Content-Length", &size.to_string())
        .send(body);
    answer
        .map(|_| ())
        .map_err(|e| err(format!("Ollama did not take the file: {e}")))
}

fn post(url: &str, body: &serde_json::Value) -> Result<String> {
    match ureq::post(url)
        .set("Content-Type", "application/json")
        .send_string(&body.to_string())
    {
        Ok(r) => Ok(r.into_string()?),
        Err(ureq::Error::Status(c, r)) => Err(err(format!(
            "{url}: HTTP {c}: {}",
            r.into_string().unwrap_or_default()
        ))),
        Err(e) => Err(err(format!("{url}: {e}"))),
    }
}
