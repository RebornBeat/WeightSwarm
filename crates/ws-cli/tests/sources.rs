//! `source`, `import-hf` and `rescue` against a stand-in for the hubs.

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::Ordering::SeqCst;

use sha2::Digest;
use ws_core::format::testing::*;
use ws_store::web::testing::{Origin, serve};

const COMMIT: &str = "12fd25f77366fa6b3b4b768ec3050bf629380bac";
const NEWER: &str = "22fd25f77366fa6b3b4b768ec3050bf629380bac";

/// A model whose tensors are made of `seeds`, one MB each.
fn weights(seeds: &[u64]) -> Vec<u8> {
    let names: Vec<String> = (0..seeds.len()).map(|i| format!("layers.{i}.w")).collect();
    let tensors: Vec<StTensor> = seeds
        .iter()
        .zip(&names)
        .map(|(s, name)| StTensor {
            name,
            dtype: "U8",
            shape: vec![1 << 20],
            data: random_bytes(1 << 20, *s),
        })
        .collect();
    safetensors(&tensors, &[])
}

struct Repo {
    name: &'static str,
    base: Option<&'static str>,
    files: Vec<(&'static str, Vec<u8>)>,
}

/// Hugging Face as far as it is needed: the listing at `main` and at the commit, and the files.
fn hub(repos: &[Repo]) -> Origin {
    let mut served = HashMap::new();
    for r in repos {
        let siblings: Vec<_> = r
            .files
            .iter()
            .map(|(p, d)| {
                let sha = hex::encode(sha2::Sha256::digest(d));
                serde_json::json!({"rfilename": p, "size": d.len(), "lfs": {"sha256": sha, "size": d.len()}})
            })
            .collect();
        for (rev, commit) in [("main", COMMIT), (COMMIT, COMMIT)] {
            let body = serde_json::json!({
                "sha": commit, "gated": false, "siblings": siblings,
                "cardData": {"license": "mit", "base_model": r.base}, "tags": [],
            });
            let at = format!("api/models/{}/revision/{rev}?blobs=true", r.name);
            served.insert(at, body.to_string().into_bytes());
        }
        for (p, d) in &r.files {
            served.insert(format!("{}/resolve/{COMMIT}/{p}", r.name), d.clone());
        }
    }
    serve(served, None, None)
}

fn run(home: &Path, hub: &Origin, args: &[&str]) -> (bool, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_weightswarm"))
        .env("WEIGHTSWARM_NO_BT", "1")
        .env("WEIGHTSWARM_SEEDS", "none")
        .arg("--home")
        .arg(home)
        .args(args)
        .env("HF_ENDPOINT", format!("http://{}", hub.addr))
        .env("PIRATEFACE_ENDPOINT", "http://127.0.0.1:1")
        .env_remove("HF_TOKEN")
        .output()
        .unwrap();
    let text =
        String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr);
    (o.status.success(), text)
}

fn ok(home: &Path, hub: &Origin, args: &[&str]) -> String {
    let (good, text) = run(home, hub, args);
    assert!(good, "{args:?}: {text}");
    text
}

fn field<'a>(text: &'a str, name: &str) -> &'a str {
    let line = text.lines().find_map(|l| l.strip_prefix(name));
    line.unwrap_or_else(|| panic!("no '{name}' in {text}"))
        .trim()
}

#[test]
fn a_model_is_imported_checked_recognised_and_missed() {
    let files = vec![
        ("model.safetensors", weights(&[1, 2, 3])),
        ("config.json", b"{}".to_vec()),
        ("onnx/model.onnx", vec![1; 1000]),
    ];
    let dir = tempfile::tempdir().unwrap();
    for (p, d) in &files[..2] {
        std::fs::write(dir.path().join(p), d).unwrap();
    }
    let hub = hub(&[Repo {
        name: "org/toy",
        base: None,
        files,
    }]);
    let home = tempfile::tempdir().unwrap();
    let h = home.path();
    let found = ok(h, &hub, &["source", "find", "org/toy"]);
    assert!(
        field(&found, "commit") == COMMIT && field(&found, "stored") == "no",
        "{found}"
    );
    assert!(
        field(&found, "files").starts_with("2 "),
        "the conversion is left out: {found}"
    );

    let got = ok(h, &hub, &["source", "import", "hf:org/toy"]);
    let root = field(&got, "root").to_string();
    assert_eq!(field(&got, "license"), "mit");
    let sent = hub.sent.load(SeqCst);
    let again = ok(
        h,
        &hub,
        &[
            "source",
            "import",
            "https://huggingface.co/org/toy/tree/main",
        ],
    );
    assert!(
        again.contains("stored already") && field(&again, "root") == root,
        "{again}"
    );
    // the listing was read again, no file was
    assert!(hub.sent.load(SeqCst) - sent < 5000);

    // somebody else's download of the same files: the same package, recognised without a download
    let other = tempfile::tempdir().unwrap();
    let o = other.path();
    let local = ok(
        o,
        &hub,
        &["import", dir.path().to_str().unwrap(), "--name", "mine"],
    );
    assert_eq!(field(&local, "root"), root);
    let sent = hub.sent.load(SeqCst);
    ok(o, &hub, &["source", "add", "mine", "hf:org/toy"]);
    assert!(hub.sent.load(SeqCst) - sent < 5000);
    assert!(ok(o, &hub, &["show", "mine"]).contains("at          hf:org/toy@12fd25f77366"));
    assert!(ok(o, &hub, &["source", "check"]).contains("there, unchanged"));

    // an unreachable hub is not a missing model
    hub.down.store(true, SeqCst);
    let c = ok(o, &hub, &["source", "check", "mine"]);
    assert!(c.contains("could not be asked"), "{c}");
    assert!(ok(o, &hub, &["source", "list", "mine"]).contains("accepted"));
    // one that answers and does not know it is
    let empty = serve(HashMap::new(), None, None);
    assert!(ok(o, &empty, &["source", "check", "mine"]).contains("GONE"));
    assert!(ok(o, &empty, &["source", "list", "mine"]).contains("gone"));
    // and when it is there again, that is noticed too
    hub.down.store(false, SeqCst);
    ok(o, &hub, &["source", "check", "mine"]);
    assert!(!ok(o, &hub, &["source", "list", "mine"]).contains("gone"));
}

#[test]
fn without_keeping_it_a_model_is_read_from_its_place_and_wrong_data_is_refused() {
    let good = weights(&[1, 2]);
    let hub1 = hub(&[Repo {
        name: "org/toy",
        base: None,
        files: vec![("model.safetensors", good.clone())],
    }]);
    let home = tempfile::tempdir().unwrap();
    let h = home.path();
    let got = ok(
        h,
        &hub1,
        &["import-hf", "org/toy", "--name", "toy", "--no-keep"],
    );
    assert!(got.contains("only the description is kept"), "{got}");
    assert!(
        ok(h, &hub1, &["verify", "toy"]).contains("ok"),
        "read from the place"
    );
    hub1.down.store(true, SeqCst);
    assert!(!run(h, &hub1, &["verify", "toy"]).0);

    // a mirror whose data does not match its listing
    let mut bad = good;
    *bad.last_mut().unwrap() ^= 1;
    let sha = hex::encode(sha2::Sha256::digest(weights(&[1, 2])));
    let list = serde_json::json!({"sha": NEWER, "siblings": [
        {"rfilename": "model.safetensors", "size": bad.len(), "lfs": {"sha256": sha, "size": bad.len()}}]});
    let liar = serve(
        HashMap::from([
            (
                "api/models/org/toy/revision/main?blobs=true".into(),
                list.to_string().into_bytes(),
            ),
            (format!("org/toy/resolve/{NEWER}/model.safetensors"), bad),
        ]),
        None,
        None,
    );
    let clean = tempfile::tempdir().unwrap();
    let (good, text) = run(clean.path(), &liar, &["source", "import", "hf:org/toy"]);
    assert!(!good && text.contains("SHA-256"), "{text}");
    assert!(ok(clean.path(), &liar, &["list"]).contains("no models"));
}

#[test]
fn a_changed_model_is_its_own_package_stored_as_a_difference_and_labelled() {
    let repo = |name, base, seeds: &[u64]| Repo {
        name,
        base,
        files: vec![("model.safetensors", weights(seeds))],
    };
    let hub = hub(&[
        repo("org/base", None, &[1, 2, 3, 4, 5]),
        repo(
            "someone/base-uncensored",
            Some("org/base"),
            &[1, 2, 3, 4, 9],
        ),
        repo("other/thing", None, &[1, 2, 3, 8, 9]),
    ]);
    let home = tempfile::tempdir().unwrap();
    let h = home.path();
    let bytes = || {
        let s = ok(h, &hub, &["status"]);
        s.lines()
            .find(|l| l.contains("objects"))
            .unwrap_or(&s)
            .to_string()
    };
    ok(h, &hub, &["source", "import", "org/base"]);
    let one = bytes();
    let changed = ok(h, &hub, &["source", "import", "someone/base-uncensored"]);
    assert!(
        changed.contains("made from   org/base (uncensored)"),
        "{changed}"
    );
    let id = field(&changed, "root").to_string();
    assert_ne!(one, bytes());
    let show = ok(h, &hub, &["show", "someone/base-uncensored"]);
    assert!(show.contains("made from   org/base (uncensored)"), "{show}");
    // one nobody says anything about is pointed out, not judged
    let third = ok(h, &hub, &["source", "import", "other/thing"]);
    assert!(
        third.contains("80% of its weights are those of someone/base-uncensored"),
        "{third}"
    );
    let family = ok(h, &hub, &["source", "family", "org/base"]);
    assert!(
        family.contains("80.0% shared  made from it (uncensored)"),
        "{family}"
    );
    assert!(
        family.contains("60.0% shared  not said to be related"),
        "{family}"
    );
    ok(
        h,
        &hub,
        &["source", "made-from", "other/thing", &id, "--how", "merge"],
    );
    assert!(ok(h, &hub, &["source", "family", &id]).contains("made from it (merge)"));
    // the data they share is on disk once: 5 + 1 + 1 of the 15 MB
    let store = ws_store::ObjectStore::open(h).unwrap();
    let mb = store.stats().unwrap().bytes as f64 / f64::from(1 << 20);
    assert!((6.9..7.2).contains(&mb), "{mb}");
}

#[test]
fn rescue_says_what_it_needs() {
    let hub = serve(HashMap::new(), None, None);
    let home = tempfile::tempdir().unwrap();
    let (good, text) = run(home.path(), &hub, &["rescue", "--budget", "1GB"]);
    assert!(
        !good && text.contains("--seed") && text.contains("--pirateface"),
        "{text}"
    );
}

#[test]
fn files_are_registered_where_they_lie_compared_and_kept_private_without_a_licence() {
    let right = weights(&[1, 2]);
    let hub = hub(&[Repo {
        name: "org/toy",
        base: None,
        files: vec![
            ("model.safetensors", right.clone()),
            ("config.json", b"{}".to_vec()),
        ],
    }]);
    let home = tempfile::tempdir().unwrap();
    let h = home.path();
    let mine = tempfile::tempdir().unwrap();
    let folder = |name: &str, data: &[u8]| {
        let d = mine.path().join(name);
        std::fs::create_dir(&d).unwrap();
        std::fs::write(d.join("model.safetensors"), data).unwrap();
        std::fs::write(d.join("config.json"), b"{}").unwrap();
        d.to_str().unwrap().to_string()
    };
    let store = ws_store::ObjectStore::open(h).unwrap();
    let private = |out: &str| store.is_private(&field(out, "root").parse().unwrap());

    // nobody says what may be done with it
    let a = folder("a", &right);
    let out = ok(h, &hub, &["register", &a]);
    assert!(
        field(&out, "offered").starts_with("no:") && private(&out),
        "{out}"
    );
    // the website says so, and the files are what it has
    let out = ok(
        h,
        &hub,
        &["register", &a, "--name", "org/toy", "--from", "hf:org/toy"],
    );
    assert!(field(&out, "compared").starts_with("the same as"), "{out}");
    assert_eq!(field(&out, "license"), "mit");
    assert!(
        field(&out, "offered").starts_with("yes") && !private(&out),
        "{out}"
    );
    // and not if the owner does not want to
    let out = ok(
        h,
        &hub,
        &[
            "register",
            &a,
            "--name",
            "org/toy",
            "--from",
            "hf:org/toy",
            "--private",
        ],
    );
    assert!(
        field(&out, "offered").starts_with("no") && private(&out),
        "{out}"
    );
    // others in its name are told apart
    let b = folder("b", &weights(&[1, 7]));
    let out = ok(
        h,
        &hub,
        &["register", &b, "--from", &format!("hf:org/toy@{COMMIT}")],
    );
    assert!(field(&out, "compared").starts_with("NOT the same"), "{out}");
    assert!(
        private(&out),
        "the licence of another model is not its licence: {out}"
    );
    assert_eq!(store.stats().unwrap().objects, 0, "nothing was copied");
    assert!(ok(h, &hub, &["status"]).contains("registered  b@local"));

    // into a folder of another program, and back out as the only copy
    let there = mine.path().join("models");
    std::fs::create_dir(&there).unwrap();
    let out = ok(h, &hub, &["use", "b", "--in", there.to_str().unwrap()]);
    assert_eq!(
        std::fs::read(there.join("b/model.safetensors")).unwrap(),
        weights(&[1, 7]),
        "{out}"
    );
    let other = tempfile::tempdir().unwrap();
    let got = ok(other.path(), &hub, &["source", "import", "hf:org/toy"]);
    let out = ok(
        other.path(),
        &hub,
        &["use", "org/toy", "--in", there.to_str().unwrap()],
    );
    assert!(out.contains("one copy"), "{out}");
    assert_eq!(
        ws_store::ObjectStore::open(other.path())
            .unwrap()
            .stats()
            .unwrap()
            .objects,
        0
    );
    ok(other.path(), &hub, &["verify", field(&got, "root")]);
}

#[test]
fn the_first_user_of_all_gets_the_model_from_its_place() {
    let hub = hub(&[Repo {
        name: "org/toy",
        base: None,
        files: vec![("model.safetensors", weights(&[1]))],
    }]);
    let home = tempfile::tempdir().unwrap();
    let out = ok(home.path(), &hub, &["pull", "hf:org/toy"]);
    assert!(
        out.contains("no peer of the network answers") && out.contains("bringing it in"),
        "{out}"
    );
    assert!(ok(home.path(), &hub, &["list"]).contains("org/toy"));
    let (good, text) = run(
        home.path(),
        &hub,
        &["pull", "hf:org/toy", "--include", "*Q4*"],
    );
    assert!(
        !good && text.contains("It has model.safetensors"),
        "says what there is: {text}"
    );
    ok(
        home.path(),
        &hub,
        &["pull", "hf:org/toy", "--include", "*del.safe*"],
    );
    // an id says nothing about where to look
    let (good, text) = run(home.path(), &hub, &["pull", &"ab".repeat(32)]);
    assert!(!good && text.contains("--seed"), "{text}");
}

#[test]
fn holding_and_torrents_are_on_until_they_are_turned_off() {
    let hub = serve(HashMap::new(), None, None);
    let home = tempfile::tempdir().unwrap();
    let h = home.path();
    let s = ok(h, &hub, &["settings"]);
    assert!(
        field(&s, "hold").starts_with("20.00 GiB") && field(&s, "torrents").starts_with("on"),
        "{s}"
    );
    assert!(s.contains("address"), "says who sees what: {s}");
    let seed = format!("{}@127.0.0.1:9", "ab".repeat(32));
    assert!(ok(h, &hub, &["settings", "--seed", &seed]).contains(&seed));
    assert!(!run(h, &hub, &["settings", "--seed", "nonsense"]).0);
    assert!(!ok(h, &hub, &["settings", "--seed", "default"]).contains(&seed));
    ok(h, &hub, &["settings", "--torrents", "off"]);
    let s = ok(h, &hub, &["settings", "--hold", "0"]);
    assert!(
        field(&s, "hold").starts_with("0 ") && field(&s, "torrents") == "off",
        "{s}"
    );
}
