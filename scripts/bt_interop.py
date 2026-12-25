#!/usr/bin/env python3
"""WeightSwarm and libtorrent (the library most BitTorrent clients use) exchanging a model over loopback, in both directions, with
a stand-in for pirateface.co and nothing else on the network.

    pip install libtorrent
    python3 scripts/bt_interop.py target/suite/weightswarm

1. libtorrent seeds; WeightSwarm imports from the stand-in site, gets the files from the peer, and the package has the same id as the
   same files imported from disk.
2. The peer lacks one file: it is read from the site's address instead.
3. The site lies about a hash: nothing is stored.
4. WeightSwarm seeds from its store; libtorrent downloads and gets identical files.
5. A node with a rescue budget asks the site what to hold, fetches that file, and gives it to libtorrent by itself.
"""
import hashlib
import http.server
import json
import os
import random
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import warnings
from pathlib import Path

import libtorrent as lt

warnings.filterwarnings("ignore", category=DeprecationWarning)  # libtorrent 2.1 renames; 2.0 has only the old names
BIN = str(Path(sys.argv[1]).resolve())
REPO, COMMIT = "lab/tiny", "ab" * 20


def run(home, *args, ok=True, env=None):
    p = subprocess.run([BIN, "--home", str(home), *args], capture_output=True, text=True, env=env, timeout=180)
    if ok and p.returncode:
        sys.exit(f"{args} failed:\n{p.stdout}{p.stderr}")
    return p.stdout + p.stderr


def field(text, name):
    return next(l[len(name):].strip() for l in text.splitlines() if l.startswith(name))


def session():
    return lt.session({
        "listen_interfaces": "127.0.0.1:0", "enable_dht": False, "enable_lsd": False, "enable_upnp": False,
        "enable_natpmp": False, "allow_multiple_connections_per_ip": True,
    })


def safetensors(path, seed):
    r = random.Random(seed)
    a, b = r.randbytes(4_000_000), r.randbytes(1_000_000)
    head = json.dumps({
        "model.a": {"dtype": "F32", "shape": [1000, 1000], "data_offsets": [0, len(a)]},
        "model.b": {"dtype": "F32", "shape": [250_000], "data_offsets": [len(a), len(a) + len(b)]},
    }).encode()
    path.write_bytes(len(head).to_bytes(8, "little") + head + a + b)


tmp = Path(tempfile.mkdtemp(prefix="bt-interop-"))
src = tmp / "src"
src.mkdir()
safetensors(src / "model.safetensors", 1)
(src / "config.json").write_text('{"model_type":"llama"}')
(src / "README.md").write_text("---\nlicense: mit\n---\n# tiny\n")

# the package as it is when imported from disk, and its torrent
base = field(run(tmp / "disk", "import", str(src), "--name", REPO, "--copy"), "root")
torrent = tmp / "t.torrent"
print("packing   ", field(run(tmp / "disk", "source", "torrent", REPO, "-o", str(torrent)), "info hash"))
ti = lt.torrent_info(str(torrent))
assert ti.info_hashes().has_v1() and ti.info_hashes().has_v2(), "a hybrid torrent"
infohash = str(ti.info_hashes().v1)

listing = {
    "repoId": REPO, "revision": COMMIT, "seeders": 1, "leechers": 0, "hf": False, "infohash": infohash,
    "files": [{"path": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(src.iterdir())],
}
served = []
lt_files = [{"path": ti.files().file_path(i).split("/", 1)[1], "file_root": str(ti.files().root(i)),
             "size_bytes": ti.files().file_size(i), "seeders": 0}
            for i in range(ti.num_files()) if not ti.files().file_flags(i) & lt.file_storage.flag_pad_file]


class Site(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        ws = f"/api/ws/{REPO}/{COMMIT}/"
        if u.path == "/api/torrents" and urllib.parse.parse_qs(u.query).get("repo") == [REPO]:
            return self.answer(json.dumps(listing).encode())
        if u.path == f"/api/torrents/{infohash}.torrent":
            return self.answer(torrent.read_bytes())
        if u.path.startswith(ws):
            served.append(u.path[len(ws):])
            data = (src / u.path[len(ws):]).read_bytes()
            a, b = (self.headers["Range"] or "bytes=0-").removeprefix("bytes=").split("-")
            a, b = int(a), min(int(b or len(data) - 1), len(data) - 1)
            return self.answer(data[a:b + 1], 206, {"Content-Range": f"bytes {a}-{b}/{len(data)}"})
        self.answer(b"", 404)

    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        f = next(t for t in lt_files if t["path"] == "model.safetensors")
        models = [] if f["file_root"] in asked["holding"] else [{
            "repo_id": REPO, "infohash": infohash, "selected_bytes": f["size_bytes"], "min_seeders": 0, "reason": "endangered",
            "files": [f]}]
        self.answer(json.dumps({"models": models if self.path == "/api/smart-seed/plan" else []}).encode())

    def answer(self, body, code=200, extra={}):
        self.send_response(code)
        for k, v in {"Content-Length": len(body), **extra}.items():
            self.send_header(k, str(v))
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            pass  # who wants only the beginning of a file hangs up

    def log_message(self, *a):
        pass


site = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
threading.Thread(target=site.serve_forever, daemon=True).start()
here = f"http://127.0.0.1:{site.server_port}"
env = {**os.environ, "WEIGHTSWARM_SEEDS": "none", "PIRATEFACE_ENDPOINT": here, "HF_ENDPOINT": here}


def seed_with_libtorrent(folder):
    s = session()
    p = lt.add_torrent_params()
    p.ti, p.save_path = ti, str(folder.parent)
    # the torrent's own folder name points at the files
    link = folder.parent / ti.name()
    if not link.exists():
        link.symlink_to(folder, target_is_directory=True)
    h = s.add_torrent(p)
    while h.status().state in (lt.torrent_status.checking_files, lt.torrent_status.checking_resume_data):
        time.sleep(0.05)
    time.sleep(0.3)
    return s, h


def import_from_site(home, peer, ok=True):
    return run(home, "source", "import", f"pf:{REPO}", "--bt-peer", peer, "--bt-closed", "--patience", "6", ok=ok, env=env)


s, h = seed_with_libtorrent(src)
out = import_from_site(tmp / "one", f"127.0.0.1:{s.listen_port()}")
assert field(out, "root") == base, out
assert field(out, "from web") == "0 B" and not served, (out, served)
assert field(out, "license") == "mit" or "mit" in run(tmp / "one", "show", REPO), out
print("1. from a libtorrent peer: same package, nothing read from the site")
del s

part = tmp / "part"
(part / "src").mkdir(parents=True)
(part / "src" / "model.safetensors").write_bytes((src / "model.safetensors").read_bytes())
s, h = seed_with_libtorrent(part / "src")
out = import_from_site(tmp / "two", f"127.0.0.1:{s.listen_port()}")
assert field(out, "root") == base and set(served) == {"config.json", "README.md"}, (out, served)
print("2. a peer without all files: the rest from the site's address, same package")

good = listing["files"][0]["sha256"]
listing["files"][0]["sha256"] = "0" * 64
out = import_from_site(tmp / "three", f"127.0.0.1:{s.listen_port()}", ok=False)
assert "SHA-256" in out and "no models" in run(tmp / "three", "list"), out
listing["files"][0]["sha256"] = good
print("3. a wrong hash in the listing: refused, nothing stored")
del s

p = subprocess.Popen(
    [BIN, "--home", str(tmp / "one"), "source", "seed", "--bt-listen", "127.0.0.1:0", "--bt-closed"],
    stdout=subprocess.PIPE, text=True, env=env)
port = None
for line in p.stdout:
    if line.startswith("listening"):
        port = int(line.rsplit(":", 1)[1])
    if line.startswith("peers and"):
        break


def libtorrent_gets(port, names, where):
    """Whether libtorrent gets these files from the peer at `port`."""
    s = session()
    a = lt.add_torrent_params()
    a.ti, a.save_path = lt.torrent_info(str(torrent)), str(tmp / where)
    fs = a.ti.files()
    a.file_priorities = [4 if fs.file_path(i).split("/", 1)[1] in names else 0 for i in range(a.ti.num_files())]
    h = s.add_torrent(a)
    end = time.time() + 90
    while not h.status().is_finished and time.time() < end:
        if not h.status().num_peers:
            h.connect_peer(("127.0.0.1", port))
        time.sleep(0.5)
    assert h.status().is_finished, h.status().progress
    for n in names:
        assert (tmp / where / ti.name() / n).read_bytes() == (src / n).read_bytes(), n


libtorrent_gets(port, [f.name for f in src.iterdir()], "down")
p.terminate()
print("4. given from the WeightSwarm store to libtorrent: identical files")

with socket.socket() as probe:
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
p = subprocess.Popen(
    [BIN, "--home", str(tmp / "node"), "node", "--listen", "127.0.0.1:0", "--rescue", "1GB", "--rescue-keep-free", "1GB",
     "--rescue-pirateface", "--bt-listen", f"127.0.0.1:{port}", "--bt-closed", "--rescue-minutes", "1"],
    stdout=subprocess.DEVNULL, stderr=open(tmp / "node.log", "w"), env=env)
end = time.time() + 120
while not (tmp / "node" / "holds.json").exists() and time.time() < end:
    time.sleep(0.5)
time.sleep(5)  # libtorrent gives up on a peer that does not know the torrent yet
libtorrent_gets(port, ["model.safetensors"], "down2")
held = json.loads((tmp / "node" / "holds.json").read_text())
assert [h["from"] for h in held.values()] == ["pirateface"], held
p.terminate()
print("5. a node holds what the site asks for and gives it on")
print("ok")
