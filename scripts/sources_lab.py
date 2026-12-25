#!/usr/bin/env python3
"""A model's way from its place of origin through the swarm to the engine, with the origin switched off on the way.

    python3 scripts/sources_lab.py target/suite/weightswarm MODEL_DIR

MODEL_DIR holds a real model as downloaded from Hugging Face (config.json, *.safetensors, tokenizer). A stand-in for huggingface.co
serves it on this machine; every step uses the program as a user would. Exits with an error at the first thing that is not as it
should be.
"""
import hashlib
import http.server
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

BIN, SRC = str(Path(sys.argv[1]).resolve()), Path(sys.argv[2]).resolve()
REPO, COMMIT = "Lab/Model", "12fd25f77366fa6b3b4b768ec3050bf629380bac"
PROMPT = ["--prompt", "The capital of France is", "--max-new", "12", "--temperature", "0"]
tmp = Path(tempfile.mkdtemp(prefix="sources-lab-"))
files = {p.name: p for p in SRC.iterdir() if p.is_file() and not p.name.startswith(".")}
size = sum(p.stat().st_size for p in files.values())


class Origin(http.server.BaseHTTPRequestHandler):
    up, left, sent = True, None, 0
    listing = {
        "sha": COMMIT, "gated": False, "cardData": {"license": "apache-2.0"}, "tags": [],
        "siblings": [{"rfilename": n, "size": p.stat().st_size, "blobId": "0" * 40,
                      "lfs": {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "size": p.stat().st_size}}
                     for n, p in files.items()],
    }

    def do_GET(self):
        path = self.path.split("?")[0]
        if not Origin.up:
            self.close_connection = True
            return
        if path.startswith(f"/api/models/{REPO}/revision/"):
            return self.answer(json.dumps(self.listing).encode())
        name = path.removeprefix(f"/{REPO}/resolve/{COMMIT}/")
        if name not in files:
            return self.answer(b"", 404)
        total = files[name].stat().st_size
        a, b = self.headers["Range"].removeprefix("bytes=").split("-")
        a, b = int(a), min(int(b or total - 1), total - 1)
        with open(files[name], "rb") as f:
            f.seek(a)
            body = f.read(b + 1 - a)
        if Origin.left is not None:
            if len(body) > Origin.left:
                Origin.up = False
                self.close_connection = True
                return
            Origin.left -= len(body)
        Origin.sent += len(body)
        self.answer(body, 206, {"Content-Range": f"bytes {a}-{b}/{total}"})

    def answer(self, body, code=200, extra={}):
        self.send_response(code)
        for k, v in {"Content-Length": len(body), **extra}.items():
            self.send_header(k, str(v))
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            pass

    def log_message(self, *a):
        pass


site = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Origin)
threading.Thread(target=site.serve_forever, daemon=True).start()
env = {**os.environ, "HF_ENDPOINT": f"http://127.0.0.1:{site.server_port}", "PIRATEFACE_ENDPOINT": "http://127.0.0.1:1", "WEIGHTSWARM_NO_BT": "1", "WEIGHTSWARM_SEEDS": "none"}
nodes = {}


def run(home, *args, ok=True):
    t = time.time()
    p = subprocess.run([BIN, "--home", str(tmp / home), *args], capture_output=True, text=True, env=env, timeout=900)
    out = p.stdout + p.stderr
    if ok != (p.returncode == 0):
        sys.exit(f"{home}: {' '.join(args)}\nexpected {'success' if ok else 'failure'}:\n{out}")
    return out, time.time() - t


def node(home, *extra):
    seeds = [x for c in nodes.values() for x in ("--seed", c[1])][:6]
    p = subprocess.Popen([BIN, "--home", str(tmp / home), "node", "--listen", "127.0.0.1:0", *seeds, *extra],
                         stdout=subprocess.PIPE, stderr=open(tmp / f"{home}.log", "w"), text=True, env=env)
    where = None
    for line in p.stdout:
        if line.startswith("listening"):
            where = line.split()[1]
        if line.startswith("joined"):
            break
    threading.Thread(target=p.stdout.read, daemon=True).start()
    nodes[home] = (p, where)


def seeds():
    return [x for c in nodes.values() for x in ("--seed", c[1])]


def stop(home):
    p, _ = nodes.pop(home)
    p.terminate()
    p.wait(20)


def check(what, good, detail=""):
    print(("ok    " if good else "WRONG ") + what)
    if not good:
        sys.exit(str(detail))


def text(home):
    out = run(home, "run", REPO, *PROMPT)[0]
    said = [l for l in out.splitlines() if "France" in l]
    return said[0] if said else sys.exit(f"no text from the engine:\n{out}")


try:
    node("hub")
    out, t = run("a", "pull", f"hf:{REPO}", *seeds())
    check(f"first: nobody has it, brought in from the origin ({t:.0f} s)", "nobody has it yet" in out and "match the hashes" in out, out)
    root = re.search(r"^root\s+(\w{64})", out, re.M)[1]
    first = text("a")
    node("a")
    time.sleep(3)

    before = Origin.sent
    out, t = run("b", "pull", f"hf:{REPO}", *seeds())
    check(f"second: found in the swarm by the origin's name, compared with the origin's hashes ({t:.0f} s)", root in out and "match the hashes" in out, out)
    check("and none of it was read from the origin", Origin.sent == before and "comes from 0 B" in out, out)
    node("b")

    # a third node starts from the origin's bytes too, and the origin dies when half of the model has been sent
    Origin.left = size // 2
    stop("a"), stop("b")
    out, t = run("c", "source", "import", f"hf:{REPO}", ok=False)
    check("the origin dies half way through an import: an error, and no model that looks whole", not Origin.up and "no models" in run("c", "list")[0], out)
    node("a"), node("b")
    time.sleep(3)

    out, _ = run("c", "pull", f"hf:{REPO}", *seeds(), ok=False)
    check("origin gone, two strangers name the package: too few to believe", "too few to believe" in out, out)
    key = json.loads((tmp / "a" / "sources.json").read_text())["trusted"][0]
    run("c", "source", "trust", key)
    out, t = run("c", "pull", f"hf:{REPO}", *seeds())
    print("     ", next(l for l in out.splitlines() if l.startswith("downloaded")))
    check(f"with one of them trusted: fetched by the origin's name without the origin ({t:.0f} s)", root in out and "WARNING" not in out, out)
    check("the engine writes the same from it", text("c") == first, (first, text("c")))
    print(f"      {first!r}")

    out, _ = run("d", "pull", root, *seeds())
    check("by its id, without believing anybody", "now seeds the model" in out, out)

    out, _ = run("e", "rescue", "--budget", "2GB", "--keep-free", "1GB", "--copies", "5", *seeds())
    check("rescue finds it, sees too few copies, and holds one", f"holding     {REPO}" in out, out)
    held = json.loads((tmp / "e" / "holds.json").read_text())
    check("what is held is written down", list(held) == [root] and held[root]["whole"], held)
    node("e")
    for h in ("a", "b"):
        stop(h)
    out, _ = run("f", "pull", root, *seeds())
    check("the first two nodes are gone too: still there", "now seeds the model" in out, out)
    check("and still the same model", text("f") == first)
    print("ok")
finally:
    for h in list(nodes):
        stop(h)
    subprocess.run(["rm", "-rf", str(tmp)])
