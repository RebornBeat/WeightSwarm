#!/usr/bin/env python3
"""Compare WeightSwarm with transformers on one GGUF file.

transformers dequantises GGUF tensors with the `gguf` package (ggml's reference layouts), so
its logits are the ground truth for what a K-quant / Q-format file *means*. WeightSwarm decodes
the same bytes with its own readers and must agree.

    python3 scripts/verify_gguf.py DIR FILE.gguf [--weightswarm PATH]
"""
import argparse, json, os, shutil, subprocess, sys, tempfile
ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("gguf")
ap.add_argument("--weightswarm", default="target/release/weightswarm")
ap.add_argument("--prompt", default="The capital of France is")
ap.add_argument("--tolerance", type=float, default=0.02)
a = ap.parse_args()
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
home = tempfile.mkdtemp(prefix="wsgguf-")
ws = [a.weightswarm, "--home", home]
run = lambda *x: subprocess.run(ws + list(x), capture_output=True, text=True)
if run("import", a.dir, "--name", "m", "--revision", "r1").returncode:
    sys.exit("import failed")
tok = AutoTokenizer.from_pretrained(a.dir, gguf_file=a.gguf)
model = AutoModelForCausalLM.from_pretrained(a.dir, gguf_file=a.gguf, dtype=torch.float32).eval()
ids = tok(a.prompt, return_tensors="pt").input_ids
with torch.no_grad():
    lg = model(ids).logits[0, -1]
top = lg.topk(10)
exp = os.path.join(home, "e.json")
json.dump({"top": [[int(i), float(v)] for v, i in zip(top.values, top.indices)]}, open(exp, "w"))
chk = run("check", "m", "--tokens", ",".join(map(str, ids[0].tolist())), "--expect", exp, "--tolerance", str(a.tolerance))
line = next((l for l in chk.stdout.splitlines() if l.startswith("compared")), chk.stderr.strip()[-300:])
mine = run("tokenize", "m", "--text", a.prompt, "--bos")
ours = json.loads(mine.stdout or "null")
# transformers rebuilds a tokenizer from the GGUF tables and is known to segment some SentencePiece
# vocabularies differently from the original tokenizer.json, so the ids are reported, not required to match
print(f"{a.gguf}: {line}")
print("   our prompt ids:", ours, "| transformers-from-GGUF ids:", ids[0].tolist())
shutil.rmtree(home, ignore_errors=True)
sys.exit(0 if chk.returncode == 0 else 1)
