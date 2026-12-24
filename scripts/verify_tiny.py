#!/usr/bin/env python3
"""Verify a model *architecture* with a tiny randomly-initialised checkpoint.

Hugging Face and community members publish few-megabyte random-weight checkpoints of nearly every
architecture (`yujiepan/*-tiny-random`, `hf-internal-testing/tiny-random-*`, …). Their weights are
meaningless but their forward pass is exactly the architecture's, so comparing logits with
transformers proves the implementation without downloading a real model.

    HF_TOKEN=... python3 scripts/verify_tiny.py REPO [--weightswarm PATH] [--tolerance 0.001]

Downloads to a temporary directory (deleted afterwards), imports into a throwaway WeightSwarm home,
compares the last-position top-10 logits on three random token sequences (two lengths, one longer
than any sliding window in the config).
"""
import argparse, json, os, random, shutil, subprocess, sys, tempfile

ap = argparse.ArgumentParser()
ap.add_argument("repo")
ap.add_argument("--weightswarm", default="target/release/weightswarm")
ap.add_argument("--tolerance", type=float, default=0.001)
ap.add_argument("--revision", default=None)
ap.add_argument("--relative", type=float, default=2e-4, help="largest difference as a share of the logits' spread")
ap.add_argument("--import-from", help="WeightSwarm reads this directory instead (the same weights in another storage format)")
a = ap.parse_args()

import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModelForCausalLM

work = tempfile.mkdtemp(prefix="wstiny-")
try:
    if os.path.isdir(a.repo):  # a local checkpoint directory (e.g. a random-init variant saved by the caller)
        d = os.path.join(work, "model")
        shutil.copytree(a.repo, d)
    else:
        d = snapshot_download(a.repo, local_dir=os.path.join(work, "model"), revision=a.revision, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    if not any(f.endswith(".safetensors") for f in os.listdir(d)):
        sys.exit(f"{a.repo}: no safetensors in the repo (only .bin?) — skipped")
    cfg = AutoConfig.from_pretrained(d)
    model = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
    vocab = model.get_output_embeddings().weight.shape[0]
    home = os.path.join(work, "home")
    ws = [a.weightswarm, "--home", home]
    run = lambda *x: subprocess.run(ws + list(x), capture_output=True, text=True)
    imp = run("import", a.import_from or d, "--name", "m", "--revision", "r1")
    if imp.returncode:
        sys.exit(f"{a.repo}: import failed: {imp.stderr.strip()}")
    window = getattr(cfg, "sliding_window", None) or getattr(getattr(cfg, "text_config", cfg), "sliding_window", None) or 0
    rng = random.Random(7)
    worst, ok = 0.0, True
    for n in (6, 23, max(40, min(window + 9, 300)) if window else 40):
        ids = [rng.randrange(1, min(vocab, 2000)) for _ in range(n)]
        with torch.no_grad():
            lg = model(torch.tensor([ids])).logits[0, -1]
        top = lg.topk(10)
        spread = float(lg.max() - lg.min())
        tol = max(1e-6, min(a.tolerance, a.relative * spread))  # relative: random weights give small logits
        exp = os.path.join(work, "e.json")
        json.dump({"top": [[int(i), float(v)] for v, i in zip(top.values, top.indices)]}, open(exp, "w"))
        r = run("check", "m", "--tokens", ",".join(map(str, ids)), "--expect", exp, "--tolerance", str(tol), "--heads", str(getattr(cfg, "num_attention_heads", 0) or 1))
        line = next((l for l in r.stdout.splitlines() if l.startswith("compared")), (r.stderr.strip() or r.stdout.strip())[-300:])
        print(f"  {n:>3} tokens (logit spread {spread:.3f}, tolerance {tol:.1e}): {line}")
        ok &= r.returncode == 0
    print(f"{a.repo} [{cfg.model_type}]:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
finally:
    shutil.rmtree(work, ignore_errors=True)
