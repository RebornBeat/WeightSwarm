#!/usr/bin/env python3
"""Verify Mamba and Mamba-2 support against transformers.

Builds tiny random Hugging Face checkpoints in three configurations of each (Mamba: defaults; biases on with conv bias
off and kernel 3; explicit dt rank, expand 3, untied head. Mamba-2: one group; two groups with biases and kernel 3;
four groups, untied, no conv bias) and compares WeightSwarm's logits with transformers through scripts/verify_tiny.py.
Needs transformers + torch in the active environment.

    python3 scripts/verify_mamba.py [--weightswarm target/debug/weightswarm]
"""
import argparse, os, shutil, subprocess, sys, tempfile

ap = argparse.ArgumentParser()
ap.add_argument("--weightswarm", default="target/release/weightswarm")
a = ap.parse_args()
import torch
from transformers import Mamba2Config, Mamba2ForCausalLM, MambaConfig, MambaForCausalLM

CASES = [{}, {"use_bias": True, "use_conv_bias": False, "conv_kernel": 3}, {"time_step_rank": 5, "expand": 3, "tie_word_embeddings": False}]
CASES2 = [
    {"num_heads": 4, "head_dim": 16, "n_groups": 1},
    {"num_heads": 8, "head_dim": 8, "n_groups": 2, "conv_kernel": 3, "use_bias": True},
    {"num_heads": 4, "head_dim": 16, "n_groups": 4, "tie_word_embeddings": False, "use_conv_bias": False},
]
work = tempfile.mkdtemp(prefix="wsmamba-")
ok = True
try:
    for i, kw in enumerate(CASES):
        torch.manual_seed(3)
        m = MambaForCausalLM(MambaConfig(vocab_size=300, hidden_size=32, state_size=8, num_hidden_layers=3, **kw))
        with torch.no_grad():
            for n, p in m.named_parameters():
                if not (n.endswith("A_log") or n.endswith(".D")):
                    p.add_(torch.randn_like(p) * 0.05)
        d = os.path.join(work, f"m{i}")
        m.save_pretrained(d, safe_serialization=True)
        r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "verify_tiny.py"), d, "--weightswarm", a.weightswarm])
        ok &= r.returncode == 0
    for i, kw in enumerate(CASES2):
        torch.manual_seed(5)
        m = Mamba2ForCausalLM(Mamba2Config(vocab_size=300, hidden_size=32, state_size=8, num_hidden_layers=3, expand=2, chunk_size=8, **kw))
        with torch.no_grad():
            for n, p in m.named_parameters():
                if not (n.endswith("A_log") or n.endswith(".D")):
                    p.add_(torch.randn_like(p) * 0.05)
        d = os.path.join(work, f"v2_{i}")
        m.save_pretrained(d, safe_serialization=True)
        r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "verify_tiny.py"), d, "--weightswarm", a.weightswarm])
        ok &= r.returncode == 0
finally:
    shutil.rmtree(work, ignore_errors=True)
sys.exit(0 if ok else 1)
