#!/usr/bin/env python3
"""Verify BitNet support against transformers on tiny random checkpoints.

Three ways such a model is stored: plain floats (no quantization); float weights that are rounded to -1, 0, +1 at load
("online"); and two-bit packed weights with a `weight_scale` that multiplies (`autobitlinear`, as microsoft/bitnet-b1.58-2B-4T)
or divides (`bitlinear`) the product. Needs transformers, torch and accelerate.

    python3 scripts/verify_bitnet.py [--weightswarm target/debug/weightswarm]
"""
import argparse, json, os, shutil, subprocess, sys, tempfile

ap = argparse.ArgumentParser()
ap.add_argument("--weightswarm", default="target/release/weightswarm")
a = ap.parse_args()
import torch
from safetensors.torch import load_file, save_file
from transformers import BitNetConfig, BitNetForCausalLM

# These models round their inputs to int8 inside every layer, so a last-bit difference can move one value by a whole unit:
# transformers' own three ways to run the same weights differ from each other by up to 0.006 here (of a spread of 2.3).
RELATIVE = "5e-3"
work = tempfile.mkdtemp(prefix="wsbit-")
ok = True
try:
    for name, quant in [
        ("plain", None),
        ("online", {"linear_class": "autobitlinear", "quantization_mode": "online"}),
        ("packed", {"linear_class": "autobitlinear", "quantization_mode": "offline"}),
        ("packed_divide", {"linear_class": "bitlinear", "quantization_mode": "offline"}),
    ]:
        torch.manual_seed(11)
        cfg = BitNetConfig(vocab_size=300, hidden_size=64, intermediate_size=160, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                           bos_token_id=1, eos_token_id=2, max_position_embeddings=256)
        m = BitNetForCausalLM(cfg)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        d = os.path.join(work, name)
        m.save_pretrained(d, safe_serialization=True)
        if quant:
            f = os.path.join(d, "model.safetensors")
            t = load_file(f)
            if name != "online":
                for k in [k for k in t if k.endswith("_proj.weight")]:
                    w = t[k]
                    s = w.abs().mean().clamp(min=1e-5)
                    q = ((w / s).round().clamp(-1, 1) + 1).to(torch.uint8)
                    n = q.shape[0] // 4
                    t[k] = q[:n] | q[n:2 * n] << 2 | q[2 * n:3 * n] << 4 | q[3 * n:] << 6
                    t[k + "_scale"] = (1 / s if name == "packed_divide" else s).reshape(1)
            save_file(t, f, {"format": "pt"})
            c = json.load(open(os.path.join(d, "config.json")))
            c["quantization_config"] = {"quant_method": "bitnet", "modules_to_not_convert": None, **quant}
            json.dump(c, open(os.path.join(d, "config.json"), "w"))
        r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "verify_tiny.py"), d, "--weightswarm", a.weightswarm, "--relative", RELATIVE if quant else "2e-4", "--tolerance", "0.01"])
        ok &= r.returncode == 0
finally:
    shutil.rmtree(work, ignore_errors=True)
sys.exit(0 if ok else 1)
