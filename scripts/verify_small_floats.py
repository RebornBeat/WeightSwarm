#!/usr/bin/env python3
"""A published FP8 or NVFP4 checkpoint against transformers, whose float weights are decoded here independently of WeightSwarm.

    python3 scripts/verify_small_floats.py target/release/weightswarm Qwen/Qwen3-0.6B-FP8

Downloads the model (about 1 GB) through `weightswarm source import`, so that path is tested as well. Rounding of activations, which
those formats prescribe for GPUs, is left out on both sides: only the weights are compared.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM

BIN, REPO = sys.argv[1:3]
FOUR = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def decoded(t):
    out = {}
    for name in list(t):
        v = t[name]
        if name.endswith("_packed"):
            base, whole = name[:-7], 1 / t[name[:-7] + "_global_scale"].float()
        elif name.endswith(".weight") and v.dtype == torch.uint8:
            base, whole = name, t[name + "_scale_2"].float()
        elif name.endswith(".weight") and v.dtype == torch.float8_e4m3fn:
            s = t[name + "_scale_inv"] if name + "_scale_inv" in t else t[name + "_scale"].reshape(-1, 1)
            s = s.float()
            tall, wide = v.shape[0] // s.shape[0], v.shape[1] // s.shape[1]
            out[name] = v.float() * s.repeat_interleave(tall, 0).repeat_interleave(wide, 1)
            continue
        else:
            if "scale" not in name.rsplit(".", 1)[-1]:
                out[name] = v.float()
            continue
        codes = torch.stack([v & 15, v >> 4], -1).reshape(v.shape[0], -1).long()
        out[base] = FOUR[codes] * t[base + "_scale"].float().repeat_interleave(16, 1) * whole
    return out


with tempfile.TemporaryDirectory() as tmp:
    run = lambda *a: subprocess.run([BIN, "--home", f"{tmp}/store", *a], check=True, text=True, capture_output=True).stdout
    run("source", "import", f"hf:{REPO}")
    run("export", REPO, f"{tmp}/model")
    d = Path(tmp) / "model"
    weights = {}
    for f in sorted(d.glob("*.safetensors")):
        weights.update(load_file(f))
    cfg = AutoConfig.from_pretrained(d)
    if hasattr(cfg, "quantization_config"):
        del cfg.quantization_config
    with torch.device("meta"):  # no memory for weights that are replaced at once
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()
    model.model.rotary_emb = type(model.model.rotary_emb)(cfg)
    missing, unexpected = model.load_state_dict(decoded(weights), strict=False, assign=True)
    del weights
    assert not unexpected and all("lm_head" in m or "rotary" in m for m in missing), (missing, unexpected)
    model.tie_weights()
    tokens = [785, 6722, 315, 9625, 374, 12095, 13, 576, 6722, 315, 9856, 374]
    with torch.no_grad():
        top = model(torch.tensor([tokens])).logits[0, -1].topk(10)
    del model
    expect = Path(tmp) / "expect.json"
    expect.write_text(json.dumps({"top": [[int(i), float(x)] for x, i in zip(top.values, top.indices)]}))
    print(run("check", REPO, "--tokens", ",".join(map(str, tokens)), "--expect", str(expect)))
    print(run("run", REPO, "--prompt", "The capital of France is", "--max-new", "12", "--temperature", "0"))
