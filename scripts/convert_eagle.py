#!/usr/bin/env python3
"""Convert an EAGLE-1 draft checkpoint (pytorch_model.bin, e.g. yuhuili/EAGLE-Vicuna-7B-v1.3) to a safetensors file that
`weightswarm --eagle` reads. The pickle is opened with weights_only=True, so it cannot execute code; the embedding the
checkpoint carries is dropped (the draft uses the main model's own embedding and output head).

usage: convert_eagle.py pytorch_model.bin out_dir
"""
import sys, os, torch
from safetensors.torch import save_file

src, out = sys.argv[1], sys.argv[2]
sd = torch.load(src, map_location="cpu", weights_only=True)
keep = {k: v.contiguous() for k, v in sd.items() if k != "embed_tokens.weight"}
need = {"fc.weight", "fc.bias", "layers.0.self_attn.q_proj.weight", "layers.0.mlp.down_proj.weight"}
missing = need - keep.keys()
if missing:
    sys.exit(f"not an EAGLE-1 draft checkpoint, missing {sorted(missing)}")
os.makedirs(out, exist_ok=True)
save_file(keep, os.path.join(out, "model.safetensors"))
print(f"wrote {len(keep)} tensors to {out}/model.safetensors")
