#!/usr/bin/env python3
"""Verify GLM-5 (sparse latent attention) and GLM-5.4 (the same with a block of layers that runs several times) against
transformers on tiny random checkpoints, through scripts/verify_tiny.py. No real GLM weights are involved.

GLM-5.4 needs a transformers with `glm_loop`. While that is an open pull request (huggingface/transformers#52355), check the
branch out and put it first:

    PYTHONPATH=/path/to/transformers/src python3 scripts/verify_glm.py [--weightswarm target/release/weightswarm]
"""
import argparse, json, os, shutil, subprocess, sys, tempfile

ap = argparse.ArgumentParser()
ap.add_argument("--weightswarm", default="target/release/weightswarm")
ap.add_argument("--only", default="")
a = ap.parse_args()
import torch
from safetensors.torch import load_file, save_file
from transformers import GlmMoeDsaConfig, GlmMoeDsaForCausalLM

SMALL = dict(vocab_size=300, hidden_size=64, intermediate_size=128, moe_intermediate_size=32, num_attention_heads=4, num_key_value_heads=4,
             qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16, kv_lora_rank=24, q_lora_rank=20, n_routed_experts=8, num_experts_per_tok=2,
             n_shared_experts=1, n_group=1, topk_group=1, max_position_embeddings=512, index_n_heads=32, index_head_dim=16,  # few heads give ties at score 0, which torch breaks arbitrarily
            
             first_k_dense_replace=2, routed_scaling_factor=2.5, eos_token_id=1, pad_token_id=0)
F, S = "full", "shared"
FIVE = dict(num_hidden_layers=5)
LOOP = dict(num_hidden_layers=8, loop_prelude_layers=3, loop_layers=3, loop_coda_layers=2, indexer_types=[F, F, F, S, F, S, S, F], num_nextn_predict_layers=0,
            rope_parameters={"rope_theta": 10000.0, "rope_type": "default", "mrope_section": [1, 1, 2]})
CASES = {
    "glm-5, everything attended": ("five", dict(FIVE, index_topk=512)),
    "glm-5, 7 positions chosen": ("five", dict(FIVE, index_topk=7)),
    "glm-5, choices shared between layers": ("five", dict(FIVE, index_topk=5, indexer_types=[F, S, F, S, S])),
    "glm-5.4, everything attended": ("loop", dict(LOOP, index_topk=512, loop_swa_window=512)),
    "glm-5.4, short window": ("loop", dict(LOOP, index_topk=512, loop_swa_window=5)),
    "glm-5.4, 7 positions chosen, short window": ("loop", dict(LOOP, index_topk=7, loop_swa_window=5)),
    "glm-5.4, three rounds": ("loop", dict(LOOP, index_topk=9, loop_swa_window=4, loop_cycles=3)),
    "glm-5.4, 8-bit floats with power-of-two scales": ("fp8", dict(LOOP, index_topk=7, loop_swa_window=5)),
}


def e4m3_table():
    t = []
    for b in range(256):
        s, e, m = (-1.0 if b >> 7 else 1.0), b >> 3 & 15, b & 7
        t.append(float("nan") if b & 127 == 127 else s * (m / 8 * 2**-6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)))
    return torch.tensor(t)


def to_mxfp8(d, out):
    """Rewrites the matrices of checkpoint `d` in place as the values MXFP8 can hold, and writes the MXFP8 form to `out`."""
    table, w = e4m3_table(), load_file(os.path.join(d, "model.safetensors"))
    finite = table.nan_to_num(1e9)
    packed, n = {}, 0
    for k, v in w.items():
        if not k.endswith("_proj.weight") or v.ndim != 2 or "indexer" in k or v.shape[1] % 8:
            packed[k] = v
            continue
        wide = 8  # the published files use 32; rows here are short
        b = v.reshape(v.shape[0], -1, wide)
        exp = torch.floor(torch.log2(b.abs().amax(-1).clamp_min(1e-30))) - 6
        scale = torch.exp2(exp)
        codes = ((b / scale[..., None])[..., None] - finite).abs().argmin(-1)
        w[k] = (table[codes] * scale[..., None]).reshape(v.shape).contiguous()
        packed[k], packed[k + "_scale_inv"] = codes.reshape(v.shape).to(torch.uint8), (exp + 127).to(torch.uint8)
        n += 1
    assert n > 20
    save_file(w, os.path.join(d, "model.safetensors"), metadata={"format": "pt"})
    shutil.copy(os.path.join(d, "config.json"), out)
    # torch has no writer for this dtype: save the codes as U8 and correct the header
    p = os.path.join(out, "model.safetensors")
    save_file(packed, p, metadata={"format": "pt"})
    raw = open(p, "rb").read()
    size = int.from_bytes(raw[:8], "little")
    head = json.loads(raw[8 : 8 + size])
    for k in head:
        if k + "_scale_inv" in head:
            head[k]["dtype"] = "F8_E4M3"
    h = json.dumps(head).encode()
    h += b" " * (-len(h) % 8)
    open(p, "wb").write(len(h).to_bytes(8, "little") + h + raw[8 + size :])


ok = True
for name, (kind, kw) in CASES.items():
    if a.only not in name:
        continue
    torch.manual_seed(5)
    if kind == "five":
        m = GlmMoeDsaForCausalLM(GlmMoeDsaConfig(**{**SMALL, **kw}))
    else:
        from transformers import GlmLoopForCausalLM, GlmLoopTextConfig

        m = GlmLoopForCausalLM(GlmLoopTextConfig(**{**SMALL, **kw}))
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        for n, b in m.named_buffers():
            if n.endswith("e_score_correction_bias"):
                b.copy_(torch.randn_like(b) * 0.05)
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as packed:
        m.save_pretrained(d)
        print(f"== {name}", flush=True)
        more = []
        if kind == "fp8":
            to_mxfp8(d, packed)
            more = ["--import-from", packed]
        ok &= subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "verify_tiny.py"), d, "--weightswarm", a.weightswarm, *more]).returncode == 0
print("ok" if ok else "FAILED")
sys.exit(0 if ok else 1)
