#!/usr/bin/env python3
"""Verify families that are variations of the usual decoder against transformers on tiny random checkpoints, through
scripts/verify_tiny.py. No real weights are involved.

    python3 scripts/verify_families.py [--weightswarm target/release/weightswarm] [--only glm4]
"""
import argparse, os, subprocess, sys, tempfile

ap = argparse.ArgumentParser()
ap.add_argument("--weightswarm", default="target/release/weightswarm")
ap.add_argument("--only", default="", help="cases whose name contains this")
a = ap.parse_args()
import torch
from transformers import AutoConfig, AutoModelForCausalLM

BASE = dict(vocab_size=300, hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=512, bos_token_id=1, eos_token_id=2, pad_token_id=0)
MOE = dict(moe_intermediate_size=32, n_routed_experts=8, num_experts_per_tok=2, n_shared_experts=1, first_k_dense_replace=1, routed_scaling_factor=1.5)
LATENT = dict(MOE, num_key_value_heads=4, qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16, kv_lora_rank=24, q_lora_rank=20)
S, F = "sliding_attention", "full_attention"
YARN = {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0, "original_max_position_embeddings": 16, "beta_fast": 32.0, "beta_slow": 1.0}
CASES = {
    "glm": ("glm", dict(head_dim=16, attention_bias=True)),
    "glm4": ("glm4", dict(head_dim=16, attention_bias=True)),
    "glm4_moe (4.5, 4.6, 4.7)": ("glm4_moe", dict(MOE, head_dim=16, attention_bias=True, use_qk_norm=True)),
    "glm4_moe without query norms": ("glm4_moe", dict(MOE, head_dim=16, attention_bias=True, use_qk_norm=False)),
    "glm4_moe_lite (4.7 Flash)": ("glm4_moe_lite", LATENT),
    "deepseek_v32": ("deepseek_v32", dict(LATENT, n_group=1, topk_group=1, index_n_heads=32, index_head_dim=16, index_topk=7)),
    "minimax_m2": ("minimax_m2", dict(head_dim=16, num_local_experts=8, num_experts_per_tok=2, rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5})),
    "solar_open": ("solar_open", dict(MOE, head_dim=16)),
    "dots1": ("dots1", dict(MOE, head_dim=16, layer_types=[F, S, F, S], sliding_window=9)),
    "cohere2": ("cohere2", dict(sliding_window=9)),
    "olmo3": ("olmo3", dict(sliding_window=9)),
    "olmo3 yarn": ("olmo3", dict(sliding_window=9, rope_parameters={F: YARN, S: {"rope_type": "default", "rope_theta": 10000.0}})),
    "exaone4": ("exaone4", dict(sliding_window=None, sliding_window_pattern=0)),
    "exaone4 with windows": ("exaone4", dict(sliding_window=9, sliding_window_pattern="LLG")),
    "ernie4_5": ("ernie4_5", dict(head_dim=16, use_bias=False)),
    "hunyuan_v1_dense": ("hunyuan_v1_dense", dict(head_dim=16)),
    "hunyuan_v1_dense stretched": ("hunyuan_v1_dense", dict(head_dim=16, rope_parameters={"rope_type": "dynamic", "alpha": 50.0, "factor": 1.0, "rope_theta": 10000.0})),
    "arcee": ("arcee", dict(head_dim=16)),
    "seed_oss": ("seed_oss", dict(head_dim=16, attention_bias=True, attention_out_bias=True)),
    "ministral": ("ministral", dict(head_dim=16, sliding_window=9, layer_types=[F, S, S, F])),
    "ministral3": ("ministral3", dict(head_dim=16, rope_parameters={**YARN, "mscale": 1.0, "mscale_all_dim": 1.0, "llama_4_scaling_beta": 0.1})),
    "llama with biases": ("llama", dict(attention_bias=True)),
    "gemma3 as written by transformers 5": ("gemma3_text", dict(head_dim=16, sliding_window=9, query_pre_attn_scalar=16)),
    "olmo2": ("olmo2", {}),
}
results = {}
for name, (kind, kw) in CASES.items():
    if a.only not in name:
        continue
    torch.manual_seed(3)
    print(f"== {name}", flush=True)
    m = AutoModelForCausalLM.from_config(AutoConfig.for_model(kind, **{**BASE, **kw}))
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        for n, b in m.named_buffers():
            if n.endswith("e_score_correction_bias"):
                b.copy_(torch.randn_like(b) * 0.05)
    with tempfile.TemporaryDirectory() as d:
        m.save_pretrained(d)
        r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "verify_tiny.py"), d, "--weightswarm", a.weightswarm])
    results[name] = r.returncode == 0
print("\n".join(f"{'ok    ' if v else 'FAILED'} {k}" for k, v in results.items()))
sys.exit(0 if results and all(results.values()) else 1)
