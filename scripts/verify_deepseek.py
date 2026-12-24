#!/usr/bin/env python3
"""Verify DeepSeek V2/V3 support (latent attention, shared experts, both routers, YaRN) against transformers on tiny random
checkpoints, through scripts/verify_tiny.py. No real DeepSeek weights are involved.

    python3 scripts/verify_deepseek.py [--weightswarm target/release/weightswarm]
"""
import argparse, os, subprocess, sys, tempfile

ap = argparse.ArgumentParser()
ap.add_argument("--weightswarm", default="target/release/weightswarm")
a = ap.parse_args()
import torch
from transformers import DeepseekV2Config, DeepseekV2ForCausalLM, DeepseekV3Config, DeepseekV3ForCausalLM, LlamaConfig, LlamaForCausalLM

BASE = dict(vocab_size=300, hidden_size=64, intermediate_size=128, moe_intermediate_size=32, num_hidden_layers=3, num_attention_heads=4,
            num_key_value_heads=4, qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16, kv_lora_rank=24, first_k_dense_replace=1,
            num_experts_per_tok=2, n_shared_experts=2, max_position_embeddings=512)
YARN = {"rope_type": "yarn", "factor": 8.0, "original_max_position_embeddings": 64, "beta_fast": 32, "beta_slow": 1, "mscale": 0.707,
        "mscale_all_dim": 0.707, "rope_theta": 10000.0}
CASES = {
    "v2 lite (no query bottleneck, greedy)": (DeepseekV2Config, DeepseekV2ForCausalLM, dict(q_lora_rank=None, n_routed_experts=8, topk_method="greedy", head_dim=8)),
    "v2 (bottleneck, groups, scaled)": (DeepseekV2Config, DeepseekV2ForCausalLM, dict(q_lora_rank=20, n_routed_experts=8, topk_method="group_limited_greedy", n_group=4, topk_group=2, routed_scaling_factor=1.5, head_dim=8)),
    "v2 yarn": (DeepseekV2Config, DeepseekV2ForCausalLM, dict(q_lora_rank=None, n_routed_experts=8, topk_method="greedy", head_dim=8, rope_parameters=YARN)),
    "v3 (sigmoid gate, bias, groups)": (DeepseekV3Config, DeepseekV3ForCausalLM, dict(q_lora_rank=20, n_routed_experts=8, n_group=4, topk_group=2, routed_scaling_factor=2.5, norm_topk_prob=True)),
    "v3 yarn": (DeepseekV3Config, DeepseekV3ForCausalLM, dict(q_lora_rank=20, n_routed_experts=8, n_group=1, topk_group=1, routed_scaling_factor=1.0, rope_parameters={**YARN, "mscale": 1.0, "mscale_all_dim": 1.0})),
    "llama yarn": (LlamaConfig, LlamaForCausalLM, None),
}
ok = True
for name, (cfg, cls, kw) in CASES.items():
    torch.manual_seed(11)
    if kw is None:
        c = cfg(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                max_position_embeddings=512, rope_parameters={k: v for k, v in YARN.items() if not k.startswith("mscale")})
    else:
        c = cfg(**{**BASE, **kw})
    m = cls(c)
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.add_(torch.randn_like(p) * 0.05)
        for n, b in m.named_buffers():
            if n.endswith("e_score_correction_bias"):
                b.copy_(torch.randn_like(b) * 0.05)
    with tempfile.TemporaryDirectory() as d:
        m.save_pretrained(d)
        print(f"== {name}", flush=True)
        ok &= subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "verify_tiny.py"), d, "--weightswarm", a.weightswarm]).returncode == 0
print("ok" if ok else "FAILED")
sys.exit(0 if ok else 1)
