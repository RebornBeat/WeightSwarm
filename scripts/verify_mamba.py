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
    from transformers import GraniteMoeHybridConfig, GraniteMoeHybridForCausalLM
    base = dict(vocab_size=300, hidden_size=32, intermediate_size=24, shared_intermediate_size=48, num_hidden_layers=4, num_attention_heads=4,
                num_key_value_heads=2, mamba_n_heads=4, mamba_d_state=8, mamba_expand=2, layer_types=["linear_attention", "full_attention", "linear_attention", "linear_attention"],
                embedding_multiplier=3.0, logits_scaling=2.0, residual_multiplier=0.4, attention_multiplier=0.2)
    cases = []
    for i, kw in enumerate([{"num_local_experts": 0, "tie_word_embeddings": True}, {"num_local_experts": 6, "num_experts_per_tok": 2},
                            {"num_local_experts": 4, "num_experts_per_tok": 3, "position_embedding_type": "rope", "mamba_n_groups": 2, "mamba_proj_bias": True}]):
        cases.append((f"granite_{i}", GraniteMoeHybridForCausalLM, GraniteMoeHybridConfig(**{**base, **kw})))
    from transformers import BambaConfig, BambaForCausalLM, FalconH1Config, FalconH1ForCausalLM
    base = dict(vocab_size=300, hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, mamba_n_heads=4, mamba_d_state=8)
    cases.append(("bamba", BambaForCausalLM, BambaConfig(**base, attn_layer_indices=[1])))
    cases.append(("bamba_groups", BambaForCausalLM, BambaConfig(**base, attn_layer_indices=[0, 2], mamba_n_groups=2, mamba_proj_bias=True, tie_word_embeddings=True)))
    mult = dict(lm_head_multiplier=0.5, embedding_multiplier=3.0, mlp_multipliers=[0.7, 0.4], key_multiplier=0.6, attention_out_multiplier=0.8, attention_in_multiplier=1.3,
                ssm_multipliers=[0.9, 1.1, 0.8, 1.2, 0.7], ssm_in_multiplier=1.4, ssm_out_multiplier=0.6)
    cases.append(("falcon_h1", FalconH1ForCausalLM, FalconH1Config(**base, mamba_d_ssm=48, **mult)))
    cases.append(("falcon_h1_norm_first", FalconH1ForCausalLM, FalconH1Config(**base, mamba_d_ssm=None, mamba_rms_norm=True, mamba_norm_before_gate=True, mamba_n_groups=2)))
    cases.append(("falcon_h1_norm_last", FalconH1ForCausalLM, FalconH1Config(**base, mamba_d_ssm=48, mamba_rms_norm=True, mamba_norm_before_gate=False, projectors_bias=True, mamba_proj_bias=False)))
    from transformers import JambaConfig, JambaForCausalLM
    base = dict(vocab_size=300, hidden_size=32, intermediate_size=48, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, mamba_d_state=8, use_mamba_kernels=False)
    cases.append(("jamba", JambaForCausalLM, JambaConfig(**base, num_experts=4, num_experts_per_tok=2, attn_layer_period=3, attn_layer_offset=1)))
    cases.append(("jamba_dense", JambaForCausalLM, JambaConfig(**base, num_experts=1, attn_layer_period=2, attn_layer_offset=0, mamba_dt_rank=5, mamba_proj_bias=True, tie_word_embeddings=True)))
    for name, cls, cfg in cases:
        torch.manual_seed(7)
        m = cls(cfg)
        with torch.no_grad():
            for n, p in m.named_parameters():
                if not (n.endswith("A_log") or n.endswith(".D")):
                    p.add_(torch.randn_like(p) * 0.05)
        d = os.path.join(work, name)
        m.save_pretrained(d, safe_serialization=True)
        r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "verify_tiny.py"), d, "--weightswarm", a.weightswarm])
        ok &= r.returncode == 0
finally:
    shutil.rmtree(work, ignore_errors=True)
sys.exit(0 if ok else 1)
