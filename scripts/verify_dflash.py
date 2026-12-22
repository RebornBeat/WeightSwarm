#!/usr/bin/env python3
"""Reference check for the DFlash drafter (lever 92).

Builds a tiny random Qwen3 target and a tiny random DFlash drafter, then runs four speculative rounds (acceptance forced, so the context cache is exercised with several rows) with an
independent PyTorch re-implementation of the published algorithm (written from the z-lab `modeling_dflash.py` /
`spec_generate` source, built on the installed `transformers` Qwen3 modules). The downloaded reference file itself is
never executed. Writes both models as safetensors directories plus the draft logits per round for
`tests/dflash_reference.rs`.

usage: verify_dflash.py OUT_DIR   (then: WEIGHTSWARM_DFLASH_REF=OUT_DIR cargo test -p ws-runtime --test dflash_reference)
"""
import json, os, sys
import torch
from torch import nn
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, Qwen3RotaryEmbedding, Qwen3MLP, rotate_half

out = sys.argv[1]
torch.manual_seed(7)
V, D, MASK, B, H, KV, HD = 96, 64, 95, 6, 4, 2, 16
IDS = [0, 2]


class Attn(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.q_proj = nn.Linear(D, H * HD, bias=False); self.k_proj = nn.Linear(D, KV * HD, bias=False)
        self.v_proj = nn.Linear(D, KV * HD, bias=False); self.o_proj = nn.Linear(H * HD, D, bias=False)
        self.q_norm = Qwen3RMSNorm(HD, eps=1e-6); self.k_norm = Qwen3RMSNorm(HD, eps=1e-6)

    def forward(self, x, ctx, cos, sin, cache):
        q = self.q_norm(self.q_proj(x).view(1, -1, H, HD)).transpose(1, 2)
        k = torch.cat([self.k_proj(ctx), self.k_proj(x)], 1).view(1, -1, KV, HD)
        v = torch.cat([self.v_proj(ctx), self.v_proj(x)], 1).view(1, -1, KV, HD)
        k = self.k_norm(k).transpose(1, 2); v = v.transpose(1, 2)
        c, s = cos.unsqueeze(1), sin.unsqueeze(1)
        q = q * c[..., -q.size(-2):, :] + rotate_half(q) * s[..., -q.size(-2):, :]
        k = k * c + rotate_half(k) * s
        # cache holds earlier context keys/values; the block's own are dropped after the round (crop)
        if cache["k"] is not None:
            k = torch.cat([cache["k"], k], 2); v = torch.cat([cache["v"], v], 2)
        n_ctx = ctx.shape[1]
        cache["new"] = (k[:, :, : k.shape[2] - q.shape[2]], v[:, :, : v.shape[2] - q.shape[2]])
        k = k.repeat_interleave(H // KV, 1); v = v.repeat_interleave(H // KV, 1)
        w = torch.softmax(q @ k.transpose(2, 3) * HD ** -0.5, -1)  # no mask: bidirectional
        return self.o_proj((w @ v).transpose(1, 2).reshape(1, -1, H * HD))


class Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.self_attn = Attn(cfg); self.mlp = Qwen3MLP(cfg)
        self.input_layernorm = Qwen3RMSNorm(D, eps=1e-6); self.post_attention_layernorm = Qwen3RMSNorm(D, eps=1e-6)

    def forward(self, h, ctx, cos, sin, cache):
        h = h + self.self_attn(self.input_layernorm(h), ctx, cos, sin, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class Draft(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.ModuleList([Layer(cfg) for _ in range(2)])
        self.norm = Qwen3RMSNorm(D, eps=1e-6); self.rotary_emb = Qwen3RotaryEmbedding(cfg)
        self.fc = nn.Linear(len(IDS) * D, D, bias=False); self.hidden_norm = Qwen3RMSNorm(D, eps=1e-6)

    def forward(self, noise, feats, positions, caches):
        ctx = self.hidden_norm(self.fc(feats))
        cos, sin = self.rotary_emb(noise, positions)
        h = noise
        for l, c in zip(self.layers, caches):
            h = l(h, ctx, cos, sin, c)
        return self.norm(h)


tcfg = Qwen3Config(vocab_size=V, hidden_size=D, num_hidden_layers=4, num_attention_heads=H, num_key_value_heads=KV, head_dim=HD,
                   intermediate_size=128, rms_norm_eps=1e-6, rope_theta=10000.0, max_position_embeddings=256, tie_word_embeddings=False)
target = Qwen3ForCausalLM(tcfg).eval()
dcfg = Qwen3Config(vocab_size=V, hidden_size=D, num_hidden_layers=2, num_attention_heads=H, num_key_value_heads=KV, head_dim=HD,
                   intermediate_size=96, rms_norm_eps=1e-6, rope_theta=10000.0, max_position_embeddings=256, tie_word_embeddings=True)
draft = Draft(dcfg).eval()
for m in (target, draft):
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.2) if p.dim() > 1 else torch.nn.init.uniform_(p, 0.8, 1.2)

os.makedirs(f"{out}/target", exist_ok=True); os.makedirs(f"{out}/draft", exist_ok=True)
target.save_pretrained(f"{out}/target", safe_serialization=True)
save_file({k: v.contiguous() for k, v in draft.state_dict().items() if "rotary" not in k}, f"{out}/draft/model.safetensors")
json.dump({"architectures": ["DFlashDraftModel"], "attention_bias": False, "block_size": B, "dflash_config": {"mask_token_id": MASK, "target_layer_ids": IDS},
           "head_dim": HD, "hidden_act": "silu", "hidden_size": D, "intermediate_size": 96, "max_position_embeddings": 256, "model_type": "qwen3",
           "num_attention_heads": H, "num_hidden_layers": 2, "num_key_value_heads": KV, "num_target_layers": 4, "rms_norm_eps": 1e-6,
           "rope_scaling": None, "rope_theta": 10000.0, "sliding_window": None, "tie_word_embeddings": True, "use_sliding_window": False, "vocab_size": V},
          open(f"{out}/draft/config.json", "w"))

prompt = [3, 17, 42, 8, 29, 5, 61]
rounds, caches = [], [{"k": None, "v": None} for _ in range(2)]
with torch.inference_mode():
    o = target(torch.tensor([prompt]), use_cache=True, output_hidden_states=True)
    pkv = o.past_key_values
    feats = torch.cat([o.hidden_states[i + 1] for i in IDS], dim=-1)
    pending = first = int(o.logits[0, -1].argmax())
    start, ctx_len = len(prompt), 0
    forced = [3, 0, 4, 1]  # accept this many drafts regardless, so later rounds carry several context rows (random drafters rarely match)
    for r in range(4):
        block = torch.full((1, B), MASK); block[0, 0] = pending
        pos = torch.arange(0, start + B).unsqueeze(0)[:, ctx_len:]
        h = draft(target.model.embed_tokens(block), feats, pos, caches)
        logits = target.lm_head(h[:, -B + 1:, :])
        for c in caches:  # crop(start): keep only context keys/values
            c["k"], c["v"] = c["new"][0][:, :, :start], c["new"][1][:, :, :start]
        ctx_len = start
        rounds.append({"feats_rows": feats.shape[1], "pending": pending, "logits": logits[0].tolist()})
        block[:, 1:] = logits.argmax(-1)
        o = target(block, position_ids=torch.arange(start, start + B).unsqueeze(0), past_key_values=pkv, use_cache=True, output_hidden_states=True)
        post = o.logits.argmax(-1)
        acc = forced[r]
        rounds[-1].update(accepted=acc, bonus=int(post[0, acc]))
        start += acc + 1
        if pkv.get_seq_length() > start:
            pkv.crop(start - pkv.get_seq_length())
        feats = torch.cat([o.hidden_states[i + 1] for i in IDS], dim=-1)[:, :acc + 1, :]
        pending = int(post[0, acc])
json.dump({"prompt": prompt, "first": first, "rounds": rounds}, open(f"{out}/expected.json", "w"))
print("accepted per round:", [r["accepted"] for r in rounds])
