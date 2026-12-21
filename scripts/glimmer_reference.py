#!/usr/bin/env python3
"""Cross-check WeightSwarm's Muse Glimmer text decoder against a faithful port of the
Hugging Face modeling code (transformers `models/muse_glimmer/modeling_muse_glimmer.py`,
text classes copied with explicit masks instead of the library's mask helpers).

Builds a tiny random model, writes it as a nested-name safetensors directory plus
config.json, prints the reference logits as expected.json for `weightswarm check`.

    python3 scripts/glimmer_reference.py OUT_DIR
    weightswarm import OUT_DIR --name g --revision r1
    weightswarm check g --tokens $(cat OUT_DIR/tokens.txt) --expect OUT_DIR/expected.json
"""
import json, math, os, sys
import torch, torch.nn as nn
from safetensors.torch import save_file

torch.manual_seed(7)
H, L, NH, NKV, HD, FF, V, WIN = 64, 8, 4, 1, 16, 96, 120, 5
EPS, POST_EPS, QKS, OUTM, CAP, THETA = 1e-5, 1e-8, 3.87, 0.19611613513818404, 20.0, 500000.0
layer_types = ["sliding_attention" if (i + 1) % 4 else "full_attention" for i in range(L)]
layer_theta = [0 if (L - 1 - i) % 4 == 0 else THETA for i in range(L)]

class RMSNorm(nn.Module):  # MuseGlimmerRMSNorm
    def __init__(s, n=None, eps=1e-6, with_scale=True):
        super().__init__(); s.eps = eps; s.with_scale = with_scale
        if with_scale: s.weight = nn.Parameter(torch.ones(n))
    def forward(s, x):
        dt = x.dtype; x = x.float()
        x = x * torch.pow(x.pow(2).mean(-1, keepdim=True) + s.eps, -0.5)
        if s.with_scale: x = x * s.weight.float()
        return x.to(dt)

class Centered(nn.Module):  # MuseGlimmerTextCenteredRMSNorm
    def __init__(s, n, eps):
        super().__init__(); s.eps = eps; s.weight = nn.Parameter(torch.zeros(n))
    def forward(s, x):
        dt = x.dtype; x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + s.eps)
        return (x * (1.0 + s.weight.float())).to(dt)

def rotate_half(x):
    a, b = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-b, a), dim=-1)

class Attn(nn.Module):
    def __init__(s, i):
        super().__init__(); s.i = i
        s.q_proj = nn.Linear(H, NH * HD, bias=False); s.k_proj = nn.Linear(H, NKV * HD, bias=False)
        s.v_proj = nn.Linear(H, NKV * HD, bias=False); s.o_proj = nn.Linear(NH * HD, H, bias=False)
        s.gate_proj = nn.Linear(H, NH * HD, bias=False)
        s.qk_norm = RMSNorm(eps=EPS, with_scale=False)
        s.local = layer_types[i] == "sliding_attention"
    def forward(s, x, cos_sin):
        b, n, _ = x.shape
        q = s.q_proj(x).view(b, n, -1, HD).transpose(1, 2)
        k = s.k_proj(x).view(b, n, -1, HD).transpose(1, 2)
        v = s.v_proj(x).view(b, n, -1, HD).transpose(1, 2)
        q = s.qk_norm(q) * QKS; k = s.qk_norm(k)
        if cos_sin is not None:
            cos, sin = cos_sin
            q = q * cos.unsqueeze(1) + rotate_half(q) * sin.unsqueeze(1)
            k = k * cos.unsqueeze(1) + rotate_half(k) * sin.unsqueeze(1)
        k = k.repeat_interleave(NH // NKV, dim=1); v = v.repeat_interleave(NH // NKV, dim=1)
        w = torch.matmul(q, k.transpose(2, 3)) * HD ** -0.5
        pos = torch.arange(n)
        allowed = pos[None, :] <= pos[:, None]
        if s.local: allowed &= (pos[:, None] - pos[None, :]) < WIN
        w = w.masked_fill(~allowed, float("-inf")).softmax(-1)
        o = torch.matmul(w, v).transpose(1, 2).reshape(b, n, -1)
        return s.o_proj(o * torch.sigmoid(s.gate_proj(x)))

class Layer(nn.Module):
    def __init__(s, i):
        super().__init__()
        s.self_attn = Attn(i)
        s.mlp = nn.ModuleDict({"gate_proj": nn.Linear(H, FF, bias=False), "up_proj": nn.Linear(H, FF, bias=False), "down_proj": nn.Linear(FF, H, bias=False)})
        s.input_layernorm = Centered(H, EPS); s.post_attention_layernorm = Centered(H, POST_EPS)
        s.pre_feedforward_layernorm = Centered(H, EPS); s.post_feedforward_layernorm = Centered(H, POST_EPS)
    def forward(s, x, cs):
        x = x + s.post_attention_layernorm(s.self_attn(s.input_layernorm(x), cs))
        h = s.pre_feedforward_layernorm(x)
        h = s.mlp["down_proj"](nn.functional.silu(s.mlp["gate_proj"](h)) * s.mlp["up_proj"](h))
        return x + s.post_feedforward_layernorm(h)

class Model(nn.Module):
    def __init__(s):
        super().__init__()
        s.embed_tokens = nn.Embedding(V, H); s.embed_norm = RMSNorm(eps=EPS, with_scale=False)
        s.layers = nn.ModuleList([Layer(i) for i in range(L)]); s.norm = RMSNorm(H, eps=EPS)
        s.lm_head = nn.Linear(H, V, bias=False)
    def forward(s, ids):
        x = s.embed_norm(s.embed_tokens(ids)); n = ids.shape[1]; pos = torch.arange(n)[None].float()
        for i, layer in enumerate(s.layers):
            cs = None
            if layer_theta[i]:
                inv = 1.0 / (layer_theta[i] ** (torch.arange(0, HD, 2).float() / HD))
                emb = torch.cat((pos[..., None] * inv,) * 2, dim=-1)
                cs = (emb.cos(), emb.sin())
            x = layer(x, cs)
        lg = s.lm_head(s.norm(x)) * OUTM
        return torch.tanh(lg / CAP) * CAP

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
m = Model().eval()
with torch.no_grad():
    for p in m.parameters():
        p.copy_(torch.randn_like(p) * (0.9 if p.dim() == 2 else 0.1))
ids = torch.randint(0, V, (1, 14))
with torch.no_grad():
    lg = m(ids)[0, -1]
top = lg.topk(10)
json.dump({"top": [[int(i), float(v)] for v, i in zip(top.values, top.indices)]}, open(f"{out}/expected.json", "w"))
open(f"{out}/tokens.txt", "w").write(",".join(map(str, ids[0].tolist())))
sd = {}
for k, v in m.state_dict().items():
    if k.startswith("embed_norm"):
        continue  # weight-less
    nested = k if k.startswith("lm_head") else "model.language_model." + k
    sd[nested] = v.contiguous()
save_file(sd, f"{out}/model.safetensors")
json.dump({"model_type": "muse_glimmer", "text_config": {"model_type": "muse_glimmer_text", "vocab_size": V, "hidden_size": H, "num_hidden_layers": L, "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD, "intermediate_size": FF,
  "rms_norm_eps": EPS, "post_norm_eps": POST_EPS, "qk_scale_factor": QKS, "output_multiplier": OUTM, "final_logit_softcapping": CAP, "sliding_window": WIN, "max_position_embeddings": 4096,
  "rope_parameters": {"rope_theta": THETA, "rope_type": "default"}, "layer_rope_theta": layer_theta, "layer_types": layer_types, "tie_word_embeddings": False}}, open(f"{out}/config.json", "w"))
print("wrote", out, "reference top-3:", [(int(i), round(float(v), 4)) for v, i in zip(top.values[:3], top.indices[:3])])
