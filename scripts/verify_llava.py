#!/usr/bin/env python3
"""Compares pictures-in-prompts with transformers on tiny random LLaVA models (CLIP and SigLIP towers)."""
import argparse, json, os, subprocess, sys, tempfile
import numpy as np, torch
from PIL import Image
from transformers import CLIPVisionConfig, LlamaConfig, LlavaConfig, LlavaForConditionalGeneration, Qwen2Config, SiglipVisionConfig

ap = argparse.ArgumentParser()
ap.add_argument("--weightswarm", default="weightswarm")
a = ap.parse_args()
IMG = 90
text = dict(vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
tower = dict(hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4, image_size=56, patch_size=14)
CASES = {
    "clip": (LlavaConfig(vision_config=CLIPVisionConfig(**tower, projection_dim=16), text_config=LlamaConfig(**text), image_token_id=IMG),
             {"size": {"shortest_edge": 56}, "crop_size": {"height": 56, "width": 56}, "do_center_crop": True, "resample": 3}),
    "clip_two_levels_full": (LlavaConfig(vision_config=CLIPVisionConfig(**tower, projection_dim=16, hidden_act="gelu"), text_config=Qwen2Config(**text), image_token_id=IMG,
                                         vision_feature_layer=[-1, 1], vision_feature_select_strategy="full"),
             {"size": {"shortest_edge": 70}, "crop_size": {"height": 56, "width": 56}, "do_center_crop": True, "resample": 2}),
    "siglip": (LlavaConfig(vision_config=SiglipVisionConfig(**tower), text_config=LlamaConfig(**text), image_token_id=IMG, vision_feature_select_strategy="full"),
             {"size": {"height": 56, "width": 56}, "do_center_crop": False, "resample": 3, "image_mean": [0.5] * 3, "image_std": [0.5] * 3}),
}
CLIP_MEAN, CLIP_STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]


def prepare(img, p):
    """The reference preparation, with Pillow."""
    img = img.convert("RGB")
    how = {2: Image.BILINEAR, 3: Image.BICUBIC}[p["resample"]]
    if "shortest_edge" in p["size"]:
        s, (w, h) = p["size"]["shortest_edge"], img.size
        img = img.resize((s, s * h // w) if w <= h else (s * w // h, s), how)
        c, (w, h) = p["crop_size"]["height"], img.size
        img = img.crop(((w - c) // 2, (h - c) // 2, (w - c) // 2 + c, (h - c) // 2 + c))
    else:
        img = img.resize((p["size"]["width"], p["size"]["height"]), how)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - np.array(p.get("image_mean", CLIP_MEAN), dtype=np.float32)) / np.array(p.get("image_std", CLIP_STD), dtype=np.float32)
    return torch.from_numpy(x).permute(2, 0, 1)[None]


ok = True
with tempfile.TemporaryDirectory(prefix="wsllava-") as d:
    rng = np.random.default_rng(3)
    pics = []
    for i, (w, h) in enumerate([(200, 131), (57, 90), (40, 40)]):
        base = np.linspace(0, 255, w * h * 3).reshape(h, w, 3)
        f = os.path.join(d, f"{i}.png")
        Image.fromarray((base * 0.6 + rng.random((h, w, 3)) * 100).clip(0, 255).astype("uint8")).save(f)
        pics.append(f)
    for name, (cfg, prep) in CASES.items():
        torch.manual_seed(11)
        m = LlavaForConditionalGeneration(cfg).eval()
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.03)
        out = os.path.join(d, name)
        m.save_pretrained(out, safe_serialization=True)
        json.dump(prep, open(os.path.join(out, "preprocessor_config.json"), "w"))
        home = os.path.join(d, "home_" + name)
        run = lambda *x: subprocess.run([a.weightswarm, "--home", home, *x], capture_output=True, text=True)
        r = run("import", out, "--name", "m")
        assert r.returncode == 0, r.stderr
        for used in ([pics[0]], [pics[1], pics[2]]):
            feats = m.model.get_image_features(pixel_values=torch.cat([prepare(Image.open(f), prep) for f in used]), return_dict=True).pooler_output
            n = feats[0].shape[-2]
            ours, theirs = [1, 5, 9], [1, 5, 9]
            for _ in used:
                ours += [IMG, 17]
                theirs += [IMG] * n + [17]
            ours, theirs = ours + [33, 4], theirs + [33, 4]
            with torch.no_grad():
                logits = m(input_ids=torch.tensor([theirs]), pixel_values=torch.cat([prepare(Image.open(f), prep) for f in used])).logits[0, -1]
            top = torch.topk(logits, 10)
            exp = os.path.join(d, "exp.json")
            json.dump({"top": [[int(i), float(v)] for v, i in zip(top.values, top.indices)]}, open(exp, "w"))
            spread = float(logits.max() - logits.min())
            r = run("check", "m", "--tokens", ",".join(map(str, ours)), "--expect", exp, "--tolerance", str(spread * 1e-3), *[x for f in used for x in ("--image", f)])
            line = [l for l in (r.stdout + r.stderr).splitlines() if "logit difference" in l]
            print(f"  {name}: {len(used)} picture(s), {len(theirs)} positions, spread {spread:.3f}: {line[-1] if line else r.stdout + r.stderr}")
            ok &= r.returncode == 0
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
