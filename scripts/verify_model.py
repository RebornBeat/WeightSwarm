#!/usr/bin/env python3
"""Compare WeightSwarm with Hugging Face transformers on one model directory.

    python3 scripts/verify_model.py MODEL_DIR [--weightswarm PATH] [--home DIR] [--dtype float32]
                                    [--quantize q8_0] [--gguf FILE]

Checks (1) the next-token logits on a fixed prompt, (2) a 12-token greedy continuation,
(3) token ids on a set of awkward texts. The model is imported into a throwaway
WeightSwarm home; nothing else on the machine is touched. Needs torch + transformers.
"""
import argparse, json, os, shutil, subprocess, sys, tempfile

ap = argparse.ArgumentParser()
ap.add_argument("model_dir")
ap.add_argument("--weightswarm", default="target/release/weightswarm")
ap.add_argument("--home", default=None)
ap.add_argument("--dtype", default="float32")
ap.add_argument("--quantize", default=None)
ap.add_argument("--tolerance", type=float, default=0.05)
ap.add_argument("--prompt", default="The capital of France is")
ap.add_argument("--import-path", default=None, help="what to import into WeightSwarm (default: MODEL_DIR)")
ap.add_argument("--tokenizer", default=None, help="tokenizer.json to give WeightSwarm (for GGUF imports)")
a = ap.parse_args()

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

home = a.home or tempfile.mkdtemp(prefix="wsverify-")
ws = [a.weightswarm, "--home", home]
def run(*args):
    return subprocess.run(ws + list(args), capture_output=True, text=True)

imp = run("import", a.import_path or a.model_dir, "--name", "m", "--revision", "r1")
if imp.returncode:
    sys.exit("import failed: " + imp.stderr)

tok = AutoTokenizer.from_pretrained(a.model_dir)
model = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=getattr(torch, a.dtype)).eval()
ids = tok(a.prompt, return_tensors="pt").input_ids
with torch.no_grad():
    logits = model(ids).logits[0, -1].float()
top = logits.topk(10)
expect = {"top": [[int(i), float(v)] for v, i in zip(top.values, top.indices)]}
exp_path = os.path.join(home, "expected.json")
json.dump(expect, open(exp_path, "w"))
extra = ["--quantize", a.quantize] if a.quantize else []
tk = ["--tokenizer", a.tokenizer] if a.tokenizer else []

ok = True
chk = run("check", "m", "--tokens", ",".join(map(str, ids[0].tolist())), "--expect", exp_path, "--tolerance", str(a.tolerance), *extra, *tk)
print("logits :", [l for l in chk.stdout.splitlines() if l.startswith("compared")] or chk.stderr.strip())
ok &= chk.returncode == 0

gen = model.generate(ids, max_new_tokens=12, do_sample=False)
want = tok.decode(gen[0][ids.shape[1]:])
got = run("run", "m", "--prompt", a.prompt, "--max-new", "12", "--temperature", "0", *extra, *tk)
out = got.stdout
body = out[out.index(a.prompt):] if a.prompt in out else ""
body = body.split("\n---")[0]
ours = body[len(a.prompt):]
# SentencePiece decoders drop the space that follows the prompt, so compare ignoring leading whitespace
same = ours.strip() == want.strip()
print("greedy :", "identical" if same else f"DIFFERENT\n   hf   {want!r}\n   ours {ours!r}")
ok &= same

texts = [a.prompt, "Hello, world!", "  leading spaces and  double  spaces", "def f(x):\n    return x**2  # comment\n", "naïve café — 日本語のテキスト 🙂🚀", "12345 + 67.89 = 12412.89", "line1\nline2\r\nline3\ttabbed", "", " ", "\n\n", "UPPER lower MiXeD camelCaseWord snake_case_word", "https://example.com/a/b?c=d&e=f#g", "<start_of_turn>user\nhi<end_of_turn>\n", "a" * 50, "The quick brown fox jumps over the lazy dog. " * 8, "ß ǆ ﬁ ① ½ ٣ ক", "tabs\t\tand trailing   "]
bad = 0
for t in texts:
    want_ids = tok(t).input_ids
    r = run("tokenize", "m", "--text", t, "--bos", *tk)
    got_ids = json.loads(r.stdout) if r.stdout.strip() else None
    if want_ids != got_ids:
        bad += 1
        print("  token diff on", repr(t[:40]), "\n    hf  ", want_ids[:16], "\n    ours", (got_ids or [])[:16])
print(f"tokens : {len(texts) - bad}/{len(texts)} identical")
ok &= bad == 0
if not a.home:
    shutil.rmtree(home, ignore_errors=True)
print("RESULT :", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
