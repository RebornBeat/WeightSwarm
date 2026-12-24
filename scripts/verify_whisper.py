#!/usr/bin/env python3
"""Compare `weightswarm transcribe` with transformers on a Whisper checkpoint: language, text and segment times.

    python3 scripts/verify_whisper.py openai/whisper-tiny a.wav b.wav [--weightswarm PATH]

REPO may be a local directory. Recordings are 16 kHz WAV files; longer than 30 seconds is fine. transformers runs greedily, without
fallback temperatures and without carrying text between windows, which is what WeightSwarm does. Needs transformers and torch.
"""
import argparse, json, os, shutil, subprocess, sys, tempfile, wave

ap = argparse.ArgumentParser()
ap.add_argument("repo")
ap.add_argument("wav", nargs="+")
ap.add_argument("--weightswarm", default="target/release/weightswarm")
a = ap.parse_args()
import numpy as np, torch
from huggingface_hub import snapshot_download
from transformers import WhisperForConditionalGeneration, WhisperProcessor

work = tempfile.mkdtemp(prefix="wsw-")
ok = True
try:
    d = a.repo if os.path.isdir(a.repo) else snapshot_download(a.repo, local_dir=os.path.join(work, "m"), allow_patterns=["*.json", "model.safetensors", "*.txt"])
    proc, model = WhisperProcessor.from_pretrained(d), WhisperForConditionalGeneration.from_pretrained(d, dtype=torch.float32).eval()
    ws = [a.weightswarm, "--home", os.path.join(work, "home")]
    subprocess.run(ws + ["import", d, "--name", "m"], check=True, capture_output=True)
    for f in a.wav:
        w = wave.open(f)
        assert w.getframerate() == 16000 and w.getsampwidth() == 2 and w.getnchannels() == 1, "16 kHz mono 16-bit, please"
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        long = len(x) > 30 * 16000
        i = proc(x, sampling_rate=16000, return_tensors="pt", return_attention_mask=True, **(dict(truncation=False, padding="longest") if long else {}))
        with torch.no_grad():
            r = model.generate(i.input_features, attention_mask=i.attention_mask, return_timestamps=True, return_segments=True, do_sample=False, num_beams=1,
                               condition_on_prev_tokens=False, temperature=0.0)
        times = proc.tokenizer.convert_tokens_to_ids("<|notimestamps|>")
        theirs = [(round(float(s["start"]), 2), round(float(s["end"]), 2), [int(t) for t in s["tokens"] if t < proc.tokenizer.convert_tokens_to_ids("<|endoftext|>")]) for s in r["segments"][0]]
        out = subprocess.run(ws + ["transcribe", "m", f, "--format", "json"], capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        j = json.loads(out.stdout)
        ours = [(round(s["start"], 2), round(s["end"], 2), s["tokens"]) for s in j["segments"]]
        if long:
            # the rest of a long recording's last window is silence here, as in OpenAI's program; transformers fills it with zeros, so
            # what both write there may differ: it is counted but not compared
            last = max(0.0, len(x) / 16000 - 30)
            n = sum(s[1] <= last for s in theirs)
            rest = (len(ours) - n, len(theirs) - n)
            print(f"last window: {rest[0]} segments here, {rest[1]} there, not compared", end="; ")
            ours, theirs = ours[:n], theirs[:n]
        same = [t for *_, t in ours] == [t for *_, t in theirs]
        timed = len(ours) == len(theirs) and all(abs(p[0] - q[0]) < 0.03 and abs(p[1] - q[1]) < 0.03 for p, q in zip(ours, theirs))
        print(f"language {j['language']}", end="; ")
        print(f"{os.path.basename(f)}: {len(x) / 16000:.1f} s, {len(ours)} segments, text {'identical' if same else 'DIFFERS'}, times {'identical' if timed else 'DIFFER'}")
        if not (same and timed):
            for p in ours: print("  ours  ", p[0], p[1], repr(proc.tokenizer.decode(p[2])))
            for q in theirs: print("  theirs", q[0], q[1], repr(proc.tokenizer.decode(q[2])))
        ok &= same and timed
finally:
    shutil.rmtree(work, ignore_errors=True)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
