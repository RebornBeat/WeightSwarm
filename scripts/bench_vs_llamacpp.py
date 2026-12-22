#!/usr/bin/env python3
"""Matched CPU benchmark: weightswarm against llama.cpp (llama-cpp-python) on one GGUF file.

    pip install llama-cpp-python            # builds llama.cpp from source; needs cmake and a C++ compiler
    weightswarm import MODEL.gguf           # prints the model's root
    scripts/bench_vs_llamacpp.py MODEL.gguf ROOT [--weightswarm target/release/weightswarm] [--threads 2] [--reps 5]

Both engines load the same file, use the same thread count, decode greedily, and run alternately so that
drift in machine load hits both. Reported: decode and prefill throughput (median of --reps), whether the
greedy text is identical, and the resident set after loading. Run it on an otherwise idle machine; the
numbers say nothing about other hardware, other models, or a GPU.
"""
import argparse, os, re, resource, statistics, subprocess, sys, time

DECODE_PROMPT = "The capital of France is"
PREFILL_WORDS = "The quick brown fox jumps over the lazy dog near the old stone bridge while the river runs quietly below. "


def ours(binary, root, prompt, max_new, threads, home, flags=()):
    env = dict(os.environ, WEIGHTSWARM_HOME=home)
    t = time.perf_counter()
    p = subprocess.run([binary, "run", root, "--prompt", prompt, "--max-new", str(max_new), "--temperature", "0", "--threads", str(threads), *flags], capture_output=True, text=True, env=env, check=True)
    wall = time.perf_counter() - t
    m = re.search(r"(\d+) prompt tokens, (\d+) generated in ([\d.]+)s", p.stderr + p.stdout)
    if not m:
        sys.exit("could not read weightswarm's timing line:\n" + p.stderr[-500:])
    pt, gt, secs = int(m.group(1)), int(m.group(2)), float(m.group(3))
    body = p.stdout.split("\n---\n")[0]
    text = body.split(prompt, 1)[1] if prompt in body else body  # what follows the echoed prompt
    return pt, gt, secs, wall, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf"); ap.add_argument("root")
    ap.add_argument("--weightswarm", default="target/release/weightswarm")
    ap.add_argument("--threads", type=int, default=2); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--home", default=os.environ.get("WEIGHTSWARM_HOME", ""))
    ap.add_argument("--prefill-words", type=int, default=24, help="repetitions of a 20-word sentence in the prefill prompt")
    a = ap.parse_args()
    from llama_cpp import Llama
    llm = Llama(model_path=a.gguf, n_threads=a.threads, n_threads_batch=a.threads, n_ctx=2048, n_batch=512, verbose=False, seed=0)
    rss_after_load = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    prefill_prompt = PREFILL_WORDS * a.prefill_words

    def theirs(prompt, max_new):
        llm.reset()
        t = time.perf_counter()
        out = llm.create_completion(prompt, max_tokens=max_new, temperature=0.0, top_k=1, seed=0)
        secs = time.perf_counter() - t
        u = out["usage"]
        return u["prompt_tokens"], u["completion_tokens"], secs, out["choices"][0]["text"]

    variants = {"ours float": ("--float-act",), "ours (default, int8 act)": ()}
    names = [*variants, "llama.cpp"]
    # warm all (page cache, allocator)
    theirs(DECODE_PROMPT, 4)
    for f in variants.values():
        ours(a.weightswarm, a.root, DECODE_PROMPT, 4, a.threads, a.home, f)
    res = {ph: {n: [] for n in names} for ph in ("decode", "prefill")}
    texts, ptoks = {}, {}
    for _ in range(a.reps):
        for n, f in variants.items():
            pt, gt, s, _, text = ours(a.weightswarm, a.root, DECODE_PROMPT, 64, a.threads, a.home, f)
            res["decode"][n].append((gt, s)); texts[n] = text
            pt, gt, s, _, _ = ours(a.weightswarm, a.root, prefill_prompt, 1, a.threads, a.home, f)
            res["prefill"][n].append((pt, s)); ptoks[n] = pt
        pt, gt, s, text = theirs(DECODE_PROMPT, 64)
        res["decode"]["llama.cpp"].append((gt, s)); texts["llama.cpp"] = text
        pt, gt, s, _ = theirs(prefill_prompt, 1)
        res["prefill"]["llama.cpp"].append((pt, s)); ptoks["llama.cpp"] = pt
    print(f"threads {a.threads}, {a.reps} alternating repetitions, medians; llama.cpp via llama-cpp-python (RSS after its load: {rss_after_load} MiB)")
    for phase, label in (("decode", "decode, 64 new tokens (tokens/s, prefill of a 6-token prompt included)"), ("prefill", f"prefill (prompt tokens/s; prompt lengths {ptoks})")):
        print(f"\n{label}")
        med = {}
        for k, v in res[phase].items():
            rates = [n / s for n, s in v]
            med[k] = statistics.median(rates)
            print(f"  {k:10} median {med[k]:8.1f}   runs {', '.join(f'{r:.1f}' for r in rates)}")
        for k in variants:
            print(f"  {k} / llama.cpp = {med[k] / med['llama.cpp']:.2f}")
    t = {k: v.replace("<end_of_turn>", "").strip() for k, v in texts.items()}  # our CLI prints the stop token, llama.cpp does not
    for k in variants:
        same = t[k] == t["llama.cpp"]
        print(f"\ngreedy text of {k} identical to llama.cpp's: {same}")
        if not same:
            print(f" {k:10}:", repr(t[k][:160])); print(f" llama.cpp :", repr(t["llama.cpp"][:160]))
    return


main()
