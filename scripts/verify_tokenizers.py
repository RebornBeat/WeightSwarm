#!/usr/bin/env python3
"""Fetches llama.cpp's reference vocabularies with their expected tokens and compares this repository's tokenizer with them."""
import os, subprocess, sys, tempfile, urllib.request

BASE = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/models/"
NAMES = ["llama-bpe", "llama-spm", "phi-3", "qwen2", "qwen35", "deepseek-coder", "deepseek-llm", "falcon", "gpt-2", "starcoder",
         "refact", "command-r", "mpt"]

with tempfile.TemporaryDirectory(prefix="wsvocab-") as d:
    for n in NAMES:
        for e in ("", ".inp", ".out"):
            f = f"ggml-vocab-{n}.gguf{e}"
            urllib.request.urlretrieve(BASE + f, os.path.join(d, f))
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    sys.exit(subprocess.run(["cargo", "run", "-q", "--release", "-p", "ws-runtime", "--example", "vocab_check", "--", d], cwd=root).returncode)
