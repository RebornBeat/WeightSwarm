#!/usr/bin/env python3
"""Other programs loading models through a WeightSwarm node, unmodified. Needs the internet for two small models (120 MB).

    python3 scripts/integrations_lab.py target/release/weightswarm [--ollama /path/to/ollama]

What is not installed is skipped and said so. Nothing of yours is touched: every program gets a folder of its own. Exits with an error
at the first thing that is not as it should be.
"""
import argparse
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("binary")
ap.add_argument("--ollama", default=shutil.which("ollama"))
ap.add_argument("--llama", default=shutil.which("llama-completion"), help="llama.cpp's llama-completion")
ap.add_argument("--more", action="store_true", help="also sentence-transformers, faster-whisper and diffusers (190 MB)")
ap.add_argument("--speech", action="store_true", help="also whisper-tiny.en (150 MB)")
a = ap.parse_args()
BIN = str(Path(a.binary).resolve())
TINY, GGUF = "Maykeye/TinyLLama-v0", "bartowski/SmolLM2-135M-Instruct-GGUF"
tmp = Path(tempfile.mkdtemp(prefix="integrations-lab-"))
base = {**os.environ, "HOME": str(tmp / "home"), "WEIGHTSWARM_NO_BT": "1", "WEIGHTSWARM_SEEDS": "none", "NO_PROXY": "127.0.0.1,localhost",
        "no_proxy": "127.0.0.1,localhost", "TOKENIZERS_PARALLELISM": "false"}
for k in ("HF_ENDPOINT", "HF_HOME", "HF_TOKEN", "OLLAMA_MODELS"):
    base.pop(k, None)
(tmp / "home").mkdir()
running = []


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def check(what, good, detail=""):
    print(("ok    " if good else "WRONG ") + what)
    if not good:
        for log in tmp.glob("*.log"):
            print(f"--- {log.name}\n{log.read_text()[-3000:]}")
        sys.exit(str(detail)[-3000:])


def have(module):
    return importlib.util.find_spec(module) is not None


def node(home, *extra, env={}):
    p = port()
    proc = subprocess.Popen(
        [BIN, "--home", str(tmp / home), "node", "--listen", "127.0.0.1:0", "--rescue", "0", "--gateway", f"127.0.0.1:{p}", *extra],
        stdout=subprocess.PIPE, stderr=open(tmp / f"{home}.log", "w"), text=True, env={**base, "RUST_LOG": "info", **env})
    running.append(proc)
    where = None
    for line in proc.stdout:
        where = line.split()[1] if line.startswith("listening") else where
        if line.startswith("gateway"):
            break
    threading.Thread(target=proc.stdout.read, daemon=True).start()
    return where, p


def ws(home, *args):
    r = subprocess.run([BIN, "--home", str(tmp / home), *args], capture_output=True, text=True, env=base, timeout=300)
    if r.returncode:
        sys.exit(f"{args}: {r.stdout}{r.stderr}")
    return r.stdout


def python(code, gate, home):
    env = {**base, "HF_ENDPOINT": f"http://127.0.0.1:{gate}", "HF_HOME": str(tmp / home)}
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, env=env, timeout=400)
    return r.stdout + (r.stderr if r.returncode else "")


def stored(home, name, wait=120):
    end = time.time() + wait
    while time.time() < end:
        if name in ws(home, "list"):
            return True
        time.sleep(1)
    return False


try:
    first, gate = node("one")
    transformers = f"""
from transformers import AutoModelForCausalLM, AutoTokenizer
m = AutoModelForCausalLM.from_pretrained("{TINY}"); t = AutoTokenizer.from_pretrained("{TINY}")
print("loaded", m.num_parameters(), sum(float(p.sum()) for p in m.parameters()))"""
    text = None
    if have("transformers") and have("torch"):
        text = python(transformers, gate, "hf1").strip().splitlines()[-1]
        check(f"transformers loads through the gateway ({text})", text.startswith("loaded"), text)
        check("the model is kept and in the network now", stored("one", TINY))
    else:
        print("skip  transformers and torch are not installed")
    llama = f"""
from llama_cpp import Llama
l = Llama.from_pretrained("{GGUF}", filename="*Q4_K_M.gguf", verbose=False)
print("said", l("The capital of France is", max_tokens=8, temperature=0)["choices"][0]["text"])"""
    if have("llama_cpp"):
        out = python(llama, gate, "hf1")
        check("llama.cpp loads a GGUF through the gateway and answers", "Paris" in out, out)
        check("only that quantization was fetched", stored("one", GGUF) and "100.57 MiB" in ws("one", "list"), ws("one", "list"))
    else:
        print("skip  llama-cpp-python is not installed")

    if a.llama:
        env = {**base, "HF_ENDPOINT": f"http://127.0.0.1:{gate}", "HF_HOME": str(tmp / "hf3"), "LLAMA_CACHE": str(tmp / "lc")}
        r = subprocess.run([a.llama, "-hf", f"{GGUF}:Q4_K_M", "-p", "The capital of France is", "-n", "8", "--temp", "0", "-no-cnv"],
                           capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=300)
        check("llama.cpp's own downloader (-hf) through the gateway", "Paris" in r.stdout, r.stdout + r.stderr)
    if a.more:
        for module, code in {
            "sentence_transformers": """
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2"); e = m.encode(["a cat", "a kitten", "tax law"]); s = m.similarity(e, e)
print("good" if s[0, 1] > 0.5 > s[0, 2] else s)""",
            "faster_whisper": """
from faster_whisper import WhisperModel
WhisperModel("Systran/faster-whisper-tiny.en", device="cpu", compute_type="int8"); print("good")""",
            "diffusers": """
from diffusers import DiffusionPipeline
p = DiffusionPipeline.from_pretrained("hf-internal-testing/tiny-stable-diffusion-torch", safety_checker=None)
print("good" if p("x", num_inference_steps=1, height=64, width=64).images[0].size == (64, 64) else "bad")""",
        }.items():
            if have(module):
                out = python(code, gate, "hf1")
                check(f"{module} loads through the gateway", "good" in out, out)
            else:
                print(f"skip  {module} is not installed")

    # WeightSwarm's own engine behind the two interfaces nearly every chat program speaks
    if not have("llama_cpp"):
        ws("one", "source", "import", f"hf:{GGUF}", "--only", "*Q4_K_M*")
    sp = port()
    serving = subprocess.Popen([BIN, "--home", str(tmp / "one"), "serve", GGUF, "--addr", f"127.0.0.1:{sp}"],
                               stdout=subprocess.PIPE, stderr=open(tmp / "serve.log", "w"), text=True, env=base)
    running.append(serving)
    up = next((x for x in serving.stdout if x.startswith("listening")), None)
    check("weightswarm serve", up, (tmp / "serve.log").read_text())
    threading.Thread(target=serving.stdout.read, daemon=True).start()
    question = "What is the capital of France?"
    clients = {
        "openai": f"""
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:{sp}/v1", api_key="none")
for s in (False, True):
    r = c.chat.completions.create(model="{GGUF}", messages=[{{"role": "user", "content": "{question}"}}], max_tokens=24, temperature=0, stream=s)
    print("".join(x.choices[0].delta.content or "" for x in r if x.choices) if s else r.choices[0].message.content)""",
        "ollama": f"""
from ollama import Client
c = Client(host="http://127.0.0.1:{sp}"); m = c.list().models[0].model; c.show(m); c.ps()
o = dict(model=m, messages=[{{"role": "user", "content": "{question}"}}], options=dict(num_predict=24, temperature=0))
print(c.chat(**o).message.content); print("".join(x.message.content for x in c.chat(stream=True, **o)))""",
        "langchain_ollama": f"""
from langchain_ollama import ChatOllama
c = ChatOllama(model="{GGUF}", base_url="http://127.0.0.1:{sp}", num_predict=24, temperature=0)
print(c.invoke("{question}").content); print("".join(x.content for x in c.stream("{question}")))""",
        "langchain_openai": f"""
from langchain_openai import ChatOpenAI
c = ChatOpenAI(model="{GGUF}", base_url="http://127.0.0.1:{sp}/v1", api_key="none", max_tokens=24, temperature=0)
print(c.invoke("{question}").content); print("".join(x.content for x in c.stream("{question}")))""",
        "llama_index.llms.ollama": f"""
from llama_index.llms.ollama import Ollama
c = Ollama(model="{GGUF}", base_url="http://127.0.0.1:{sp}", request_timeout=200, context_window=2048, additional_kwargs=dict(num_predict=24, temperature=0))
print(c.complete("{question}").text); print("".join(x.delta or "" for x in c.stream_complete("{question}")))""",
    }
    for module, code in clients.items():
        try:
            there = have(module)
        except ModuleNotFoundError:
            there = False
        if not there:
            print(f"skip  {module} is not installed")
            continue
        out = python(code, gate, "hf1")
        check(f"{module} talks to it, whole and streamed", out.count("Paris") >= 2, out)
    serving.terminate()

    if a.speech and have("openai") and shutil.which("ffmpeg"):
        ws("one", "source", "import", "hf:openai/whisper-tiny.en")
        said = tmp / "said.flac"
        for wait in (10, 30, 60, 120, 0):  # the site slows down who asks often
            try:
                said.write_bytes(urllib.request.urlopen("https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac").read())
                break
            except urllib.error.HTTPError as e:
                if e.code != 429 or not wait:
                    raise
                time.sleep(wait)
        sp = port()
        hearing = subprocess.Popen([BIN, "--home", str(tmp / "one"), "serve", "openai/whisper-tiny.en", "--addr", f"127.0.0.1:{sp}"],
                                   stdout=subprocess.PIPE, stderr=open(tmp / "hear.log", "w"), text=True, env=base)
        running.append(hearing)
        next(x for x in hearing.stdout if x.startswith("listening"))
        for kind in ("flac", "wav", "mp3", "ogg", "m4a"):
            to = tmp / f"said.{kind}"
            if kind != "flac":
                more = ["-c:a", "libvorbis"] if kind == "ogg" else []
                subprocess.run(["ffmpeg", "-loglevel", "error", "-i", said, *more, to], check=True)
            out = python(f"""
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:{sp}/v1", api_key="none")
print(c.audio.transcriptions.create(model="whisper-1", file=open("{to}", "rb")).text)""", gate, "hf1")
            check(f"speech over the OpenAI client, {kind}", "dream" in out, out)
        print("      " + out.strip()[:120])
        hearing.terminate()

    if text:
        # a second user whose Hugging Face does not answer at all
        key = json.loads((tmp / "one" / "sources.json").read_text())["trusted"][0]
        ws("two", "source", "trust", key)
        time.sleep(3)
        _, gate2 = node("two", "--seed", first, env={"HF_ENDPOINT": "http://127.0.0.1:1"})
        time.sleep(2)
        again = python(transformers, gate2, "hf2").strip().splitlines()[-1]
        check("another user, without Hugging Face: the same model from the network", again == text, again)

    if a.ollama:
        op = port()
        env = {**base, "OLLAMA_MODELS": str(tmp / "ollama"), "OLLAMA_HOST": f"127.0.0.1:{op}"}
        (tmp / "ollama").mkdir()
        running.append(subprocess.Popen([a.ollama, "serve"], env=env, stdout=subprocess.DEVNULL, stderr=open(tmp / "ollama.log", "w")))
        time.sleep(4)

        def ask(model):
            q = json.dumps({"model": model, "stream": False, "options": {"temperature": 0, "num_predict": 24},
                            "messages": [{"role": "user", "content": "What is the capital of France?"}]}).encode()
            r = urllib.request.Request(f"http://127.0.0.1:{op}/api/chat", q, {"Content-Type": "application/json"})
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            return json.load(opener.open(r, timeout=200))["message"]["content"]

        m = f"127.0.0.1:{gate}/{GGUF}:Q4_K_M"
        r = subprocess.run([a.ollama, "pull", m, "--insecure"], capture_output=True, text=True, env=env, timeout=400)
        check("ollama pull from the gateway", r.returncode == 0, r.stderr)
        said = ask(m)
        check(f"and it answers with its chat template ({said[:40]!r})", "Paris" in said, said)
        out = ws("one", "use", GGUF, "--in", "ollama", "--name", "smol", "--ollama", f"127.0.0.1:{op}")
        check("weightswarm use --in ollama", "ollama run smol" in out and "Paris" in ask("smol"), out)
        # what Ollama has, offered to the network without a copy
        subprocess.run([BIN, "--home", str(tmp / "three"), "register", "--app", "ollama", "--license", "apache-2.0", "--offline"],
                       env={**base, "OLLAMA_MODELS": str(tmp / "ollama")}, check=True, stdout=subprocess.DEVNULL)
        s = ws("three", "status")
        check("Ollama's models registered where they lie", "registered  smol@latest" in s and "objects   0" in s, s)
    else:
        print("skip  Ollama: give its path with --ollama")
    print("ok")
finally:
    for p in running:
        p.terminate()
    for p in running:
        p.wait(20)
    shutil.rmtree(tmp, ignore_errors=True)
