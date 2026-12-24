"""Load models into PyTorch engines straight from a WeightSwarm store: no exported copy, every byte hash-checked.

transformers:

    import weightswarm_loader as wl
    model = wl.from_pretrained("mymodel@1", dtype="auto")

vLLM (the package registers the format through vLLM's plugin entry point; without installing it, call register_vllm()):

    python3 -m weightswarm_loader prepare mymodel@1 ./mymodel     # configuration and tokenizer only, no weights
    vllm serve ./mymodel --load-format weightswarm

SGLang (its engine takes a loader class; there is no command-line name for one):

    import sglang, weightswarm_loader as wl
    engine = sglang.Engine(model_path=wl.prepare("mymodel@1", "./mymodel"), load_format=wl.sglang_loader())

Tested against transformers here. The vLLM and SGLang classes were written from the sources of vLLM 0.35 and SGLang 1.0 and
tested against stand-ins for their base classes, not inside those engines (they need a GPU).
"""
from __future__ import annotations

import json
import os
import sys

import weightswarm as ws

MARKER = "weightswarm.json"
_WEIGHTS = (".safetensors", ".safetensors.index.json", ".gguf", ".bin", ".pt", ".pth")


def _dtype(name: str):
    import torch

    known = {
        "F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16", "F8_E4M3": "float8_e4m3fn",
        "F8_E5M2": "float8_e5m2", "I64": "int64", "I32": "int32", "I16": "int16", "I8": "int8", "U64": "uint64",
        "U32": "uint32", "U16": "uint16", "U8": "uint8", "BOOL": "bool",
    }
    t = getattr(torch, known.get(name, ""), None)
    if t is None:
        raise ws.WeightSwarmError(
            ws.Status.INVALID_ARGUMENT,
            f"PyTorch has no dtype for {name}; quantized GGUF tensors need an engine that reads them",
        )
    return t


def tensors(provider: "ws.Provider", names=None, ahead: int = 8):
    """Yields `(name, torch.Tensor)`. The next `ahead` tensors are fetched in the background meanwhile."""
    import torch

    names = list(provider.tensor_names()) if names is None else list(names)
    for i, name in enumerate(names):
        if ahead and i % ahead == 0:
            provider.prefetch(names[i : i + 2 * ahead])
        info = provider.tensor_info(name)
        t = torch.empty(info["shape"], dtype=_dtype(info["dtype"]))
        if t.numel():
            provider.read_tensor_into(name, t.reshape(-1).view(torch.uint8).numpy())
        yield name, t


def prepare(reference: str, directory: str, home: str | None = None) -> str:
    """Writes the model's configuration and tokenizer files (everything except weights) into `directory`, with a note saying
    which stored model the weights come from. Returns the directory."""
    root = os.path.realpath(directory)
    os.makedirs(root, exist_ok=True)
    with ws.Store(home) as store, store.provider(reference) as p:
        m = p.manifest()
        for f in m["files"]:
            if f["path"].endswith(_WEIGHTS):
                continue
            dest = os.path.realpath(os.path.join(root, *f["path"].split("/")))
            if os.path.commonpath([root, dest]) != root:
                raise ws.WeightSwarmError(ws.Status.INVALID_ARGUMENT, f"unsafe path in the manifest: {f['path']!r}")
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "wb") as out:
                out.write(p.read_range(f["path"], 0, f["size"]) if f["size"] else b"")
        with store.session(reference) as s:
            exact = s.info()["root"]
    note = {"reference": exact, "name": f"{m['name']}@{m['revision']}", "home": home}
    with open(os.path.join(root, MARKER), "w", encoding="utf-8") as out:
        json.dump(note, out, indent=2)
    return directory


def _source(directory: str) -> dict:
    try:
        with open(os.path.join(directory, MARKER), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"{directory!r} has no {MARKER}; make it with `python3 -m weightswarm_loader prepare MODEL DIRECTORY`"
        ) from None


def tensors_for(directory: str):
    """The weights of the model a prepared directory points at."""
    src = _source(directory)
    with ws.Store(src.get("home")) as store, store.provider(src["reference"]) as p:
        yield from tensors(p)


def from_pretrained(reference: str, cls=None, home: str | None = None, **kwargs):
    """A transformers model with its weights read from the store. `cls` defaults to AutoModelForCausalLM."""
    import tempfile

    if cls is None:
        from transformers import AutoModelForCausalLM as cls
    with tempfile.TemporaryDirectory() as d:
        prepare(reference, d, home)
        with ws.Store(home) as store, store.provider(reference) as p:
            state = dict(tensors(p))
        from transformers import AutoConfig

        config = kwargs.pop("config", None) or AutoConfig.from_pretrained(d)
        # the Auto classes want a path or a name to look at; the class they stand for takes weights from memory
        mapping = getattr(cls, "_model_mapping", None)
        if mapping is not None:
            cls = mapping[type(config)]
        return cls.from_pretrained(None, config=config, state_dict=state, **kwargs)


def vllm_loader():
    """The loader class for vLLM."""
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader

    class WeightSwarmLoader(BaseModelLoader):
        def download_model(self, model_config) -> None:
            _source(model_config.model)

        def load_weights(self, model, model_config) -> None:
            loaded = model.load_weights(tensors_for(model_config.model))
            if loaded is not None and getattr(model_config, "quantization", None) is None:
                missing = {n for n, _ in model.named_parameters()} - set(loaded)
                if missing:
                    raise ValueError(f"weights missing from the stored model: {sorted(missing)[:10]}")

    return WeightSwarmLoader


def register_vllm() -> None:
    """Makes `--load-format weightswarm` known to vLLM. Also the target of the `vllm.general_plugins` entry point."""
    from vllm.model_executor.model_loader import register_model_loader

    register_model_loader("weightswarm")(vllm_loader())


def sglang_loader():
    """The loader class for SGLang: its default loader with the weights coming from the store."""
    global WeightSwarmSglangLoader
    from sglang.srt.model_loader.loader import DefaultModelLoader

    class WeightSwarmSglangLoader(DefaultModelLoader):
        def download_model(self, model_config) -> None:
            _source(model_config.model_path)

        def resolve_model_weights(self, model_config, model):
            return ()

        def _get_all_weights(self, model_config, model):
            yield from tensors_for(model_config.model_path)

    # the engine hands the class to worker processes by name
    WeightSwarmSglangLoader.__qualname__ = "WeightSwarmSglangLoader"
    return WeightSwarmSglangLoader


def __getattr__(name: str):
    if name == "WeightSwarmSglangLoader":
        return sglang_loader()
    raise AttributeError(name)


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="weightswarm_loader", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare", help="write a model's configuration and tokenizer files, without its weights")
    pr.add_argument("reference")
    pr.add_argument("directory")
    pr.add_argument("--home", default=os.environ.get("WEIGHTSWARM_HOME"))
    a = ap.parse_args(argv)
    print(prepare(a.reference, a.directory, a.home))
    return 0


if __name__ == "__main__":
    sys.exit(main())
