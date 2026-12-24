"""Run by crates/ws-ffi/tests/integrations.rs, which builds the store. Needs torch; the transformers part needs transformers.
vLLM's and SGLang's base classes are replaced by stand-ins with the same method signatures."""
import json
import os
import pickle
import sys
import tempfile
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weightswarm as ws  # noqa: E402
import weightswarm_loader as wl  # noqa: E402

HOME = os.environ["WEIGHTSWARM_HOME"]


def module(name, **attrs):
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        sys.modules.setdefault(".".join(parts[:i]), types.ModuleType(".".join(parts[:i])))
    sys.modules[name].__dict__.update(attrs)


class Model:
    """What an engine's model offers a loader."""

    def __init__(self, names):
        self.names, self.got = names, {}

    def named_parameters(self):
        return [(n, None) for n in self.names]

    def load_weights(self, weights):
        self.got = {n: t.clone() for n, t in weights}
        return set(self.got)


class Loaders(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        wl.prepare("loadme", self.dir.name, HOME)
        self.config = types.SimpleNamespace(model=self.dir.name, model_path=self.dir.name, quantization=None)
        with ws.Store(HOME) as s, s.provider("loadme") as p:
            self.names = list(p.tensor_names())

    def test_prepare_writes_everything_but_weights(self):
        have = os.listdir(self.dir.name)
        self.assertIn("config.json", have)
        self.assertIn("weightswarm.json", have)
        self.assertFalse([f for f in have if f.endswith(".safetensors")])
        with self.assertRaises(FileNotFoundError):
            next(wl.tensors_for(tempfile.gettempdir()))

    def test_vllm(self):
        class Base:
            def __init__(self, load_config):
                self.load_config = load_config

        known = {}
        module("vllm.model_executor.model_loader.base_loader", BaseModelLoader=Base)
        module(
            "vllm.model_executor.model_loader",
            register_model_loader=lambda name: lambda cls: known.setdefault(name, cls),
        )
        wl.register_vllm()
        loader = known["weightswarm"](None)
        loader.download_model(self.config)
        m = Model(self.names)
        loader.load_weights(m, self.config)
        self.assertEqual(sorted(m.got), sorted(self.names))
        with self.assertRaises(ValueError):
            loader.load_weights(Model(self.names + ["not.there"]), self.config)

    def test_sglang(self):
        class Default:
            def __init__(self, load_config):
                self.load_config = load_config

            def load_model(self, *, model_config, device_config):
                m = Model([])
                m.load_weights(self._get_all_weights(model_config, m))
                return m

        module("sglang.srt.model_loader.loader", DefaultModelLoader=Default)
        cls = wl.sglang_loader()
        self.assertEqual(sorted(cls(None).load_model(model_config=self.config, device_config=None).got), sorted(self.names))
        self.assertIs(pickle.loads(pickle.dumps(cls)), cls)

    def test_transformers_gives_the_same_logits_as_loading_the_files(self):
        try:
            import torch
            from transformers import AutoModelForCausalLM
        except ImportError:
            self.skipTest("transformers is not installed")
        ours = wl.from_pretrained("loadme", home=HOME, dtype=torch.float32)
        theirs = AutoModelForCausalLM.from_pretrained(os.environ["WS_TEST_SOURCE"], dtype=torch.float32)
        ids = torch.tensor([[1, 5, 9, 2]])
        with torch.no_grad():
            self.assertTrue(torch.equal(ours(ids).logits, theirs(ids).logits))

    def test_session(self):
        with ws.Store(HOME) as s, s.session("loadme") as h:
            self.assertEqual(h.info()["model"]["name"], "loadme")
            self.assertIsNone(h.speculator())
            h.attach_speculator("loadme")
            with h.speculator() as d, h.provider() as p:
                self.assertEqual(d.tensor_count(), p.tensor_count())
            h.swap("loadme")
            with self.assertRaises(ws.WeightSwarmError):
                h.swap("no-such-model")
            with self.assertRaises(ws.WeightSwarmError):
                h.route_stats(0, [[1, 2]])
            self.assertIsInstance(json.dumps(s.recommend("loadme")), str)


if __name__ == "__main__":
    unittest.main()
