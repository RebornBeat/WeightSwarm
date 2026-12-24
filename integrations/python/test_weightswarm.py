"""Run: WEIGHTSWARM_HOME=<store with a model named by $WS_TEST_MODEL> python3 -I -m unittest integrations/python/test_weightswarm.py
(the Rust test crates/ws-ffi/tests/python.rs builds a store and runs this)."""
import hashlib
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weightswarm as ws  # noqa: E402


class Api(unittest.TestCase):
    def setUp(self):
        self.store = ws.Store(os.environ["WEIGHTSWARM_HOME"])
        self.p = self.store.provider(os.environ["WS_TEST_MODEL"])

    def tearDown(self):
        self.p.close()
        self.store.close()

    def test_tensors_match_the_expected_hash(self):
        names = list(self.p.tensor_names())
        self.assertEqual(len(names), self.p.tensor_count())
        self.assertIn(os.environ["WS_TEST_TENSOR"], names)
        data = self.p.read_tensor(os.environ["WS_TEST_TENSOR"])
        info = self.p.tensor_info(os.environ["WS_TEST_TENSOR"])
        self.assertEqual(len(data), info["byte_len"])
        self.assertEqual(hashlib.sha256(data).hexdigest(), os.environ["WS_TEST_SHA256"])

    def test_read_into_a_caller_buffer(self):
        n = self.p.tensor_info(os.environ["WS_TEST_TENSOR"])["byte_len"]
        buf = bytearray(n)
        self.p.read_tensor_into(os.environ["WS_TEST_TENSOR"], buf)
        self.assertEqual(hashlib.sha256(bytes(buf)).hexdigest(), os.environ["WS_TEST_SHA256"])

    def test_wrong_size_buffer_is_an_error_not_a_crash(self):
        with self.assertRaises(ws.WeightSwarmError):
            self.p.read_tensor_into(os.environ["WS_TEST_TENSOR"], bytearray(3))

    def test_unknown_tensor_and_model_raise(self):
        with self.assertRaises(ws.WeightSwarmError) as c:
            self.p.tensor_info("no.such.tensor")
        self.assertEqual(c.exception.status, ws.Status.NOT_FOUND)
        with self.assertRaises(ws.WeightSwarmError):
            self.store.provider("no-such-model")

    def test_prefetch_and_residency_and_stats(self):
        name = os.environ["WS_TEST_TENSOR"]
        r = self.p.prefetch([name], wait=True)
        self.assertTrue(r["finished"])
        self.assertEqual(r["failed"], 0)
        self.assertIn(self.p.residency(name)["state"], ("local", "resident"))
        self.assertIsInstance(self.p.stats(), dict)


if __name__ == "__main__":
    unittest.main()
