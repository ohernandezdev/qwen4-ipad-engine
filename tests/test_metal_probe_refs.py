"""The numpy references inside ashell/metal_probe.py are what the Metal
kernels are judged against on the iPad, so they are checked here first
against the fixtures (gguf-py dequant, independent numerics vectors).
Needs numpy; skipped otherwise."""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FX = os.path.join(ROOT, "Tests", "Fixtures")
sys.path.insert(0, os.path.join(ROOT, "ashell"))
try:
    import numpy as np
    import metal_probe
except ImportError:  # pragma: no cover
    np = None


@unittest.skipIf(np is None, "numpy not installed")
class MetalProbeRefs(unittest.TestCase):
    def test_iq4nl_dequant_matches_gguf_py(self):
        man = json.load(open(os.path.join(FX, "manifest.json")))["engram_rows"]
        raw = open(os.path.join(FX, "engram.rows.bin"), "rb").read()
        W = metal_probe.deq_iq4nl(raw, 128)
        self.assertEqual(W.shape, (80, 128))
        np.testing.assert_array_equal(W[0], np.array(man["dequant_first_row"], np.float32))
        np.testing.assert_allclose(W.astype(np.float64).sum(axis=1), man["dequant_row_sums"], atol=1e-4)

    def test_gdn_ref_matches_numerics_vectors(self):
        v = json.load(open(os.path.join(FX, "numerics_vectors.json")))["deltanet"]
        S, qk, H = v["S"], v["qk_heads"], v["v_heads"]
        M = np.array(v["state0"]).reshape(H, S, S)
        q, k = np.array(v["q"]).reshape(qk, S), np.array(v["k"]).reshape(qk, S)
        M1, o1 = metal_probe.gdn_ref(M, q, k, np.array(v["v"]).reshape(H, S), np.array(v["g"]), np.array(v["beta"]), qk)
        np.testing.assert_allclose(o1.reshape(-1), v["out1"], atol=1e-9)
        np.testing.assert_allclose(M1.reshape(-1), v["state1"], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
