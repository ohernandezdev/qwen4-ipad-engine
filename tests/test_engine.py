"""Linux tests for the phase-2 Python engine (engine/). Need numpy.

The forward pass itself is validated on the iPad (bench-results/) and against
llama.cpp (docs/VALIDATION.md); here we check the pieces that do not need the
21 GB model: dequantizers, the Engram hash, the forward building blocks and
the kernel tables."""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FX = os.path.join(ROOT, "Tests", "Fixtures")
sys.path.insert(0, os.path.join(ROOT, "engine"))
try:
    import numpy as np
    from model import dequant, dequant_reference, Qwen4Model
    import forward
except ImportError:  # pragma: no cover
    np = None


def random_blocks(rng, n, bb):
    """Random K-quant blocks with finite fp16 scales (d, dmin in [0, 1))."""
    a = rng.integers(0, 256, (n, bb), dtype=np.uint8)
    scales = rng.random((n, 2)).astype(np.float16).view(np.uint8).reshape(n, 4)
    a[:, 0:4] = scales
    return a


@unittest.skipIf(np is None, "numpy not installed")
class EngineTests(unittest.TestCase):
    def test_fast_kquant_dequant_is_bit_identical_to_gguf_py(self):
        rng = np.random.default_rng(1)
        for tid, bb in ((12, 144), (13, 176)):
            a = random_blocks(rng, 512, bb)
            fast = dequant(a.reshape(-1), tid, 256 * 8)
            ref = dequant_reference(a.reshape(-1), tid, 256 * 8)
            self.assertTrue(np.array_equal(fast, ref), f"type {tid}")

    def test_engram_rows_match_fixture(self):
        # model.py's hash (used by the engine) against the fixture rows, which came from
        # tools/make_fixtures.py's independent port of llama.cpp set_input.
        man = json.load(open(os.path.join(FX, "manifest.json")))["engram_rows"]

        class Stub(Qwen4Model):
            def __init__(self, h):
                kv = h["kv"]
                A = "qwen4exp."
                items = lambda k: kv[A + k]["items"]  # noqa: E731
                self.ple_ngram, self.ple_per = kv[A + "ple.ngram_size"], kv[A + "ple.heads_per_ngram"]
                self.ple_eos = kv[A + "ple.eos_token_id"]
                self.ple_mult, self.ple_offs, self.ple_vocab = items("ple.layer_multipliers"), items("ple.head_offsets"), items("ple.head_vocab_sizes")

        import gguf_ref
        h = gguf_ref.parse(open(os.path.join(FX, "UD-IQ1_M.header.gguf"), "rb").read())
        m = Stub(h)
        hist = []
        for tok, rows in zip(man["tokens"], man["rows"]):
            self.assertEqual(m.ple_rows_for(m.ple_context(hist, tok)), rows)
            hist.append(tok)

    def test_engram_rows_dequant_with_engine_path(self):
        man = json.load(open(os.path.join(FX, "manifest.json")))["engram_rows"]
        raw = open(os.path.join(FX, "engram.rows.bin"), "rb").read()
        W = dequant(np.frombuffer(raw, np.uint8), 20, 128)
        np.testing.assert_array_equal(W[0], np.array(man["dequant_first_row"], np.float32))

    def test_gdn_l2_norm_matches_llama_cpp_definition(self):
        # build_gdn_l2_norm = rms_norm(x, eps/n) / sqrt(n) == x / sqrt(|x|^2 + eps)
        rng = np.random.default_rng(2)
        x = rng.normal(size=(4, 128)).astype(np.float64)
        eps, n = 1e-6, 128
        llama = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps / n) / np.sqrt(n)
        ours = x / np.sqrt((x * x).sum(-1, keepdims=True) + eps)
        np.testing.assert_allclose(llama, ours, rtol=1e-12)

    def test_rope_neox_rotates_first_n_rot_dims_only(self):
        class M:
            n_rot, rope_base = 64, 1e7
        e = forward.Qwen4Engine.__new__(forward.Qwen4Engine)
        e.m = M()
        x = np.random.default_rng(3).normal(size=(3, 2, 256)).astype(np.float32)
        y = e.rope(x, np.array([0, 5, 1000]))
        np.testing.assert_array_equal(y[0], x[0])                        # position 0 = identity
        np.testing.assert_array_equal(y[:, :, 64:], x[:, :, 64:])        # tail untouched
        np.testing.assert_allclose(np.linalg.norm(y[..., :64], axis=-1), np.linalg.norm(x[..., :64], axis=-1), rtol=1e-5)

    def test_quant_tables_are_current(self):
        # the generated Metal tables must match what gen_quant_tables.py emits now
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "t.metal")
            subprocess.run([sys.executable, os.path.join(ROOT, "tools", "gen_quant_tables.py"), out], check=True,
                           capture_output=True)
            self.assertEqual(open(out).read(), open(os.path.join(ROOT, "Sources/Qwen4Metal/Kernels/Qwen4QuantTables.metal")).read())


if __name__ == "__main__":
    unittest.main()
