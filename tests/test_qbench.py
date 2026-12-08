"""Linux tests for ashell/qbench.py against sparse files built from the real
header fixtures (apparent size = real tensor layout, zero disk use)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FX = os.path.join(ROOT, "Tests", "Fixtures")
sys.path.insert(0, os.path.join(ROOT, "ashell"))
import gguf_ref  # noqa: E402
import qbench  # noqa: E402


def sparse_copy(src, dst):
    buf = open(os.path.join(FX, src), "rb").read()
    h = gguf_ref.parse(buf)
    with open(dst, "wb") as f:
        f.write(buf)
        f.truncate(h["data_offset"] + h["data_bytes"])
    return h


class QBenchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.tmp.name
        sparse_copy("UD-IQ1_S.header.gguf", os.path.join(d, "main.gguf"))
        sparse_copy("engram.header.gguf", os.path.join(d, "engram.gguf"))
        cls.job = os.path.join(d, "job.json")
        json.dump({"job_id": "t1", "main": "main.gguf", "engram": "engram.gguf",
                   "probes": ["env", "seq", "engram", "experts", "replay", "mem"],
                   "seconds": 0.3, "tokens": 8, "replay_tokens": 2, "mem_bytes": 1 << 20,
                   "mem_seconds": 0.2}, open(cls.job, "w"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_engram_hash_matches_fixture(self):
        mm = qbench.ModelMap(os.path.join(self.tmp.name, "main.gguf"), os.path.join(self.tmp.name, "engram.gguf"))
        man = json.load(open(os.path.join(FX, "manifest.json")))["engram_rows"]
        t = man["tokens"]
        self.assertEqual(mm.engram_rows_for([t[2], t[1], t[0]]), man["rows"][2])
        self.assertEqual(mm.engram_row, 72)
        self.assertEqual(len(mm.layers), 40)
        exp = json.load(open(os.path.join(FX, "plan_expected.json")))["quants"]["UD-IQ1_S"]
        per_tok = exp["plans"]["ipad-m4-8gb-256gb/expert-stream"]["per_token"]["routed_active_bytes"]
        self.assertEqual(mm.expert_bytes_per_token(), per_tok)

    def test_run_writes_progress_result_and_resumes(self):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "ashell", "qbench.py"), "run", self.job],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = os.path.join(self.tmp.name, "out", "t1")
        res = json.load(open(os.path.join(out, "result.json")))["probes"]
        for p in ("env", "seq", "engram", "experts", "replay", "mem"):
            self.assertIn(p, res)
            self.assertNotIn("error", res[p], res[p])
        self.assertEqual(res["engram"]["reads_per_token"], 16)
        self.assertEqual(res["replay"]["tokens"], 2)
        self.assertGreater(res["experts"]["bytes"], 0)
        lines = [json.loads(l) for l in open(os.path.join(out, "progress.jsonl"))]
        self.assertEqual(lines[-1]["event"], "done")
        # second run resumes: no probe is started again
        subprocess.run([sys.executable, os.path.join(ROOT, "ashell", "qbench.py"), "run", self.job], check=True,
                       capture_output=True)
        lines2 = [json.loads(l) for l in open(os.path.join(out, "progress.jsonl"))][len(lines):]
        self.assertFalse([l for l in lines2 if l["event"] == "probe_start"])
        self.assertEqual(lines2[-1]["event"], "done")


if __name__ == "__main__":
    unittest.main()
