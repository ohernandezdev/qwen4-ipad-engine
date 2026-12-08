#!/usr/bin/env python3
"""Build the committed test fixtures from the real unsloth/Qwen4-35B-A3B-GGUF files.

Everything here is fetched with HTTP range requests from a pinned Hugging Face
revision, so no multi-GB download is needed:

  * <quant>.header.gguf   slim real header: the GGUF preamble, every KV entry
                          whose serialized size is <= 64 KiB, and every tensor
                          info, byte for byte. Only n_kv is rewritten. The four
                          dropped KV entries (tokenizer tokens/token_type/merges
                          and the chat template, ~11 MB) are listed with their
                          sha256 in manifest.json.
  * engram.header.gguf    the full real header of the Engram split (173 bytes).
  * UD-IQ1_M.samples.bin  real bytes of a few small blk.0 tensors.
  * engram.rows.bin       real IQ4_NL rows of the Engram table for a fixed token
                          sequence (the 16 rows each token gathers).
  * manifest.json         provenance, file sizes, sha256s, and the expected
                          values computed by this script and by gguf-py
                          (llama.cpp's own Python package) as an oracle.

Usage: make_fixtures.py <raw-header-dir> <out-dir>
  raw-header-dir holds <quant>.p1.head (>= header_end bytes of split 1) and
  UD-IQ1_M.p2.head, fetched with curl -r. Run with gguf-py importable to
  enable the oracle cross-check (pip install gguf numpy).
"""
import hashlib
import json
import os
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_ref  # noqa: E402

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
REVISION = "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c"
BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}"

# Exact sizes and LFS sha256 from the HF tree API at REVISION.
FILES = {
    "UD-IQ1_S": (9752076384, "4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee"),
    "UD-IQ1_M": (10825818208, "0853d8fb30bf39283ae641ace1a882db3525618c7a3e08c0dd56c9d4655810fe"),
    "UD-IQ2_XS": (12954108000, "790e2aa968be66f52fd0a0c0d34d41f7f4c1695e63bdb6e72212027076a2b155"),
    "UD-IQ3_S": (18288935008, "f90fbe8b2910dab37fb5302320f68282c760370834011f3b914f07641f02380b"),
    "UD-Q4_K_M": (23664328800, "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433"),
}
ENGRAM = (11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")
DROP_KV_ABOVE = 64 * 1024
SAMPLE_TENSORS = ["blk.0.ssm_a", "blk.0.ssm_dt.bias", "blk.0.ssm_norm.weight",
                  "blk.0.ffn_gate_inp_shexp.weight"]
# Fixed token sequence for the Engram gather fixture. 248044 is ple.eos_token_id,
# so the 5th token's window is cut (EOS resets the n-gram context).
ENGRAM_TOKENS = [9707, 11, 1879, 248044, 553]


def url(quant, part):
    return f"{BASE}/{quant}/Qwen4-35B-A3B-{quant}-0000{part}-of-00002.gguf"


def fetch(u, start, length):
    out = subprocess.run(["curl", "-sfL", "-r", f"{start}-{start + length - 1}", u],
                         check=True, capture_output=True).stdout
    if len(out) != length:
        raise RuntimeError(f"short read {len(out)} != {length} from {u}")
    return out


def sha(b):
    return hashlib.sha256(b).hexdigest()


def slim(buf, h):
    keep = []
    dropped = []
    for k, (a, b, t) in h["kv_spans"].items():
        if b - a > DROP_KV_ABOVE:
            v = h["kv"][k]
            dropped.append({"key": k, "value_type": t, "bytes": b - a, "sha256": sha(buf[a:b]),
                            "array_len": v["len"] if isinstance(v, dict) else None})
        else:
            keep.append(buf[a:b])
    pre = buf[:4] + buf[4:8] + buf[8:16] + struct.pack("<Q", len(keep))
    out = pre + b"".join(keep) + buf[h["tensor_info_start"]:h["header_end"]]
    return out, dropped


def ple_rows(kv, tokens):
    """Port of llm_graph_input_qwen4exp_ple::set_input (llama.cpp src/models/qwen4exp.cpp)."""
    n_gram = kv["qwen4exp.ple.ngram_size"]
    per = kv["qwen4exp.ple.heads_per_ngram"]
    eos = kv["qwen4exp.ple.eos_token_id"]
    mult = kv["qwen4exp.ple.layer_multipliers"]["head"]
    offs = kv["qwen4exp.ple.head_offsets"]["head"]
    vocab = kv["qwen4exp.ple.head_vocab_sizes"]["head"]
    n_heads = (n_gram - 1) * per
    assert len(offs) >= n_heads or kv["qwen4exp.ple.head_offsets"]["len"] == n_heads
    rows = []
    for i, tok in enumerate(tokens):
        ctx = [tok]
        cut = False
        for s in range(1, n_gram):
            t = tokens[i - s] if i - s >= 0 else -1
            t = -1 if cut else t
            cut = cut or t < 0 or t == eos
            ctx.append(eos if cut else t)
        r = []
        for n in range(2, n_gram + 1):
            mixed = (ctx[0] * mult[0]) & 0xFFFFFFFFFFFFFFFF
            for j in range(1, n):
                mixed ^= (ctx[j] * mult[j]) & 0xFFFFFFFFFFFFFFFF
            for g in range(per):
                h = (n - 2) * per + g
                r.append(mixed % vocab[h] + offs[h])
        rows.append(r)
    return rows


def full_array(buf, h, key):
    """Re-read a KV array in full (gguf_ref keeps only the first 8 items)."""
    a, b, _ = h["kv_spans"][key]
    r = gguf_ref.Reader(buf[a:b])
    r.s()
    r.u("<I")
    et = r.u("<I")
    n = r.u("<Q")
    return [r.value(et) for _ in range(n)]


def oracle_check(quant, prefix, size, h):
    """Cross-check gguf_ref against gguf-py on a sparse file of the real size."""
    try:
        from gguf import GGUFReader
    except ImportError:
        return "skipped (gguf-py not importable)"
    tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"{quant}.sparse.gguf")
    with open(tmp, "wb") as f:
        f.write(prefix)
        f.truncate(size)
    try:
        r = GGUFReader(tmp)
        if r.data_offset != h["data_offset"]:
            raise AssertionError(f"data_offset {r.data_offset} != {h['data_offset']}")
        ours = {t["name"]: t for t in h["tensors"]}
        if len(r.tensors) != len(ours):
            raise AssertionError("tensor count differs")
        for t in r.tensors:
            o = ours[t.name]
            if (list(map(int, t.shape)) != o["dims"] or t.tensor_type.value != o["type_id"]
                    or int(t.data_offset) != h["data_offset"] + o["offset"] or int(t.n_bytes) != o["nbytes"]):
                raise AssertionError(f"tensor {t.name} differs from gguf-py")
        return f"ok ({len(r.tensors)} tensors, {len(r.fields)} fields)"
    finally:
        os.remove(tmp)


def main():
    raw, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    man = {"repo": REPO, "revision": REVISION, "drop_kv_above_bytes": DROP_KV_ABOVE, "quants": {}}
    headers = {}
    for quant, (size, lfs) in FILES.items():
        buf = open(os.path.join(raw, f"{quant}.p1.head"), "rb").read()
        h = gguf_ref.parse(buf, size)
        headers[quant] = (buf, h)
        s, dropped = slim(buf, h)
        hs = gguf_ref.parse(s)  # the slim fixture must itself parse
        assert [t["name"] for t in hs["tensors"]] == [t["name"] for t in h["tensors"]]
        open(os.path.join(out, f"{quant}.header.gguf"), "wb").write(s)
        man["quants"][quant] = {
            "file": f"{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf",
            "file_size": size, "lfs_sha256": lfs, "original_header_bytes": h["header_end"],
            "original_header_sha256": sha(buf[:h["header_end"]]),
            "original_n_kv": h["n_kv"], "data_offset": h["data_offset"], "data_bytes": h["data_bytes"],
            "n_tensors": h["n_tensors"], "dropped_kv": dropped,
            "fixture_bytes": len(s), "fixture_sha256": sha(s),
            "oracle_gguf_py": oracle_check(quant, buf[:h["header_end"]], size, h),
        }
        print(quant, man["quants"][quant]["oracle_gguf_py"], f"fixture={len(s)}B")

    # Engram split header (tiny, kept whole)
    p2 = open(os.path.join(raw, "UD-IQ1_M.p2.head"), "rb").read()
    he = gguf_ref.parse(p2, ENGRAM[0])
    open(os.path.join(out, "engram.header.gguf"), "wb").write(p2[:he["header_end"]])
    man["engram"] = {"file": "UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00002-of-00002.gguf",
                     "file_size": ENGRAM[0], "lfs_sha256": ENGRAM[1],
                     "data_offset": he["data_offset"], "header_bytes": he["header_end"]}

    # Real tensor bytes for a few small blk.0 tensors of UD-IQ1_M
    buf, h = headers["UD-IQ1_M"]
    byname = {t["name"]: t for t in h["tensors"]}
    blob = b""
    samples = []
    for n in SAMPLE_TENSORS:
        t = byname[n]
        absolute = h["data_offset"] + t["offset"]
        data = fetch(url("UD-IQ1_M", 1), absolute, t["nbytes"])
        samples.append({"name": n, "absolute_offset": absolute, "nbytes": t["nbytes"],
                        "blob_offset": len(blob), "sha256": sha(data),
                        "first_values": list(struct.unpack(f"<{min(8, t['nbytes'] // 4)}f", data[:32]))})
        blob += data
    open(os.path.join(out, "UD-IQ1_M.samples.bin"), "wb").write(blob)
    man["samples"] = samples

    # Engram rows for ENGRAM_TOKENS, plus gguf-py dequantization as the oracle
    kv = dict(h["kv"])
    for k in ("qwen4exp.ple.layer_multipliers", "qwen4exp.ple.head_offsets", "qwen4exp.ple.head_vocab_sizes"):
        kv[k] = {"head": full_array(buf, h, k)}
    rows = ple_rows(kv, ENGRAM_TOKENS)
    row_bytes = 128 // 32 * 18
    rblob = b""
    for r in rows:
        for idx in r:
            rblob += fetch(url("UD-IQ1_M", 2), he["data_offset"] + idx * row_bytes, row_bytes)
    open(os.path.join(out, "engram.rows.bin"), "wb").write(rblob)
    eng = {"tokens": ENGRAM_TOKENS, "rows": rows, "row_bytes": row_bytes, "sha256": sha(rblob)}
    try:
        import numpy as np
        from gguf.quants import dequantize
        from gguf.constants import GGMLQuantizationType as T
        arr = np.frombuffer(rblob, dtype=np.uint8).reshape(-1, row_bytes)
        deq = dequantize(arr, T.IQ4_NL)
        eng["oracle"] = "gguf-py gguf.quants.dequantize(IQ4_NL)"
        eng["dequant_first_row"] = [float(x) for x in deq[0]]
        eng["dequant_row_sums"] = [float(x) for x in deq.astype(np.float64).sum(axis=1)]
    except ImportError:
        eng["oracle"] = "skipped"
    man["engram_rows"] = eng

    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print("engram rows", len(rblob), "bytes; oracle:", eng["oracle"])


if __name__ == "__main__":
    main()
