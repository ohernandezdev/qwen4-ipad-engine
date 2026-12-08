#!/usr/bin/env python3
"""Reference GGUF header parser (stdlib only).

This is the independent oracle for the Swift `Qwen4Core` parser. It parses a
GGUF file *prefix* (header + KV + tensor infos), so it works on the first few
MB of a multi-GB file fetched with an HTTP range request.

Usage:
  gguf_ref.py dump  <file-or-prefix> [--file-size N]      human summary
  gguf_ref.py json  <file-or-prefix> [--file-size N]      summary as JSON
  gguf_ref.py cut   <file-or-prefix> <out>                write header-only prefix

`--file-size` is the real size of the full remote file. When given, the
parser checks that the tensor data tiles the file exactly (data_offset +
last tensor offset + last tensor size, padded, == file size).
"""
import json
import struct
import sys

GGUF_MAGIC = b"GGUF"

# ggml type id -> (name, block_size, bytes_per_block). Source: ggml/include/ggml.h
# and ggml/src/ggml.c type_traits in llama.cpp. Unknown ids fail loudly.
GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
}

# GGUF metadata value types
T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
SCALAR = {T_U8: "<B", T_I8: "<b", T_U16: "<H", T_I16: "<h", T_U32: "<I", T_I32: "<i",
          T_F32: "<f", T_BOOL: "<?", T_U64: "<Q", T_I64: "<q", T_F64: "<d"}


class Truncated(Exception):
    pass


class Reader:
    def __init__(self, buf):
        self.b = buf
        self.p = 0

    def take(self, n):
        if self.p + n > len(self.b):
            raise Truncated(f"need {n} bytes at {self.p}, have {len(self.b) - self.p}")
        v = self.b[self.p:self.p + n]
        self.p += n
        return v

    def u(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def s(self):
        n = self.u("<Q")
        return self.take(n).decode("utf-8")

    def value(self, t):
        if t in SCALAR:
            return self.u(SCALAR[t])
        if t == T_STR:
            return self.s()
        if t == T_ARR:
            et = self.u("<I")
            n = self.u("<Q")
            if n <= 4096:
                items = [self.value(et) for _ in range(n)]
                return {"array_type": et, "len": n, "head": items[:8], "items": items}
            return self._skip_array(et, n)
        raise ValueError(f"unknown GGUF value type {t}")

    def _skip_array(self, et, n):
        head = []
        for i in range(n):
            v = self.value(et)
            if i < 8:
                head.append(v)
        return {"array_type": et, "len": n, "head": head}


def nbytes(ggml_type, dims):
    if ggml_type not in GGML_TYPES:
        raise ValueError(f"unknown ggml type id {ggml_type}")
    _, bs, tsz = GGML_TYPES[ggml_type]
    n = 1
    for d in dims:
        n *= d
    if dims[0] % bs:
        raise ValueError(f"row {dims[0]} not a multiple of block {bs}")
    return n // bs * tsz


def parse(buf, file_size=None):
    r = Reader(buf)
    if r.take(4) != GGUF_MAGIC:
        raise ValueError("not a GGUF file")
    version = r.u("<I")
    n_tensors = r.u("<Q")
    n_kv = r.u("<Q")
    kv = {}
    kv_spans = {}
    for _ in range(n_kv):
        start = r.p
        k = r.s()
        t = r.u("<I")
        kv[k] = r.value(t)
        kv_spans[k] = (start, r.p, t)
    tensors = []
    tensor_info_start = r.p
    for _ in range(n_tensors):
        name = r.s()
        nd = r.u("<I")
        dims = [r.u("<Q") for _ in range(nd)]
        gt = r.u("<I")
        off = r.u("<Q")
        tensors.append({"name": name, "dims": dims, "type": GGML_TYPES[gt][0], "type_id": gt,
                        "offset": off, "nbytes": nbytes(gt, dims)})
    align = kv.get("general.alignment", 32)
    header_end = r.p
    data_offset = (header_end + align - 1) // align * align
    out = {"version": version, "n_tensors": n_tensors, "n_kv": n_kv, "alignment": align,
           "header_end": header_end, "data_offset": data_offset, "kv": kv, "tensors": tensors,
           "kv_spans": kv_spans, "tensor_info_start": tensor_info_start}
    # Tensors must be laid out in order, each aligned, without overlap.
    end = 0
    for t in sorted(tensors, key=lambda t: t["offset"]):
        if t["offset"] % align or t["offset"] < end:
            raise ValueError(f"bad offset for {t['name']}")
        end = t["offset"] + t["nbytes"]
    out["data_bytes"] = end
    out["tensor_bytes_sum"] = sum(t["nbytes"] for t in tensors)
    if file_size is not None:
        expect = data_offset + end
        if expect != file_size:
            raise ValueError(f"tensor data does not tile file: {expect} != {file_size}")
        out["file_size"] = file_size
    return out


def main(argv):
    cmd, path = argv[1], argv[2]
    fs = None
    if "--file-size" in argv:
        fs = int(argv[argv.index("--file-size") + 1])
    buf = open(path, "rb").read()
    h = parse(buf, fs)
    if cmd == "cut":
        open(argv[3], "wb").write(buf[:h["header_end"]])
        print(f"wrote {h['header_end']} bytes")
    elif cmd == "json":
        json.dump(h, sys.stdout, indent=1, default=str)
    else:
        print(f"GGUF v{h['version']} tensors={h['n_tensors']} kv={h['n_kv']} "
              f"header_end={h['header_end']} data_offset={h['data_offset']} data_bytes={h['data_bytes']}")
        for k, v in h["kv"].items():
            print(f"  {k} = {v}")
        for t in h["tensors"]:
            print(f"  T {t['name']:48s} {t['type']:8s} {t['dims']} off={t['offset']} n={t['nbytes']}")


if __name__ == "__main__":
    main(sys.argv)
