#!/usr/bin/env python3
"""Reference memory planner (stdlib only), the oracle for Qwen4Core.MemoryPlanner.

Reads the committed slim headers, classifies every tensor, and computes for each
quant x device x strategy: resident bytes, per-token byte budget, and theoretical
tok/s CEILINGS. Writes Tests/Fixtures/plan_expected.json; the Swift tests must
reproduce every integer exactly and every float to 1e-9 relative.

The model is documented in docs/PLANNER.md. Keep both in sync.

Usage: plan_ref.py <fixtures-dir> [--write]
"""
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_ref  # noqa: E402

QUANTS = ["UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XS", "UD-IQ3_S", "UD-Q4_K_M"]

# Device profiles. Sources in docs/PLANNER.md. Values marked assumed are replaced
# by qbench measurements on the iPad.
DEVICES = {
    "ipad-m4-8gb-256gb": dict(ram=8_000_000_000, app_budget=3_500_000_000, ram_bw=120e9,
                              flash_bw=1.6e9, flash_iops=40_000.0),
    "ipad-m4-8gb-512gb": dict(ram=8_000_000_000, app_budget=3_500_000_000, ram_bw=120e9,
                              flash_bw=2.8e9, flash_iops=40_000.0),
    "ipad-m4-16gb-1tb": dict(ram=16_000_000_000, app_budget=12_000_000_000, ram_bw=120e9,
                             flash_bw=2.8e9, flash_iops=40_000.0),
}
GPU_FLOPS = 4.0e12          # assumed M4 10-core GPU FP16 throughput
FLASH_GRANULE = 16384       # assumed NAND read granule for small random reads
SCRATCH = 256 * 1024 * 1024 # activations, logits, command buffers (assumed)
CTX = 4096
UBATCH = 512
KV_ELT = 2                  # f16 KV cache
STATE_ELT = 4               # f32 DeltaNet state (as llama.cpp)

ROLES = ["routed_expert", "shared_expert", "router", "deltanet", "attention",
         "hyper_connection", "ple_module", "token_embedding", "output_head", "mtp", "engram_table"]


def role(name, n_main_layers):
    m = re.match(r"blk\.(\d+)\.", name)
    if m and int(m.group(1)) >= n_main_layers:
        return "mtp"
    if name == "per_layer_token_embd.weight":
        return "engram_table"
    if name == "token_embd.weight":
        return "token_embedding"
    if name == "output.weight":
        return "output_head"
    if name.startswith("output_hc_") or ".hc_" in name:
        return "hyper_connection"
    if name.endswith("_exps.weight"):
        return "routed_expert"
    if "_shexp." in name:
        return "shared_expert"
    if name.endswith(".ffn_gate_inp.weight"):
        return "router"
    if ".attn_qkv_gate." in name or ".ssm_" in name:
        return "deltanet"
    if re.search(r"\.(attn_q|attn_k|attn_v|attn_output|attn_q_norm|attn_k_norm)\.weight$", name) or ".indexer." in name:
        return "attention"
    if ".ple_" in name:
        return "ple_module"
    raise ValueError(f"unclassified tensor {name}")


def elements(dims):
    n = 1
    for d in dims:
        n *= d
    return n


def full_array(buf, h, key):
    a, b, _ = h["kv_spans"][key]
    r = gguf_ref.Reader(buf[a:b])
    r.s(); r.u("<I")
    et = r.u("<I"); n = r.u("<Q")
    return [r.value(et) for _ in range(n)]


def model_facts(fx, quant):
    buf = open(os.path.join(fx, f"{quant}.header.gguf"), "rb").read()
    h = gguf_ref.parse(buf)
    kv = h["kv"]
    A = "qwen4exp."
    n_block = kv[A + "block_count"]
    n_mtp = kv[A + "nextn_predict_layers"]
    n_main = n_block - n_mtp
    recurrent = full_array(buf, h, A + "attention.recurrent_layers")[:n_main]
    by_role = {r: 0 for r in ROLES}
    elems = {r: 0 for r in ROLES}
    routed_per_layer = {}
    for t in h["tensors"]:
        r = role(t["name"], n_main)
        by_role[r] += t["nbytes"]
        elems[r] += elements(t["dims"])
        if r == "routed_expert":
            L = int(t["name"].split(".")[1])
            routed_per_layer[L] = routed_per_layer.get(L, 0) + t["nbytes"]
    E = kv[A + "expert_count"]
    k = kv[A + "expert_used_count"]
    for L, b in routed_per_layer.items():
        assert b % E == 0
    emb = next(t for t in h["tensors"] if t["name"] == "token_embd.weight")
    vocab = emb["dims"][1]
    return dict(kv=kv, n_main=n_main, n_deltanet=sum(1 for x in recurrent if x),
                n_attn=sum(1 for x in recurrent if not x), by_role=by_role, elems=elems,
                routed_expert_bytes_per_layer={L: b // E for L, b in sorted(routed_per_layer.items())},
                E=E, k=k, emb_row=emb["nbytes"] // vocab, vocab=vocab, data_bytes=h["data_bytes"])


def engram_facts(fx, kv):
    buf = open(os.path.join(fx, "engram.header.gguf"), "rb").read()
    h = gguf_ref.parse(buf)
    t = h["tensors"][0]
    assert t["name"] == "per_layer_token_embd.weight"
    heads = (kv["qwen4exp.ple.ngram_size"] - 1) * kv["qwen4exp.ple.heads_per_ngram"]
    return dict(row_bytes=t["nbytes"] // t["dims"][1], rows=t["dims"][1], nbytes=t["nbytes"],
                type=t["type"], heads=heads)


def runtime_buffers(f, ctx):
    kv = f["kv"]; A = "qwen4exp."
    kv_cache = f["n_attn"] * ctx * kv[A + "attention.head_count_kv"] * (
        kv[A + "attention.key_length"] + kv[A + "attention.value_length"]) * KV_ELT
    ratio = 4  # attention.compress_ratios for QSA layers (asserted in tests)
    indexer = f["n_attn"] * math.ceil(ctx / ratio) * kv[A + "attention.indexer.key_length"] * KV_ELT
    v_heads = kv[A + "ssm.time_step_rank"]
    dk = kv[A + "ssm.state_size"]
    dv = kv[A + "ssm.inner_size"] // v_heads
    state = f["n_deltanet"] * v_heads * dk * dv * STATE_ELT
    conv_ch = kv[A + "ssm.inner_size"] + 2 * kv[A + "ssm.group_count"] * dk
    conv = f["n_deltanet"] * (kv[A + "ssm.conv_kernel"] - 1) * conv_ch * STATE_ELT
    return dict(kv_cache=kv_cache, indexer_keys=indexer, deltanet_state=state, conv_state=conv)


def per_token_attention_traffic(f, ctx):
    kv = f["kv"]; A = "qwen4exp."
    topk = kv[A + "attention.indexer.top_k"]
    per_tok = kv[A + "attention.head_count_kv"] * (kv[A + "attention.key_length"] + kv[A + "attention.value_length"]) * KV_ELT
    kvread = f["n_attn"] * min(ctx, topk) * per_tok
    idx = f["n_attn"] * math.ceil(ctx / 4) * kv[A + "attention.indexer.key_length"] * KV_ELT
    return kvread + idx


def plan(f, eng, dev, strategy, hit_rate=0.0, ctx=CTX, ubatch=UBATCH, include_mtp=False):
    br = f["by_role"]
    dense = sum(br[r] for r in ("shared_expert", "router", "deltanet", "attention",
                                "hyper_connection", "ple_module", "output_head"))
    routed_total = br["routed_expert"]
    # MTP-layer experts have role "mtp", so they are not in routed_expert.
    routed_active = sum(b * f["k"] for b in f["routed_expert_bytes_per_layer"].values())
    rb = runtime_buffers(f, ctx)
    runtime = sum(rb.values()) + SCRATCH
    resident_weights = dense + br["token_embedding"] + (br["mtp"] if include_mtp else 0)
    max_expert = max(f["routed_expert_bytes_per_layer"].values())
    if strategy == "resident":
        resident_weights += routed_total
        staging = 0
    elif strategy == "expert-stream":
        staging = 2 * f["k"] * max_expert   # double-buffered per-layer expert staging
    else:
        raise ValueError(strategy)
    resident = resident_weights + runtime + staging
    cache_bytes = max(0, dev["app_budget"] - resident) if strategy == "expert-stream" else 0

    state_traffic = 2 * (rb["deltanet_state"] + rb["conv_state"])
    attn_traffic = per_token_attention_traffic(f, ctx)
    engram_bytes = eng["heads"] * eng["row_bytes"]
    engram_flash_bytes = eng["heads"] * max(eng["row_bytes"], FLASH_GRANULE)

    if strategy == "resident":
        flash_bytes = engram_flash_bytes
        ram_bytes = dense + f["emb_row"] + routed_active + state_traffic + attn_traffic + engram_bytes
    else:
        streamed_experts = routed_active * (1.0 - hit_rate)
        flash_bytes = streamed_experts + engram_flash_bytes
        ram_bytes = dense + f["emb_row"] + routed_active + state_traffic + attn_traffic + engram_bytes
    t_ram = ram_bytes / dev["ram_bw"]
    t_flash = max(flash_bytes / dev["flash_bw"], eng["heads"] / dev["flash_iops"])
    decode_ceiling = 1.0 / max(t_ram, t_flash)
    decode_serial = 1.0 / (t_ram + t_flash)

    # prefill: one ubatch of `ubatch` tokens
    frac = 1.0 - (1.0 - f["k"] / f["E"]) ** ubatch
    active_params = sum(f["elems"][r] for r in ("shared_expert", "router", "deltanet", "attention",
                                                  "hyper_connection", "ple_module", "output_head")) \
        + f["elems"]["routed_expert"] * f["k"] / f["E"]
    t_compute = ubatch * 2.0 * active_params / GPU_FLOPS
    pre_ram = dense + routed_total * frac + ubatch * (f["emb_row"] + engram_bytes)
    pre_flash = (routed_total * frac if strategy == "expert-stream" else 0) + ubatch * engram_flash_bytes
    t_ub = max(t_compute, pre_ram / dev["ram_bw"], pre_flash / dev["flash_bw"])
    prefill_ceiling = ubatch / t_ub

    return dict(
        strategy=strategy, hit_rate=hit_rate, ctx=ctx, ubatch=ubatch,
        resident_weight_bytes=resident_weights, runtime_bytes=runtime, staging_bytes=staging,
        resident_total_bytes=resident, app_budget_bytes=dev["app_budget"],
        fits=resident <= dev["app_budget"], expert_cache_capacity_bytes=cache_bytes,
        per_token=dict(dense_weight_bytes=dense, embedding_row_bytes=f["emb_row"],
                       routed_active_bytes=routed_active, state_traffic_bytes=state_traffic,
                       attention_traffic_bytes=attn_traffic, engram_bytes=engram_bytes,
                       engram_reads=eng["heads"], ram_bytes=ram_bytes, flash_bytes=flash_bytes),
        t_ram_s=t_ram, t_flash_s=t_flash,
        decode_tok_s_ceiling=decode_ceiling, decode_tok_s_serial=decode_serial,
        prefill_active_params=active_params, prefill_tok_s_ceiling=prefill_ceiling,
    )


def main():
    fx = sys.argv[1]
    out = {"constants": dict(GPU_FLOPS=GPU_FLOPS, FLASH_GRANULE=FLASH_GRANULE, SCRATCH=SCRATCH,
                             CTX=CTX, UBATCH=UBATCH), "devices": DEVICES, "quants": {}}
    for q in QUANTS:
        f = model_facts(fx, q)
        eng = engram_facts(fx, f["kv"])
        entry = {"by_role": f["by_role"], "elements_by_role": f["elems"], "n_main_layers": f["n_main"],
                 "n_deltanet": f["n_deltanet"], "n_attention": f["n_attn"],
                 "routed_expert_bytes_per_layer": f["routed_expert_bytes_per_layer"],
                 "embedding_row_bytes": f["emb_row"], "engram": eng,
                 "runtime_buffers": runtime_buffers(f, CTX), "plans": {}}
        for dname, dev in DEVICES.items():
            for s in ("resident", "expert-stream"):
                entry["plans"][f"{dname}/{s}"] = plan(f, eng, dev, s)
        # Primary device: hypothetical expert-cache hit rates (no routing traces yet).
        primary = DEVICES["ipad-m4-8gb-256gb"]
        entry["hit_rate_sensitivity"] = {
            str(h): plan(f, eng, primary, "expert-stream", hit_rate=h)["decode_tok_s_ceiling"]
            for h in (0.25, 0.5, 0.8)}
        out["quants"][q] = entry
    if "--write" in sys.argv:
        json.dump(out, open(os.path.join(fx, "plan_expected.json"), "w"), indent=1, sort_keys=True)
    for q, e in out["quants"].items():
        for k, p in e["plans"].items():
            print(f"{q:10s} {k:34s} resident={p['resident_total_bytes']/1e9:6.2f}GB fits={str(p['fits']):5s} "
                  f"tok/token ram={p['per_token']['ram_bytes']/1e6:7.1f}MB flash={p['per_token']['flash_bytes']/1e6:7.1f}MB "
                  f"decode<={p['decode_tok_s_ceiling']:7.1f} serial={p['decode_tok_s_serial']:6.1f} prefill<={p['prefill_tok_s_ceiling']:7.1f}")


if __name__ == "__main__":
    main()
