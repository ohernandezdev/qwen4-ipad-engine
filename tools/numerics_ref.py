#!/usr/bin/env python3
"""Independent numpy references for the CPU/Metal kernels. Writes
Tests/Fixtures/numerics_vectors.json.

The gated delta rule is written here in matrix form (S <- S*exp(g);
d = beta*(v - S^T k); S <- S + k d^T; o = S^T q / sqrt(S)), which is a
different formulation from the per-element loop in ggml-cpu/ops.cpp that
Qwen4Core.Reference ports, so agreement checks both.

Usage: numerics_ref.py <out.json>   (needs numpy)
"""
import json
import sys

import numpy as np


def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(x)))


def l2(x, eps):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def gdn_step(S, q, k, v, g, beta, qk_heads):
    """S: [H, d, d] with S[h][i][j] (NOT transposed). q,k: [Hqk, d]. v: [H, d]."""
    H, d, _ = S.shape
    out = np.zeros((H, d), dtype=np.float64)
    S = S.copy()
    for h in range(H):
        qh, kh = q[h % qk_heads], k[h % qk_heads]
        S[h] *= np.exp(g[h])
        delta = (v[h] - S[h].T @ kh) * beta[h]
        S[h] += np.outer(kh, delta)
        out[h] = (S[h].T @ qh) / np.sqrt(d)
    return S, out


def main():
    rng = np.random.default_rng(20261208)
    d, qk, H = 8, 2, 4
    S0 = rng.normal(0, 0.1, (H, d, d))
    q = l2(rng.normal(size=(qk, d)), 1e-6)
    k = l2(rng.normal(size=(qk, d)), 1e-6)
    v = rng.normal(size=(H, d))
    alpha = rng.normal(size=H)
    dt_bias = rng.normal(size=H)
    ssm_a = -np.exp(rng.normal(size=H))           # ssm_a = -exp(A_log), as in the GGUF
    beta_raw = rng.normal(size=H)
    g = softplus(alpha + dt_bias) * ssm_a
    beta = 1 / (1 + np.exp(-beta_raw))
    S1, o1 = gdn_step(S0, q, k, v, g, beta, qk)
    S2, o2 = gdn_step(S1, q[::-1].copy(), k, v * 0.5, g, beta, qk)  # second step, different inputs

    def transposed(S):  # ggml layout: state[h][j*d + i] = S[h][i][j]
        return np.transpose(S, (0, 2, 1)).reshape(-1)

    x = rng.normal(size=64)
    w = rng.normal(size=64)
    eps = 1e-6
    rms = x / np.sqrt(np.mean(x * x) + eps) * w

    logits = rng.normal(size=256)
    p = np.exp(logits - logits.max())
    p /= p.sum()
    top = np.argsort(-p, kind="stable")[:8]
    wts = p[top] / p[top].sum()

    out = {
        "deltanet": {
            "S": d, "qk_heads": qk, "v_heads": H,
            "state0": transposed(S0).tolist(), "q": q.reshape(-1).tolist(), "k": k.reshape(-1).tolist(),
            "v": v.reshape(-1).tolist(), "g": g.tolist(), "beta": beta.tolist(),
            "out1": o1.reshape(-1).tolist(), "state1": transposed(S1).tolist(),
            "q2": q[::-1].reshape(-1).tolist(), "v2": (v * 0.5).reshape(-1).tolist(),
            "out2": o2.reshape(-1).tolist(), "state2": transposed(S2).tolist(),
            "alpha": alpha.tolist(), "dt_bias": dt_bias.tolist(), "ssm_a": ssm_a.tolist(),
            "beta_raw": beta_raw.tolist(),
        },
        "rmsnorm": {"x": x.tolist(), "w": w.tolist(), "eps": eps, "y": rms.tolist()},
        "router": {"logits": logits.tolist(), "k": 8, "experts": top.tolist(), "weights": wts.tolist()},
    }
    json.dump(out, open(sys.argv[1], "w"))


if __name__ == "__main__":
    main()
