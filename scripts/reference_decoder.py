#!/usr/bin/env python3
"""Float64 reference decoder for Lattice's decode-path correctness checks.

A seeded, Llama-style toy model: RMSNorm, interleaved RoPE, grouped-query
attention, SwiGLU MLP and an LM head. It has two independent forward paths:

- full_forward: whole-sequence causal attention with an explicit mask, no cache.
- incremental_forward / step: one token at a time with a persistent KV cache,
  the shape the Metal decode loop must have.

The two paths must agree. This is the oracle the GPU path is checked against
once real weights are bound. It does not exercise Metal and does not validate
any real checkpoint's conventions (RoPE layout, weight names, eps).

Requires numpy. Run with: python3 -I scripts/reference_decoder.py
"""

import sys

import numpy as np

CONFIG = {
    "vocab": 17,
    "hidden": 16,
    "layers": 2,
    "heads": 4,
    "kv_heads": 2,
    "head_dim": 4,
    "inter": 24,
    "eps": 1e-5,
    "theta": 10_000.0,
}


def make_weights(seed=0, cfg=CONFIG):
    rng = np.random.default_rng(seed)
    h, hd = cfg["hidden"], cfg["head_dim"]

    def mat(rows, cols):
        return rng.standard_normal((rows, cols)) * 0.1

    def norm_weight():
        return 1.0 + 0.1 * rng.standard_normal(h)

    layers = []
    for _ in range(cfg["layers"]):
        layers.append({
            "attn_norm": norm_weight(),
            "wq": mat(h, cfg["heads"] * hd),
            "wk": mat(h, cfg["kv_heads"] * hd),
            "wv": mat(h, cfg["kv_heads"] * hd),
            "wo": mat(cfg["heads"] * hd, h),
            "mlp_norm": norm_weight(),
            "wg": mat(h, cfg["inter"]),
            "wu": mat(h, cfg["inter"]),
            "wd": mat(cfg["inter"], h),
        })
    return {
        "embed": mat(cfg["vocab"], h),
        "layers": layers,
        "final_norm": norm_weight(),
        "lm_head": mat(h, cfg["vocab"]),
    }


def rmsnorm(x, weight, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * weight


def silu(x):
    return x / (1.0 + np.exp(-x))


def rope(x, positions, theta):
    """Interleaved RoPE on [T, n, head_dim]; positions is a float array of length T."""
    head_dim = x.shape[-1]
    assert head_dim % 2 == 0
    freq = theta ** (-(2.0 * np.arange(head_dim // 2)) / head_dim)
    angle = positions[:, None] * freq[None, :]
    c = np.cos(angle)[:, None, :]
    s = np.sin(angle)[:, None, :]
    xe = x[..., 0::2]
    xo = x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = xe * c - xo * s
    out[..., 1::2] = xe * s + xo * c
    return out


def full_forward(weights, tokens, cfg=CONFIG):
    """Whole-sequence causal forward. Returns logits [T, vocab]."""
    T = len(tokens)
    H, KV, hd = cfg["heads"], cfg["kv_heads"], cfg["head_dim"]
    group = H // KV
    scale = 1.0 / np.sqrt(hd)
    pos = np.arange(T, dtype=np.float64)
    causal_mask = np.triu(np.ones((T, T), dtype=bool), k=1)

    x = weights["embed"][np.asarray(tokens)]
    for layer in weights["layers"]:
        n = rmsnorm(x, layer["attn_norm"], cfg["eps"])
        q = rope((n @ layer["wq"]).reshape(T, H, hd), pos, cfg["theta"])
        k = rope((n @ layer["wk"]).reshape(T, KV, hd), pos, cfg["theta"])
        v = (n @ layer["wv"]).reshape(T, KV, hd)

        attn = np.empty((T, H, hd))
        for head in range(H):
            kv = head // group
            scores = (q[:, head, :] @ k[:, kv, :].T) * scale
            scores = np.where(causal_mask, -np.inf, scores)
            scores = scores - scores.max(axis=1, keepdims=True)
            w = np.exp(scores)
            w = w / w.sum(axis=1, keepdims=True)
            attn[:, head, :] = w @ v[:, kv, :]
        x = x + attn.reshape(T, H * hd) @ layer["wo"]

        n2 = rmsnorm(x, layer["mlp_norm"], cfg["eps"])
        x = x + (silu(n2 @ layer["wg"]) * (n2 @ layer["wu"])) @ layer["wd"]

    x = rmsnorm(x, weights["final_norm"], cfg["eps"])
    return x @ weights["lm_head"]


class KVCache:
    """Persistent per-layer K/V storage. Positions are appended, never rewritten."""

    def __init__(self, layer_count):
        self.k = [[] for _ in range(layer_count)]
        self.v = [[] for _ in range(layer_count)]

    def length(self):
        return len(self.k[0])


def step(weights, token, position, cache, cfg=CONFIG):
    """Decodes one token at `position`, appending its K/V to `cache`. Returns logits [vocab]."""
    H, KV, hd = cfg["heads"], cfg["kv_heads"], cfg["head_dim"]
    group = H // KV
    scale = 1.0 / np.sqrt(hd)
    pos = np.array([float(position)])

    x = weights["embed"][token]
    for li, layer in enumerate(weights["layers"]):
        n = rmsnorm(x[None, :], layer["attn_norm"], cfg["eps"])
        q = rope((n @ layer["wq"]).reshape(1, H, hd), pos, cfg["theta"])[0]
        k = rope((n @ layer["wk"]).reshape(1, KV, hd), pos, cfg["theta"])[0]
        v = (n @ layer["wv"]).reshape(KV, hd)
        cache.k[li].append(k)
        cache.v[li].append(v)

        keys = np.stack(cache.k[li])
        values = np.stack(cache.v[li])
        attn = np.empty((H, hd))
        for head in range(H):
            kv = head // group
            s = (keys[:, kv, :] @ q[head]) * scale
            w = np.exp(s - s.max())
            w = w / w.sum()
            attn[head] = w @ values[:, kv, :]
        x = x + attn.reshape(-1) @ layer["wo"]

        n2 = rmsnorm(x[None, :], layer["mlp_norm"], cfg["eps"])[0]
        x = x + (silu(n2 @ layer["wg"]) * (n2 @ layer["wu"])) @ layer["wd"]

    x = rmsnorm(x[None, :], weights["final_norm"], cfg["eps"])[0]
    return x @ weights["lm_head"]


def incremental_forward(weights, tokens, cache=None, cfg=CONFIG):
    """Feeds tokens one at a time into `cache` (new if None). Returns logits [T, vocab]."""
    if cache is None:
        cache = KVCache(cfg["layers"])
    start = cache.length()
    rows = [step(weights, int(t), start + i, cache, cfg) for i, t in enumerate(tokens)]
    return np.stack(rows), cache


def generate_greedy(weights, prompt, new_tokens, cfg=CONFIG):
    logits, cache = incremental_forward(weights, prompt, cfg=cfg)
    out = []
    next_logits = logits[-1]
    for _ in range(new_tokens):
        token = int(np.argmax(next_logits))
        out.append(token)
        next_logits = step(weights, token, cache.length(), cache, cfg)
    return out


# ---- checks -----------------------------------------------------------------

def check_rope_matches_scalar_oracle():
    rng = np.random.default_rng(1)
    vec = rng.standard_normal(8)
    position, theta = 5, 10_000.0
    expected = []
    for pair in range(4):
        even = 2 * pair
        angle = position * theta ** (-even / 8)
        x, y = vec[even], vec[even + 1]
        expected += [x * np.cos(angle) - y * np.sin(angle), x * np.sin(angle) + y * np.cos(angle)]
    actual = rope(vec.reshape(1, 1, 8), np.array([float(position)]), theta).reshape(8)
    assert np.allclose(actual, expected, atol=1e-12), (actual, expected)


def check_incremental_matches_full():
    weights = make_weights(seed=0)
    tokens = [3, 1, 4, 1, 5, 9, 2, 6]
    full = full_forward(weights, tokens)
    inc, _ = incremental_forward(weights, tokens)
    assert np.allclose(inc, full, atol=1e-10), np.max(np.abs(inc - full))


def check_cache_grows_one_position_per_token():
    weights = make_weights(seed=0)
    _, cache = incremental_forward(weights, [2, 7, 7, 1])
    assert cache.length() == 4
    assert all(len(layer_k) == 4 for layer_k in cache.k)
    assert all(len(layer_v) == 4 for layer_v in cache.v)


def check_prefix_reuse_matches_full_recompute():
    # A follow-up turn reuses the cache built for an earlier prompt.
    weights = make_weights(seed=0)
    first = [5, 6, 7]
    second = [8, 9]
    _, cache = incremental_forward(weights, first)
    follow_up, _ = incremental_forward(weights, second, cache=cache)
    full = full_forward(weights, first + second)
    assert np.allclose(follow_up, full[len(first):], atol=1e-10)


def check_greedy_generation_is_deterministic():
    weights = make_weights(seed=3)
    a = generate_greedy(weights, [1, 2, 3], 6)
    b = generate_greedy(weights, [1, 2, 3], 6)
    assert a == b and len(a) == 6
    assert all(0 <= t < CONFIG["vocab"] for t in a)


def check_sampler_greedy_matches_argmax_on_full_logits():
    weights = make_weights(seed=5)
    tokens = [4, 4, 8]
    full = full_forward(weights, tokens)
    greedy_next = [int(np.argmax(row)) for row in full]
    generated = generate_greedy(weights, tokens, 1)
    assert generated[0] == greedy_next[-1]


CHECKS = [v for name, v in list(globals().items()) if name.startswith("check_")]


def main():
    failures = 0
    for check in CHECKS:
        try:
            check()
            print(f"PASS {check.__name__}")
        except AssertionError as error:
            failures += 1
            print(f"FAIL {check.__name__}: {error}")
    if failures:
        print(f"{failures} check(s) failed")
        return 1
    print(f"all {len(CHECKS)} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
