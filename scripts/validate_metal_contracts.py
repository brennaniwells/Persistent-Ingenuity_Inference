#!/usr/bin/env python3
"""Validate the assumptions shared by the current decode Metal kernels.

This is intentionally static. It catches contract drift in CI, but it does
not claim to compile or execute Metal kernels.
"""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "kernels"


def read(name):
    return (KERNELS / name).read_text(encoding="utf-8")


def require(text, pattern, description):
    if not re.search(pattern, text, re.MULTILINE | re.DOTALL):
        raise AssertionError(f"missing contract: {description}")


def main():
    qkv = read("rmsnorm_qkv_f16.metal")
    attn = read("attention_decode_f16.metal")
    mlp = read("mlp_fused_f16.metal")

    require(qkv, r"kernel\s+void\s+rmsnorm_qkv_f16", "RMSNorm/QKV entry point")
    require(qkv, r"qkv_weight.*\[hidden, qkv_dim\].*row-major", "QKV input-major layout")
    require(qkv, r"qkv_out.*\[qkv_dim\]", "QKV output buffer")
    require(attn, r"kernel\s+void\s+attention_decode_f16", "attention entry point")
    require(attn, r"k_cache.*\[n_kv_heads, kv_len, head_dim\]", "K cache head-major layout")
    require(attn, r"v_cache.*\[n_kv_heads, kv_len, head_dim\]", "V cache head-major layout")
    require(attn, r"kv_head_idx\s*=\s*head_idx\s*/\s*group_size", "GQA head mapping")
    require(mlp, r"kernel\s+void\s+mlp_fused_f16", "MLP entry point")
    require(mlp, r"w_gate.*\[hidden, inter\]", "gate input-major layout")
    require(mlp, r"w_up.*\[hidden, inter\]", "up input-major layout")
    require(mlp, r"w_down.*\[inter, hidden\]", "down input-major layout")

    # Current kernels are deliberately decode-only and require one token.
    for name, text in (("rmsnorm_qkv_f16.metal", qkv), ("attention_decode_f16.metal", attn), ("mlp_fused_f16.metal", mlp)):
        if "single-token decode" not in text.lower() and "single-query decode" not in text.lower():
            raise AssertionError(f"decode-only contract marker missing: {name}")

    print("metal contract checks: PASS")


if __name__ == "__main__":
    main()
