"""
Correctness harness groundwork. Phase 7's actual checkpoint is "logit diff
vs MLX reference under 1e-3" -- this script is the diffing tool for that,
usable right now against Tier 1 tracer output (real logits already exist
since trace_dynamic() runs the real model), and reusable later once
fused kernels produce their own output tensors to compare.

Usage:
    python validate.py --model <hf_id> --prompt "some text"

This does NOT run any Lattice-fused kernel yet -- there aren't any. What it
does do: runs the reference MLX model twice (deterministic check) and
establishes the numerical tolerance harness (max abs diff, mean abs diff,
argmax match) that fused-kernel output will be held to later. If this
script can't even show two identical MLX runs matching within tolerance,
something is wrong with the harness itself before any fusion code exists.
"""
import argparse
import sys


def compare_logits(ref, test, atol=1e-3):
    import numpy as np
    ref = np.asarray(ref)
    test = np.asarray(test)
    if ref.shape != test.shape:
        return {
            "match": False,
            "reason": f"shape mismatch: ref={ref.shape} test={test.shape}",
        }
    diff = np.abs(ref - test)
    max_diff = float(diff.max())
    mean_diff = float(diff.mean())
    argmax_match = bool(np.argmax(ref, axis=-1).tolist() == np.argmax(test, axis=-1).tolist())
    return {
        "match": max_diff < atol,
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "argmax_match": argmax_match,
        "atol": atol,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="The quick brown fox")
    ap.add_argument("--atol", type=float, default=1e-3)
    args = ap.parse_args()

    try:
        import mlx.core as mx
        from mlx_lm import load
    except ImportError as e:
        print(f"mlx/mlx_lm not installed: {e}", file=sys.stderr)
        sys.exit(1)

    model, tokenizer = load(args.model)
    tokens = mx.array(tokenizer.encode(args.prompt))[None]

    logits_a = model(tokens)
    mx.eval(logits_a)
    logits_b = model(tokens)
    mx.eval(logits_b)

    report = compare_logits(
        (logits_a[:, -1, :]).tolist(),
        (logits_b[:, -1, :]).tolist(),
        atol=args.atol,
    )

    print("harness self-check (same model, run twice):")
    for k, v in report.items():
        print(f"  {k}: {v}")

    if not report["match"]:
        print("\nWARNING: reference model isn't even deterministic across "
              "two identical runs within atol -- fix this before trusting "
              "any fused-kernel comparison against it.", file=sys.stderr)
        sys.exit(1)

    print("\nharness OK. Once a fused kernel produces real output tensors, "
          "swap logits_b for that output and compare against logits_a.")


if __name__ == "__main__":
    main()
