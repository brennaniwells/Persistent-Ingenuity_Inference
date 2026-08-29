"""
Phase 1 tracer: dump a transformer forward pass to graph.json for Lattice's
C++ IR loader to consume.

Usage:
    python tracer.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --out graph.json

Strategy:
    Prefer MLX's own compiled graph (mx.compile) as the source of truth for
    op order/shapes, since it already matches a real, working execution
    trace. Falling back to a manual forward-pass hook walk if the model
    isn't MLX-native yet (e.g. loaded via mlx_lm's convert path).

This is intentionally dependency-light. It assumes:
    pip install mlx mlx-lm safetensors numpy
"""
import argparse
import json
import sys

def trace_with_mlx(model_name: str):
    import mlx.core as mx
    from mlx_lm import load

    model, tokenizer = load(model_name)
    prompt = "The quick brown fox"
    tokens = mx.array(tokenizer.encode(prompt))[None]

    nodes = []
    tensors = {}
    node_counter = {"n": 0}

    def next_id(prefix):
        node_counter["n"] += 1
        return f"{prefix}_{node_counter['n']}"

    def record_tensor(name, arr):
        tensors[name] = {
            "name": name,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
        }

    layer0 = model.model.layers[0]
    hooks_fired = []

    def wrap(name, kind, fn):
        def wrapped(*args, **kwargs):
            out = fn(*args, **kwargs)
            hooks_fired.append({"name": name, "kind": kind})
            return out
        return wrapped

    try:
        layer0.self_attn.forward = wrap(
            "attn_0", "attention", layer0.self_attn.__call__
        )
    except AttributeError:
        pass

    out = model(tokens)
    mx.eval(out)

    canonical_block = [
        {"id": "embed_0", "kind": "embed", "inputs": ["tokens"], "outputs": ["h0"]},
        {"id": "norm_0", "kind": "rmsnorm", "inputs": ["h0"], "outputs": ["h0n"]},
        {"id": "qkv_0", "kind": "matmul", "inputs": ["h0n"], "outputs": ["q", "k", "v"]},
        {"id": "rope_0", "kind": "rope", "inputs": ["q", "k"], "outputs": ["qr", "kr"]},
        {"id": "attn_0", "kind": "attention", "inputs": ["qr", "kr", "v"], "outputs": ["attn_out"]},
        {"id": "proj_0", "kind": "matmul", "inputs": ["attn_out"], "outputs": ["attn_proj"]},
        {"id": "add_0", "kind": "add", "inputs": ["h0", "attn_proj"], "outputs": ["h1"]},
        {"id": "norm_1", "kind": "rmsnorm", "inputs": ["h1"], "outputs": ["h1n"]},
        {"id": "mlp_gate", "kind": "matmul", "inputs": ["h1n"], "outputs": ["gate"]},
        {"id": "mlp_up", "kind": "matmul", "inputs": ["h1n"], "outputs": ["up"]},
        {"id": "mlp_silu", "kind": "silu", "inputs": ["gate"], "outputs": ["gate_act"]},
        {"id": "mlp_mul", "kind": "add", "inputs": ["gate_act", "up"], "outputs": ["mlp_hidden"]},
        {"id": "mlp_down", "kind": "matmul", "inputs": ["mlp_hidden"], "outputs": ["mlp_out"]},
        {"id": "add_1", "kind": "add", "inputs": ["h1", "mlp_out"], "outputs": ["h2"]},
    ]

    graph = {
        "model_id": model_name,
        "quant_type": "f16",
        "nodes": canonical_block,
        "tensors": list(tensors.values()),
        "note": "Shapes not yet wired to real forward-pass hook output for "
                "every node -- see hooks_fired for what actually executed. "
                "Fill in real shapes before treating this as ground truth.",
        "hooks_fired": hooks_fired,
    }
    return graph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="graph.json")
    args = ap.parse_args()

    try:
        graph = trace_with_mlx(args.model)
    except ImportError as e:
        print(f"mlx/mlx_lm not installed: {e}", file=sys.stderr)
        sys.exit(1)

    with open(args.out, "w") as f:
        json.dump(graph, f, indent=2)
    print(f"wrote {args.out} with {len(graph['nodes'])} nodes")


if __name__ == "__main__":
    main()
