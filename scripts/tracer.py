"""
Phase 1 tracer: dump a transformer forward pass to graph.json.

Design: three fallback tiers, each strictly weaker but more available than
the last. The original version hardcoded `layer0.self_attn` for one model
family and silently swallowed AttributeError -- that's fake robustness: it
looked like it worked on any model but only ever emitted the hardcoded
canonical block. This version actually degrades gracefully.

Tier 1 (best): dynamic trace. Walk model.named_modules() (real MLX API --
every mlx.nn.Module exposes this), classify each leaf module by its class
name, and wrap __call__ generically so hook coverage doesn't depend on any
one model's attribute names. Works for Llama/Gemma/Mistral/Qwen-style
mlx_lm architectures without per-model code.

Tier 2: static graph from config.json. No GPU, no model weights loaded, no
mlx_lm import needed -- just the HF config.json shipped with the safetensors
checkpoint. Emits a structurally correct graph (right op sequence, right
tensor names) with shapes derived from config fields (hidden_size,
num_attention_heads, num_key_value_heads, intermediate_size). This is the
tier that "always works" as long as you have config.json on disk.

Tier 3 (last resort): the original hardcoded canonical block, used only if
config.json is also unavailable. Kept because it's better than crashing,
but it's clearly labeled as unverified in the output.

Usage:
    python tracer.py --model <hf_id_or_local_path> --out graph.json
"""
import argparse
import json
import os
import re
import sys


CLASS_NAME_TO_KIND = [
    (re.compile(r"rmsnorm|layernorm", re.I), "rmsnorm"),
    (re.compile(r"rope|rotary", re.I), "rope"),
    (re.compile(r"attention", re.I), "attention"),
    (re.compile(r"silu|swiglu", re.I), "silu"),
    (re.compile(r"softmax", re.I), "softmax"),
    (re.compile(r"embed", re.I), "embed"),
    (re.compile(r"linear|proj|dense", re.I), "matmul"),
]


def classify(class_name: str) -> str:
    for pattern, kind in CLASS_NAME_TO_KIND:
        if pattern.search(class_name):
            return kind
    return "unknown"


def trace_dynamic(model_name: str):
    """Tier 1: real forward pass, generic module walk."""
    import mlx.core as mx
    from mlx_lm import load

    model, tokenizer = load(model_name)
    prompt = "The quick brown fox"
    tokens = mx.array(tokenizer.encode(prompt))[None]

    call_order = []
    tensor_table = {}
    seen_ids = set()

    def make_hook(mod_name, kind, orig_call):
        def hooked(*args, **kwargs):
            out = orig_call(*args, **kwargs)
            node_id = f"{kind}_{len(call_order)}"
            outs = out if isinstance(out, (tuple, list)) else (out,)
            out_names = []
            for i, o in enumerate(outs):
                if hasattr(o, "shape"):
                    tname = f"{node_id}_out{i}"
                    tensor_table[tname] = {
                        "name": tname,
                        "shape": list(o.shape),
                        "dtype": str(o.dtype),
                    }
                    out_names.append(tname)
            call_order.append({
                "id": node_id,
                "kind": kind,
                "module": mod_name,
                "outputs": out_names,
            })
            return out
        return hooked

    patched = []
    for mod_name, module in model.named_modules():
        cls_name = type(module).__name__
        kind = classify(cls_name)
        if kind == "unknown":
            continue
        if not hasattr(module, "__call__"):
            continue
        node_id = id(module)
        if node_id in seen_ids:
            continue
        seen_ids.add(node_id)
        orig_call = module.__call__
        try:
            module.__call__ = make_hook(mod_name, kind, orig_call)
            patched.append((module, orig_call))
        except (AttributeError, TypeError):
            continue

    try:
        out = model(tokens)
        mx.eval(out)
    finally:
        for module, orig_call in patched:
            module.__call__ = orig_call

    if not call_order:
        raise RuntimeError("dynamic trace produced zero hooked calls -- "
                            "module classification matched nothing")

    return {
        "model_id": model_name,
        "quant_type": "f16",
        "trace_tier": 1,
        "trace_method": "dynamic_module_walk",
        "nodes": call_order,
        "tensors": list(tensor_table.values()),
    }


def trace_from_config(config_path: str, model_name: str):
    """Tier 2: structural graph from HF config.json, no execution."""
    with open(config_path) as f:
        cfg = json.load(f)

    hidden = cfg.get("hidden_size", cfg.get("d_model"))
    n_heads = cfg.get("num_attention_heads")
    n_kv_heads = cfg.get("num_key_value_heads", n_heads)
    head_dim = cfg.get("head_dim", (hidden // n_heads) if hidden and n_heads else None)
    inter = cfg.get("intermediate_size")
    n_layers = cfg.get("num_hidden_layers", cfg.get("num_layers"))

    def shape(*dims):
        return [d if d is not None else -1 for d in dims]

    nodes = [
        {"id": "embed_0", "kind": "embed", "inputs": ["tokens"], "outputs": ["h0"],
         "out_shapes": {"h0": shape(1, -1, hidden)}},
        {"id": "norm_0", "kind": "rmsnorm", "inputs": ["h0"], "outputs": ["h0n"],
         "out_shapes": {"h0n": shape(1, -1, hidden)}},
        {"id": "qkv_0", "kind": "matmul", "inputs": ["h0n"], "outputs": ["q", "k", "v"],
         "out_shapes": {
             "q": shape(1, -1, n_heads, head_dim),
             "k": shape(1, -1, n_kv_heads, head_dim),
             "v": shape(1, -1, n_kv_heads, head_dim),
         }},
        {"id": "rope_0", "kind": "rope", "inputs": ["q", "k"], "outputs": ["qr", "kr"]},
        {"id": "attn_0", "kind": "attention", "inputs": ["qr", "kr", "v"], "outputs": ["attn_out"],
         "out_shapes": {"attn_out": shape(1, -1, n_heads, head_dim)}},
        {"id": "proj_0", "kind": "matmul", "inputs": ["attn_out"], "outputs": ["attn_proj"],
         "out_shapes": {"attn_proj": shape(1, -1, hidden)}},
        {"id": "add_0", "kind": "add", "inputs": ["h0", "attn_proj"], "outputs": ["h1"]},
        {"id": "norm_1", "kind": "rmsnorm", "inputs": ["h1"], "outputs": ["h1n"]},
        {"id": "mlp_gate", "kind": "matmul", "inputs": ["h1n"], "outputs": ["gate"],
         "out_shapes": {"gate": shape(1, -1, inter)}},
        {"id": "mlp_up", "kind": "matmul", "inputs": ["h1n"], "outputs": ["up"],
         "out_shapes": {"up": shape(1, -1, inter)}},
        {"id": "mlp_silu", "kind": "silu", "inputs": ["gate"], "outputs": ["gate_act"]},
        {"id": "mlp_mul", "kind": "mul", "inputs": ["gate_act", "up"], "outputs": ["mlp_hidden"]},
        {"id": "mlp_down", "kind": "matmul", "inputs": ["mlp_hidden"], "outputs": ["mlp_out"],
         "out_shapes": {"mlp_out": shape(1, -1, hidden)}},
        {"id": "add_1", "kind": "add", "inputs": ["h1", "mlp_out"], "outputs": ["h2"]},
    ]

    return {
        "model_id": model_name,
        "quant_type": cfg.get("torch_dtype", "f16"),
        "trace_tier": 2,
        "trace_method": "config_json_static",
        "n_layers_total": n_layers,
        "nodes": nodes,
        "tensors": [],
        "note": "Shapes derived from config.json fields, not from a real "
                "forward pass. -1 means the field wasn't present in config "
                "and needs to be filled in manually or via Tier 1.",
    }


def trace_hardcoded(model_name: str):
    """Tier 3: last resort, unverified canonical block."""
    nodes = [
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
        {"id": "mlp_mul", "kind": "mul", "inputs": ["gate_act", "up"], "outputs": ["mlp_hidden"]},
        {"id": "mlp_down", "kind": "matmul", "inputs": ["mlp_hidden"], "outputs": ["mlp_out"]},
        {"id": "add_1", "kind": "add", "inputs": ["h1", "mlp_out"], "outputs": ["h2"]},
    ]
    return {
        "model_id": model_name,
        "quant_type": "f16",
        "trace_tier": 3,
        "trace_method": "hardcoded_fallback",
        "nodes": nodes,
        "tensors": [],
        "note": "UNVERIFIED. Neither a real trace nor config.json was "
                "available -- this is a guessed llama-style block. Do not "
                "feed this to Phase 2 fusion without manual review.",
    }


def find_config_json(model_arg: str):
    candidates = [
        os.path.join(model_arg, "config.json"),
        model_arg if model_arg.endswith("config.json") else None,
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                     help="HF repo id (for Tier 1) or local model dir (for Tier 1/2)")
    ap.add_argument("--config", default=None,
                     help="explicit path to config.json (forces/enables Tier 2)")
    ap.add_argument("--out", default="graph.json")
    ap.add_argument("--force-tier", type=int, choices=[1, 2, 3], default=None,
                     help="skip fallback logic and force a specific tier")
    args = ap.parse_args()

    graph = None
    errors = []

    tiers_to_try = [args.force_tier] if args.force_tier else [1, 2, 3]

    for tier in tiers_to_try:
        try:
            if tier == 1:
                graph = trace_dynamic(args.model)
                break
            elif tier == 2:
                cfg_path = args.config or find_config_json(args.model)
                if not cfg_path:
                    raise FileNotFoundError("no config.json found near --model")
                graph = trace_from_config(cfg_path, args.model)
                break
            elif tier == 3:
                graph = trace_hardcoded(args.model)
                break
        except Exception as e:
            errors.append(f"tier {tier}: {type(e).__name__}: {e}")
            continue

    if graph is None:
        print("All tiers failed:\n" + "\n".join(errors), file=sys.stderr)
        sys.exit(1)

    if errors:
        graph["fallback_log"] = errors

    with open(args.out, "w") as f:
        json.dump(graph, f, indent=2)

    print(f"wrote {args.out}: tier={graph['trace_tier']} "
          f"method={graph['trace_method']} nodes={len(graph['nodes'])}")
    if errors:
        print("higher tiers failed first:", file=sys.stderr)
        for e in errors:
            print(f"  {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
