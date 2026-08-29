# Lattice — AOT Fusion Inference Engine

Stack: Swift (host/orchestration) + C++ (graph/IR/compiler) + MSL (kernels)

## Layout
- `core/`    — C++ IR definitions, real JSON loader, Phase 2 fusion pass, CLI driver
- `kernels/` — hand-written and generated .metal source files (Phase 3, not started)
- `runtime/` — Swift orchestrator, Metal device/pipeline management (Phase 6 stub)
- `models/`  — safetensors loader, weight layout helpers
- `scripts/` — tracer (Phase 1) and correctness validation harness (Phase 7 groundwork)

## What actually works right now (v2 scaffold)

**`scripts/tracer.py` — 3-tier fallback, not a single hardcoded path.**
Tier 1 does a real forward pass and walks `model.named_modules()` generically
(classifies every leaf module by class name via regex, not by hardcoded
attribute paths), so it isn't tied to one model family's internal naming.
Tier 2 builds a structurally-correct graph straight from the model's
`config.json` with no GPU or model load needed. Tier 3 is the original
hardcoded llama-style block, now clearly labeled `UNVERIFIED` and only used
if both other tiers fail. Run it with:

    python scripts/tracer.py --model <hf_id_or_local_dir> --out graph.json

Check `trace_tier` and `trace_method` in the output to see which one fired,
and `fallback_log` for why higher tiers failed if it did fall back.

**`core/json.hpp` + `core/ir_loader.cpp` — a real parser, not a stub.**
The Phase 0 scaffold's loader always returned an empty `Graph` regardless
of input — fake-working code. This version actually parses `graph.json`
(dependency-free recursive-descent parser) and throws with a byte offset
on malformed input instead of silently succeeding.

**`core/fusion.hpp` + `core/fusion.cpp` — the safety-analysis half of Phase 2.**
This implements the part of fusion decision-making that's pure graph
analysis and fully checkable by static analysis: fan-out tracking (does a
tensor have exactly one consumer?), and the four rules from the original
plan (RMSNorm+MatMul fuse only if single-consumer; Attention never merges;
MLP block fuses only if every intermediate is single-consumer; residual
Adds are always fusion boundaries). It does **not** decide whether a fusion
is fast — that needs MSL kernels and a profiler, which don't exist yet.
Every decision comes with a `FusionDiagnostic` explaining why a node was or
wasn't folded, so debugging a bad fusion means reading a reason string, not
reverse-engineering silently wrong output.

**`core/main.cpp` — CLI that actually runs loader -> fusion end to end.**

    cd core && cmake -B build && cmake --build build
    ./build/lattice_core ../graph.json

Prints which kernel groups got fused and why, plus every skipped node.

**`scripts/validate.py` — correctness harness groundwork.**
Runs the reference MLX model twice and diffs the logits against a 1e-3
tolerance — the same check Phase 7 will eventually run against fused-kernel
output. If the harness can't show two identical MLX runs agreeing with
each other, don't trust it against Lattice output either.

## Validation checkpoint (Phase 1)
Run the tracer against a real model and confirm the reconstructed graph
matches: Embed -> RMSNorm -> QKV MatMul -> RoPE -> Attention -> MatMul (out
proj) -> residual Add -> RMSNorm -> MLP (gate/up/SiLU/mul/down) -> residual
Add. Then feed that `graph.json` into `lattice_core` and confirm the fusion
report matches expectations (RMSNorm+QKV fused, MLP block fused as one
group, Attention and both residual Adds standing alone).

## What's still not started (the hard part)
- **Phase 3 (MSL codegen):** no `.metal` kernels exist. `kernels/README.md`
  has the naming convention and compile commands for when you hand-write
  the first three (RMSNorm+QKV, attention core, fused MLP).
- **Phase 4/5 (kernel cache, KV cache):** not scaffolded — depends on Phase 3
  producing real `.metallib` output first.
- **Phase 6 (runtime loop):** `runtime/main.swift` only proves the Metal
  device/queue/pipeline plumbing compiles; it doesn't dispatch a real
  fused-kernel graph yet.

None of these compress with more scaffolding — they need real kernels
running on real hardware and a profiler open in Xcode.
