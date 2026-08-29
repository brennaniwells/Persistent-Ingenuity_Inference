# Lattice — AOT Fusion Inference Engine

Stack: Swift (host/orchestration) + C++ (graph/IR/compiler) + MSL (kernels)

## Layout
- `core/`    — C++ IR definitions, real JSON loader, Phase 2 fusion pass, CLI driver
- `kernels/` — hand-written and generated .metal source files (Phase 3)
- `runtime/` — Swift orchestrator, Metal device/pipeline management, persistent KV cache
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
The loader parses `graph.json` and throws with a byte offset on malformed input.

**`core/fusion.hpp` + `core/fusion.cpp` — the safety-analysis half of Phase 2.**
This implements fan-out tracking and the fusion legality rules: RMSNorm+MatMul
only when single-consumer; Attention remains isolated; the MLP block fuses
only when its intermediates are single-consumer; residual Adds remain fusion
boundaries. Each decision includes a diagnostic explaining the result.

**`core/main.cpp` — CLI that runs loader -> fusion end to end.**

    cd core && cmake -B build && cmake --build build
    ./build/lattice_core ../graph.json

**`runtime/KVCache.swift` — persistent Metal K/V cache.**
The cache allocates K and V storage once per transformer layer and exposes
kernel-facing byte offsets for direct writes. It supports prompt prefill and
one-token decode using the same API, retains device storage across resets,
and checks layer bounds, token counts, reservation consistency, and context
length overflow. The intended flow is:

    reserveWrite(layer:tokenCount:)
      -> bind returned key/value buffers + offsets to a Metal kernel
      -> encode writes for every transformer layer
      -> commit(tokenCount:)
      -> readRegion(layer:) for attention over cached positions

This avoids per-token K/V allocations and avoids copying newly produced K/V
through the CPU. The cache uses F16 by default (`elementStride == 2`) while
allowing alternate element sizes through configuration.

**`runtime/main.swift` — Metal runtime integration.**
`LatticeRuntime.makeKVCache(configuration:)` creates a device-resident cache,
and the generic `dispatch(...)` API lets the kernel implementation bind cache
regions without taking ownership of cache policy.

## Validation checkpoint (Phase 1)
Run the tracer against a real model and confirm the reconstructed graph matches:
Embed -> RMSNorm -> QKV MatMul -> RoPE -> Attention -> MatMul (out proj) ->
residual Add -> RMSNorm -> MLP (gate/up/SiLU/mul/down) -> residual Add. Then
feed that `graph.json` into `lattice_core` and confirm the fusion report matches
expectations.

## What's still not started / in progress
- **Phase 3 (MSL codegen):** hand-written kernels are being implemented separately.
- **Phase 4/5:** kernel cache and other runtime optimizations depend on completed kernels.
- **Phase 6:** the runtime now has persistent KV storage and generic dispatch, but
  a full model execution loop still needs the completed Metal kernels wired into
  the transformer graph.
