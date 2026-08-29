# Lattice — AOT Fusion Inference Engine

Stack: Swift (host/orchestration) + C++ (graph/IR/compiler) + MSL (kernels)

## Layout
- `core/`    — C++ IR definitions, fusion pass (Phase 2), codegen (Phase 3)
- `kernels/` — hand-written and generated .metal source files
- `runtime/` — Swift orchestrator, Metal device/pipeline management (Phase 6)
- `models/`  — safetensors loader, weight layout helpers
- `scripts/` — Python tracer that dumps a transformer graph to JSON (Phase 1)

## Phase 0/1 status (this scaffold)
1. `scripts/tracer.py` traces a HF/MLX model's forward pass and emits
   `graph.json` — a flat list of ops with shapes and tensor dependencies.
2. `core/ir.hpp` defines the C++ IR node types that will consume that JSON.
3. `core/ir_loader.cpp` is a stub JSON -> IR loader (no fusion yet — that's Phase 2).
4. `runtime/main.swift` is a stub that will eventually load a `.metallib`
   and dispatch fused kernel graphs; right now it just proves the Swift/C++
   bridging target compiles.

## Validation checkpoint (end of Phase 1)
Run `python scripts/tracer.py --model <path_or_name> --out graph.json`
and confirm the JSON reconstructs the correct op order for one transformer
block: Embed -> RMSNorm -> QKV MatMul -> RoPE -> Attention -> MatMul (out proj)
-> RMSNorm -> MLP (gate/up/SiLU/down) -> residual adds.

## Next (Phase 2, not started here)
`core/fusion.hpp/.cpp` — greedy pass that walks IR and merges adjacent
elementwise/reduction ops into `FusedKernelSpec` objects. This is the part
that needs real debugging, not prompting — start there once graph.json
round-trips correctly for a full block.
