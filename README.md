# Lattice — AOT Fusion Inference Engine

Stack: Swift (host/orchestration) + C++ (graph/IR/compiler) + MSL (kernels)

## Layout
- `core/`    — C++ IR definitions, real JSON loader, Phase 2 fusion pass, CLI driver
- `kernels/` — hand-written Metal kernels (Phase 3) + compile script
- `runtime/` — Swift orchestrator, kernel cache (Phase 4), persistent KV cache (Phase 5), decode-step dispatch (Phase 6)
- `models/`  — safetensors loader, weight layout helpers
- `scripts/` — tracer (Phase 1) and correctness validation harness (Phase 7 groundwork)

## Status by phase

**Phase 0/1 (scaffold + tracer):** working. 3-tier fallback tracer
(`scripts/tracer.py`) — real dynamic trace via generic `named_modules()`
walk, falling back to a `config.json`-derived static graph, falling back
to a labeled-unverified hardcoded block.

**Phase 2 (fusion):** the safety-analysis half is real (`core/fusion.cpp`)
— fan-out tracking + the four fusion rules, every decision logged with a
reason. It decides what's *legal* to fuse, not what's *fast*.

**Phase 3 (MSL kernels): first real attempt, UNVERIFIED on hardware.**
Three kernels for the single-token decode path:
- `kernels/rmsnorm_qkv_f16.metal` — fused RMSNorm + QKV projection
- `kernels/attention_decode_f16.metal` — online-softmax decode attention,
  parallelized only across `head_dim` (one thread per output element, zero
  write races) rather than across KV length, specifically to avoid a
  multi-thread softmax-merge bug that showed up in an earlier draft. This
  trades some speed for a design that can be checked by hand against the
  standard online-softmax recurrence.
- `kernels/mlp_fused_f16.metal` — fused gate/up/SiLU/mul/down MLP block

Compile them with `kernels/compile.sh` (calls `xcrun metal` /
`xcrun metallib` directly) to at least confirm they build. **Building is
not correctness.** None of these have been checked against real MLX
output yet — that requires wiring real model weights into
`runtime/main.swift`'s buffers (currently zero-filled) and running
`scripts/validate.py`'s logit-diff harness against actual outputs.

**Phase 4 (kernel cache):** `runtime/KernelCache.swift` — hashes
`model_id + kernel_name + shape_signature + quant_type`, compiles via
`xcrun` on first use, writes to `~/Library/Caches/Lattice/`, loads
directly on every call after. Known gap: the hash doesn't fingerprint the
`.metal` source file's contents, so editing a kernel without bumping its
shape signature or model_id will silently keep serving the old cached
`.metallib`. Fix before relying on this across kernel-source iterations —
either hash the source file's contents into the key, or call `clearAll()`
after every kernel edit during development.

**Phase 5 (KV cache):** `runtime/KVCache.swift` provides persistent,
device-resident per-layer K/V storage with configurable key/value heads,
fixed maximum context, direct-write offsets, and a transactional
reserve/commit lifecycle for prefill and decode. `readRegion(layer:)`
exposes the logical cached prefix to attention kernels without moving K/V
through the CPU. See `runtime/KVCacheNotes.md` for the kernel integration
contract. The cache is batch-1 by design and is currently unverified with
real model outputs.

**Phase 6 (runtime loop): decode-step smoke test only.**
`runtime/main.swift` loads all three Phase 3 kernels through the cache and
dispatches one full decode step (RMSNorm+QKV -> attention -> MLP) in a
single command buffer, with zero-filled weight buffers. This proves the
dispatch pipeline runs without a Metal validation error — it does **not**
prove the numbers are right, since there are no real weights and no full
prefill/decode loop yet. The smoke test keeps its local zero-filled K/V
buffers until a dedicated K/V write kernel is wired into the decode graph;
the persistent cache API is available to that integration.

**Phase 7 (validation):** `scripts/validate.py` runs the reference MLX
model twice and diffs logits at 1e-3 tolerance — a harness self-check, not
yet a check of Lattice's own kernels, since there is no real weight-loaded
run to diff against.

## Immediate next steps, in the order that matters
1. Run `kernels/compile.sh` and fix any compile errors first — cheap to
   catch, tells you nothing about correctness.
2. Wire real weights (via `models/loader.py`'s safetensors header reading)
   into the runtime instead of zero-filled buffers.
3. Run the RMSNorm+QKV kernel alone against a known MLX intermediate
   activation and diff with `scripts/validate.py`'s comparison function.
   Do not move on to attention/MLP until this one matches within 1e-3.
4. Wire the KV projection outputs into `KVCache.reserveWrite(...)` and
   replace the smoke test's temporary K/V buffers with persistent cache
   regions, then validate attention decode against a reference implementation.
