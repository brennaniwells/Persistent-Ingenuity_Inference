# Persistent — Ingenuity

**A native, Apple-Silicon inference engine built for efficient model execution.**

Ingenuity is Persistent's low-level inference runtime, combining a Swift host runtime, a C++ graph/IR and compiler layer, and Metal Shading Language (MSL) kernels.

> Formerly **NexLM-Lattice**. The repository is now named **Persistent-Ingenuity_Inference**; the product is branded **Persistent — Ingenuity**.

## Architecture

- `core/` — C++ IR definitions, JSON loader, Phase 2 fusion pass, and CLI driver
- `kernels/` — Metal kernels and compile script
- `runtime/` — Swift runtime, kernel cache, KV cache, model/weight loading, tokenizer, and sampler
- `models/` — SafeTensors inspection tooling
- `scripts/` — tracing and validation tools

## Implemented infrastructure

- graph tracing and fusion analysis
- Phase 3 decode kernels and source-aware kernel cache
- persistent KV cache with reservation/commit validation
- SafeTensors F16/F32 loading into Metal buffers
- typed Llama-style weight-role resolution
- normalized decoder-only transformer `config.json` loading
- Hugging Face `tokenizer.json` BPE/WordPiece support
- deterministic CPU temperature/top-k/top-p sampling
- unified `LoadedModel` boundary for config + weights + tokenizer
- macOS CI for Swift builds, Apple Metal kernel compilation, sampler regression, and Python validation

## End-to-end status

Ingenuity is **not yet a finished end-to-end inference engine**. The remaining work requires hardware- and model-specific correctness validation, not simply additional scaffolding:

1. Validate every Metal kernel numerically against reference tensors on Apple Silicon.
2. Implement and validate RoPE plus exact Q/K/V layout transforms for the selected architecture.
3. Replace the smoke test's temporary buffers with real model-weight bindings and persistent KV-cache regions.
4. Implement the actual prefill scheduler and autoregressive decode loop.
5. Add the LM head/logit path and connect it to the sampler.
6. Validate one concrete tokenizer/model format end-to-end; SentencePiece protobuf remains unsupported.
7. Add reference-logit/token tests and measure tokens/sec, latency, and memory usage against a known runtime.

Do not mark Ingenuity end-to-end complete until those checks pass.

## Runtime validation

### SafeTensors

```bash
python3 scripts/validate_safetensors.py /path/to/model.safetensors
python3 scripts/test_safetensors.py
```

### Native macOS runtime

```bash
swift build
swift run LatticeRuntime
swift run LatticeRuntime --model-dir /path/to/model
```

The no-argument invocation remains a zero-weight Metal dispatch smoke test. The model-directory invocation loads and validates model metadata, weights, tokenizer metadata when available, and KV-cache geometry.

---

**Persistent — Ingenuity**  
*Native inference. Deliberate engineering.*
