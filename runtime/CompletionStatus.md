# Completion gates

## Current validation record — 2026-12-31

| Gate | Status | Evidence |
|---|---|---|
| Swift package builds on macOS | **Not verified** | The known sampler and duplicate parameter-type source errors have been addressed. The current Actions run reports failure but exposes no job records or logs. |
| Metal kernels compile with Apple's toolchain | **Not verified** | A dedicated `xcrun metal`/`metallib` CI step has been added; no successful run is available. |
| Kernel outputs match reference tensors | **Pending** | Static math tests are not GPU numerical validation. |
| Real SafeTensors weights feed every operation | **Pending** | Model loading and weight packing exist; no complete forward pass consumes them. |
| Persistent KV cache is used by attention | **Pending** | Cache allocation and reservations exist; the executable does not connect them to attention. |
| Multi-token prefill and autoregressive decode | **Pending** | No integrated token loop exists. |
| LM head logits and sampled next-token IDs | **Pending** | The sampler exists; the model logits path is not connected. |
| Selected tokenizer round-trips correctly | **Pending** | Current BPE/WordPiece handling does not implement arbitrary Hugging Face pre-tokenizer/decoder graphs. |
| Real model generates without placeholder buffers | **Pending** | The executable still uses a zero-weight smoke test. |
| Repeatable numerical and performance benchmarks | **Pending** | No valid end-to-end inference benchmark exists. |

The top-p sampler regression was compiled and run locally with Swift 6.2 on Linux. This validates the sampler source only; it does **not** validate the macOS package, Metal kernels, or Apple-Silicon inference path.

- Metal kernels compile with Apple's Metal toolchain.
- RMSNorm/QKV, MLP, attention, RoPE, and tensor layout transforms match a reference implementation within the chosen tolerance.
- Real SafeTensors weights feed every required operation.
- Persistent KV cache is written and read by the actual attention path.
- Prefill and autoregressive decode run for multiple tokens.
- LM head produces logits and the sampler produces valid next-token IDs.
- Tokenization round-trips for the selected model format.
- A real model can generate text without placeholder buffers.
- Numerical regression tests and performance benchmarks are repeatable.
