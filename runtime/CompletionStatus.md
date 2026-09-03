# Completion gates

The infrastructure layer is now substantially implemented. The project is not marked complete until all gates below pass on real Apple Silicon.

- Metal kernels compile with Apple's Metal toolchain.
- RMSNorm/QKV, MLP, attention, RoPE, and tensor layout transforms match a reference implementation within the chosen tolerance.
- Real SafeTensors weights feed every required operation.
- Persistent KV cache is written and read by the actual attention path.
- Prefill and autoregressive decode run for multiple tokens.
- LM head produces logits and the sampler produces valid next-token IDs.
- Tokenization round-trips for the selected model format.
- A real model can generate text without placeholder buffers.
- Numerical regression tests and performance benchmarks are repeatable.
