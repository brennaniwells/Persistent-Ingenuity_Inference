# Runtime architecture

The runtime is split into explicit boundaries:

1. `ModelConfig` normalizes decoder-only transformer dimensions from `config.json`.
2. `WeightStore` parses SafeTensors headers and places F16/F32 tensors in Metal buffers.
3. `ModelWeights` resolves common Llama-style tensor names into canonical roles.
4. `LoadedModel` owns the configuration, weights, tokenizer metadata, and model directory.
5. `InferencePlan` derives QKV and KV-cache geometry from the model configuration.
6. `Sampler` converts final logits into the next token using temperature/top-k/top-p.
7. `KVCache` owns persistent per-layer K/V storage and write transactions.

The runtime deliberately stops short of inventing an architecture-specific execution graph. RoPE, exact tensor layout transforms, prefill/decode scheduling, LM-head execution, and tokenizer formats not represented by `tokenizer.json` still need model-specific implementation and numerical validation.
