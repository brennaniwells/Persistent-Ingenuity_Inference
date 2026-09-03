# Model loading boundary

`LoadedModel.load(from:device:)` is the runtime entry point for a Hugging Face-style model directory.

It requires `config.json` and locates a SafeTensors weight file, then constructs:

`ModelConfig -> WeightStore -> ModelWeights`

The returned object owns the loaded weights and canonical role bindings for the execution engine.

## Current scope

The first runtime target is decoder-only transformer models with Llama-style tensor naming. F16/F32 weights are supported.

Sharded SafeTensors files are detected but are not yet concatenated across shards; the loader intentionally selects a single `.safetensors` file. Multi-shard assembly must be implemented before loading models whose weights are split across multiple files.

Tokenizer parsing, RoPE execution, real prefill/decode scheduling, and architecture-specific tensor transforms remain separate runtime layers because they require exact model metadata and kernel contracts.
