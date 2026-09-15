# Decode execution contract

The runtime is now split into explicit contracts so the Metal executor can be added without changing model loading or generation state.

## One-token decode

For token position `p`:

1. Resolve the token embedding.
2. For each transformer layer:
   - RMSNorm the hidden state.
   - Project Q/K/V.
   - Apply RoPE to Q and K using position `p`.
   - Write K/V into that layer's head-major KV cache region.
   - Run grouped-query attention over positions `[0, p]`.
   - Apply the attention output projection and residual connection.
   - RMSNorm the resulting hidden state.
   - Run gated MLP and residual connection.
3. Apply final RMSNorm.
4. Project to vocabulary logits, using the embedding matrix when embeddings are tied.
5. Sample the next token.
6. Advance `DecodeState` only after the GPU work for the current step has completed.

## Current implementation boundary

The model loader, weight packing, KV cache, RoPE reference, and logical decode state are implemented. The remaining executor work is the Metal command encoding that connects these stages and a matching LM-head path.

The current kernels are decode-only and have explicit threadgroup-size limitations. The executor must validate those constraints rather than dispatching an unsupported model shape silently.
