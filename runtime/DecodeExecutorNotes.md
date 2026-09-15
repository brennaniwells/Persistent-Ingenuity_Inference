# Decode executor milestone

The host-side decode coordinator now owns three boundaries:

1. `DecodeExecutionPlan` validates model geometry and all required weights.
2. `DecodeActivationArena` allocates reusable device-private Float16 activation storage.
3. `DecodeStep` makes KV-cache writes transactional: every layer reserves once, then the cache advances only after all layers have been encoded successfully.

## Deliberate boundary

This milestone does **not** submit a fake or partial Metal graph. The remaining GPU graph must provide verified contracts for:

- fused QKV output layout and RoPE
- K/V cache write
- attention output projection
- residual connections and post-attention normalization
- fused gated MLP integration
- final RMSNorm
- LM-head projection
- logits readback and sampling

Once those kernels are available, `DecodeStep` is the host-side transaction that the real command encoder can use.
