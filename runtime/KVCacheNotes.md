# KV cache integration contract

The KV cache is a single-threaded, batch-1 inference cache designed for transformer generation.

## Storage layout

K/V are stored head-major to match the current Metal attention kernel:

- K: `[key_head, sequence, head_dimension]`
- V: `[value_head, sequence, head_dimension]`

For a sequence position `t` and head `h`, the byte offset is:
`h * bytesPerHead + t * bytesPerElementVector`.

This is deliberately different from the earlier sequence-major implementation. The attention kernel indexes `(kv_head * kv_len + t) * head_dim`, so the runtime cache must use the same physical ordering.

## Write transaction

For each prefill/decode step:

1. Call `reserveWrite(layer:tokenCount:)` exactly once for every transformer layer, using the same `tokenCount`.
2. For each K/V head, write to `keyWriteOffset(head:)` / `valueWriteOffset(head:)` in the reserved region.
3. Encode all layer writes.
4. Ensure the submitted GPU work has completed (or otherwise establish a completion point visible to the inference loop).
5. Call `commit(tokenCount:)`.

If encoding fails before submission, call `cancelReservation()`.

`readRegion(layer:)` covers positions `[0, sequenceLength)` and carries the head stride explicitly for kernels that need a strided view.

The cache currently targets batch-1 generation. A future batched/paged cache should make batch/page dimensions explicit rather than silently reusing this layout.
