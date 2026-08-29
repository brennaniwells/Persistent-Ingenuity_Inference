# KV cache integration contract

The KV cache is a single-threaded, batch-1 inference cache designed for transformer generation.

## Write transaction

For each prefill/decode step:

1. Call `reserveWrite(layer:tokenCount:)` exactly once for every transformer layer, using the same `tokenCount`.
2. Bind the returned `keyBuffer` and `valueBuffer` to the K/V projection kernel using `keyOffset` and `valueOffset`.
3. Encode all layer writes.
4. Ensure the submitted GPU work has completed (or otherwise establish a completion point visible to the inference loop).
5. Call `commit(tokenCount:)`.

If encoding fails before submission, call `cancelReservation()`.

Do not call `readRegion(layer:)` until the write transaction has been committed. `readRegion` covers positions `[0, sequenceLength)` and uses the configured per-token strides.

The cache currently targets batch-1 generation. A future batched/paged cache should make batch/page dimensions explicit rather than silently reusing this layout.
