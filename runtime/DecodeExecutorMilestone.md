# Decode executor milestone

The host-side batch-1 decode boundary is now explicit:

- validate model geometry and all required weights
- allocate reusable Float16 activation storage
- validate cache/state position alignment
- reserve exactly one cache token per transformer layer
- commit the cache only after every layer is encoded
- cancel the transaction on failure

No fake GPU submission is used. The next implementation step is the real command encoder once the remaining kernel contracts are available.
