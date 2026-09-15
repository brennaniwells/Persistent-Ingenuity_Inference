# Decode executor integration

The host runtime now has a concrete transaction boundary for batch-1 decoding. Model geometry and weight bindings are validated before a step begins; activations are allocated once for reuse; KV-cache writes reserve one token per layer and commit only after every layer has been encoded.

The command encoder must next connect the verified Metal kernels to this transaction. It must not return logits until RoPE, cache writes, attention output projection, residuals, final normalization, and LM-head projection are all wired with matching tensor layouts.
