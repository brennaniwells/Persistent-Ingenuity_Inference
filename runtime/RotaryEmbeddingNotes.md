# Rotary embedding contract

Lattice now has a backend-neutral reference RoPE implementation for the decode path.

## Layout

Q and K are represented as contiguous `[head, headDimension]` vectors. Within each head, dimensions are interleaved into rotation pairs:

`(0,1), (2,3), ...`

For pair `(2i, 2i+1)`, the reference uses:

`frequency = theta ^ (-(2i) / headDimension)`

`angle = position / scalingFactor * frequency`

and applies the standard 2D rotation.

## Runtime contract

- `headDimension` must be positive and even.
- Position is zero-based and non-negative.
- `theta` defaults to 10,000 and should come from the model configuration.
- Scaling defaults to 1.0. This parameter is deliberately explicit so a future model-specific RoPE scaling policy does not get hidden inside the kernel.
- The reference implementation uses Float16 storage with Float32 arithmetic for the rotation, matching the current inference precision contract.

## Next integration

The Metal executor should apply the same transformation to Q and K after projection and before attention/cache writes. The reference implementation is the correctness oracle for that kernel.
