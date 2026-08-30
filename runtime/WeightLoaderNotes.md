# Weight Loader

`WeightStore` loads SafeTensors model files into Metal buffers.

## Supported

- F16 tensors
- F32 tensors
- Arbitrary tensor ranks and shapes
- `__metadata__` entries are ignored
- Bounds, offset, shape, and byte-count validation

## Contract

SafeTensors uses an 8-byte little-endian header length followed by a UTF-8 JSON header and then the tensor payload. `WeightStore` validates each tensor before exposing it through `buffer(named:)`.

Buffers use `MTLResourceOptions.storageModeShared` so the loader works with the existing macOS runtime and does not require a second host-side staging copy.

## Current limitation

This loader intentionally does not quantize or dequantize weights. Quantized formats should be added only when the corresponding Metal kernels and model architecture define their exact representation.
