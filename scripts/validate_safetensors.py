#!/usr/bin/env python3
"""Validate SafeTensors headers and tensor byte ranges without loading tensors."""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "I32": 4,
    "U32": 4,
    "I64": 8,
    "U64": 8,
    "F16": 2,
    "F32": 4,
    "F64": 8,
}


def checked_product(shape: list[int]) -> int:
    result = 1
    for dim in shape:
        if not isinstance(dim, int) or dim < 0:
            raise ValueError(f"invalid dimension: {dim!r}")
        result *= dim
    return result


def validate(path: Path) -> tuple[int, int]:
    size = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("file is smaller than the 8-byte header length")
        header_len = struct.unpack("<Q", prefix)[0]
        if header_len > size - 8:
            raise ValueError("declared header exceeds file size")
        header_raw = handle.read(header_len)
        if len(header_raw) != header_len:
            raise ValueError("truncated JSON header")
        header = json.loads(header_raw)

    if not isinstance(header, dict):
        raise ValueError("header root must be an object")

    payload_size = size - 8 - header_len
    tensor_count = 0
    max_end = 0
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ValueError(f"{name}: tensor entry is not an object")
        dtype = info.get("dtype")
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        if dtype not in DTYPE_BYTES:
            raise ValueError(f"{name}: unsupported dtype {dtype!r}")
        if not isinstance(shape, list) or not all(isinstance(v, int) for v in shape):
            raise ValueError(f"{name}: invalid shape")
        if not isinstance(offsets, list) or len(offsets) != 2 or not all(isinstance(v, int) for v in offsets):
            raise ValueError(f"{name}: invalid data_offsets")
        start, end = offsets
        if start < 0 or end < start or end > payload_size:
            raise ValueError(f"{name}: offsets out of payload range")
        expected = checked_product(shape) * DTYPE_BYTES[dtype]
        if expected != end - start:
            raise ValueError(f"{name}: shape implies {expected} bytes, offsets contain {end-start}")
        tensor_count += 1
        max_end = max(max_end, end)

    if tensor_count and max_end != payload_size:
        raise ValueError(f"tensor payload ends at {max_end}, file payload ends at {payload_size}")
    return tensor_count, size


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("safetensors_path", type=Path)
    args = parser.parse_args()
    try:
        count, size = validate(args.safetensors_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"INVALID: {exc}")
        return 1
    print(f"VALID: {count} tensors, {size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
