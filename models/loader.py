"""SafeTensors structural inspector used by tracing/validation tooling."""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any


def read_safetensors_header(path: str | Path) -> dict[str, Any]:
    """Read and validate the SafeTensors JSON header without loading payloads."""
    file_path = Path(path)
    size = file_path.stat().st_size
    with file_path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("file is smaller than the 8-byte header length")
        header_len = struct.unpack("<Q", prefix)[0]
        if header_len > size - 8:
            raise ValueError("declared header exceeds file size")
        raw = handle.read(header_len)
        if len(raw) != header_len:
            raise ValueError("truncated JSON header")

    header = json.loads(raw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("header root must be an object")
    header.pop("__metadata__", None)

    payload_size = size - 8 - header_len
    known_sizes = {"F16": 2, "F32": 4}
    for name, info in header.items():
        if not isinstance(info, dict):
            raise ValueError(f"{name}: tensor entry is not an object")
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
            raise ValueError(f"{name}: invalid shape")
        if not isinstance(offsets, list) or len(offsets) != 2 or not all(isinstance(v, int) for v in offsets):
            raise ValueError(f"{name}: invalid data_offsets")
        start, end = offsets
        if start < 0 or end < start or end > payload_size:
            raise ValueError(f"{name}: data_offsets outside payload")

        dtype = info.get("dtype")
        element_size = known_sizes.get(dtype)
        if element_size is not None:
            elements = 1
            for dim in shape:
                elements *= dim
            if elements * element_size != end - start:
                raise ValueError(f"{name}: shape/dtype do not match data_offsets")
    return header


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("safetensors_path")
    args = parser.parse_args()
    header = read_safetensors_header(args.safetensors_path)
    for name, info in header.items():
        print(f"{name}: shape={info['shape']} dtype={info['dtype']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
