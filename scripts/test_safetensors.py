#!/usr/bin/env python3
from __future__ import annotations

import json
import struct
import tempfile
from pathlib import Path

from models.loader import read_safetensors_header


def make_file(path: Path, header: dict, payload: bytes = b"\\x00\\x00\\x00\\x00") -> None:
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)


def main() -> int:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        valid = root / "valid.safetensors"
        make_file(valid, {"x": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]}})
        header = read_safetensors_header(valid)
        assert header["x"]["shape"] == [2]

        bad = root / "bad.safetensors"
        make_file(bad, {"x": {"dtype": "F16", "shape": [3], "data_offsets": [0, 4]}})
        try:
            read_safetensors_header(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("mismatched shape/byte count was accepted")

        truncated = root / "truncated.safetensors"
        raw = json.dumps({"x": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]}}).encode("utf-8")
        truncated.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\\x00")
        try:
            read_safetensors_header(truncated)
        except ValueError:
            pass
        else:
            raise AssertionError("truncated payload was accepted")

    print("SafeTensors regression tests: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
