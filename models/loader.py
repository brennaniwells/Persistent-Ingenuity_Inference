"""
Phase 0 model loader stub -- reads a safetensors file's header (names,
shapes, dtypes) without pulling in a full tensor lib, so both the tracer
and the C++ side can agree on weight layout before Phase 5 (KV cache /
unified memory) needs real buffers.
"""
import json
import struct
import argparse

def read_safetensors_header(path: str):
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header_json = f.read(header_len).decode("utf-8")
    header = json.loads(header_json)
    header.pop("__metadata__", None)
    return header

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("safetensors_path")
    args = ap.parse_args()
    header = read_safetensors_header(args.safetensors_path)
    for name, info in header.items():
        print(f"{name}: shape={info['shape']} dtype={info['dtype']}")

if __name__ == "__main__":
    main()
