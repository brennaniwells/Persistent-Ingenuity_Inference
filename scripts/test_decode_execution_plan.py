#!/usr/bin/env python3
"""Static regression checks for the Swift decode execution-plan contract."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runtime" / "DecodeExecutionPlan.swift"
TEXT = SOURCE.read_text(encoding="utf-8")

REQUIRED = [
    "struct DecodeExecutionPlan",
    "validateWeights",
    "validatePosition",
    "activationArenaElements",
    ".inputNorm",
    ".qProjection",
    ".kProjection",
    ".vProjection",
    ".outputProjection",
    ".postAttentionNorm",
    ".gateProjection",
    ".upProjection",
    ".downProjection",
]

for marker in REQUIRED:
    assert marker in TEXT, f"missing decode-plan contract: {marker}"

assert "position < maxSequenceLength" in TEXT
assert "attentionHeads / config.numKeyValueHeads" in TEXT
print(f"PASS decode execution plan contract ({len(REQUIRED)} markers)")
