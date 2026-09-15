#!/usr/bin/env python3
"""Static contract checks for the host-side decode executor."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
executor = (ROOT / "runtime" / "DecodeExecutor.swift").read_text()
plan = (ROOT / "runtime" / "DecodeExecutionPlan.swift").read_text()

required_executor_tokens = [
    "class DecodeExecutor",
    "makePlan(for model: LoadedModel)",
    "makeActivationArena",
    "beginStep",
    "class DecodeActivationArena",
    "class DecodeStep",
    "cache.reserveWrite(layer: layer, tokenCount: 1)",
    "cache.commit(tokenCount: 1)",
    "cache.cancelReservation()",
]

required_plan_tokens = [
    "func validateWeights(_ weights: ModelWeights)",
    "var activationArenaElements",
    "func validatePosition(_ position: Int)",
]

for token in required_executor_tokens:
    assert token in executor, f"missing executor contract: {token}"
for token in required_plan_tokens:
    assert token in plan, f"missing plan contract: {token}"

assert "cache.position" not in executor
assert "encodeWaitForEventUnavailableMarker" not in executor
print("PASS decode executor static contract")
