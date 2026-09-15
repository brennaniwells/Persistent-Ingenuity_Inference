#!/usr/bin/env python3
from pathlib import Path

root = Path(__file__).resolve().parents[1]
executor = (root / "runtime/DecodeExecutor.swift").read_text()
plan = (root / "runtime/DecodeExecutionPlan.swift").read_text()

for text, tokens in [
    (executor, ["DecodeActivationArena", "DecodeStep", "reserveWrite(layer: layer, tokenCount: 1)", "cache.commit(tokenCount: 1)", "cache.cancelReservation()"]),
    (plan, ["validateWeights", "activationArenaElements", "validatePosition"]),
]:
    for token in tokens:
        assert token in text, token

assert "cache.position" not in executor
print("PASS decode executor contract")
