#!/usr/bin/env python3
"""Parse and sanity-check Lattice smoke benchmark output.

The benchmark itself runs in the Swift/Metal executable. This script validates
that reported samples are finite, positive, and internally consistent. It does
not claim a performance target or compare hardware.
"""

from __future__ import annotations

import math
import re
import sys

PATTERN = re.compile(
    r"smoke benchmark:\s*iterations=(\d+)\s+avg_ms=([0-9.eE+-]+)\s+"
    r"min_ms=([0-9.eE+-]+)\s+max_ms=([0-9.eE+-]+)"
)


def validate(text: str) -> None:
    match = PATTERN.search(text)
    if not match:
        raise AssertionError("smoke benchmark result not found")
    iterations = int(match.group(1))
    avg_ms, min_ms, max_ms = (float(match.group(i)) for i in range(2, 5))
    assert iterations > 0
    assert all(math.isfinite(v) and v > 0.0 for v in (avg_ms, min_ms, max_ms))
    assert min_ms <= avg_ms <= max_ms


if __name__ == "__main__":
    validate(sys.stdin.read())
    print("PASS smoke benchmark output validation")
