#!/usr/bin/env python3
"""Small deterministic reference tests for the Lattice decode math.

These tests do not exercise Metal. They provide a platform-independent oracle
for RoPE and the single-query attention recurrence before GPU integration.
"""

import math


def rope_interleaved(vector, position, theta=10_000.0, scaling_factor=1.0):
    out = list(vector)
    dim = len(out)
    assert dim > 0 and dim % 2 == 0
    angle_position = position / scaling_factor
    for pair in range(dim // 2):
        even = pair * 2
        odd = even + 1
        frequency = theta ** (-even / dim)
        angle = angle_position * frequency
        c = math.cos(angle)
        s = math.sin(angle)
        x, y = out[even], out[odd]
        out[even] = x * c - y * s
        out[odd] = x * s + y * c
    return out


def attention_reference(q, keys, values, scale):
    assert len(keys) == len(values) > 0
    scores = [sum(a * b for a, b in zip(q, k)) * scale for k in keys]
    maximum = max(scores)
    weights = [math.exp(score - maximum) for score in scores]
    total = sum(weights)
    return [sum(w * v[d] for w, v in zip(weights, values)) / total for d in range(len(q))]


def attention_online(q, keys, values, scale):
    running_max = -math.inf
    running_sum = 0.0
    acc = [0.0] * len(q)
    for key, value in zip(keys, values):
        score = sum(a * b for a, b in zip(q, key)) * scale
        new_max = max(running_max, score)
        correction = math.exp(running_max - new_max) if running_sum else 0.0
        weight = math.exp(score - new_max)
        for d in range(len(q)):
            acc[d] = acc[d] * correction + weight * value[d]
        running_sum = running_sum * correction + weight
        running_max = new_max
    return [x / running_sum for x in acc]


def assert_close(actual, expected, tolerance=1e-6):
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert abs(a - e) <= tolerance, (a, e)


def test_rope_identity_at_position_zero():
    source = [1.0, 2.0, -3.0, 4.0, 5.0, -6.0]
    assert_close(rope_interleaved(source, 0), source)


def test_rope_quarter_turn_first_pair():
    result = rope_interleaved([1.0, 0.0], 1, theta=1.0)
    assert_close(result, [math.cos(1.0), math.sin(1.0)])


def test_online_attention_matches_reference():
    q = [0.25, -0.5, 0.75, 0.125]
    keys = [
        [0.5, 0.0, -0.25, 0.25],
        [-0.25, 0.5, 0.125, -0.75],
        [0.75, -0.25, 0.5, 0.0],
    ]
    values = [
        [1.0, 2.0, 3.0, 4.0],
        [-1.0, 0.5, 2.0, -2.0],
        [0.25, -1.0, 0.75, 1.5],
    ]
    scale = 1.0 / math.sqrt(len(q))
    assert_close(attention_online(q, keys, values, scale), attention_reference(q, keys, values, scale))


def test_attention_single_token():
    q = [1.0, -2.0]
    key = [[3.0, 4.0]]
    value = [[7.0, -8.0]]
    assert_close(attention_online(q, key, value, 1.0 / math.sqrt(2)), value[0])


if __name__ == "__main__":
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"reference decode tests: {len(tests)} passed")
