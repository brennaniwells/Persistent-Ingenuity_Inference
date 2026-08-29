#!/bin/sh
# Compiles every .metal file in this directory to its own .metallib.
# Run this once by hand to confirm the kernels even compile before
# wiring KernelCache.swift's runtime compile path -- syntax errors
# here are cheap to fix; semantic errors (wrong numbers) are not, and
# this script can't catch those. Follow up with scripts/validate.py
# once actual output tensors exist to diff.
set -e
cd "$(dirname "$0")"
for f in *.metal; do
    name="${f%.metal}"
    echo "compiling $f ..."
    xcrun -sdk macosx metal -c "$f" -o "${name}.air"
    xcrun -sdk macosx metallib "${name}.air" -o "${name}.metallib"
    echo "  -> ${name}.metallib"
done
