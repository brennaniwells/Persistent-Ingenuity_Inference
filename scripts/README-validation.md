# Runtime validation

## SafeTensors

Run:

```bash
python3 scripts/validate_safetensors.py /path/to/model.safetensors
```

The tool validates the SafeTensors header, supported dtype sizes, tensor ranges, and shape/byte-count consistency without allocating model weights.

## Python regression checks

Run:

```bash
python3 scripts/test_safetensors.py
```

## Native runtime

On macOS 14+ with Xcode command-line tools installed:

```bash
swift build
swift run LatticeRuntime
swift run LatticeRuntime --model-dir /path/to/model
```

The no-argument command remains a zero-weight dispatch smoke test. `--model-dir` additionally loads and validates `config.json` and SafeTensors weights and allocates a KV cache using the model geometry. Numerical kernel correctness still requires comparison against a reference implementation on Apple Silicon.
