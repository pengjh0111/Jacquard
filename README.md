# Jacquard

Jacquard compiles one mixture-of-experts layer into a single persistent GPU megakernel.
Its MLIR pipeline lowers a PyTorch export through graph, tile, warp, and scheduling IR,
then emits CUDA C++ that instantiates the Jacquard warp-level library.

## Build and test

Use Linux x86-64 with CUDA 12.4 or newer, GCC 11–13, CMake 3.28 or newer, Ninja, and
Python 3.10 or newer. Activate an environment with CUDA-enabled PyTorch 2.6 or newer,
NumPy 1.26 or newer, and PyYAML 6.0 or newer. Install `scikit-build-core>=0.10` and
`clang-format` before building. The check script installs the pinned development extra,
including Transformers and safetensors, with build isolation disabled.

```sh
git submodule update --init --recursive
scripts/build_llvm.sh
scripts/check.sh
```

Run `scripts/build_llvm.sh --force` after changing the pinned LLVM revision.
The GPU tests default to `cuda:0`. Set `JQ_TEST_DEVICE` to select a different device, or
`JQ_QWEN3_30B_A3B_PATH` to include the local Qwen3 checkpoint test.

Each compiled bucket has its own entry point. Compilation requires a matching
[device calibration](docs/calibration.md). To calibrate a new device, build the probes
with `scripts/build.sh`, then run the command in the missing-profile diagnostic.
Run `scripts/build.sh` again to install the profile, or pass its path to
`jacquard.compile(..., calibration=path)`. See [the design](docs/design.md) for
the pass order, command queues, workspace ownership and trace format.
