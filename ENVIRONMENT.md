# Environment

The CPU reference requires Python >= 3.11 and NumPy >= 1.24. Install `.[milp]` for the optional SciPy solver.
Install `.[eval]` for dataset streaming and the language model evaluation harness.
LoopMoE trace capture needs PyTorch and Transformers with support for the local checkpoint.
Host planners require Linux and a C++17 compiler. For the test suite, install `.[dev]` and run `python -m pytest -q`.
Set `CUDA_VISIBLE_DEVICES=""` to run the CPU tests only.

## GPU runtime

Use PyTorch with CUDA, a matching CUDA toolkit with NVCC, Ninja, Triton and a compatible vLLM build.
The `vllm` extra installs Python dependencies. Check that the build provides the Inkling2 NVIDIA operators.
The single-graph path also needs vLLM V1 breakable CUDA graphs and mapped pinned host memory.
Use one visible GPU, in-process execution and a local Inkling-2-Mini checkpoint.

On H200, use homogeneous prefill and decode batches with 1–16 requests. Each decode union must fit its bank in one wave.
With `c` slots per layer, Humming allocates banks of `20c` and `4c` slots. BF16 uses one bank of `24c` slots.
Each single-graph bank supports up to 1024 slots. Run each precision in a fresh process.
On RTX 5070, use the SM120 operators and allow host memory for the experts and pinned staging ring.
The two-bank runner supports multiple waves. The prompt and all decode steps must fit the allocated KV cache.

## Optional environment variables

| Variable | Purpose |
| --- | --- |
| `LOOPSWAP_BUILD_CACHE` | Host planner build directory |
| `LOOPSWAP_GPU_SIM_CACHE` | CUDA extension build directory |
| `LOOPSWAP_MODEL_DIR` | Default local checkpoint directory for GPU commands |
| `LOOPSWAP_OUTPUT_DIR` | Default benchmark output root, normally `outputs/` |
