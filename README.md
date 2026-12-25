# LoopSwap

**LoopSwap: Routing-Coupled Expert Offloading for Looped Mixture-of-Experts**

Rui Fang, Hsi-Wen Chen, Ming-Syan Chen

LoopSwap exploits the recurring layer schedule of a looped mixture-of-experts (MoE) model during autoregressive decode. Under a unified shared-state exchange formulation with a single flat cold-load penalty:

- **LoopSwap** ($\lambda = 0$) preserves bit-exact native routing using an online two-state Markov retention estimator over the periodic revisit schedule, requiring no offline profiling tables.
- **LoopSwap-R** ($\lambda > 0$) relaxes expert selection via submodular batch-union routing that charges each distinct cold expert once per batch, paired with finite-KL per-visit sensitivity weights and a linear-time LP dual certificate for live single-step optimality auditing.
- Both demand-only modes execute on a single-graph GPU runtime that keeps cache state, eviction, routing, and mapped-pinned transfers on device with zero per-visit host synchronization.

## Main Results

Summary of physical serving and downstream results on 26.4B Inkling-2-Mini ($L = 24$, $P = 3$ core passes, $T = 48$ visits/token, $E = 128$, $k = 8$) and seven LoopMoE checkpoints ($P \in \{1, 2, 4, 8, 16\}$):

| Setting | Comparison | Key Result |
| --- | --- | --- |
| Lossless serving (H200, $c = 16, B = 4$) | vs. Per-Layer LRU (bit-exact) | **1.33×** BF16 (**1.42×** w/ prefetch), **1.58×** NVFP4/MXFP8 |
| Lossless single-graph control (H200) | vs. Unified-LFU (same runtime) | **1.12×** BF16, **1.10×** quantized from periodic Markov eviction |
| Relaxed serving, end-to-end (H200) | vs. CECAR / OEA / MoCCE + Unified-LFU | **1.33×–1.74×** BF16 (**1.32×–1.52×** quant) at matched 5-suite accuracy (~74.5) |
| Relaxed serving, controlled cache (H200) | vs. baselines on periodic Markov pool | **1.25×–1.56×** BF16 from batch-union routing and visit weights alone |
| Solver optimality audit ($B = 4$) | LP dual certificate / exact MILP | **99.8%** warm visits certified online; **99.95%** exact via MILP |
| Consumer GPU overflow (12 GiB RTX 5070) | vs. Per-Layer LRU ($c \in \{4, 8, 16, 32\}$) | Up to **1.26×** lossless, **2.82×** relaxed; up to 6,144-token context |
| Deeper recurrence (RTX 5090, 7 LoopMoE) | vs. Per-Layer LRU ($c / E = 0.25, B = 4$) | **1.28×–2.16×** physical speedup across $P = 1 \to 16$ |

Five-suite downstream accuracy averages AIME 2025, LiveCodeBench, MMLU-Pro, GPQA-Diamond, and full-context 24K LongBench (0% prompt truncation).

## CPU quickstart

Python 3.11 or newer and NumPy are sufficient for the reference algorithms.

```bash
git clone https://github.com/Rui-Fang/LoopSwap.git
cd LoopSwap
pip install -e .
python examples/quickstart.py
```

The example compares native and batch-union routing on the same cache states.
For one visit, pass a request-by-expert score matrix and a resident mask.

```python
from loopswap.core import certificate, route
scores = [[1., .7, 0.], [1., 0., .7]]
resident = [False, True, True]
selected = route(scores, resident, k=1, price=.5)
audit = certificate(scores, resident, selected, price=.5)
print(selected, audit["duality_gap"])
```

## GPU execution

Use a local Inkling-2-Mini checkpoint and a compatible vLLM build.
See [environment requirements](ENVIRONMENT.md) before running on one H200 or RTX 5070.

```bash
# 1. Verify bit-exact lossless single-graph parity
python benchmarks/verify_parity.py --model /path/to/model --mode humming_paged

# 2. Measure LoopSwap-R on the single-graph runtime
python benchmarks/bench_serving.py --model /path/to/model --mode bf16_paged \
  --policy LoopSwap-R --batch-size 4 --cache-slots 16 --lam 0.26 \
  --weights outputs/weights.json

# 3. Compare against an end-to-end Unified-LFU baseline on the identical runtime
python benchmarks/bench_serving.py --model /path/to/model --mode bf16_paged \
  --policy OEA-Cache --eviction unified_lfu --batch-size 4 --cache-slots 16 --tau 0.715
```

## Experiments

The [benchmark guide](benchmarks/README.md) describes local token files, optional datasets, eviction and routing regimes, downstream evaluation protocols, and output formats.

| Script in `benchmarks/` | Purpose |
| --- | --- |
| `verify_parity.py` | Compare resident and paged logits, tokens, graph breaks, and routes |
| `bench_serving.py` | Measure single-graph and host-coordinated H200 serving throughput |
| `bench_edge_overflow.py` | Measure two-bank VRAM-overflow throughput and perplexity on RTX 5070 |
| `eval_ppl.py` | Score held-out continuations, count transfers, and audit LP dual bounds |
| `calibrate_and_audit.py` | Calibrate finite-KL visit weights or compare greedy, LP, and MILP on CPU |
| `bench_loopmoe.py` | Capture LoopMoE router traces and replay cache policies on CPU |
| `eval_downstream.py` | Run evaluation harness tasks or export full-context JSONL predictions |

## Layout

| Directory | Contents |
| --- | --- |
| `src/loopswap/core/` | NumPy reference algorithms and C++17 host planners |
| `src/loopswap/vllm/` | Expert pools, routing coordinators, CUDA kernels, and single-graph decode |
| `src/loopswap/vllm/edge/` | Two-bank paging with pinned host staging for consumer GPUs |
| `benchmarks/` | Serving, overflow, perplexity, calibration, LoopMoE, and downstream entrypoints |
| `examples/`, `tests/` | CPU quickstart and regression test suite |

## Citation

```bibtex
@misc{fang2026loopswap,
  title = {{LoopSwap}: Routing-Coupled Expert Offloading for Looped Mixture-of-Experts},
  author = {Fang, Rui and Chen, Hsi-Wen and Chen, Ming-Syan},
  year = {2026},
  url = {https://github.com/Rui-Fang/LoopSwap}
}
```

## License

[Apache-2.0](LICENSE). See the [third-party notices](src/loopswap/vllm/licenses/) for the math routines.
