# LoopSwap

**LoopSwap: Routing-Coupled Expert Offloading for Looped Mixture-of-Experts**

Rui Fang, Hsi-Wen Chen, Ming-Syan Chen

LoopSwap uses the recurring layer schedule of a looped mixture-of-experts model to estimate when each expert will be needed again. An online Markov model guides eviction. At zero routing cost the router preserves native expert selections. At positive cost it charges once per distinct cold expert in the batch, so requests can share a transfer. A linear programming dual bound can certify optimality for a single visit.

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
See [environment requirements](ENVIRONMENT.md) before running on one H200.

```bash
python benchmarks/verify_parity.py --model /path/to/model --mode humming_paged
python benchmarks/bench_serving.py --model /path/to/model --mode humming_paged \
  --policy LoopSwap-R --batch-size 4 --cache-slots 16 --lam 0.25
```

## Experiments

The [benchmark guide](benchmarks/README.md) describes local token files, optional datasets, policy settings and output formats.

| Script in `benchmarks/` | Purpose |
| --- | --- |
| `verify_parity.py` | Compare resident and paged logits, tokens and routes |
| `bench_serving.py` | Measure single-graph and host-coordinated serving |
| `bench_edge_overflow.py` | Measure two-bank throughput or perplexity on RTX 5070 |
| `eval_ppl.py` | Score held-out continuations, count transfers and audit LP bounds |
| `calibrate_and_audit.py` | Calibrate visit weights from model interventions or test routing on CPU |
| `bench_loopmoe.py` | Capture LoopMoE routes and replay cache policies on CPU |
| `eval_downstream.py` | Run evaluation harness tasks or generate JSONL predictions |

## Layout

| Directory | Contents |
| --- | --- |
| `src/loopswap/core/` | NumPy algorithms and C++ planners |
| `src/loopswap/vllm/` | Expert pools, routing, CUDA kernels and single-graph decode |
| `src/loopswap/vllm/edge/` | Two-bank paging with pinned host staging |
| `benchmarks/` | Measurement and evaluation entrypoints |
| `examples/`, `tests/` | CPU example and regression tests |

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
