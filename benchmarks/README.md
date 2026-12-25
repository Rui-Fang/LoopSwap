# Benchmark guide

Run the commands from the repository root after installing LoopSwap. Each script accepts `--help`. See [environment requirements](../ENVIRONMENT.md) for GPU support. Models, measurements, and datasets are external inputs.

## Inputs and policies

Set `LOOPSWAP_MODEL_DIR` to a local Inkling-2-Mini checkpoint or pass `--model`. For serving and edge measurements, supply `--prompts PATH` or `--dataset wikitext:wikitext-2-raw-v1:test`. The dataset syntax is `name[:configuration[:split]]` and defaults to the test split. Install `.[eval]` for datasets and downstream tasks.

- A NumPy `.npy` or PyTorch `.pt` file contains a two-dimensional integer token array. JSONL records contain `token_ids`, `prompt`, or `text`. Plain text uses the checkpoint tokenizer.
- Throughput runs use a fixed batch truncated to `--prompt-len`. Short inputs can span records. Corpus scoring packs consecutive tokens into fixed-length windows. Insufficient data raises an error.
- Without a source, throughput and probe commands use deterministic synthetic IDs. Reports distinguish `synthetic`, `file`, and `dataset`. Use held-out data for evaluation and a disjoint split for calibration.

`--cache-slots` sets the expert slot budget per physical layer. `--lam 0` preserves native routes for LoopSwap; a positive `--lam` enables batch-union routing (`LoopSwap-R`). `--weights` reads 48 positive visit weights (serving and scoring default to uniform weights, while the edge planner defaults to its compiled finite-KL weights).

### Eviction and comparison regimes

All shared-pool relaxed routers (`LoopSwap-R`, `OEA`, `OEA-Cache`, `XShare`, `MoCCE`, `CECAR`, `Drop-Miss`) accept `--eviction markov|unified_lfu|unified_lru` across serving, perplexity, and downstream evaluation (`per_layer_lru` is also supported for `LoopSwap-R` in `resident_sim`).

- **End-to-end comparison (`--eviction unified_lfu` for baselines):** Pairs `OEA-Cache`, `MoCCE`, and `CECAR` with Unified-LFU on the identical single-graph GPU runtime, avoiding the $B > c/k$ LRU thrashing floor while keeping schedule-blind eviction. Because `CECAR` has no offline-trained FFN predictor in this setting, its router reuses LoopSwap's online periodic retention value $V_j$ to weight resident eviction priority while physical slot eviction follows `--eviction`.
- **Controlled routing ablation (`--eviction markov` for all routers):** Upgrades all competing routers onto LoopSwap's online two-state Markov cache to isolate routing selection from eviction.
- **Score space:** All relaxed routers rank candidates in biased score space $\mathbf{r}$. `MoE-CORE` omits post-substitution weight renormalization to preserve native combine weights.

## Parity and throughput

```bash
export LOOPSWAP_MODEL_DIR=/path/to/model
python benchmarks/verify_parity.py --mode humming_paged --output outputs/parity

# LoopSwap-R (periodic two-state Markov cache + single-graph runtime)
python benchmarks/bench_serving.py --mode bf16_paged --policy LoopSwap-R \
  --prompts prompts.npy --batch-size 4 --cache-slots 16 --lam 0.26 \
  --weights outputs/weights.json --repeats 3

# End-to-end baseline on Unified-LFU (same single-graph runtime)
python benchmarks/bench_serving.py --mode bf16_paged --policy OEA-Cache \
  --eviction unified_lfu --prompts prompts.npy --batch-size 4 --cache-slots 16 \
  --tau 0.715 --repeats 3

# Consumer GPU overflow on 12 GiB RTX 5070 (supports c = 4..128)
python benchmarks/bench_edge_overflow.py --policy LoopSwap-R --lam 0.26 \
  --cache-slots 16 --prompts heldout.npy --eval-ppl --prompt-len 64 --decode-steps 96
```

Parity checks tokens, logits, graph segmentation, and routing over consecutive requests on one H200. Run each precision separately. Serving reports median decode throughput after warmup. Edge execution supports `--cache-slots` from `4` to `128` (including the `c = 4, 8, 16, 32` overflow sweep), counting transfers, misses, and peak memory; its optional `--eval-ppl` run includes cross-entropy computation in elapsed time.

Both throughput drivers support `Per-Layer LRU`, `Unified-LRU`, `Unified-LFU`, `LoopSwap`, `LoopSwap-R`, `MoCCE`, `CECAR`, `OEA`, `OEA-Cache`, and `XShare`. Set OEA thresholds with `--tau` in `[0, 1]`; other selector strengths use `--lam`.

`bench_serving.py` also supports `Resident`, `Drop-Miss` (`--tau`), and `MoE-CORE` (`--tau`). Positive-strength `MoCCE` requires `--mocce-calibration` with 24 physical-layer `mean_logit_range` values (the edge planner uses compiled ranges).

Host-coordinated serving options:

- `LoopSwap+Prefetch` uses the online host planner with attention-window prefetch at zero price.
- `MoE-Infinity` uses `--coactivation` with `neighbors` and `weights` arrays from `loopswap.inkling_renewal.coactivation`.
- `Pre-gated MoE` uses `--renewal` with `prior`, `transitions`, and `ages` arrays of shapes `(48, 128)`, `(48, 3, 128)`, and `(48, 513)`. Both calibration archives use NPZ.
- `Belady` obtains the future calendar in a separate native pass. It requires deterministic, equal-duration requests; trace divergence stops the run.

## Visit weights and perplexity

```bash
python benchmarks/calibrate_and_audit.py --milp --output outputs/audit.json
python benchmarks/calibrate_and_audit.py --model "$LOOPSWAP_MODEL_DIR" \
  --prompts calibration.npy --output outputs/weights.json
python benchmarks/eval_ppl.py --corpus heldout.npy --policy LoopSwap-R \
  --weights outputs/weights.json --lam 0.26 --audit-lp --output outputs/ppl.json
```

The first command uses synthetic data and the SciPy extra. For paired measurements pass `--input PATH` with NPZ arrays `reference` and `perturbed` `[visits, samples, vocabulary]`, `scores` `[visits, batch, experts]`, and `resident` `[visits, experts]`. The CPU audit compares the greedy objective, LP upper bound, and optional exact MILP optimum.

Explicit `--model` enables the GPU probe. For each of 48 visits, it replaces the weakest two or four native experts by the highest-scoring alternatives using unbiased gate probabilities while all other visits use native routing, averages forward KL over decode positions and swap counts, and normalizes square roots to mean one. Reported weights can be passed to the serving, edge, perplexity, and downstream commands.

Perplexity requires `--corpus` or `--dataset`. Each row needs prefix length plus decode steps plus one token; the first target comes from prefill and is excluded. The default `resident_sim` reports logical BF16 demand bytes, while `--mode humming_paged` or `--mode bf16_paged` reports physical decode transfers. The live LP audit measures the fraction of visits where the feasible value meets the dual bound. Compare `--uniform-weights`, `--separable`, `--unbiased-score`, and `--eviction markov|unified_lfu|unified_lru|per_layer_lru` in `resident_sim`.

## LoopMoE depth scaling

```bash
python benchmarks/bench_loopmoe.py --mode trace --model /path/to/loopmoe \
  --prompts tokens.npy --traces outputs/traces --tokens 128
python benchmarks/bench_loopmoe.py --mode replay --traces outputs/traces \
  --capacities 4 8 16 --prices 0 0.05 0.1
```

Capture uses a local causal model with shared or per-pass routers. Use `--models-json` for a JSON list of checkpoint paths, and enable `--trust-local-code` only for trusted custom implementations. Each NPZ stores scalar `layers` and `passes`, native `ids` `[tokens, visits, batch, top-k]`, and `scores` `[tokens, visits, batch, experts]` in pass-major visit order. CPU replay compares Per-Layer LRU, Unified-LRU, Unified-LFU, LoopSwap, and LoopSwap-R on the same fixed trace. A union larger than capacity streams excess pages without retaining them.

## Downstream evaluation

```bash
# Harness evaluation (e.g. MMLU-Pro, GPQA-Diamond)
python benchmarks/eval_downstream.py --mode lm-eval --tasks mmlu_pro \
  --policy LoopSwap-R --lam 0.26 --weights outputs/weights.json \
  --output outputs/tasks.json

# End-to-end Unified-LFU baseline on full-context 24K LongBench
python benchmarks/eval_downstream.py --mode generate --input longbench.jsonl \
  --policy OEA-Cache --eviction unified_lfu --tau 0.715 \
  --paging-mode resident_sim --max-length 24576 --max-tokens 256 --kv-cache-gib 24 \
  --prompt-field prompt --prediction-field pred --output outputs/longbench.jsonl
```

Downstream benchmarks in the paper cover five suites: AIME 2025 (`pass@1` averaged over 8 seeds), LiveCodeBench `release_v5` (`contest_date >= 2024-10-01`, 4 seeds), MMLU-Pro, GPQA-Diamond, and full-context LongBench v1 (`--max-length 24576`, `--max-tokens 256`, 0% prompt truncation). Use `--paging-mode humming_paged` (default) or `bf16_paged` for physical paged evaluation, or `resident_sim` for logical virtual-cache scoring, and adjust `--kv-cache-gib` for long contexts.

Task names and grading come from the installed evaluation harness. Generation accepts JSONL or a dataset specification and preserves input fields; set `--prediction-field output_list` for a list of completions or `pred` for a string. Generated code is never executed by the adapter.
