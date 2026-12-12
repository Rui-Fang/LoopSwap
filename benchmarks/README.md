# Benchmark guide

Run the commands from the repository root after installing LoopSwap. Each script accepts `--help`. See [environment requirements](../ENVIRONMENT.md) for GPU support. Models, measurements and datasets are external inputs.

## Inputs and policies

Set `LOOPSWAP_MODEL_DIR` to a local Inkling-2-Mini checkpoint or pass `--model`. For serving and edge measurements, supply `--prompts PATH` or `--dataset wikitext:wikitext-2-raw-v1:test`. The dataset syntax is `name[:configuration[:split]]` and defaults to the test split. Install `.[eval]` for datasets and downstream tasks.

- A NumPy `.npy` or PyTorch `.pt` file contains a two-dimensional integer token array. JSONL records contain `token_ids`, `prompt` or `text`. Plain text uses the checkpoint tokenizer.
- Throughput runs use a fixed batch, truncated to `--prompt-len`. Short inputs can span records. Corpus scoring packs consecutive tokens into fixed-length windows. Insufficient data raises an error.
- Without a source, throughput and probe commands use deterministic synthetic IDs. Reports distinguish `synthetic`, `file` and `dataset`. Use held-out data for evaluation and separate data for calibration.

`--cache-slots` is the budget per physical layer. `--lam 0` preserves native routes for LoopSwap. A positive price enables batch-union routing. `--weights` reads 48 positive visit weights. Serving and scoring default to uniform weights. The edge planner defaults to its compiled weights.

## Parity and throughput

```bash
export LOOPSWAP_MODEL_DIR=/path/to/model
python benchmarks/verify_parity.py --mode humming_paged --output outputs/parity
python benchmarks/bench_serving.py --mode bf16_paged --policy LoopSwap-R \
  --prompts prompts.npy --batch-size 4 --cache-slots 16 --lam 0.25 --repeats 3
python benchmarks/bench_edge_overflow.py --policy LoopSwap-R --lam 0.25 \
  --prompts heldout.npy --eval-ppl --prompt-len 64 --decode-steps 96
```

Parity checks tokens, logits, graph segmentation and routing over consecutive requests on one H200. Run each precision separately. Serving reports median decode throughput after warmup. Edge execution counts transfers, misses and peak memory. Its optional teacher-forced run includes cross-entropy computation in elapsed time.

Both throughput drivers support `Per-Layer LRU`, `Unified-LRU`, `Unified-LFU`, `LoopSwap`, `LoopSwap-R`, `MoCCE`, `CECAR`, `OEA`, `OEA-Cache` and `XShare`. Set OEA thresholds with `--tau` in [0, 1]. Other selector strengths use `--lam`.

Serving also supports `Resident` and `MoE-CORE` (use `--tau`). Positive-strength MoCCE requires `--mocce-calibration` with 24 physical-layer `mean_logit_range` values. The edge implementation uses its built-in ranges.

Host-coordinated serving options include the following.

- `LoopSwap+Prefetch` uses the online host planner at zero price.
- `MoE-Infinity` uses `--coactivation` with `neighbors` and `weights` arrays from `loopswap.inkling_renewal.coactivation`.
- `Pre-gated MoE` uses `--renewal` with `prior`, `transitions` and `ages` arrays of shapes (48,128), (48,3,128) and (48,513). Both calibration archives use NPZ.
- `Belady` obtains the future calendar in a separate native pass. It requires deterministic, equal-duration requests. Trace divergence stops the run.

## Visit weights and perplexity

```bash
python benchmarks/calibrate_and_audit.py --milp --output outputs/audit.json
python benchmarks/calibrate_and_audit.py --model "$LOOPSWAP_MODEL_DIR" \
  --prompts calibration.npy --output outputs/weights.json
python benchmarks/eval_ppl.py --corpus heldout.npy --policy LoopSwap-R \
  --weights outputs/weights.json --lam 0.25 --audit-lp --output outputs/ppl.json
```

The first command uses synthetic data and the SciPy extra. For paired measurements use `--input PATH` with NPZ arrays `reference` and `perturbed` [visits, samples, vocabulary], `scores` [visits, batch, experts] and `resident` [visits, experts]. The CPU audit compares the greedy objective, LP upper bound and optional exact MILP optimum.

Explicit `--model` enables the GPU probe. For each of 48 visits, replace the weakest two or four native experts by the highest-scoring alternatives using unbiased gate probabilities. The remaining visits use native routing. Average forward KL over decode positions and swap counts, then normalize square roots to mean one. Reported weights can be passed to the serving, edge, perplexity and downstream commands.

Perplexity requires `--corpus` or `--dataset`. Each row needs prefix length plus decode steps plus one token. The first target comes from prefill and is excluded. The default `resident_sim` reports logical BF16 demand bytes. Use `--mode humming_paged` or `--mode bf16_paged` for physical decode transfer counts. The live LP audit measures the fraction of visits where the feasible value meets the bound. Compare `--uniform-weights`, `--separable`, `--unbiased-score` and `--eviction markov|unified_lru|per_layer_lru` in resident simulation.

## LoopMoE depth scaling

```bash
python benchmarks/bench_loopmoe.py --mode trace --model /path/to/loopmoe \
  --prompts tokens.npy --traces outputs/traces --tokens 128
python benchmarks/bench_loopmoe.py --mode replay --traces outputs/traces \
  --capacities 4 8 16 --prices 0 0.05 0.1
```

Capture uses a local causal model with shared or per-pass routers. Use `--models-json` for a JSON list of checkpoint paths. Enable `--trust-local-code` only for trusted custom implementations. Each NPZ stores scalar `layers` and `passes`, native `ids` [tokens, visits, batch, top-k] and `scores` [tokens, visits, batch, experts]. Visits are pass-major. CPU replay uses NumPy and a C++17 compiler. It compares three eviction baselines and both LoopSwap modes on the same fixed trace. A union larger than capacity streams excess pages without retaining them. Replay measures cache demand without modeling changes to future logits.

## Downstream evaluation

```bash
python benchmarks/eval_downstream.py --mode lm-eval --tasks mmlu_pro \
  --policy LoopSwap-R --lam 0.25 --weights outputs/weights.json --output outputs/tasks.json
python benchmarks/eval_downstream.py --mode generate --input questions.jsonl \
  --prompt-field prompt --prediction-field pred --output outputs/predictions.jsonl
```

Task names and grading come from the installed evaluation harness. Generation accepts JSONL or a dataset specification and preserves input fields. Set `--prediction-field output_list` for a list of completions or `pred` for a string. Supply the prompt and metadata expected by the external evaluator. Generated code is never executed by the adapter.
