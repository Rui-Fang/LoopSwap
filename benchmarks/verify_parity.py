"""Compare resident and single-graph paged Inkling2 execution on one H200."""

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np


class Results:
    def __init__(self, path):
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)
        self.rows = []
        (path / "results.jsonl").write_text("")

    def write(self, kind, **fields):
        row = dict(kind=kind, **fields)
        self.rows.append(row)
        with (self.path / "results.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)

    def finish(self):
        target = self.path / "results.json"
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(self.rows, indent=2, allow_nan=False) + "\n")
        temp.replace(target)


def measured_logits(llm, runner, prompts, steps):
    import torch

    from loopswap.vllm.eval_harness import decode, sampler_logits

    with sampler_logits(runner) as frames:
        tokens, outputs, _ = decode(llm, prompts, steps)
    by_request = {request.request_id: [] for request in outputs}
    for request_ids, matrix in frames:
        if len(request_ids) != len(matrix):
            raise RuntimeError("Expected one sampler logit row per request")
        for request, logits in zip(request_ids, matrix, strict=True):
            # vLLM appends eight random characters to internal request IDs.
            external = request if request in by_request else request.rsplit("-", 1)[0]
            by_request[external].append(logits)
    logits = torch.stack([torch.stack(by_request[output.request_id]) for output in outputs])
    if logits.shape[:2] != tokens.shape:
        raise RuntimeError("Missing parity sampler logits")
    return tokens, logits


def verify_single_graph(llm, options, results):
    """Use fixed token IDs so this check only requires a local checkpoint."""
    import torch

    from loopswap.vllm import PagingConfig, install_paged_inkling
    from loopswap.vllm.single_graph import (
        assert_single_graph_decode,
        inspect_graph_breaks,
    )

    batch = 4
    prompts = [list(range(100 + 32 * i, 124 + 32 * i)) for i in range(batch)]
    base = PagingConfig(
        policy="Resident",
        mode=options.mode,
        c=16,
        logical_batch=batch,
        checkpoint=options.model.resolve(),
        single_graph=True,
    )
    runtime = install_paged_inkling(llm, base)

    def run(trace):
        runtime.record_routes = trace
        runtime.reset_cache()
        outputs = []
        # Keep state between requests to exercise the GPU-to-host handoff.
        for group in (prompts, prompts[::-1]):
            tokens, logits = measured_logits(llm, runtime.runner, group, options.parity_steps)
            outputs.append((tokens, logits.cpu()))
        if trace:
            visits = [j for j, _, _ in runtime.routes]
            if visits != list(range(48)) * (2 * options.parity_steps):
                raise RuntimeError("Incomplete route trace")
            routes = torch.stack([ids[rows[0].tolist()] for _, ids, rows in runtime.routes])
            return outputs, routes.cpu()
        assert_single_graph_decode(inspect_graph_breaks(runtime), runtime.config.policy)
        return outputs, None

    references, _ = run(False)
    _, reference_routes = run(True)
    for policy in ("Unified-LRU", "Facility-Location"):
        runtime.record_routes = False
        runtime.reconfigure(replace(base, policy=policy))
        current, _ = run(False)
        runtime.gpu_sim.check_ooc()
        _, counters = runtime.gpu_sim.inspect()
        steps = int(counters[0, 2])
        if steps != 2 * options.parity_steps * 48:
            raise RuntimeError(f"Unexpected planner step count {steps}")
        _, routes = run(True)
        mismatches = int((routes != reference_routes).sum())
        error = max(
            (a.float() - b.float()).abs().max().item()
            for (_, a), (_, b) in zip(references, current, strict=True)
        )
        exact = all(
            np.array_equal(a, b) and torch.equal(x, y)
            for (a, x), (b, y) in zip(references, current, strict=True)
        )
        passed = exact and error == 0 and mismatches == 0
        results.write(
            "lossless_parity",
            mode=options.mode,
            policy=policy,
            batch=batch,
            max_logit_error=error,
            route_mismatches=mismatches,
            planner_steps=steps,
            passed=passed,
        )
        if not passed:
            raise RuntimeError(f"Single-graph parity failed for {policy}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=os.getenv("LOOPSWAP_MODEL_DIR"))
    parser.add_argument("--mode", choices=("humming_paged", "bf16_paged"), default="humming_paged")
    parser.add_argument("--output", type=Path, help="Directory for JSON and JSONL reports")
    parser.add_argument("--stage", choices=["single-graph"], default="single-graph")
    parser.add_argument("--parity-steps", type=int, default=8)
    options = parser.parse_args()
    if not options.model or not options.model.is_dir():
        parser.error("Set --model or LOOPSWAP_MODEL_DIR to a local Inkling2 checkpoint directory")
    if options.parity_steps < 2:
        parser.error("--parity-steps must include at least one decode step after prefill")

    import torch

    from loopswap.vllm.eval_harness import make_llm

    if torch.cuda.device_count() != 1 or "H200" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected exactly one visible H200")
    torch.manual_seed(42)
    output = options.output or Path(os.getenv("LOOPSWAP_OUTPUT_DIR", "outputs")) / "parity" / options.mode
    llm = make_llm(options.model.resolve())
    results = Results(output)
    try:
        verify_single_graph(llm, options, results)
    finally:
        results.finish()


if __name__ == "__main__":
    main()
