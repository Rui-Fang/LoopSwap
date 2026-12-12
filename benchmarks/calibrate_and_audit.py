"""Calibrate visit weights from model interventions or audit paired logits on CPU."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from loopswap.core import VISITS, certificate, exact_objective, route, visit_weights


def log_probabilities(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def calibrate(reference, perturbed):
    """Mean forward KL per visit for a common finite perturbation."""
    reference, perturbed = (np.asarray(x, dtype=np.float64) for x in (reference, perturbed))
    if reference.ndim != 3 or reference.shape != perturbed.shape or min(reference.shape) < 1:
        raise ValueError("Expected matching [visits, samples, vocabulary] logits")
    if not np.isfinite(reference).all() or not np.isfinite(perturbed).all():
        raise ValueError("Logits must be finite")
    p, q = log_probabilities(reference), log_probabilities(perturbed)
    response = (np.exp(p) * (p - q)).sum(axis=-1).mean(axis=1)
    return response, visit_weights(response)


def synthetic():
    rng = np.random.default_rng(42)
    n = len(VISITS)
    reference = rng.standard_normal((n, 8, 32))
    perturbation = rng.normal(size=reference.shape) * np.linspace(0.05, 0.3, n)[:, None, None]
    return reference, reference + perturbation, rng.random((n, 4, 16)), rng.random((n, 16)) < 0.4


def model_probe(args):
    import torch

    from loopswap.inputs import windows, write_report
    from loopswap.vllm import PagingConfig, install_paged_inkling
    from loopswap.vllm.eval_harness import (
        Continuation,
        TeacherForcedScorer,
        make_llm,
        sampler_logits,
    )

    b, n = args.batch_size, args.prompt_len
    length = n + args.decode_steps + 1
    rows, source = windows(args.prompts, args.dataset, args.model, b * args.batches, length)
    config = PagingConfig(
        policy="Facility-Location",
        mode="resident_sim",
        logical_batch=b,
        online_weights=(1.0,) * len(VISITS),
        probe_logits=True,
    )
    llm = make_llm(
        args.model.resolve(),
        trace_replay=True,
        max_model_len=max(1024, length),
        max_num_batched_tokens=max(4096, b * n),
    )
    runtime = install_paged_inkling(llm, config)
    scorer = TeacherForcedScorer(llm, runtime)

    def logits(items, intervention):
        runtime.coordinator.intervention = intervention
        with sampler_logits(runtime.runner) as frames:
            scorer.score(items)
        torch.cuda.synchronize()
        by_request = {request: [] for request in scorer.request_ids}
        for ids, matrix in frames:
            for request, row in zip(ids, matrix, strict=True):
                external = request if request in by_request else request.rsplit("-", 1)[0]
                by_request[external].append(row)
        if len(by_request) != b or any(len(r) != args.decode_steps + 1 for r in by_request.values()):
            raise RuntimeError("Incomplete teacher-forced logits")
        if intervention and runtime.coordinator.swaps != b * args.decode_steps:
            raise RuntimeError("Unexpected number of perturbed tokens")
        return torch.stack([torch.stack(r[1:]) for r in by_request.values()]).flatten(0, 1)

    response = np.zeros((len(args.swap_counts), len(VISITS)))
    for start in range(0, len(rows), b):
        items = [Continuation(tuple(row[:n]), tuple(row[n:])) for row in rows[start : start + b].tolist()]
        reference = logits(items, None)
        for j in range(len(VISITS)):
            for i, count in enumerate(args.swap_counts):
                changed = logits(items, (j, count))
                # Bound peak memory even for large vocabularies.
                for base, other in zip(reference.split(16), changed.split(16), strict=True):
                    log_p = base.to(device="cuda", dtype=torch.float64).log_softmax(-1)
                    log_q = other.to(device="cuda", dtype=torch.float64).log_softmax(-1)
                    response[i, j] += (log_p.exp() * (log_p - log_q)).sum().item()
    response /= len(rows) * args.decode_steps
    mean = response.mean(axis=0)
    weights = visit_weights(mean)
    write_report(
        args.output,
        dict(
            prompt_source=source,
            swap_counts=args.swap_counts,
            positions=len(rows) * args.decode_steps,
            response_by_count=response.tolist(),
            response=mean.tolist(),
            weights=weights.tolist(),
        ),
    )
    print(f"Calibrated {len(weights)} visits. Mean weight {weights.mean():.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    from loopswap.inputs import add_source

    add_source(parser)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--decode-steps", type=int, default=63)
    parser.add_argument("--swap-counts", nargs="+", type=int, default=[2, 4])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--model", type=Path)
    group.add_argument("--input", type=Path, help="NPZ with reference, perturbed, scores and resident arrays")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--lam", type=float, default=0.25)
    parser.add_argument("--milp", action="store_true", help="Solve each visit exactly with SciPy")
    parser.add_argument(
        "--output", type=Path, default=Path(os.getenv("LOOPSWAP_OUTPUT_DIR", "outputs")) / "audit.json"
    )
    args = parser.parse_args()
    if args.model:
        if (
            not args.model.is_dir()
            or args.milp
            or not 1 <= args.batch_size <= 16
            or args.prompt_len < 2
            or min(args.batches, args.decode_steps) < 1
            or any(not 1 <= k <= 8 for k in args.swap_counts)
        ):
            parser.error(
                "Use a local model, valid batch and token counts, and swap counts 1–8. MILP is CPU-only."
            )
        return model_probe(args)
    if args.prompts or args.dataset:
        parser.error("Token inputs require --model")
    if args.input:
        with np.load(args.input, allow_pickle=False) as data:
            reference, perturbed, scores, resident = (
                data[k] for k in ("reference", "perturbed", "scores", "resident")
            )
    else:
        reference, perturbed, scores, resident = synthetic()

    response, weights = calibrate(reference, perturbed)
    if (
        scores.ndim != 3
        or len(scores) != len(weights)
        or resident.shape != (len(weights), scores.shape[2])
        or not np.isin(resident, [0, 1]).all()
    ):
        parser.error("Expected scores [visits, batch, experts] and binary resident [visits, experts]")
    rows = []
    for q, warm, weight in zip(scores, resident, weights, strict=True):
        weighted = np.asarray(q, dtype=np.float64) * weight
        selected = route(weighted, warm, args.top_k, args.lam)
        row = certificate(weighted, warm, selected, args.lam, one_step=True)
        if args.milp:
            optimum = float(exact_objective(weighted, warm, args.top_k, args.lam))
            if not row["objective"] - 1e-7 <= optimum <= row["dual_upper"] + 1e-7:
                raise ArithmeticError("MILP optimum lies outside the primal and dual bounds")
            row["optimum"] = optimum
        rows.append(row)
    count = sum(row["certificate_hit"] for row in rows)
    report = dict(
        synthetic=args.input is None,
        top_k=args.top_k,
        lam=args.lam,
        response=response.tolist(),
        weights=weights.tolist(),
        certified=count,
        visits=rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Certified {count}/{len(rows)} visits. Mean weight {weights.mean():.6f}")
    if args.milp:
        print(f"Verified {len(rows)} objective bounds with SciPy MILP")


if __name__ == "__main__":
    main()
