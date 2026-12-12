"""Score held-out continuation tokens and audit online expert routing."""

import argparse
import os
from pathlib import Path

from loopswap.experiments import configured, policy_args, prepare_oracle
from loopswap.inputs import add_source, windows, write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    policy_args(parser)
    parser.add_argument(
        "--mode", choices=("resident_sim", "humming_paged", "bf16_paged"), default="resident_sim"
    )
    add_source(parser, "--corpus", required=True)
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--decode-steps", type=int, default=128)
    parser.add_argument("--batches", type=int, default=1)
    parser.add_argument("--eviction", choices=("markov", "unified_lru", "per_layer_lru"), default="markov")
    parser.add_argument(
        "--audit-lp", action="store_true", help="Evaluate the LP bound at each live decode visit"
    )
    parser.add_argument("--separable", action="store_true", help="Charge each request separately")
    parser.add_argument(
        "--unbiased-score", action="store_true", help="Use sigmoid logits before adding gate bias"
    )
    parser.add_argument(
        "--output", type=Path, default=Path(os.getenv("LOOPSWAP_OUTPUT_DIR", "outputs")) / "ppl.json"
    )
    args = parser.parse_args()
    if args.prompt_len < 2 or min(args.batches, args.decode_steps) < 1:
        parser.error("Use a prefix of at least two tokens and positive batch and step counts")
    config = configured(parser, args, args.mode)
    from loopswap.inkling_renewal import PAGE_BYTES
    from loopswap.vllm import install_paged_inkling
    from loopswap.vllm.eval_harness import (
        Continuation,
        TeacherForcedScorer,
        make_llm,
        summarize_scores,
    )

    b, n = args.batch_size, args.prompt_len
    length = n + args.decode_steps + 1
    rows, source = windows(args.prompts, args.dataset, args.model, b * args.batches, length, corpus=True)
    llm = make_llm(
        args.model.resolve(),
        trace_replay=True,
        max_model_len=max(1024, length),
        max_num_batched_tokens=max(4096, b * n),
    )
    runtime = install_paged_inkling(llm, config)
    scorer = TeacherForcedScorer(llm, runtime, allow_physical=True)
    transfer_bytes = 0
    misses = 0
    audits = []
    scores = []
    for start in range(0, len(rows), b):
        items = [Continuation(tuple(row[:n]), tuple(row[n:])) for row in rows[start : start + b].tolist()]
        prepare_oracle(runtime, config, lambda: scorer.score(items))
        # The first target is predicted by prefill. Only count subsequent decode steps.
        for result in scorer.score(items):
            scores.append(type(result)(result.token_nll[1:]))
        misses += runtime.group_misses(0)
        if config.mode != "resident_sim":
            metrics = runtime.telemetry.report()["decode"]
            if metrics["tokens"] != b * args.decode_steps:
                raise RuntimeError("Incorrect number of decode tokens")
            transfer_bytes += round(metrics["h2d_mb_per_token"] * metrics["tokens"] * 1e6)
        if args.audit_lp:
            audits.extend(runtime.coordinator.dual_audit)
    report = summarize_scores(scores)
    report.update(
        prompt_source=source,
        policy=args.policy,
        cache_slots=args.cache_slots,
        eviction=args.eviction,
        lam=args.lam,
        batch_size=b,
        separable=args.separable,
        unbiased_score=args.unbiased_score,
        misses=misses,
        misses_per_token=misses / report["target_tokens"],
        mode=args.mode,
        tau=config.tau,
    )
    if args.mode == "resident_sim":
        report.update(
            transfer_bytes=misses * PAGE_BYTES,
            transfer_model="logical BF16 demand pages",
            page_bytes=PAGE_BYTES,
        )
    else:
        report.update(transfer_bytes=transfer_bytes, transfer_model="physical decode transfers")
    if args.audit_lp:
        if len(audits) != args.batches * args.decode_steps * 48:
            raise RuntimeError("Incomplete visit audit")
        hits = sum(r["certificate_hit"] for r in audits)
        report["lp"] = dict(
            visits=len(audits),
            certified=hits,
            rate=hits / len(audits),
            mean_gap=sum(r["duality_gap"] for r in audits) / len(audits),
        )
    write_report(args.output, report)
    print(f"Perplexity {report['perplexity']:.5f}, misses/token {report['misses_per_token']:.3f}")


if __name__ == "__main__":
    main()
