"""Measure Inkling2 decode throughput with physical expert paging."""

import argparse
import json
import os
from pathlib import Path
from statistics import median

from loopswap.experiments import configured, policy_args, prepare_oracle
from loopswap.inputs import add_source, windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    policy_args(parser)
    add_source(parser)
    parser.add_argument("--mode", choices=("humming_paged", "bf16_paged"), default="humming_paged")
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--output", type=Path, default=Path(os.getenv("LOOPSWAP_OUTPUT_DIR", "outputs")) / "serving.json"
    )
    args = parser.parse_args()
    if not args.model or not args.model.is_dir():
        parser.error("Set --model or LOOPSWAP_MODEL_DIR to a local Inkling2 checkpoint directory")
    if not 1 <= args.batch_size <= 16 or min(args.decode_steps, args.repeats) < 1 or args.prompt_len < 2:
        parser.error("Use batch size 1–16, prompt length >= 2, and positive steps and repeats")
    config = configured(parser, args, args.mode)
    import torch

    from loopswap.vllm import install_paged_inkling
    from loopswap.vllm.eval_harness import decode, make_llm
    from loopswap.vllm.generation_guard import reject_preemption
    from loopswap.vllm.single_graph import (
        assert_single_graph_decode,
        inspect_graph_breaks,
    )

    batch = args.batch_size
    torch.manual_seed(42)
    prompts, source = windows(args.prompts, args.dataset, args.model, batch, args.prompt_len)
    prompts = prompts.tolist()
    llm = make_llm(
        config.checkpoint,
        max_model_len=max(1024, args.prompt_len + args.decode_steps + 2),
        max_num_batched_tokens=max(4096, batch * args.prompt_len),
        cudagraph_capture_sizes=sorted({1, batch, 4, 16, 32}),
    )
    runtime = install_paged_inkling(llm, config)
    runs = []
    with reject_preemption(llm):
        warmup = args.decode_steps + 1 if args.policy == "Belady" else 3
        prepare_oracle(runtime, config, lambda: decode(llm, prompts, warmup))
        runtime.reset_cache()
        decode(llm, prompts, warmup)
        for _ in range(args.repeats):
            runtime.reset_cache()
            # The first sampled token comes from prefill.
            decode(llm, prompts, args.decode_steps + 1)
            stats = runtime.telemetry.report()["decode"]
            if (stats["steps"], stats["tokens"]) != (args.decode_steps, batch * args.decode_steps):
                raise RuntimeError("Unexpected decode geometry")
            runs.append(stats)
    if config.single_graph:
        assert_single_graph_decode(inspect_graph_breaks(runtime), config.policy)
    result = dict(
        mode=args.mode,
        prompt_source=source,
        single_graph=config.single_graph,
        tau=config.tau,
        policy=args.policy,
        eviction=args.eviction,
        batch_size=batch,
        cache_slots=args.cache_slots,
        lam=args.lam,
        prompt_len=args.prompt_len,
        decode_steps=args.decode_steps,
        median_tokens_per_second=median(r["tokens_per_second"] for r in runs),
        runs=runs,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Median decode throughput {result['median_tokens_per_second']:.2f} tokens/s")


if __name__ == "__main__":
    main()
