"""Time two-bank expert paging on a consumer GPU."""

import argparse
import json
import math
import os
from pathlib import Path

from loopswap.inputs import add_source, weights_from, windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source(parser)
    parser.add_argument("--eval-ppl", action="store_true", help="Score real tokens after prefill")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--model", type=Path, default=os.getenv("LOOPSWAP_MODEL_DIR"))
    parser.add_argument(
        "--policy",
        choices=(
            "Per-Layer LRU",
            "Unified-LRU",
            "Unified-LFU",
            "LoopSwap",
            "LoopSwap-R",
            "MoCCE",
            "CECAR",
            "OEA",
            "OEA-Cache",
            "XShare",
            "XShare-TopK",
            "LoopSwap-R-Orig",
        ),
        default="LoopSwap",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--cache-slots", type=int, default=16, help="Expert slots per physical layer")
    parser.add_argument("--lam", "--tau", type=float, default=0.0, help="Price per distinct cold expert")
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument(
        "--output", type=Path, default=Path(os.getenv("LOOPSWAP_OUTPUT_DIR", "outputs")) / "edge.json"
    )
    args = parser.parse_args()
    if not args.model or not args.model.is_dir():
        parser.error("Set --model or LOOPSWAP_MODEL_DIR to a local Inkling2 checkpoint directory")
    if not 1 <= args.batch_size <= 16 or not 8 <= args.cache_slots <= 128:
        parser.error("Use batch size 1–16 and 8–128 slots per layer")
    length = args.prompt_len + args.decode_steps
    if args.prompt_len < 2 or args.decode_steps < 1 or length > 8192:
        parser.error("Use a prompt of at least two tokens and positive decode steps totaling at most 8192")
    if not math.isfinite(args.lam) or args.lam < 0 or (args.lam and args.policy.endswith(("LRU", "LFU"))):
        parser.error("Use a finite nonnegative --lam and zero for LRU policies")

    if args.weights and not args.policy.startswith("LoopSwap"):
        parser.error("--weights requires LoopSwap routing")
    if args.policy.startswith("OEA") and args.lam > 1:
        parser.error("OEA requires a threshold in [0, 1]")
    if args.eval_ppl and not (args.prompts or args.dataset):
        parser.error("--eval-ppl requires --prompts or --dataset")
    import torch

    from loopswap.vllm.edge.physical import TwoBankStore
    from loopswap.vllm.edge.runner import Batch, Runner

    torch.manual_seed(42)
    policy = "LoopSwap-R" if args.policy == "LoopSwap" and args.lam else args.policy
    b = args.batch_size
    if policy == "XShare":
        policy = "XShare-TopK"
    rows, source = windows(
        args.prompts,
        args.dataset,
        args.model,
        b,
        length + 1 if args.eval_ppl else args.prompt_len,
        corpus=args.eval_ppl,
    )
    prompts = rows[:, : args.prompt_len].tolist()
    teacher = rows[:, args.prompt_len :] if args.eval_ppl else None
    with torch.inference_mode():
        runner = Runner(max_model_len=max(128, (length + 15) // 16 * 16), max_num_seqs=b, model=args.model)
        store = TwoBankStore(runner.model)
        store.configure(
            args.cache_slots, policy, args.lam, b, weights_from(args.weights) if args.weights else None
        )
        batch = Batch(runner, b, args.prompt_len)
        batch.run(prompts, min(args.decode_steps, 16), store)
        torch.cuda.reset_peak_memory_stats()
        _, seconds = batch.run(prompts, args.decode_steps, store, teacher=teacher)
        if store.bytes != store.expected_bytes:
            raise RuntimeError("Measured transfer volume differs from the paging plan")
        report = dict(
            policy=policy,
            prompt_source=source,
            misses_per_token=store.misses / (b * args.decode_steps),
            perplexity=math.exp(batch.nll / (b * args.decode_steps)) if args.eval_ppl else None,
            batch_size=b,
            cache_slots=args.cache_slots,
            lam=args.lam,
            prompt_len=args.prompt_len,
            decode_steps=args.decode_steps,
            seconds=seconds,
            tokens_per_second=b * args.decode_steps / seconds,
            misses=store.misses,
            transfer_bytes=store.bytes,
            max_waves=store.max_waves,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Decode throughput {report['tokens_per_second']:.2f} tokens/s")


if __name__ == "__main__":
    main()
