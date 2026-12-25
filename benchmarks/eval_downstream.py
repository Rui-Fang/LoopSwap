"""Run standard evaluation tasks or export ungraded text predictions."""

import argparse
from itertools import islice
from pathlib import Path

from loopswap.experiments import configured, policy_args, prepare_oracle
from loopswap.inputs import export_predictions, records, write_report


def generate(args, config):
    from loopswap.vllm import install_paged_inkling
    from loopswap.vllm.eval_harness import make_llm

    max_batched = (
        args.max_num_batched_tokens
        if args.max_num_batched_tokens is not None
        else max(args.max_length, min(32768, max(4096, args.batch_size * args.max_length)))
    )
    llm = make_llm(
        config.checkpoint,
        max_model_len=args.max_length,
        max_num_batched_tokens=max_batched,
        kv_cache_memory_bytes=int(round(args.kv_cache_gib * 1024**3)),
    )
    runtime = install_paged_inkling(llm, config)
    from vllm import SamplingParams

    params = SamplingParams(
        temperature=0.0, max_tokens=args.max_tokens, ignore_eos=config.policy == "Belady Oracle"
    )

    def predict(prompts):
        def run():
            runtime.reset_cache()
            return llm.generate(prompts, params, use_tqdm=False)

        prepare_oracle(runtime, config, run)
        return [row.outputs[0].text for row in run()]

    data = records(args.input, dataset=not Path(args.input).is_file())
    export_predictions(
        islice(data, args.limit),
        args.output,
        args.prompt_field,
        args.batch_size,
        predict,
        args.prediction_field,
    )


def evaluate(args, config):
    from loopswap.vllm import install_paged_inkling
    from loopswap.vllm.eval_harness import (
        TeacherForcedScorer,
        setup_engine,
    )

    setup_engine()
    from lm_eval import simple_evaluate
    from lm_eval.models.vllm_causallms import VLLM

    class PagedModel(VLLM):
        def _model_generate(self, *pos, **kw):
            generate_batch = super()._model_generate

            def run():
                self.runtime.reset_cache()
                return generate_batch(*pos, **kw)

            prepare_oracle(self.runtime, config, run)
            return run()

        def _loglikelihood_tokens(self, requests, disable_tqdm=False):
            # Score continuations through the decode router, including single-token choices.
            scorer = TeacherForcedScorer(self.model, self.runtime, allow_physical=True)
            return scorer.score_choices(requests)

    max_batched = (
        args.max_num_batched_tokens
        if args.max_num_batched_tokens is not None
        else max(4096, args.batch_size * args.max_length)
    )
    model = PagedModel(
        pretrained=str(config.checkpoint),
        batch_size=args.batch_size,
        max_model_len=args.max_length,
        max_num_seqs=32,
        max_gen_toks=args.max_tokens,
        kv_cache_memory_bytes=int(round(args.kv_cache_gib * 1024**3)),
        max_num_batched_tokens=max_batched,
        enable_prefix_caching=False,
        enable_trace_replay=True,
        async_scheduling=False,
        logprobs_mode="raw_logprobs",
        compilation_config={
            "cudagraph_mode": "PIECEWISE",
            "use_breakable_cudagraph": True,
            "cudagraph_capture_sizes": [1, 4, 16, 32],
        },
    )
    model.runtime = install_paged_inkling(model.model, config)
    report = simple_evaluate(
        model=model,
        tasks=args.tasks.split(","),
        limit=args.limit,
        batch_size=args.batch_size,
        log_samples=False,
    )
    write_report(args.output, report["results"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    policy_args(p)
    p.add_argument("--mode", choices=("lm-eval", "generate"), required=True)
    p.add_argument(
        "--paging-mode",
        choices=("humming_paged", "bf16_paged", "resident_sim"),
        default="humming_paged",
        help="Expert paging backend mode",
    )
    p.add_argument("--tasks", help="Comma-separated harness task names")
    p.add_argument("--input", help="JSONL path or dataset name[:configuration[:split]]")
    p.add_argument("--prompt-field", default="prompt")
    p.add_argument("--prediction-field", default="prediction")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--max-num-batched-tokens", type=int)
    p.add_argument("--kv-cache-gib", type=float, default=6.0)
    p.add_argument("--limit", type=int)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.mode == "generate":
        if not args.input or args.tasks:
            p.error("generate requires --input and does not take --tasks")
        if Path(args.input).resolve() == args.output.resolve():
            p.error("Choose a separate output file")
        if args.input.endswith(".jsonl") and not Path(args.input).is_file():
            p.error("Input JSONL does not exist")
    elif not args.tasks or args.input:
        p.error("lm-eval requires --tasks and does not take --input")
    if not 0 < args.max_tokens < args.max_length or (args.limit is not None and args.limit < 1):
        p.error("Use positive limits and a generation length below --max-length")
    if args.kv_cache_gib <= 0 or (
        args.max_num_batched_tokens is not None and args.max_num_batched_tokens < args.max_length
    ):
        p.error("Use positive --kv-cache-gib and --max-num-batched-tokens >= --max-length")
    config = configured(p, args, args.paging_mode)
    (generate if args.mode == "generate" else evaluate)(args, config)


if __name__ == "__main__":
    main()
