"""Capture native LoopMoE routes or replay saved traces with a CPU cache planner."""

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from loopswap.core.loopmoe_replay import POLICIES, replay
from loopswap.inputs import add_source, windows, write_report


def extract(path, args):
    import torch
    from transformers import AutoModelForCausalLM

    model = (
        AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=args.trust_local_code, dtype="auto"
        )
        .to(args.device)
        .eval()
    )
    stack = model.model.stack.layers
    layers, passes = len(stack), int(model.config.num_stacks)
    experts, k = int(model.config.num_experts), int(model.config.num_active)
    b, n = args.batch_size, args.tokens
    tokens, source = windows(args.prompts, args.dataset, path, b, n)
    if not args.prompts and not args.dataset:
        tokens %= int(model.config.vocab_size)
    events = {}
    phase = {}

    def capture(i, output):
        j = phase[i] * layers + i
        if j in events or not 0 <= j < layers * passes:
            raise ValueError("Unexpected repeated or out-of-range router visit")
        _, prob, _, ids = output
        events[j] = (
            ids.reshape(b, n, k).int().cpu().numpy(),
            prob.reshape(b, n, experts).float().cpu().numpy(),
        )

    with torch.inference_mode(), ExitStack() as handles:
        for i, layer in enumerate(stack):

            def before(module, inputs, kwargs, index=i):
                phase[index] = int(kwargs["loop_step"])

            handles.callback(layer.register_forward_pre_hook(before, with_kwargs=True).remove)
            routers = layer.router if isinstance(layer.router, torch.nn.ModuleList) else [layer.router]
            for router in routers:

                def after(module, inputs, output, index=i):
                    capture(index, output)

                handles.callback(router.register_forward_hook(after).remove)
        model(input_ids=torch.as_tensor(tokens, device=args.device), use_cache=False)
    if len(events) != layers * passes:
        raise RuntimeError("Incomplete multi-pass route trace")
    ids, scores = (
        np.stack([events[j][i] for j in range(len(events))], axis=1).transpose(2, 1, 0, 3) for i in range(2)
    )
    return dict(ids=ids, scores=scores, layers=layers, passes=passes, prompt_source=source)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("trace", "replay"), required=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--model", type=Path)
    group.add_argument("--models-json", type=Path, help="JSON list of local checkpoint paths")
    p.add_argument("--traces", type=Path, required=True, help="One NPZ or directory of traces")
    p.add_argument("--capacities", type=int, nargs="+", help="Slots per layer")
    p.add_argument("--prices", type=float, nargs="+", default=[0.0, 0.05, 0.1])
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--trust-local-code", action="store_true", help="Allow custom code from trusted checkpoints")
    add_source(p)
    p.add_argument(
        "--output", type=Path, default=Path(os.getenv("LOOPSWAP_OUTPUT_DIR", "outputs")) / "loopmoe.json"
    )
    args = p.parse_args()
    if args.mode == "replay" and any((args.model, args.models_json, args.prompts, args.dataset)):
        p.error("Replay reads only --traces")
    if not 1 <= args.batch_size <= 16 or args.tokens < 1:
        p.error("Use a batch size of 1–16 and a positive token count")
    if args.mode == "trace":
        if not (args.model or args.models_json):
            p.error("Trace capture requires --model or --models-json")
        paths = json.loads(args.models_json.read_text()) if args.models_json else [str(args.model)]
        if (
            not isinstance(paths, list)
            or not paths
            or not all(isinstance(x, str) and Path(x).is_dir() for x in paths)
        ):
            p.error("Expected a nonempty list of local model directories")
        if len(paths) > 1 and args.traces.suffix == ".npz":
            p.error("Use a trace directory with multiple models")
        files = []
        for i, name in enumerate(paths):
            target = args.traces if args.traces.suffix == ".npz" else args.traces / f"{i}-{Path(name).name}.npz"
            target.parent.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(target, **extract(Path(name), args))
            files.append(target)
    else:
        files = sorted(args.traces.glob("*.npz")) if args.traces.is_dir() else [args.traces]
    if not files:
        p.error("No NPZ traces found")
    reports = []
    for file in files:
        with np.load(file, allow_pickle=False) as trace:
            ids, scores = trace["ids"], trace["scores"]
            layers, passes = int(trace["layers"]), int(trace["passes"])
        capacities = args.capacities or sorted({max(1, scores.shape[-1] // d) for d in (8, 4, 2)})
        for slots in capacities:
            for policy in POLICIES:
                for price in args.prices if policy == "LoopSwap-R" else (0.0,):
                    reports.append(
                        dict(
                            trace=file.name,
                            layers=layers,
                            passes=passes,
                            tokens=ids.shape[0],
                            batch_size=ids.shape[2],
                            **replay(ids, scores, layers, passes, slots, policy, price),
                        )
                    )
    write_report(args.output, reports)
    print(f"Evaluated {len(reports)} configurations on {len(files)} traces")


if __name__ == "__main__":
    main()
