"""Single-graph generation and teacher-forced continuation scoring on vLLM V1."""

from dataclasses import dataclass
from contextlib import contextmanager
import math


@dataclass(frozen=True, slots=True)
class Continuation:
    prefix: tuple[int, ...]
    target: tuple[int, ...]

    def __post_init__(self):
        if not self.prefix or not self.target:
            raise ValueError("Scoring requires a nonempty prefix and continuation")


@dataclass(frozen=True, slots=True)
class Score:
    token_nll: tuple[float, ...]
    greedy_match: bool | None = None
    greedy_tokens: tuple[bool, ...] = ()

    @property
    def nll(self):
        return math.fsum(self.token_nll)


def teacher_batches(items, logical_batch, physical_batch, max_prefill_tokens):
    """Pack equal-duration logical groups without changing example order in results."""
    if logical_batch < 1 or physical_batch < logical_batch or physical_batch % logical_batch:
        raise ValueError("Invalid physical/logical teacher-forcing geometry")
    buckets = {}
    for index, item in enumerate(items):
        buckets.setdefault(len(item.target), []).append(index)
    packed, cost = [], 0
    max_groups = physical_batch // logical_batch
    for length in sorted(buckets, reverse=True):
        indices = sorted(buckets[length], key=lambda index: len(items[index].prefix))
        for start in range(0, len(indices), logical_batch):
            group = tuple(indices[start:start + logical_batch])
            size = sum(len(items[i].prefix) for i in group)
            if size > max_prefill_tokens:
                raise ValueError("One logical group would require chunked prefill")
            if len(packed) == max_groups or cost + size > max_prefill_tokens:
                yield tuple(packed)
                packed, cost = [], 0
            packed.append(group)
            cost += size
    if packed:
        yield tuple(packed)


def score_tokens(target, rows, *, track_greedy=False):
    """Read the raw vLLM trace score and, if requested, the native top-1 token."""
    if len(target) != len(rows):
        raise ValueError("The vLLM score count does not match the continuation")
    losses = []
    matches = []
    correct = True if track_greedy else None
    for token, row in zip(target, rows, strict=True):
        value = float(row[token].logprob)
        if not math.isfinite(value):
            raise ValueError("Nonfinite teacher-forced log-probability")
        losses.append(-value)
        if track_greedy:
            # With logprobs=1 vLLM emits the forced token and native top-1.
            # They occupy a single dictionary entry when they are identical.
            if len(row) not in (1, 2):
                raise ValueError("Expected the forced token and the native top-1 token")
            matches.append(len(row) == 1)
            correct &= matches[-1]
    return Score(tuple(losses), correct, tuple(matches))


def summarize_scores(scores):
    tokens = sum(len(score.token_nll) for score in scores)
    if not tokens:
        raise ValueError("No continuation tokens were scored")
    nll = math.fsum(score.nll for score in scores)
    return {"sequences": len(scores), "target_tokens": tokens, "total_nll": nll,
            "mean_nll": nll / tokens, "perplexity": math.exp(nll / tokens)}


def encode_pair(tokenizer, prefix, continuation):
    """Tokenize the joined text and preserve its explicit prefix boundary."""
    before = tokenizer.encode(prefix, add_special_tokens=False)
    joined = tokenizer.encode(prefix + continuation, add_special_tokens=False)
    if joined[:len(before)] != before:
        raise ValueError("Text boundary splits a tokenizer token")
    return Continuation(tuple(before), tuple(joined[len(before):]))


class TeacherForcedScorer:
    def __init__(self, llm, runtime, *, allow_physical=False):
        self.allow_physical = allow_physical
        self.llm, self.runtime = llm, runtime
        runner = runtime.runner
        if runner.sampler.trace_replay_state is None:
            raise ValueError("Enable vLLM trace replay to teacher-force continuations")
        if runner.vllm_config.cache_config.enable_prefix_caching:
            raise ValueError("Disable vLLM prefix reuse for independent warm expert caches")
        self.max_prefill = runner.vllm_config.scheduler_config.max_num_batched_tokens
        self.max_length = runner.model_config.max_model_len

    def score(self, items, *, track_greedy=False):
        from vllm import SamplingParams

        config = self.runtime.config
        if config.mode != "resident_sim" and not self.allow_physical:
            raise ValueError("Teacher-forced quality uses resident_sim with logical cache paging")
        if any(len(item.prefix) + len(item.target) > self.max_length for item in items):
            raise ValueError("A continuation exceeds the configured vLLM sequence length")
        results = {}
        for groups in teacher_batches(items, config.logical_batch, config.physical_batch, self.max_prefill):
            indices = [idx for group in groups for idx in group]
            positions = [g * config.logical_batch + b
                         for g, group in enumerate(groups) for b in range(len(group))]
            prompts = [{"prompt_token_ids": list(items[i].prefix)} for i in indices]
            params = [SamplingParams(temperature=0., ignore_eos=True, detokenize=False,
                                     max_tokens=len(items[i].target), logprobs=int(track_greedy),
                                     trace_decode_token_ids=list(items[i].target)) for i in indices]
            self.runtime.reset_cache()
            request_ids = self.llm.enqueue(prompts, params, use_tqdm=False)
            if len(request_ids) != len(indices):
                raise RuntimeError("vLLM did not enqueue every teacher-forced request")
            self.request_ids = tuple(request_ids)
            self.runtime.lanes.update(zip(request_ids, positions, strict=True))
            self.runtime.require_complete_prefill = True
            try:
                outputs = self.llm.wait_for_completion(use_tqdm=False)
            finally:
                self.runtime.require_complete_prefill = False
            for index, output in zip(indices, outputs, strict=True):
                item = items[index]
                completion, = output.outputs
                if (tuple(output.prompt_token_ids) != item.prefix
                        or tuple(completion.token_ids) != item.target):
                    raise RuntimeError("vLLM failed to replay the prescribed continuation")
                results[index] = score_tokens(item.target, completion.logprobs, track_greedy=track_greedy)
        return [results[i] for i in range(len(items))]

    def score_choices(self, requests):
        """Score harness choices in input order, moving one prefix token into decode when possible."""
        from ..experiments import prepare_oracle

        config = self.runtime.config
        buckets = {}
        for index, (_, prefix, target) in enumerate(requests):
            if not prefix or not target or len(target) >= self.max_length:
                raise ValueError("Expected a nonempty prefix and a continuation within context")
            prefix = list(prefix)[-(self.max_length - len(target)) :]
            shift = int(len(prefix) > 1)
            item = Continuation(
                tuple(prefix[: len(prefix) - shift]), tuple(prefix[len(prefix) - shift :] + list(target))
            )
            buckets.setdefault(len(item.target), []).append((index, shift, item))
        results = [None] * sum(map(len, buckets.values()))
        for group in buckets.values():
            for start in range(0, len(group), config.logical_batch):
                chunk = group[start : start + config.logical_batch]

                def run():
                    return self.score([item for _, _, item in chunk], track_greedy=True)

                prepare_oracle(self.runtime, config, run)
                for (index, shift, _), score in zip(chunk, run(), strict=True):
                    results[index] = (-sum(score.token_nll[shift:]), all(score.greedy_tokens[shift:]))
        return results

    def direct_lossless(self, item):
        """Score the same continuation from a single unmodified causal prefill."""
        from vllm import SamplingParams

        if self.runtime.config.policy != "Resident":
            raise ValueError("Direct causal reference requires resident routing")
        self.runtime.reset_cache()
        (output,) = self.llm.generate(
            [{"prompt_token_ids": list(item.prefix + item.target)}],
            SamplingParams(temperature=0., ignore_eos=True, detokenize=False,
                           max_tokens=1, prompt_logprobs=0),
            use_tqdm=False,
        )
        return score_tokens(item.target, output.prompt_logprobs[len(item.prefix):])


def sequence_nll_errors(reference, measured):
    """Compare sequence mean NLL and retain the mean tokenwise error as a diagnostic."""
    sequence_errors, token_errors = [], []
    for expected, actual in zip(reference, measured, strict=True):
        differences = [a - b for a, b in zip(expected.token_nll, actual.token_nll, strict=True)]
        sequence_errors.append(abs(math.fsum(differences)) / len(differences))
        token_errors.append(math.fsum(map(abs, differences)) / len(differences))
    return max(sequence_errors), max(token_errors)


def setup_engine():
    import os
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
    os.environ.setdefault("VLLM_BATCH_INVARIANT", "0")
    from . import patch_sm90_compat
    patch_sm90_compat()


def make_llm(model, *, max_model_len=1024, max_num_batched_tokens=4096,
             cudagraph_capture_sizes=None, trace_replay=False,
             kv_cache_memory_bytes=6 * 1024**3):
    """Construct a synchronous single-device engine with decode graph capture."""
    setup_engine()
    from vllm import LLM

    return LLM(
        model=str(model), tensor_parallel_size=1, max_model_len=max_model_len, max_num_seqs=32,
        max_num_batched_tokens=max_num_batched_tokens, enable_prefix_caching=False, seed=42,
        kv_cache_memory_bytes=kv_cache_memory_bytes, trust_remote_code=False,
        enable_trace_replay=trace_replay, logprobs_mode="raw_logprobs",
        async_scheduling=False,
        compilation_config={"cudagraph_mode": "PIECEWISE", "use_breakable_cudagraph": True,
                            "cudagraph_capture_sizes": cudagraph_capture_sizes or [1, 4, 16, 32]},
    )


def decode(llm, prompts, steps):
    import time
    import numpy as np
    import torch
    from vllm import SamplingParams

    params = SamplingParams(temperature=0., ignore_eos=True, max_tokens=steps)
    inputs = [{"prompt_token_ids": prompt} for prompt in prompts]
    torch.cuda.synchronize()
    before = time.perf_counter()
    outputs = llm.generate(inputs, params, use_tqdm=False)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - before
    tokens = np.array([output.outputs[0].token_ids for output in outputs], dtype=np.int64)
    if tokens.shape != (len(inputs), steps):
        raise RuntimeError(f"Incomplete generation {tokens.shape} for {(len(inputs), steps)}")
    return tokens, outputs, seconds


@contextmanager
def sampler_logits(runner):
    """Collect real vLLM sampler inputs before any logits processors."""
    state = runner.model_state
    compute, sample = state.compute_sample_logits, runner.sample
    frames = []
    requests = None

    def capture(hidden):
        result = compute(hidden)
        if requests is not None:
            frames.append((requests, result.detach().to("cpu", non_blocking=True)))
        return result

    def wrapped(hidden, input_batch, grammar_output):
        nonlocal requests
        requests = tuple(input_batch.req_ids)
        try:
            return sample(hidden, input_batch, grammar_output)
        finally:
            requests = None

    state.compute_sample_logits = capture
    runner.sample = wrapped
    try:
        yield frames
    finally:
        runner.sample = sample
        state.compute_sample_logits = compute
