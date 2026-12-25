"""Offline checks for benchmark inputs, replay, interventions and prediction records."""

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from loopswap.core import MarkovCache, loopmoe, route
from loopswap.core.cpp import build_planner
from loopswap.core.loopmoe_replay import POLICIES, replay
from loopswap.experiments import make_config, policy_args
from loopswap.inputs import windows

DIRECTORY = Path(__file__).resolve().parents[1] / "benchmarks"


def script(name):
    spec = importlib.util.spec_from_file_location(name, DIRECTORY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "name",
    [
        "bench_serving",
        "bench_edge_overflow",
        "eval_downstream",
        "eval_ppl",
        "calibrate_and_audit",
        "bench_loopmoe",
        "verify_parity",
    ],
)
def test_help(name):
    result = subprocess.run(
        [sys.executable, str(DIRECTORY / f"{name}.py"), "--help"], check=True, text=True, capture_output=True
    )
    assert "usage:" in result.stdout


@pytest.mark.parametrize("extension", ["npy", "pt", "txt", "jsonl"])
def test_windows(extension, tmp_path):
    path = tmp_path / f"input.{extension}"
    data = np.arange(12).reshape(3, 4)
    if extension == "npy":
        np.save(path, data)
    elif extension == "pt":
        import torch

        torch.save(torch.tensor(data), path)
    elif extension == "txt":
        path.write_text("0 1\n2 3 4 5\n6 7 8 9 10 11")
    else:
        path.write_text(
            "\n".join(
                map(json.dumps, [{"token_ids": [0, 1, 2, 3]}, {"prompt": "4 5 6 7"}, {"text": "8 9 10 11"}])
            )
        )
    tokenizer = SimpleNamespace(encode=lambda text, **kw: list(map(int, text.split())))
    result, source = windows(path, None, None, 3, 4, tokenizer=tokenizer)
    assert source == "file"
    np.testing.assert_array_equal(result, data)


def test_synthetic_requires_no_source(tmp_path):
    args = (None, None, None, 4, 8)
    a, source = windows(*args)
    assert source == "synthetic"
    np.testing.assert_array_equal(a, windows(*args)[0])
    with pytest.raises(ValueError):
        windows(*args, corpus=True)
    path = tmp_path / "short.npy"
    np.save(path, [[1, 2]])
    with pytest.raises(ValueError):
        windows(path, None, None, 2, 8)
    np.save(path, [[1, -2]])
    with pytest.raises(ValueError):
        windows(path, None, None, 1, 2)


def test_dataset_stream(monkeypatch):
    def load(name, config, split, streaming):
        assert (name, config, split, streaming) == ("corpus", "raw", "test", True)
        yield {"token_ids": [3, 1]}

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load))
    data, source = windows(None, "corpus:raw:test", None, 1, 2)
    assert source == "dataset" and data.tolist() == [[3, 1]]


@pytest.mark.parametrize("price", [0.0, 0.25])
def test_loopmoe_replay_matches_reference(price):
    assert build_planner("loopmoe_planner").is_file()
    q = np.random.default_rng(1).random((8, 6, 2, 8))
    ids = (-q).argsort()[..., :2]
    cache = MarkovCache(6, 8, loopmoe(2, 3))
    demands = 0
    for i, (scores, native) in enumerate(zip(q.reshape(-1, 2, 8), ids.reshape(-1, 2, 2), strict=True)):
        chosen = route(scores, cache.resident(i % 6), 2, price, native=native)
        cache.access(i % 6, native, chosen)
        demands += np.unique(chosen).size
    got = replay(ids, q, 2, 3, 3, "LoopSwap-R", price)
    assert got["misses"] == cache.misses
    assert got["demands"] == demands
    if price == 0:
        assert got["misses"] == replay(ids, q, 2, 3, 3)["misses"]


def test_loopmoe_baselines_and_trace_cli(tmp_path):
    ids = np.array([0, 0, 1, 2, 0], dtype=np.int32).reshape(5, 1, 1, 1)
    scores = np.eye(3)[ids[..., 0]]
    assert replay(ids, scores, 1, 1, 2, "Unified-LRU")["misses"] == 4
    assert replay(ids, scores, 1, 1, 2, "Unified-LFU")["misses"] == 3
    path = tmp_path / "trace.npz"
    report = tmp_path / "report.json"
    np.savez(path, ids=ids, scores=scores, layers=1, passes=1)
    subprocess.run(
        [
            sys.executable,
            str(DIRECTORY / "bench_loopmoe.py"),
            "--mode",
            "replay",
            "--traces",
            str(path),
            "--capacities",
            "1",
            "2",
            "--prices",
            "0",
            ".1",
            "--output",
            str(report),
        ],
        check=True,
    )
    rows = json.loads(report.read_text())
    assert len(rows) == 12 and {row["policy"] for row in rows} == set(POLICIES)
    with pytest.raises(ValueError):
        replay(ids + 1, scores, 1, 1, 2)


def test_downstream_predictions(tmp_path):
    path = tmp_path / "answers.jsonl"
    rows = [dict(question=str(i), id=i) for i in range(5)]
    calls = []

    def predict(texts):
        calls.append(len(texts))
        return ["answer " + x for x in texts]

    script("eval_downstream").export_predictions(rows, path, "question", 2, predict, "output_list")
    result = list(map(json.loads, path.read_text().splitlines()))
    assert calls == [2, 2, 1]
    assert result == [dict(**row, output_list=["answer " + row["question"]]) for row in rows]


@pytest.mark.parametrize("mode,flag", [("generate", "--input"), ("lm-eval", "--tasks")])
def test_downstream_missing_arguments(mode, flag, tmp_path):
    run = subprocess.run(
        [
            sys.executable,
            str(DIRECTORY / "eval_downstream.py"),
            "--mode",
            mode,
            "--output",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 2 and flag in run.stderr


def test_fixed_count_swaps():
    from loopswap.vllm.online import swap_weakest

    ids = np.array([[3, 4, 0, 2]])
    scores = np.array([[0.3, 0.99, 0.4, 0.1, 0.2, 0.8, 0.5]])
    assert swap_weakest(ids, scores, 2).tolist() == [[0, 2, 1, 5]]


@pytest.mark.parametrize("eviction", ["markov", "per_layer_lru", "unified_lru", "unified_lfu"])
def test_host_audit(eviction, tmp_path):
    from loopswap.vllm.routing_policies import RoutingCoordinator

    p = argparse.ArgumentParser()
    policy_args(p)
    args = p.parse_args(["--model", str(tmp_path), "--lam", ".25"])
    args.eviction = eviction
    args.audit_lp = True
    coord = RoutingCoordinator(make_config(args, "resident_sim"))
    try:
        packet = np.random.default_rng(42).random((4, 136)).astype(np.float32)
        packet.view(np.int32)[:, :8] = (-packet[:, 8:]).argsort()[:, :8]
        selected = np.empty((4, 8), np.int32)
        actions = np.empty((128, 2), np.int32)
        for j in range(48):
            coord.plan_decode(
                j, packet, np.arange(4, dtype=np.int32)[None], (0, 0, 0, 0), selected, selected.copy(), actions
            )
        assert len(coord.dual_audit) == 48
        assert all(x["duality_gap"] >= -1e-10 for x in coord.dual_audit)
        assert coord.groups[0].misses > 0
        coord.reset_cache()
        assert not coord.dual_audit and coord.groups[0].misses == 0
    finally:
        coord.close()


@pytest.mark.parametrize("untied", [False, True])
def test_capture_router_visits(monkeypatch, tmp_path, untied):
    import torch
    from torch import nn

    class Router(nn.Module):
        def forward(self, x):
            return x, x, None, x.argmax(-1, keepdim=True)

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = nn.ModuleList([Router(), Router()]) if untied else Router()

        def forward(self, x, loop_step):
            router = self.router[loop_step] if untied else self.router
            return router(x)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(num_stacks=2, num_experts=4, num_active=1, vocab_size=42)
            self.model = SimpleNamespace(stack=SimpleNamespace(layers=[Layer(), Layer()]))

        def forward(self, input_ids, use_cache):
            for phase in range(2):
                for i, layer in enumerate(self.model.stack.layers):
                    x = torch.zeros(*input_ids.shape, 4)
                    x[..., 2 * phase + i] = 1.0
                    layer(x, loop_step=phase)

    model = Model()
    mock = SimpleNamespace(from_pretrained=lambda *a, **kw: model)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoModelForCausalLM=mock))
    args = SimpleNamespace(
        trust_local_code=False, device="cpu", batch_size=2, tokens=4, prompts=None, dataset=None
    )
    trace = script("bench_loopmoe").extract(tmp_path, args)
    assert trace["ids"].shape == (4, 4, 2, 1)
    assert trace["ids"][0, :, 0, 0].tolist() == list(range(4))
    assert not any(layer._forward_pre_hooks for layer in model.model.stack.layers)


def test_edge_weight_override():
    import ctypes as ct

    lib = ct.CDLL(str(build_planner("edge_twobank_planner")))
    ptr = ct.c_void_p
    lib.create_cache_edge.argtypes = [ct.c_int] * 3
    lib.create_cache_edge.restype = ptr
    lib.free_cache_edge.argtypes = [ptr]
    lib.set_weights_edge.argtypes = [ptr, ptr]
    lib.select_routes_edge.argtypes = [ptr, ct.c_int, ct.c_int, ct.c_double, ptr, ptr, ptr, ptr]
    q = np.zeros((2, 128), np.float32)
    q[0, :8] = 1
    q[1, 8:16] = 0.9
    cache = lib.create_cache_edge(16, 3, 2)
    try:
        for weight, expected in ((0.01, 8), (1.0, 16)):
            w = np.full(48, weight, np.float64)
            lib.set_weights_edge(cache, w.ctypes.data)
            out = np.empty((2, 8), np.int32)
            lib.select_routes_edge(cache, 0, 2, 0.25, q.ctypes.data, q.ctypes.data, None, out.ctypes.data)
            assert np.unique(out).size == expected
    finally:
        lib.free_cache_edge(cache)


def test_choice_scores_exclude_shifted_context_and_restore_order():
    from loopswap.vllm.eval_harness import Score, TeacherForcedScorer

    scorer = TeacherForcedScorer.__new__(TeacherForcedScorer)
    scorer.runtime = SimpleNamespace(config=SimpleNamespace(logical_batch=2, policy="Resident"))
    scorer.max_length = 4
    batches = []

    def score(items, *, track_greedy):
        assert track_greedy
        batches.append([(item.prefix, item.target) for item in items])
        return [Score(item.target, greedy_tokens=tuple(x > 3 for x in item.target)) for item in items]

    scorer.score = score
    requests = [(None, [1, 2], [5]), (None, [1], [2]), (None, [1, 2, 3, 4], [6])]
    assert scorer.score_choices(requests) == [(-5, True), (-2, False), (-6, True)]
    assert batches == [[((1,), (2, 5)), ((2, 3), (4, 6))], [((1,), (2,))]]


def test_make_config_unified_lfu_and_single_graph(tmp_path):
    cal = tmp_path / "mocce.json"
    cal.write_text(json.dumps({"mean_logit_range": [5.0] * 24}))

    for cli_args, expected_policy in (
        (["--policy", "OEA-Cache", "--tau", "0.715", "--eviction", "unified_lfu"], "OEA-Cache"),
        (["--policy", "CECAR", "--lam", "0.75", "--eviction", "unified_lfu"], "CECAR-style"),
        (
            ["--policy", "MoCCE", "--lam", "0.25", "--mocce-calibration", str(cal), "--eviction", "unified_lfu"],
            "MoCCE",
        ),
        (["--policy", "LoopSwap-R", "--lam", "0.26", "--eviction", "unified_lfu"], "Facility-Location"),
        (["--policy", "Drop-Miss", "--tau", "0.15", "--eviction", "unified_lfu"], "Drop-Miss"),
    ):
        p = argparse.ArgumentParser()
        policy_args(p)
        args = p.parse_args(["--model", str(tmp_path), *cli_args])
        cfg = make_config(args, "bf16_paged")
        assert cfg.policy == expected_policy
        assert cfg.single_graph is True
        assert cfg.eviction == "unified_lfu"

    for bad_cli in (
        ["--policy", "Per-Layer LRU", "--eviction", "unified_lfu"],
        ["--policy", "Unified-LRU", "--eviction", "unified_lfu"],
        ["--policy", "LoopSwap+Prefetch", "--eviction", "unified_lfu"],
        ["--policy", "OEA-Cache", "--tau", "0.715", "--eviction", "per_layer_lru"],
    ):
        p = argparse.ArgumentParser()
        policy_args(p)
        args = p.parse_args(["--model", str(tmp_path), *bad_cli])
        with pytest.raises(ValueError):
            make_config(args, "bf16_paged")


def test_unified_lfu_host_coordinators(tmp_path):
    from loopswap.vllm.routing_policies import RoutingCoordinator

    cal = tmp_path / "mocce.json"
    cal.write_text(json.dumps({"mean_logit_range": [5.0] * 24}))

    # 1) OEA-Cache + Unified-LFU via markov_planner.cpp
    p = argparse.ArgumentParser()
    policy_args(p)
    args = p.parse_args(["--model", str(tmp_path), "--policy", "OEA-Cache", "--tau", "0.715", "--eviction", "unified_lfu"])
    coord = RoutingCoordinator(make_config(args, "resident_sim"))
    try:
        rng = np.random.default_rng(7)
        packet = np.zeros((4, 264), dtype=np.float32)
        packet[:, 8:136] = rng.random((4, 128)).astype(np.float32)
        packet[:, 136:264] = packet[:, 8:136]
        packet.view(np.int32)[:, :8] = (-packet[:, 8:136]).argsort()[:, :8]
        sel = np.empty((4, 8), np.int32)
        slots = np.empty((4, 8), np.int32)
        actions = np.empty((128, 2), np.int32)
        for j in range(48):
            coord.plan_decode(j, packet, np.arange(4, dtype=np.int32)[None], (0, 0, 0, 136), sel, slots, actions)
        assert coord.groups[0].misses > 0
    finally:
        coord.close()

    # 2) CECAR + MoCCE + Unified-LFU via cache_bridge.cpp / inkling_renewal.h
    for cli_args in (
        ["--policy", "CECAR", "--lam", "0.75", "--eviction", "unified_lfu"],
        ["--policy", "MoCCE", "--lam", "0.25", "--mocce-calibration", str(cal), "--eviction", "unified_lfu"],
    ):
        p = argparse.ArgumentParser()
        policy_args(p)
        args = p.parse_args(["--model", str(tmp_path), *cli_args])
        coord = RoutingCoordinator(make_config(args, "resident_sim"))
        try:
            packet = np.zeros((4, 264), dtype=np.float32)
            packet[:, 8:136] = np.random.default_rng(11).random((4, 128)).astype(np.float32)
            packet[:, 136:264] = packet[:, 8:136]
            packet.view(np.int32)[:, :8] = (-packet[:, 8:136]).argsort()[:, :8]
            sel = np.empty((4, 8), np.int32)
            slots = np.empty((4, 8), np.int32)
            actions = np.empty((128, 2), np.int32)
            for j in range(48):
                coord.plan_decode(j, packet, np.arange(4, dtype=np.int32)[None], (0, 0, 0, 136), sel, slots, actions)
            assert coord.groups[0].misses > 0
        finally:
            coord.close()


def test_downstream_long_context_validation(tmp_path):
    inp = tmp_path / "in.jsonl"
    inp.write_text('{"prompt": "hi"}\n')
    run = subprocess.run(
        [
            sys.executable,
            str(DIRECTORY / "eval_downstream.py"),
            "--model",
            str(tmp_path),
            "--mode",
            "generate",
            "--input",
            str(inp),
            "--max-length",
            "24576",
            "--max-tokens",
            "256",
            "--max-num-batched-tokens",
            "4096",
            "--output",
            str(tmp_path / "out.jsonl"),
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 2 and "--max-num-batched-tokens" in run.stderr
