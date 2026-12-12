from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from loopswap.vllm.markov_bridge import MarkovCoordinator, OEA
from loopswap.vllm.routing_policies import EXPERTS, TOPK, PagingConfig
from test_markov_parity import MASS_OFFSET, make_packet


def reference(policy, packet, warm, threshold):
    scores = packet[:, TOPK:MASS_OFFSET].astype(np.float64)
    native = packet.view(np.int32)[:, :TOPK]
    allowed = set(warm)
    if policy in OEA:
        for ids, weights in zip(native, packet[:, MASS_OFFSET:], strict=True):
            exact_weights = [Fraction(float(weight)) for weight in weights]
            mass = [weight / sum(exact_weights) for weight in exact_weights]
            credited = warm if policy == "OEA-Cache" else set()
            added = sum(weight for expert, weight in zip(ids, mass, strict=True) if expert in credited)
            for expert, weight in zip(ids, mass, strict=True):
                if added >= threshold:
                    break
                if expert not in credited:
                    allowed.add(int(expert))
                    added += weight
    elif policy == "XShare-TopK":
        for expert in range(EXPERTS):
            score = sum(row[expert] for row, ids in zip(scores, native, strict=True) if expert in ids)
            if score > threshold:
                allowed.add(expert)
    elif len(warm) >= TOPK:
        kth = np.sort(scores[:, sorted(warm)], axis=1)[:, -TOPK]
        gain = np.maximum(scores - kth[:, None], 0).sum(axis=0)
        allowed.update(np.flatnonzero(gain > threshold))
    remaining = sorted(set(range(EXPERTS)) - allowed, key=lambda e: (-scores[:, e].sum(), e))
    allowed.update(remaining[:max(0, TOPK-len(allowed))])
    return np.array([sorted(allowed, key=lambda e: (-row[e], e))[:TOPK] for row in scores])


@pytest.mark.parametrize("policy,threshold", [
    ("OEA-Std", 0), ("OEA-Std", .5), ("OEA-Std", 1),
    ("OEA-Cache", 0), ("OEA-Cache", .5), ("OEA-Cache", 1),
    ("XShare-TopK", 0), ("XShare-TopK", .875), ("XShare-WarmMod", 0), ("XShare-WarmMod", .375),
])
def test_host_selector_matches_formula(policy, threshold):
    rng = np.random.default_rng(42)
    config = PagingConfig(policy=policy, lambda_=threshold)
    planner = MarkovCoordinator(config)
    for step in range(64):
        planner.reset_cache()
        if step % 3:
            seed = rng.choice(EXPERTS, size=(1 + step % 4, TOPK), replace=False).astype(np.int32)
            planner.decide(6, 0, seed, lossless=True)
        before = planner.groups[0].snapshot()
        warm = set(np.flatnonzero(before[6] >= 0))
        packet = make_packet(rng, 4)
        # Include a constructed mass tie with exactly 50% from native ranks 0 and 1.
        if step % 8 == 0:
            packet[:, MASS_OFFSET:] = np.array([3, 3, 1, 1, 1, 1, 1, 1])
        expected = reference(policy, packet, warm, threshold)
        output = np.empty((4, TOPK), np.int32)
        slots = np.empty_like(output)
        actions = np.empty((4*TOPK, 2), np.int32)
        members = np.arange(4, dtype=np.int32).reshape(1, 4)
        count, _ = planner.plan_decode(6, packet, members, (0, 0, 0, MASS_OFFSET), output, slots, actions)
        np.testing.assert_array_equal(output, expected)
        cold = set(expected.flatten()) - warm
        assert count == len(cold)
        assert set(actions[:count, 0]) == cold
    planner.close()


def test_retention_fill_uses_heterogeneous_prices(tmp_path):
    import subprocess
    from loopswap.vllm import markov_bridge

    source = Path(markov_bridge.__file__).parents[1] / "core/cpp/markov_planner.cpp"
    fixture = Path(__file__).with_name("test_retention_fill.cpp")
    binary = tmp_path / "test_retention_fill"
    subprocess.run(["c++", "-O2", "-std=c++17", "-ffp-contract=off", "-I", str(source.parent),
                    str(fixture), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
