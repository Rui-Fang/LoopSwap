"""Ordered route, cache-slot, and miss parity for the shared Markov pool."""
from collections import Counter

import numpy as np
import torch

from loopswap.vllm.markov_bridge import MarkovCoordinator, MarkovSimulator
from loopswap.vllm.routing_policies import EXPERTS, TOPK, PagingConfig

MASS_OFFSET = TOPK + EXPERTS
CASES = {
    "OEA-Std": (0.0, 0.6875, 1.0),
    "OEA-Cache": (0.0, 0.6875, 1.0),
    "XShare-TopK": (0.0, 0.875, 8.0),
    "XShare-WarmMod": (0.0, 0.375, 8.0),
}


def make_packet(rng, rows):
    scores = rng.integers(-32, 33, (rows, EXPERTS)).astype(np.float32) / 32
    native = np.argsort(-scores, axis=1, kind="stable")[:, :TOPK].astype(np.int32)
    masses = rng.integers(1, 16, native.shape).astype(np.float32) / 16
    packet = np.empty((rows, MASS_OFFSET + TOPK), dtype=np.float32)
    packet.view(np.int32)[:, :TOPK] = native
    packet[:, TOPK:MASS_OFFSET] = scores
    packet[:, MASS_OFFSET:] = masses
    return packet


@torch.inference_mode()
def verify_parity():
    if not torch.cuda.is_available():
        raise RuntimeError("Markov parity requires CUDA")
    reports = []
    for policy, thresholds in CASES.items():
        for threshold in thresholds:
            rng = np.random.default_rng(42)
            config = PagingConfig(policy=policy, lambda_=threshold, physical_batch=32)
            host, device = MarkovCoordinator(config), MarkovSimulator(config, "cuda")
            rows, visits = config.physical_batch, 48
            packets = torch.empty((visits, rows, MASS_OFFSET + TOPK), device="cuda")
            selected = torch.empty((visits, rows, TOPK), dtype=torch.int32, device="cuda")
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for visit in range(visits):
                    device.visit(visit, packets[visit], selected[visit], (0, 0, 0, MASS_OFFSET))

            report = Counter(route_ids=0, route_mismatches=0, slot_mismatches=0,
                             miss_mismatches=0, prefill_mismatches=0)
            prefill_misses = np.zeros(config.num_groups, dtype=np.int64)
            for token in range(24):
                prefill = set(range(config.num_groups)) if token == 0 else {1, 6} if token == 12 else set()
                for group in prefill:
                    host.reset_group(group)
                    device.reset_group(group)
                metadata = np.full((config.num_groups, 16), -1, np.int32)
                order = rng.permutation(rows).reshape(config.num_groups, 4)
                for group, group_rows in enumerate(order):
                    if group in prefill:
                        metadata[group, 4:8] = group_rows
                    else:
                        batch = 4 if token % 4 else group % 4 + 1
                        metadata[group, :batch] = group_rows[:batch]
                members = np.ascontiguousarray(metadata[:, :4])
                batch_packets = np.stack([make_packet(rng, rows) for _ in range(visits)])
                expected = batch_packets.view(np.int32)[:, :, :TOPK].copy()
                device.set_metadata(metadata)
                packets.copy_(torch.from_numpy(batch_packets))
                selected.copy_(torch.from_numpy(expected))
                graph.replay()

                for visit, packet in enumerate(batch_packets):
                    for group in prefill:
                        host.decide(visit, group, expected[visit, order[group]], lossless=True)
                    cpu = np.empty((rows, TOPK), np.int32)
                    slots = np.empty_like(cpu)
                    actions = np.empty((4*TOPK, 2), np.int32)
                    host.plan_decode(visit, packet, members, (0, 0, 0, MASS_OFFSET), cpu, slots, actions)
                    active = members[members >= 0]
                    expected[visit, active] = cpu[active]

                observed = selected.cpu().numpy()
                differences = expected != observed
                report["route_ids"] += int(expected.size)
                report["route_mismatches"] += int(differences.sum())
                locations, counters = device.inspect()
                for group, state in enumerate(host.groups):
                    report["slot_mismatches"] += int(np.count_nonzero(locations[group] != state.snapshot()))
                    report["miss_mismatches"] += int(counters[group, 0] != state.misses)
                    if group in prefill:
                        prefill_misses[group] = state.misses
                    report["prefill_mismatches"] += int(counters[group, 1] != prefill_misses[group])
                if any(report[key] for key in report if key.endswith("_mismatches")):
                    raise RuntimeError(f"PARITY FAILED {policy} {threshold:g}, token {token}: {dict(report)}")
            reports.append({"policy": policy, "threshold": threshold, **report})
            print(f"PARITY PASS {policy} {threshold:g}: {dict(report)}", flush=True)
            host.close()
    return reports
