"""Replay token-major multi-pass traces against independent physical caches."""

import ctypes as ct
from functools import lru_cache

import numpy as np

from .batch_union import route
from .cpp import build_planner

POLICIES = ("Per-Layer LRU", "Unified-LRU", "Unified-LFU", "LoopSwap", "LoopSwap-R")


@lru_cache(maxsize=1)
def library():
    lib = ct.CDLL(str(build_planner("loopmoe_planner")))
    ptr = ct.c_void_p
    lib.loopmoe_new.argtypes = [ct.c_int] * 7
    lib.loopmoe_new.restype = ptr
    lib.loopmoe_replay.argtypes = [ptr, ptr, ptr, ct.c_int]
    lib.loopmoe_replay.restype = ct.c_int
    for fn in (lib.loopmoe_resident, lib.loopmoe_counts, lib.loopmoe_delete):
        fn.argtypes = [ptr, ptr] if fn != lib.loopmoe_delete else [ptr]
        fn.restype = None
    return lib


def replay(ids, scores, layers, passes, slots, policy="LoopSwap", price=0.0):
    """Arrays have axes [tokens, visits, batch, top-k or experts]."""
    ids, scores = np.asarray(ids), np.asarray(scores)
    if (
        ids.ndim != 4
        or scores.ndim != 4
        or ids.shape[:3] != scores.shape[:3]
        or min(ids.shape) < 1
        or ids.shape[1] != layers * passes
        or ids.dtype.kind not in "iu"
        or not np.isfinite(scores).all()
        or np.any(ids < 0)
        or np.any(ids >= scores.shape[-1])
        or np.any(np.diff(np.sort(ids, axis=-1), axis=-1) == 0)
    ):
        raise ValueError("Invalid LoopMoE trace")
    if policy not in POLICIES or not np.isfinite(price) or price < 0 or (price and policy != "LoopSwap-R"):
        raise ValueError("Only LoopSwap-R accepts a positive price")
    n, visits, batch, k = ids.shape
    experts = scores.shape[-1]
    if not (
        1 <= layers <= 16
        and 1 <= passes <= 64 // layers
        and 1 <= slots <= experts <= 128
        and batch <= 16
        and k <= 16
    ):
        raise ValueError("Unsupported model or cache geometry")
    ids = np.ascontiguousarray(ids, np.int32).reshape(-1, batch, k)
    lib = library()
    totals = np.zeros(3, np.int64)
    separate = policy == "Per-Layer LRU"
    pools = layers if separate else 1
    eviction = 2 if policy == "Unified-LFU" else int(policy.endswith("LRU"))
    for offset in range(pools):
        depth = 1 if separate else layers
        ptr = lib.loopmoe_new(depth, passes, experts, k, slots * depth, batch, eviction)
        if not ptr:
            raise ValueError("Planner rejected trace geometry")
        try:
            if price:
                warm = np.empty(experts, np.uint8)
                for native, q in zip(ids, scores.reshape(-1, batch, experts), strict=True):
                    lib.loopmoe_resident(ptr, warm.ctypes.data)
                    selected = np.ascontiguousarray(route(q, warm, k, price), np.int32)
                    if lib.loopmoe_replay(ptr, native.ctypes.data, selected.ctypes.data, 1):
                        raise RuntimeError("Invalid routing decision")
            else:
                events = np.ascontiguousarray(ids[offset::pools])
                if lib.loopmoe_replay(ptr, events.ctypes.data, events.ctypes.data, len(events)):
                    raise RuntimeError("Invalid trace events")
            counts = np.empty(3, np.int64)
            lib.loopmoe_counts(ptr, counts.ctypes.data)
            totals += counts
        finally:
            lib.loopmoe_delete(ptr)
    misses, demands, bypassed = map(int, totals)
    return dict(
        policy=policy,
        slots=slots,
        price=price,
        misses=misses,
        demands=demands,
        bypassed=bypassed,
        misses_per_token=misses / (n * batch),
    )
