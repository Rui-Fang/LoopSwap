"""Renewal planner bindings for live execution and trace replay."""
import ctypes as ct

import numpy as np

from .inkling_lossless import library
from .core.schedule import VISITS

EXPERTS = 128
PAGE_BYTES = 15_925_248
MAX_CAUSAL_BATCH = 5
UNIFIED_POLICIES = ("Renewal", "Global B2", "Unified-LRU", "Unified-LFU", "Unified-single graph-MS",
                    "MoE-Infinity", "MoE-CORE")
EAT_HORIZON, EAT_NEIGHBORS = 8, 8


def bind_renewal(lib):
    ptr, integer, real = ct.c_void_p, ct.c_int, ct.c_double
    lib.renewal_new.argtypes, lib.renewal_new.restype = [integer, integer, ptr, ptr, ptr, integer, ptr, ptr], ptr
    lib.renewal_seed_eat.argtypes, lib.renewal_seed_eat.restype = [ptr, integer, ptr], None
    lib.renewal_set_priority.argtypes, lib.renewal_set_priority.restype = [ptr, ptr], None
    lib.renewal_batch_copies.argtypes, lib.renewal_batch_copies.restype = [ptr, integer], ct.c_int64
    lib.renewal_batch_copies_each.argtypes, lib.renewal_batch_copies_each.restype = [ptr, integer, ptr], None
    lib.renewal_delete.argtypes, lib.renewal_delete.restype = [ptr], None
    lib.renewal_stats.argtypes, lib.renewal_stats.restype = [ptr, ptr], None
    lib.renewal_union_stats.argtypes, lib.renewal_union_stats.restype = [ptr, ptr], None
    lib.renewal_demand.argtypes = [ptr, integer, *([ptr]*8)]
    lib.renewal_demand.restype = integer
    lib.renewal_demand_batch.argtypes = [ptr, integer, integer, ptr, ptr, integer, ptr, integer,
                                       ptr, integer, ptr, integer, ptr, ptr, ptr]
    lib.renewal_demand_batch.restype = integer
    lib.renewal_stage.argtypes, lib.renewal_stage.restype = [ptr, integer, real, real, ptr], integer
    lib.renewal_visible.argtypes, lib.renewal_visible.restype = [ptr, integer, ptr], None
    lib.renewal_facility_location.argtypes = [integer, ptr, ptr, real, ptr]
    lib.renewal_facility_location.restype = None
    lib.renewal_plan_batch.argtypes = [ptr, integer, integer, ptr, integer, real, ptr]
    lib.renewal_plan_batch.restype = integer
    lib.renewal_independent_facility.argtypes = lib.renewal_plan_batch.argtypes
    lib.renewal_independent_facility.restype = integer
    lib.renewal_replay.argtypes = [ptr, integer, ptr, ptr, ptr, ptr, ptr, real, real, ptr]
    lib.renewal_replay.restype = None
    lib.renewal_replay_batch.argtypes = [ptr, integer, integer, ptr, ptr, ptr, ptr, ptr, real, real, ptr]
    lib.renewal_replay_batch.restype = None
    lib.renewal_batch_step.argtypes, lib.renewal_batch_step.restype = [ptr, integer, integer, ptr, integer], None
    lib.renewal_batch_visible.argtypes, lib.renewal_batch_visible.restype = [ptr, integer, integer, ptr], None
    lib.renewal_value.argtypes, lib.renewal_value.restype = [real]*5, real
    return lib


def next_use(ids):
    """For each active page, return its next global visit or the end sentinel."""
    tokens = len(ids)
    ids = ids.reshape(-1, 8)
    end = len(ids)
    future = np.empty((end, 8), np.int32)
    last = np.full((24, 128), end, np.int32)
    for i in range(end-1, -1, -1):
        layer = VISITS[i % 48][0]
        future[i] = last[layer, ids[i]]
        last[layer, ids[i]] = i
    return future.reshape(tokens, 48, 8)


def next_use_batch(ids):
    """Batched union Global B2 oracle for ids of shape (steps, B, 48, 8) -> (steps, 48, B, 8)."""
    if ids.ndim == 3:
        return next_use(ids)
    if ids.ndim != 4 or ids.shape[2:] != (48, 8):
        raise ValueError("Expected ids of shape (steps, B, 48, 8)")
    tokens, batch = ids.shape[:2]
    events = np.ascontiguousarray(ids.transpose(0, 2, 1, 3)).reshape(-1, batch, 8)
    end = len(events)
    future = np.empty((end, batch, 8), np.int32)
    last = np.full((24, 128), end, np.int32)
    for i in range(end-1, -1, -1):
        layer = VISITS[i % 48][0]
        row = events[i]
        future[i] = last[layer, row]
        last[layer, row] = i
    return future.reshape(tokens, 48, batch, 8)


def address(array):
    return None if array is None else array.ctypes.data


class RenewalPool:
    def __init__(self, total, ring, fit, lib=None, *, method=None, correlation=None, batch_size=1,
                 causal=False):
        method = method or ("Global B2" if fit is None else "Renewal")
        self.method = method
        self.batch_size = batch_size
        maximum = MAX_CAUSAL_BATCH if causal and ring == 0 else 4
        if not 1 <= batch_size <= maximum:
            raise ValueError(f"RenewalPool supports batch_size in [1, {maximum}]")
        if (ring not in (0, 4) or total > 3072 or total - ring < 8 * batch_size
                or (batch_size == 1 and total <= ring + 8)
                or (ring and method not in ("Renewal", "MoE-Infinity"))
                or (method == "Renewal") != (fit is not None)
                or (method == "MoE-Infinity") != (correlation is not None)):
            raise ValueError("Invalid unified paging geometry")
        self.fit = () if fit is None else tuple(np.ascontiguousarray(x, np.float64) for x in fit)
        if self.fit and tuple(x.shape for x in self.fit) != ((48, 128), (48, 3, 128), (48, 513)):
            raise ValueError("Invalid renewal calibration geometry")
        self.lib = bind_renewal(library() if lib is None else lib)
        self.correlation = (None, None) if correlation is None else correlation
        if correlation is not None:
            neighbors, weights = correlation
            shape = (48, EAT_HORIZON, 128, EAT_NEIGHBORS)
            if (neighbors.shape != shape or weights.shape != shape or neighbors.dtype != np.uint8
                    or weights.dtype != np.float32 or not neighbors.flags.c_contiguous
                    or not weights.flags.c_contiguous or neighbors.max() >= 128):
                raise ValueError("Invalid MoE-Infinity co-activation geometry")
        self.ptr = self.lib.renewal_new(total, ring, *(tuple(map(address, self.fit)) or (None,)*3),
                                      UNIFIED_POLICIES.index(method), *map(address, self.correlation))

    def seed_eat(self, ids):
        if self.method != "MoE-Infinity" or ids.ndim != 3 or ids.shape[1:] != (48, 8):
            raise ValueError("EAT prefill requires a token-major route calendar")
        routes = np.ascontiguousarray(ids, dtype=np.uint8)
        self.lib.renewal_seed_eat(self.ptr, len(routes), address(routes))

    def set_priority(self, priority):
        self.priority = priority
        self.lib.renewal_set_priority(self.ptr, address(priority))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.lib.renewal_delete(self.ptr)
        self.ptr = None

    def stats(self):
        out = np.empty(4, np.int64)
        self.lib.renewal_stats(self.ptr, address(out))
        return out

    def union_stats(self, steps=None):
        out = np.empty(7, np.int64)
        self.lib.renewal_union_stats(self.ptr, address(out))
        denom = int(steps) if steps is not None else int(out[6])
        denom = max(1, denom)
        return {
            "total_active_union": int(out[0]),
            "active_union_per_visit": float(out[0]) / (48 * denom),
            "core_first_union": float(out[1]) / denom,
            "core_p2_union": float(out[2]) / denom,
            "core_p3_union": float(out[3]) / denom,
            "core_3pass_union": float(out[4]) / denom,
            "full_48_union": float(out[5]) / denom,
            "union_steps": int(out[6]),
        }

    def replay(self, ids, scores=None, turn=None, roll=None, page_ns=291_000, compute_ns=516_250):
        ids = np.ascontiguousarray(ids, dtype=np.uint8)
        scores = None if scores is None else np.ascontiguousarray(scores, dtype=np.float32)
        turn = None if turn is None else np.ascontiguousarray(turn, dtype=np.float32)
        roll = None if roll is None else np.ascontiguousarray(roll, dtype=np.float32)
        next_ids = next_use(ids) if self.method == "Global B2" else None
        out = np.empty(5, np.int64)
        self.lib.renewal_replay(self.ptr, len(ids), *map(address, (ids, scores, turn, roll, next_ids)),
                              page_ns, compute_ns, address(out))
        return out

    def replay_batch(self, ids, scores=None, turn=None, roll=None, page_ns=291_000, compute_ns=516_250):
        """Replay batched routes of shape (steps, B, 48, 8) with optional scores/turn/roll."""
        if ids.ndim != 4 or ids.shape[2:] != (48, 8):
            raise ValueError("Expected ids of shape (steps, B, 48, 8)")
        steps, batch = ids.shape[:2]
        if batch > 4 or self.batch_size < batch:
            raise ValueError("Batch size exceeds configured pool batch_size or max 4")
        ids_step = np.ascontiguousarray(ids.transpose(0, 2, 1, 3), dtype=np.uint8)
        scores_step = None if scores is None else np.ascontiguousarray(scores.transpose(0, 2, 1, 3), dtype=np.float32)
        turn_c = None if turn is None else np.ascontiguousarray(turn, dtype=np.float32)
        roll_c = None if roll is None else np.ascontiguousarray(roll, dtype=np.float32)
        next_ids = next_use_batch(ids) if self.method == "Global B2" else None
        out = np.empty(5, np.int64)
        self.lib.renewal_replay_batch(
            self.ptr, steps, batch,
            *map(address, (ids_step, scores_step, turn_c, roll_c, next_ids)),
            page_ns, compute_ns, address(out))
        return out


def coactivation(ids):
    shape = (48, EAT_HORIZON, 128, EAT_NEIGHBORS)
    neighbors, weights = np.empty(shape, np.uint8), np.empty(shape, np.float32)
    for j in range(48):
        for h in range(1, EAT_HORIZON + 1):
            dst = (j+h) % 48
            src = ids[:, :-1, j] if dst < j else ids[:, :, j]
            target = ids[:, 1:, dst] if dst < j else ids[:, :, dst]
            pairs = src.astype(np.int32)[..., :, None] * 128 + target[..., None, :]
            counts = np.bincount(pairs.ravel(), minlength=128*128).reshape(128, 128)
            exposures = np.bincount(src.ravel(), minlength=128)[:, None]
            order = np.argsort(-counts, axis=-1, kind="stable")[:, :EAT_NEIGHBORS]
            neighbors[j, h-1] = order
            weights[j, h-1] = np.take_along_axis(counts, order, axis=-1)/np.maximum(1, exposures)
    return neighbors, weights
