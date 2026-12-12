"""Shared ctypes wrapper for libbatch_union.so supporting both single-bank (bf16/resident_sim) and two-bank (humming_paged NVFP4/MXFP8)."""
from __future__ import annotations

import ctypes as ct
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..core.schedule import SCHEDULE, bank_capacities

LAYERS, EXPERTS, TOPK, VISITS = 24, 128, 8, len(SCHEDULE)


def load_batch_union_lib(so_path: Path | None = None) -> ct.CDLL:
    if so_path is None:
        from ..core.cpp import build_planner
        so_path = build_planner()
    lib = ct.CDLL(str(so_path))
    p = ct.c_void_p
    lib.batch_union_new.argtypes = (
        ct.c_int, ct.c_int, ct.c_int, p,
        ct.c_double, ct.c_double, ct.c_int, ct.c_int, ct.c_double, ct.c_int,
    )
    lib.batch_union_new.restype = p
    lib.batch_union_delete.argtypes = (p,)
    lib.batch_union_reset_all.argtypes = (p,)
    lib.batch_union_reset_group.argtypes = (p, ct.c_int)
    lib.batch_union_set_modes.argtypes = (p, ct.c_int, ct.c_int)
    lib.batch_union_group_misses.argtypes = (p, ct.c_int)
    lib.batch_union_group_misses.restype = ct.c_int64
    lib.batch_union_group_slots.argtypes = (p, ct.c_int, p)
    lib.batch_union_stats.argtypes = (p, p, p)
    lib.batch_union_stats_ex.argtypes = (p, p, p, p)
    lib.batch_union_prefetch_stage.argtypes = (p, ct.c_int, ct.c_int, ct.c_int, ct.c_double, ct.c_int, p)
    lib.batch_union_prefetch_stage.restype = ct.c_int
    lib.batch_union_prefill_group.argtypes = (p, ct.c_int, ct.c_int, ct.c_int, p, p, p)
    lib.batch_union_prefill_group.restype = ct.c_int
    lib.batch_union_plan_decode.argtypes = (p, ct.c_int, ct.c_int, ct.c_int, ct.c_int, p, p, p, p, p, p)
    lib.batch_union_plan_decode.restype = ct.c_int
    if hasattr(lib, "batch_union_stats_b16"):
        lib.batch_union_stats_b16.argtypes = (p, p, p, p, p)
        lib.batch_union_stats_b16.restype = None
    for name in ("delete", "reset_all", "reset_group", "set_modes", "group_slots", "stats", "stats_ex"):
        getattr(lib, f"batch_union_{name}").restype = None
    return lib


class _LibPrefetchShim:
    def __init__(self, raw_lib):
        self._raw = raw_lib

    def paged_prefetch_stage(self, ptr, visit, target, theta, budget, actions_ptr):
        return self._raw.batch_union_prefetch_stage(ptr, 0, int(visit), int(target), float(theta), int(budget), actions_ptr)

    def __getattr__(self, name):
        return getattr(self._raw, name)


class BatchUnionCoordinator:
    def __init__(
        self,
        lib,
        config,
        *,
        step_weights,
        lam: float = 0.0,
        beta_gate: float = 0.0,
        use_exchange: bool = True,
        norm_z: bool = False,
        z_bar: float = 1.0,
        track_cert: bool = False,
        eviction_mode: int = 0,
        selector_mode: int = 0,
        page_bytes=None,
    ):
        self._raw_lib = lib
        self.lib = _LibPrefetchShim(lib)
        self.config = config
        self.num_groups = config.num_groups
        if not (self.num_groups > 0 and 1 <= config.logical_batch <= 16
                and 1 <= config.c <= EXPERTS and np.isfinite(lam) and lam >= 0):
            raise ValueError("Invalid planner geometry or price")
        self.selector_mode = selector_mode
        self.two_bank = (getattr(config, "mode", "") == "humming_paged")
        self.w_arr = np.ascontiguousarray(step_weights, dtype=np.float64)

        if self.w_arr.shape != (VISITS,) or not np.all(np.isfinite(self.w_arr) & (self.w_arr > 0)):
            raise ValueError("Expected 48 finite positive visit weights")
        caps = bank_capacities(int(config.c), self.two_bank)
        self.ptrs = []
        for cap in caps:
            ptr = lib.batch_union_new(
                int(self.num_groups), int(cap), int(config.logical_batch),
                self.w_arr.ctypes.data, float(lam), float(beta_gate),
                1 if use_exchange else 0, 1 if norm_z else 0, float(z_bar), 1 if track_cert else 0,
            )
            if not ptr:
                self.close()
                raise RuntimeError("Planner rejected cache geometry")
            if eviction_mode != 0 or selector_mode != 0:
                lib.batch_union_set_modes(ptr, int(eviction_mode), int(selector_mode))
            self.ptrs.append(ptr)
        self.ptr = self.ptrs[0]
        self.changed_buf = np.zeros(1, dtype=np.int32)
        self.groups = [self._GroupProxy(self, g) for g in range(self.num_groups)]
        self.fit = None
        self.chi = np.ones(VISITS, dtype=np.float64)
        self.effective_chi = np.ones(VISITS, dtype=np.float64)
        self.mocce = np.zeros(LAYERS, dtype=np.float64)
        self.prefetch_plan = None
        if page_bytes is not None:
            self.page_bytes = page_bytes

    def _bank_idx(self, layer: int) -> int:
        return (0 if layer < 20 else 1) if self.two_bank else 0

    class _GroupProxy:
        def __init__(self, parent, idx):
            self._p, self._i = parent, idx
            self.pools = [SimpleNamespace(ptr=p) for p in parent.ptrs]

        def _bank(self, layer):
            return self._p._bank_idx(layer)

        @property
        def misses(self):
            return sum(int(self._p._raw_lib.batch_union_group_misses(p, self._i)) for p in self._p.ptrs)

        def snapshot(self):
            out = np.full((LAYERS, EXPERTS), -1, dtype=np.int32)
            self._p._raw_lib.batch_union_group_slots(self._p.ptrs[0], self._i, out.ctypes.data)
            if self._p.two_bank:
                out1 = np.full((LAYERS, EXPERTS), -1, dtype=np.int32)
                self._p._raw_lib.batch_union_group_slots(self._p.ptrs[1], self._i, out1.ctypes.data)
                out[20:, :] = out1[20:, :]
            return out

    def stats_ex(self):
        """Merge bank histograms, accounting for the distinct selector ABI."""
        i64 = np.zeros(12, dtype=np.int64)
        f64 = np.zeros(5, dtype=np.float64)
        hist = np.zeros(EXPERTS + 1, dtype=np.int64)
        for ptr in self.ptrs:
            counts, gaps, bins = np.zeros_like(i64), np.zeros_like(f64), np.zeros_like(hist)
            args = (ptr, counts.ctypes.data, gaps.ctypes.data, bins.ctypes.data)
            if hasattr(self._raw_lib, "batch_union_stats_b16"):
                self._raw_lib.batch_union_stats_b16(*args, None)
                totals = np.zeros_like(counts)
                self._raw_lib.batch_union_stats(ptr, totals.ctypes.data, np.zeros_like(gaps).ctypes.data_as(ct.c_void_p))
                counts[9] = totals[5]
            else:
                self._raw_lib.batch_union_stats_ex(*args)
            i64[:8] += counts[:8]
            i64[8] = max(i64[8], counts[8])
            i64[9] += counts[9]
            f64[:2] += gaps[:2]
            f64[2:] = np.maximum(f64[2:], gaps[2:])
            hist += bins
        ct_n = max(1, int(i64[0]))
        wt_n = max(1, int(i64[3]))
        # Compute p95 cold admissions from histogram
        tot_h = int(hist.sum())
        p95_cold = 0
        if tot_h > 0:
            cum = 0
            thresh = int(np.ceil(0.95 * tot_h))
            for k in range(len(hist)):
                cum += int(hist[k])
                if cum >= thresh:
                    p95_cold = k
                    break
        return {
            "cert_total": int(i64[0]),
            "cert_closed_orig": int(i64[1]),
            "cert_closed_1step": int(i64[2]),
            "cert_closed_orig_pct": 100.0 * int(i64[1]) / ct_n,
            "cert_closed_1step_pct": 100.0 * int(i64[2]) / ct_n,
            "cert_warm_total": int(i64[3]),
            "cert_warm_closed_orig_pct": 100.0 * int(i64[4]) / wt_n,
            "cert_warm_closed_1step_pct": 100.0 * int(i64[5]) / wt_n,
            "cert_excl_slack_pos": int(i64[6]),
            "cert_mean_gap_orig": float(f64[0]) / ct_n,
            "cert_mean_gap_1step": float(f64[1]) / ct_n,
            "cert_max_gap_orig": float(f64[2]),
            "cert_max_gap_1step": float(f64[3]),
            "cold_admit_mean": float(i64[7]) / ct_n,
            "cold_admit_p95": int(p95_cold),
            "cold_admit_max": int(i64[8]),
            "prefetch_issued": int(i64[9]),
        }

    def stats(self):
        result = self.stats_ex()
        counts = np.zeros(4, dtype=np.int64)
        for ptr in self.ptrs:
            ints = np.zeros(10, dtype=np.int64)
            floats = np.zeros(5, dtype=np.float64)
            self._raw_lib.batch_union_stats(ptr, ints.ctypes.data, floats.ctypes.data)
            start = 6 if hasattr(self._raw_lib, "batch_union_stats_b16") else 3
            counts += ints[start:start + 4]
        result["outer_miss_per_visit"] = float(counts[0]) / max(1, int(counts[2]))
        result["core_miss_per_visit"] = float(counts[1]) / max(1, int(counts[3]))
        return result

    def close(self):
        if getattr(self, "ptrs", None):
            for p in self.ptrs:
                if p:
                    self._raw_lib.batch_union_delete(p)
            self.ptrs = []
            self.ptr = None

    def __del__(self):
        self.close()

    def reset_cache(self):
        for p in self.ptrs:
            self._raw_lib.batch_union_reset_all(p)

    def reset_group(self, group: int):
        if not 0 <= group < self.num_groups:
            raise IndexError(group)
        for p in self.ptrs:
            self._raw_lib.batch_union_reset_group(p, int(group))

    def decide(
        self, visit, group, native, logits=None, scores=None, *,
        lossless=False, turn=None, roll=None, delayed=None, bias=None,
    ):
        nat = np.ascontiguousarray(native, dtype=np.int32)
        if (nat < 0).any() or (nat >= EXPERTS).any():
            raise ValueError("Invalid native experts")
        if nat.ndim != 2 or nat.shape[1] != TOPK or not 1 <= len(nat) <= 16 or not 0 <= visit < VISITS or not 0 <= group < self.num_groups:
            raise ValueError("Invalid prefill geometry")
        B = nat.shape[0]
        actions = np.empty((EXPERTS, 2), dtype=np.int32)
        slots = np.empty((B, TOPK), dtype=np.int32)
        p = self.ptrs[self._bank_idx(SCHEDULE[int(visit)])]
        cnt = self._raw_lib.batch_union_prefill_group(
            p, int(group), int(visit), int(B),
            nat.ctypes.data, actions.ctypes.data, slots.ctypes.data,
        )
        if cnt < 0 or cnt > len(actions):
            raise RuntimeError(f"OOC_SINGLE_WAVE prefill rc={cnt} visit={visit}")
        return nat, (SimpleNamespace(actions=actions[:cnt], slots=slots),)

    def plan_decode(self, visit, packet, members, offsets, selected, slots, actions, *, bias=None):
        logits_off = int(offsets[3])
        pkt = np.ascontiguousarray(packet, dtype=np.float32)
        mem = np.ascontiguousarray(members, dtype=np.int32)
        if (not 0 <= visit < VISITS or pkt.ndim != 2 or pkt.shape[1] < TOPK + EXPERTS
                or mem.ndim != 2 or mem.shape[0] != self.num_groups
                or mem.shape[1] != max(4, self.config.logical_batch)
                or np.any(mem >= len(pkt))):
            raise ValueError("Invalid decode packet or group geometry")
        if logits_off:
            width = TOPK if self.selector_mode in (3, 4, 5, 6) else EXPERTS
            if logits_off < TOPK + EXPERTS or logits_off + width > pkt.shape[1]:
                raise ValueError("Invalid selector packet offset")
        for buf, size in ((selected, len(pkt) * TOPK), (slots, len(pkt) * TOPK),
                          (actions, 2 * min(len(pkt) * TOPK, EXPERTS))):
            if (buf.dtype != np.int32 or not buf.flags.c_contiguous
                    or not buf.flags.writeable or buf.size < size):
                raise ValueError("Invalid planner output buffer")
        p = self.ptrs[self._bank_idx(SCHEDULE[int(visit)])]
        cnt = self._raw_lib.batch_union_plan_decode(
            p, int(visit), pkt.shape[0], pkt.shape[1], logits_off,
            pkt.ctypes.data, mem.ctypes.data,
            selected.ctypes.data, slots.ctypes.data, actions.ctypes.data, self.changed_buf.ctypes.data,
        )
        if cnt < 0 or cnt > len(actions):
            raise RuntimeError(f"OOC_SINGLE_WAVE decode rc={cnt} visit={visit}")
        return int(cnt), bool(self.changed_buf[0])
