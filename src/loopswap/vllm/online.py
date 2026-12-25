"""Online paging for teacher forcing, intervention probes and host prefetch."""

import ctypes as ct
from dataclasses import replace

import numpy as np

from ..core import certificate, route
from ..core.schedule import SCHEDULE
from .planner_bridge import EXPERTS, TOPK, BatchUnionCoordinator, load_batch_union_lib


def swap_weakest(native, unbiased, count):
    """Replace the weakest native experts with the strongest non-native experts."""
    if not 1 <= count <= native.shape[1]:
        raise ValueError("Invalid swap count")
    scores = np.take_along_axis(unbiased, native, axis=1)
    order = np.argsort(scores, axis=1, kind="stable")
    keep = np.take_along_axis(native, order[:, count:], axis=1)
    candidates = unbiased.copy()
    np.put_along_axis(candidates, native, -np.inf, axis=1)
    fill = np.argsort(-candidates, axis=1, kind="stable")[:, :count]
    return np.concatenate((keep, fill), axis=1)


class OnlineCoordinator(BatchUnionCoordinator):
    def __init__(self, config):
        lib = load_batch_union_lib()
        super().__init__(
            lib,
            config,
            step_weights=config.online_weights,
            lam=config.lambda_,
            use_exchange=False,
            eviction_mode={"unified_lru": 1, "unified_lfu": 3}.get(config.eviction, 0),
            selector_mode=int(config.separable_chi),
        )
        lib.batch_union_set_solver_modes.argtypes = [ct.c_void_p] + [ct.c_int] * 5
        lib.batch_union_set_solver_modes.restype = None
        for ptr in self.ptrs:
            lib.batch_union_set_solver_modes(ptr, 1, 0, 0, -1, 0)
        self.dual_audit = []
        self.intervention = None
        self.swaps = 0
        if config.layer_lru:
            self.reset_cache()

    def reset_cache(self):
        super().reset_cache()
        self.dual_audit.clear()
        self.swaps = 0
        if self.config.layer_lru:
            from .routing_policies import CacheGroup, paging_library

            if getattr(self, "layer_groups", None):
                for group in self.layer_groups:
                    group.close()
            cfg = replace(
                self.config,
                policy="B0a",
                online_weights=None,
                layer_lru=False,
                audit_dual=False,
                lambda_=0.0,
                separable_chi=False,
                unbiased_score=False,
            )
            self.layer_groups = [CacheGroup(cfg, None, paging_library()) for _ in range(self.num_groups)]
            self.groups = self.layer_groups

    def reset_group(self, group):
        super().reset_group(group)
        if self.config.layer_lru:
            from .routing_policies import CacheGroup, paging_library

            cache = self.groups[group]
            cache.close()
            self.groups[group] = CacheGroup(cache.config, None, paging_library())

    def close(self):
        for group in getattr(self, "layer_groups", ()):
            group.close()
        self.layer_groups = []
        super().close()

    def decide(self, visit, group, native, *args, **kwargs):
        if self.config.layer_lru:
            return native, self.groups[group].demand(visit, native, None)
        return super().decide(visit, group, native, *args, **kwargs)

    def plan_decode(self, visit, packet, members, offsets, selected, slots, actions, *, bias=None):
        cfg = self.config
        layer = SCHEDULE[visit]
        warm = None
        if cfg.audit_dual or cfg.layer_lru:
            warm = [g.snapshot()[layer] >= 0 for g in self.groups]
        perturb = self.intervention and visit == self.intervention[0]
        if cfg.unbiased_score or perturb:
            off = offsets[3]
            if not off or off + EXPERTS > packet.shape[1]:
                raise ValueError("Raw router logits are required")
            z = packet[:, off : off + EXPERTS].astype(np.float64)
            unbiased = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
            if cfg.unbiased_score:
                packet = packet.copy()
                packet[:, TOPK : TOPK + EXPERTS] = unbiased
        if not cfg.layer_lru:
            count, changed = super().plan_decode(
                visit, packet, members, offsets, selected, slots, actions, bias=bias
            )
        else:
            selected.fill(-1)
            count, changed = 0, False
        if warm is None and not perturb:
            return count, changed
        for i, indices in enumerate(members):
            rows = indices[indices >= 0]
            if not len(rows):
                continue
            q = packet[rows, TOPK : TOPK + EXPERTS].astype(float) * self.w_arr[visit]
            native = packet.view(np.int32)[rows, :TOPK]
            if cfg.layer_lru:
                if cfg.separable_chi and cfg.lambda_:
                    ids = np.argsort(-(q - cfg.lambda_ * ~warm[i]), kind="stable")[:, :TOPK]
                else:
                    ids = route(q, warm[i], TOPK, cfg.lambda_, native=native)
                selected[rows] = ids
                changed |= not np.array_equal(ids, native)
                waves = self.groups[i].demand(visit, selected[rows], None)
                count += sum(len(w.actions) for w in waves)
            if perturb:
                selected[rows] = swap_weakest(native, unbiased[rows], self.intervention[1])
                self.swaps += len(rows)
                changed = True
            if cfg.audit_dual:
                self.dual_audit.append(certificate(q, warm[i], selected[rows], cfg.lambda_, one_step=True))
        return count, changed
