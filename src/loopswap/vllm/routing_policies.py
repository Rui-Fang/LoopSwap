"""Training-free decisions and independent physical-expert cache calendars."""

from dataclasses import dataclass
from functools import lru_cache
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Literal

import numpy as np

from ..inkling_lossless import bind_planner
from ..core.schedule import VISITS, bank_capacities
from ..inkling_renewal import RenewalPool, address, bind_renewal
from .markov_bridge import OEA, SELECTORS

Policy = Literal[
    "Resident", "B0a", "Unified-LRU", "Renewal", "Facility-Location",
    "Facility-Location-NoChi", "Facility-Location-TwoSided", "MoCCE", "AdapMoE",
    "CECAR-style", "Uniform Cache-Bias", "Drop-Miss",
    "Unified-LFU", "MoE-Infinity", "Pre-gated MoE", "Belady Oracle",
    "SwapMoE", "MoE-CORE", "OEA-Std", "OEA-Cache", "XShare-TopK", "XShare-WarmMod",
]
Mode = Literal["resident_sim", "humming_paged", "bf16_paged"]
ChiMode = Literal["one_sided", "ones", "two_sided"]
EXPERTS, TOPK, LAYERS = 128, 8, 24
PACKET_STRIDE = TOPK + 16 * EXPERTS
FACILITY = ("Facility-Location", "Facility-Location-NoChi", "Facility-Location-TwoSided")
SKIPPING = ("AdapMoE", "Drop-Miss")
LOSSLESS = ("Resident", "B0a", "Unified-LRU", "Renewal")
EXTRA_LOSSLESS = ("Unified-LFU", "MoE-Infinity", "Pre-gated MoE", "Belady Oracle")
EXTRA_POLICIES = (*EXTRA_LOSSLESS, "SwapMoE", "MoE-CORE")
POLICIES = (*LOSSLESS, *FACILITY, *SKIPPING, "MoCCE", "CECAR-style", "Uniform Cache-Bias", *EXTRA_POLICIES, *SELECTORS)
SINGLE_GRAPH_POLICIES = (
    "Resident",
    "B0a",
    "Unified-LRU",
    "Unified-LFU",
    "Facility-Location",
    "Facility-Location-NoChi",
    "Facility-Location-TwoSided",
    "MoCCE",
    "CECAR-style",
    "Drop-Miss",
    "AdapMoE",
    "MoE-CORE",
    "OEA-Std",
    "OEA-Cache",
    "XShare-TopK",
)


@dataclass(frozen=True, slots=True)
class PagingConfig:
    policy: Policy = "Renewal"
    mode: Mode = "resident_sim"
    c: int = 16
    logical_batch: int = 4
    physical_batch: int | None = None
    lambda_: float = 0.0
    tau: float = 0.0
    eviction: Literal["auto", "unified_lru", "unified_lfu", "renewal", "schedule_lru", "loopswap_ema"] = "auto"
    separable_chi: bool = False
    chi_floor: float = 1.
    chi_mode: ChiMode = "one_sided"
    renewal_path: Path = Path("renewal.npz")
    sensitivity_path: Path = Path("sensitivity.json")
    mocce_path: Path | None = None
    checkpoint: Path | None = None
    telemetry: bool = True
    cuda_markov: bool = False
    single_graph: bool = False
    single_graph_vrel_mode: int = 0
    single_graph_weights: tuple[float, ...] | None = None
    strict_group_invariance: bool = False
    coactivation_path: Path | None = None
    audit_dual: bool = False
    online_weights: tuple[float, ...] | None = None
    unbiased_score: bool = False
    layer_lru: bool = False
    probe_logits: bool = False
    prefetch_slack_gate: bool = True
    prefetch_pmax: int = 0
    prefetch_theta: float = .75
    prefetch_lookahead: int = 1
    refresh_interval: int = 16
    prefetch_slack_ms: float = .5
    page_bandwidth_gbps: float = 54.

    def __post_init__(self):
        if self.online_weights is not None and (self.policy not in FACILITY or self.single_graph):
            raise ValueError("Online host weights require a host batch-union policy")
        if self.layer_lru or self.unbiased_score or self.probe_logits:
            if self.mode != "resident_sim" or self.online_weights is None:
                raise ValueError("Routing interventions require online resident simulation")
        if self.audit_dual and self.policy not in FACILITY:
            raise ValueError("Dual audit requires Facility-Location")
        if self.eviction not in ("auto", "unified_lru", "unified_lfu", "renewal", "schedule_lru", "loopswap_ema"):
            raise ValueError("Unknown eviction override")
        if self.eviction != "auto" and self.policy in (*EXTRA_POLICIES, "Resident", "B0a"):
            raise ValueError("Eviction override requires a shared standard pool")
        if not math.isfinite(self.chi_floor) or self.chi_floor <= 0:
            raise ValueError("Sensitivity floor must be finite and positive")
        if self.prefetch_pmax not in (0, 2, 4, 8) or not 0 <= self.prefetch_theta <= 1 or self.prefetch_lookahead not in (1, 2):
            raise ValueError("Invalid prefetch configuration")
        if self.prefetch_pmax and (self.policy not in ("Renewal", "Facility-Location") or self.mode == "resident_sim" or self.eviction not in ("auto", "renewal", "loopswap_ema")):
            raise ValueError("Prefetch requires physical renewal eviction")
        if self.policy not in POLICIES or self.mode not in ("resident_sim", "humming_paged", "bf16_paged"):
            raise ValueError("Unknown routing policy or execution mode")
        if self.chi_mode not in ("one_sided", "ones", "two_sided"):
            raise ValueError("Unknown sensitivity mode")
        if not 4 <= self.c <= EXPERTS or not 1 <= self.logical_batch <= 16:
            raise ValueError("Expected 4 <= c <= 128 and 1 <= logical_batch <= 16")
        physical = self.logical_batch if self.physical_batch is None else self.physical_batch
        if physical < self.logical_batch or physical % self.logical_batch:
            raise ValueError("physical_batch must be a positive multiple of logical_batch")
        object.__setattr__(self, "physical_batch", physical)
        if self.mode != "resident_sim" and self.num_groups != 1:
            raise ValueError("Packed logical pools require resident_sim")
        if any(not math.isfinite(x) or x < 0 for x in (self.lambda_, self.tau)):
            raise ValueError("Routing prices and thresholds must be finite and nonnegative")
        if self.refresh_interval < 1 or self.prefetch_slack_ms < 0 or self.page_bandwidth_gbps <= 0:
            raise ValueError("Invalid refresh interval or prefetch timing")
        if self.policy in SELECTORS and (
            self.eviction not in ("auto", "unified_lru", "unified_lfu")
            or (self.mode == "resident_sim" and 24 * self.c > 512)
        ):
            raise ValueError(
                "These selectors require Markov, unified_lru, or unified_lfu eviction; "
                "resident simulation is limited to 512 slots"
            )
        if self.policy in OEA and self.lambda_ > 1:
            raise ValueError("OEA mass threshold must be in [0, 1]")
        if self.single_graph and self.cuda_markov:
            raise ValueError("single_graph and cuda_markov are mutually exclusive")
        if self.cuda_markov and (self.policy not in SELECTORS or self.mode != "resident_sim" or self.eviction != "auto"):
            raise ValueError("CUDA Markov mode requires OEA or XShare with auto eviction")
        if self.single_graph_vrel_mode not in (0, 1, 2):
            raise ValueError("single_graph_vrel_mode must be 0, 1, or 2")
        if self.single_graph_vrel_mode != 0 and not self.single_graph:
            raise ValueError("single_graph_vrel_mode requires single_graph=True")
        if self.single_graph_weights is not None:
            if not self.single_graph:
                raise ValueError("single_graph_weights requires single_graph=True")
            w_arr = np.asarray(self.single_graph_weights, dtype=np.float64)
            if w_arr.shape != (len(VISITS),) or not np.isfinite(w_arr).all() or np.any(w_arr <= 0):
                raise ValueError(f"single_graph_weights must have {len(VISITS)} finite positive floats")
        if self.single_graph:
            if self.mode == "resident_sim":
                raise ValueError("single_graph requires a physical paged mode (humming_paged or bf16_paged)")
            if self.policy not in SINGLE_GRAPH_POLICIES:
                raise ValueError(
                    f"Policy {self.policy!r} is not supported in single_graph mode; supported: {SINGLE_GRAPH_POLICIES}"
                )
            if self.policy != "Resident":
                if self.eviction not in ("auto", "unified_lru", "unified_lfu", "loopswap_ema"):
                    raise ValueError(
                        f"Eviction {self.eviction!r} is not supported in single_graph mode "
                        "(supported: 'auto', 'unified_lru', 'unified_lfu', 'loopswap_ema')"
                    )
                if self.prefetch_pmax != 0:
                    raise ValueError("Prefetch is not supported in single_graph mode")
                if self.audit_dual:
                    raise ValueError("Dual audit is not supported in single_graph mode")
                if self.separable_chi:
                    raise ValueError("separable_chi is not supported in single_graph mode")
                if any(cap < TOPK or cap > 1024 for cap in self.slot_counts):
                    raise ValueError(
                        f"single_graph bank slot counts {self.slot_counts} must lie in [{TOPK}, 1024]"
                    )
                if self.policy == "B0a" and self.c < TOPK:
                    raise ValueError(f"single_graph B0a (Per-Layer LRU) requires c >= {TOPK}, got {self.c}")
                if self.policy == "MoCCE" and self.lambda_ > 0 and self.mocce_path is None:
                    raise ValueError("single_graph MoCCE with lambda_ > 0 requires mocce_path calibration")
        if self.policy == "MoE-CORE" and self.tau >= 1:
            raise ValueError("MoE-CORE AES alpha must be in [0, 1)")

    @property
    def num_groups(self):
        return self.physical_batch // self.logical_batch

    def slice_logical_groups(self, batch_invariant: bool) -> bool:
        return self.strict_group_invariance and self.num_groups > 1 and not batch_invariant

    @property
    def uses_renewal(self):
        if (
            self.online_weights is not None
            or self.single_graph
            or self.policy in SELECTORS
            or self.eviction in ("schedule_lru", "loopswap_ema", "unified_lru", "unified_lfu")
        ):
            return False
        if self.eviction == "renewal":
            return True
        if self.policy in EXTRA_POLICIES:
            return self.policy == "Pre-gated MoE"
        return self.policy not in ("Resident", "B0a", "Unified-LRU")

    @property
    def eviction_id(self):
        return {
            "auto": 0,
            "unified_lru": 1,
            "renewal": 2,
            "schedule_lru": 3,
            "loopswap_ema": 4,
            "unified_lfu": 5,
        }[self.eviction]

    @property
    def strength(self):
        return self.tau if self.policy in (*SKIPPING, "MoE-CORE") else self.lambda_

    @property
    def sensitivity_mode(self):
        return {"Facility-Location-NoChi": "ones",
                "Facility-Location-TwoSided": "two_sided"}.get(self.policy, self.chi_mode)

    @property
    def slot_counts(self):
        return bank_capacities(self.c, self.mode == "humming_paged")


@lru_cache(maxsize=1)
def paging_library():
    source = Path(__file__).with_name("cache_bridge.cpp")
    parent = source.parent.parent
    flags = ("-O3", "-march=native", "-ffp-contract=off", "-std=c++17", "-shared", "-fPIC")
    key = hashlib.sha256(repr((flags, os.uname().nodename)).encode() + b"".join(p.read_bytes() for p in (
        source, parent / "core/cpp/inkling_cache.cpp", parent / "core/cpp/inkling_renewal.h",
    ))).hexdigest()[:16]
    directory = Path(os.environ.get("LOOPSWAP_BUILD_CACHE", tempfile.gettempdir())) / f"loopswap-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    target = directory / f"vllm-paged-{key}.so"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            output = Path(temp) / target.name
            subprocess.run(["c++", *flags, str(source), "-o", str(output)], check=True)
            output.replace(target)
    lib = bind_renewal(bind_planner(ct.CDLL(str(target))))
    lib.paged_set_eviction.argtypes = [ct.c_void_p, ct.c_int, ct.c_int]
    lib.paged_set_eviction.restype = None
    lib.paged_prefetch_stage.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_double, ct.c_int, ct.c_void_p]
    lib.paged_prefetch_stage.restype = ct.c_int
    lib.paged_renewal_values.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
    lib.paged_renewal_values.restype = None
    lib.paged_renewal_slots.argtypes = [ct.c_void_p, ct.c_void_p]
    lib.paged_renewal_slots.restype = None
    lib.paged_lru_slots.argtypes = [ct.c_void_p, ct.c_void_p]
    lib.paged_lru_slots.restype = None
    pointer, integer = ct.c_void_p, ct.c_int
    lib.paged_plan_groups.argtypes = [pointer, pointer, integer, pointer, *([integer] * 6),
                                     ct.c_double, *([pointer] * 5)]
    lib.paged_plan_groups.restype = integer
    lib.paged_plan_relaxed_groups.argtypes = [pointer, pointer, integer, pointer,
        *([integer] * 7), ct.c_double, *([pointer] * 6)]
    lib.paged_plan_relaxed_groups.restype = integer
    return lib


def route_weights(probabilities, ids, scale):
    selected = np.take_along_axis(probabilities, np.maximum(ids, 0), axis=1)
    selected = np.where(ids >= 0, selected, 0)
    denominator = selected.sum(axis=1, keepdims=True)
    return selected * (scale / np.where(denominator > 0, denominator, 1))


def facility_location(scores, resident, price):
    scores = np.ascontiguousarray(scores, dtype=np.float32)
    active = np.array(resident, dtype=np.bool_, copy=True, order="C")
    ids = np.empty((len(scores), TOPK), np.uint8)
    if not 1 <= len(scores) <= 4 or scores.shape[1:] != (EXPERTS,) or active.shape != (EXPERTS,):
        raise ValueError("Invalid facility location geometry")
    paging_library().renewal_facility_location(len(scores), address(scores), address(active), price, address(ids))
    return ids.astype(np.int32), active


def sigmoid(logits):
    return np.exp(-np.logaddexp(np.float32(0), -logits))


def select_routes(config, native, logits, scores, resident, *, chi=1., spread=0., values=None, bias=None):
    """Select physical IDs. The caller gathers weights from the original logits."""
    if config.policy in (*LOSSLESS, *EXTRA_LOSSLESS) or not config.strength:
        return native
    if config.policy in ("SwapMoE", "MoE-CORE"):
        from .additional_policies import substitute_routes
        return substitute_routes(config, native, scores, resident)
    policy, price = config.policy, config.lambda_
    if config.separable_chi and policy in ("MoCCE", "Uniform Cache-Bias"):
        price /= chi
    if policy in FACILITY:
        return facility_location(scores, resident, price / chi)[0]
    if policy in SKIPPING:
        raw = np.take_along_axis(logits, native, axis=1)
        log_probs = -np.logaddexp(0., -raw)
        strongest = np.argmax(log_probs, axis=1)
        ratio = np.exp(log_probs - log_probs.max(axis=1, keepdims=True))
        threshold = config.tau / chi if policy == "AdapMoE" else config.tau
        keep = resident[native] | (ratio >= threshold)
        np.put_along_axis(keep, strongest[:, None], True, axis=1)
        return np.where(keep, native, -1)
    if policy == "MoCCE":
        bias = scores - sigmoid(logits) if bias is None else bias
        scores = sigmoid(logits + np.float32(price * spread) * resident) + bias
    elif policy == "CECAR-style":
        native_scores = np.take_along_axis(scores, native, axis=1)
        margin = native_scores[:, :1] - native_scores[:, -1:]
        scores = scores + np.float32(price) * margin * (values * resident.astype(np.float32))
    else:
        scores = scores + np.float32(price) * resident
    return np.argsort(-scores, axis=1, kind="stable")[:, :TOPK].astype(np.int32)


def expert_waves(ids, capacity, resident=None):
    """Partition by physical ID while retaining original routed-row positions."""
    active = np.unique(ids[ids >= 0])
    if resident is not None:
        active = np.concatenate((active[resident[active]], active[~resident[active]]))
    for first in range(0, len(active), capacity):
        yield np.where(np.isin(ids, active[first:first + capacity]), ids, -1).astype(np.int32)


@dataclass(slots=True)
class Wave:
    ids: np.ndarray
    slots: np.ndarray
    actions: np.ndarray


class CacheGroup:
    def __init__(self, config, fit, lib):
        self.config, self.lib = config, lib
        self.lru = []
        self.pools = []
        self.lru_misses = 0
        if config.policy == "B0a":
            self.lru = [lib.cache_new(config.c) for _ in range(LAYERS)]
        elif config.policy != "Resident":
            use_periodic = (
                config.uses_renewal
                or config.eviction == "loopswap_ema"
                or (
                    config.policy == "CECAR-style"
                    and config.eviction in ("unified_lru", "unified_lfu")
                )
            )
            self.pools = [
                RenewalPool(
                    n,
                    0,
                    fit if use_periodic else None,
                    lib,
                    method="Renewal" if use_periodic else "Unified-LRU",
                    batch_size=min(4, config.logical_batch),
                )
                for n in config.slot_counts
            ]
            for pool in self.pools:
                lib.paged_set_eviction(pool.ptr, config.eviction_id, config.logical_batch)

    def close(self):
        for ptr in self.lru:
            self.lib.cache_delete(ptr)
        for pool in self.pools:
            pool.close()
        self.lru.clear()
        self.pools.clear()

    def _bank(self, layer):
        return int(len(self.pools) == 2 and layer >= 20)

    @property
    def misses(self):
        return sum(int(pool.stats()[0]) for pool in self.pools) if self.pools else self.lru_misses

    def resident(self, layer):
        if self.config.policy == "Resident":
            return np.ones(EXPERTS, np.bool_)
        if self.lru:
            out = np.empty(EXPERTS, np.int32)
            self.lib.paged_lru_slots(self.lru[layer], address(out))
            return out >= 0
        pool = self.pools[self._bank(layer)]
        out = np.empty(EXPERTS, np.float32)
        self.lib.renewal_visible(pool.ptr, layer, address(out))
        return out.astype(np.bool_)

    def values(self, visit, batch):
        pool = self.pools[self._bank(VISITS[visit][0])]
        out = np.empty(EXPERTS, np.float32)
        self.lib.paged_renewal_values(pool.ptr, visit, batch, address(out))
        return out

    def snapshot(self):
        out = np.full((LAYERS, EXPERTS), -1, np.int32)
        if self.lru:
            for layer, ptr in enumerate(self.lru):
                self.lib.paged_lru_slots(ptr, address(out[layer]))
                out[layer, out[layer] >= 0] += (layer if len(self.config.slot_counts) == 1 else layer % 20) * self.config.c
        elif self.pools:
            for bank, pool in enumerate(self.pools):
                snapshot = np.empty_like(out)
                self.lib.paged_renewal_slots(pool.ptr, address(snapshot))
                if len(self.pools) == 1:
                    out[:] = snapshot
                elif bank == 0:
                    out[:20] = snapshot[:20]
                else:
                    out[20:] = snapshot[20:]
        else:
            out[:] = np.arange(EXPERTS)
        return out

    def demand(self, visit, ids, scores, turn=None, roll=None, delayed=None):
        layer = VISITS[visit][0]
        if self.config.policy == "Resident":
            return (Wave(ids, ids, np.empty((0, 2), np.int32)),)
        actions = np.empty((ids.size, 2), np.int32)
        if self.lru:
            waves = []
            offset = (layer if len(self.config.slot_counts) == 1 else layer % 20) * self.config.c
            for wave in expert_waves(ids, self.config.c, self.resident(layer)):
                packed = wave.astype(np.uint8)
                slots = np.empty_like(wave)
                count = self.lib.cache_step(self.lru[layer], 0, address(packed), packed.size, None, 0.,
                                            address(actions), address(slots))
                loaded = actions[:count].copy()
                loaded[:, 1] += offset
                slots = np.where(wave >= 0, slots + offset, -1)
                waves.append(Wave(wave, slots, loaded))
                self.lru_misses += count
            return tuple(waves)

        if self.config.uses_renewal and scores is None:
            raise ValueError("Renewal demand requires native selection scores")
        bank = self._bank(layer)
        slots = np.empty_like(ids)
        packed = ids.astype(np.uint8)
        data = [None if a is None else np.ascontiguousarray(a, np.float32)
                for a in (scores, turn, roll, delayed)]
        args = [item for a in data for item in (address(a), 0 if a is None else a.size // len(a))]
        for i, pool in enumerate(self.pools):
            if i != bank:
                empty = np.full_like(packed, 255)
                self.lib.renewal_demand_batch(pool.ptr, visit, len(ids), address(empty), *args,
                                            None, address(actions), address(slots))
        count = self.lib.renewal_demand_batch(self.pools[bank].ptr, visit, len(ids), address(packed),
                                           *args, None, address(actions), address(slots))
        if count < 0:
            raise RuntimeError("C++ cache rejected an expert union")
        return (Wave(ids, np.where(ids >= 0, slots, -1), actions[:count]),)


def plan_mixed_groups(coordinator, visit, packet, members, prefill_groups, offsets,
                      selected, slots, actions, *, bias=None):
    """Commit final prefill tails only to their slots, then route decode rows."""
    native = packet.view(np.int32)[:, :TOPK].copy()
    for group, rows in enumerate(prefill_groups):
        if len(rows):
            coordinator.decide(visit, group, native[rows],
                scores=packet[rows, TOPK:TOPK + EXPERTS], lossless=True)
    count, changed = coordinator.plan_decode(visit, packet, members, offsets,
                                              selected, slots, actions, bias=bias)
    prefill = np.ones(len(packet), dtype=np.bool_)
    prefill[members[members >= 0]] = False
    selected[prefill] = native[prefill]
    return count, changed


class RoutingCoordinator:
    def __new__(cls, config, **kwargs):
        if config.online_weights is not None:
            from .online import OnlineCoordinator
            return OnlineCoordinator(config)
        if config.policy in SELECTORS:
            from .markov_bridge import MarkovCoordinator
            return MarkovCoordinator(config, **kwargs)
        if config.policy in EXTRA_POLICIES:
            from .additional_policies import AdditionalCoordinator
            return AdditionalCoordinator(config, **kwargs)
        return super().__new__(cls)

    def __init__(self, config, *, fit=None, chi=None, mocce=None):
        self.config = config
        if config.eviction == "loopswap_ema" or (
            not config.single_graph
            and config.policy == "CECAR-style"
            and config.eviction in ("unified_lru", "unified_lfu")
        ):
            fit = (np.full((48, 128), 8/128), np.ones((48, 3, 128)), np.ones((48, 513)))
        if config.uses_renewal and fit is None:
            with np.load(config.renewal_path, allow_pickle=False) as data:
                fit = tuple(data[key] for key in ("prior", "transitions", "ages"))
        needs_chi = (
            config.strength
            and not (config.single_graph and config.single_graph_weights is not None)
            and (
                config.policy == "AdapMoE"
                or ((config.policy in FACILITY or config.separable_chi) and config.sensitivity_mode != "ones")
            )
        )
        if chi is None and needs_chi:
            chi = json.loads(Path(config.sensitivity_path).read_text())["chi"]
        if mocce is None and config.policy == "MoCCE" and config.strength:
            if config.mocce_path is None:
                raise ValueError("MoCCE requires the train-only physical-layer calibration")
            mocce = json.loads(Path(config.mocce_path).read_text())["mean_logit_range"]
        self.chi = self._calibration(chi, len(VISITS), 1., positive=True)
        self.mocce = self._calibration(mocce, LAYERS, 0., positive=False)
        self.fit, self.lib = fit, paging_library()
        self.groups = []
        self.reset_cache()

    @staticmethod
    def _calibration(values, size, default, *, positive):
        values = np.full(size, default) if values is None else np.asarray(values, np.float64)
        if values.shape != (size,) or not np.isfinite(values).all() or np.any(values < 0) or (
            positive and np.any(values == 0)
        ):
            raise ValueError("Invalid routing calibration")
        return values

    def close(self):
        for group in self.groups:
            group.close()
        self.groups.clear()

    def reset_cache(self):
        self.close()
        self.groups = [CacheGroup(self.config, self.fit, self.lib) for _ in range(self.config.num_groups)]
        banks = len(self.groups[0].pools)
        self.pool_handles = [np.array([g.pools[i].ptr for g in self.groups], dtype=np.uintp)
                             for i in range(banks)]
        if self.config.sensitivity_mode == "one_sided":
            self.effective_chi = np.maximum(self.chi, self.config.chi_floor)
        elif self.config.sensitivity_mode == "two_sided":
            self.effective_chi = self.chi
        else:
            self.effective_chi = np.ones(len(VISITS))
        self.changed = np.zeros(1, dtype=np.int32)
        self.dual_audit = []

    def reset_group(self, group):
        if not 0 <= group < len(self.groups):
            raise IndexError(group)
        self.groups[group].close()
        self.groups[group] = CacheGroup(self.config, self.fit, self.lib)
        for bank, handles in enumerate(self.pool_handles):
            handles[group] = self.groups[group].pools[bank].ptr

    def plan_decode(self, visit, packet, members, offsets, selected, slots, actions, *, bias=None):
        """Run all logical pools in one native call on the pinned decision packet."""
        turn, roll, delayed, logits = offsets
        config = self.config
        audit_residents = ([g.resident(VISITS[visit][0]).copy() for g in self.groups]
                           if config.audit_dual else None)
        layer = VISITS[visit][0]
        bank = self.groups[0]._bank(layer)
        active = self.pool_handles[bank]
        inactive = self.pool_handles[1 - bank] if len(self.pool_handles) == 2 else None
        routing_price = config.lambda_ / self.effective_chi[visit] if config.separable_chi else config.lambda_
        price = config.lambda_ / self.effective_chi[visit] if config.policy in FACILITY else 0.
        if config.strength and config.policy not in (*LOSSLESS, *FACILITY):
            policy = {"Uniform Cache-Bias": 1, "MoCCE": 2, "CECAR-style": 3,
                      "Drop-Miss": 4, "AdapMoE": 5}[config.policy]
            if policy in (2, 4, 5) and not logits:
                raise ValueError("Policy requires raw logits in the decision packet")
            features = None
            # Evaluate transcendental functions once across the entire batch with
            # NumPy's exact reference ufuncs. C++ owns all per-group selections.
            if policy == 2:
                z = packet[:, logits:logits + EXPERTS]
                base = sigmoid(z)
                gate_bias = packet[:, TOPK:TOPK + EXPERTS] - base if bias is None else bias
                boosted = sigmoid(z + np.float32(routing_price * self.mocce[layer]))
                features = np.concatenate((base + gate_bias, boosted + gate_bias), axis=1)
            elif policy in (4, 5):
                native = packet.view(np.int32)[:, :TOPK]
                raw = np.take_along_axis(packet[:, logits:logits + EXPERTS], native, axis=1)
                log_probs = -np.logaddexp(0., -raw)
                strongest = np.argmax(log_probs, axis=1)
                ratio = np.exp(log_probs - log_probs.max(axis=1, keepdims=True))
                threshold = config.tau / max(self.chi[visit], 1.) if policy == 5 else config.tau
                eligible = ratio >= threshold
                np.put_along_axis(eligible, strongest[:, None], True, axis=1)
                features = eligible.astype(np.float32)
            count = self.lib.paged_plan_relaxed_groups(
                address(active), address(inactive), len(self.groups), address(members),
                len(packet), visit, packet.shape[1], turn, roll, delayed, policy, routing_price,
                address(features), address(packet), address(selected), address(slots), address(actions),
                address(self.changed))
        else:
            count = self.lib.paged_plan_groups(
                address(active), address(inactive), len(self.groups), address(members),
                len(packet), visit, packet.shape[1], turn, roll, delayed, price,
                address(packet), address(selected), address(slots), address(actions), address(self.changed),
            )
        if count < 0:
            raise RuntimeError("C++ decode planner rejected the decision packet")
        if config.audit_dual:
            from ..core.dual_certificate import certificate
            for group, indices in enumerate(members):
                indices = indices[indices >= 0]
                if len(indices):
                    row = certificate(packet[indices, TOPK:TOPK+EXPERTS], audit_residents[group],
                                      selected[indices], price)
                    self.dual_audit.append(dict(visit=visit, group=group, **row))
        return count, bool(self.changed[0])

    def __del__(self):
        if hasattr(self, "groups"):
            self.close()

    def decide(self, visit, group, native, logits=None, scores=None, *, lossless=False,
               turn=None, roll=None, delayed=None, bias=None):
        cache = self.groups[group]
        ids = native
        if not lossless and self.config.policy not in LOSSLESS and self.config.strength:
            mode = "one_sided" if self.config.policy == "AdapMoE" else self.config.sensitivity_mode
            chi = {"one_sided": max(self.chi[visit], self.config.chi_floor), "ones": 1.,
                   "two_sided": self.chi[visit]}[mode]
            values = cache.values(visit, len(native)) if self.config.policy == "CECAR-style" else None
            ids = select_routes(self.config, native, logits, scores, cache.resident(VISITS[visit][0]),
                                chi=chi, spread=self.mocce[VISITS[visit][0]], values=values, bias=bias)
        waves = cache.demand(visit, ids, scores, turn=turn, roll=roll, delayed=delayed)
        return ids, waves

    def packed(self, visit, native, logits=None, scores=None):
        """Token-major contiguous groups for offline replay and parity checks."""
        selected = []
        for group, start in enumerate(range(0, len(native), self.config.logical_batch)):
            span = slice(start, start + self.config.logical_batch)
            ids, _ = self.decide(visit, group, native[span],
                                 None if logits is None else logits[span],
                                 None if scores is None else scores[span])
            selected.append(ids)
        return np.concatenate(selected)
