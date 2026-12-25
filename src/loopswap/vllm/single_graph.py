"""Single-Graph Physical Offloading Runtime (single graph) for vLLM Inkling2.

Eliminates per-visit CPU-GPU synchronization and breakable CUDA graph splits by
executing both the online Markov/LRU/batch-union planner and alignment-safe
UVA Mapped-Pinned SM expert page copies inside one unbroken decode CUDA graph.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from ..core.schedule import SCHEDULE, VISITS
from .routing_policies import EXPERTS, FACILITY, LAYERS, SINGLE_GRAPH_POLICIES, TOPK

MAX_B = 16
MAX_CAP = 1024
VALID_EVICTION_MODES = (0, 1, 2, 3)
VALID_SELECTOR_MODES = (0, 2, 3, 4, 5, 6, 7, 8, 9)
VALID_VREL_MODES = (0, 1, 2)


@lru_cache(maxsize=1)
def load_single_graph_ext():
    from torch.utils.cpp_extension import load

    src = Path(__file__).with_name("single_graph_kernel.cu")
    major, minor = torch.cuda.get_device_capability()
    arch_flag = f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
    flags = ["-O3", "--fmad=false", "-lineinfo", arch_flag]
    abi = repr((torch.__version__, torch.version.cuda, sys.version, flags, "single_graph"))
    digest = hashlib.sha256(src.read_bytes() + abi.encode()).hexdigest()[:16]
    cache_root = Path(os.environ.get("LOOPSWAP_GPU_SIM_CACHE", tempfile.gettempdir())) / "single_graph_ext"
    build_dir = cache_root / digest
    build_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")

    if sys.platform != "win32":
        import fcntl

        with (build_dir / "build.flock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            stale = build_dir / "lock"
            if stale.exists():
                stale.unlink()
            return load(
                name=f"loopswap_sg_{digest}",
                sources=[str(src)],
                build_directory=str(build_dir),
                extra_cuda_cflags=flags,
                extra_cflags=["-O3"],
                verbose=False,
            )
    return load(
        name=f"loopswap_sg_{digest}",
        sources=[str(src)],
        build_directory=str(build_dir),
        extra_cuda_cflags=flags,
        extra_cflags=["-O3"],
        verbose=False,
    )


class SingleGraphResidentSimulator:
    """1-segment unbroken CUDA graph execution for Resident (full GPU) ceiling."""

    tracks_history = False
    is_single_graph = True

    def __init__(self, runtime):
        self.runtime = runtime
        self.state_bytes = 0
        self.allocated_bytes = 0

    def reset_cache(self):
        pass

    def set_layout(self, layout):
        pass

    def inspect(self):
        return None, np.zeros((1, 5), dtype=np.int64)

    def group_misses(self, group: int = 0) -> int:
        return 0

    def decode_h2d_bytes(self, group: int = 0) -> int:
        return 0


class SingleGraphPhysicalSimulator:
    """Single-graph GPU planner + UVA Mapped-Pinned SM page copier for physical serving."""

    tracks_history = False
    is_single_graph = True

    def __init__(
        self,
        runtime,
        *,
        step_weights: np.ndarray | None = None,
        lam: float | None = None,
        eviction_mode: int = 0,
        selector_mode: int = 0,
        vrel_mode: int = 0,
        mocce_ranges: np.ndarray | None = None,
        copy_blocks: int | None = None,
    ):
        from .plugin import ResidentStaging

        self.runtime = runtime
        self.backend = runtime.backend
        self.config = runtime.config
        self.device = self.backend.device
        self.num_groups = self.config.num_groups
        if self.num_groups != 1:
            raise ValueError("SingleGraphPhysicalSimulator requires num_groups == 1")
        if self.config.logical_batch > MAX_B:
            raise ValueError(f"SingleGraphPhysicalSimulator supports logical_batch <= {MAX_B}")
        self.two_bank = self.config.mode == "humming_paged"
        self.caps = tuple(int(x) for x in self.config.slot_counts)
        if any(cap < TOPK or cap > MAX_CAP for cap in self.caps):
            raise ValueError(
                f"Bank slot count {self.caps} must lie in [{TOPK}, {MAX_CAP}] for single-graph kernel"
            )
        self.eviction_mode = int(eviction_mode)
        self.selector_mode = int(selector_mode)
        self.vrel_mode = int(vrel_mode)
        self.per_layer_c = int(self.config.c)
        if self.eviction_mode not in VALID_EVICTION_MODES:
            raise ValueError(f"Invalid eviction_mode={self.eviction_mode}; expected one of {VALID_EVICTION_MODES}")
        if self.eviction_mode == 2 and (self.per_layer_c < TOPK or any(cap % self.per_layer_c != 0 for cap in self.caps)):
            raise ValueError(f"Per-Layer LRU requires c >= {TOPK} dividing bank capacities {self.caps}")
        if self.selector_mode not in VALID_SELECTOR_MODES:
            raise ValueError(f"Invalid selector_mode={self.selector_mode}; expected one of {VALID_SELECTOR_MODES}")
        if self.vrel_mode not in VALID_VREL_MODES:
            raise ValueError(f"Invalid vrel_mode={self.vrel_mode}; expected one of {VALID_VREL_MODES}")

        sw = (
            np.ones(len(VISITS), dtype=np.float64)
            if step_weights is None
            else np.asarray(step_weights, dtype=np.float64)
        )
        if sw.shape != (len(VISITS),) or not np.isfinite(sw).all() or np.any(sw <= 0.0):
            raise ValueError(f"step_weights must have shape ({len(VISITS)},) with finite positive values")
        self.step_weights = sw

        mr = (
            np.ones(LAYERS, dtype=np.float64)
            if mocce_ranges is None
            else np.asarray(mocce_ranges, dtype=np.float64)
        )
        if mr.shape != (LAYERS,) or not np.isfinite(mr).all() or np.any(mr < 0.0):
            raise ValueError(f"mocce_ranges must have shape ({LAYERS},) with finite non-negative values")
        self.mocce_ranges = mr

        self.lam = float(self.config.lambda_ if lam is None else lam)
        if not np.isfinite(self.lam) or self.lam < 0.0:
            raise ValueError(f"lam must be finite and non-negative, got {self.lam}")
        if self.selector_mode in (3, 4) and self.lam > 1.0:
            raise ValueError(f"OEA threshold lam must be in [0, 1], got {self.lam}")

        self.ext = load_single_graph_ext()
        if copy_blocks is None:
            sm_cnt = int(torch.cuda.get_device_properties(self.device).multi_processor_count)
            self.copy_blocks = max(32, sm_cnt)
        else:
            self.copy_blocks = int(copy_blocks)
        if self.copy_blocks < 1:
            raise ValueError(f"copy_blocks must be positive, got {self.copy_blocks}")
        self.page_bytes = [int(x) for x in self.backend.page_bytes]

        sb = int(self.ext.state_bytes())
        self.states = [torch.empty((1, sb), dtype=torch.uint8, device=self.device) for _ in self.caps]
        self.metadata = torch.full((1, 2 * MAX_B), -1, dtype=torch.int32, device=self.device)
        self.actions = torch.zeros(2 * EXPERTS, dtype=torch.int32, device=self.device)
        self.d_n_miss = torch.zeros(1, dtype=torch.int32, device=self.device)
        max_tok = max(64, int(self.runtime.runner.vllm_config.scheduler_config.max_num_batched_tokens))
        self.slots = torch.full((max_tok, TOPK), -1, dtype=torch.int32, device=self.device)
        self.locations = torch.empty((1, LAYERS, EXPERTS), dtype=torch.int32, device=self.device)
        self.counters = torch.empty((1, 5), dtype=torch.int64, device=self.device)
        self._gpu_dirty_banks = [False] * len(self.caps)
        if self.runtime.resident_staging is None:
            self.runtime.resident_staging = ResidentStaging(max_tok, self.device)

        # Build GPU DevField descriptor tables from pinned host tensors & physical GPU banks
        self.layer_fields = []
        self.layer_nfields = []
        for layer, host_dict in enumerate(self.backend.host):
            bank = self.backend.banks[self.backend.bank_for(layer)]
            rows = []
            for proj, tensors in host_dict.items():
                for name, src in tensors.items():
                    dst = bank[proj][name]
                    h_dev_ptr = int(self.ext.get_dev_ptr(src.data_ptr()))
                    if h_dev_ptr <= 0:
                        raise RuntimeError(
                            f"cudaHostGetDevicePointer failed at L{layer}.{proj}.{name}: err={h_dev_ptr}"
                        )
                    d_ptr = int(dst.data_ptr())
                    h_stride = int(src.stride(0) * src.element_size())
                    d_stride = int(dst.stride(0) * dst.element_size())
                    nbytes = int(src[0].numel() * src.element_size())
                    rows.append([h_dev_ptr, d_ptr, h_stride, d_stride, nbytes])
            t = torch.tensor(rows, dtype=torch.int64, device=self.device).contiguous()
            self.layer_fields.append(t)
            self.layer_nfields.append(len(rows))

        self.reset_cache()

    @classmethod
    def from_runtime(cls, runtime, *, step_weights: np.ndarray | None = None, vrel_mode: int | None = None):
        """Construct a SingleGraphPhysicalSimulator matching runtime.config."""
        cfg = runtime.config
        pol = cfg.policy
        if pol == "Resident":
            return SingleGraphResidentSimulator(runtime)
        if pol not in SINGLE_GRAPH_POLICIES:
            raise ValueError(
                f"Policy {pol!r} is not supported in single_graph mode; supported: {SINGLE_GRAPH_POLICIES}"
            )
        if cfg.eviction not in ("auto", "unified_lru", "unified_lfu", "loopswap_ema"):
            raise ValueError(
                f"Eviction {cfg.eviction!r} is not supported in single_graph mode "
                "(supported: 'auto', 'unified_lru', 'unified_lfu', 'loopswap_ema')"
            )
        if cfg.prefetch_pmax != 0 or cfg.audit_dual or cfg.separable_chi:
            raise ValueError("prefetch_pmax, audit_dual, and separable_chi are not supported in single_graph mode")
        if pol == "B0a":
            ev_mode = 2
        elif pol == "Unified-LFU" or cfg.eviction == "unified_lfu":
            ev_mode = 3
        elif pol == "Unified-LRU" or cfg.eviction == "unified_lru":
            ev_mode = 1
        else:
            ev_mode = 0
        sel_map = {
            "B0a": 0,
            "Unified-LRU": 0,
            "Unified-LFU": 0,
            "Facility-Location": 0,
            "Facility-Location-NoChi": 0,
            "Facility-Location-TwoSided": 0,
            "MoCCE": 2,
            "OEA-Std": 3,
            "OEA-Cache": 4,
            "XShare-TopK": 5,
            "CECAR-style": 6,
            "Drop-Miss": 7,
            "AdapMoE": 8,
            "MoE-CORE": 9,
        }
        sel_mode = sel_map[pol]
        if pol in ("B0a", "Unified-LRU", "Unified-LFU"):
            lam = 0.0
        elif pol in ("Drop-Miss", "AdapMoE", "MoE-CORE"):
            lam = float(cfg.tau)
        else:
            lam = float(cfg.lambda_)
        resolved_weights = step_weights
        if resolved_weights is None:
            if cfg.single_graph_weights is not None:
                resolved_weights = np.asarray(cfg.single_graph_weights, dtype=np.float64)
            elif pol == "AdapMoE" and lam > 0.0 and hasattr(runtime.coordinator, "chi"):
                resolved_weights = np.asarray(runtime.coordinator.chi, dtype=np.float64)
            elif pol in FACILITY and lam > 0.0 and hasattr(runtime.coordinator, "effective_chi"):
                resolved_weights = np.asarray(runtime.coordinator.effective_chi, dtype=np.float64)
        mocce_ranges = None
        if sel_mode == 2:
            if hasattr(runtime.coordinator, "mocce") and np.any(runtime.coordinator.mocce > 0):
                mocce_ranges = np.asarray(runtime.coordinator.mocce, dtype=np.float64)
            elif cfg.mocce_path is not None and Path(cfg.mocce_path).exists():
                mocce_ranges = np.array(
                    json.loads(Path(cfg.mocce_path).read_text(encoding="utf-8"))["mean_logit_range"],
                    dtype=np.float64,
                )
            elif lam > 0.0:
                raise ValueError("single_graph MoCCE with lambda_ > 0 requires valid mocce_path calibration")
        resolved_vrel = int(cfg.single_graph_vrel_mode if vrel_mode is None else vrel_mode)
        return cls(
            runtime,
            step_weights=resolved_weights,
            lam=lam,
            eviction_mode=ev_mode,
            selector_mode=sel_mode,
            vrel_mode=resolved_vrel,
            mocce_ranges=mocce_ranges,
        )

    @property
    def state_bytes(self):
        return sum(s.numel() * s.element_size() for s in self.states)

    @property
    def allocated_bytes(self):
        tensors = (
            *self.states,
            self.metadata,
            self.actions,
            self.d_n_miss,
            self.slots,
            self.locations,
            self.counters,
            *self.layer_fields,
        )
        return sum(t.numel() * t.element_size() for t in tensors)

    def _bank_idx(self, layer: int) -> int:
        return int(self.two_bank and layer >= 20)

    def reset_cache(self):
        for st in self.states:
            self.ext.init(st)
        self._gpu_dirty_banks = [False] * len(self.caps)

    def invalidate_cpu_contents(self, bank_idx: int | None = None):
        """Invalidate CPU copy-dedup tables for any bank modified by GPU SM copies."""
        if not self.backend.contents:
            return
        targets = range(len(self.caps)) if bank_idx is None else (bank_idx,)
        for idx in targets:
            if self._gpu_dirty_banks[idx]:
                self.backend.contents[idx].fill(-1)
                self._gpu_dirty_banks[idx] = False

    def set_layout(self, layout):
        meta = np.full((1, 2 * MAX_B), -1, dtype=np.int32)
        # Replays bypass decode_visit_and_copy on the host.
        if layout.phase == "decode":
            self._gpu_dirty_banks[:] = [True] * len(self._gpu_dirty_banks)
        m = layout.members[0]
        if len(m) > MAX_B:
            raise ValueError(f"Decode group size {len(m)} exceeds single-graph MAX_B={MAX_B}")
        meta[0, : len(m)] = m
        if len(layout.prefill_groups) and len(layout.prefill_groups[0]):
            pg = layout.prefill_groups[0]
            if len(pg) > MAX_B:
                raise ValueError(f"Prefill tail group size {len(pg)} exceeds single-graph MAX_B={MAX_B}")
            meta[0, MAX_B : MAX_B + len(pg)] = pg
        self.metadata.copy_(torch.from_numpy(meta), non_blocking=True)

    def prefill_visit(self, j: int, ids_gpu: torch.Tensor):
        layer = SCHEDULE[j]
        bidx = self._bank_idx(layer)
        pkt = ids_gpu.view(torch.float32).contiguous()
        self.ext.visit_and_copy(
            self.states[bidx], self.metadata, pkt,
            ids_gpu, self.slots[: len(ids_gpu)], self.actions, self.d_n_miss,
            self.layer_fields[layer], 0,
            int(j), int(self.caps[bidx]), int(self.per_layer_c),
            0.0, 1.0, 0.0,
            int(self.eviction_mode), int(self.selector_mode), 0,
            0, int(self.page_bytes[layer]),
            1, 0, self.copy_blocks,
        )

    def decode_visit_and_copy(self, j: int, packet: torch.Tensor, ids: torch.Tensor, slots: torch.Tensor, offsets):
        layer = SCHEDULE[j]
        bidx = self._bank_idx(layer)
        self._gpu_dirty_banks[bidx] = True
        lo_off = int(offsets[3])
        mocce_bonus = float(self.lam * self.mocce_ranges[layer]) if self.selector_mode == 2 else 0.0
        self.ext.visit_and_copy(
            self.states[bidx], self.metadata, packet,
            ids, slots, self.actions, self.d_n_miss,
            self.layer_fields[layer], int(self.layer_nfields[layer]),
            int(j), int(self.caps[bidx]), int(self.per_layer_c),
            float(self.lam), float(self.step_weights[j]), mocce_bonus,
            int(self.eviction_mode), int(self.selector_mode), int(self.vrel_mode),
            lo_off, int(self.page_bytes[layer]),
            0, 1, self.copy_blocks,
        )

    def snapshot(self) -> np.ndarray:
        self.ext.inspect(self.states[0], self.locations, self.counters)
        loc = self.locations[0].cpu().numpy().copy()
        if self.two_bank:
            self.ext.inspect(self.states[1], self.locations, self.counters)
            loc1 = self.locations[0].cpu().numpy()
            loc[20:, :] = loc1[20:, :]
        return loc

    def inspect(self):
        self.ext.inspect(self.states[0], self.locations, self.counters)
        loc = self.locations.cpu().numpy().copy()
        cnt = self.counters.cpu().numpy().copy()
        if self.two_bank:
            self.ext.inspect(self.states[1], self.locations, self.counters)
            loc1 = self.locations.cpu().numpy()
            cnt1 = self.counters.cpu().numpy()
            loc[:, 20:, :] = loc1[:, 20:, :]
            cnt[:, 0] += cnt1[:, 0]
            cnt[:, 1] += cnt1[:, 1]
            cnt[:, 2] += cnt1[:, 2]
            cnt[:, 3] += cnt1[:, 3]
            cnt[:, 4] = np.maximum(cnt[:, 4], cnt1[:, 4])
        return loc, cnt

    def check_ooc(self):
        _, cnt = self.inspect()
        ooc = int(cnt[:, 4].max())
        if ooc > 0:
            raise RuntimeError(
                f"OOC_SINGLE_WAVE: single-graph decode active_experts={ooc} exceeds bank capacities {self.caps}"
            )

    def group_misses(self, group: int = 0) -> int:
        _, cnt = self.inspect()
        return int(cnt[group, 0] - cnt[group, 1])

    def decode_h2d_bytes(self, group: int = 0) -> int:
        _, cnt = self.inspect()
        return int(cnt[group, 3])


def execute_single_graph(runtime, moe, x, j: int, pass_idx: int):
    """Execute one MoE visit under SingleGraphResidentSimulator or SingleGraphPhysicalSimulator."""
    from vllm.models.inkling2.nvidia.ops.moe import combine
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import select_experts

    from .expert_pool import _packed_indices
    from .plugin import _normalize_weights

    sim = runtime.gpu_sim
    if isinstance(sim, SingleGraphResidentSimulator):
        x = x.contiguous()
        ids, weights, src = select_experts(
            x, moe.gate.weight, moe.gate.bias, TOPK, moe.gate.route_scale, moe.native.all_experts
        )
        if runtime.record_routes and runtime.layout is not None:
            runtime.routes.append((j, ids.clone(), tuple(rows.copy() for rows in runtime.layout.groups)))
        capture = moe.routing_captures[pass_idx].capture_fn
        if capture is not None:
            capture(ids)
        return combine(runtime.backend.rows(moe.layer, x, ids, weights, src), src, TOPK, x.dtype)

    layout = runtime.layout
    if layout is None:
        raise RuntimeError("Paged forward requires scheduler batch metadata")
    if layout.phase == "mixed":
        raise ValueError("Mixed prefill/decode is not supported in physical single_graph mode")

    x = x.contiguous()
    if layout.phase == "prefill":
        ids, weights, src = select_experts(
            x, moe.gate.weight, moe.gate.bias, TOPK, moe.gate.route_scale, moe.native.all_experts
        )
        sim.prefill_visit(j, ids)
        token_count = layout.tokens
        selected = ids[:token_count].cpu().numpy()
        if len(x) != token_count:
            ids = ids.clone()
            ids[token_count:] = -1
            src = _packed_indices(ids)
        padded = np.full((len(x), TOPK), -1, dtype=np.int32)
        padded[:token_count] = selected
        if runtime.record_routes:
            runtime.routes.append((j, ids.clone(), tuple(rows.copy() for rows in layout.groups)))
        capture = moe.routing_captures[pass_idx].capture_fn
        if capture is not None:
            capture(ids)
        sim.invalidate_cpu_contents(sim._bank_idx(moe.layer))
        down = runtime.backend.prefill(moe.layer, x, padded, weights)
        if j == len(VISITS) - 1:
            sim.invalidate_cpu_contents()
            snap = sim.snapshot()
            runtime.backend.seed(snap)
            torch.cuda.current_stream(x.device).synchronize()
        return combine(down, src, TOPK, x.dtype)

    # Decode path: 100% pure GPU inside ONE unbroken CUDA graph (zero CPU sync)
    staging = runtime.resident_staging
    n = len(x)
    if n > len(staging.ids) or n > len(sim.slots):
        raise ValueError(
            f"Scheduled padded rows {n} exceed single-graph buffers "
            f"(staging={len(staging.ids)}, slots={len(sim.slots)})"
        )
    need_logits = sim.selector_mode in (2, 7, 8)
    oea_mass = sim.selector_mode in (3, 4)
    stride, offsets = staging.pack(
        x, moe.gate, layout.tokens, (None, None, None),
        need_logits, oea_mass=oea_mass,
    )
    packet = staging.packet[: n * stride].view(n, stride)
    ids = staging.ids[:n]
    slots = sim.slots[:n]
    weights = staging.weights[: n * TOPK]
    src = staging.src[: n * TOPK]

    sim.decode_visit_and_copy(j, packet, ids, slots, offsets)
    if sim.lam > 0.0:
        if sim.selector_mode != 9:
            _normalize_weights(
                staging.logits[:n], ids, moe.gate.route_scale,
                out=weights.view(n, TOPK),
            )
        if sim.selector_mode in (7, 8):
            src = _packed_indices(ids)
    if runtime.record_routes:
        runtime.routes.append((j, ids.clone(), tuple(rows.copy() for rows in layout.groups)))
    capture = moe.routing_captures[pass_idx].capture_fn
    if capture is not None:
        capture(ids)
    down = runtime.backend.rows(moe.layer, x, slots, weights, src)
    return combine(down, src, TOPK, x.dtype)


def inspect_graph_breaks(runtime) -> dict:
    try:
        wrapper = runtime.runner.cudagraph_manager.breakable_cg_runner
        info = {}
        for attr_name in ("entries", "_graphs", "graphs", "_entries", "cache", "_cache", "graph_cache"):
            d = getattr(wrapper, attr_name, None)
            if isinstance(d, dict) and d:
                for k, entry in d.items():
                    cap = getattr(entry, "capture", entry)
                    segs = getattr(cap, "num_graphs", None)
                    eagers = getattr(cap, "num_eager_breaks", None)
                    for a in ("segments", "graphs", "_graphs", "pieces", "_pieces", "nodes"):
                        v = getattr(cap, a, None)
                        if segs is None and isinstance(v, (list, tuple)):
                            segs = len(v)
                            break
                    for a in ("eagers", "eager_fns", "_eagers", "ops", "_ops", "calls"):
                        v = getattr(cap, a, None)
                        if eagers is None and isinstance(v, (list, tuple)):
                            eagers = len(v)
                            break
                    info[str(k)] = {"segments": segs, "eagers": eagers}
                return info
        return {"wrapper_attrs": [a for a in dir(wrapper) if not a.startswith("__")][:25]}
    except Exception as exc:
        return {"error": str(exc)}


def assert_single_graph_decode(ginfo: dict, label: str):
    if not ginfo or "error" in ginfo or "wrapper_attrs" in ginfo:
        raise RuntimeError(f"Graph inspection failed for {label}: {ginfo}")
    decode_entries = [v for k, v in ginfo.items() if "'decode'" in k and isinstance(v, dict)]
    if not decode_entries:
        raise RuntimeError(f"No captured decode graph entry found for {label}: {ginfo}")
    for entry in decode_entries:
        if entry.get("segments") != 1 or entry.get("eagers") != 0:
            raise RuntimeError(f"Expected 1-segment 0-eager decode graph for {label}, got {entry} ({ginfo})")
