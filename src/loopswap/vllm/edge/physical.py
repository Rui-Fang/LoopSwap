"""2-bank homogeneous GPU slot pool (20*c NVFP4 + 4*c MXFP8) + staged pinned ring for 12 GiB RTX 5070."""
import ctypes as ct
import time

import numpy as np
import torch
from vllm.models.inkling2.nvidia.ops.activation import swiglu_quantize
from vllm.models.inkling2.nvidia.ops.linear import k_group_partials
from vllm.models.inkling2.nvidia.ops.moe import combine, route, operand
from .slot_kernels import projection, relaxed_layout, restore_scales, router_scores

POLICIES = [
    "Per-Layer LRU",
    "Unified-LRU",
    "LoopSwap",
    "LoopSwap-R",
    "OEA-Cache",
    "XShare-TopK",
    "MoCCE",
    "CECAR",
    "LoopSwap-R-Orig",
    "Unified-LFU",
    "OEA",
]
NV_LAYERS = 20
MX_LAYERS = 4


def load_twobank_lib():
    from loopswap.core.cpp import build_planner
    lib = ct.CDLL(str(build_planner("edge_twobank_planner")))
    p = ct.c_void_p
    lib.create_cache_edge.argtypes = [ct.c_int, ct.c_int, ct.c_int]
    lib.create_cache_edge.restype = p
    lib.set_weights_edge.argtypes = [p, p]
    lib.set_weights_edge.restype = None
    lib.free_cache_edge.argtypes = [p]
    lib.observe_native_edge.argtypes = [p, ct.c_int, ct.c_int, p]
    lib.select_routes_edge.argtypes = [p, ct.c_int, ct.c_int, ct.c_double, p, p, p, p]
    lib.plan_visit_edge.argtypes = [p, ct.c_int, p, ct.c_int, p, p, p]
    lib.plan_visit_edge.restype = ct.c_int
    lib.get_cap_hits_edge.argtypes = [p]
    lib.get_cap_hits_edge.restype = ct.c_int64
    return lib


class TwoBankStore:
    def __init__(self, model):
        self.layers = []
        self.layouts = []
        self.bias = []
        self.modules = [layer_id.mlp for layer_id in model.model.layers]
        for moe in self.modules:
            exp = moe.experts
            fields = [(k, t) for k, t in exp.named_parameters() if "denominator" not in k]
            layout = {}
            size = 0
            for k, t in fields:
                layout[k] = (size, t.dtype)
                size += t[0].nbytes
            host = torch.empty((128, size), dtype=torch.uint8, device="cpu")
            assert not host.is_pinned()
            for k, t in fields:
                off = layout[k][0]
                host[:, off : off + t[0].nbytes].copy_(t.view(torch.uint8).reshape(128, -1))
                t.data = t.data.new_empty(0)
            self.layers.append(host)
            self.layouts.append(layout)
            self.bias.append(moe.gate.bias.cpu().numpy().astype(np.float32))

        self.stride_nv = self.layers[0].shape[1]
        self.stride_mx = self.layers[NV_LAYERS].shape[1]
        self.max_stride = max(self.stride_nv, self.stride_mx)
        assert all(self.layers[l].shape[1] == self.stride_nv for l in range(NV_LAYERS))
        assert all(self.layers[l].shape[1] == self.stride_mx for l in range(NV_LAYERS, 24))

        self.ring = torch.empty((16, self.max_stride), dtype=torch.uint8, pin_memory=True)
        assert self.ring.nbytes <= 128 * 2**20
        self.copy_stream = torch.cuda.Stream()
        self.ready = [torch.cuda.Event() for _ in self.ring]
        self.cursor = 0
        self.lib = load_twobank_lib()
        self.ptr = None
        self.pool_nv = None
        self.pool_mx = None
        self.is_decode = False
        self.measure_spans = False
        torch.cuda.empty_cache()

    def configure(self, c, policy, param, b=4, weights=None):
        self.weights = None if weights is None else np.ascontiguousarray(weights, dtype=np.float64)
        if self.weights is not None and (self.weights.shape != (48,) or
                not np.all(np.isfinite(self.weights) & (self.weights > 0))):
            raise ValueError("Expected 48 finite positive weights")
        self.policy_name = policy
        self.policy = POLICIES.index(policy)
        self.c = int(c)
        self.param = float(param)
        self.b = int(b)

        need_alloc = (
            self.pool_nv is None
            or self.pool_nv.shape[0] != NV_LAYERS * self.c
            or self.pool_mx is None
            or self.pool_mx.shape[0] != MX_LAYERS * self.c
        )
        if need_alloc:
            self.views = []
            self.pool_nv = None
            self.pool_mx = None
            torch.cuda.empty_cache()
            self.pool_nv = torch.empty((NV_LAYERS * self.c, self.stride_nv), dtype=torch.uint8, device="cuda")
            self.pool_mx = torch.empty((MX_LAYERS * self.c, self.stride_mx), dtype=torch.uint8, device="cuda")

        self.views = []
        for l_idx, moe in enumerate(self.modules):
            pool = self.pool_nv if l_idx < NV_LAYERS else self.pool_mx
            self.views.append(
                {k: pool[0, off:].view(dtype) for k, (off, dtype) in self.layouts[l_idx].items()}
            )
            def call(x, pass_idx=0, *, layer=l_idx):
                return self.forward(layer, pass_idx, x.contiguous())
            moe.forward = call
        self.reset()

    def reset(self):
        if self.ptr:
            self.lib.free_cache_edge(self.ptr)
        self.ptr = self.lib.create_cache_edge(self.c, self.policy, self.b)
        if self.weights is not None:
            self.lib.set_weights_edge(self.ptr, self.weights.ctypes.data)
        self.counters()

    def counters(self):
        self.expected_bytes = 0
        self.misses = 0
        self.copies = 0
        self.bytes = 0
        self.control = 0.0
        self.spans = []
        self.max_waves = 0
        self.multi_wave_visits = 0

    def cap_hits(self):
        return int(self.lib.get_cap_hits_edge(self.ptr)) if self.ptr else 0

    def upload(self, layer_id, experts, mapping, measured):
        if not len(experts):
            return
        stream = self.copy_stream
        stream.wait_stream(torch.cuda.current_stream())
        host = self.layers[layer_id]
        size = host.shape[1]
        pool = self.pool_nv if layer_id < NV_LAYERS else self.pool_mx
        start = torch.cuda.Event(enable_timing=True) if measured else None
        with torch.cuda.stream(stream):
            if measured:
                start.record()
            for e in experts:
                i = self.cursor % len(self.ring)
                self.ready[i].synchronize()
                pinned = self.ring[i, :size]
                pinned.copy_(host[e])
                pool[mapping[e], :size].copy_(pinned, non_blocking=True)
                self.ready[i].record()
                self.cursor += 1
                self.copies += 1
                self.bytes += size
            if measured:
                end = torch.cuda.Event(enable_timing=True)
                end.record()
                self.spans.append((start, end))
        torch.cuda.current_stream().wait_stream(stream)

    def forward(self, layer_id, pass_idx, x):
        j = layer_id + 12 * pass_idx if layer_id < 18 else layer_id + 24
        moe = self.modules[layer_id]
        gate, exp = moe.gate, moe.experts
        t = x.shape[0]
        plan = exp.plan(t)
        nv = exp.nvfp4
        stride = self.stride_nv if layer_id < NV_LAYERS else self.stride_mx
        opts = dict(device=x.device)

        # Prefill uses native routing even with a positive decode price.
        use_native = (not self.is_decode) or (self.policy <= 2 or self.policy == 9) or (self.param <= 0.0)
        if use_native:
            routing, quant = route(
                x, gate.weight, gate.bias, gate.counters, exp.counts, 8,
                gate.route_scale, exp.expert_bounds, plan,
                exp.ones if nv else None,
                exp.w13_weight_outer_scale_denominator if nv else None,
            )
            src, gammas, rows, tiles = routing
            ids = np.ascontiguousarray(tiles[(src // plan.tile).long()].cpu().numpy(), dtype=np.int32)
            tic = time.perf_counter()
            self.lib.observe_native_edge(self.ptr, j, ids.size, ids.ctypes.data)
            self.control += time.perf_counter() - tic
        else:
            part = k_group_partials(x, gate.weight)
            scores = torch.empty((2, t, 128), dtype=torch.float32, **opts)
            router_scores[(t,)](part, gate.bias, scores, t, part.shape[0], enable_fp_fusion=False)
            z_np, r_np = scores.cpu().numpy()
            z_np = np.ascontiguousarray(z_np, dtype=np.float32)
            r_np = np.ascontiguousarray(r_np, dtype=np.float32)
            ids = np.empty((t, 8), np.int32)
            tic = time.perf_counter()
            self.lib.select_routes_edge(
                self.ptr, j, t, self.param,
                z_np.ctypes.data, r_np.ctypes.data, self.bias[layer_id].ctypes.data, ids.ctypes.data,
            )
            self.control += time.perf_counter() - tic
            src = torch.empty(t * 8, dtype=torch.int32, **opts)
            rows = torch.empty_like(src)
            tiles = torch.empty(2 * plan.max_ctas + 3, dtype=torch.int32, **opts)
            gammas = torch.empty(plan.rows, dtype=torch.float32, **opts)
            quant = (
                operand(plan.rows, 2304 // (2 if nv else 1), dtype=torch.uint8 if nv else torch.float8_e4m3fn, **opts),
                operand(plan.rows, 2304 // (16 if nv else 32), dtype=torch.float8_e4m3fn if nv else torch.uint8, **opts),
                torch.empty_like(gammas) if nv else None,
            )
            relaxed_layout[(t,)](
                x, torch.from_numpy(ids).to(x.device), scores,
                src, gammas, rows, tiles, *quant,
                t, plan.tile, plan.max_ctas, nv, enable_fp_fusion=False,
            )

        tic = time.perf_counter()
        wave = np.empty(128, np.int32)
        mapping = np.empty(128, np.int32)
        miss = np.empty(128, np.int32)
        waves = self.lib.plan_visit_edge(
            self.ptr, j, ids.ctypes.data, ids.size,
            wave.ctypes.data, mapping.ctypes.data, miss.ctypes.data,
        )
        planned_misses = int(miss.sum())
        self.misses += planned_misses
        self.expected_bytes += planned_misses * stride
        if waves > self.max_waves:
            self.max_waves = waves
        if waves > 1:
            self.multi_wave_visits += 1
        self.control += time.perf_counter() - tic

        views = self.views[layer_id]
        gate_up = x.new_empty((plan.rows, 2304))
        if waves > 1:
            gate_up.zero_()
        down = torch.empty_like(gate_up)
        down_amax = torch.zeros_like(exp.ones) if nv else None
        for w in range(waves):
            active = wave == w
            slots = torch.from_numpy(np.where(active, mapping, -1)).to(x.device)
            self.upload(layer_id, np.flatnonzero(active & (miss != 0)), mapping, self.is_decode and self.measure_spans)
            if nv:
                restore_scales[(t,)](
                    x, src, tiles, slots,
                    views["w13_weight_amax"], views["w2_weight_amax"],
                    exp.w13_weight_outer_scale_denominator, quant[2], down_amax,
                    plan.tile, stride // 4, enable_fp_fusion=False,
                )
            def gemm(a, name, out, shape):
                projection(
                    a, views[name + "_weight"], views[name + "_weight_scale"],
                    exp.ones, out, tiles, slots, plan, shape, stride, nv,
                )
            gemm(quant, "w13", gate_up, exp.shapes[0])
            activated = swiglu_quantize(
                gate_up, gammas, exp.gate_cap, exp.up_cap,
                (rows, tiles[2 * plan.max_ctas + 2 :], tiles[: plan.max_ctas]),
                plan.tile, down_amax, exp.w2_weight_outer_scale_denominator if nv else None,
            )
            gemm(activated, "w2", down, exp.shapes[1])
        return combine(down, src, 8, x.dtype)
