"""Pinned expert storage, bounded device banks, and native Hopper dispatch."""

from contextlib import ExitStack
import ctypes as ct
from dataclasses import replace
import logging
from pathlib import Path
import time

import numpy as np
import torch
import triton
import triton.language as tl

from ..inkling_renewal import PAGE_BYTES
from .cuda_io import PageTensor, check_cuda, cuda_library
from .routing_policies import EXPERTS, expert_waves

logger = logging.getLogger(__name__)
PROJECTIONS = ("w13", "w2")


def dispatch_phase(num_tokens, physical_batch, *, prefill=None):
    if num_tokens < 0:
        raise ValueError("Negative token count")
    return "prefill" if (num_tokens > physical_batch if prefill is None else prefill) else "decode"


def _bytes(tensor):
    return tensor.numel() * tensor.element_size()


def dequantize_projection(weight, scale, outer=None):
    """Decode checkpoint row-major NVFP4 or MXFP8 with one final BF16 rounding."""
    if outer is not None:
        codebook = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=weight.device)
        codes = torch.stack((weight & 15, weight >> 4), dim=-1).flatten(-2)
        values = codebook[(codes & 7).long()]
        values = torch.where((codes & 8) != 0, -values, values)
        expanded = scale.float().repeat_interleave(16, dim=-1)
        return ((values * expanded) * outer.float().reshape(-1, 1, 1)).bfloat16()
    exponent = scale.to(torch.int16) - 127
    expanded = torch.ldexp(torch.ones_like(exponent, dtype=torch.float32), exponent)
    return (weight.float() * expanded.repeat_interleave(32, dim=-1)).bfloat16()


def _dequantize_checkpoint(checkpoint, experts, device):
    """Load checkpoint pages before applying Humming's architecture-specific repacking."""
    import json

    from safetensors import safe_open
    from vllm.utils.humming import ModeloptMxfp8WeightSchema, ModeloptNvfp4WeightSchema

    checkpoint = Path(checkpoint)
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    with ExitStack() as stack:
        shards = {name: stack.enter_context(safe_open(checkpoint / name, framework="pt", device="cpu"))
                  for name in sorted(set(index.values()))}
        for layer, module in enumerate(experts):
            bank = {}
            for name, (n, k) in zip(PROJECTIONS, module.shapes, strict=True):
                prefix = f"model.llm.layers.{layer}.mlp.experts.{name}_weight"

                def read(suffix):
                    key = prefix + suffix
                    return shards[index[key]].get_tensor(key)

                weight, scale = read(""), read("_scale")
                outer = None
                if module.nvfp4:
                    outer = read("_amax") / read("_outer_scale_denominator")
                host = torch.empty((EXPERTS, n, k), dtype=torch.bfloat16,
                                   device="cpu", pin_memory=True)
                for first in range(0, EXPERTS, 8):
                    span = slice(first, first + 8)
                    w = weight[span].to(device)
                    s = scale[span].to(device)
                    scale_2 = None if outer is None else outer[span].to(device)
                    page = dequantize_projection(w, s, scale_2)
                    if first == 0:
                        source = ModeloptNvfp4WeightSchema() if module.nvfp4 else ModeloptMxfp8WeightSchema()
                        sample = {"weight": w[:1], "weight_scale": s[:1]}
                        if scale_2 is not None:
                            sample["weight_scale_2"] = scale_2[:1]
                        schema, converted = source.convert_humming(
                            tensors=sample, shape_n_stacks=[n], shape_k_stacks=[k],
                            param_dtype=torch.bfloat16, num_experts=1,
                        )
                        reference = schema.dequant_tensors(converted).bfloat16()
                        if not torch.equal(reference, page[:1]):
                            raise RuntimeError(f"BF16 dequantization mismatch at layer {layer} {name}")
                    host[span].copy_(page, non_blocking=True)
                    page.record_stream(torch.cuda.current_stream(device))
                torch.cuda.current_stream(device).synchronize()
                bank[name] = {"weight": host}
            if sum(_bytes(p["weight"][0]) for p in bank.values()) != PAGE_BYTES:
                raise RuntimeError("Unexpected BF16 expert page size")
            module.humming = None
            yield bank


@triton.jit
def _slot_gemm(X, W, Ids, Out, N: tl.constexpr, K: tl.constexpr, GROUP: tl.constexpr,
               BN: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0)
    page = tl.load(Ids + row).to(tl.int64)
    if page >= 0:
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        k = tl.arange(0, BK)
        m = tl.arange(0, 16)
        acc = tl.full((16, BN), 0., tl.float32)
        for tile in range(K // BK):
            cols = tile * BK + k
            vector = tl.load(X + (row // GROUP) * K + cols)
            a = tl.where(m[:, None] == 0, vector[None, :], 0).to(tl.bfloat16)
            b = tl.load(W + (page * N + n[:, None]) * K + cols[None, :])
            acc = tl.dot(a, tl.trans(b), acc)
        tl.store(Out + row * N + m[:, None] * N + n[None, :], acc, m[:, None] == 0)


@triton.jit
def _merge_rows(src, dst, active, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    if tl.load(active + row) >= 0:
        col = tl.program_id(1) * block + tl.arange(0, block)
        index = row * width + col
        tl.store(dst + index, tl.load(src + index, col < width, other=0), col < width)


def _slot_linear(x, weight, ids, group):
    _, n, k = weight.shape
    out = x.new_empty((ids.numel(), n))
    _slot_gemm[(ids.numel(), n // 64)](x, weight, ids, out, n, k, group, 64, 64, num_warps=4)
    return out


def _packed_indices(ids):
    return torch.where(ids.flatten() >= 0,
                       torch.arange(ids.numel(), device=ids.device, dtype=torch.int32), -1)


class ExpertPoolBackend:
    def __init__(self, experts, config, telemetry):
        self.experts = experts
        self.config = config
        self.telemetry = telemetry
        self.device = experts[0].humming.locks.device
        self.host = []
        self.banks = []
        self.contents = []
        self.descriptors = []
        self.full = []
        self.copy_stream = None
        self.pending_prefetch = None
        if config.mode == "resident_sim":
            return
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.cuda = cuda_library()
        self.copied = ct.c_int()
        self.expert_done = torch.cuda.Event()
        self.copy_done = torch.cuda.Event()
        self.prefetch_ready = torch.cuda.Event()
        self.prefetch_done = torch.cuda.Event()
        if config.mode == "humming_paged":
            self.original_configs = [m.humming.configs.copy() for m in experts]
            for module in experts:
                host = {}
                for projection, tensors in module.humming.tensors.items():
                    host[projection] = {}
                    for name, tensor in tensors.items():
                        if tensor.shape[0] != EXPERTS or not tensor.is_contiguous():
                            raise ValueError(f"Unexpected Humming layout at {projection}.{name}")
                        pages = torch.empty_like(tensor, device="cpu", pin_memory=True)
                        pages.copy_(tensor, non_blocking=True)
                        host[projection][name] = pages
                torch.cuda.current_stream(self.device).synchronize()
                self.host.append(host)
                module.humming.tensors = {}
        else:
            if config.checkpoint is None:
                raise ValueError("bf16_paged requires the local Inkling2 checkpoint directory")
            self.host = list(_dequantize_checkpoint(config.checkpoint, experts, self.device))
        self.page_bytes = [sum(_bytes(t[0]) for p in fields.values() for t in p.values())
                           for fields in self.host]
        self.reconfigure(config)

    def bank_for(self, layer):
        return int(self.config.mode == "humming_paged" and layer >= 20)

    def reconfigure(self, config):
        if config.mode != self.config.mode:
            raise ValueError("Create a new backend to change execution mode")
        self.config = config
        if config.mode == "resident_sim":
            return
        torch.cuda.synchronize(self.device)
        if config.mode == "humming_paged":
            for module in self.experts:
                module.humming.tensors = {}
        self.banks.clear()
        self.full.clear()
        self.contents.clear()
        self.descriptors.clear()
        if config.policy == "Resident":
            for fields in self.host:
                self.full.append({p: {name: value.to(self.device, non_blocking=True)
                                      for name, value in tensors.items()}
                                  for p, tensors in fields.items()})
            if config.mode == "humming_paged":
                self._bind_humming()
            return
        templates = (0, 20) if config.mode == "humming_paged" else (0,)
        for layer, capacity in zip(templates, config.slot_counts, strict=True):
            self.banks.append({p: {name: torch.empty((capacity, *t.shape[1:]), dtype=t.dtype,
                                                    device=self.device)
                                   for name, t in fields.items()}
                               for p, fields in self.host[layer].items()})
            self.contents.append(np.full(capacity, -1, np.int32))
        for layer, host in enumerate(self.host):
            bank = self.banks[self.bank_for(layer)]
            fields = []
            for projection, tensors in host.items():
                for name, source in tensors.items():
                    dest = bank[projection][name]
                    if source.shape[1:] != dest.shape[1:] or source.dtype != dest.dtype:
                        raise ValueError(f"Incompatible physical pool at layer {layer} {projection}.{name}")
                    fields.append(PageTensor(source.data_ptr(), dest.data_ptr(),
                                             source.stride(0) * source.element_size(),
                                             dest.stride(0) * dest.element_size(), _bytes(source[0])))
            self.descriptors.append((PageTensor * len(fields))(*fields))
        if config.mode == "humming_paged":
            self._bind_humming()
        total = sum(_bytes(t) for bank in self.banks for p in bank.values() for t in p.values())
        expected = sum(self.page_bytes[layer] * capacity for layer, capacity in
                       zip(templates, config.slot_counts, strict=True))
        if total != expected or sum(config.slot_counts) != 24 * config.c:
            raise RuntimeError("Expert pool allocation exceeded the fixed slot budget")
        for i, layer in enumerate(templates):
            label = ("NVFP4", "MXFP8")[i] if len(templates) == 2 else "BF16"
            logger.info("%s expert page bytes=%d slots=%d", label, self.page_bytes[layer], config.slot_counts[i])
        logger.info("Expert pool bytes=%d", total)

    def _bind_humming(self):
        for layer, module in enumerate(self.experts):
            humming = module.humming
            bank = self.bank_for(layer)
            count = EXPERTS if self.full else self.config.slot_counts[bank]
            humming.num_experts = count
            humming.tensors = self.full[layer] if self.full else self.banks[bank]
            humming.configs = {name: replace(source, num_experts=count)
                               for name, source in self.original_configs[layer].items()}

    def reset_cache(self):
        if self.pending_prefetch is not None:
            self.pending_prefetch.synchronize()
            self.pending_prefetch = None
        for bank in self.contents:
            bank.fill(-1)

    def wait_prefetch(self):
        """Fence a separately accounted speculative copy before consuming its slots."""
        if self.pending_prefetch is not None:
            self.telemetry.copy_wait(torch.cuda.current_stream(self.device), self.pending_prefetch, 0, 0)
            self.pending_prefetch = None

    def prefetch(self, layer, actions):
        """Copy into reserved in-budget slots, overlapping subsequent attention work."""
        if not len(actions):
            return
        start = time.perf_counter()
        actions = np.ascontiguousarray(actions, dtype=np.int32)
        contents = self.contents[self.bank_for(layer)]
        fields = self.descriptors[layer]
        compute = torch.cuda.current_stream(self.device)
        self.prefetch_ready.record(compute)
        self.copy_stream.wait_event(self.prefetch_ready)
        check_cuda(self.cuda.paged_copy_pages(
            fields, len(fields), actions.ctypes.data, len(actions), layer,
            contents.ctypes.data, len(contents), self.copy_stream.cuda_stream, ct.byref(self.copied),
        ), "prefetching expert pages")
        count = self.copied.value
        if count:
            self.prefetch_done.record(self.copy_stream)
            self.pending_prefetch = self.prefetch_done
            if self.telemetry.current is not None:
                self.telemetry.current.transfers += count
                self.telemetry.current.bytes += count * self.page_bytes[layer]
        self.telemetry.host(time.perf_counter() - start, phase="copy_submit")

    def copy(self, layer, actions):
        if not len(actions):
            return
        start = time.perf_counter()
        actions = np.ascontiguousarray(actions, dtype=np.int32)
        contents = self.contents[self.bank_for(layer)]
        fields = self.descriptors[layer]
        compute = torch.cuda.current_stream(self.device)
        self.expert_done.record(compute)
        self.copy_stream.wait_event(self.expert_done)
        check_cuda(self.cuda.paged_copy_pages(
            fields, len(fields), actions.ctypes.data, len(actions), layer,
            contents.ctypes.data, len(contents), self.copy_stream.cuda_stream, ct.byref(self.copied),
        ), "copying expert pages")
        count = self.copied.value
        if count:
            self.copy_done.record(self.copy_stream)
            self.telemetry.copy_wait(compute, self.copy_done, count, count * self.page_bytes[layer])
        self.telemetry.host(time.perf_counter() - start, phase="copy_submit")

    def rows(self, layer, x, ids, weights, src):
        module = self.experts[layer]
        if self.config.mode != "bf16_paged":
            humming = module.humming
            return humming(x, ids, weights, src, humming.num_experts, module.gate_cap, module.up_cap)
        from vllm.models.inkling2.nvidia.ops.moe_sm90 import swiglu

        bank = self.full[layer] if self.full else self.banks[0]
        up = _slot_linear(x, bank["w13"]["weight"], ids, ids.shape[1])
        activated = swiglu(up, weights, src, module.gate_cap, module.up_cap)
        return _slot_linear(activated, bank["w2"]["weight"], ids, 1)

    def _run_waves(self, layer, x, waves, weights):
        down = None
        for slots, actions in waves:
            self.copy(layer, actions)
            ids = torch.from_numpy(slots).to(x.device, non_blocking=True)
            src = _packed_indices(ids)
            rows = self.rows(layer, x, ids, weights, src)
            if down is None:
                down = rows
            else:
                _merge_rows[(ids.numel(), triton.cdiv(x.size(1), 256))](rows, down, src, x.size(1), 256)
        if down is None:
            down = x.new_empty((weights.numel(), x.size(1)))
        return down

    def decode(self, layer, x, waves, weights):
        return self._run_waves(layer, x, ((w.slots, w.actions) for w in waves), weights)

    def prefill(self, layer, x, selected, weights):
        bank = self.bank_for(layer)
        capacity = self.config.slot_counts[bank]
        waves = []
        for ids in expert_waves(selected, capacity):
            active = np.unique(ids[ids >= 0])
            slots = np.full(EXPERTS + 1, -1, dtype=np.int32)
            slots[active] = np.arange(len(active), dtype=np.int32)
            actions = np.column_stack((active, slots[active]))
            waves.append((slots[ids], actions))
        return self._run_waves(layer, x, waves, weights)

    def seed(self, snapshot):
        for layer, slots in enumerate(snapshot):
            experts = np.flatnonzero(slots >= 0)
            if len(experts):
                self.copy(layer, np.column_stack((experts, slots[experts])))
