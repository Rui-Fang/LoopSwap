"""vLLM V1 runner and breakable CUDA graph integration for Inkling2 on Hopper."""

from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import json
import logging
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import triton
import triton.language as tl

from ..core.schedule import VISITS
from .cuda_io import check_cuda, cuda_library
from .expert_pool import ExpertPoolBackend, _packed_indices, dispatch_phase
from .markov_bridge import OEA, MarkovSimulator
from .routing_policies import EXTRA_POLICIES, EXPERTS, LAYERS, PACKET_STRIDE, SKIPPING, TOPK, PagingConfig, RoutingCoordinator, plan_mixed_groups

logger = logging.getLogger(__name__)
VISIT_INDEX = {pair: j for j, pair in enumerate(VISITS)}
PCIE_GBPS = {"Gen4": 24, "Gen3": 12, "Edge": 8}


@dataclass(slots=True)
class Step:
    phase: str
    tokens: int
    start: torch.cuda.Event
    end: torch.cuda.Event
    misses: int = 0
    transfers: int = 0
    bytes: int = 0
    host_seconds: float = 0.
    readback_seconds: float = 0.
    copy_submit_seconds: float = 0.
    waits: list | None = None


class PagingTelemetry:
    def __init__(self, enabled):
        self.enabled = enabled
        self.current = None
        self.steps = []
        self.simulator = None
        self._event_pool = []
        self._event_cursor = 0

    def _next_event(self):
        idx = self._event_cursor
        self._event_cursor = idx + 1
        if idx < len(self._event_pool):
            return self._event_pool[idx]
        ev = torch.cuda.Event(enable_timing=True)
        self._event_pool.append(ev)
        return ev

    def begin(self, phase, tokens):
        if self.enabled:
            start = self._next_event()
            end = self._next_event()
            start.record()
            self.current = Step(phase, tokens, start, end, waits=[])

    def end(self):
        if self.current is not None:
            self.current.end.record()
            self.steps.append(self.current)
            self.current = None

    def host(self, seconds, *, phase="planner"):
        step = self.current
        if step is None:
            return
        if phase == "readback":
            step.readback_seconds += seconds
        else:
            step.host_seconds += seconds
            if phase == "copy_submit":
                step.copy_submit_seconds += seconds

    def copy_wait(self, compute, ready, count, size):
        step = self.current
        if step is None:
            compute.wait_event(ready)
            return
        start = self._next_event()
        end = self._next_event()
        start.record(compute)
        compute.wait_event(ready)
        end.record(compute)
        step.transfers += count
        step.bytes += size
        step.waits.append((start, end))

    def reset(self):
        self.steps.clear()
        self.current = None
        self._event_cursor = 0

    @staticmethod
    def _rates(tokens, steps, milliseconds, misses, transfers, size, stall_ms, host_ms,
               readback_ms=0., copy_submit_ms=0.):
        denominator = max(1, tokens)
        if stall_ms is None:
            unhidden_stall = None
            pcie_proj = None
        else:
            compute_ms = max(0., milliseconds - stall_ms)
            unhidden_stall = stall_ms / denominator
            pcie_proj = {
                label: {
                    "transfer_ms_per_token": size / (bandwidth * 1e6 * denominator),
                    "tokens_per_second": 1000 * tokens / (compute_ms + size / (bandwidth * 1e6))
                    if compute_ms or size else 0.,
                } for label, bandwidth in PCIE_GBPS.items()
            }
        return {
            "tokens": tokens,
            "steps": steps,
            "tokens_per_second": 1000 * tokens / milliseconds if milliseconds else 0.,
            "ms_per_step": milliseconds / max(1, steps),
            "demand_misses_per_token": misses / denominator,
            "transfers_per_token": transfers / denominator,
            "h2d_mb_per_token": size / (1e6 * denominator),
            "unhidden_stall_ms_per_token": unhidden_stall,
            "host_control_ms_per_token": host_ms / denominator,
            "planner_ms_per_token": (host_ms - copy_submit_ms) / denominator,
            "readback_wait_ms_per_token": readback_ms / denominator,
            "copy_submit_ms_per_token": copy_submit_ms / denominator,
            "pcie_projection": pcie_proj,
        }

    def report(self):
        if self.steps:
            self.steps[-1].end.synchronize()
        rows = []
        for step in self.steps:
            rows.append((step.phase, step.tokens, 1, step.start.elapsed_time(step.end),
                         step.misses, step.transfers, step.bytes,
                         sum(start.elapsed_time(end) for start, end in step.waits),
                         step.host_seconds * 1000, step.readback_seconds * 1000,
                         step.copy_submit_seconds * 1000))
        result = {
            phase: self._rates(*(sum(row[i] for row in rows if row[0] == phase)
                                 for i in range(1, 11))) for phase in ("prefill", "decode")
        } | {"per_step": [dict(phase=row[0], **self._rates(*row[1:])) for row in rows]}
        if self.simulator is not None:
            _, counters = self.simulator.inspect()
            if counters.shape[1] >= 5 and int(counters[:, 4].max()) > 0:
                raise RuntimeError(
                    f"OOC_SINGLE_WAVE: single-graph kernel overflowed bank capacity "
                    f"(active_experts={int(counters[:, 4].max())})"
                )
            prefill_m = int(counters[:, 1].sum())
            decode_m = int((counters[:, 0] - counters[:, 1]).sum())
            for phase, count in (("prefill", prefill_m), ("decode", decode_m)):
                result[phase]["demand_misses_per_token"] = count / max(1, result[phase]["tokens"])
            if getattr(self.simulator, "is_single_graph", False) and counters.shape[1] >= 4:
                dec_toks = max(1, result["decode"]["tokens"])
                dec_bytes = int(counters[:, 3].sum())
                result["decode"]["transfers_per_token"] = decode_m / dec_toks
                result["decode"]["h2d_mb_per_token"] = dec_bytes / (1e6 * dec_toks)
                result["decode"]["unhidden_stall_ms_per_token"] = None
                result["decode"]["pcie_projection"] = None
            for row in result["per_step"]:
                row["demand_misses_per_token"] = None
        return result


@dataclass(slots=True)
class BatchLayout:
    phase: str
    tokens: int
    groups: tuple
    all_rows: tuple
    members: np.ndarray
    prefill_groups: tuple = ()
    prefill_spans: tuple = ()

    @classmethod
    def from_input_batch(cls, batch, lanes, config):
        phase = dispatch_phase(batch.num_tokens, config.physical_batch,
                               prefill=bool(batch.has_prefill))
        rows = [[] for _ in range(config.num_groups)]
        all_rows = [[] for _ in range(config.num_groups)]
        prefill_rows = [[] for _ in range(config.num_groups)]
        prefill_spans = []
        for i, request in enumerate(batch.req_ids):
            begin, end = map(int, batch.query_start_loc_np[i:i + 2])
            lane = lanes[request]
            if phase == "decode" and end != begin + 1:
                raise ValueError("Paging supports one decode token per request per step")
            is_prefill = bool(batch.is_prefilling_np[i]) if batch.has_prefill else False
            if not is_prefill and end != begin + 1:
                raise ValueError("Paging supports one decode token per request per step")
            if is_prefill:
                prefill_spans.append((begin, end))
                complete = (batch.num_computed_prefill_tokens_np[i] + end - begin
                            == batch.prefill_len_np[i])
                if complete:
                    prefill_rows[lane // config.logical_batch].append((lane, end - 1))
            else:
                rows[lane // config.logical_batch].append((lane, end - 1))
            all_rows[lane // config.logical_batch].extend(range(begin, end))
        tails = tuple(np.array([row for _, row in sorted(group)], dtype=np.intp) for group in rows)
        members = np.full((config.num_groups, max(4, config.logical_batch)), -1, np.int32)
        for i, group in enumerate(tails):
            members[i, :len(group)] = group
        prefill = tuple(np.array([row for _, row in sorted(group)], dtype=np.intp)
                        for group in prefill_rows)
        if batch.has_prefill and any(len(group) for group in tails):
            phase = "mixed"
        return cls(phase, batch.num_tokens, prefill if phase == "prefill" else tails, tuple(tuple(group) for group in all_rows if group),
                   members, prefill, tuple(prefill_spans))


def _scores(x, gate):
    from vllm.models.inkling2.nvidia.ops.linear import linear_k_groups
    from vllm.models.inkling2.nvidia.ops.moe import _selection_keys

    logits = linear_k_groups(x.contiguous(), gate.weight)
    scores = torch.empty_like(logits)
    _score_kernel(_selection_keys)[(x.size(0),)](logits, gate.bias, scores, num_warps=4)
    return logits, scores


@lru_cache(maxsize=1)
def _score_kernel(selection_keys):
    @triton.jit
    def kernel(Logits, Bias, Scores):
        row = tl.program_id(0)
        e = tl.arange(0, 128)
        logits = tl.load(Logits + row * 128 + e)
        bias = tl.load(Bias + e)
        keys = selection_keys(logits, bias, e, 128)
        encoded = (keys >> 16).to(tl.uint32)
        bits = encoded ^ tl.where(encoded & 0x80000000 != 0, 0x80000000, 0xFFFFFFFF)
        tl.store(Scores + row * 128 + e, bits.to(tl.float32, bitcast=True))

    return kernel


def _normalize_weights(logits, ids, scale, out=None):
    from vllm.models.inkling2.nvidia.ops.moe import _log_sigmoid, _routing_weights

    weights = torch.empty_like(ids, dtype=torch.float32) if out is None else out
    kernel = _weight_kernel(_log_sigmoid, _routing_weights)
    kernel[(ids.shape[0],)](logits, ids, weights, scale, num_warps=1)
    return weights.flatten()


@lru_cache(maxsize=1)
def _weight_kernel(log_sigmoid, routing_weights):
    @triton.jit
    def kernel(Logits, Ids, Out, scale):
        row = tl.program_id(0)
        rank = tl.arange(0, 8)
        ids = tl.load(Ids + row * 8 + rank)
        logits = tl.load(Logits + row * 128 + ids, ids >= 0, other=0)
        log_probs = tl.where(ids >= 0, log_sigmoid(logits), float("-inf"))
        log_probs = tl.where(tl.max(log_probs) == float("-inf"), 0., log_probs)
        weights = routing_weights(log_probs[None, :], scale, 8)
        tl.store(Out + row * 8 + rank, tl.where(ids >= 0, tl.reshape(weights, (8,)), 0.))

    return kernel


@lru_cache(maxsize=1)
def _route_packet_kernel():
    from vllm.models.inkling2.nvidia.ops.moe import (
        _group_sum, _key_values, _log_sigmoid, _routing_weights, _selection_keys,
    )

    @triton.jit
    def kernel(Partials, Bias, Packet, Logits, Ids, Weights, Src, Turn, Roll, Delayed,
               scale, count, T: tl.constexpr, GROUPS: tl.constexpr, STRIDE: tl.constexpr,
               TURN: tl.constexpr, ROLL: tl.constexpr, DELAYED: tl.constexpr,
               HOST_LOGITS: tl.constexpr, OEA_MASS: tl.constexpr):
        row = tl.program_id(0) + tl.arange(0, 1)
        e = tl.arange(0, 128)[None, :]
        ranks = tl.arange(0, 8)[None, :]
        z = _group_sum(Partials, row[:, None], e, e < 128, T, 128, GROUPS)
        keys = _selection_keys(z, tl.load(Bias + e), e, 128)
        best = tl.topk(keys, 8)
        ids = 128 - (best & 0xFFFF).to(tl.int32)
        gains = _routing_weights(_log_sigmoid(_key_values(z, keys, best)), scale, 8)
        encoded = (keys >> 16).to(tl.uint32)
        bits = encoded ^ tl.where(encoded & 0x80000000 != 0, 0x80000000, 0xFFFFFFFF)
        scores = bits.to(tl.float32, bitcast=True)
        offset = row[:, None] * STRIDE
        route_row = row[:, None] * 8 + ranks
        ids = tl.where(row[:, None] < count, ids, -1)
        tl.store(Packet + offset + ranks, ids.to(tl.float32, bitcast=True))
        tl.store(Packet + offset + 8 + e, scores)
        tl.store(Logits + row[:, None] * 128 + e, z)
        tl.store(Ids + route_row, ids)
        tl.store(Weights + route_row, gains)
        tl.store(Src + route_row, tl.where(ids >= 0, route_row, -1))
        if TURN:
            forecast = tl.arange(0, 2048)[None, :]
            values = tl.load(Turn + row[:, None] * 1536 + forecast, forecast < 1536, other=0.)
            tl.store(Packet + offset + TURN + forecast, values, forecast < 1536)
        if ROLL:
            tl.store(Packet + offset + ROLL + e, tl.load(Roll + row[:, None] * 128 + e))
        if DELAYED:
            tl.store(Packet + offset + DELAYED + e, tl.load(Delayed + row[:, None] * 128 + e))
        if OEA_MASS:
            tl.store(Packet + offset + HOST_LOGITS + ranks, gains)
        elif HOST_LOGITS:
            tl.store(Packet + offset + HOST_LOGITS + e, z)

    return kernel


class DecodeStaging:
    """Fixed-address GPU and pinned host buffers reused after each causal readback."""

    def __init__(self, capacity, device):
        self.packet = torch.empty(capacity * PACKET_STRIDE, device=device, dtype=torch.float32)
        self.host_packet = torch.empty_like(self.packet, device="cpu", pin_memory=True)
        self.packet_array = self.host_packet.numpy()
        self.logits = torch.empty((capacity, EXPERTS), device=device, dtype=torch.float32)
        self.ids = torch.empty((capacity, TOPK), device=device, dtype=torch.int32)
        self.weights = torch.empty(capacity * TOPK, device=device, dtype=torch.float32)
        self.src = torch.empty(capacity * TOPK, device=device, dtype=torch.int32)
        self.slots = torch.empty_like(self.ids)
        self.host_ids = torch.empty_like(self.ids, device="cpu", pin_memory=True)
        self.host_slots = torch.empty_like(self.slots, device="cpu", pin_memory=True)
        self.actions = np.empty((max(256, capacity * TOPK), 2), np.int32)
        self.selected = self.host_ids.numpy()
        self.planned_slots = self.host_slots.numpy()
        self.ready = torch.cuda.Event()
        self.ready.record(torch.cuda.current_stream(device))
        self.cuda = cuda_library()

    def pack(self, x, gate, tokens, forecasts, host_logits, *, oea_mass=False):
        from vllm.models.inkling2.nvidia.ops.linear import k_group_partials

        stride = TOPK + EXPERTS
        offsets = []
        for data, words in zip((*forecasts, host_logits or oea_mass),
                               (12 * EXPERTS, EXPERTS, EXPERTS, TOPK if oea_mass else EXPERTS),
                               strict=True):
            offsets.append(stride if data is not None and data is not False else 0)
            stride += words if offsets[-1] else 0
        partials = k_group_partials(x, gate.weight)
        _route_packet_kernel()[(len(x),)](
            partials, gate.bias, self.packet, self.logits, self.ids, self.weights, self.src,
            *forecasts, gate.route_scale, tokens, len(x), partials.shape[0], stride, *offsets, oea_mass,
            num_warps=4,
        )
        return stride, offsets

    def read(self, rows, stride, stream):
        count = rows * stride
        check_cuda(self.cuda.paged_read_packet(
            self.host_packet.data_ptr(), self.packet.data_ptr(), count * 4,
            stream.cuda_stream, self.ready.cuda_event,
        ), "reading routing packet")
        return self.packet_array[:count].reshape(rows, stride)


class ResidentStaging(DecodeStaging):
    """GPU buffers only; the inherited pack operation never touches host memory."""

    def __init__(self, capacity, device):
        self.packet = torch.empty(capacity * PACKET_STRIDE, device=device, dtype=torch.float32)
        self.logits = torch.empty((capacity, EXPERTS), device=device, dtype=torch.float32)
        self.ids = torch.empty((capacity, TOPK), device=device, dtype=torch.int32)
        self.weights = torch.empty(capacity * TOPK, device=device, dtype=torch.float32)
        self.src = torch.empty(capacity * TOPK, device=device, dtype=torch.int32)


class NativeLookahead:
    """Read the model's live restart bank and reuse its MLP MessageGate."""

    def __init__(self, text):
        self.text = text
        self.inputs = None
        self.mix = None
        self.reads = {}
        self.messages = {}
        self.delayed = None

    @staticmethod
    def read(mix, query):
        from vllm.models.inkling2.nvidia.ops.attn_res import attn_res

        stack, last, attn_out, _, _ = mix
        return attn_res(stack, attn_out if last is None else last,
                        None if last is None else attn_out, query, None, 0., True)

    def forecast(self, layer_id, dest):
        layer = self.text.layers[layer_id]
        norm = layer.mlp_norm
        hidden = layer.blend(slice(3, 4), dest, self.messages[layer_id], norm.weight, norm.eps)[0]
        return _scores(hidden, layer.mlp.gate)[1]

    def visit(self, j, bank, mix):
        from vllm.models.inkling2.nvidia.ops.attn_res import attn_res

        layer, phase = VISITS[j]
        turn = roll = delayed = None
        if j == 0:
            self.reads.clear()
            self.messages.clear()
            self.delayed = None
        if j in (18, 30):
            self.messages = {
                i: attn_res(bank[:1], bank[1], None, self.text.message_queries[i - 6, 3:4],
                            None, 0., True) for i in range(6, 18)
            }
            turn = torch.stack([self.forecast(i, self.reads[i]) for i in range(6, 18)], dim=1)
            delayed = self.forecast(6, self.delayed)
        if 6 <= layer < 18 and phase < 2:
            self.reads[layer] = mix[4] if phase else self.read(mix, mix[3])
        if 18 <= j < 41 and j != 29:
            target = VISITS[j + 1][0]
            roll = self.forecast(target, self.read(mix, self.text.attn_res.mlp_queries[target]))
        if j in (17, 29):
            self.delayed = self.read(mix, self.text.attn_res.mlp_queries[6])
        return turn, roll, delayed

    def attach(self):
        original = self.text._run_layer

        def run_layer(i, pass_idx, stack, num_blocks, inputs, bank, *args, **kwargs):
            self.inputs, self.mix = bank, None
            return original(i, pass_idx, stack, num_blocks, inputs, bank, *args, **kwargs)

        self.text._run_layer = run_layer
        for layer in self.text.layers:
            self._attach_mix(layer.attn_sconv)

    def _attach_mix(self, conv):
        original = conv.conv_mix

        def mix(x, positions, out, stack, last, queries, norm, *args, **kwargs):
            result = original(x, positions, out, stack, last, queries, norm, *args, **kwargs)
            self.mix = (stack, last, out, queries, result)
            return result

        conv.conv_mix = mix


class PagedInkling2MoE(nn.Module):
    def __init__(self, native, runtime, layer):
        super().__init__()
        self.native = native
        self.runtime = runtime
        self.layer = layer

    @property
    def gate(self):
        return self.native.gate

    @property
    def experts(self):
        return self.native.experts

    @property
    def routing_captures(self):
        return self.native.routing_captures

    def routed_expert_ids(self, x):
        return self.native.routed_expert_ids(x)

    def forward(self, x, reduce=True, push=None, lora=None, pass_idx=0):
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

        if not reduce or push is not None or lora is not None:
            raise ValueError("Expert paging requires single-rank, reduced, unadapted Inkling2")
        if self.runtime.native_direct:
            return self.native(x, reduce=reduce, push=push, lora=lora, pass_idx=pass_idx)
        j = VISIT_INDEX[self.layer, pass_idx]
        lookahead = self.runtime.lookahead
        bank, mix = lookahead.inputs, lookahead.mix
        if self.runtime.gpu_sim is not None:
            # Physical prefill runs host waves and cannot be captured.
            capture = BreakableCUDAGraphCapture.current()
            host_prefill = (self.runtime.config.single_graph and self.runtime.config.policy != "Resident"
                            and self.runtime.layout is not None and self.runtime.layout.phase == "prefill")
            if (self.runtime.record_routes or host_prefill) and capture is not None:
                out = torch.empty_like(x)

                def trace_visit():
                    if BreakableCUDAGraphCapture.current() is None:
                        out.copy_(self.runtime.execute_gpu(self, x, j, pass_idx, bank, mix))

                capture.add_eager(trace_visit)
                return out
            return self.runtime.execute_gpu(self, x, j, pass_idx, bank, mix)
        capture = BreakableCUDAGraphCapture.current()
        if capture is None:
            return self.runtime.execute(self, x, j, pass_idx, bank, mix)
        prepared = None
        layout = self.runtime.layout
        if (layout is not None and layout.phase == "decode"
                and self.runtime.uses_decode_packet):
            # The native router and MessageGate run before the eager break.
            # Subsequent graph replays fill the same staging buffers.
            prepared = self.runtime._prepare_decode(self, x.contiguous(), j, bank, mix)
        out = torch.empty_like(x)

        def execute():
            # Startup records addresses. Real input tensors are populated by graph replay.
            if BreakableCUDAGraphCapture.current() is None:
                if prepared is None:
                    out.copy_(self.runtime.execute(self, x, j, pass_idx, bank, mix))
                else:
                    out.copy_(self.runtime._execute_decode(self, j, pass_idx, prepared))

        capture.add_eager(execute)
        return out


class PagingRuntime:
    def __init__(self, runner, text, config):
        import vllm.envs as envs

        self.runner, self.text = runner, text
        self.experts = [layer.mlp.experts for layer in text.layers]
        self.bias = [layer.mlp.gate.bias.detach().cpu().numpy() for layer in text.layers]
        self.config = config
        self.telemetry = PagingTelemetry(config.telemetry)
        self.coordinator = RoutingCoordinator(config)
        self.prefill_misses = np.zeros(config.num_groups, np.int64)
        self.group_tokens = np.zeros(config.num_groups, np.int64)
        self.backend = ExpertPoolBackend(self.experts, config, self.telemetry)
        self.gpu_sim = None
        self.resident_staging = None
        self._create_gpu_sim()
        self.lookahead = NativeLookahead(text)
        self.layout = None
        self.staging = {}
        self.operator_rows = ()
        self.batch_invariant = bool(envs.VLLM_BATCH_INVARIANT)
        self.native_direct = False
        self.require_complete_prefill = False
        self.require_group_prefill = False
        self.lanes = {}
        self.calibration = None
        self.record_routes = False
        self.routes = []
        self.additional_partial = None
        self.lookahead.attach()
        self._attach_additional_features()
        self._attach_attn_res()
        if not self.batch_invariant:
            self._attach_attention_linear()
        for i, layer in enumerate(text.layers):
            layer.mlp = PagedInkling2MoE(layer.mlp, self, i)
            self._attach_attention(layer.attn)
            if i in text.loop_core and not self.batch_invariant:
                self._attach_blend(layer)
        self._attach_runner()
        if (config.policy in EXTRA_POLICIES or config.prefetch_pmax) and config.mode != "resident_sim":
            self.coordinator.page_bytes = self.backend.page_bytes

    def _attach_additional_features(self):
        native = self.text._run_layer

        def run_layer(i, pass_idx, stack, num_blocks, *args, **kwargs):
            if self.config.policy == "Pre-gated MoE":
                self.additional_partial = stack[num_blocks].clone()
            return native(i, pass_idx, stack, num_blocks, *args, **kwargs)

        self.text._run_layer = run_layer

    @torch.inference_mode()
    def reconfigure(self, config):
        if config.mode != self.config.mode and self.config.mode == "bf16_paged":
            raise ValueError("Switching away from dequantized experts requires a model reload")
        coordinator = RoutingCoordinator(config)
        try:
            if config.mode != self.config.mode:
                if self.config.mode == "humming_paged":
                    self.backend.reconfigure(replace(self.config, policy="Resident", eviction="auto", prefetch_pmax=0, audit_dual=False))
                self.backend = ExpertPoolBackend(self.experts, config, self.telemetry)
            elif (config.c, config.policy == "Resident") != (self.config.c, self.config.policy == "Resident"):
                self.backend.reconfigure(config)
            else:
                self.backend.config = config
            self.coordinator.close()
            self.coordinator = coordinator
            self.config = config
            if self.gpu_sim is not None or config.mode == "resident_sim" or config.single_graph:
                # Graphs retain state pointers and scalar routing parameters.
                wrapper = self.runner.cudagraph_manager.breakable_cg_runner
                wrapper.clear_graphs()
                wrapper.graph_pool = torch.cuda.graph_pool_handle()
                self._create_gpu_sim()
            if (config.policy in EXTRA_POLICIES or config.prefetch_pmax) and config.mode != "resident_sim":
                self.coordinator.page_bytes = self.backend.page_bytes
            self.telemetry.enabled = config.telemetry
            self.reset_cache()
        except Exception:
            if self.coordinator is not coordinator:
                coordinator.close()
            raise

    def reset_cache(self):
        self.coordinator.reset_cache()
        if self.gpu_sim is not None:
            self.gpu_sim.reset_cache()
        self.prefill_misses = np.zeros(self.config.num_groups, np.int64)
        self.group_tokens = np.zeros(self.config.num_groups, np.int64)
        self.backend.reset_cache()
        self.lanes.clear()
        self.routes.clear()
        self.telemetry.reset()

    def reset_group(self, group):
        if self.config.mode != "resident_sim":
            raise ValueError("Group refill requires resident_sim")
        if self.gpu_sim is not None:
            self.gpu_sim.reset_group(group)
        else:
            self.coordinator.reset_group(group)
        self.prefill_misses[group] = 0
        self.group_tokens[group] = 0
        self.lanes = {request: lane for request, lane in self.lanes.items()
                      if lane // self.config.logical_batch != group}

    def group_misses(self, group):
        if self.gpu_sim is not None:
            return self.gpu_sim.group_misses(group)
        return int(self.coordinator.groups[group].misses - self.prefill_misses[group])

    def cache_report(self):
        """Materialize state only at an explicit diagnostic/checkpoint boundary."""
        if self.gpu_sim is not None:
            locations, counters = self.gpu_sim.inspect()
            return locations, counters[:, 0]
        return (np.stack([group.snapshot() for group in self.coordinator.groups]),
                np.array([group.misses for group in self.coordinator.groups]))

    def read_routes(self):
        if self.gpu_sim is None:
            return tuple(self.routes)
        result = []
        for j, ids, groups in self.routes:
            host = ids.cpu().numpy()
            result.append((j, tuple(host[rows].copy() for rows in groups)))
        return tuple(result)

    def _create_gpu_sim(self):
        from .gpu_sim import GPUSimulator, POLICIES

        self.gpu_sim = None
        self.telemetry.simulator = None
        if self.config.single_graph:
            from .single_graph import SingleGraphPhysicalSimulator, SingleGraphResidentSimulator

            self.gpu_sim = SingleGraphPhysicalSimulator.from_runtime(self)
            self.telemetry.simulator = None if isinstance(self.gpu_sim, SingleGraphResidentSimulator) else self.gpu_sim
            return
        if self.config.cuda_markov:
            self.gpu_sim = MarkovSimulator(self.config, self.backend.device)
        elif (self.config.mode == "resident_sim" and self.config.policy in POLICIES
                and self.config.online_weights is None and not self.config.audit_dual and self.config.eviction != "loopswap_ema"):
            self.gpu_sim = GPUSimulator(self.config, self.coordinator, self.backend.device)
        if self.gpu_sim is not None:
            logger.info("GPU resident simulator: policy=%s groups=%d state/history=%.1f MiB",
                        self.config.policy, self.config.num_groups,
                        self.gpu_sim.allocated_bytes/1024**2)
            if self.resident_staging is None:
                capacity = self.runner.vllm_config.scheduler_config.max_num_batched_tokens
                self.resident_staging = ResidentStaging(capacity, self.backend.device)
        self.telemetry.simulator = self.gpu_sim

    def execute_gpu(self, moe, x, j, pass_idx, bank, mix):
        if getattr(self.gpu_sim, "is_single_graph", False):
            from .single_graph import execute_single_graph

            return execute_single_graph(self, moe, x, j, pass_idx)
        from vllm.models.inkling2.nvidia.ops.moe import combine

        layout = self.layout
        if layout is None:
            return moe.native(x, pass_idx=pass_idx)
        x = x.contiguous()
        staging = self.resident_staging
        if len(x) > len(staging.ids):
            raise ValueError("Scheduled rows exceed the fixed GPU simulator buffers")
        forecasts = (self.lookahead.visit(j, bank, mix)
                     if self.gpu_sim.tracks_history and self.config.uses_renewal
                     and layout.phase != "prefill" else (None, None, None))
        stride, offsets = staging.pack(x, moe.gate, layout.tokens, forecasts, self.needs_host_logits,
                                       oea_mass=self.config.policy in OEA)
        packet = staging.packet[:len(x)*stride].view(len(x), stride)
        ids = staging.ids[:len(x)]
        self.gpu_sim.visit(j, packet, ids, offsets, bias=moe.gate.bias)
        weights = staging.weights[:len(x)*TOPK]
        if self.config.policy != "MoE-CORE":
            weights = _normalize_weights(staging.logits[:len(x)], ids, moe.gate.route_scale)
        src = _packed_indices(ids)
        if self.record_routes:
            self.routes.append((j, ids.clone(), tuple(rows.copy() for rows in layout.groups)))
        capture = moe.routing_captures[pass_idx].capture_fn
        if capture is not None:
            capture(ids)
        down = self._resident_rows(moe.layer, x, ids, weights, src)
        return combine(down, src, TOPK, x.dtype)

    @property
    def uses_decode_packet(self):
        return self.config.policy not in ("Resident", "B0a")

    @property
    def needs_host_logits(self):
        if self.config.unbiased_score or self.config.probe_logits:
            return True
        return self.config.policy in ("MoCCE", "AdapMoE", "Drop-Miss") and bool(self.config.strength)

    def _by_logical_group(self, run, tensors, axis, out=None):
        if not self.operator_rows:
            return run(*tensors, out=out)
        for rows in self.operator_rows:
            if isinstance(rows, slice):
                offset, count = rows.start, rows.stop - rows.start
                inputs = (t.narrow(axis, offset, count) for t in tensors)
            else:
                inputs = (t.index_select(axis, rows) for t in tensors)
            part = run(*inputs, out=None)
            if out is None:
                shape = list(part.shape)
                shape[axis] = tensors[0].shape[axis]
                out = part.new_empty(shape)
            if isinstance(rows, slice):
                out.narrow(axis, offset, count).copy_(part)
            else:
                out.index_copy_(axis, rows, part)
        if self.layout.tokens < out.shape[axis]:
            out.narrow(axis, self.layout.tokens, out.shape[axis] - self.layout.tokens).zero_()
        return out

    def _attach_attention_linear(self):
        from vllm.models.inkling2.nvidia import attention

        native = attention.linear

        def linear(x, weight, out=None):
            def project(hidden, out):
                return native(hidden, weight, out)

            return self._by_logical_group(project, (x,), 0, out)

        attention.linear = linear

    def _attach_attn_res(self):
        from vllm.models.inkling2.nvidia import loop, model
        from vllm.models.inkling2.nvidia.ops import attn_res as ops
        from .sm90_compat import attn_res_row

        native = ops.attn_res

        def dispatch(stack, last, addend, queries, norm, norm_eps, normalize, eps=1e-6):
            layout = self.layout
            if (layout is None or self.config.num_groups == 1 or len(last) * len(queries) <= 256):
                return native(stack, last, addend, queries, norm, norm_eps, normalize, eps)
            use_row = [len(rows) * len(queries) <= 256 for rows in layout.all_rows]
            if all(use_row):
                # Preserve the logical groups' reduction in one packed launch.
                return attn_res_row(stack, last, addend, queries, norm, norm_eps, normalize, eps)
            if not any(use_row) or not self.config.strict_group_invariance:
                return native(stack, last, addend, queries, norm, norm_eps, normalize, eps)
            # Ragged groups can straddle the native reduction threshold.
            result = last.new_empty((len(queries), *last.shape),
                                    dtype=torch.float32 if norm is None else last.dtype)
            for rows in layout.all_rows:
                idx = torch.tensor(rows, device=last.device, dtype=torch.long)
                part = native(stack.index_select(1, idx), last.index_select(0, idx),
                              None if addend is None else addend.index_select(0, idx),
                              queries, norm, norm_eps, normalize, eps)
                result.index_copy_(1, idx, part)
            return result

        ops.attn_res = loop.attn_res = model.attn_res = dispatch

    def _attach_blend(self, layer):
        native = layer.blend

        def blend(streams, dest, message, norm_weight, norm_eps):
            def apply(target, source, out):
                return native(streams, target, source.contiguous(), norm_weight, norm_eps)

            return self._by_logical_group(apply, (dest, message), 1)

        layer.blend = blend

    def _attach_attention(self, attention):
        from vllm.models.inkling2.nvidia.ops.attention import plan_decode_attention

        native_attention = attention._attention
        native_plan = attention._plan_decode

        def plan(md, num_tokens):
            requests, tokens, splits = native_plan(md, num_tokens)
            logical = self.config.logical_batch
            if not self.native_direct and self.config.num_groups > 1 and requests > logical and splits:
                query = md.max_query_len
                if requests < md.seq_lens.shape[0]:
                    query = min(attention.max_decode_query_len, tokens - requests + 1)
                splits = plan_decode_attention(
                    attention.is_local, logical, query, attention.num_heads,
                    attention.num_kv_heads, attention.rel_extent,
                )
            return requests, tokens, splits

        def forward(positions, *args, **kwargs):
            layout = self.layout
            if (layout is not None and layout.phase == "decode"
                    and layout.tokens == positions.shape[-1]):
                # In an unpadded decode graph all requests have one query and
                # the runner updates the KV metadata tensors at fixed addresses.
                return native_attention.__wrapped__(attention, positions, *args, **kwargs)
            return native_attention(positions, *args, **kwargs)

        attention._plan_decode = plan
        attention._attention = forward

    def _attach_runner(self):
        runner = self.runner
        prepare, execute_model = runner.prepare_inputs, runner.execute_model
        wrapper = runner.cudagraph_manager.breakable_cg_runner
        if wrapper is None:
            raise ValueError("Inkling2 paging requires vLLM breakable PIECEWISE CUDA graphs")
        wrapper.clear_graphs()
        # The native pool may have no live graphs after clearing. PyTorch's
        # pinned host allocator cannot reuse a retired graph-pool handle.
        wrapper.graph_pool = torch.cuda.graph_pool_handle()
        capture_graph = wrapper._capture
        capture_stream = torch.cuda.Stream(device=self.backend.device)
        previous_key = wrapper.key_fn

        def graph_key(*args, **kwargs):
            base = None if previous_key is None else previous_key(*args, **kwargs)
            if self.gpu_sim is not None:
                base = (base, self.config.policy, self.config.strength, self.config.sensitivity_mode,
                        self.config.single_graph, self.config.single_graph_vrel_mode,
                        self.layout.phase if self.layout is not None else None, self.record_routes)
            if self.config.policy in EXTRA_POLICIES:
                base = (base, self.config.policy)
            layout = self.layout
            sizes = ()
            if layout is not None and self.config.num_groups > 1:
                group_sizes = tuple(map(len, layout.all_rows))
                sizes = (min(group_sizes), max(group_sizes))
            if layout is not None and layout.phase == "decode":
                return (base, layout.phase, layout.tokens, self.config.logical_batch,
                        sizes, layout.all_rows if self.operator_rows else (),
                        self.config.strict_group_invariance,
                        self.uses_decode_packet, self.config.uses_renewal, self.needs_host_logits,
                        self.config.policy in OEA)
            return (base, "prefill", sizes, self.config.strict_group_invariance,
                    layout.all_rows if self.operator_rows else ())

        def capture_and_run(entry, args, kwargs):
            compute = torch.cuda.current_stream(capture_stream.device)
            capture_stream.wait_stream(compute)
            with torch.cuda.stream(capture_stream):
                result = capture_graph(entry, args, kwargs)
            # Capture can read a prebuilt index for interleaved request groups.
            entry.capture.paged_row_indices = self.operator_rows
            compute.wait_stream(capture_stream)
            if self.layout is not None:
                entry.capture.replay()
            return result

        wrapper._capture = capture_and_run
        wrapper.key_fn = graph_key

        def run_model(scheduler_output, *args, **kwargs):
            try:
                return execute_model(scheduler_output, *args, **kwargs)
            finally:
                self.telemetry.end()
                self.layout = None
                self.operator_rows = ()

        def prepare_inputs(scheduler_output, *args, **kwargs):
            batch = prepare(scheduler_output, *args, **kwargs)
            if self.native_direct:
                return batch
            if self.require_complete_prefill and batch.has_prefill:
                if (not batch.is_prefilling_np.all()
                        or np.any(batch.num_computed_prefill_tokens_np)
                        or not np.array_equal(batch.num_scheduled_tokens, batch.prefill_len_np)):
                    raise RuntimeError("Teacher forcing requires one complete lossless prefill before decode")
            for request in scheduler_output.finished_req_ids:
                self.lanes.pop(request, None)
            used = set(self.lanes.values())
            available = iter(i for i in range(self.config.physical_batch) if i not in used)
            for request in scheduler_output.num_scheduled_tokens:
                if request not in self.lanes:
                    lane = next(available, None)
                    if lane is None:
                        raise ValueError("Scheduled request count exceeds configured physical_batch")
                    self.lanes[request] = lane
            self.layout = BatchLayout.from_input_batch(batch, self.lanes, self.config)
            if (self.config.single_graph and self.config.policy != "Resident"
                    and self.layout.phase == "mixed"):
                raise ValueError("Mixed prefill/decode is not supported in physical single_graph mode")
            if self.gpu_sim is not None:
                self.gpu_sim.set_layout(self.layout)
            self.group_tokens += (self.layout.members >= 0).sum(axis=1)
            if self.require_group_prefill and batch.has_prefill:
                expected = np.bincount([lane // self.config.logical_batch for lane in self.lanes.values()],
                                       minlength=self.config.num_groups)
                for group, tails in enumerate(self.layout.prefill_groups):
                    if len(tails) and len(tails) != expected[group]:
                        raise RuntimeError("Scheduler split a logical group prefill; refusing a partial cache handoff")
                if sum(map(len, self.layout.prefill_groups)) != int(batch.is_prefilling_np.sum()):
                    raise RuntimeError("Scheduler chunked a reserved complete logical prefill")
            rows = batch.num_tokens_after_padding
            if (self.gpu_sim is None and self.layout.phase == "decode"
                    and self.uses_decode_packet and rows not in self.staging):
                self.staging[rows] = DecodeStaging(rows, self.backend.device)
            if self.config.slice_logical_groups(self.batch_invariant):
                self.operator_rows = tuple(
                    slice(rows[0], rows[-1] + 1) if rows[-1] - rows[0] + 1 == len(rows)
                    else torch.tensor(rows, dtype=torch.long).to(self.backend.device, non_blocking=True)
                    for rows in self.layout.all_rows
                )
            self.telemetry.begin(self.layout.phase, batch.num_tokens)
            return batch

        runner.prepare_inputs = prepare_inputs
        runner.execute_model = run_model

    def _prepare_decode(self, moe, x, j, bank, mix):
        staging = self.staging[len(x)]
        forecasts = self.lookahead.visit(j, bank, mix) if self.config.uses_renewal else (None, None, None)
        if self.config.policy == "Pre-gated MoE":
            turn, roll, delayed = forecasts
            if j in (17, 29) or (18 <= j < 41 and j != 29):
                target = self.text.layers[VISITS[j + 1][0]]
                raw = _scores(target.mlp_norm(self.additional_partial), target.mlp.gate)[1]
                if j in (17, 29):
                    self.additional_delayed = raw
                else:
                    roll = raw
            if j in (18, 30):
                delayed = self.additional_delayed
            forecasts = turn, roll, delayed
        stride, offsets = staging.pack(x, moe.gate, self.layout.tokens, forecasts, self.needs_host_logits,
                                       oea_mass=self.config.policy in OEA)
        return staging, stride, offsets, x

    def _execute_decode(self, moe, j, pass_idx, prepared):
        from vllm.models.inkling2.nvidia.ops.moe import combine

        config, layout, gate = self.config, self.layout, moe.gate
        staging, stride, offsets, x = prepared
        start = time.perf_counter()
        packet = staging.read(len(x), stride, torch.cuda.current_stream(x.device))
        self.telemetry.host(time.perf_counter() - start, phase="readback")
        start = time.perf_counter()
        count, changed = self.coordinator.plan_decode(
            j, packet, layout.members, offsets, staging.selected, staging.planned_slots,
            staging.actions, bias=self.bias[moe.layer],
        )
        if self.telemetry.current is not None:
            self.telemetry.current.misses += count
        if self.record_routes:
            self.routes.append((j, tuple(staging.selected[rows].copy() for rows in layout.groups)))
        self.telemetry.host(time.perf_counter() - start)

        ids = staging.ids[:len(x)]
        weights, src = staging.weights[:len(x) * TOPK], staging.src[:len(x) * TOPK]
        if changed:
            ids.copy_(staging.host_ids[:len(x)], non_blocking=True)
            if config.policy != "MoE-CORE":
                _normalize_weights(staging.logits[:len(x)], ids, gate.route_scale,
                                   out=weights.view(len(x), TOPK))
            if config.policy in SKIPPING:
                src = _packed_indices(ids)
        capture = moe.routing_captures[pass_idx].capture_fn
        if capture is not None:
            capture(ids)
        if config.mode == "resident_sim":
            down = self._resident_rows(moe.layer, x, ids, weights, src)
        else:
            if config.prefetch_pmax:
                self.backend.wait_prefetch()
            if config.policy in EXTRA_POLICIES:
                self.backend.wait_prefetch()
                self.backend.copy(moe.layer, self.coordinator.copy_actions)
            else:
                self.backend.copy(moe.layer, staging.actions[:count])
            slots = staging.slots[:len(x)]
            slots.copy_(staging.host_slots[:len(x)], non_blocking=True)
            down = self.backend.rows(moe.layer, x, slots, weights, src)
            if config.policy in EXTRA_POLICIES and self.coordinator.prefetch_plan is not None:
                self.backend.prefetch(*self.coordinator.prefetch_plan)
            if config.prefetch_pmax:
                from .prefetch import stage_prefetch
                start = time.perf_counter()
                plans = stage_prefetch(self.coordinator, j)
                self.telemetry.host(time.perf_counter() - start)
                for layer, actions in plans:
                    self.backend.prefetch(layer, actions)
        return combine(down, src, TOPK, x.dtype)

    def _resident_rows(self, layer, x, ids, weights, src):
        if not self.operator_rows:
            return self.backend.rows(layer, x, ids, weights, src)

        def run(hidden, selected_ids, selected_weights, out):
            return self.backend.rows(layer, hidden, selected_ids, selected_weights.flatten(),
                                     _packed_indices(selected_ids)).view(len(hidden), -1)

        down = self._by_logical_group(run, (x, ids, weights.view(-1, TOPK)), 0)
        return down.reshape(-1, x.size(1))

    def execute(self, moe, x, j, pass_idx, bank, mix):
        from vllm.models.inkling2.nvidia.ops.moe import combine
        from vllm.models.inkling2.nvidia.ops.moe_sm90 import select_experts

        native, gate = moe.native, moe.gate
        config, layout = self.config, self.layout
        x = x.contiguous()
        if self.calibration is not None:
            logits, _ = _scores(x[:layout.tokens] if layout else x, gate)
            self.calibration(moe.layer, logits)
        if config.policy == "Resident" and config.mode == "resident_sim":
            return native(x, pass_idx=pass_idx)
        if layout is not None and layout.phase == "decode" and self.uses_decode_packet:
            return self._execute_decode(moe, j, pass_idx, self._prepare_decode(moe, x, j, bank, mix))

        def route(hidden):
            return select_experts(hidden, gate.weight, gate.bias, TOPK, gate.route_scale,
                                  native.all_experts)

        if self.operator_rows:
            def packet(hidden, out):
                selected, gains, _ = route(hidden)
                return torch.cat((selected.float(), gains.view(-1, TOPK)), dim=1)

            packed = self._by_logical_group(packet, (x,), 0)
            ids = packed[:, :TOPK].to(torch.int32).contiguous()
            weights = packed[:, TOPK:].contiguous().flatten()
            src = _packed_indices(ids)
        else:
            ids, weights, src = route(x)
        if layout is None or config.policy == "Resident":
            if layout is None and config.mode != "resident_sim" and config.policy != "Resident":
                raise RuntimeError("Paged forward requires scheduler batch metadata")
            capture = moe.routing_captures[pass_idx].capture_fn
            if capture is not None:
                capture(ids)
            return combine(self.backend.rows(moe.layer, x, ids, weights, src), src, TOPK, x.dtype)

        token_count = layout.tokens
        prefill = layout.phase in ("prefill", "mixed")
        score = None
        logits = None
        if config.uses_renewal or config.policy == "MoE-CORE" or layout.phase == "mixed":
            logits, score = _scores(x, gate)

        ids_host = ids[:token_count].to("cpu", non_blocking=True)
        scores_host = None if score is None else score[:token_count].to("cpu", non_blocking=True)
        torch.cuda.current_stream(x.device).synchronize()
        selected = ids_host.numpy()
        scores_cpu = None if scores_host is None else scores_host.numpy()
        if len(x) != token_count:
            ids = ids.clone()
            ids[token_count:] = -1
            src = _packed_indices(ids)

        start = time.perf_counter()
        waves = ()
        for group, rows in enumerate(() if layout.phase == "mixed" else
                                     layout.prefill_groups if prefill else layout.groups):
            if not len(rows):
                continue
            _, group_waves = self.coordinator.decide(
                j, group, selected[rows], scores=None if scores_cpu is None else scores_cpu[rows],
                lossless=True,
            )
            if config.mode != "resident_sim" and not prefill:
                # The runner may reorder requests. Map slot rows back to its token order.
                for wave in group_waves:
                    slots = np.full((len(x), TOPK), -1, dtype=np.int32)
                    slots[rows] = wave.slots
                    wave.slots = slots
                waves = group_waves
            if self.telemetry.current is not None and not prefill:
                self.telemetry.current.misses += sum(len(wave.actions) for wave in group_waves)
        if layout.phase == "mixed":
            if config.mode != "resident_sim":
                raise ValueError("Mixed prefill/decode requires resident_sim")
            forecasts = self.lookahead.visit(j, bank, mix) if config.uses_renewal else (None, None, None)
            fields = (*forecasts, weights.view(-1, TOPK) if config.policy in OEA else logits)
            packet_fields = [None if field is None else field[:token_count].float().cpu().numpy()
                             for field in fields]
            offsets, stride = [], TOPK + EXPERTS
            for field in packet_fields:
                offsets.append(0 if field is None else stride)
                if field is not None:
                    stride += field.size // token_count
            packet = np.empty((token_count, stride), np.float32)
            packet.view(np.int32)[:, :TOPK] = selected
            packet[:, TOPK:TOPK + EXPERTS] = scores_cpu
            for offset, field in zip(offsets, packet_fields, strict=True):
                if field is not None:
                    packet[:, offset:offset + field.size // token_count] = field.reshape(token_count, -1)
            planned = np.empty((token_count, TOPK), np.int32)
            slots = np.empty_like(planned)
            actions = np.empty((4 * TOPK, 2), np.int32)
            count, changed = plan_mixed_groups(self.coordinator,
                j, packet, layout.members, layout.prefill_groups, offsets,
                planned, slots, actions, bias=self.bias[moe.layer])
            if self.telemetry.current is not None:
                self.telemetry.current.misses += count
            if changed:
                decode_rows = layout.members[layout.members >= 0]
                selected[decode_rows] = planned[decode_rows]
                ids = ids.clone()
                index = torch.from_numpy(decode_rows.astype(np.int64)).to(x.device)
                ids[index] = torch.from_numpy(planned[decode_rows]).to(x.device)
                if config.policy != "MoE-CORE":
                    updated = _normalize_weights(logits, ids, gate.route_scale).view(-1, TOPK)
                    weights = weights.clone().view(-1, TOPK)
                    weights[index] = updated[index]
                    weights = weights.flatten()
                src = _packed_indices(ids)
        if self.record_routes:
            self.routes.append((j, tuple(selected[rows].copy() for rows in layout.groups)))
        if config.policy in EXTRA_POLICIES and prefill:
            self.coordinator.observe_prefill(j, selected, replace(layout, groups=layout.prefill_groups))
        if prefill and j == len(VISITS) - 1:
            for group, rows in enumerate(layout.prefill_groups):
                if len(rows):
                    self.prefill_misses[group] = self.coordinator.groups[group].misses
        self.telemetry.host(time.perf_counter() - start)

        capture = moe.routing_captures[pass_idx].capture_fn
        if capture is not None:
            capture(ids)
        if config.mode == "resident_sim":
            down = self._resident_rows(moe.layer, x, ids, weights, src)
        elif prefill:
            padded = np.full((len(x), TOPK), -1, np.int32)
            padded[:token_count] = selected
            down = self.backend.prefill(moe.layer, x, padded, weights)
            if j == len(VISITS) - 1:
                self.backend.seed(self.coordinator.groups[0].snapshot())
        else:
            down = self.backend.decode(moe.layer, x, waves, weights)
        return combine(down, src, TOPK, x.dtype)


def _install_worker(worker, config):
    from vllm.config import CUDAGraphMode
    from vllm.models.inkling2.nvidia.loop import Inkling2LoopModel

    runner = worker.model_runner
    compilation = runner.vllm_config.compilation_config
    parallel = runner.vllm_config.parallel_config
    if (compilation.cudagraph_mode != CUDAGraphMode.PIECEWISE
            or not compilation.use_breakable_cudagraph):
        raise ValueError("Set cudagraph_mode=PIECEWISE and use_breakable_cudagraph=True before loading vLLM")
    if (parallel.tensor_parallel_size, parallel.pipeline_parallel_size, parallel.data_parallel_size) != (1, 1, 1):
        raise ValueError("Inkling2 paging requires a single vLLM GPU worker")
    if runner.vllm_config.speculative_config is not None:
        raise ValueError("Inkling2 paging requires one non-speculative decode token per request")
    text, = [model for model in runner.get_model().modules() if isinstance(model, Inkling2LoopModel)]
    if (len(text.layers), tuple(text.loop_core), text.config.num_loop_passes) != (LAYERS, tuple(range(6, 18)), 3):
        raise ValueError("Unsupported physical layer or loop calendar")
    experts = [layer.mlp.experts for layer in text.layers]
    if any(e.humming is None or e.num_experts != EXPERTS
           or e.topk != TOPK or e.nvfp4 != (i < 20) for i, e in enumerate(experts)):
        raise ValueError("Expected Hopper Inkling2-Mini with 20 NVFP4 and 4 MXFP8 layers")
    if hasattr(text, "_paged_runtime"):
        raise ValueError("Inkling2 paging is already installed")
    if config.mode == "bf16_paged" and config.checkpoint is None:
        config = replace(config, checkpoint=Path(runner.model_config.model))
    with torch.inference_mode():
        runtime = PagingRuntime(runner, text, config)
        text._paged_runtime = runtime
    return runtime


def install_paged_inkling(llm, config: PagingConfig):
    """Install on a loaded in-process vLLM, after SM90 compatibility at startup."""
    import vllm.envs as envs

    if envs.VLLM_ENABLE_V1_MULTIPROCESSING:
        raise ValueError("Set VLLM_ENABLE_V1_MULTIPROCESSING=0 before creating the LLM")
    runtime, = llm.collective_rpc(_install_worker, args=(config,))
    return runtime


def calibrate_mocce(llm, runtime, training_path, output, *, tokens_per_prompt=128, batch_size=4):
    """Measure raw physical-layer logit ranges on user-supplied token prefixes."""
    from vllm import SamplingParams

    training_path = Path(training_path)
    if runtime.config.policy != "Resident" or runtime.config.mode != "resident_sim":
        raise ValueError("Calibrate MoCCE with native resident expert routing")
    if not 1 <= batch_size <= runtime.config.physical_batch or tokens_per_prompt < 1:
        raise ValueError("Invalid calibration geometry")
    data = torch.load(training_path, map_location="cpu", weights_only=True)
    if data.ndim != 2 or not len(data) or tokens_per_prompt > data.shape[1]:
        raise ValueError("Training split is missing the requested calibration tokens")
    totals = torch.zeros(LAYERS, dtype=torch.float64, device=runtime.backend.device)
    counts = np.zeros(LAYERS, np.int64)

    def observe(layer, logits):
        totals[layer].add_((logits.amax(1) - logits.amin(1)).sum(dtype=torch.float64))
        counts[layer] += len(logits)

    params = SamplingParams(temperature=0., max_tokens=1, ignore_eos=True)
    runtime.calibration = observe
    try:
        for chunk in data.split(batch_size):
            runtime.lanes.clear()
            prompts = [{"prompt_token_ids": row[:tokens_per_prompt].tolist()} for row in chunk]
            llm.generate(prompts, params, use_tqdm=False)
    finally:
        runtime.calibration = None
    expected = len(data) * tokens_per_prompt
    visits = np.bincount([layer for layer, _ in VISITS])
    if not np.array_equal(counts, visits * expected):
        raise RuntimeError("Calibration token counts differ from the training visit calendar")
    with training_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {"sha256": digest, "sequences": len(data),
              "tokens_per_prompt": tokens_per_prompt, "counts": counts.tolist(),
              "mean_logit_range": (totals.cpu().numpy() / counts).tolist()}
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
    return result
