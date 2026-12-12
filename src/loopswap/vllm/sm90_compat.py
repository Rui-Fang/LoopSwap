"""Hopper implementations of Inkling2's convolution mix and MoE alignment."""

from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def _count(ids, mapping, counts, M, E, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    expert = tl.load(ids + row, row < M, other=-1)
    valid = (expert >= 0) & (expert < E)
    if mapping is not None:
        valid &= tl.load(mapping + expert, valid, other=-1) >= 0
    tl.atomic_add(counts + expert, 1, valid, sem="relaxed")


@triton.jit
def _prefix(counts, offsets, total, E, BLOCK_SIZE: tl.constexpr, BLOCK: tl.constexpr):
    expert = tl.arange(0, BLOCK)
    count = tl.load(counts + expert, expert < E, other=0)
    padded = tl.cdiv(count, BLOCK_SIZE) * BLOCK_SIZE
    tl.store(offsets + expert, tl.cumsum(padded, axis=0) - padded, expert < E)
    tl.store(total, tl.sum(padded))


@triton.jit
def _fill_blocks(offsets, counts, mapping, block_experts, BLOCK_SIZE: tl.constexpr,
                 TILE: tl.constexpr):
    expert = tl.program_id(0)
    count = tl.load(counts + expert)
    first = tl.load(offsets + expert) // BLOCK_SIZE
    mapped = expert if mapping is None else tl.load(mapping + expert)
    blocks = tl.cdiv(count, BLOCK_SIZE)
    for base in range(tl.cdiv(blocks, TILE)):
        offset = base * TILE + tl.arange(0, TILE)
        tl.store(block_experts + first + offset, mapped, offset < blocks)


@triton.jit
def _mark_runs(ids, order, starts, M, E, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    original = tl.load(order + row, row < M, other=0)
    expert = tl.load(ids + original, row < M, other=-1)
    previous_row = tl.load(order + row - 1, (row > 0) & (row < M), other=0)
    previous = tl.load(ids + previous_row, row > 0, other=-1)
    tl.store(starts + expert, row, (expert >= 0) & (expert < E) & (expert != previous))


@triton.jit
def _fill_rows(ids, mapping, order, starts, offsets, out, scatter, M, E,
               SMALL: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.arange(0, BLOCK)
    if SMALL:
        expert = tl.program_id(0)
        candidate = tl.load(ids + row, row < M, other=-1)
        valid = candidate == expert
        if mapping is not None:
            valid &= tl.load(mapping + expert) >= 0
        target = tl.load(offsets + expert) + tl.cumsum(valid.to(tl.int32), axis=0) - 1
        tl.store(out + target, row, valid)
        if scatter is not None:
            tl.store(scatter + row, row, valid)
    else:
        row += tl.program_id(0) * BLOCK
        original = tl.load(order + row, row < M, other=0)
        expert = tl.load(ids + original, row < M, other=-1)
        valid = (expert >= 0) & (expert < E)
        if mapping is not None:
            valid &= tl.load(mapping + expert, valid, other=-1) >= 0
        offset = tl.load(offsets + expert, valid, other=0)
        first = tl.load(starts + expert, valid, other=0)
        tl.store(out + offset + row - first, original, valid)
        if scatter is not None:
            tl.store(scatter + original, original, valid)



import ctypes as _ct
import fcntl as _fcntl
import hashlib as _hashlib
import os as _os
from pathlib import Path as _Path
import subprocess as _subprocess
import tempfile as _tempfile


@lru_cache(maxsize=1)
def _align_small_lib():
    source = _Path(__file__).with_name("cuda_align.cu")
    if not source.exists():
        return None
    cuda = _Path(_os.environ.get("CUDA_HOME", f"/usr/local/cuda-{torch.version.cuda}"))
    nvcc = cuda / "bin/nvcc"
    if not nvcc.exists():
        cuda = _Path("/usr/local/cuda")
        nvcc = cuda / "bin/nvcc"
    if not nvcc.exists():
        return None
    key = _hashlib.sha256(source.read_bytes() + str(cuda).encode() + b"sm_90").hexdigest()[:16]
    cache_root = _os.environ.get("LOOPSWAP_GPU_SIM_CACHE")
    directory = (_Path(cache_root) / "host") if cache_root else (_Path(_tempfile.gettempdir()) / f"loopswap-{_os.getuid()}")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"vllm-align-small-{key}.so"
    if not target.exists():
        with (directory / f"vllm-align-small-{key}.lock").open("w") as lock:
            _fcntl.flock(lock, _fcntl.LOCK_EX)
            if not target.exists():
                with _tempfile.TemporaryDirectory(dir=directory) as temp:
                    output = _Path(temp) / target.name
                    _subprocess.run([
                        str(nvcc), "-O3", "-arch=sm_90", "--shared", "-Xcompiler", "-fPIC",
                        str(source), "-o", str(output),
                    ], check=True)
                    output.replace(target)
    lib = _ct.CDLL(str(target))
    p, i = _ct.c_void_p, _ct.c_int
    lib.paged_align_small.argtypes = [p, p, p, p, i, i, i, i, i, p]
    lib.paged_align_small.restype = i
    return lib


def triton_moe_align_block_size(
    topk_ids: torch.Tensor, block_size: int, num_experts: int, expert_map=None,
    pad_sorted_ids: bool = False, ignore_invalid_experts: bool = False,
    return_scatter_idx: bool = False,
):
    """Align routed rows without synchronizing or reading routing data on the host."""
    if block_size <= 0 or num_experts <= 0:
        raise ValueError("Alignment requires positive expert and block counts")
    if return_scatter_idx and expert_map is not None and not ignore_invalid_experts:
        raise ValueError("scatter_idx with expert_map requires ignore_invalid_experts")
    flat = topk_ids.reshape(-1).contiguous()
    m = flat.numel()
    size = m + num_experts * (block_size - 1)
    if pad_sorted_ids:
        size = triton.cdiv(size, block_size) * block_size
    if m < num_experts:
        size = min(size, m * block_size)

    kwargs = {"device": flat.device, "dtype": torch.int32}
    num_blocks = triton.cdiv(size, block_size)
    if (
        flat.dtype == torch.int32
        and m <= 256
        and num_experts <= 512
        and expert_map is None
        and not return_scatter_idx
        and _os.environ.get("LOOPSWAP_DISABLE_ALIGN", "0") != "1"
    ):
        align_lib = _align_small_lib()
        if align_lib is not None:
            sorted_ids = torch.empty((size,), **kwargs)
            expert_ids = torch.empty((num_blocks,), **kwargs)
            total = torch.empty((1,), **kwargs)
            rc = align_lib.paged_align_small(
                flat.data_ptr(), sorted_ids.data_ptr(), expert_ids.data_ptr(), total.data_ptr(),
                m, size, num_blocks, num_experts, block_size,
                torch.cuda.current_stream(flat.device).cuda_stream,
            )
            if rc != 0:
                raise RuntimeError(f"paged_align_small failed with CUDA error {rc}")
            return (sorted_ids, expert_ids, total)
    sorted_ids = torch.full((size,), m, **kwargs)
    expert_ids = torch.zeros((num_blocks,), **kwargs)
    total = torch.zeros((1,), **kwargs)
    scatter = torch.full((m, 1), -1, **kwargs) if return_scatter_idx else None
    if m:
        expert_map = None if expert_map is None else expert_map.contiguous()
        filter_map = expert_map if ignore_invalid_experts else None
        counts = torch.zeros((num_experts,), **kwargs)
        offsets = torch.empty_like(counts)
        _count[(triton.cdiv(m, 256),)](flat, filter_map, counts, m, num_experts, 256)
        _prefix[(1,)](counts, offsets, total, num_experts, block_size,
                      triton.next_power_of_2(num_experts))
        _fill_blocks[(num_experts,)](offsets, counts, expert_map, expert_ids, block_size, 32)
        if m <= 256:
            _fill_rows[(num_experts,)](flat, filter_map, None, None, offsets,
                                       sorted_ids, scatter, m, num_experts, True,
                                       max(32, triton.next_power_of_2(m)))
        else:
            order = torch.argsort(flat, stable=True)
            grid = (triton.cdiv(m, 128),)
            starts = torch.empty_like(counts)
            _mark_runs[grid](flat, order, starts, m, num_experts, 128)
            _fill_rows[grid](flat, filter_map, order, starts, offsets,
                             sorted_ids, scatter, m, num_experts, False, 128)
    return (sorted_ids, expert_ids, total, scatter) if return_scatter_idx else (sorted_ids, expert_ids, total)


@lru_cache(maxsize=1)
def patch_sm90_compat():
    """Use the container's short-conv and AttnRes Triton operators on Hopper."""
    import vllm.envs as envs
    from vllm.models.inkling2.nvidia import sconv as sconv_mod
    from vllm.models.inkling2.nvidia.ops import attn_res as attn_res_ops, conv_mix, moe_sm90
    from vllm.models.inkling2.nvidia.ops.sconv import short_conv

    def sm90_conv_mix(
        x, conv_weight, cache, positions, block_table, seq_idx, slot_mapping,
        query_start, stream_offset, stream_width, conv_out, residual, addend,
        stack, last, queries, norm_weight, norm_eps, eps=1e-6, sp=None, halo=0,
        prefix_align=0,
    ):
        if sp is not None or halo or prefix_align:
            raise ValueError("Hopper Inkling2 convolution mix requires unsharded inputs")
        short_conv(
            x, conv_weight, cache, positions, block_table, seq_idx, slot_mapping,
            query_start, stream_offset, stream_width, addend, residual, conv_out,
        )
        return attn_res_ops.attn_res(
            stack, conv_out if last is None else last,
            None if last is None else conv_out, queries, norm_weight, norm_eps, True, eps,
        )

    conv_mix.conv_mix = sm90_conv_mix
    sconv_mod.fused_conv_mix = sm90_conv_mix
    moe_sm90.moe_align_block_size = triton_moe_align_block_size
    _align_small_lib()
    if envs.VLLM_BATCH_INVARIANT:
        _patch_batch_invariant_math()


def _patch_batch_invariant_math():
    from vllm.model_executor.determinism.batch_invariant import bmm_kernel
    from vllm.models.inkling2.nvidia import attention, loop
    from vllm.models.inkling2.nvidia.ops.linear import linear_k_groups

    def linear(x, weight, out=None):
        result = linear_k_groups(x.contiguous(), weight.contiguous(), x.dtype)
        return result if out is None else out.copy_(result)

    def bmm(a, b, dtype):
        batch, rows, inner = a.shape
        columns = b.shape[-1]
        result = torch.empty((batch, rows, columns), device=a.device, dtype=dtype)
        bmm_kernel[(batch, triton.cdiv(rows, 16) * triton.cdiv(columns, 64))](
            a, b, result, batch, rows, columns, inner, *a.stride(), *b.stride(), *result.stride(),
            BLOCK_SIZE_M=16, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64,
            A_LARGE=False, B_LARGE=False, C_LARGE=False, num_warps=4, num_stages=3,
        )
        return result

    def blend(self, streams, dest, message, norm_weight, norm_eps):
        pair = loop.pair_rms_norm(dest, message)
        hidden = bmm(pair, self.controller_down[streams].transpose(1, 2), torch.bfloat16)
        gain_forget = bmm(hidden, self.controller_gain_forget[streams].transpose(1, 2), torch.float32)
        return loop.blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)

    # These Inkling projections bypass vLLM's standard batch-invariant linear
    # method. The controller's float32-output BMM also bypasses aten::bmm.
    attention.linear = linear
    loop.Inkling2LoopDecoderLayer.blend = blend


def attn_res_row(stack, last, addend, queries, norm, norm_eps, normalize, eps):
    """Keep the logical-batch AttnRes reduction while launching all packed rows."""
    from vllm.models.inkling2.nvidia.ops.attn_res import _attn_res_row_kernel

    tokens, width = last.shape
    sources, num_queries = stack.shape[0], len(queries)
    out = torch.empty((num_queries, tokens, width), device=last.device,
                      dtype=torch.float32 if norm is None else last.dtype)
    block = triton.next_power_of_2(width + 1) // 2
    _attn_res_row_kernel[(num_queries, tokens)](
        stack, last, addend, queries, queries if norm is None else norm, out,
        stack.stride(0), tokens, eps, norm_eps, D=width, N_STACK=sources,
        HAS_ADDEND=addend is not None, NORMALIZE=normalize, APPLY_NORM=norm is not None,
        BLOCK_N=triton.next_power_of_2(sources + 1), BLOCK_A=block,
        BLOCK_B=max(16, triton.next_power_of_2(width - block)),
        num_warps=8, enable_fp_fusion=False, launch_pdl=True,
    )
    return out
