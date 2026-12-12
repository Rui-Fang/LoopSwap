"""Address adapters for vLLM's SM120 GEMMs. The MMA and rounding are native."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from vllm.models.inkling2.nvidia.ops.moe import (
    _group_sum,
    _log_sigmoid,
    _place_token,
    _quantize_x,
    _routing_weights,
    _store_x,
)
from vllm.models.inkling2.nvidia.ops.moe_sm120 import _expert_gemm, _mxfp8_gemm


@triton.jit
def _slot_gemm(
    A,
    AS,
    RS,
    W,
    WS,
    Ones,
    Out,
    Tiles,
    Map,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    STRIDE: tl.constexpr,
    NV: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    if NV:
        tile = tl.program_id(0)
    else:
        tl.extra.cuda.gdc_wait()
        tile = tl.program_id(1) // tl.cdiv(TILE, BM)
    if tile >= tl.load(Tiles + 2 * M):
        return
    logical = tl.load(Tiles + tile).to(tl.int64)
    physical = tl.load(Map + logical).to(tl.int64)
    if physical < 0:
        return
    # Native kernel adds logical*N*K/{pack,group}. Rebase both pointers so
    # its actual memory accesses start at the requested physical slot.
    if NV:
        _expert_gemm(
            A,
            AS,
            RS,
            W + physical * STRIDE - logical * (N * K // 2),
            WS + physical * STRIDE - logical * (N * K // 16),
            Ones,
            Out,
            Tiles,
            M,
            N,
            K,
            TILE,
            BM,
            BN,
            512,
        )
    else:
        _mxfp8_gemm(
            A,
            AS,
            W + physical * STRIDE - logical * N * K,
            WS + physical * STRIDE - logical * (N * K // 32),
            Ones,
            Out,
            Tiles,
            M,
            N,
            K,
            TILE,
            BN,
            BM,
            128,
        )


def projection(
    quant, weights, scales, ones, out, tiles, mapping, plan, shape, stride, nv
):
    n, k = shape
    if nv:
        bm, bn, warps = 32, 64, 4
        if plan.tile >= 128 and n == 2304 and k in (1152, 2304):
            bm, bn, warps = 128, 128 if plan.tile >= 256 else 64, 8
        grid = (plan.max_ctas, triton.cdiv(plan.tile, bm), triton.cdiv(n, bn))
    else:
        bm, bn, warps = (
            (16, 128, 4)
            if plan.tile <= 16
            else (64, 128, 4)
            if plan.tile <= 64
            else (128, 256, 8)
        )
        grid = (triton.cdiv(n, bn), plan.max_ctas * triton.cdiv(plan.tile, bm))
    _slot_gemm[grid](
        *quant,
        weights,
        scales,
        ones,
        out,
        tiles,
        mapping,
        plan.max_ctas,
        n,
        k,
        plan.tile,
        stride,
        nv,
        bm,
        bn,
        num_warps=warps,
        num_stages=2 if nv else 3,
        launch_pdl=not nv,
    )


@triton.jit
def restore_scales(
    X,
    Src,
    Tiles,
    Map,
    Amax13,
    Amax2,
    Denom,
    RS,
    DownAmax,
    TILE: tl.constexpr,
    STRIDE: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.arange(0, 4096)
    a = tl.max(tl.abs(tl.load(X + t * 2304 + h, h < 2304, other=0.0).to(tl.float32)), 0)
    dst = tl.load(Src + t * 8 + tl.arange(0, 8))
    e = tl.load(Tiles + dst // TILE)
    slot = tl.load(Map + e).to(tl.int64)
    u = tl.load(Amax13 + slot * STRIDE, slot >= 0, other=0.0)
    tl.store(RS + dst, (a * u) * libdevice.rcp_rn(1536.0 * tl.load(Denom)), slot >= 0)
    tl.store(
        DownAmax + e, tl.load(Amax2 + slot * STRIDE, slot >= 0, other=0.0), slot >= 0
    )


@triton.jit
def router_scores(Part, Bias, Scores, T: tl.constexpr, G: tl.constexpr):
    t = tl.program_id(0)
    e = tl.arange(0, 128)
    z = _group_sum(Part, t, e, e < 128, T, 128, G)
    tl.store(Scores + t * 128 + e, z)
    tl.store(
        Scores + (T + t) * 128 + e,
        tl.div_rn(1.0, 1.0 + libdevice.exp(-z)) + tl.load(Bias + e),
    )


@triton.jit
def relaxed_layout(
    X,
    IDs,
    Scores,
    Src,
    Gammas,
    Rows,
    Tiles,
    Q,
    QS,
    RS,
    T: tl.constexpr,
    TILE: tl.constexpr,
    M: tl.constexpr,
    NV: tl.constexpr,
):
    token = tl.program_id(0)
    ranks = tl.arange(0, 8)
    ids = tl.load(IDs + token * 8 + ranks)
    all_e = tl.arange(0, 128)
    masks = tl.full((128,), 0, tl.int32)
    for b in tl.static_range(T):
        chosen = tl.load(IDs + b * 8 + ranks)
        hit = tl.max((all_e[:, None] == chosen[None, :]).to(tl.int32), 1)
        masks = masks | (hit << b)
    mine = tl.gather(masks, ids, 0)
    logits = tl.load(Scores + token * 128 + ids)
    weights = _routing_weights(_log_sigmoid(logits[None, :]), 8.0, 8)
    dst = _place_token(
        masks,
        mine,
        ids,
        tl.reshape(weights, (8,)),
        Src,
        Gammas,
        Rows,
        Tiles,
        token,
        8,
        TILE,
        M,
    )
    quant = _quantize_x(X, token.to(tl.int64), 2304, NV, 2048, 256)
    _store_x(
        Q,
        QS,
        RS,
        quant,
        dst,
        tl.full((8,), 0.0, tl.float32),
        2304,
        NV,
        2048,
        256,
        TILE,
        True,
    )
