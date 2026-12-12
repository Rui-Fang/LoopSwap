"""Single-graph capacity, padding, synchronization, transfer and routing checks."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from loopswap.vllm.additional_policies import substitute_routes
from loopswap.vllm.routing_policies import PagingConfig, select_routes
from loopswap.vllm.single_graph import EXPERTS, LAYERS, MAX_B, TOPK, load_single_graph_ext

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _make_state(ext, device, groups=1):
    sb = int(ext.state_bytes())
    st = torch.empty((groups, sb), dtype=torch.uint8, device=device)
    ext.init(st)
    return st


def _make_decode_packet(
    rows: int, active_rows: int, nat_ids: np.ndarray, scores: np.ndarray, device,
    *, logits: np.ndarray | None = None,
):
    extra = EXPERTS if logits is not None else 0
    stride = TOPK + EXPERTS + extra
    pkt = np.zeros((rows, stride), dtype=np.float32)
    pkt_i32 = pkt.view(np.int32)
    pkt_i32[:, :TOPK] = -1
    pkt_i32[:active_rows, :TOPK] = nat_ids
    pkt[:active_rows, TOPK : TOPK + EXPERTS] = scores
    if logits is not None:
        pkt[:active_rows, TOPK + EXPERTS : TOPK + 2 * EXPERTS] = logits
    return torch.from_numpy(pkt).to(device)


def test_decode_ooc_guard_and_prefill_cap():
    device = torch.device("cuda:0")
    ext = load_single_graph_ext()
    cap = 64
    st = _make_state(ext, device)
    loc = torch.empty((1, LAYERS, EXPERTS), dtype=torch.int32, device=device)
    cnt = torch.empty((1, 5), dtype=torch.int64, device=device)

    nat = np.zeros((16, TOPK), dtype=np.int32)
    for b in range(16):
        nat[b] = np.arange(b * 5, b * 5 + TOPK, dtype=np.int32) % 80
    scores = np.random.RandomState(0).rand(16, EXPERTS).astype(np.float32)

    meta = torch.full((1, 2 * MAX_B), -1, dtype=torch.int32, device=device)
    meta[0, :16] = torch.arange(16, dtype=torch.int32, device=device)
    meta[0, MAX_B : MAX_B + 16] = torch.arange(16, dtype=torch.int32, device=device)

    pkt = _make_decode_packet(16, 16, nat, scores, device)
    out_sel = torch.full((16, TOPK), -1, dtype=torch.int32, device=device)
    out_slots = torch.full((16, TOPK), 9999, dtype=torch.int32, device=device)
    out_acts = torch.zeros(2 * EXPERTS, dtype=torch.int32, device=device)
    out_n_miss = torch.tensor([99], dtype=torch.int32, device=device)
    empty_fields = torch.empty((0, 5), dtype=torch.int64, device=device)

    ext.visit_and_copy(
        st, meta, pkt, out_sel, out_slots, out_acts, out_n_miss, empty_fields, 0,
        44, cap, 16, 0.0, 1.0, 0.0, 0, 0, 0, 0, 1024, 0, 0, 32,
    )
    ext.inspect(st, loc, cnt)
    torch.cuda.synchronize()
    assert int(cnt[0, 4].item()) == 80
    assert int(cnt[0, 0].item()) == 0
    assert int(cnt[0, 2].item()) == 0
    assert int(out_n_miss[0].item()) == 0
    assert torch.all(out_slots == -1)

    ext.init(st)
    ids_gpu = torch.from_numpy(nat).to(device)
    ext.visit_and_copy(
        st, meta, ids_gpu.view(torch.float32).contiguous(),
        ids_gpu, out_slots, out_acts, out_n_miss, empty_fields, 0,
        44, cap, 16, 0.0, 1.0, 0.0, 0, 0, 0, 0, 1024, 1, 0, 32,
    )
    ext.inspect(st, loc, cnt)
    torch.cuda.synchronize()
    assert int(cnt[0, 4].item()) == 0
    assert int(cnt[0, 0].item()) == 64
    assert int(cnt[0, 1].item()) == 64
    assert int((loc[0, 20] >= 0).sum().item()) == 64


def test_mandatory_fill_and_padding_slots():
    device = torch.device("cuda:0")
    ext = load_single_graph_ext()
    st = _make_state(ext, device)
    rng = np.random.RandomState(42)

    nat = np.stack([rng.choice(EXPERTS, size=TOPK, replace=False) for _ in range(3)]).astype(np.int32)
    scores = rng.rand(3, EXPERTS).astype(np.float32)
    pkt = _make_decode_packet(8, 3, nat, scores, device)
    meta = torch.full((1, 2 * MAX_B), -1, dtype=torch.int32, device=device)
    meta[0, :3] = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)

    out_sel = torch.full((8, TOPK), -1, dtype=torch.int32, device=device)
    out_slots = torch.full((8, TOPK), 777777, dtype=torch.int32, device=device)
    out_acts = torch.zeros(2 * EXPERTS, dtype=torch.int32, device=device)
    out_n_miss = torch.zeros(1, dtype=torch.int32, device=device)
    empty_fields = torch.empty((0, 5), dtype=torch.int64, device=device)

    ext.visit_and_copy(
        st, meta, pkt, out_sel, out_slots, out_acts, out_n_miss, empty_fields, 0,
        0, 384, 16, 0.25, 1.0, 0.0, 0, 0, 0, 0, 4096, 0, 0, 32,
    )
    torch.cuda.synchronize()
    assert torch.all((out_slots[:3] >= 0) & (out_slots[:3] < 384))
    assert torch.all(out_slots[3:] == -1)


def test_multiturn_prefill_decode_miss_accounting():
    device = torch.device("cuda:0")
    ext = load_single_graph_ext()
    st = _make_state(ext, device)
    loc = torch.empty((1, LAYERS, EXPERTS), dtype=torch.int32, device=device)
    cnt = torch.empty((1, 5), dtype=torch.int64, device=device)
    meta = torch.full((1, 2 * MAX_B), -1, dtype=torch.int32, device=device)
    meta[0, 0] = 0
    meta[0, MAX_B] = 0
    out_sel = torch.full((1, TOPK), -1, dtype=torch.int32, device=device)
    out_slots = torch.full((1, TOPK), -1, dtype=torch.int32, device=device)
    out_acts = torch.zeros(2 * EXPERTS, dtype=torch.int32, device=device)
    out_n_miss = torch.zeros(1, dtype=torch.int32, device=device)
    empty_fields = torch.empty((0, 5), dtype=torch.int64, device=device)

    ids1 = torch.arange(0, 8, dtype=torch.int32, device=device).view(1, TOPK)
    ext.visit_and_copy(
        st, meta, ids1.view(torch.float32).contiguous(), ids1, out_slots, out_acts, out_n_miss,
        empty_fields, 0, 0, 384, 16, 0.0, 1.0, 0.0, 0, 0, 0, 0, 1024, 1, 0, 32,
    )
    nat2 = np.arange(8, 16, dtype=np.int32).reshape(1, TOPK)
    pkt2 = _make_decode_packet(1, 1, nat2, np.ones((1, EXPERTS), dtype=np.float32), device)
    ext.visit_and_copy(
        st, meta, pkt2, out_sel, out_slots, out_acts, out_n_miss,
        empty_fields, 0, 0, 384, 16, 0.0, 1.0, 0.0, 0, 0, 0, 0, 1024, 0, 0, 32,
    )
    ids3 = torch.arange(16, 24, dtype=torch.int32, device=device).view(1, TOPK)
    ext.visit_and_copy(
        st, meta, ids3.view(torch.float32).contiguous(), ids3, out_slots, out_acts, out_n_miss,
        empty_fields, 0, 0, 384, 16, 0.0, 1.0, 0.0, 0, 0, 0, 0, 1024, 1, 0, 32,
    )
    ext.inspect(st, loc, cnt)
    torch.cuda.synchronize()
    total_m, prefill_m, steps, dec_bytes, ooc = [int(x) for x in cnt[0].tolist()]
    assert total_m == 24
    assert prefill_m == 16
    assert total_m - prefill_m == 8
    assert dec_bytes == 8 * 1024
    assert steps == 3
    assert ooc == 0


def test_f0_boundaries_and_v1_kfloor_mode1_vs_mode2_parity():
    device = torch.device("cuda:0")
    ext = load_single_graph_ext()
    rng = np.random.RandomState(123)
    cap = 192

    st1 = _make_state(ext, device)
    st2 = _make_state(ext, device)
    meta = torch.full((1, 2 * MAX_B), -1, dtype=torch.int32, device=device)
    meta[0, :4] = torch.arange(4, dtype=torch.int32, device=device)
    out_sel1 = torch.empty((4, TOPK), dtype=torch.int32, device=device)
    out_sel2 = torch.empty((4, TOPK), dtype=torch.int32, device=device)
    out_slots1 = torch.empty((4, TOPK), dtype=torch.int32, device=device)
    out_slots2 = torch.empty((4, TOPK), dtype=torch.int32, device=device)
    out_acts = torch.zeros(2 * EXPERTS, dtype=torch.int32, device=device)
    out_n_miss = torch.zeros(1, dtype=torch.int32, device=device)
    empty_fields = torch.empty((0, 5), dtype=torch.int64, device=device)

    lams = [10.0, 0.25, 0.02, 0.001]
    for step_idx in range(48 * 3):
        visit = step_idx % 48
        lam = lams[(step_idx // 48) % len(lams)]
        scores = rng.rand(4, EXPERTS).astype(np.float32)
        nat = np.argsort(-scores, axis=1)[:, :TOPK].astype(np.int32)
        pkt = _make_decode_packet(4, 4, nat, scores, device)
        ext.visit_and_copy(
            st1, meta, pkt, out_sel1, out_slots1, out_acts, out_n_miss,
            empty_fields, 0, visit, cap, 8, lam, 1.0, 0.0, 0, 0, 1, 0, 1024, 0, 0, 32,
        )
        ext.visit_and_copy(
            st2, meta, pkt, out_sel2, out_slots2, out_acts, out_n_miss,
            empty_fields, 0, visit, cap, 8, lam, 1.0, 0.0, 0, 0, 2, 0, 1024, 0, 0, 32,
        )
        assert torch.equal(out_sel1, out_sel2)
        assert torch.equal(out_slots1, out_slots2)

    loc1 = torch.empty((1, LAYERS, EXPERTS), dtype=torch.int32, device=device)
    loc2 = torch.empty((1, LAYERS, EXPERTS), dtype=torch.int32, device=device)
    cnt1 = torch.empty((1, 5), dtype=torch.int64, device=device)
    cnt2 = torch.empty((1, 5), dtype=torch.int64, device=device)
    ext.inspect(st1, loc1, cnt1)
    ext.inspect(st2, loc2, cnt2)
    torch.cuda.synchronize()
    assert torch.equal(loc1, loc2)
    assert torch.equal(cnt1, cnt2)


def test_copy_kernel_alignments_and_tails():
    device = torch.device("cuda:0")
    ext = load_single_graph_ext()
    st = _make_state(ext, device)

    host_fields = []
    dev_fields = []
    field_rows = []
    for idx, (nbytes, extra_off) in enumerate([(4103, 0), (518, 4), (137, 1)]):
        stride = nbytes + extra_off + (16 if idx == 0 else (4 if idx == 1 else 1))
        h_raw = torch.randint(0, 255, (EXPERTS, stride), dtype=torch.uint8, pin_memory=True)
        d_raw = torch.zeros((64, stride), dtype=torch.uint8, device=device)
        h_slice = h_raw[:, extra_off : extra_off + nbytes]
        d_slice = d_raw[:, extra_off : extra_off + nbytes]
        h_dev_ptr = int(ext.get_dev_ptr(h_slice.data_ptr()))
        assert h_dev_ptr > 0
        field_rows.append([
            h_dev_ptr,
            int(d_slice.data_ptr()),
            int(h_slice.stride(0)),
            int(d_slice.stride(0)),
            int(nbytes),
        ])
        host_fields.append(h_slice)
        dev_fields.append(d_slice)

    fields_t = torch.tensor(field_rows, dtype=torch.int64, device=device).contiguous()
    nat = np.array([[3, 7, 11, 19, 25, 42, 77, 127]], dtype=np.int32)
    pkt = _make_decode_packet(1, 1, nat, np.ones((1, EXPERTS), dtype=np.float32), device)
    meta = torch.full((1, 2 * MAX_B), -1, dtype=torch.int32, device=device)
    meta[0, 0] = 0
    out_sel = torch.empty((1, TOPK), dtype=torch.int32, device=device)
    out_slots = torch.empty((1, TOPK), dtype=torch.int32, device=device)
    out_acts = torch.zeros(2 * EXPERTS, dtype=torch.int32, device=device)
    out_n_miss = torch.zeros(1, dtype=torch.int32, device=device)

    ext.visit_and_copy(
        st, meta, pkt, out_sel, out_slots, out_acts, out_n_miss,
        fields_t, len(field_rows), 0, 64, 16, 0.0, 1.0, 0.0, 0, 0, 0, 0, 4758, 0, 1, 32,
    )
    torch.cuda.synchronize()
    assert int(out_n_miss[0].item()) == 8
    slots_cpu = out_slots[0].cpu().numpy()
    for k, exp_id in enumerate(nat[0]):
        sl = int(slots_cpu[k])
        for h_s, d_s in zip(host_fields, dev_fields):
            assert torch.equal(d_s[sl].cpu(), h_s[exp_id])


def test_evictors_per_layer_lru_and_unified_lfu():
    device = torch.device("cuda:0")
    ext = load_single_graph_ext()
    loc = torch.empty((1, LAYERS, EXPERTS), dtype=torch.int32, device=device)
    cnt = torch.empty((1, 5), dtype=torch.int64, device=device)
    meta = torch.full((1, 2 * MAX_B), -1, dtype=torch.int32, device=device)
    meta[0, 0] = 0
    out_sel = torch.empty((1, TOPK), dtype=torch.int32, device=device)
    out_slots = torch.empty((1, TOPK), dtype=torch.int32, device=device)
    out_acts = torch.zeros(2 * EXPERTS, dtype=torch.int32, device=device)
    out_n_miss = torch.zeros(1, dtype=torch.int32, device=device)
    empty_fields = torch.empty((0, 5), dtype=torch.int64, device=device)

    # 1) Per-Layer LRU (EV=2): Bank 1 cap=64 (4 layers * 16 slots/layer). Layer 21 -> slots [16, 32)
    st_pl = _make_state(ext, device)
    for blk in range(3):
        nat = np.arange(blk * 8, blk * 8 + 8, dtype=np.int32).reshape(1, TOPK)
        pkt = _make_decode_packet(1, 1, nat, np.ones((1, EXPERTS), dtype=np.float32), device)
        ext.visit_and_copy(
            st_pl, meta, pkt, out_sel, out_slots, out_acts, out_n_miss,
            empty_fields, 0, 45, 64, 16, 0.0, 1.0, 0.0, 2, 0, 0, 0, 1024, 0, 0, 32,
        )
    ext.inspect(st_pl, loc, cnt)
    torch.cuda.synchronize()
    assert int(cnt[0, 4].item()) == 0
    assert int(cnt[0, 0].item()) == 24
    # Only experts 8..23 remain resident in layer 21, strictly inside slots [16, 32)
    l21 = loc[0, 21].cpu().numpy()
    assert np.all(l21[:8] == -1)
    assert np.all((l21[8:24] >= 16) & (l21[8:24] < 32))

    # 2) Unified-LFU (EV=3): cap=16; touch experts 0..7 three times, 8..15 once, then load 16..23 -> 8..15 evicted
    st_lfu = _make_state(ext, device)
    for nat_start in (0, 0, 0, 8, 16):
        nat = np.arange(nat_start, nat_start + 8, dtype=np.int32).reshape(1, TOPK)
        pkt = _make_decode_packet(1, 1, nat, np.ones((1, EXPERTS), dtype=np.float32), device)
        ext.visit_and_copy(
            st_lfu, meta, pkt, out_sel, out_slots, out_acts, out_n_miss,
            empty_fields, 0, 0, 16, 16, 0.0, 1.0, 0.0, 3, 0, 0, 0, 1024, 0, 0, 32,
        )
    ext.inspect(st_lfu, loc, cnt)
    torch.cuda.synchronize()
    l0 = loc[0, 0].cpu().numpy()
    assert np.all(l0[:8] >= 0)     # high-frequency experts retained
    assert np.all(l0[8:16] == -1)  # low-frequency experts evicted
    assert np.all(l0[16:24] >= 0)  # newly loaded experts resident


def test_selectors_parity_with_python_reference():
    device = torch.device("cuda:0")
    ext = load_single_graph_ext()
    rng = np.random.RandomState(2026)
    B = 4
    cap = 384
    meta = torch.full((1, 2 * MAX_B), -1, dtype=torch.int32, device=device)
    meta[0, :B] = torch.arange(B, dtype=torch.int32, device=device)
    meta[0, MAX_B : MAX_B + B] = torch.arange(B, dtype=torch.int32, device=device)
    out_sel = torch.empty((B, TOPK), dtype=torch.int32, device=device)
    out_slots = torch.empty((B, TOPK), dtype=torch.int32, device=device)
    out_acts = torch.zeros(2 * EXPERTS, dtype=torch.int32, device=device)
    out_n_miss = torch.zeros(1, dtype=torch.int32, device=device)
    empty_fields = torch.empty((0, 5), dtype=torch.int64, device=device)
    loc = torch.empty((1, LAYERS, EXPERTS), dtype=torch.int32, device=device)
    cnt = torch.empty((1, 5), dtype=torch.int64, device=device)

    # Pre-seed layer 0 with 12 warm experts
    warm_ids = np.arange(0, 12, dtype=np.int32)
    seed_nat = np.array([
        [0, 1, 2, 3, 4, 5, 6, 7],
        [4, 5, 6, 7, 8, 9, 10, 11],
        [0, 1, 2, 3, 8, 9, 10, 11],
        [0, 2, 4, 6, 8, 10, 1, 3],
    ], dtype=np.int32)
    resident = np.zeros(EXPERTS, dtype=bool)
    resident[warm_ids] = True

    logits = rng.randn(B, EXPERTS).astype(np.float32) * 2.0
    scores = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    nat = np.argsort(-scores, axis=1, kind="stable")[:, :TOPK].astype(np.int32)
    pkt = _make_decode_packet(B, B, nat, scores, device, logits=logits)
    logits_off = TOPK + EXPERTS

    def seeded_state():
        st = _make_state(ext, device)
        ids_g = torch.from_numpy(seed_nat).to(device)
        ext.visit_and_copy(
            st, meta, ids_g.view(torch.float32).contiguous(), ids_g, out_slots, out_acts, out_n_miss,
            empty_fields, 0, 0, cap, 16, 0.0, 1.0, 0.0, 0, 0, 0, 0, 1024, 1, 0, 32,
        )
        return st

    # 1) Drop-Miss (SEL=7) exact parity with select_routes
    st = seeded_state()
    ext.visit_and_copy(
        st, meta, pkt, out_sel, out_slots, out_acts, out_n_miss,
        empty_fields, 0, 0, cap, 16, 0.40, 1.0, 0.0, 0, 7, 0, logits_off, 1024, 0, 0, 32,
    )
    torch.cuda.synchronize()
    ref_dm = select_routes(PagingConfig(policy="Drop-Miss", tau=0.40), nat, logits, scores, resident)
    assert np.array_equal(out_sel.cpu().numpy(), ref_dm)
    # Skipped entries must have slot == -1
    assert np.array_equal(out_slots.cpu().numpy() < 0, ref_dm < 0)

    # 2) AdapMoE (SEL=8) exact parity with select_routes (chi = 1.6)
    st = seeded_state()
    ext.visit_and_copy(
        st, meta, pkt, out_sel, out_slots, out_acts, out_n_miss,
        empty_fields, 0, 0, cap, 16, 0.40, 1.6, 0.0, 0, 8, 0, logits_off, 1024, 0, 0, 32,
    )
    torch.cuda.synchronize()
    ref_am = select_routes(PagingConfig(policy="AdapMoE", tau=0.40), nat, logits, scores, resident, chi=1.6)
    assert np.array_equal(out_sel.cpu().numpy(), ref_am)
    assert np.array_equal(out_slots.cpu().numpy() < 0, ref_am < 0)

    # 3) MoE-CORE AES (SEL=9) exact parity with substitute_routes
    st = seeded_state()
    ext.visit_and_copy(
        st, meta, pkt, out_sel, out_slots, out_acts, out_n_miss,
        empty_fields, 0, 0, cap, 16, 0.25, 1.0, 0.0, 0, 9, 0, 0, 1024, 0, 0, 32,
    )
    torch.cuda.synchronize()
    ref_mc = substitute_routes(PagingConfig(policy="MoE-CORE", tau=0.25), nat, scores, resident)
    assert np.array_equal(out_sel.cpu().numpy(), ref_mc)

    # 4) XShare-TopK (SEL=5) exact parity with reference formula
    st = seeded_state()
    thresh = 0.85
    ext.visit_and_copy(
        st, meta, pkt, out_sel, out_slots, out_acts, out_n_miss,
        empty_fields, 0, 0, cap, 16, thresh, 1.0, 0.0, 0, 5, 0, 0, 1024, 0, 0, 32,
    )
    torch.cuda.synchronize()
    xscore = np.zeros(EXPERTS, dtype=np.float64)
    for b in range(B):
        for k in range(TOPK):
            xscore[nat[b, k]] += float(scores[b, nat[b, k]])
    avail = resident | (xscore > thresh)
    ref_xs = np.zeros((B, TOPK), dtype=np.int32)
    for b in range(B):
        masked = np.where(avail, scores[b], -np.inf)
        ref_xs[b] = np.argsort(-masked, kind="stable")[:TOPK]
    assert np.array_equal(out_sel.cpu().numpy(), ref_xs)

    # 5) CECAR (SEL=6) smoke + valid slots & warm promotion
    st = seeded_state()
    ext.visit_and_copy(
        st, meta, pkt, out_sel, out_slots, out_acts, out_n_miss,
        empty_fields, 0, 0, cap, 16, 0.80, 1.0, 0.0, 0, 6, 0, 0, 1024, 0, 0, 32,
    )
    ext.inspect(st, loc, cnt)
    torch.cuda.synchronize()
    assert int(cnt[0, 4].item()) == 0
    assert torch.all((out_slots >= 0) & (out_slots < cap))


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16])
def test_packed_groups_and_padding_at_capacity(batch):
    """A second block must not clear slots already written by the first."""
    ext = load_single_graph_ext()
    device = torch.device("cuda:0")
    state = _make_state(ext, device, groups=2)
    rows = 2 * batch + 1
    ids = np.tile(np.arange(batch * TOPK).reshape(batch, TOPK), (2, 1))
    packet = _make_decode_packet(rows, 2 * batch, ids, np.zeros((2 * batch, EXPERTS)), device)
    metadata = torch.full((2, 2 * MAX_B), -1, dtype=torch.int32, device=device)
    metadata[:, :batch] = torch.arange(2 * batch, device=device).view(2, batch)
    selected = torch.full((rows, TOPK), -1, dtype=torch.int32, device=device)
    slots = torch.full_like(selected, 9999)
    actions = torch.zeros(2 * EXPERTS, dtype=torch.int32, device=device)
    count = torch.zeros(1, dtype=torch.int32, device=device)
    fields = torch.empty((0, 5), dtype=torch.int64, device=device)
    ext.visit_and_copy(state, metadata, packet, selected, slots, actions, count, fields, 0,
                       0, batch * TOPK, 16, 0., 1., 0., 0, 0, 0, 0, 1024, 0, 0, 32)
    np.testing.assert_array_equal(slots[:-1].cpu().numpy(), ids)
    assert torch.all(slots[-1] == -1)
