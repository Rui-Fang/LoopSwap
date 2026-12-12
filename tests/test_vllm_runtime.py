"""CPU coverage for routing, frozen cache calendars, and paging geometry."""

import subprocess
from dataclasses import replace
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from loopswap.core.dual_certificate import certificate
from loopswap.core.schedule import VISITS
from loopswap.inkling_renewal import PAGE_BYTES, RenewalPool, address
from loopswap.vllm.additional_policies import (
    AdditionalCoordinator,
    VirtualCore,
    layer_quotas,
    oracle_next_use,
    substitute_routes,
)
from loopswap.vllm.eval_harness import (
    Continuation,
    Score,
    score_tokens,
    sequence_nll_errors,
    summarize_scores,
    teacher_batches,
)
from loopswap.vllm.expert_pool import dequantize_projection, dispatch_phase
from loopswap.vllm.generation_guard import KVPressure, reject_preemption, split_groups
from loopswap.vllm.plugin import BatchLayout, PagingRuntime
from loopswap.vllm.routing_policies import (
    EXPERTS,
    FACILITY,
    LOSSLESS,
    POLICIES,
    SKIPPING,
    PagingConfig,
    RoutingCoordinator,
    expert_waves,
    facility_location,
    paging_library,
    route_weights,
    select_routes,
    sigmoid,
)


def test_packed_operator_slicing_is_opt_in():
    fused = PagingConfig(logical_batch=4, physical_batch=32)
    strict = replace(fused, strict_group_invariance=True)
    assert fused.num_groups == strict.num_groups == 8
    assert not fused.slice_logical_groups(batch_invariant=False)
    assert strict.slice_logical_groups(batch_invariant=False)
    assert not strict.slice_logical_groups(batch_invariant=True)
    assert not replace(strict, physical_batch=4).slice_logical_groups(batch_invariant=False)


def test_teacher_groups_share_duration_and_fit_lossless_prefill_budget():
    items = [Continuation(tuple(range(p)), tuple(range(t)))
             for p, t in ((2, 3), (1, 2), (1, 3), (3, 2), (4, 3))]
    packed = list(teacher_batches(items, logical_batch=2, physical_batch=4, max_prefill_tokens=7))
    assert packed == [((2, 0), (4,)), ((1, 3),)]
    with pytest.raises(ValueError, match="chunked prefill"):
        list(teacher_batches(items, logical_batch=2, physical_batch=4, max_prefill_tokens=3))


def test_teacher_scores_forced_tokens_and_conditional_greedy_match():
    def lp(value):
        return SimpleNamespace(logprob=value)

    correct = score_tokens((3,), [{3: lp(-.2)}], track_greedy=True)
    incorrect = score_tokens((3, 4), [{3: lp(-.5)}, {4: lp(-2.), 5: lp(-.4)}], track_greedy=True)
    assert correct.greedy_match and not incorrect.greedy_match
    assert incorrect.nll == 2.5
    totals = summarize_scores([correct, incorrect])
    assert totals["target_tokens"] == 3
    assert totals["mean_nll"] == pytest.approx(.9)
    assert totals["perplexity"] == pytest.approx(np.exp(.9))
    with pytest.raises(ValueError, match="score count"):
        score_tokens((3, 4), [{3: lp(-.5)}])


def test_teacher_nll_check_distinguishes_sequence_and_tokenwise_errors():
    reference = [Score((.5, 1.5)), Score((.9, 4.1))]
    measured = [Score((.7, 1.3)), Score((.8, 4.16))]
    assert sequence_nll_errors(reference, measured) == pytest.approx((.02, .2))
    with pytest.raises(ValueError, match="zip"):
        sequence_nll_errors(reference, [Score((.7,)), measured[1]])


@pytest.fixture
def renewal():
    return (np.full((48, 128), .0625), np.ones((48, 3, 128)), np.ones((48, 513)))


@pytest.fixture
def routes():
    rng = np.random.default_rng(42)
    logits = rng.normal(size=(4, 128)).astype(np.float32)
    scores = sigmoid(logits) + rng.normal(0, .03, 128).astype(np.float32)
    native = np.argsort(-scores, axis=1, kind="stable")[:, :8].astype(np.int32)
    resident = rng.random(128) < .3
    return native, logits, scores, resident


@pytest.mark.parametrize("policy", POLICIES)
def test_zero_strength_is_exact_native_route_and_weight_identity(policy, routes):
    cfg = PagingConfig(policy=policy)
    native, logits, _, _ = routes
    selected = select_routes(cfg, *routes)
    assert selected is native
    p = sigmoid(logits)
    assert np.array_equal(route_weights(p, selected, 8), route_weights(p, native, 8))


@pytest.mark.parametrize("policy", ("MoCCE", "Uniform Cache-Bias", *FACILITY, *SKIPPING, "CECAR-style"))
def test_routing_tradeoff_on_frozen_cache(policy, routes):
    cfg = PagingConfig(policy=policy)
    native, logits, scores, resident = routes
    scores = scores.copy()
    if policy in FACILITY:
        # Every row has the same resident floor and cold score improvements.
        scores[:] = scores[0]
        native = np.argsort(-scores, axis=1, kind="stable")[:, :8].astype(np.int32)
    if policy == "CECAR-style":
        values = np.linspace(0, 1, EXPERTS, dtype=np.float32)
        metric = lambda ids: (values * resident.astype(np.float32))[ids].sum()
    elif policy in SKIPPING:
        values = None
        metric = lambda ids: np.count_nonzero(ids < 0)
    else:
        values = None
        metric = lambda ids: resident[ids].sum()
    measurements = []
    for strength in (0., .1, .3, .8, 2., 4.):
        point = replace(cfg, **({"tau": strength} if policy in SKIPPING else {"lambda_": strength}))
        ids = select_routes(point, native, logits, scores, resident, chi=1.4, spread=1.7, values=values)
        weights = route_weights(sigmoid(logits), ids, 8.)
        assert (ids >= 0).any(1).all()
        np.testing.assert_allclose(weights.sum(1), 8., rtol=1.e-6)
        measurements.append(metric(ids))
    assert measurements == sorted(measurements)
    assert measurements[-1] > measurements[0]


def test_facility_prices_shared_cold_expert_once():
    scores = np.full((4, 128), .01, dtype=np.float32)
    scores[:, :8] = .5
    scores[:, 8] = .6
    resident = np.arange(128) < 8
    ids, active = facility_location(scores, resident, .25)
    assert active[8] and np.all(ids[:, 0] == 8)
    for row in scores:
        independent, active = facility_location(row[None], resident, .25)
        assert not active[8] and 8 not in independent
    np.testing.assert_array_equal(facility_location(scores, resident, .41)[0],
                                  np.tile(np.arange(8), (4, 1)))


@pytest.mark.parametrize("policy", LOSSLESS + ("Facility-Location", "CECAR-style"))
def test_packed_cache_bitwise_matches_independent_batches(policy, renewal):
    cfg = PagingConfig(policy=policy, c=8, logical_batch=4, lambda_=.35)
    sequential = [RoutingCoordinator(cfg, fit=renewal, chi=np.ones(48)) for _ in range(4)]
    packed = RoutingCoordinator(replace(cfg, physical_batch=16), fit=renewal, chi=np.ones(48))
    rng = np.random.default_rng(42)
    for j in list(range(len(VISITS))) * 3:
        logits = rng.normal(size=(16, 128)).astype(np.float32)
        scores = sigmoid(logits)
        native = np.argsort(-scores, axis=1, kind="stable")[:, :8].astype(np.int32)
        expected = np.concatenate([
            run.packed(j, native[4 * i:4 * i + 4], logits[4 * i:4 * i + 4], scores[4 * i:4 * i + 4])
            for i, run in enumerate(sequential)
        ])
        np.testing.assert_array_equal(packed.packed(j, native, logits, scores), expected)
    for i, run in enumerate(sequential):
        np.testing.assert_array_equal(packed.groups[i].snapshot(), run.groups[0].snapshot())
        assert packed.groups[i].misses == run.groups[0].misses
    packed.reset_cache()
    assert [group.misses for group in packed.groups] == [0] * 4


@pytest.mark.parametrize("mode", ("resident_sim", "humming_paged", "bf16_paged"))
@pytest.mark.parametrize("policy", ("B0a", "Unified-LRU", "Renewal"))
def test_slot_bounds_and_physical_deduplication(mode, policy, renewal):
    config = PagingConfig(policy=policy, mode=mode, c=8)
    assert sum(config.slot_counts) == 24 * config.c
    cfg = RoutingCoordinator(config, fit=renewal)
    native = np.tile(np.arange(8, dtype=np.int32), (4, 1))
    scores = np.ones((4, 128), np.float32)
    for j, (layer, _) in enumerate(VISITS):
        selected, waves = cfg.decide(j, 0, native, scores, scores)
        np.testing.assert_array_equal(selected, native)
        assert len(waves) == 1
        limit = config.slot_counts[int(mode == "humming_paged" and layer >= 20)]
        assert waves[0].slots.min() >= 0 and waves[0].slots.max() < limit
        assert len(waves[0].actions) in (0, 8)
    assert cfg.groups[0].misses >= 24 * 8
    if policy != "Renewal":
        assert cfg.groups[0].misses == 24 * 8


def test_b0a_active_union_streams_in_bounded_waves():
    route = np.arange(32, dtype=np.int32).reshape(4, 8)
    cfg = RoutingCoordinator(PagingConfig(policy="B0a", c=8))
    _, waves = cfg.decide(0, 0, route)
    assert len(waves) == 4
    assert sum(len(w.actions) for w in waves) == 32
    assert all(w.slots.max() < 8 for w in waves)
    np.testing.assert_array_equal(np.maximum.reduce([w.ids for w in waves]), route)
    np.testing.assert_array_equal(np.maximum.reduce(list(expert_waves(route, 8))), route)


def test_short_prefill_and_packed_decode_use_scheduler_phase():
    assert dispatch_phase(4, 4) == "decode"
    assert dispatch_phase(5, 4) == "prefill"
    assert dispatch_phase(1, 4, prefill=True) == "prefill"
    assert dispatch_phase(16, 16) == "decode"
    cfg = PagingConfig(physical_batch=8, logical_batch=4)
    batch = SimpleNamespace(req_ids=["b", "a", "c"], has_prefill=True, num_tokens=6,
                            is_prefilling_np=np.ones(3, bool),
                            num_computed_prefill_tokens_np=np.zeros(3, int),
                            prefill_len_np=np.array([1, 3, 2]),
                            query_start_loc_np=np.array([0, 1, 4, 6]))
    layout = BatchLayout.from_input_batch(batch, {"a": 0, "b": 1, "c": 4}, cfg)
    assert layout.phase == "prefill"
    assert tuple(group.tolist() for group in layout.groups) == ([3, 0], [5])
    assert layout.all_rows == ((0, 1, 2, 3), (4, 5))
    with pytest.raises(ValueError, match="one decode token"):
        batch.has_prefill = False
        BatchLayout.from_input_batch(batch, {"a": 0, "b": 1, "c": 4}, cfg)
    with pytest.raises(ValueError, match="multiple"):
        PagingConfig(physical_batch=5, logical_batch=4)
    with pytest.raises(ValueError, match="resident_sim"):
        PagingConfig(physical_batch=8, logical_batch=4, mode="humming_paged")


@pytest.mark.parametrize("policy,mode", (
    ("Facility-Location", "one_sided"), ("Facility-Location-NoChi", "ones"),
    ("Facility-Location-TwoSided", "two_sided"),
))
def test_sensitivity_modes(policy, mode):
    assert PagingConfig(policy=policy).sensitivity_mode == mode


def test_logical_group_kernel_preserves_original_rows_and_padding():
    runtime = SimpleNamespace(operator_rows=(torch.tensor([0, 3]), slice(1, 3)),
                              layout=SimpleNamespace(tokens=4))
    hidden = torch.arange(5, dtype=torch.float32)[:, None]

    def operation(group, out):
        assert out is None
        return group - group[0]

    out = PagingRuntime._by_logical_group(runtime, operation, (hidden,), axis=0)
    torch.testing.assert_close(out.flatten(), torch.tensor([0., 0., 1., 3., 0.]))


def test_packed_message_gate_receives_contiguous_message_groups():
    runtime = object.__new__(PagingRuntime)
    runtime.operator_rows = (slice(0, 2), slice(2, 4))
    runtime.layout = SimpleNamespace(tokens=4)
    messages = torch.arange(24, dtype=torch.float32).reshape(3, 4, 2)
    dest = torch.ones((1, 4, 2)).expand_as(messages)

    def native_blend(streams, target, source, norm_weight, norm_eps):
        assert source.is_contiguous() and target.shape == source.shape
        assert target.stride(1) == target.shape[-1] and target.stride(2) == 1
        return target + source

    layer = SimpleNamespace(blend=native_blend)
    runtime._attach_blend(layer)
    torch.testing.assert_close(layer.blend(slice(0, 3), dest, messages, None, 1.e-6), dest + messages)


def test_bf16_page_size_and_quantization_scales():
    assert 2 * (2304 * 2304 + 2304 * 1152) == PAGE_BYTES == 15_925_248
    nibbles = torch.tensor([0x91, 0xA2, 0xB3, 0xC4, 0xD5, 0xE6, 0xF7, 0x80],
                           dtype=torch.uint8).reshape(1, 1, -1)
    scales = torch.full((1, 1, 1), 2., dtype=torch.float8_e4m3fn)
    result = dequantize_projection(nibbles, scales, torch.tensor([.25]))
    expected = torch.tensor([.5, -.5, 1., -1., 1.5, -1.5, 2., -2., 3., -3., 4., -4.,
                             6., -6., 0., -0.], dtype=torch.bfloat16) * .5
    assert torch.equal(result.flatten(), expected)
    mxfp8 = torch.full((1, 1, 64), 1.5, dtype=torch.float8_e4m3fn)
    exponents = torch.tensor([[[126, 130]]], dtype=torch.uint8)
    output = dequantize_projection(mxfp8, exponents)
    assert torch.equal(output.flatten(), torch.tensor([.75] * 32 + [12.] * 32, dtype=torch.bfloat16))


@pytest.mark.parametrize("mode,groups", (("resident_sim", 4), ("humming_paged", 1), ("bf16_paged", 1)))
@pytest.mark.parametrize("policy", ("Renewal", "Facility-Location", "AdapMoE", "Unified-LRU",
                                     "Drop-Miss", "Uniform Cache-Bias", "CECAR-style", "MoCCE"))
def test_decode_packet_matches_reference_planning(mode, groups, policy, renewal):
    config = PagingConfig(mode=mode, policy=policy, physical_batch=groups * 4, lambda_=.35, tau=.2)
    old = RoutingCoordinator(config, fit=renewal, chi=np.ones(48), mocce=np.ones(24))
    fast = RoutingCoordinator(config, fit=renewal, chi=np.ones(48), mocce=np.ones(24))
    random = np.random.default_rng(69)
    rows = groups * 4
    members = np.arange(rows, dtype=np.int32).reshape(4, groups).T.copy()
    selected = np.empty((rows, 8), np.int32)
    slots = np.empty_like(selected)
    actions = np.empty((32, 2), np.int32)
    for visit in list(range(48)) * 2:
        z = random.normal(size=(rows, 128)).astype(np.float32)
        scores = sigmoid(z)
        native = np.argsort(-scores, axis=1, kind="stable")[:, :8].astype(np.int32)
        turn = random.random((rows, 12, 128), dtype=np.float32) if visit in (18, 30) else None
        delayed = scores if turn is not None else None
        roll = scores if 18 <= visit < 41 and visit != 29 else None
        fields = (turn, roll, delayed, z)
        offsets, cursor = [], 136
        for a in fields:
            offsets.append(0 if a is None else cursor)
            if a is not None:
                cursor += a.size // rows
        packet = np.empty((rows, cursor), np.float32)
        packet.view(np.int32)[:, :8] = native
        packet[:, 8:136] = scores
        for a, start in zip(fields, offsets, strict=True):
            if a is not None:
                packet[:, start:start + a.size // rows] = a.reshape(rows, -1)

        count, changed = fast.plan_decode(visit, packet, members, offsets, selected, slots, actions, bias=np.zeros(128, np.float32))
        expected = np.empty_like(selected)
        expected_count = 0
        for g, indices in enumerate(members):
            expected[indices], (wave,) = old.decide(
                visit, g, native[indices], z[indices], scores[indices],
                turn=None if turn is None else turn[indices], roll=None if roll is None else roll[indices],
                delayed=None if delayed is None else delayed[indices],
            )
            expected_count += len(wave.actions)
            np.testing.assert_array_equal(slots[indices], wave.slots)
            if groups == 1:
                np.testing.assert_array_equal(actions[:count], wave.actions)
        assert count == expected_count
        assert changed == (not np.array_equal(expected, native))
        np.testing.assert_array_equal(selected, expected)
        np.testing.assert_array_equal(route_weights(sigmoid(z), selected, 1.),
                                      route_weights(sigmoid(z), expected, 1.))
    for a, b in zip(fast.groups, old.groups, strict=True):
        assert a.misses == b.misses
        np.testing.assert_array_equal(a.snapshot(), b.snapshot())


@pytest.mark.parametrize('policy', ['Facility-Location', 'Uniform Cache-Bias', 'MoCCE',
                                    'CECAR-style', 'Drop-Miss', 'AdapMoE', 'SwapMoE', 'MoE-CORE'])
def test_mixed_steps_and_staggered_group_reset_match_isolated_groups(policy, renewal):
    from loopswap.vllm.routing_policies import plan_mixed_groups
    config = PagingConfig(policy=policy, physical_batch=12, lambda_=.35, tau=.2)
    packed = RoutingCoordinator(config, fit=renewal, chi=np.ones(48), mocce=np.ones(24))
    references = [RoutingCoordinator(replace(config, physical_batch=4), fit=renewal,
                    chi=np.ones(48), mocce=np.ones(24)) for _ in range(3)]
    rng = np.random.default_rng(1047)
    # New groups arrive while older groups decode. Slots 0 and 1 are recycled
    # independently; slot 2's complete calendar must remain untouched.
    schedules = [({0, 1}, set()), ({2}, {0, 1}), (set(), {0, 1, 2}),
                 ({0}, {1, 2}), ({1}, {0, 2}), (set(), {0, 1, 2})]
    for step, (prefills, decodes) in enumerate(schedules):
        if step in (3, 4):
            group = 0 if step == 3 else 1
            before = [cache.snapshot().copy() for cache in packed.groups]
            packed.reset_group(group)
            references[group].reset_group(0)
            for other in set(range(3)) - {group}:
                np.testing.assert_array_equal(packed.groups[other].snapshot(), before[other])
        requests, starts, phases, lengths, lanes = [], [0], [], [], {}
        # Interleave request rows to test physical-slot mapping independently
        # from scheduler order; prefills have varying multi-token query spans.
        for lane in range(4):
            for group in sorted(prefills | decodes):
                request = f'{group}:{lane}'
                requests.append(request)
                length = lane + 2 if group in prefills else 1
                starts.append(starts[-1] + length)
                phases.append(group in prefills)
                lengths.append(length if group in prefills else 5)
                lanes[request] = group * 4 + lane
        batch = SimpleNamespace(req_ids=requests, has_prefill=bool(prefills), num_tokens=starts[-1],
            query_start_loc_np=np.array(starts), is_prefilling_np=np.array(phases),
            num_computed_prefill_tokens_np=np.array([0 if phase else 5 for phase in phases]),
            prefill_len_np=np.array(lengths))
        layout = BatchLayout.from_input_batch(batch, lanes, config)
        assert layout.phase == ('mixed' if prefills and decodes else 'prefill' if prefills else 'decode')
        for visit in range(48):
            z = rng.normal(size=(batch.num_tokens, 128)).astype(np.float32)
            scores = sigmoid(z)
            native = np.argsort(-scores, axis=1, kind='stable')[:, :8].astype(np.int32)
            packet = np.empty((batch.num_tokens, 264), np.float32)
            packet.view(np.int32)[:, :8] = native
            packet[:, 8:136] = scores
            packet[:, 136:] = z
            selected = np.empty_like(native)
            slots = np.empty_like(native)
            actions = np.empty((32, 2), np.int32)
            plan_mixed_groups(packed, visit, packet, layout.members, layout.prefill_groups,
                              [0,0,0,136], selected, slots, actions, bias=np.zeros(128,np.float32))
            expected = native.copy()
            for group in prefills | decodes:
                indices = (layout.prefill_groups[group] if group in prefills else
                           layout.members[group][layout.members[group] >= 0])
                if policy in ('SwapMoE', 'MoE-CORE') and group in decodes:
                    local_packet = np.ascontiguousarray(packet[indices])
                    local_packet.view(np.int32)[:, :8] = native[indices]
                    chosen = np.empty((4,8), np.int32)
                    references[group].plan_decode(visit, local_packet, np.arange(4,dtype=np.int32)[None,:],
                        [0,0,0,136], chosen, np.empty_like(chosen), actions)
                else:
                    chosen, _ = references[group].decide(visit, 0, native[indices], z[indices], scores[indices],
                        lossless=group in prefills, bias=np.zeros(128, np.float32))
                expected[indices] = chosen
                np.testing.assert_array_equal(packed.groups[group].snapshot(), references[group].groups[0].snapshot())
                assert packed.groups[group].misses == references[group].groups[0].misses
            if policy in ('SwapMoE', 'MoE-CORE') and prefills:
                packed.observe_prefill(visit, native, replace(layout, groups=layout.prefill_groups))
                for group in prefills:
                    spans = [(starts[i], starts[i+1]) for i, request in enumerate(requests)
                             if lanes[request] // 4 == group]
                    row_ids = np.concatenate([np.arange(begin,end) for begin,end in spans])
                    ends = np.cumsum([end-begin for begin,end in spans])
                    local_layout = SimpleNamespace(groups=(ends-1,),
                        prefill_spans=tuple(zip(np.r_[0,ends[:-1]],ends)))
                    references[group].observe_prefill(visit, native[row_ids], local_layout)
                    np.testing.assert_array_equal(packed.groups[group].snapshot(), references[group].groups[0].snapshot())
                    if policy == 'SwapMoE':
                        np.testing.assert_array_equal(packed.groups[group].counts, references[group].groups[0].counts)
            np.testing.assert_array_equal(selected, expected)
            np.testing.assert_array_equal(route_weights(sigmoid(z), selected, 1.),
                                          route_weights(sigmoid(z), expected, 1.))
    packed.close()
    for reference in references:
        reference.close()


def test_chunked_prefill_hands_off_only_final_tokens():
    config = PagingConfig(physical_batch=8)
    batch = SimpleNamespace(req_ids=['prefill', 'decode'], has_prefill=True, num_tokens=4,
        query_start_loc_np=np.array([0,3,4]), is_prefilling_np=np.array([True,False]),
        num_computed_prefill_tokens_np=np.array([0,5]), prefill_len_np=np.array([6,5]))
    layout = BatchLayout.from_input_batch(batch, {'prefill':0, 'decode':4}, config)
    assert layout.phase == 'mixed'
    assert not len(layout.prefill_groups[0])
    assert layout.members[1].tolist() == [3,-1,-1,-1]
    batch.num_computed_prefill_tokens_np[0] = 3
    layout = BatchLayout.from_input_batch(batch, {'prefill':0, 'decode':4}, config)
    assert layout.prefill_groups[0].tolist() == [2]
    assert layout.prefill_spans == ((0,3),)


def test_fused_resident_rows_and_linear_use_one_physical_call():
    runtime = object.__new__(PagingRuntime)
    runtime.operator_rows = ()
    runtime.layout = SimpleNamespace(tokens=5)
    x = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    calls = []
    def linear(hidden, out):
        calls.append(hidden.shape[0])
        return hidden + 1
    torch.testing.assert_close(runtime._by_logical_group(linear, (x,), 0), x + 1)
    assert calls == [6]
    ids = torch.zeros((6, 8), dtype=torch.int32)
    ids[-1] = -1
    weights = torch.ones(48)
    from loopswap.vllm.expert_pool import _packed_indices
    src = _packed_indices(ids)
    assert (src[-8:] == -1).all()
    def rows(layer, hidden, selected, gains, indices):
        assert hidden is x and selected is ids and gains is weights and indices is src
        calls.append(len(hidden))
        return hidden
    runtime.backend = SimpleNamespace(rows=rows)
    assert runtime._resident_rows(0, x, ids, weights, src) is x
    assert calls == [6, 6]


def uniform_fit():
    return (np.full((48, 128), .0625), np.ones((48, 3, 128)), np.ones((48, 513)))


@pytest.mark.parametrize('policy', ['MoCCE', 'Uniform Cache-Bias', 'Facility-Location'])
def test_override_preserves_selector_and_matches_unified_lru(policy):
    rng = np.random.default_rng(42)
    config = PagingConfig(policy=policy, lambda_=.35, eviction='unified_lru')
    routed = RoutingCoordinator(config, fit=uniform_fit(), chi=np.ones(48), mocce=np.ones(24))
    reference = RoutingCoordinator(PagingConfig(policy='Unified-LRU'))
    for step in range(144):
        j = step % 48
        from loopswap.core.schedule import VISITS
        layer = VISITS[j][0]
        logits = rng.normal(size=(4, 128)).astype(np.float32)
        scores = sigmoid(logits)
        native = np.argsort(-scores, axis=1, kind='stable')[:, :8].astype(np.int32)
        resident = routed.groups[0].resident(layer)
        expected = select_routes(config, native, logits, scores, resident, spread=1.)
        np.testing.assert_array_equal(expected, select_routes(replace(config, eviction='auto'),
                                      native, logits, scores, resident, spread=1.))
        actual, _ = routed.decide(j, 0, native, logits, scores)
        reference.decide(j, 0, expected, scores=scores, lossless=True)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(routed.groups[0].snapshot(), reference.groups[0].snapshot())
    assert routed.groups[0].misses == reference.groups[0].misses
    routed.close()
    reference.close()


def test_schedule_evicts_furthest_layer_before_lru():
    lib = paging_library()
    pool = RenewalPool(16, 0, None, lib, method='Unified-LRU')
    lib.paged_set_eviction(pool.ptr, 3, 1)
    ids = np.arange(8, dtype=np.uint8)[None, :]
    actions = np.empty((8, 2), np.int32)
    slots = np.empty((1, 8), np.int32)
    for j in range(3):
        count = lib.renewal_demand_batch(pool.ptr, j, 1, address(ids), None, 0, None, 0,
                                      None, 0, None, 0, None, address(actions), address(slots))
        assert count == 8
    snapshot = np.empty((24, 128), np.int32)
    lib.paged_renewal_slots(pool.ptr, address(snapshot))
    assert (snapshot[0, :8] >= 0).all()
    assert (snapshot[1] == -1).all()
    assert (snapshot[2, :8] >= 0).all()
    pool.close()


@pytest.mark.parametrize('eviction', ['schedule_lru', 'loopswap_ema'])
def test_lossless_online_policies_need_no_offline_calibration(tmp_path, eviction):
    config = PagingConfig(eviction=eviction, renewal_path=tmp_path/'absent.npz',
                          sensitivity_path=tmp_path/'absent.json')
    coordinator = RoutingCoordinator(config)
    native = np.tile(np.arange(8, dtype=np.int32), (4, 1))
    for j in range(48):
        selected, _ = coordinator.decide(j, 0, native, scores=np.ones((4, 128), np.float32))
        np.testing.assert_array_equal(selected, native)
    coordinator.close()


def test_online_ema_updates_visit_and_age_rates(tmp_path):
    bridge = Path(__file__).resolve().parents[1]/'src/loopswap/vllm/cache_bridge.cpp'
    source = tmp_path/'ema.cpp'
    source.write_text(f'''#include "{bridge}"
#include <cassert>
int main() {{
    std::vector<double> prior(48*128, .0625), transition(48*3*128, 1.), ages(48*513, 1.);
    renewal::Pool p(16, 0, prior.data(), transition.data(), ages.data(), renewal::periodic, nullptr, nullptr);
    paged_set_eviction(&p, 4, 1);
    uint8_t ids[8]{{0,1,2,3,4,5,6,7}};
    int actions[16], slots[8], matched;
    p.demand_batch(0,1,ids,nullptr,0,nullptr,0,nullptr,0,nullptr,0,nullptr,actions,slots,matched);
    assert(std::abs(p.states[0].context[0]-(.95*.0625+.05))<1e-14);
    assert(std::abs(p.states[0].context[8]-.95*.0625)<1e-14);
    assert(p.ema_last[0][0]==0 && p.ema_last[0][8]==-1);
    assert(p.ema_age[0][1]==.0625);
    assert(p.states[1].context[0]==.0625);
}}''')
    binary = tmp_path/'ema'
    subprocess.run(['c++', '-O2', '-std=c++17', str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


@pytest.mark.parametrize('batch,k', [(1, 1), (2, 1), (2, 2)])
def test_dual_upper_bounds_exact_bruteforce(batch, k):
    rng = np.random.default_rng(729)
    for _ in range(30):
        scores = rng.normal(size=(batch, 5))
        resident = rng.random(5) < .4
        price = rng.uniform(0, 2)
        selected = np.argsort(-scores, axis=1)[:, :k]
        report = certificate(scores, resident, selected, price)
        optimum = -np.inf
        for routes in product(list(combinations(range(5), k)), repeat=batch):
            routes = np.asarray(routes)
            cold = np.unique(routes[~resident[routes]])
            value = np.take_along_axis(scores, routes, axis=1).sum() - price * len(cold)
            optimum = max(optimum, value)
        assert report['dual_upper'] >= optimum - 1e-12
        assert report['duality_gap'] >= -1e-12
        assert report['cold_admissions'] <= batch*k


def test_dual_certificate_tight_and_invalid_routes():
    scores = np.array([[2., 1., 0.], [2., 1., 0.]])
    report = certificate(scores, np.zeros(3, bool), np.array([[0], [0]]), .5)
    # A selected-score floor need not certify every optimum: the shared cold cost matters.
    assert report['dual_upper'] >= report['objective']
    exact = certificate(scores, np.ones(3, bool), np.array([[0], [0]]), .5)
    assert exact['certificate_hit'] and exact['duality_gap'] == 0
    with pytest.raises(ValueError):
        certificate(scores, np.zeros(3, bool), np.array([[0, 0], [0, 1]]), .5)


def test_separable_sensitivity_scales_price_without_changing_default():
    rng = np.random.default_rng(8)
    logits = rng.normal(size=(4, 128)).astype(np.float32)
    scores = sigmoid(logits)
    native = np.argsort(-scores, axis=1)[:, :8]
    resident = rng.random(128) < .5
    for policy in ('MoCCE', 'Uniform Cache-Bias'):
        base = PagingConfig(policy=policy, lambda_=.4)
        actual = select_routes(replace(base, separable_chi=True), native, logits, scores,
                               resident, chi=2., spread=1.)
        expected = select_routes(replace(base, lambda_=.2), native, logits, scores,
                                 resident, spread=1.)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(select_routes(base, native, logits, scores, resident, chi=2., spread=1.),
                                      select_routes(base, native, logits, scores, resident, chi=1., spread=1.))


def test_slack_gate_uses_actual_page_size():
    from types import SimpleNamespace

    from loopswap.vllm.prefetch import stage_prefetch
    calls = []
    class Library:
        def paged_prefetch_stage(self, pool, j, target, theta, budget, actions):
            calls.append(budget)
            return 0
    group = SimpleNamespace(pools=[SimpleNamespace(ptr=0)], _bank=lambda _: 0)
    coordinator = SimpleNamespace(config=PagingConfig(mode='bf16_paged', prefetch_pmax=4),
                                  groups=[group], lib=Library(), page_bytes=20_000_000)
    assert stage_prefetch(coordinator, 0) == []
    assert calls == [1]


@pytest.fixture
def fit():
    return (np.full((48,128), .0625), np.ones((48,3,128)), np.ones((48,513)))


def scores_and_ids(rng, batch=4):
    scores=rng.uniform(.01,1,(batch,128)).astype(np.float32)
    return scores,np.argsort(-scores,axis=1,kind='stable')[:,:8].astype(np.int32)


@pytest.mark.parametrize('mode',['bf16_paged','humming_paged','resident_sim'])
@pytest.mark.parametrize('policy',['Unified-LFU','Pre-gated MoE','MoE-CORE'])
def test_added_demand_preserves_native_routes_and_slot_bijection(mode,policy,fit):
    cfg=PagingConfig(policy=policy,mode=mode,c=16)
    coord=RoutingCoordinator(cfg,fit=fit)
    rng=np.random.default_rng(112)
    for j in list(range(48))*3:
        scores,ids=scores_and_ids(rng)
        selected,waves=coord.decide(j,0,ids,scores=scores,lossless=True)
        assert np.array_equal(selected,ids)
        wave,=waves
        layer=VISITS[j][0]
        snapshot=coord.groups[0].snapshot()
        assert np.array_equal(wave.slots,snapshot[layer,ids])
        bank=int(mode=='humming_paged' and layer>=20)
        assert wave.slots.min()>=0 and wave.slots.max()<cfg.slot_counts[bank]
        assert len(np.unique(wave.actions[:,0]))==len(wave.actions)
        layers=range(24) if mode!='humming_paged' else range(20) if bank==0 else range(20,24)
        slots=snapshot[list(layers)]
        occupied=slots[slots>=0]
        assert len(np.unique(occupied))==len(occupied)
    coord.close()


@pytest.mark.parametrize('mode',['bf16_paged','humming_paged'])
def test_virtual_core_fixed_budget_and_refresh(mode):
    config=PagingConfig(policy='SwapMoE',lambda_=1,mode=mode,refresh_interval=1)
    core=VirtualCore(config)
    core.counts[:,40:48]=10
    core.refresh()
    assert (core.snapshot()>=0).sum()==24*16
    assert (core.snapshot()[:,40:48]>=0).all()
    core.pending.clear()
    rng=np.random.default_rng(29)
    for j in list(range(48))*2:
        scores,ids=scores_and_ids(rng)
        selected,(wave,)=core.decode(j,ids,scores)
        assert np.array_equal(wave.slots,core.location[VISITS[j][0],selected])
        assert (wave.slots>=0).all()
        assert all(len(set(row))==8 for row in selected)
        assert (core.snapshot()>=0).sum()==384
        assert all((bank>=0).all() for bank in core.occupants)
    assert core.token==2


def test_core_substitution_only_low_score_misses_and_no_duplicates():
    cfg=PagingConfig(policy='MoE-CORE',tau=.1)
    scores=np.full((1,128),.01,np.float32)
    scores[0,:7]=.9
    scores[0,7:11]=[.52,.50,.49,.48]
    ids=np.arange(8,dtype=np.int32)[None]
    resident=np.zeros(128,bool)
    resident[[0,1,2,3,4,5,6,9,10]]=True
    selected=substitute_routes(cfg,ids,scores,resident)
    assert selected.tolist()==[[0,1,2,3,4,5,6,9]]
    assert substitute_routes(replace(cfg,tau=0),ids,scores,resident) is ids
    resident[2]=False
    assert substitute_routes(cfg,ids,scores,resident)[0,2]==2


def test_layer_quotas_use_train_popularity_and_preserve_banked_budget(fit):
    prior=fit[0].copy()
    prior[0,:]=1
    quotas,_=layer_quotas(prior,(320,64))
    assert quotas[:20].sum()==320 and quotas[20:].sum()==64
    assert min(quotas)>=8 and max(quotas)<=128
    assert quotas[0]>quotas[1]


def test_oracle_labels_agree_with_brute_force_physical_next_use():
    rng=np.random.default_rng(9)
    events=np.stack([scores_and_ids(rng,2)[1] for _ in range(96)])
    future=oracle_next_use(events)
    for i in range(96):
        for b in range(2):
            for k in range(8):
                e=events[i,b,k]
                expected=next((j for j in range(i+1,96)
                    if VISITS[j%48][0]==VISITS[i%48][0] and e in events[j]),96)
                assert future[i,b,k]==expected


@pytest.mark.parametrize('mode',['bf16_paged','humming_paged'])
def test_oracle_prefill_does_not_consume_decode_and_rejects_divergence(mode):
    rng=np.random.default_rng(3)
    events=np.stack([scores_and_ids(rng)[1] for _ in range(96)])
    coord=AdditionalCoordinator(PagingConfig(policy='Belady Oracle',mode=mode))
    coord.set_oracle(events)
    for j in range(48):
        coord.decide(j,0,events[j],lossless=True)
    assert coord.oracle_cursor==0
    for i,ids in enumerate(events):
        selected,(wave,)=coord.decide(i%48,0,ids)
        assert np.array_equal(selected,ids) and (wave.slots>=0).all()
    with pytest.raises(RuntimeError,match='diverged'):
        coord.decide(0,0,events[0])
    coord.reset_cache()
    assert coord.oracle_cursor==0
    wrong=events[0].copy()
    wrong[0,0]=(wrong[0,0]+1)%128
    with pytest.raises(RuntimeError,match='diverged'):
        coord.decide(0,0,wrong)
    coord.close()


def test_added_packed_core_caches_match_independent_groups(fit):
    cfg=PagingConfig(policy='MoE-CORE',tau=.1)
    independent=[RoutingCoordinator(cfg,fit=fit) for _ in range(2)]
    packed=RoutingCoordinator(replace(cfg,physical_batch=8),fit=fit)
    rng=np.random.default_rng(66)
    for j in list(range(48))*2:
        scores,ids=scores_and_ids(rng,8)
        expected=np.concatenate([c.packed(j,ids[i*4:i*4+4],scores=scores[i*4:i*4+4])
            for i,c in enumerate(independent)])
        assert np.array_equal(expected,packed.packed(j,ids,scores=scores))
        for i,c in enumerate(independent):
            assert np.array_equal(c.groups[0].snapshot(),packed.groups[i].snapshot())
    for c in [*independent,packed]:
        c.close()


def test_split_retries_keep_partial_last_group_intact():
    left,right=split_groups(list(range(30)))
    assert left==list(range(16)) and right==list(range(16,30))
    with pytest.raises(KVPressure,match='one logical group'):
        split_groups([0,1])


def test_preemption_guard_aborts_before_scheduler_mutates_and_restores_hook():
    calls=[]
    scheduler=SimpleNamespace(_preempt_request=lambda *args: calls.append(args))
    llm=SimpleNamespace(llm_engine=SimpleNamespace(engine_core=SimpleNamespace(
        engine_core=SimpleNamespace(scheduler=scheduler,batch_queue=None))))
    with pytest.raises(KVPressure):
        with reject_preemption(llm) as count:
            scheduler._preempt_request('request')
    assert count==[1] and not calls
    scheduler._preempt_request('request')
    assert calls==[('request',)]


@pytest.mark.parametrize('mode',['bf16_paged','humming_paged','resident_sim'])
def test_infinity_causal_prefetch_stays_inside_reserved_budget(mode):
    from loopswap.inkling_renewal import coactivation
    rng=np.random.default_rng(97)
    routes=np.stack([scores_and_ids(rng)[1] for _ in range(48*2)]).reshape(2,48,4,8)
    correlation=coactivation(routes.transpose(2,0,1,3))
    cfg=PagingConfig(policy='MoE-Infinity',mode=mode)
    coord=AdditionalCoordinator(cfg,correlation=correlation)
    group=coord.groups[0]
    for token in range(2):
        for j in range(48):
            ids=routes[token,j]
            selected,(wave,)=coord.decide(j,0,ids)
            assert np.array_equal(selected,ids)
            target,actions=group.stage(j,[16_000_000]*24)
            bank=int(mode=='humming_paged' and target>=20)
            assert len(actions)<=4
            if len(actions):
                assert actions[:,1].min()>=0 and actions[:,1].max()<cfg.slot_counts[bank]
                snapshot=group.snapshot()
                layers=range(24) if mode!='humming_paged' else range(20) if bank==0 else range(20,24)
                assert not np.isin(actions[:,1],snapshot[list(layers)]).any()
    coord.close()


def test_oracle_packed_groups_have_independent_cursors():
    rng=np.random.default_rng(20)
    calendars=[np.stack([scores_and_ids(rng,1)[1] for _ in range(48)]) for _ in range(2)]
    cfg=PagingConfig(policy='Belady Oracle',logical_batch=1,physical_batch=2)
    coord=AdditionalCoordinator(cfg)
    coord.set_oracle(calendars)
    for j in range(48):
        for group in range(2):
            coord.decide(j,group,calendars[group][j],lossless=True)
    for j in range(48):
        for group in range(2):
            selected,_=coord.decide(j,group,calendars[group][j])
            assert np.array_equal(selected,calendars[group][j])
    assert coord.oracle_cursor.tolist()==[48,48]
    coord.close()
