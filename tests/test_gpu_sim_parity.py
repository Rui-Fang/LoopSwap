"""H200 parity gate: independent CPU planner versus graph-replayed GPU state."""
from types import SimpleNamespace
import time

import numpy as np
import pytest
import torch

from loopswap.core.schedule import VISITS
from loopswap.vllm.gpu_sim import GPUSimulator, history_chunks
from loopswap.vllm.routing_policies import (
    PagingConfig, RoutingCoordinator, plan_mixed_groups, route_weights, sigmoid,
)


def test_history_storage_bound():
    # Include one prefill handoff and 16,384 generated tokens, with all tails full.
    chunks = history_chunks(16385)
    assert chunks*64*16*4*48 < 512*1024**2
    with pytest.raises(ValueError):
        history_chunks(0)


def test_reset_inference_tensors_outside_worker_context():
    gpu = GPUSimulator.__new__(GPUSimulator)
    gpu.config = SimpleNamespace(num_groups=2)
    with torch.inference_mode():
        gpu.state = torch.zeros((2, 8), dtype=torch.uint8)
        gpu.template = torch.ones((1, 8), dtype=torch.uint8)
    gpu.reset_cache()
    assert torch.equal(gpu.state, torch.ones_like(gpu.state))
    with torch.inference_mode():
        gpu.state.zero_()
    gpu.reset_group(1)
    assert torch.equal(gpu.state[0], torch.zeros_like(gpu.state[0]))
    assert torch.equal(gpu.state[1], torch.ones_like(gpu.state[1]))


def test_metadata_5000_uploads_without_buffer_allocations(monkeypatch):
    gpu = GPUSimulator.__new__(GPUSimulator)
    gpu.config = SimpleNamespace(num_groups=16)
    target = torch.empty((16, 16), dtype=torch.int32)
    pointer = target.data_ptr()
    calls = []

    class Destination:
        def copy_(self, source, *, non_blocking):
            assert not source.is_pinned()
            assert source.device.type == 'cpu'
            assert non_blocking
            target.copy_(source)
            calls.append(source.data_ptr())

    gpu.metadata = Destination()
    def forbidden(*args, **kwargs):
        raise AssertionError('Metadata upload allocated a buffer or CUDA object')

    for name in ('empty', 'empty_like', 'zeros', 'ones', 'full', 'tensor'):
        monkeypatch.setattr(torch, name, forbidden)
    monkeypatch.setattr(torch.Tensor, 'pin_memory', forbidden)
    monkeypatch.setattr(torch.Tensor, 'to', forbidden)
    monkeypatch.setattr(torch.cuda, 'Event', forbidden)
    monkeypatch.setattr(torch.cuda, 'Stream', forbidden)
    array = np.zeros((16, 16), dtype=np.int32)
    for step in range(5000):
        array.fill(step)
        gpu.set_metadata(array)
        assert target.data_ptr() == pointer
        np.testing.assert_array_equal(target.numpy(), array)
    assert len(calls) == 5000
    assert set(calls) == {array.ctypes.data}
    with pytest.raises(ValueError, match='scheduler metadata'):
        gpu.set_metadata(array[:, :4])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='H200 CUDA parity test')
def test_reference_float_math():
    from loopswap.vllm.gpu_sim import extension

    rng = np.random.default_rng(42)
    values = np.concatenate((rng.uniform(-80., 80., 65536),
                             rng.normal(0., 2., 65536), [0.])).astype(np.float32)
    actual = extension().math_probe(torch.tensor(values, device='cuda')).cpu().numpy()
    np.testing.assert_array_equal(actual[:, 0], np.exp(values), err_msg='NumPy SIMD exp')
    np.testing.assert_array_equal(actual[:, 1], -np.logaddexp(np.float32(0), -values), err_msg='NumPy logaddexp')
    np.testing.assert_array_equal(actual[:, 2], sigmoid(values), err_msg='NumPy sigmoid')


CASES = [
    ('Facility-Location', 'one_sided', .35, 0.),
    ('MoCCE', 'one_sided', .35, 0.),
    ('CECAR-style', 'one_sided', .55, 0.),
    ('Uniform Cache-Bias', 'one_sided', .35, 0.),
    ('Drop-Miss', 'one_sided', 0., .14),
    ('AdapMoE', 'one_sided', 0., .20),
    ('SwapMoE', 'one_sided', 1., 0.),
    ('MoE-CORE', 'one_sided', 0., .15),
    ('Facility-Location', 'ones', .55, 0.),
    ('Facility-Location', 'two_sided', .55, 0.),
]


def make_layout(rng, token, groups=8):
    prefill = set(range(groups)) if token == 0 else {2} if token == 17 else {4} if token == 33 else {0} if token == 49 else set()
    requests = []
    for g in range(groups):
        batch = 4 if g in prefill or token % 9 < 6 else 2 + (g % 2)
        for b in range(batch):
            requests.append((g, b, 3 if g in prefill else 1))
    rng.shuffle(requests)
    tails, members, spans = [[] for _ in range(groups)], np.full((groups, 4), -1, np.int32), []
    metadata = np.full((groups, 16), -1, np.int32)
    cursor = 0
    for g, b, length in requests:
        if g in prefill:
            tails[g].append((b, cursor+length-1))
            metadata[g, 8+2*b:10+2*b] = cursor, cursor+length
            spans.append((cursor, cursor+length))
        else:
            members[g, b] = cursor
        cursor += length
    tails = tuple(np.array([row for _, row in sorted(group)], dtype=np.intp) for group in tails)
    metadata[:, :4] = members
    for g, rows in enumerate(tails):
        metadata[g, 4:4+len(rows)] = rows
    layout = SimpleNamespace(groups=tails, prefill_groups=tails, prefill_spans=tuple(spans))
    return prefill, metadata, members, layout, cursor


@pytest.mark.skipif(not torch.cuda.is_available(), reason='H200 CUDA parity test')
@pytest.mark.parametrize('policy,chi_mode,price,tau', CASES, ids=[f'{p}-{c}' for p,c,_,_ in CASES])
def test_gpu_matches_cpu_multigroup(policy, chi_mode, price, tau):
    from loopswap.vllm.plugin import _normalize_weights

    rng = np.random.default_rng(20261203)
    config = PagingConfig(policy=policy, mode='resident_sim', physical_batch=32, c=16,
                          lambda_=price, tau=tau, chi_mode=chi_mode, refresh_interval=8)
    fit = (rng.uniform(.02, .12, (48, 128)), rng.uniform(.3, 3., (48, 3, 128)),
           rng.uniform(.4, 2., (48, 513)))
    cpu = RoutingCoordinator(config, fit=fit, chi=np.linspace(.7, 1.7, 48), mocce=np.linspace(.6, 1.6, 24))
    gpu = GPUSimulator(config, cpu, 'cuda', max_tokens=67)
    rows, stride = 128, 8+16*128
    packet_gpu = torch.empty((rows, stride), dtype=torch.float32, device='cuda')
    ids_gpu = torch.empty((rows, 8), dtype=torch.int32, device='cuda')
    logits_gpu = torch.empty((rows, 128), dtype=torch.float32, device='cuda')
    bias = rng.normal(0., .03, (24, 128)).astype(np.float32)
    bias_gpu = torch.tensor(bias, device='cuda')
    graphs, graph_weights = [], []
    # Compile the production weight kernel before capturing the visit graphs.
    ids_gpu.zero_(); logits_gpu.zero_()
    _normalize_weights(logits_gpu, ids_gpu, 8.)
    torch.cuda.synchronize()
    for j in range(48):
        turn = 136 if j in (18, 30) else 0
        roll = 1672 if 18 <= j < 41 and j != 29 else 0
        delayed = 1800 if j in (18, 30) else 0
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            if policy == 'MoE-CORE':
                weights = _normalize_weights(logits_gpu, ids_gpu, 8.)
            gpu.visit(j, packet_gpu, ids_gpu, (turn, roll, delayed, 1928), bias=bias_gpu[VISITS[j][0]])
            if policy != 'MoE-CORE':
                weights = _normalize_weights(logits_gpu, ids_gpu, 8.)
        graphs.append(graph); graph_weights.append(weights)
    gpu.reset_cache()
    start = time.monotonic()
    visits = 0
    for token in range(66):
        prefill, metadata, members, layout, valid_rows = make_layout(rng, token)
        if token:
            for group in prefill:
                cpu.reset_group(group); gpu.reset_group(group)
        gpu.set_metadata(metadata)
        for j, (layer, _) in enumerate(VISITS):
            logits = rng.normal(0., 1.8, (rows, 128)).astype(np.float32)
            scores = sigmoid(logits)+bias[layer]
            if j % 11 == 0:
                scores = np.round(scores, 2)
            native = np.argsort(-scores, axis=1, kind='stable')[:, :8].astype(np.int32)
            packet = np.empty((rows, stride), np.float32)
            packet.view(np.int32)[:, :8] = native
            packet[:, 8:136] = scores
            packet[:, 136:1928] = rng.normal(size=(rows, 1792)).astype(np.float32)
            packet[:, 1928:] = logits
            packet_gpu.copy_(torch.from_numpy(packet))
            ids_gpu.copy_(torch.from_numpy(native)); logits_gpu.copy_(torch.from_numpy(logits))
            graphs[j].replay()
            selected, slots = np.empty_like(native), np.empty_like(native)
            offsets = (136 if j in (18, 30) else 0,
                       1672 if 18 <= j < 41 and j != 29 else 0,
                       1800 if j in (18, 30) else 0, 1928)
            plan_mixed_groups(cpu, j, packet.copy(), members, layout.groups, offsets,
                              selected, slots, np.empty((32, 2), np.int32), bias=bias[layer])
            if policy in ('SwapMoE', 'MoE-CORE') and prefill:
                cpu.observe_prefill(j, native, layout)
            actual = ids_gpu.cpu().numpy()
            context = f'{policy}, token={token}, visit={j}'
            np.testing.assert_array_equal(actual, selected, err_msg=context)
            expected_weights = route_weights(sigmoid(logits), native if policy == 'MoE-CORE' else selected, 8.)
            np.testing.assert_allclose(graph_weights[j].cpu().numpy().reshape(rows, 8), expected_weights,
                                       atol=1.e-5, rtol=0., err_msg=context)
            locations, counters = gpu.inspect()
            for g, group in enumerate(cpu.groups):
                np.testing.assert_array_equal(locations[g], group.snapshot(), err_msg=f'{context}, group={g}')
                assert counters[g, 0] == group.misses, (context, g, counters[g, 0], group.misses)
            visits += 1
    print(f'PARITY PASS {policy} {chi_mode}: {visits} visits, G=8 B<=4, graph replay, '
          f'mixed prefill/decode, 3 resets, IDs/slots/misses exact, weights atol=1e-5, '
          f'{time.monotonic()-start:.2f}s', flush=True)
    cpu.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='H200 startup gate')
@pytest.mark.parametrize('policy,eviction,weighted,price', [
    ('Facility-Location', 'auto', False, .20),
    ('MoCCE', 'auto', False, .20),
    ('Facility-Location', 'unified_lru', False, .35),
    ('MoCCE', 'unified_lru', True, .35),
    ('Uniform Cache-Bias', 'unified_lru', True, .35),
    ('Renewal', 'schedule_lru', False, 0.),
])
def test_gpu_eviction_routes_slots_and_misses(policy, eviction, weighted, price):
    rng = np.random.default_rng(710)
    cfg = PagingConfig(policy=policy, eviction=eviction, separable_chi=weighted,
                       lambda_=price, physical_batch=4)
    fit = (rng.uniform(.02, .12, (48, 128)), np.ones((48, 3, 128)), np.ones((48, 513)))
    cpu = RoutingCoordinator(cfg, fit=fit, chi=np.linspace(.7, 2., 48), mocce=np.ones(24))
    gpu = GPUSimulator(cfg, cpu, 'cuda', max_tokens=5)
    packet_gpu = torch.zeros((4, 264), device='cuda', dtype=torch.float32)
    packet_gpu.view(torch.int32)[:, :8] = torch.arange(8, device='cuda', dtype=torch.int32)
    output_gpu = torch.empty((4, 8), device='cuda', dtype=torch.int32)
    members = np.arange(4, dtype=np.int32)[None, :]
    metadata = np.full((1, 16), -1, np.int32)
    metadata[:, :4] = members
    gpu.set_metadata(metadata)
    graphs = []
    for j in range(48):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gpu.visit(j, packet_gpu, output_gpu, (0, 0, 0, 136))
        graphs.append(graph)
    gpu.reset_cache()
    for step in range(192):
        j = step % 48
        logits = rng.normal(size=(4, 128)).astype(np.float32)
        scores = sigmoid(logits)
        native = np.argsort(-scores, axis=1, kind='stable')[:, :8].astype(np.int32)
        packet = np.concatenate((np.zeros((4, 8), np.float32), scores, logits), axis=1)
        packet.view(np.int32)[:, :8] = native
        packet_gpu.copy_(torch.from_numpy(packet))
        graphs[j].replay()
        selected, slots = np.empty_like(native), np.empty_like(native)
        cpu.plan_decode(j, packet.copy(), members, (0, 0, 0, 136), selected, slots,
                        np.empty((32, 2), np.int32))
        np.testing.assert_array_equal(output_gpu.cpu().numpy(), selected)
        locations, counters = gpu.inspect()
        np.testing.assert_array_equal(locations[0], cpu.groups[0].snapshot())
        assert counters[0, 0] == cpu.groups[0].misses
    cpu.close()
