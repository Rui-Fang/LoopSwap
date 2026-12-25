"""CPU unit tests for integrated single-graph configuration, guards, and telemetry."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from loopswap.vllm import PagingConfig, SINGLE_GRAPH_POLICIES
from loopswap.vllm.planner_bridge import BatchUnionCoordinator
from loopswap.vllm.plugin import PagingTelemetry


def test_single_graph_config_validation():
    default_cfg = PagingConfig()
    assert default_cfg.single_graph is False

    cal = Path("mocce_cal.json")
    for mode in ("humming_paged", "bf16_paged"):
        for pol in (
            "Resident", "B0a", "Unified-LRU", "Unified-LFU",
            "Facility-Location", "MoCCE", "CECAR-style",
            "Drop-Miss", "AdapMoE", "MoE-CORE",
            "OEA-Std", "OEA-Cache", "XShare-TopK",
        ):
            lam = 0.5 if pol.startswith("OEA") or pol == "XShare-TopK" else (
                0.25 if pol in ("Facility-Location", "MoCCE", "CECAR-style") else 0.0
            )
            tau = 0.15 if pol in ("Drop-Miss", "AdapMoE", "MoE-CORE") else 0.0
            cfg = PagingConfig(
                policy=pol,
                mode=mode,
                c=16,
                logical_batch=4,
                lambda_=lam,
                tau=tau,
                mocce_path=cal if pol == "MoCCE" else None,
                single_graph=True,
            )
            assert cfg.single_graph is True
            assert cfg.uses_renewal is False

    # Reject resident_sim
    with pytest.raises(ValueError, match="single_graph requires a physical paged mode"):
        PagingConfig(policy="Facility-Location", mode="resident_sim", single_graph=True)

    # Reject cuda_markov + single_graph directly (mutual exclusion check must fire first)
    with pytest.raises(ValueError, match="mutually exclusive"):
        PagingConfig(policy="OEA-Cache", mode="resident_sim", lambda_=0.65, cuda_markov=True, single_graph=True)

    # Allow unified_lfu eviction on shared-pool single-graph routers and reject on cuda_markov
    for pol, lam, tau in (
        ("Facility-Location", 0.25, 0.0),
        ("OEA-Std", 0.7, 0.0),
        ("OEA-Cache", 0.715, 0.0),
        ("XShare-TopK", 0.5, 0.0),
        ("MoCCE", 0.25, 0.0),
        ("CECAR-style", 0.75, 0.0),
        ("Drop-Miss", 0.0, 0.15),
    ):
        cfg_lfu = PagingConfig(
            policy=pol,
            mode="bf16_paged",
            c=16,
            logical_batch=4,
            lambda_=lam,
            tau=tau,
            eviction="unified_lfu",
            mocce_path=cal if pol == "MoCCE" else None,
            single_graph=True,
        )
        assert cfg_lfu.single_graph is True
        assert cfg_lfu.uses_renewal is False
        assert cfg_lfu.eviction_id == 5

    with pytest.raises(ValueError, match="auto eviction"):
        PagingConfig(policy="OEA-Cache", mode="resident_sim", lambda_=0.7, eviction="unified_lfu", cuda_markov=True)

    # Reject unsupported policy / eviction / options
    for bad_kwargs in (
        dict(policy="Renewal", mode="humming_paged", single_graph=True),
        dict(policy="MoE-Infinity", mode="humming_paged", single_graph=True),
        dict(policy="Pre-gated MoE", mode="humming_paged", single_graph=True),
        dict(policy="B0a", mode="humming_paged", c=4, single_graph=True),
        dict(policy="Facility-Location", mode="humming_paged", eviction="schedule_lru", single_graph=True),
        dict(policy="Facility-Location", mode="humming_paged", eviction="renewal", single_graph=True),
        dict(policy="Facility-Location", mode="humming_paged", lambda_=0.2, prefetch_pmax=4, single_graph=True),
        dict(policy="Facility-Location", mode="humming_paged", lambda_=0.2, audit_dual=True, single_graph=True),
        dict(policy="Facility-Location", mode="humming_paged", lambda_=0.2, separable_chi=True, single_graph=True),
        dict(policy="MoCCE", mode="humming_paged", lambda_=0.2, mocce_path=None, single_graph=True),
        dict(policy="Facility-Location", mode="bf16_paged", c=43, single_graph=True),
        dict(policy="Facility-Location", mode="humming_paged", c=52, single_graph=True),
        dict(policy="Facility-Location", mode="humming_paged", single_graph=False, single_graph_vrel_mode=1),
        dict(policy="Facility-Location", mode="humming_paged", single_graph=True, single_graph_vrel_mode=3),
        dict(policy="Facility-Location", mode="humming_paged", single_graph=True, single_graph_weights=(1.0,) * 10),
    ):
        with pytest.raises(ValueError):
            PagingConfig(**bad_kwargs)

    # Valid explicit 48-visit weights and vrel_mode
    cfg_w = PagingConfig(
        policy="Facility-Location",
        mode="humming_paged",
        c=51,
        logical_batch=16,
        lambda_=0.26,
        single_graph=True,
        single_graph_vrel_mode=1,
        single_graph_weights=(1.0,) * 48,
    )
    assert cfg_w.slot_counts == (1020, 204)
    assert set(SINGLE_GRAPH_POLICIES) >= {
        "Resident", "B0a", "Unified-LRU", "Unified-LFU",
        "Facility-Location", "MoCCE", "CECAR-style",
        "Drop-Miss", "AdapMoE", "MoE-CORE",
        "OEA-Std", "OEA-Cache", "XShare-TopK",
    }


def test_batch_union_negative_return_codes_raise():
    class _StubLib:
        def batch_union_prefill_group(self, *args):
            return -2

        def batch_union_plan_decode(self, *args):
            return -2

        def batch_union_delete(self, p):
            pass

    coord = BatchUnionCoordinator.__new__(BatchUnionCoordinator)
    coord.num_groups = 1
    coord.config = SimpleNamespace(logical_batch=4)
    coord._raw_lib = _StubLib()
    coord.ptrs = [1]
    coord.two_bank = False
    coord.changed_buf = np.zeros(1, dtype=np.int32)

    with pytest.raises(RuntimeError, match="OOC_SINGLE_WAVE prefill rc=-2"):
        coord.decide(0, 0, np.zeros((4, 8), dtype=np.int32))

    pkt = np.zeros((4, 136), dtype=np.float32)
    mem = np.array([[0, 1, 2, 3]], dtype=np.int32)
    sel = np.zeros((4, 8), dtype=np.int32)
    slots = np.zeros((4, 8), dtype=np.int32)
    acts = np.zeros((128, 2), dtype=np.int32)
    with pytest.raises(RuntimeError, match="OOC_SINGLE_WAVE decode rc=-2"):
        coord.plan_decode(0, pkt, mem, (0, 0, 0, 0), sel, slots, acts)


def test_telemetry_rates_unmeasured_stall():
    r = PagingTelemetry._rates(
        tokens=256, steps=64, milliseconds=1000.0,
        misses=1000, transfers=1000, size=16e6,
        stall_ms=None, host_ms=0.0,
    )
    assert r["unhidden_stall_ms_per_token"] is None
    assert r["pcie_projection"] is None
    assert r["transfers_per_token"] == pytest.approx(1000 / 256)
    assert r["h2d_mb_per_token"] == pytest.approx(16.0 / 256)


def test_single_graph_package_data_declared():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    import fnmatch, tomllib
    patterns = tomllib.loads(pyproject.read_text())["tool"]["setuptools"]["package-data"]["loopswap.vllm"]
    assert any(fnmatch.fnmatch("single_graph_kernel.cu", p) for p in patterns)


def test_dirty_bank_cpu_contents_invalidation():
    from loopswap.vllm.single_graph import SingleGraphPhysicalSimulator

    sim = SingleGraphPhysicalSimulator.__new__(SingleGraphPhysicalSimulator)
    sim.caps = (320, 64)
    sim._gpu_dirty_banks = [True, True]
    c0 = np.arange(320, dtype=np.int32)
    c1 = np.arange(64, dtype=np.int32)
    sim.backend = SimpleNamespace(contents=[c0, c1])

    sim.invalidate_cpu_contents(0)
    assert np.all(c0 == -1)
    assert np.array_equal(c1, np.arange(64, dtype=np.int32))
    assert sim._gpu_dirty_banks == [False, True]

    sim.invalidate_cpu_contents()
    assert np.all(c1 == -1)
    assert sim._gpu_dirty_banks == [False, False]


def test_replay_invalidates_host_cache_without_python_kernel_launch():
    import torch
    from loopswap.vllm.single_graph import MAX_B, SingleGraphPhysicalSimulator

    sim = SingleGraphPhysicalSimulator.__new__(SingleGraphPhysicalSimulator)
    sim._gpu_dirty_banks = [False, False]
    sim.caps = (8, 8)
    sim.metadata = torch.empty((1, 2 * MAX_B), dtype=torch.int32)
    sim.backend = SimpleNamespace(contents=[np.arange(8), np.arange(8)])
    sim.set_layout(SimpleNamespace(phase="decode", members=[[0]], prefill_groups=[]))
    sim.invalidate_cpu_contents()
    assert np.all(np.array(sim.backend.contents) == -1)


def test_overflow_does_not_commit():
    from loopswap.vllm.planner_bridge import load_batch_union_lib

    cfg = PagingConfig(policy="Unified-LRU", mode="humming_paged", logical_batch=4, c=4)
    planner = BatchUnionCoordinator(load_batch_union_lib(), cfg, step_weights=np.ones(48))
    native = np.arange(32, dtype=np.int32).reshape(4, 8)
    packet = np.zeros((4, 136), dtype=np.float32)
    packet.view(np.int32)[:, :8] = native
    with pytest.raises(RuntimeError, match="prefill rc=-2"):
        planner.decide(44, 0, native)
    with pytest.raises(RuntimeError, match="decode rc=-2"):
        planner.plan_decode(44, packet, [[0, 1, 2, 3]], (0, 0, 0, 0),
                            native.copy(), native.copy(), np.empty((128, 2), np.int32))
    assert planner.stats()["cert_total"] == 0
    assert planner.groups[0].misses == 0
    assert np.all(planner.groups[0].snapshot() == -1)
    planner.close()


@pytest.mark.parametrize("segments,eagers", [(None, 0), (2, 0), (1, 1), (1, None)])
def test_graph_gate_rejects_unverified_decode(segments, eagers):
    from loopswap.vllm.single_graph import assert_single_graph_decode

    with pytest.raises(RuntimeError):
        assert_single_graph_decode({"('decode', 4)": {"segments": segments, "eagers": eagers}}, "gate")


def test_single_graph_from_runtime_maps_unified_lfu(monkeypatch):
    from loopswap.vllm.single_graph import SingleGraphPhysicalSimulator

    captured = {}

    def fake_init(self, runtime, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(SingleGraphPhysicalSimulator, "__init__", fake_init)
    for pol, expected_sel in (("OEA-Cache", 4), ("CECAR-style", 6), ("Facility-Location", 0)):
        captured.clear()
        cfg = PagingConfig(
            policy=pol,
            mode="bf16_paged",
            c=16,
            logical_batch=4,
            lambda_=0.5,
            eviction="unified_lfu",
            single_graph=True,
        )
        runtime = SimpleNamespace(config=cfg, coordinator=SimpleNamespace())
        SingleGraphPhysicalSimulator.from_runtime(runtime)
        assert captured["eviction_mode"] == 3
        assert captured["selector_mode"] == expected_sel
