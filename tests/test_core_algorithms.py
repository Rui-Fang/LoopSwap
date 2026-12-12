import numpy as np
import pytest

from loopswap.core import (VISITS, MarkovCache, bank_capacities, certificate,
                           exact_objective, loopmoe, route, visit_weights)


def test_calendars_and_calibration():
    assert len(VISITS) == 48
    assert [VISITS[i] for i in (6, 18, 30, 47)] == [(6, 0), (6, 1), (6, 2), (23, 0)]
    assert bank_capacities(16, True) == (320, 64)
    np.testing.assert_allclose(visit_weights([1, 4, 9]), [.5, 1., 1.5])
    with pytest.raises(ValueError):
        visit_weights([0, np.nan])


def test_first_hit_geometric_tail_and_observation():
    cache = MarkovCache(2, 4, loopmoe(2, 1))
    cache.evictions, cache.eligible = 1, 2
    assert cache.value(0, (0, 1)) == pytest.approx(.5 * .5 / (1 - .5 * .5**2))
    cache.access(0, [1], [2])
    cache.access(1, [3])
    cache.access(0, [1], [2])
    assert cache.probability(0, 1, 1) == .75
    assert cache.probability(0, 2, 0) == .25
    assert cache.resident(0).tolist() == [False, False, True, False]
    with pytest.raises(ValueError):
        cache.access(1, [0, 1, 2])
    assert cache.step == 3


def test_native_order_and_shared_charge():
    scores = np.array([[1., .7, 0], [1., 0, .7]])
    warm = [False, True, True]
    chosen = route(scores, warm, 1, .5)
    assert chosen.tolist() == [[0], [0]]
    check = certificate(scores, warm, chosen, .5)
    assert check["objective"] == 1.5
    assert check["cold_admissions"] == 1
    assert route(scores, warm, 1, 0, native=[[2], [0]]).tolist() == [[2], [0]]


def test_dual_sandwich():
    pytest.importorskip("scipy")
    rng = np.random.default_rng(33)
    for _ in range(8):
        scores = rng.random((3, 7))
        warm = rng.random(7) < .4
        chosen = route(scores, warm, 2, .3)
        check = certificate(scores, warm, chosen, .3)
        tightened = certificate(scores, warm, chosen, .3, one_step=True)
        optimum = exact_objective(scores, warm, 2, .3)
        assert check["objective"] - 1e-7 <= optimum <= tightened["dual_upper"] + 1e-7
        assert tightened["dual_upper"] <= check["dual_upper"]
        if check["certificate_hit"]:
            assert check["objective"] == pytest.approx(optimum)


def test_reference_matches_host_greedy():
    from test_cpp_planners import run_fl

    rng = np.random.default_rng(421)
    for b in (1, 2, 4, 8, 16):
        for n in (0, 4, 8, 32, 33, 128):
            scores = rng.random((b, 128))
            warm = np.arange(128) < n
            native = route(scores, warm, 8, 0).astype(np.int32)
            ids, *_ = run_fl(b, scores, native, warm.astype(np.int8), np.full(128, .25), 1)
            np.testing.assert_array_equal(route(scores, warm, 8, .25), ids.reshape(b, 8))
