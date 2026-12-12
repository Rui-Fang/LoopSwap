#!/usr/bin/env python3
"""Comprehensive CPU unit tests for batch_union_planner.cpp."""
import ctypes as ct
import numpy as np

from loopswap.core.cpp import build_planner
_LIB = None


def _get_lib():
    global _LIB
    if _LIB is None:
        lib = ct.CDLL(str(build_planner()))
        p = ct.c_void_p
        lib.batch_union_unit_fl_test.argtypes = (
            ct.c_int, p, p, p, p, ct.c_int, ct.c_int, p, p, p
        )
        lib.batch_union_unit_fl_test.restype = ct.c_int
        lib.batch_union_unit_va_diff.argtypes = (ct.c_double, ct.c_int, ct.c_int, ct.c_int)
        lib.batch_union_unit_va_diff.restype = ct.c_double
        _LIB = lib
    return _LIB

E, K = 128, 8


def run_fl(B, q_sc, nat_ids, warm_i8, cold_prices, solver_mode, cap_limit=0):
    lib = _get_lib()
    out_ids = np.zeros(B * K, dtype=np.int32)
    gaps5 = np.zeros(5, dtype=np.float64)
    flags4 = np.zeros(4, dtype=np.int64)
    cadmit = lib.batch_union_unit_fl_test(
        B, q_sc.ctypes.data, nat_ids.ctypes.data, warm_i8.ctypes.data,
        cold_prices.ctypes.data, solver_mode, cap_limit,
        out_ids.ctypes.data, gaps5.ctypes.data, flags4.ctypes.data,
    )
    return out_ids, gaps5, flags4, int(cadmit)


def primal_obj(B, q_sc, warm_i8, cold_prices, out_ids):
    q2 = q_sc.reshape(B, E)
    ids2 = out_ids.reshape(B, K)
    val = 0.0
    used_cold = set()
    for b in range(B):
        for e in ids2[b]:
            val += float(q2[b, e])
            if not warm_i8[e]:
                used_cold.add(int(e))
    for e in used_cold:
        val -= float(cold_prices[e])
    return val, len(used_cold)


def test_solver_and_retention():
    lib = _get_lib()
    rng = np.random.default_rng(2027)

    # 1. Bit-exact parity test: solver_mode=0 vs solver_mode=1 across B in {1,2,4,8,16}
    #    including heavy ties, cold-start (|C| < K), and normal warm sizes
    mismatches = 0
    core_inv_viol = 0
    core_def_viol = 0
    dual_mono_viol = 0
    pd_worse_viol = 0
    pd_wins = 0
    total_cases = 0

    for B in (1, 2, 4, 8, 16):
        n_trials = 2000
        for t in range(n_trials):
            total_cases += 1
            if t % 10 == 0:
                # Heavy discrete ties
                q2 = rng.integers(0, 12, size=(B, E)).astype(np.float64) * 0.05
            else:
                q2 = rng.uniform(0.0, 1.0, size=(B, E)).astype(np.float64)
            # Native top-K with exact (score desc, id asc) tie-breaking
            nat = np.zeros((B, K), dtype=np.int32)
            for b in range(B):
                order = sorted(range(E), key=lambda e: (-q2[b, e], e))
                nat[b] = order[:K]
            warm_n = int(rng.integers(0, 4)) if (t % 20 == 0) else int(rng.integers(8, 28))
            warm = np.zeros(E, dtype=np.int8)
            if warm_n > 0:
                warm[rng.choice(E, size=warm_n, replace=False)] = 1
            lam = float(rng.choice([0.13, 0.25, 0.43]))
            prices = np.full(E, lam, dtype=np.float64)
            q1 = np.ascontiguousarray(q2.reshape(-1))
            n1 = np.ascontiguousarray(nat.reshape(-1))

            o0, g0, f0, _ = run_fl(B, q1, n1, warm, prices, solver_mode=0, cap_limit=0)
            o1, g1, f1, _ = run_fl(B, q1, n1, warm, prices, solver_mode=1, cap_limit=0)
            if not np.array_equal(o0, o1):
                mismatches += 1
                if mismatches <= 5:
                    print(f"[MISMATCH] B={B} t={t} warm_n={warm_n}")

            # Check invariant Core on o1
            for b in range(B):
                nat_set = set(int(x) for x in nat[b])
                sel_set = set(int(x) for x in o1[b * K : (b + 1) * K])
                tau_k1 = max(q2[b, e] for e in range(E) if e not in nat_set)
                inv = [e for e in nat_set if q2[b, e] - tau_k1 > lam + 1e-12]
                for e in inv:
                    if e not in sel_set:
                        core_inv_viol += 1
                d_act = sum(q2[b, e] for e in nat_set) - sum(q2[b, e] for e in sel_set)
                d_bnd = lam * (K - len(inv))
                if d_act > d_bnd + 1e-8:
                    core_def_viol += 1

            # Check monotonicity of coord dual & primal-dual on 400 cases per B
            if t < 400:
                if g1[3] > g1[0] + 1e-8 or g1[4] > g1[3] + 1e-8:
                    dual_mono_viol += 1
                o2, g2, f2, _ = run_fl(B, q1, n1, warm, prices, solver_mode=2, cap_limit=0)
                first_objective, _ = primal_obj(B, q1, warm, prices, o1)
                second_objective, _ = primal_obj(B, q1, warm, prices, o2)
                if second_objective < first_objective - 1e-9:
                    pd_worse_viol += 1
                if f2[3]:
                    pd_wins += 1

    print(f"[TEST 1] Bit-exact parity (mode 0 vs 1): {mismatches} / {total_cases} mismatches")
    print(f"[TEST 2] invariant core violations: inv={core_inv_viol}, def_bound={core_def_viol}")
    print(f"[TEST 3] dual monotone violations={dual_mono_viol} | primal-dual worse={pd_worse_viol}, wins={pd_wins}/2000")
    assert mismatches == 0, f"Bit-exact parity failed: {mismatches}"
    assert core_inv_viol == 0 and core_def_viol == 0, "invariant core violated!"
    assert dual_mono_viol == 0 and pd_worse_viol == 0, "Dual monotonicity violated!"

    # 2. Exact 1/B worst-case counterexample for B in {2, 4, 8, 16}
    print("[TEST 4] Exact 1/B worst-case counterexample (greedy vs primal-dual):")
    for B in (2, 4, 8, 16):
        # Warm experts 0..7 have score 0.0 (except 0..6 have high score 10.0 so only slot 8 competes!)
        q2 = np.full((B, E), -10.0, dtype=np.float64)
        warm = np.zeros(E, dtype=np.int8)
        for e in range(K):
            warm[e] = 1
        for b in range(B):
            for e in range(K - 1):
                q2[b, e] = 10.0  # locked warm top-(K-1)
            q2[b, K - 1] = 0.0   # 8th warm slot = 0.0
        eps = 0.05
        delta = 0.005
        # Shared cold expert e_shared = 8: gain = B * (1 + eps)/B = 1 + eps, net = eps
        e_sh = K
        for b in range(B):
            q2[b, e_sh] = (1.0 + eps) / B
        # Solo cold experts e_solo[b] = 9 + b: score = 1 + eps - delta for row b only (net = eps - delta each, total B*(eps - delta))
        for b in range(B):
            q2[b, K + 1 + b] = 1.0 + eps - delta
        nat = np.zeros((B, K), dtype=np.int32)
        for b in range(B):
            order = sorted(range(E), key=lambda e: (-q2[b, e], e))
            nat[b] = order[:K]
        prices = np.full(E, 1.0, dtype=np.float64)
        q1 = np.ascontiguousarray(q2.reshape(-1))
        n1 = np.ascontiguousarray(nat.reshape(-1))
        base_obj = B * (K - 1) * 10.0
        opt_surp = B * (eps - delta)

        o1, g1, _, _ = run_fl(B, q1, n1, warm, prices, solver_mode=1)
        o2, g2, f2, _ = run_fl(B, q1, n1, warm, prices, solver_mode=2)
        s1 = primal_obj(B, q1, warm, prices, o1)[0] - base_obj
        s2 = primal_obj(B, q1, warm, prices, o2)[0] - base_obj
        print(f"  B={B:2d}: greedy_ratio={s1/opt_surp:.4f} (expected ~{1/B:.4f}) | primal-dual_ratio={s2/opt_surp:.4f} | gap_coord2={g2[4]:.2e}")
        assert abs(s2 / opt_surp - 1.0) < 1e-6, f"primal-dual failed to solve 1/B counterexample at B={B}"

    # 3. Tight-capacity test at B=16, cap_limit=64
    cap_ooc = 0
    cap_bound_viol = 0
    cap_triggered = 0
    for t in range(500):
        B = 16
        q2 = rng.uniform(0.0, 2.0, size=(B, E)).astype(np.float64)
        nat = np.argsort(-q2, axis=1)[:, :K].astype(np.int32)
        warm = np.zeros(E, dtype=np.int8)
        warm[rng.choice(E, size=16, replace=False)] = 1
        prices = np.full(E, 0.05, dtype=np.float64)  # low lambda -> wants >64 experts
        q1 = np.ascontiguousarray(q2.reshape(-1))
        n1 = np.ascontiguousarray(nat.reshape(-1))
        o1, g1, f1, _ = run_fl(B, q1, n1, warm, prices, solver_mode=1, cap_limit=64)
        active_union = len(set(int(x) for x in o1))
        if active_union > 64:
            cap_ooc += 1
        if f1[2]:
            cap_triggered += 1
        if g1[4] < -1e-9:
            cap_bound_viol += 1
    print(f"[TEST 5] Tight-Cap (B=16, M_f=64): cap_triggered={cap_triggered}/500, OOC={cap_ooc}, dual_viol={cap_bound_viol}")
    assert cap_ooc == 0 and cap_triggered > 100

    # 4. phase-specific exactness vs scalar compute_VA
    max_va_diff = 0.0
    for s_val in (0.0, 0.5, 0.92, 0.99, 1.0):
        for v in (0, 5, 6, 17, 18, 29, 30, 41, 42, 47):
            for l in (0, 6, 12, 17, 18, 23):
                d = lib.batch_union_unit_va_diff(s_val, v, l, (v + l) % E)
                if np.isnan(d) or d > max_va_diff:
                    max_va_diff = float(d)
    print(f"[TEST 6] phase-specific constant-s exactness max |VA_phase - VA_scalar| = {max_va_diff:.2e}")
    assert max_va_diff < 1e-13
