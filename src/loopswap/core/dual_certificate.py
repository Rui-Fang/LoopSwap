"""Feasible cold-union objective and its O(BE) LP dual upper certificate."""
import numpy as np


def certificate(scores, resident, selected, price, *, one_step=False):
    """Bound a feasible selection, optionally tightening each threshold once.

    The default uses the lowest selected score per request. The sweep keeps
    running excess totals for excluded experts, taking linear time in B * E.
    """
    scores = np.asarray(scores, dtype=np.float64)
    resident = np.asarray(resident, dtype=bool)
    selected = np.asarray(selected)
    if (scores.ndim != 2 or resident.shape != (scores.shape[1],)
            or selected.ndim != 2 or selected.shape[0] != scores.shape[0]
            or selected.shape[1] < 1 or not np.issubdtype(selected.dtype, np.integer)
            or not np.isfinite(scores).all() or not np.isfinite(price) or price < 0
            or np.any(selected < 0) or np.any(selected >= scores.shape[1])
            or any(len(set(row)) != len(row) for row in selected)):
        raise ValueError('Invalid cold-union certificate input')
    chosen = np.take_along_axis(scores, selected, axis=1)
    tau = chosen.min(axis=1)
    excess = np.maximum(scores - tau[:, None], 0.)
    pool = resident.copy()
    pool[selected] = True
    cold = int((pool & ~resident).sum())
    objective = chosen.sum() - price * cold
    upper = (selected.shape[1] * tau.sum() + excess[:, resident].sum()
             + np.maximum(excess[:, ~resident].sum(axis=0) - price, 0.).sum())
    if one_step:
        k = selected.shape[1]
        inside = scores[:, pool]
        partition = np.partition(-inside, min(k, inside.shape[1] - 1), axis=1)
        thresholds = -partition[:, k - 1]
        outside = scores[:, ~pool]
        totals = np.maximum(outside - thresholds[:, None], 0.).sum(axis=0)
        for b in range(len(scores)):
            totals -= np.maximum(outside[b] - thresholds[b], 0.)
            lower = -partition[b, k] if inside.shape[1] > k else -np.inf
            if outside.shape[1]:
                lower = max(lower, np.max(outside[b] - price + totals))
            if not np.isfinite(lower):
                lower = np.min(inside[b] - price * ~resident[pool])
            thresholds[b] = min(thresholds[b], lower)
            totals += np.maximum(outside[b] - thresholds[b], 0.)
        surplus = np.maximum(scores - thresholds[:, None], 0.).sum(axis=0)
        improved = k * thresholds.sum() + np.maximum(surplus - price * ~resident, 0.).sum()
        upper = min(upper, improved)
    gap = float(upper - objective)
    if gap < -1e-10:
        raise ArithmeticError('LP dual bound below feasible objective')
    return dict(objective=float(objective), dual_upper=float(upper), duality_gap=gap,
                certificate_hit=bool(gap <= 1e-7), cold_admissions=cold)


def exact_objective(scores, resident, k, price):
    """Solve the cold-union MILP for small audits. Requires the milp extra."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import eye, hstack, kron, vstack

    q = np.asarray(scores, float)
    b, e = q.shape
    warm = np.asarray(resident, bool)
    if warm.shape != (e,) or not 1 <= k <= e or price < 0:
        raise ValueError("Invalid MILP geometry or price")
    # x_be <= y_e and sum_e x_be = k.
    link = hstack([eye(b * e), -vstack([eye(e)] * b)])
    count = hstack([kron(eye(b), np.ones((1, e))), np.zeros((b, e))])
    result = milp(np.r_[-q.ravel(), price * ~warm], integrality=1, bounds=Bounds(0, 1),
                  constraints=[LinearConstraint(count, k, k), LinearConstraint(link, -np.inf, 0)],
                  options={"mip_rel_gap": 0.})
    if not result.success:
        raise RuntimeError(result.message)
    return -result.fun
