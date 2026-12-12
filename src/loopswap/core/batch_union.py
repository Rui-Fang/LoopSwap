"""Algorithm 1. Each new cold expert is charged once for the whole batch."""
import heapq

import numpy as np


def route(scores, resident, k, price, *, weight=1., native=None, capacity=None):
    """Return [batch, k] expert IDs, with ties resolved by lower ID.

    At zero price the supplied native order is preserved exactly. Capacity
    limits the candidate pool during greedy expansion.
    """
    q = np.asarray(scores, dtype=np.float64)
    warm = np.asarray(resident, dtype=bool)
    if (q.ndim != 2 or not len(q) or warm.shape != (q.shape[1],)
            or not 1 <= k <= len(warm) or not np.isfinite(q).all()
            or not np.isfinite(price) or price < 0 or not np.isfinite(weight) or weight <= 0):
        raise ValueError("Invalid batch, price or visit weight")
    if price == 0:
        if native is None:
            return np.argsort(-q, axis=1, kind="stable")[:, :k]
        ids = np.asarray(native)
        if (ids.shape != (len(q), k) or not np.issubdtype(ids.dtype, np.integer)
                or (ids < 0).any() or (ids >= len(warm)).any()
                or any(len(set(row)) != k for row in ids)):
            raise ValueError("Invalid native IDs")
        return ids.copy()

    q = q * weight
    limit = len(warm) if capacity is None else capacity
    if limit < max(k, warm.sum()):
        raise ValueError("Insufficient pool capacity")
    pool = warm.copy()
    missing = k - int(pool.sum())
    if missing > 0:
        cold = np.flatnonzero(~pool)
        order = np.argsort(-q[:, cold].sum(axis=0), kind="stable")
        pool[cold[order[:missing]]] = True

    def top():
        return np.argsort(-np.where(pool, q, -np.inf), axis=1, kind="stable")[:, :k]

    chosen = top()
    rows = np.arange(len(q))

    def gain(e):
        return np.maximum(q[:, e] - q[rows, chosen[:, -1]], 0).sum() - price

    # Thresholds only increase, so stale gains remain upper bounds.
    heap = [(-gain(e), e) for e in np.flatnonzero(~pool)]
    heapq.heapify(heap)
    while heap and pool.sum() < limit:
        _, e = heapq.heappop(heap)
        delta = gain(e)
        if delta <= 1e-12:
            continue
        if heap and (-delta, e) > heap[0]:
            heapq.heappush(heap, (-delta, e))
            continue
        pool[e] = True
        chosen = top()
    return chosen
