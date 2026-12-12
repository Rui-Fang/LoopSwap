"""Theorem 1. Calibrate visit weights from finite KL response estimates."""
import numpy as np


def visit_weights(response):
    """Normalize sqrt(R_j) to mean one, keeping the price scale fixed."""
    r = np.asarray(response, dtype=np.float64)
    if r.ndim != 1 or not r.size or not np.isfinite(r).all() or np.any(r <= 0):
        raise ValueError("Expected positive finite KL responses")
    weights = np.sqrt(r)
    return weights / weights.mean()
