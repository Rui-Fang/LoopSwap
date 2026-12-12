"""Stateless prefetch admission through the existing asynchronous copy hook."""
import numpy as np
from ..core.schedule import VISITS
from ..inkling_renewal import PAGE_BYTES, address


def stage_prefetch(coordinator, visit):
    config = coordinator.config
    group, = coordinator.groups
    remaining = config.prefetch_pmax
    if config.prefetch_slack_gate and remaining > 0:
        pbytes = getattr(coordinator, "page_bytes", PAGE_BYTES)
        if isinstance(pbytes, (tuple, list)):
            target_l = VISITS[(visit + 1) % 48][0]
            pbytes = pbytes[0] if target_l < 20 else pbytes[-1]
        page_ms = float(pbytes) / (config.page_bandwidth_gbps * 1e6)
        remaining = min(remaining, int(config.prefetch_slack_ms // max(page_ms, 1e-6)))
    plans = []
    for distance in range(1, config.prefetch_lookahead + 1):
        if remaining <= 0:
            break
        target = (visit + distance) % 48
        layer = VISITS[target][0]
        actions = np.empty((remaining, 2), np.int32)
        pool = group.pools[group._bank(layer)]
        count = coordinator.lib.paged_prefetch_stage(pool.ptr, visit, target,
            config.prefetch_theta, remaining, address(actions))
        if count < 0:
            raise RuntimeError("Prefetch admission rejected configuration")
        if count:
            plans.append((layer, actions[:count].copy()))
            remaining -= count
    return plans
