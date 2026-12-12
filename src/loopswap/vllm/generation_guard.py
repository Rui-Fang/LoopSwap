"""Abort unsafe packed attempts before recomputation can alter logical cache history."""
from contextlib import contextmanager


class KVPressure(RuntimeError):
    pass


@contextmanager
def reject_preemption(llm):
    # These runs explicitly use the in-process engine; fail loudly on API drift.
    core = llm.llm_engine.engine_core.engine_core
    if core.batch_queue is not None:
        raise RuntimeError('Preemption-safe retries require synchronous scheduling')
    scheduler = core.scheduler
    original = scheduler._preempt_request
    count = [0]

    def reject(*args, **kwargs):
        count[0] += 1
        raise KVPressure('vLLM requested KV preemption; discard and split this attempt')

    scheduler._preempt_request = reject
    try:
        yield count
    finally:
        scheduler._preempt_request = original


def split_groups(indices, logical_batch=4):
    """Split on original logical-group boundaries, including a partial final group."""
    groups = (len(indices) + logical_batch - 1) // logical_batch
    if groups <= 1:
        raise KVPressure('KV pressure in one logical group; cannot split without changing protocol')
    middle = max(1, groups // 2) * logical_batch
    return indices[:middle], indices[middle:]


def kv_usage(llm):
    """Read the live allocator, rather than estimating usage from admission age."""
    core = llm.llm_engine.engine_core.engine_core
    usage = float(core.scheduler.kv_cache_manager.usage)
    if not 0. <= usage <= 1.:
        raise RuntimeError(f'Invalid live KV usage: {usage}')
    return usage
