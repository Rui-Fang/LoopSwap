"""Deterministic synthetic workload with two requests and three loop passes."""
import numpy as np

from loopswap.core import MarkovCache, certificate, loopmoe, route, visit_weights


def main():
    calendar = loopmoe(layers=3, passes=3)
    cache = MarkovCache(10, experts=12, calendar=calendar, warm_core=2)
    rng = np.random.default_rng(42)
    weights = visit_weights(np.linspace(.4, 1.6, len(calendar)))
    bias = rng.random((3, 12))
    native_cold = closed = 0
    for _ in range(20):
        for j, (layer, _) in enumerate(calendar):
            scores = bias[layer] + rng.random((2, 12))
            warm = cache.resident(j)
            native = route(scores, warm, 2, 0)
            native_cold += np.unique(native[~warm[native]]).size
            chosen = route(scores, warm, 2, .35, weight=weights[j])
            audit = certificate(scores * weights[j], warm, chosen, .35, one_step=True)
            closed += audit["certificate_hit"]
            cache.access(j, native, chosen)
    print(f"{cache.step} visits, {cache.evictions} Markov evictions")
    print(f"Cold pages on the same cache states: native {native_cold}, batch union {cache.misses}")
    print(f"LP dual certified {closed}/{cache.step} routing decisions")


if __name__ == "__main__":
    main()
