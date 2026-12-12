"""Online periodic first-hit retention for a single physical bank."""
import numpy as np

from .schedule import VISITS


class MarkovCache:
    """Track native demand separately from the pages admitted by routing.

    Call access once per visit. Page keys are (physical layer, expert).
    warm_core protects the highest-valued pages per layer when possible.
    """

    def __init__(self, capacity, experts=128, calendar=VISITS, warm_core=0):
        if capacity < 1 or experts < 1 or not calendar or not 0 <= warm_core <= experts:
            raise ValueError("Invalid cache geometry")
        self.capacity, self.experts, self.warm_core = capacity, experts, warm_core
        self.calendar = tuple(calendar)
        self.phases = {}
        for j, (layer, _) in enumerate(calendar):
            self.phases.setdefault(layer, []).append(j)
        self.previous = {}
        shape = (len(calendar), 2, experts)
        self.trials = np.zeros(shape, dtype=np.int64)
        self.hits = np.zeros_like(self.trials)
        self.pages = {}
        self.step = self.evictions = self.eligible = self.misses = 0

    def resident(self, j):
        layer = self.calendar[j][0]
        return np.array([(layer, e) in self.pages for e in range(self.experts)])

    def probability(self, j, e, state):
        """Jeffreys posterior mean, pooled for an unobserved layer."""
        if state is None:
            return (self.hits[j, :, e].sum() + .5) / (self.trials[j, :, e].sum() + 1)
        return (self.hits[j, int(state), e] + .5) / (self.trials[j, int(state), e] + 1)

    def value(self, j, page):
        """Theorem 2. Sum the first-hit series, closing its periodic tail."""
        layer, e = page
        period = len(self.calendar)
        s = 1 - self.evictions / self.eligible if self.eligible else 1.
        future = sorted((u - j - 1) % period for u in self.phases[layer])
        previous = self.previous[layer][e] if layer in self.previous else None
        # After one miss all later hazards condition on state zero.
        initial = tail = 0.
        q = q0 = 1.
        for i, delay in enumerate(future):
            u = (j + 1 + delay) % period
            h0 = self.probability(u, e, 0)
            h = self.probability(u, e, previous) if i == 0 else h0
            initial += s ** delay * q * h
            tail += s ** delay * q0 * h0
            q *= 1 - h
            q0 *= 1 - h0
        cycle = s ** period
        return float(initial + cycle * q * tail / (1 - cycle * q0))

    def access(self, j, native, selected=None):
        """Observe the native union, admit the selected union and return misses."""
        layer = self.calendar[j][0]

        def union(ids):
            ids = np.asarray(ids)
            if ids.size and (not np.issubdtype(ids.dtype, np.integer)
                             or (ids < 0).any() or (ids >= self.experts).any()):
                raise ValueError("Invalid expert IDs")
            return set(map(int, ids.flat))

        observed = union(native)
        active = {(layer, e) for e in (observed if selected is None else union(selected))}
        if len(active) > self.capacity:
            raise ValueError("Active union exceeds bank capacity")
        x = np.zeros(self.experts, dtype=np.int8)
        x[list(observed)] = 1
        if layer in self.previous:
            idx = (j, self.previous[layer], np.arange(self.experts))
            self.trials[idx] += 1
            self.hits[idx] += x
        self.previous[layer] = x
        misses = len(active - self.pages.keys())
        candidates = self.pages.keys() - active
        need = max(0, len(self.pages) + misses - self.capacity)
        if need:
            values = {p: self.value(j, p) for p in candidates}
            order = sorted(candidates, key=lambda p: (values[p], self.pages[p], p))
            protected = set()
            if self.warm_core:
                counts = {layer: len(active)}
                for l, e in reversed(order):
                    counts[l] = counts.get(l, 0) + 1
                    if counts[l] <= self.warm_core:
                        protected.add((l, e))
                # Raise protected pages to their earliest possible discounted hit.
                s = 1 - self.evictions / self.eligible if self.eligible else 1.
                period = len(self.calendar)
                priority = values.copy()
                for page in protected:
                    delay = min((u - j - 1) % period for u in self.phases[page[0]])
                    priority[page] = s ** delay
                order.sort(key=priority.__getitem__)
            for page in order[:need]:
                del self.pages[page]
        self.eligible += len(candidates)
        self.evictions += need
        self.misses += misses
        self.pages.update(dict.fromkeys(active, self.step))
        self.step += 1
        return misses
