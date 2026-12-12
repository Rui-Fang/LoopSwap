"""Alternative cache policies for the shared physical expert pool.

SwapMoE uses an activation-frequency proxy for virtual-core importance.
MoE-CORE implements the paper's boundary AES rule, retaining the original weights,
with RHAC priorities and train-prior soft layer quotas in the shared physical pool.
"""
from collections import deque
import ctypes as ct

import numpy as np

from ..core.schedule import VISITS
from ..inkling_renewal import PAGE_BYTES, RenewalPool, address
from .routing_policies import CacheGroup, EXPERTS, LAYERS, TOPK, Wave, paging_library


def substitute_routes(config, native, scores, resident):
    """Return unique replacement IDs in routing-rank order, never duplicate experts."""
    if not config.strength:
        return native
    if config.policy == 'SwapMoE':
        if np.count_nonzero(resident) < TOPK:
            raise ValueError('SwapMoE needs at least top-k initialized virtual experts per layer')
        masked = np.where(resident[None, :], scores, -np.inf)
        return np.argsort(-masked, axis=1, kind='stable')[:, :TOPK].astype(np.int32)
    if config.policy != 'MoE-CORE':
        raise ValueError('Unknown substitution policy')
    selected = native.copy()
    for b, (ids, score) in enumerate(zip(native, scores, strict=True)):
        ranked = np.argsort(-score, kind='stable')
        boundary = score[ranked[TOPK]]
        eligible = [int(e) for e in ids if not resident[e]
                    and boundary <= score[e] <= (1 + config.tau) * boundary]
        candidates = [int(e) for e in ranked if resident[e] and e not in ids
                      and (1 - config.tau) * boundary <= score[e] <= boundary]
        eligible.sort(key=lambda e: (-float(score[e]), e))
        for missed, replacement in zip(eligible, candidates):
            selected[b, np.flatnonzero(ids == missed)[0]] = replacement
    return selected


def oracle_next_use(events):
    """Farthest-next-use labels for the exact physical-ID union at every visit."""
    events = np.asarray(events, dtype=np.int32)
    if events.ndim != 3 or events.shape[2] != TOPK or len(events) % len(VISITS):
        raise ValueError('Oracle needs complete (visits, batch, top-k) calendars')
    if events.min() < 0 or events.max() >= EXPERTS:
        raise ValueError('Invalid oracle expert IDs')
    future = np.empty_like(events)
    next_at = np.full((LAYERS, EXPERTS), len(events), np.int32)
    for i in range(len(events)-1, -1, -1):
        layer = VISITS[i % len(VISITS)][0]
        future[i] = next_at[layer, events[i]]
        next_at[layer, np.unique(events[i])] = i
    return future


def normalized(values):
    values = np.asarray(values, dtype=np.float64)
    lo, hi = values.min(-1, keepdims=True), values.max(-1, keepdims=True)
    return (values-lo)/np.maximum(hi-lo, 1.e-12)


def layer_quotas(prior, capacities):
    """Allocate train-prior marginal coverage, with eight slots guaranteed per layer."""
    importance = np.zeros((LAYERS, EXPERTS), np.float64)
    for j, (layer, _) in enumerate(VISITS):
        importance[layer] += prior[j]
    ranked = np.sort(importance, axis=1)[:, ::-1]
    quotas = np.full(LAYERS, TOPK, np.int32)
    banks = [range(LAYERS)] if len(capacities) == 1 else [range(20), range(20, 24)]
    for layers, capacity in zip(banks, capacities, strict=True):
        for _ in range(capacity - len(layers)*TOPK):
            layer = max((l for l in layers if quotas[l] < EXPERTS),
                        key=lambda l: (ranked[l, quotas[l]], -l))
            quotas[layer] += 1
    return quotas, importance


class RHAC:
    """Physical-layer, per-token history; loop visits contribute one union per token."""
    def __init__(self, prior, capacities, window=32, decay=.9):
        self.quotas, importance = layer_quotas(prior, capacities)
        self.window, self.decay = window, decay
        self.history = deque()
        self.recent = np.zeros((LAYERS, EXPERTS), np.float64)
        self.ema = np.zeros_like(self.recent)
        self.age = np.zeros_like(self.recent)
        self.current = np.zeros_like(self.recent, dtype=np.bool_)
        self.scores = normalized(importance)
        self.priority = np.ones((LAYERS, EXPERTS), np.float32)

    def observe(self, layer, ids, scores):
        self.current[layer, np.unique(ids)] = True
        self.scores[layer] = np.max(scores, axis=0)

    def values(self, snapshot):
        occupancy = np.maximum(1, np.count_nonzero(snapshot >= 0, axis=1))
        # A soft quota retains a shared pool rather than introducing per-layer partitions.
        layer_scale = self.quotas / occupancy
        raw = (normalized(self.recent+self.current) + normalized(self.ema)
               + normalized(self.scores) - .25*normalized(self.age))
        self.priority[:] = (raw + .25) * layer_scale[:, None]
        return self.priority

    def end_token(self):
        current = self.current.astype(np.float64)
        self.history.append(current)
        self.recent += current
        if len(self.history) > self.window:
            self.recent -= self.history.popleft()
        self.ema *= self.decay
        self.ema += (1-self.decay)*current
        self.age = np.where(self.current, 0, self.age+1)
        self.current.fill(False)


class VirtualCore:
    """A fixed-budget global virtual set, refreshed only at token boundaries."""
    def __init__(self, config):
        self.config = config
        self.counts = np.zeros((LAYERS, EXPERTS), np.float64)
        self.location = np.full((LAYERS, EXPERTS), -1, np.int32)
        self.occupants = [np.full(n, -1, np.int32) for n in config.slot_counts]
        self.pending = {}
        self.misses = 0
        self.token = 0
        self.ready = False
        self.pools = []

    def close(self):
        pass

    def _bank(self, layer):
        return int(len(self.occupants) == 2 and layer >= 20)

    def resident(self, layer):
        return self.location[layer] >= 0

    def snapshot(self):
        return self.location.copy()

    def observe(self, layer, ids):
        self.counts[layer] += np.bincount(np.asarray(ids).ravel(), minlength=EXPERTS)

    def refresh(self):
        desired = np.zeros((LAYERS, EXPERTS), np.bool_)
        banks = [range(LAYERS)] if len(self.occupants) == 1 else [range(20), range(20,24)]
        for layers, occupants in zip(banks, self.occupants, strict=True):
            for layer in layers:
                order = np.argsort(-self.counts[layer], kind='stable')
                desired[layer, order[:TOPK]] = True
            candidates = [(float(self.counts[l,e]), l, e) for l in layers for e in range(EXPERTS)
                          if not desired[l,e]]
            candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
            for _, l, e in candidates[:len(occupants)-len(layers)*TOPK]:
                desired[l,e] = True
            for slot, page in enumerate(occupants):
                if page >= 0 and not desired[page//EXPERTS, page%EXPERTS]:
                    self.location[page//EXPERTS,page%EXPERTS] = -1
                    occupants[slot] = -1
            available = iter(np.flatnonzero(occupants < 0))
            for layer in layers:
                added = []
                for e in np.flatnonzero(desired[layer] & (self.location[layer] < 0)):
                    slot = int(next(available))
                    self.location[layer,e] = slot
                    occupants[slot] = layer*EXPERTS+e
                    added.append((e,slot))
                self.pending[layer] = np.asarray(added,dtype=np.int32).reshape(-1,2)
        self.ready = True

    def demand(self, visit, ids, scores, **kwargs):
        layer = VISITS[visit][0]
        self.observe(layer, ids)
        # Prefill executes all native experts through the unchanged streaming backend.
        return (Wave(ids, ids.copy(), np.empty((0,2),np.int32)),)

    def decode(self, visit, native, scores):
        if not self.ready:
            raise ValueError('Virtual core must be initialized by lossless prefill')
        if visit == 0 and self.token and self.token % self.config.refresh_interval == 0:
            self.refresh()
        self.observe(VISITS[visit][0], native)
        layer = VISITS[visit][0]
        ids = substitute_routes(self.config,native,scores,self.resident(layer))
        actions = self.pending.pop(layer,np.empty((0,2),np.int32))
        self.misses += len(actions)
        slots = self.location[layer,ids]
        if visit == len(VISITS)-1:
            self.token += 1
        return ids, (Wave(ids,slots,actions),)


class AdditionalGroup(CacheGroup):
    def __init__(self, config, fit, lib, correlation, prior):
        self.config,self.lib = config,lib
        self.lru,self.pools = [],[]
        self.lru_misses = 0
        self.rhac = RHAC(prior,config.slot_counts) if config.policy == 'MoE-CORE' else None
        self.priority = np.ones((LAYERS,EXPERTS),np.float32)
        method = {'Pre-gated MoE':'Renewal','Belady Oracle':'Global B2'}.get(config.policy,config.policy)
        self.ring = 4 if config.policy in ('MoE-Infinity','Pre-gated MoE') else 0
        for n in config.slot_counts:
            pool = RenewalPool(n,self.ring,fit if method=='Renewal' else None,lib,
                method=method,correlation=correlation if method=='MoE-Infinity' else None,
                batch_size=config.logical_batch)
            if self.rhac is not None:
                pool.set_priority(self.priority)
            self.pools.append(pool)

    def demand(self, visit, ids, scores, turn=None,roll=None,delayed=None,next_use=None):
        layer = VISITS[visit][0]
        bank = self._bank(layer)
        if self.rhac is not None:
            self.priority[:] = self.rhac.values(self.snapshot())
        actions = np.empty((ids.size,2),np.int32)
        slots = np.empty_like(ids)
        packed = np.ascontiguousarray(ids,dtype=np.uint8)
        arrays = [None if a is None else np.ascontiguousarray(a,np.float32) for a in (scores,turn,roll,delayed)]
        args = [item for a in arrays for item in (address(a),0 if a is None else a.size//len(a))]
        for i,pool in enumerate(self.pools):
            if i==bank:
                continue
            if visit==0 and self.config.uses_renewal:
                empty=np.full_like(packed,255)
                self.lib.renewal_demand_batch(pool.ptr,visit,len(ids),address(empty),*args,None,address(actions),address(slots))
            else:
                self.lib.paged_extra_advance(pool.ptr)
        count=self.lib.renewal_demand_batch(self.pools[bank].ptr,visit,len(ids),address(packed),*args,
            address(next_use),address(actions),address(slots))
        if count<0:
            raise RuntimeError('Additional cache rejected expert union')
        return (Wave(ids,slots,actions[:count].copy()),)

    def stage(self,visit,page_bytes):
        if not self.ring:
            return None
        layer=VISITS[visit][0]
        target=VISITS[(visit+1)%len(VISITS)][0]
        actions=np.empty((4,2),np.int32)
        page_ms=page_bytes[target]/(self.config.page_bandwidth_gbps*1.e6)
        count=self.lib.paged_extra_stage(self.pools[self._bank(layer)].ptr,self.pools[self._bank(target)].ptr,
            visit,page_ms,self.config.prefetch_slack_ms,address(actions))
        if count<0:
            raise RuntimeError('Invalid causal prefetch plan')
        return target,actions[:count].copy()

    def finish_prefill(self,calendar):
        if self.config.policy=='MoE-Infinity':
            for pool in self.pools:
                # Restore request activation statistics without counting prefill demand twice.
                for routes in calendar:
                    pool.seed_eat(routes)

    def finish_decode_visit(self,visit,ids):
        if self.rhac is not None and visit==47:
            self.rhac.end_token()


class AdditionalCoordinator:
    def __init__(self,config,*,fit=None,chi=None,mocce=None,correlation=None):
        self.config=config
        if fit is None and not config.single_graph and (config.policy == 'Pre-gated MoE' or
                (config.policy == 'MoE-CORE' and config.renewal_path is not None)):
            with np.load(config.renewal_path,allow_pickle=False) as data:
                fit=tuple(data[k] for k in ('prior','transitions','ages'))
        self.fit=fit
        self.prior=np.full((48,EXPERTS),TOPK/EXPERTS) if fit is None else fit[0]
        if config.policy=='MoE-Infinity' and correlation is None:
            if config.coactivation_path is None:
                raise ValueError('MoE-Infinity requires a coactivation archive')
            with np.load(config.coactivation_path,allow_pickle=False) as data:
                correlation=tuple(np.ascontiguousarray(data[k]) for k in ('neighbors','weights'))
        self.correlation=correlation
        self.lib=paging_library()
        self.lib.paged_extra_advance.argtypes=[ct.c_void_p]
        self.lib.paged_extra_advance.restype=None
        self.lib.paged_extra_stage.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_double,ct.c_double,ct.c_void_p]
        self.lib.paged_extra_stage.restype=ct.c_int
        self.page_bytes=[PAGE_BYTES]*LAYERS
        self.oracle=None
        self.oracle_future=None
        self.groups=[]
        self.reset_cache()

    def close(self):
        for group in self.groups:
            group.close()
        self.groups=[]

    def reset_cache(self):
        self.close()
        self.groups=[VirtualCore(self.config) if self.config.policy=='SwapMoE' and self.config.strength
            else AdditionalGroup(self.config if self.config.policy!='SwapMoE' else self._lossless_config(),
                 self.fit,self.lib,self.correlation,self.prior)
            for _ in range(self.config.num_groups)]
        self.prefill_routes={}
        self.oracle_cursor=np.zeros(self.config.num_groups, np.int64)
        self.copy_actions=np.empty((0,2),np.int32)
        self.prefetch_plan=None

    def reset_group(self, group):
        if not 0 <= group < len(self.groups):
            raise IndexError(group)
        self.groups[group].close()
        self.groups[group] = (VirtualCore(self.config)
            if self.config.policy == 'SwapMoE' and self.config.strength else
            AdditionalGroup(self.config if self.config.policy != 'SwapMoE' else self._lossless_config(),
                            self.fit, self.lib, self.correlation, self.prior))
        self.oracle_cursor[group] = 0

    def _lossless_config(self):
        from dataclasses import replace
        return replace(self.config,policy='Unified-LFU')

    def set_oracle(self,events):
        if self.config.policy!='Belady Oracle':
            raise ValueError('Only Belady Oracle accepts a future trace')
        calendars = [events] if isinstance(events, np.ndarray) else list(events)
        if len(calendars) != self.config.num_groups:
            raise ValueError('Oracle needs one exact calendar per logical group')
        self.oracle=[np.ascontiguousarray(e,np.int32) for e in calendars]
        self.oracle_future=[oracle_next_use(e) for e in self.oracle]
        self.oracle_first=[]
        for calendar in self.oracle:
            first=np.full((LAYERS,EXPERTS),len(calendar),np.int32)
            for i in range(len(calendar)-1,-1,-1):
                first[VISITS[i%48][0],calendar[i].ravel()]=i
            self.oracle_first.append(first)
        self.oracle_cursor=np.zeros(self.config.num_groups, np.int64)

    def _future(self,visit,native,group):
        if self.config.policy!='Belady Oracle':
            return None
        cursor=int(self.oracle_cursor[group])
        if (self.oracle is None or cursor>=len(self.oracle[group])
                or visit!=cursor%48
                or not np.array_equal(native,self.oracle[group][cursor])):
            raise RuntimeError('Belady oracle trace diverged from the actual lossless workload')
        future=self.oracle_future[group][cursor]
        self.oracle_cursor[group]+=1
        return future

    def observe_prefill(self,visit,selected,layout):
        self.prefill_routes[visit]=selected.copy()
        if visit!=47:
            return
        all_tails=sorted(int(t) for rows in layout.groups for t in rows)
        starts=({end-1: begin for begin,end in layout.prefill_spans} if getattr(layout, "prefill_spans", ()) else
                dict(zip(all_tails,[0]+[t+1 for t in all_tails[:-1]],strict=True)))
        calendar=np.stack([self.prefill_routes[j] for j in range(48)],axis=1)
        for group,tails in zip(self.groups,layout.groups,strict=True):
            if not len(tails):
                continue
            rows=[calendar[starts[int(t)]:int(t)+1] for t in tails]
            if isinstance(group,VirtualCore):
                group.counts.fill(0)
                for j,(layer,_) in enumerate(VISITS):
                    group.observe(layer,np.concatenate([r[:,j].ravel() for r in rows]))
                group.refresh()
                # Backend.seed loads the complete initial virtual set outside timed decode.
                group.pending.clear()
            else:
                group.finish_prefill(rows)
        self.prefill_routes.clear()

    def decide(self,visit,group,native,logits=None,scores=None,*,lossless=False,turn=None,roll=None,delayed=None,bias=None):
        cache=self.groups[group]
        if isinstance(cache,VirtualCore) and not lossless:
            return cache.decode(visit,native,scores)
        ids=native
        if self.config.policy=='MoE-CORE':
            cache.rhac.observe(VISITS[visit][0],native,scores)
        if self.config.policy=='MoE-CORE' and not lossless:
            ids=substitute_routes(self.config,native,scores,cache.resident(VISITS[visit][0]))
        future=None
        if self.config.policy == 'Belady Oracle':
            if lossless:
                if self.oracle is None:
                    raise ValueError('Set the exact decode oracle before prefill')
                layer = VISITS[visit][0]
                future = np.ascontiguousarray(self.oracle_first[group][layer,native], np.int32)
            else:
                future=self._future(visit,native,group)
        waves=cache.demand(visit,ids,scores,turn=turn,roll=roll,delayed=delayed,next_use=future)
        return ids,waves

    def plan_decode(self,visit,packet,members,offsets,selected,slots,actions,*,bias=None):
        selected.fill(-1)
        slots.fill(-1)
        changed=False
        copies=0
        self.prefetch_plan=None
        self.copy_actions=np.empty((0,2),np.int32)
        for g,indices in enumerate(members):
            rows=indices[indices>=0]
            if not len(rows):
                continue
            native=packet.view(np.int32)[rows,:TOPK].copy()
            scores=packet[rows,TOPK:TOPK+EXPERTS]
            turn,roll,delayed,logits=offsets
            forecasts=[packet[rows,at:at+size] if at else None for at,size in
                       ((turn,12*EXPERTS),(roll,EXPERTS),(delayed,EXPERTS))]
            ids,waves=self.decide(visit,g,native,scores=scores,turn=forecasts[0],roll=forecasts[1],delayed=forecasts[2])
            wave,=waves
            selected[rows]=ids
            slots[rows]=wave.slots
            changed |= not np.array_equal(ids,native)
            copies+=len(wave.actions)
            group=self.groups[g]
            if self.config.num_groups==1:
                self.copy_actions=wave.actions
            if isinstance(group,AdditionalGroup):
                group.finish_decode_visit(visit,native)
                prefetch=group.stage(visit,self.page_bytes)
                if self.config.num_groups==1:
                    self.prefetch_plan=prefetch
        return copies,changed

    def packed(self,visit,native,logits=None,scores=None):
        selected=[]
        for g,start in enumerate(range(0,len(native),self.config.logical_batch)):
            span=slice(start,start+self.config.logical_batch)
            ids,_=self.decide(visit,g,native[span],None if logits is None else logits[span],
                              None if scores is None else scores[span])
            if isinstance(self.groups[g], AdditionalGroup):
                self.groups[g].finish_decode_visit(visit,native[span])
            selected.append(ids)
        return np.concatenate(selected)

    def __del__(self):
        if hasattr(self,'groups'):
            self.close()
