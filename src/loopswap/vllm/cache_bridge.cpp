// Expose read-only planner state through the same C ABI as inkling_cache.
#include "../core/cpp/inkling_cache.cpp"

extern "C" void paged_lru_slots(const Cache* cache, int* out) {
    std::copy(cache->slot.begin(), cache->slot.end(), out);
}

extern "C" void paged_renewal_slots(const renewal::Pool* pool, int* out) {
    std::copy(pool->location.begin(), pool->location.end(), out);
}

extern "C" void paged_renewal_values(const renewal::Pool* pool, int j, int batch, float* out) {
    const int layer = renewal::layer_of(j);
    const double steps = std::max(1, pool->step);
    const double active = pool->total_active_union / steps;
    const double rho = std::exp(-(pool->main_misses / steps) /
                                std::max(1.0, pool->capacity - active));
    const double cycle = std::pow(rho, renewal::visits);
    renewal::Row result{};
    for (int e = 0; e < renewal::experts; ++e) {
        double a = 0, s = 1, b = 0, q = 1;
        for (int k = 0; k < pool->nphases[layer]; ++k) {
            const int u = pool->schedule[layer][k];
            double context = pool->states[u].context[e];
            double hazard = pool->states[u].hazard[e];
            if (!pool->step) {
                context = 1.0 - std::pow(1.0 - context, batch);
                hazard = context;
            }
            const double discount = std::pow(rho, u);
            b += discount * q * context;
            q *= 1.0 - context;
            if (u > j) {
                a += discount * s * hazard;
                s *= 1.0 - hazard;
            }
        }
        result[e] = renewal::value(a, s, b, q, cycle);
    }
    bool resident[renewal::experts]{};
    const auto& held = pool->resident[layer];
    for (int i = 0; i < held.count; ++i) resident[held.experts[i]] = true;
    double maximum = 0.0;
    for (int e = 0; e < renewal::experts; ++e)
        if (resident[e]) maximum = std::max(maximum, result[e]);
    for (int e = 0; e < renewal::experts; ++e)
        out[e] = !resident[e] ? 0.0f : (maximum > 0.0 ? static_cast<float>(result[e] / maximum) : 1.0f);
}

// A packet row starts with eight int32 IDs, followed by native scores and
// the optional forecasts. Offsets are measured in float32 words.
extern "C" int paged_plan_groups(renewal::Pool* const* pools, renewal::Pool* const* inactive,
        int groups, const int* members, int rows, int j, int stride,
        int turn_at, int roll_at, int delayed_at, double price, const float* packet,
        int* selected, int* slots, int* actions, int* changed) {
    constexpr int max_stride = renewal::top + 16 * renewal::experts;
    if (j < 0 || j >= renewal::visits || stride < renewal::top + renewal::experts ||
        stride > max_stride) return -1;
    std::fill_n(selected, rows * renewal::top, -1);
    std::fill_n(slots, rows * renewal::top, -1);
    int misses = 0;
    *changed = 0;
    const int layer = renewal::layer_of(j);
    for (int g = 0; g < groups; ++g) {
        const int* const indices = members + g * renewal::graph_max_batch;
        int batch = 0;
        while (batch < renewal::graph_max_batch && indices[batch] >= 0) {
            if (indices[batch] >= rows) return -1;
            ++batch;
        }
        if (!batch) continue;
        auto& pool = *pools[g];
        float gathered[renewal::graph_max_batch * max_stride];
        const float* data = packet + indices[0] * stride;
        bool contiguous = true;
        for (int b = 1; b < batch; ++b) contiguous &= indices[b] == indices[0] + b;
        if (!contiguous) {
            for (int b = 0; b < batch; ++b)
                std::memcpy(gathered + b * stride, packet + indices[b] * stride,
                            stride * sizeof(float));
            data = gathered;
        }
        uint8_t native[renewal::max_active], route[renewal::max_active];
        for (int b = 0; b < batch; ++b) {
            int ids[renewal::top];
            std::memcpy(ids, data + b * stride, sizeof(ids));
            for (int k = 0; k < renewal::top; ++k) {
                if (ids[k] < -1 || ids[k] >= renewal::experts) return -1;
                native[b * renewal::top + k] = static_cast<uint8_t>(ids[k]);
            }
        }
        if (price > 0.) {
            bool admissible[renewal::experts]{};
            const auto& held = pool.resident[layer];
            for (int i = 0; i < held.count; ++i) admissible[held.experts[i]] = true;
            renewal::facility_location(batch, data + renewal::top, stride, admissible, price, route);
        } else {
            std::copy_n(native, batch * renewal::top, route);
        }

        int local_slots[renewal::max_active], matched;
        const auto* scores = data + renewal::top;
        if (inactive && inactive[g]) {
            auto& other = *inactive[g];
            // The format banks never share physical layers or core forecasts.
            // Visit zero initializes the renewal clock for both banks.
            if (j == 0) {
                uint8_t empty[renewal::max_active];
                std::fill_n(empty, batch * renewal::top, renewal::skipped);
                other.demand_batch(j, batch, empty, scores, stride, nullptr, 0, nullptr, 0,
                                   nullptr, 0, nullptr, actions, local_slots, matched);
            } else {
                ++other.step;
            }
        }
        int local_actions[2 * renewal::max_active];
        const int count = pool.demand_batch(j, batch, route, scores, stride,
            turn_at ? data + turn_at : nullptr, stride, roll_at ? data + roll_at : nullptr, stride,
            delayed_at ? data + delayed_at : nullptr, stride, nullptr,
            local_actions, local_slots, matched);
        if (count < 0) return -1;
        // Physical paging has a single logical group. Packed groups simulate demand.
        if (groups == 1) std::copy_n(local_actions, 2 * count, actions);
        misses += count;
        for (int b = 0; b < batch; ++b) {
            for (int k = 0; k < renewal::top; ++k) {
                const int i = b * renewal::top + k, out = indices[b] * renewal::top + k;
                *changed |= route[i] != native[i];
                if (route[i] != renewal::skipped) {
                    selected[out] = route[i];
                    slots[out] = local_slots[i];
                }
            }
        }
    }
    return misses;
}

// Entry points for alternative eviction policies.
extern "C" void paged_extra_advance(renewal::Pool* pool) { ++pool->step; }

extern "C" int paged_extra_stage(renewal::Pool* source, renewal::Pool* destination,
        int j, double page_ms, double slack_ms, int* actions) {
    if (j < 0 || j >= renewal::visits || page_ms <= 0 || slack_ms < 0) return -1;
    // Humming's two page formats have separate banks within the same total budget.
    // Carry the causal next-layer forecast across the format boundary, not its slots.
    if (source != destination && source->policy == renewal::infinity)
        destination->next_probability = source->next_probability;
    return destination->stage(j, page_ms, slack_ms, actions);
}

// Policy selection uses the same resident snapshot as the reference selector.
extern "C" int paged_select_groups(renewal::Pool* const* pools, int groups,
        const int* members, int rows, int j, int stride, int logits_at, int policy,
        double price, const float* features, float* packet) {
    if (j < 0 || j >= renewal::visits || policy < 1 || policy > 5 ||
        stride < renewal::top + renewal::experts) return -1;
    const int layer = renewal::layer_of(j);
    int changed = 0;
    for (int g = 0; g < groups; ++g) {
        const int* indices = members + g * 4;
        int batch = 0;
        while (batch < 4 && indices[batch] >= 0) ++batch;
        if (!batch) continue;
        bool resident[128]{};
        const auto& held = pools[g]->resident[layer];
        for (int i = 0; i < held.count; ++i) resident[held.experts[i]] = true;
        float values[128]{};
        if (policy == 3) paged_renewal_values(pools[g], j, batch, values);
        for (int b = 0; b < batch; ++b) {
            if (indices[b] >= rows) return -1;
            float* data = packet + indices[b] * stride;
            int native[8], selected[8];
            std::memcpy(native, data, sizeof(native));
            const float* scores = data + 8;
            for (int k = 0; k < 8; ++k)
                if (native[k] < 0 || native[k] >= 128) return -1;
            if (policy >= 4) {
                const float* eligible = features + indices[b] * 8;
                for (int k = 0; k < 8; ++k)
                    selected[k] = resident[native[k]] || eligible[k] != 0 ? native[k] : -1;
            } else {
                float adjusted[128];
                int order[128];
                const float margin = scores[native[0]] - scores[native[7]];
                for (int e = 0; e < 128; ++e) {
                    order[e] = e;
                    if (policy == 2) {
                        adjusted[e] = features[indices[b] * 256 + resident[e] * 128 + e];
                    } else if (policy == 3) {
                        adjusted[e] = scores[e] + (resident[e] ? (float(price) * margin) * values[e] : 0.0f);
                    } else {
                        adjusted[e] = scores[e] + float(price) * resident[e];
                    }
                }
                std::partial_sort(order, order + 8, order + 128, [&](int a, int b) {
                    return adjusted[a] == adjusted[b] ? a < b : adjusted[a] > adjusted[b];
                });
                std::copy_n(order, 8, selected);
            }
            for (int k = 0; k < 8; ++k) changed |= selected[k] != native[k];
            std::memcpy(data, selected, sizeof(selected));
        }
    }
    return changed;
}

// One ABI crossing selects all relaxed groups and commits their demand calendars.
extern "C" int paged_plan_relaxed_groups(renewal::Pool* const* pools, renewal::Pool* const* inactive,
        int groups, const int* members, int rows, int j, int stride,
        int turn_at, int roll_at, int delayed_at, int policy, double price,
        const float* features, float* packet, int* selected, int* slots,
        int* actions, int* changed) {
    const int rerouted = paged_select_groups(pools, groups, members, rows, j, stride, 0,
                                             policy, price, features, packet);
    if (rerouted < 0) return -1;
    const int count = paged_plan_groups(pools, inactive, groups, members, rows, j, stride,
        turn_at, roll_at, delayed_at, 0., packet, selected, slots, actions, changed);
    *changed |= rerouted;
    return count;
}

extern "C" void paged_set_eviction(renewal::Pool* pool, int mode, int batch) {
    pool->eviction_override = mode;
    if (mode == 4 || ((mode == 1 || mode == 5) && pool->policy == renewal::periodic)) {
        const double p = 1. - std::pow(1. - double(renewal::top)/renewal::experts, batch);
        pool->ema_prior = p;
        pool->ema_age.resize(renewal::visits);
        pool->ema_last.resize(renewal::visits);
        for (int j = 0; j < renewal::visits; ++j) {
            pool->ema_age[j].fill(p);
            pool->ema_last[j].fill(-1);
            pool->states[j].context.fill(p);
            pool->states[j].hazard.fill(p);
        }
    }
}

// Prefetch admission uses only existing renewal state and physical cache metadata.
// All candidate/value arrays are ephemeral scratch, not a learned predictor.
static double prefetch_value(const renewal::Pool& pool, int j, int layer, int e,
                          const double* powers) {
    double a=0, s=1, b=0, q=1;
    for (int k=0; k<pool.nphases[layer]; ++k) {
        const int u=pool.schedule[layer][k];
        const double context=pool.states[u].context[e];
        b += powers[u]*q*context;
        q *= 1-context;
        if (u>j) {
            const double h=pool.states[u].hazard[e];
            a += powers[u]*s*h;
            s *= 1-h;
        }
    }
    return renewal::value(a,s,b,q,powers[renewal::visits]);
}

extern "C" int paged_prefetch_stage(renewal::Pool* pool, int j, int target,
                                  double theta, int budget, int* actions) {
    if (j<0 || j>=48 || target<0 || target>=48 || budget<0 || budget>8 ||
        theta<0 || theta>1 || pool->policy!=renewal::periodic || pool->reserve) return -1;
    if (!budget) return 0;
    const int layer=renewal::layer_of(target), base=layer*renewal::experts;
    const double steps=std::max(1,pool->step);
    const double rho=std::exp(-(pool->main_misses/steps)/
        std::max(1.,pool->capacity-pool->total_active_union/steps));
    double powers[49]{1};
    for (int u=1; u<=48; ++u) powers[u]=powers[u-1]*rho;
    std::array<double,renewal::pages> values{};
    for (int l=0; l<24; ++l) {
        renewal::Row row;
        if (pool->nphases[l]==1) pool->priorities<1>(l,j,powers,row);
        else pool->priorities<3>(l,j,powers,row);
        for (int i=0; i<pool->resident[l].count; ++i)
            values[l*128+pool->resident[l].experts[i]]=row[i];
    }
    renewal::Row incoming;
    for (int e=0; e<128; ++e) incoming[e]=prefetch_value(*pool,j,layer,e,powers);
    int count=0;
    for (; count<budget; ++count) {
        int best=-1;
        for (int e=0; e<128; ++e) {
            if (pool->location[base+e]>=0 || pool->states[target].hazard[e]<=theta) continue;
            if (best<0 || incoming[e]>incoming[best]) best=e;
        }
        if (best<0) break;
        renewal::Victim victim{std::numeric_limits<double>::infinity(),-1,-1,-1};
        if (pool->next_unused<pool->capacity) {
            victim={-std::numeric_limits<double>::infinity(),-1,-1,pool->next_unused};
        } else {
            for (int slot=0; slot<pool->capacity; ++slot) {
                const int page=pool->occupants[slot];
                // Current-demand slots and this visit's admissions remain protected.
                if (page<0 || pool->last[page]>=pool->step-1) continue;
                const renewal::Victim candidate{values[page],pool->last[page],page,slot};
                if (candidate<victim) victim=candidate;
            }
        }
        if (victim.slot<0 || incoming[best]<=victim.value) break;
        if (victim.page<0) ++pool->next_unused;
        else {
            pool->location[victim.page]=-1;
            pool->resident[victim.page/128].remove(victim.page%128);
        }
        const int page=base+best;
        pool->location[page]=victim.slot;
        pool->occupants[victim.slot]=page;
        pool->resident[layer].add(best);
        pool->last[page]=pool->step-1;
        values[page]=incoming[best];
        actions[2*count]=best;
        actions[2*count+1]=victim.slot;
    }
    pool->issued += count;
    return count;
}
