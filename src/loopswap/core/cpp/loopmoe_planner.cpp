// Online periodic eviction for pass-major LoopMoE traces.
// Native selections update the Markov counts even when routing chooses other pages.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

namespace {

constexpr int MAX_L = 16;
constexpr int MAX_T = 64;
constexpr int MAX_E = 128;
constexpr int MAX_B = 16;
constexpr int MAX_K = 16;

struct SurvivalProducts {
    int T = 1;
    double pref[2 * MAX_T + 1];
    int zcnt[2 * MAX_T + 1];
    inline void build_scalar(int T_, double s) {
        T = T_;
        pref[0] = 1.0;
        zcnt[0] = 0;
        for (int t = 0; t < 2 * T; ++t) {
            if (s <= 0.0) {
                pref[t + 1] = pref[t];
                zcnt[t + 1] = zcnt[t] + 1;
            } else {
                pref[t + 1] = pref[t] * s;
                zcnt[t + 1] = zcnt[t];
            }
        }
    }
    inline void build_phase(int T_, const double* su) {
        T = T_;
        pref[0] = 1.0;
        zcnt[0] = 0;
        for (int t = 0; t < 2 * T; ++t) {
            double v = su[t % T];
            if (v <= 0.0) {
                pref[t + 1] = pref[t];
                zcnt[t + 1] = zcnt[t] + 1;
            } else {
                pref[t + 1] = pref[t] * v;
                zcnt[t + 1] = zcnt[t];
            }
        }
    }
    inline double prod(int a, int b) const {
        if (b <= a) return 1.0;
        if (zcnt[b] > zcnt[a]) return 0.0;
        return pref[b] / pref[a];
    }
};

struct LoopMoEGroup {
    int L = 0, P = 0, T = 0, E = 0, K = 0, cap = 0, B = 4;
    int pages = 0;
    int step = 0;
    int resident_cnt = 0;
    std::vector<int> occupant;
    std::vector<int> slot_of;
    std::vector<int> last_acc;
    std::vector<int> n_phase;
    std::vector<int> a0, a1, n1;
    std::vector<int8_t> prev_x;
    std::vector<int8_t> layer_seen;

    int64_t elig_sum = 0;
    int64_t evict_sum = 0;
    std::vector<int64_t> elig_phase;
    std::vector<int64_t> evict_phase;

    int64_t misses = 0;
    int64_t demands = 0;
    int64_t bypass_cnt = 0;

    // 0: periodic Markov, 1: pooled LRU, 2: pooled LFU.
    int eviction = 0;
    std::vector<int64_t> frequency;
    int surv_mode = 0;
    int bypass_mode = 0;
    int transient_slots = 0;

    void init(int L_, int P_, int E_, int K_, int cap_, int B_) {
        L = L_; P = P_; T = L * P; E = E_; K = K_; cap = cap_; B = B_;
        pages = L * E;
        occupant.assign(cap, -1);
        slot_of.assign(pages, -1);
        frequency.assign(pages, 0);
        last_acc.assign(pages, -1);
        n_phase.assign(T, 0);
        a0.assign(T * E, 0);
        a1.assign(T * E, 0);
        n1.assign(T * E, 0);
        prev_x.assign(pages, -1);
        layer_seen.assign(L, 0);
        elig_phase.assign(T, 0);
        evict_phase.assign(T, 0);
        reset();
    }

    void reset() {
        step = 0;
        resident_cnt = 0;
        std::fill(occupant.begin(), occupant.end(), -1);
        std::fill(slot_of.begin(), slot_of.end(), -1);
        std::fill(last_acc.begin(), last_acc.end(), -1);
        std::fill(n_phase.begin(), n_phase.end(), 0);
        std::fill(a0.begin(), a0.end(), 0);
        std::fill(a1.begin(), a1.end(), 0);
        std::fill(n1.begin(), n1.end(), 0);
        std::fill(prev_x.begin(), prev_x.end(), -1);
        std::fill(layer_seen.begin(), layer_seen.end(), 0);
        std::fill(elig_phase.begin(), elig_phase.end(), 0);
        std::fill(evict_phase.begin(), evict_phase.end(), 0);
        elig_sum = 0;
        evict_sum = 0;
        misses = 0;
        demands = 0;
        bypass_cnt = 0;
    }

    inline double survival_s() const {
        if (elig_sum <= 0) return 1.0;
        return std::clamp(1.0 - double(evict_sum) / double(elig_sum), 0.0, 1.0);
    }

    inline void build_surv(SurvivalProducts& sp) const {
        if (surv_mode == 0) {
            sp.build_scalar(T, survival_s());
        } else {
            double sg = survival_s();
            double su[MAX_T];
            for (int u = 0; u < T; ++u) {
                if (elig_phase[u] > 0) {
                    su[u] = std::clamp(1.0 - double(evict_phase[u]) / double(elig_phase[u]), 0.0, 1.0);
                } else {
                    su[u] = sg;
                }
            }
            sp.build_phase(T, su);
        }
    }

    inline double pi_cond(int v, int e, int x) const {
        int idx = v * E + e;
        if (x < 0) return (double(a0[idx] + a1[idx]) + 0.5) / (double(n_phase[v]) + 1.0);
        if (x == 1) return (double(a1[idx]) + 0.5) / (double(n1[idx]) + 1.0);
        int n0 = std::max(0, n_phase[v] - n1[idx]);
        return (double(a0[idx]) + 0.5) / (double(n0) + 1.0);
    }

    double compute_VA(int visit, int l, int e, const SurvivalProducts& sp) const {
        int u_list[MAX_T];
        int k_rem = 0;
        for (int p = 0; p < P; ++p) {
            int u = p * L + l;
            if (u > visit) u_list[k_rem++] = u;
        }
        const int u0 = l;
        const double s_T = sp.prod(0, T);
        double b_per = 0.0, q0 = 1.0;
        for (int p = 0; p < P; ++p) {
            int u = p * L + l;
            double h0 = pi_cond(u, e, 0);
            b_per += sp.prod(u0, u) * q0 * h0;
            q0 *= (1.0 - h0);
        }
        double denom = 1.0 - s_T * q0;
        double tail_next = (denom > 1e-12) ? (b_per / denom) : 0.0;

        int x0 = prev_x[l * E + e];
        if (k_rem == 0) {
            double h1 = pi_cond(u0, e, x0);
            double rem_b = 0.0, rem_q = 1.0;
            for (int p = 1; p < P; ++p) {
                int u = p * L + l;
                double h0 = pi_cond(u, e, 0);
                rem_b += sp.prod(u0, u) * rem_q * h0;
                rem_q *= (1.0 - h0);
            }
            double W_after = rem_b + rem_q * s_T * tail_next;
            double W1 = h1 + (1.0 - h1) * W_after;
            return std::clamp(sp.prod(visit + 1, T + u0) * W1, 0.0, 1.0);
        }

        double W = tail_next;
        int next_t = T + u0;
        for (int i = k_rem - 1; i >= 0; --i) {
            int u = u_list[i];
            double h = (i == 0) ? pi_cond(u, e, x0) : pi_cond(u, e, 0);
            W = h + (1.0 - h) * sp.prod(u, next_t) * W;
            next_t = u;
        }
        return std::clamp(sp.prod(visit + 1, u_list[0]) * W, 0.0, 1.0);
    }

    void observe_native(int visit, const int32_t* nat_ids) {
        if (visit == 0) std::fill(layer_seen.begin(), layer_seen.end(), 0);
        const int l = visit % L;
        bool nat_mask[MAX_E]{};
        for (int i = 0; i < B * K; ++i) {
            int e = nat_ids[i];
            if (e >= 0 && e < E) nat_mask[e] = true;
        }
        if (prev_x[l * E] >= 0) {
            n_phase[visit]++;
            for (int e = 0; e < E; ++e) {
                int x = prev_x[l * E + e];
                int idx = visit * E + e;
                if (x == 1) {
                    n1[idx]++;
                    if (nat_mask[e]) a1[idx]++;
                } else {
                    if (nat_mask[e]) a0[idx]++;
                }
            }
        }
        layer_seen[l] = 1;
        for (int e = 0; e < E; ++e) prev_x[l * E + e] = nat_mask[e] ? 1 : 0;
    }

    void commit_and_evict(int visit, const int32_t* active_ids) {
        const int l = visit % L;
        bool act_mask[MAX_E]{};
        int act_list[MAX_E];
        int n_act = 0;
        for (int i = 0; i < B * K; ++i) {
            int e = active_ids[i];
            if (e >= 0 && e < E && !act_mask[e]) {
                act_mask[e] = true;
                act_list[n_act++] = e;
            }
        }
        std::sort(act_list, act_list + n_act);
        demands += n_act;

        int miss_list[MAX_E];
        int n_miss = 0;
        for (int i = 0; i < n_act; ++i) {
            int p = l * E + act_list[i];
            if (slot_of[p] < 0) miss_list[n_miss++] = act_list[i];
        }
        misses += n_miss;
        // A union larger than the bank streams excess cold pages without retention.
        if (!bypass_mode && n_act > cap) {
            bypass_cnt += n_act - cap;
            n_miss -= n_act - cap;
        }

        const int cap_pers = (bypass_mode != 0) ? std::max(1, cap - transient_slots) : cap;

        int n_elig = 0;
        for (int sl = 0; sl < cap_pers; ++sl) {
            int p = occupant[sl];
            if (p < 0) continue;
            if ((p / E) == l && act_mask[p % E]) continue;
            n_elig++;
        }
        for (int i = 0; i < n_act; ++i) {
            int p = l * E + act_list[i];
            if (eviction == 2) ++frequency[p];
            if (slot_of[p] >= 0) last_acc[p] = step;
        }

        int n_evicted = 0;
        if (bypass_mode == 0) {
            if (n_miss > 0) {
                int need_evict = (resident_cnt + n_miss) - cap;
                std::vector<int> victim_slots;
                victim_slots.reserve(n_miss);
                for (int sl = 0; sl < cap && (int)victim_slots.size() < n_miss; ++sl) {
                    if (occupant[sl] < 0) victim_slots.push_back(sl);
                }
                if (need_evict > 0) {
                    SurvivalProducts sp;
                    build_surv(sp);
                    struct Cand { double va; int last; int page; int slot; };
                    std::vector<Cand> cands;
                    cands.reserve(resident_cnt);
                    for (int sl = 0; sl < cap; ++sl) {
                        int p = occupant[sl];
                        if (p < 0) continue;
                        int pl = p / E, pe = p % E;
                        if (pl == l && act_mask[pe]) continue;
                        double value = eviction == 0 ? compute_VA(visit, pl, pe, sp)
                                     : eviction == 2 ? double(frequency[p]) : 0.;
                        cands.push_back({value, last_acc[p], p, sl});
                    }
                    auto cmp = [](const Cand& a, const Cand& b) {
                        if (a.va != b.va) return a.va < b.va;
                        if (a.last != b.last) return a.last < b.last;
                        return a.page < b.page;
                    };
                    if ((int)cands.size() > need_evict) {
                        std::nth_element(cands.begin(), cands.begin() + need_evict, cands.end(), cmp);
                        std::sort(cands.begin(), cands.begin() + need_evict, cmp);
                    } else {
                        std::sort(cands.begin(), cands.end(), cmp);
                    }
                    for (int i = 0; i < need_evict; ++i) {
                        int sl = cands[i].slot;
                        int old_p = cands[i].page;
                        slot_of[old_p] = -1;
                        occupant[sl] = -1;
                        resident_cnt--;
                        victim_slots.push_back(sl);
                        n_evicted++;
                    }
                }
                for (int i = 0; i < n_miss; ++i) {
                    int p = l * E + miss_list[i];
                    int sl = victim_slots[i];
                    occupant[sl] = p;
                    slot_of[p] = sl;
                    last_acc[p] = step;
                    resident_cnt++;
                }
            }
        } else {

            if (n_miss > 0) {
                int free_slots[MAX_E];
                int n_free = 0;
                for (int sl = 0; sl < cap_pers && n_free < n_miss; ++sl) {
                    if (occupant[sl] < 0) free_slots[n_free++] = sl;
                }
                SurvivalProducts sp;
                build_surv(sp);
                struct ColdCand { double va; int e; };
                ColdCand cold[MAX_E];
                for (int i = 0; i < n_miss; ++i) {
                    int e = miss_list[i];
                    cold[i] = {compute_VA(visit, l, e, sp), e};
                }
                std::sort(cold, cold + n_miss, [](const ColdCand& a, const ColdCand& b) {
                    if (a.va != b.va) return a.va > b.va;
                    return a.e < b.e;
                });
                int idx_c = 0;
                while (idx_c < n_miss && idx_c < n_free) {
                    int p = l * E + cold[idx_c].e;
                    int sl = free_slots[idx_c];
                    occupant[sl] = p;
                    slot_of[p] = sl;
                    last_acc[p] = step;
                    resident_cnt++;
                    idx_c++;
                }
                int rem = n_miss - idx_c;
                if (rem > 0) {
                    struct IncCand { double va; int last; int page; int slot; };
                    std::vector<IncCand> incs;
                    incs.reserve(resident_cnt);
                    for (int sl = 0; sl < cap_pers; ++sl) {
                        int p = occupant[sl];
                        if (p < 0) continue;
                        int pl = p / E, pe = p % E;
                        if (pl == l && act_mask[pe]) continue;
                        incs.push_back({compute_VA(visit, pl, pe, sp), last_acc[p], p, sl});
                    }
                    auto cmp_inc = [](const IncCand& a, const IncCand& b) {
                        if (a.va != b.va) return a.va < b.va;
                        if (a.last != b.last) return a.last < b.last;
                        return a.page < b.page;
                    };
                    int k_chk = std::min(rem, (int)incs.size());
                    if ((int)incs.size() > k_chk) {
                        std::nth_element(incs.begin(), incs.begin() + k_chk, incs.end(), cmp_inc);
                        std::sort(incs.begin(), incs.begin() + k_chk, cmp_inc);
                    } else {
                        std::sort(incs.begin(), incs.end(), cmp_inc);
                    }
                    for (int j = 0; j < k_chk; ++j) {
                        if (cold[idx_c].va > incs[j].va + 1e-12) {
                            int sl = incs[j].slot;
                            int old_p = incs[j].page;
                            slot_of[old_p] = -1;
                            int p = l * E + cold[idx_c].e;
                            occupant[sl] = p;
                            slot_of[p] = sl;
                            last_acc[p] = step;
                            n_evicted++;
                            idx_c++;
                        } else {
                            break;
                        }
                    }
                    bypass_cnt += (n_miss - idx_c);
                }
            }
        }
        int evict_for_clock = (bypass_mode != 0) ? std::min(n_elig, n_miss) : n_evicted;
        elig_sum += n_elig;
        evict_sum += evict_for_clock;
        elig_phase[visit] += n_elig;
        evict_phase[visit] += evict_for_clock;
        step++;
    }
};

} // namespace

extern "C" {
void* loopmoe_new(int layers, int passes, int experts, int k, int slots, int batch, int eviction) {
    if (layers < 1 || layers > MAX_L || passes < 1 || passes > MAX_T / layers ||
        experts < 1 || experts > MAX_E || k < 1 || k > MAX_K || k > experts ||
        slots < 1 || slots > layers * experts || batch < 1 || batch > MAX_B ||
        eviction < 0 || eviction > 2) return nullptr;
    auto* group = new LoopMoEGroup();
    group->init(layers, passes, experts, k, slots, batch);
    group->eviction = eviction;
    return group;
}

void loopmoe_delete(LoopMoEGroup* group) { delete group; }

void loopmoe_resident(const LoopMoEGroup* group, uint8_t* out) {
    int base = group->step % group->L * group->E;
    for (int e = 0; e < group->E; ++e) out[e] = group->slot_of[base + e] >= 0;
}

int loopmoe_replay(LoopMoEGroup* group, const int32_t* native, const int32_t* chosen, int visits) {
    if (!group || !native || !chosen || visits < 0) return -1;
    const int stride = group->B * group->K;
    for (int i = 0; i < visits; ++i) {
        const int j = group->step % group->T;
        for (int n = 0; n < stride; ++n) {
            if (native[n] < 0 || native[n] >= group->E || chosen[n] < 0 || chosen[n] >= group->E)
                return -2;
        }
        group->observe_native(j, native);
        group->commit_and_evict(j, chosen);
        native += stride;
        chosen += stride;
    }
    return 0;
}

void loopmoe_counts(const LoopMoEGroup* group, int64_t* out) {
    out[0] = group->misses;
    out[1] = group->demands;
    out[2] = group->bypass_cnt;
}
}
