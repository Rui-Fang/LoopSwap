// Two-bank expert planner for the RTX 5070.
// Implements:
//   - Two-state Jeffreys Markov periodic first-hit eviction (exact Theorem 2, empirical s)
//   - LoopSwap-R: canonical finite-KL w_kl_sqrt + candidate pre-filtering & Minoux lazy greedy
//                 + tight-capacity termination (M_f >= k)
//   - Canonical baselines: Per-Layer LRU (B0a), Unified-LRU, LoopSwap (lam=0),
//                          OEA-Cache, XShare-TopK, MoCCE, CECAR (resident-masked)
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <numeric>
#include <vector>

namespace {

constexpr int LAYERS = 24;
constexpr int NV_LAYERS = 20;  // layers 0..19 -> Bank 0 (NVFP4)
constexpr int MX_LAYERS = 4;   // layers 20..23 -> Bank 1 (MXFP8)
constexpr int E = 128;
constexpr int K = 8;
constexpr int T = 48;
constexpr int MAX_B = 16;

constexpr int SCHEDULE[T] = {
    0, 1, 2, 3, 4, 5,
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23
};

// Canonical LoopSwap finite-KL weights w_kl_sqrt
constexpr double W_CANONICAL[T] = {
    1.0921527358466272, 1.0826258981808483, 1.0858101762642103, 1.0721233841551894,
    0.9805734405466311, 1.0604810068515220, 1.3231238284517903, 1.1696270338252686,
    1.0727426713617456, 1.1505313637715830, 1.1195532014205440, 1.0859471540650099,
    1.1265626373981306, 1.0769940818666859, 0.9651587052150963, 1.0330313435168865,
    0.9611466275847740, 1.1366180478323449, 0.9425628883465468, 0.9651807459674961,
    0.8630035091877870, 0.9185411754047892, 0.8909413612087602, 0.9288681047573165,
    0.9371854199368324, 0.8267718609929111, 0.8821223204585348, 0.9214520964954969,
    0.8740033525205017, 1.0604663058250360, 0.8416026930185079, 0.8346681202695847,
    0.8377601130872044, 0.8971966869991730, 0.9501274616900072, 0.8966058626920078,
    0.8188419128937391, 0.8479286588244651, 0.8307696290382894, 0.9102457852312700,
    0.9421115122741968, 1.0710664082910970, 1.0221650568227510, 1.1731402596842142,
    1.1167110752567535, 1.0859206775991880, 1.1133432443175800, 1.2038923627530800
};

// Calibrated MoCCE mean_logit_range[24]
constexpr double MOCCE_RANGE[LAYERS] = {
    4.496153416165423, 5.940243689673177, 6.534645563263136, 6.7809726096359855,
    6.793540859400916, 8.68146439769771,  3.889363823650961, 4.737141606840952,
    5.45296832199286,  5.869538326311158, 5.738186132020524, 5.836658486805391,
    4.783468058963384, 5.570070000000000, 6.681542137932007, 7.0537353400787755,
    9.439166000000000, 10.24816800000000, 8.439771201830203, 7.630370000000000,
    5.234445617616681, 5.324689148469285, 6.416407824571555, 6.4738259856433915
};

struct LayerPhases {
    int count[LAYERS]{};
    int visits[LAYERS][3]{};
    LayerPhases() {
        for (int v = 0; v < T; ++v) {
            int l = SCHEDULE[v];
            visits[l][count[l]++] = v;
        }
    }
};
const LayerPhases LP;

inline double sigmoid_d(double x) {
    if (x >= 0.0) { double z = std::exp(-x); return 1.0 / (1.0 + z); }
    double z = std::exp(x);
    return z / (1.0 + z);
}

// Policy IDs:
// 0 = Per-Layer LRU (B0a)
// 1 = Unified-LRU
// 2 = LoopSwap (lam=0, Two-State Jeffreys Markov)
// 3 = LoopSwap-R (LoopSwap w_kl_sqrt + lazy+tightcap + Markov)
// 4 = OEA-Cache (p + Markov)
// 5 = XShare-TopK (tau + Markov)
// 6 = MoCCE (lam * mean_logit_range on z + bias + Markov)
// 7 = CECAR (resident-masked margin * norm_VA + Markov)
// 8 = LoopSwap-R Orig (brute-force greedy without candidate filtering)
// 9 = Unified-LFU
// 10 = OEA (native prefix mass)

struct BankState {
    int cap = 0;           // total slots in bank (20*c or 4*c)
    int resident_cnt = 0;
    int step = 0;
    std::vector<int> occupant;     // [cap] -> layer*128 + e or -1
    int slot_of[LAYERS * E];       // global page -> bank-local slot or -1
    int last_access[LAYERS * E];
    int frequency[LAYERS * E];

    // Two-state Jeffreys Markov counters (shared across visits)
    int n_phase[T]{};
    int a0[T][E]{};
    int a1[T][E]{};
    int n1[T][E]{};
    int8_t prev_x[LAYERS][E];

    int64_t elig_sum = 0;
    int64_t evict_sum = 0;
    int64_t cap_hits = 0;

    void init(int cap_) {
        cap = cap_;
        occupant.assign(cap, -1);
        reset();
    }

    void reset() {
        resident_cnt = 0;
        step = 0;
        std::fill(occupant.begin(), occupant.end(), -1);
        std::fill_n(slot_of, LAYERS * E, -1);
        std::fill_n(frequency, LAYERS * E, 0);
        std::fill_n(last_access, LAYERS * E, -1);
        std::memset(n_phase, 0, sizeof(n_phase));
        std::memset(a0, 0, sizeof(a0));
        std::memset(a1, 0, sizeof(a1));
        std::memset(n1, 0, sizeof(n1));
        std::memset(prev_x, -1, sizeof(prev_x));
        elig_sum = 0;
        evict_sum = 0;
        cap_hits = 0;
    }

    inline double survival_s() const {
        if (elig_sum <= 0) return 1.0;
        return std::clamp(1.0 - double(evict_sum) / double(elig_sum), 0.0, 1.0);
    }

    inline void fill_spow(double* spow) const {
        double s = survival_s();
        spow[0] = 1.0;
        for (int i = 1; i <= T; ++i) spow[i] = spow[i - 1] * s;
    }

    inline double pi_cond(int v, int e, int x) const {
        if (x < 0) {
            return (double(a0[v][e] + a1[v][e]) + 0.5) / (double(n_phase[v]) + 1.0);
        }
        if (x == 1) {
            return (double(a1[v][e]) + 0.5) / (double(n1[v][e]) + 1.0);
        }
        int n0 = std::max(0, n_phase[v] - n1[v][e]);
        return (double(a0[v][e]) + 0.5) / (double(n0) + 1.0);
    }

    double compute_VA(int visit, int l, int e, const double* spow) const {
        const int np = LP.count[l];
        int u_list[3];
        int k_rem = 0;
        for (int idx = 0; idx < np; ++idx) {
            int u = LP.visits[l][idx];
            if (u > visit) u_list[k_rem++] = u;
        }
        const int u0 = LP.visits[l][0];
        const double s_T = spow[T];
        double b_per = 0.0, q0 = 1.0;
        for (int idx = 0; idx < np; ++idx) {
            int u = LP.visits[l][idx];
            double h0 = pi_cond(u, e, 0);
            b_per += spow[u - u0] * q0 * h0;
            q0 *= (1.0 - h0);
        }
        double denom = 1.0 - s_T * q0;
        double tail_next = (denom > 1e-12) ? (b_per / denom) : 0.0;

        if (k_rem == 0) {
            double h1 = pi_cond(u0, e, prev_x[l][e]);
            double rem_b = 0.0, rem_q = 1.0;
            for (int idx = 1; idx < np; ++idx) {
                int u = LP.visits[l][idx];
                double h0 = pi_cond(u, e, 0);
                rem_b += spow[u - u0] * rem_q * h0;
                rem_q *= (1.0 - h0);
            }
            double W_after = rem_b + rem_q * s_T * tail_next;
            double W1 = h1 + (1.0 - h1) * W_after;
            return std::clamp(spow[(T + u0) - visit - 1] * W1, 0.0, 1.0);
        }
        double W = tail_next;
        int next_t = T + u0;
        for (int i = k_rem - 1; i >= 0; --i) {
            int u = u_list[i];
            double h = (i == 0) ? pi_cond(u, e, prev_x[l][e]) : pi_cond(u, e, 0);
            W = h + (1.0 - h) * spow[next_t - u] * W;
            next_t = u;
        }
        return std::clamp(spow[u_list[0] - visit - 1] * W, 0.0, 1.0);
    }

    void observe_native(int visit, int n_ids, const int32_t* nat_ids) {
        const int l = SCHEDULE[visit];
        bool nat_mask[E]{};
        for (int i = 0; i < n_ids; ++i) {
            int e = nat_ids[i];
            if (e >= 0 && e < E) nat_mask[e] = true;
        }
        if (prev_x[l][0] >= 0) {
            n_phase[visit]++;
            for (int e = 0; e < E; ++e) {
                int x = prev_x[l][e];
                if (x == 1) {
                    n1[visit][e]++;
                    if (nat_mask[e]) a1[visit][e]++;
                } else {
                    if (nat_mask[e]) a0[visit][e]++;
                }
            }
        }
        for (int e = 0; e < E; ++e) prev_x[l][e] = nat_mask[e] ? 1 : 0;
    }

    // Commit chosen experts with wave-splitting support if n_act > slice_cap (e.g., B0a at c=4 or B=16 lossless!)
    int commit_waves(
        int visit, int l, bool per_layer_lru, int per_layer_c, int evict_mode,
        int n_ids, const int32_t* ids, int32_t* out_wave, int32_t* out_dst, int32_t* out_miss
    ) {
        const int base = l * E;
        const int local_l = (l < NV_LAYERS) ? l : (l - NV_LAYERS);
        const int first_slot = per_layer_lru ? (local_l * per_layer_c) : 0;
        const int slice_cap = per_layer_lru ? per_layer_c : cap;

        bool act_mask[E]{};
        for (int i = 0; i < n_ids; ++i) {
            int e = ids[i];
            if (e >= 0 && e < E) act_mask[e] = true;
        }
        int demand[E];
        int n_dem = 0;
        // Residents first, then misses (minimizes wave-split misses)
        for (int hit = 1; hit >= 0; --hit) {
            for (int e = 0; e < E; ++e) {
                if (act_mask[e] && ((slot_of[base + e] >= 0) == (hit == 1))) {
                    demand[n_dem++] = e;
                }
            }
        }
        std::fill_n(out_wave, E, -1);
        std::fill_n(out_dst, E, -1);
        std::fill_n(out_miss, E, 0);

        // Update last_access for hits & count eligible residents once per visit
        int n_elig = 0;
        for (int sl = first_slot; sl < first_slot + slice_cap; ++sl) {
            int p = occupant[sl];
            if (p < 0) continue;
            if ((p / E) == l && act_mask[p % E]) continue;
            n_elig++;
        }
        for (int i = 0; i < n_dem; ++i) {
            int page = base + demand[i];
            if (evict_mode == 3) ++frequency[page];
            if (slot_of[page] >= 0) last_access[page] = step;
        }

        double spow[T + 1];
        if (evict_mode == 2) fill_spow(spow);

        int n_evicted_total = 0;
        int n_waves = 0;
        for (int start = 0; start < n_dem; start += slice_cap) {
            int end = std::min(start + slice_cap, n_dem);
            std::vector<bool> protect(cap, false);
            int need_slots = 0;
            for (int i = start; i < end; ++i) {
                int sl = slot_of[base + demand[i]];
                if (sl >= 0) protect[sl] = true;
                else need_slots++;
            }
            if (need_slots > 0) {
                std::vector<int> victim_slots;
                victim_slots.reserve(need_slots);
                for (int sl = first_slot; sl < first_slot + slice_cap && (int)victim_slots.size() < need_slots; ++sl) {
                    if (occupant[sl] < 0) victim_slots.push_back(sl);
                }
                int need_evict = need_slots - (int)victim_slots.size();
                if (need_evict > 0) {
                    struct Cand { double va; int last; int page; int slot; };
                    std::vector<Cand> cands;
                    cands.reserve(slice_cap);
                    for (int sl = first_slot; sl < first_slot + slice_cap; ++sl) {
                        if (protect[sl]) continue;
                        int p = occupant[sl];
                        if (p < 0) continue;
                        double va = (evict_mode == 2) ? compute_VA(visit, p / E, p % E, spow) : 0.0;
                        if (evict_mode == 3) va = frequency[p];
                        cands.push_back({va, last_access[p], p, sl});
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
                        slot_of[cands[i].page] = -1;
                        occupant[sl] = -1;
                        resident_cnt--;
                        victim_slots.push_back(sl);
                        n_evicted_total++;
                    }
                }
                int v_idx = 0;
                for (int i = start; i < end; ++i) {
                    int e = demand[i];
                    int page = base + e;
                    if (slot_of[page] < 0) {
                        int sl = victim_slots[v_idx++];
                        occupant[sl] = page;
                        slot_of[page] = sl;
                        last_access[page] = step;
                        resident_cnt++;
                        out_miss[e] = 1;
                    }
                }
            }
            for (int i = start; i < end; ++i) {
                int e = demand[i];
                out_dst[e] = slot_of[base + e];
                out_wave[e] = n_waves;
            }
            n_waves++;
        }

        elig_sum += n_elig;
        evict_sum += n_evicted_total;
        step++;
        return std::max(1, n_waves);
    }
};

struct TwoBankCache {
    int c = 16;
    int policy = 2;
    double weights[T];
    int batch = 4;
    BankState banks[2];  // 0: NVFP4 (20*c), 1: MXFP8 (4*c)

    TwoBankCache(int c_, int policy_, int batch_) : c(c_), policy(policy_), batch(batch_) {
        std::copy_n(W_CANONICAL, T, weights);
        banks[0].init(NV_LAYERS * c);
        banks[1].init(MX_LAYERS * c);
    }

    inline BankState& bank_for(int l) { return banks[(l < NV_LAYERS) ? 0 : 1]; }
    inline int evict_mode() const {
        if (policy == 9) return 3;      // Unified-LFU
        if (policy == 0) return 0;      // Per-Layer LRU
        if (policy == 1) return 1;      // Unified-LRU
        return 2;                       // Two-State Jeffreys Markov
    }
};

inline void compute_native_topk(int B, const float* r, int32_t* nat) {
    for (int b = 0; b < B; ++b) {
        int top_id[K];
        double top_sc[K];
        int cnt = 0;
        for (int e = 0; e < E; ++e) {
            double sc = double(r[b * E + e]);
            if (cnt < K) {
                int pos = cnt++;
                while (pos > 0 && (sc > top_sc[pos - 1] || (sc == top_sc[pos - 1] && e < top_id[pos - 1]))) {
                    top_sc[pos] = top_sc[pos - 1]; top_id[pos] = top_id[pos - 1]; --pos;
                }
                top_sc[pos] = sc; top_id[pos] = e;
            } else if (sc > top_sc[K - 1] || (sc == top_sc[K - 1] && e < top_id[K - 1])) {
                int pos = K - 1;
                while (pos > 0 && (sc > top_sc[pos - 1] || (sc == top_sc[pos - 1] && e < top_id[pos - 1]))) {
                    top_sc[pos] = top_sc[pos - 1]; top_id[pos] = top_id[pos - 1]; --pos;
                }
                top_sc[pos] = sc; top_id[pos] = e;
            }
        }
        for (int k = 0; k < K; ++k) nat[b * K + k] = top_id[k];
    }
}

inline void pick_topk_from_pool(int B, const double* q_sc, const int32_t* nat, const bool* avail, int32_t* out_ids) {
    int pool_ids[E];
    int pool_n = 0;
    for (int e = 0; e < E; ++e) if (avail[e]) pool_ids[pool_n++] = e;
    for (int b = 0; b < B; ++b) {
        int top_id[K];
        double top_sc[K];
        int cnt = 0;
        const double* qb = q_sc + b * E;
        for (int i = 0; i < pool_n; ++i) {
            int e = pool_ids[i];
            double sc = qb[e];
            if (cnt < K) {
                int pos = cnt++;
                while (pos > 0 && (sc > top_sc[pos - 1] || (sc == top_sc[pos - 1] && e < top_id[pos - 1]))) {
                    top_sc[pos] = top_sc[pos - 1]; top_id[pos] = top_id[pos - 1]; --pos;
                }
                top_sc[pos] = sc; top_id[pos] = e;
            } else if (sc > top_sc[K - 1] || (sc == top_sc[K - 1] && e < top_id[K - 1])) {
                int pos = K - 1;
                while (pos > 0 && (sc > top_sc[pos - 1] || (sc == top_sc[pos - 1] && e < top_id[pos - 1]))) {
                    top_sc[pos] = top_sc[pos - 1]; top_id[pos] = top_id[pos - 1]; --pos;
                }
                top_sc[pos] = sc; top_id[pos] = e;
            }
        }
        bool same = true;
        for (int k = 0; k < K; ++k) {
            bool found = false;
            for (int j = 0; j < K; ++j) if (top_id[j] == nat[b * K + k]) { found = true; break; }
            if (!found) { same = false; break; }
        }
        for (int k = 0; k < K; ++k) out_ids[b * K + k] = same ? nat[b * K + k] : top_id[k];
    }
}

void fl_lazy_tightcap(
    int B, const double* q_sc, const int32_t* nat, const bool* warm,
    double lam, int eff_cap, bool use_lazy, int32_t* out_ids, int64_t& cap_hits
) {
    bool avail[E];
    int warm_ids[E];
    int avail_cnt = 0;
    for (int e = 0; e < E; ++e) {
        avail[e] = warm[e];
        if (avail[e]) warm_ids[avail_cnt++] = e;
    }
    // Cold-start forced fill to K
    while (avail_cnt < K) {
        int best_e = -1;
        double best_s = -1e300;
        for (int e = 0; e < E; ++e) {
            if (avail[e]) continue;
            double s = -lam;
            for (int b = 0; b < B; ++b) s += q_sc[b * E + e];
            if (s > best_s) { best_s = s; best_e = e; }
        }
        avail[best_e] = true;
        warm_ids[avail_cnt++] = best_e;
    }

    int top_id[MAX_B][K];
    double top_sc[MAX_B][K];
    for (int b = 0; b < B; ++b) {
        const double* qb = q_sc + b * E;
        int cnt = 0;
        for (int i = 0; i < avail_cnt; ++i) {
            int e = warm_ids[i];
            double sc = qb[e];
            if (cnt < K) {
                int pos = cnt++;
                while (pos > 0 && (sc > top_sc[b][pos - 1] || (sc == top_sc[b][pos - 1] && e < top_id[b][pos - 1]))) {
                    top_sc[b][pos] = top_sc[b][pos - 1]; top_id[b][pos] = top_id[b][pos - 1]; --pos;
                }
                top_sc[b][pos] = sc; top_id[b][pos] = e;
            } else if (sc > top_sc[b][K - 1] || (sc == top_sc[b][K - 1] && e < top_id[b][K - 1])) {
                int pos = K - 1;
                while (pos > 0 && (sc > top_sc[b][pos - 1] || (sc == top_sc[b][pos - 1] && e < top_id[b][pos - 1]))) {
                    top_sc[b][pos] = top_sc[b][pos - 1]; top_id[b][pos] = top_id[b][pos - 1]; --pos;
                }
                top_sc[b][pos] = sc; top_id[b][pos] = e;
            }
        }
    }

    auto admit_one = [&](int best_e) {
        avail[best_e] = true;
        avail_cnt++;
        for (int b = 0; b < B; ++b) {
            double sc = q_sc[b * E + best_e];
            if (sc > top_sc[b][K - 1] || (sc == top_sc[b][K - 1] && best_e < top_id[b][K - 1])) {
                int pos = K - 1;
                while (pos > 0 && (sc > top_sc[b][pos - 1] || (sc == top_sc[b][pos - 1] && best_e < top_id[b][pos - 1]))) {
                    top_sc[b][pos] = top_sc[b][pos - 1]; top_id[b][pos] = top_id[b][pos - 1]; --pos;
                }
                top_sc[b][pos] = sc; top_id[b][pos] = best_e;
            }
        }
    };

    if (!use_lazy) {
        while (true) {
            if (avail_cnt >= eff_cap) { cap_hits++; break; }
            int best_e = -1;
            double best_net = 1e-12;
            for (int e = 0; e < E; ++e) {
                if (avail[e]) continue;
                double gain = 0.0;
                for (int b = 0; b < B; ++b) {
                    double d = q_sc[b * E + e] - top_sc[b][K - 1];
                    if (d > 0.0) gain += d;
                }
                double net = gain - lam;
                if (net > best_net) { best_net = net; best_e = e; }
            }
            if (best_e < 0) break;
            admit_one(best_e);
        }
    } else {
        struct LazyCand { int e; double ub; };
        LazyCand f0[E];
        int f0_n = 0;
        int best_idx = -1;
        double best_net = 1e-12;
        if (avail_cnt < eff_cap) {
            for (int e = 0; e < E; ++e) {
                if (avail[e]) continue;
                double gain = 0.0;
                for (int b = 0; b < B; ++b) {
                    double d = q_sc[b * E + e] - top_sc[b][K - 1];
                    if (d > 0.0) gain += d;
                }
                double net = gain - lam;
                if (net > 1e-12) {
                    if (net > best_net) { best_net = net; best_idx = f0_n; }
                    f0[f0_n++] = {e, net};
                }
            }
        } else {
            cap_hits++;
        }
        if (best_idx >= 0) {
            admit_one(f0[best_idx].e);
            f0[best_idx] = f0[--f0_n];
            if (f0_n > 1) {
                std::sort(f0, f0 + f0_n, [](const LazyCand& a, const LazyCand& b) {
                    if (a.ub != b.ub) return a.ub > b.ub;
                    return a.e < b.e;
                });
            }
            while (f0_n > 0) {
                if (avail_cnt >= eff_cap) { cap_hits++; break; }
                int b_idx = -1, b_e = E;
                double b_net = 1e-12;
                int wn = 0;
                for (int i = 0; i < f0_n; ++i) {
                    int e = f0[i].e;
                    double ub = f0[i].ub;
                    if (ub < b_net || (ub == b_net && e > b_e)) { f0[wn++] = f0[i]; continue; }
                    double gain = 0.0;
                    for (int b = 0; b < B; ++b) {
                        double d = q_sc[b * E + e] - top_sc[b][K - 1];
                        if (d > 0.0) gain += d;
                    }
                    double net = gain - lam;
                    if (net > 1e-12) {
                        f0[wn] = {e, net};
                        if (net > b_net || (b_idx >= 0 && net == b_net && e < b_e)) {
                            b_net = net; b_e = e; b_idx = wn;
                        }
                        wn++;
                    }
                }
                f0_n = wn;
                if (b_idx < 0) break;
                admit_one(f0[b_idx].e);
                for (int i = b_idx + 1; i < f0_n; ++i) f0[i - 1] = f0[i];
                f0_n--;
                if (f0_n > 2) {
                    std::sort(f0, f0 + f0_n, [](const LazyCand& a, const LazyCand& b) {
                        if (a.ub != b.ub) return a.ub > b.ub;
                        return a.e < b.e;
                    });
                }
            }
        }
    }

    for (int b = 0; b < B; ++b) {
        bool same = true;
        for (int k = 0; k < K; ++k) {
            bool found = false;
            for (int j = 0; j < K; ++j) if (top_id[b][j] == nat[b * K + k]) { found = true; break; }
            if (!found) { same = false; break; }
        }
        for (int k = 0; k < K; ++k) out_ids[b * K + k] = same ? nat[b * K + k] : top_id[b][k];
    }
}

}  // namespace

extern "C" {

void* create_cache_edge(int c, int policy, int batch) {
    return new TwoBankCache(c, policy, batch);
}

void set_weights_edge(void* ptr, const double* values) {
    std::copy_n(values, T, static_cast<TwoBankCache*>(ptr)->weights);
}

void free_cache_edge(void* ptr) {
    delete static_cast<TwoBankCache*>(ptr);
}

void observe_native_edge(void* ptr, int j, int n_ids, const int32_t* nat_ids) {
    auto* c = static_cast<TwoBankCache*>(ptr);
    int l = SCHEDULE[j];
    c->bank_for(l).observe_native(j, n_ids, nat_ids);
}

// Unified decode route selection + native Markov observation
void select_routes_edge(
    void* ptr, int j, int B, double param,
    const float* z, const float* r, const float* bias, int32_t* out_ids
) {
    auto* c = static_cast<TwoBankCache*>(ptr);
    const int l = SCHEDULE[j];
    const int base = l * E;
    auto& bank = c->bank_for(l);

    int32_t nat[MAX_B * K];
    compute_native_topk(B, r, nat);
    // Always update two-state Jeffreys Markov counters from NATIVE routes
    bank.observe_native(j, B * K, nat);

    if (c->policy <= 2 || c->policy == 9 || param <= 0.0) {
        std::memcpy(out_ids, nat, B * K * sizeof(int32_t));
        return;
    }

    bool warm[E];
    int warm_cnt = 0;
    for (int e = 0; e < E; ++e) {
        warm[e] = (bank.slot_of[base + e] >= 0);
        if (warm[e]) warm_cnt++;
    }

    if (c->policy == 3 || c->policy == 8) {
        // LoopSwap-R (LoopSwap canonical w_kl_sqrt + lazy+tightcap)
        double q_sc[MAX_B * E];
        const double w_j = c->weights[j];
        for (int b = 0; b < B; ++b)
            for (int e = 0; e < E; ++e)
                q_sc[b * E + e] = double(r[b * E + e]) * w_j;
        int eff_cap = (c->policy == 3) ? std::min(E, std::max(K, bank.cap)) : E;
        fl_lazy_tightcap(B, q_sc, nat, warm, param, eff_cap, c->policy == 3, out_ids, bank.cap_hits);
    } else if (c->policy == 4 || c->policy == 10) {
        // OEA-Cache (exact markov_planner.cpp modular_select OEA_CACHE)
        bool avail[E];
        std::copy_n(warm, E, avail);
        for (int b = 0; b < B; ++b) {
            double u_k[K];
            double total = 0.0, mass = 0.0;
            for (int k = 0; k < K; ++k) {
                int e = nat[b * K + k];
                u_k[k] = sigmoid_d(double(z[b * E + e]));
                total += u_k[k];
                if (c->policy == 4 && warm[e]) mass += u_k[k];
            }
            const double target = param * total;
            for (int k = 0; k < K && mass < target; ++k) {
                int e = nat[b * K + k];
                if (c->policy == 4 && warm[e]) continue;
                mass += u_k[k];
                avail[e] = true;
            }
        }
        int cnt = std::count(avail, avail + E, true);
        double q_sc[MAX_B * E];
        for (int b = 0; b < B; ++b) for (int e = 0; e < E; ++e) q_sc[b * E + e] = double(r[b * E + e]);
        while (cnt < K) {
            int best_e = -1; double best_s = -1e300;
            for (int e = 0; e < E; ++e) {
                if (avail[e]) continue;
                double s = 0.0; for (int b = 0; b < B; ++b) s += q_sc[b * E + e];
                if (s > best_s) { best_s = s; best_e = e; }
            }
            avail[best_e] = true; cnt++;
        }
        pick_topk_from_pool(B, q_sc, nat, avail, out_ids);
    } else if (c->policy == 5) {
        // XShare-TopK (exact markov_planner.cpp modular_select XSHARE_TOPK)
        bool avail[E];
        std::copy_n(warm, E, avail);
        double score[E]{};
        for (int b = 0; b < B; ++b) {
            for (int k = 0; k < K; ++k) {
                int e = nat[b * K + k];
                score[e] += double(r[b * E + e]);
            }
        }
        for (int e = 0; e < E; ++e) avail[e] = avail[e] || (score[e] > param);
        int cnt = std::count(avail, avail + E, true);
        double q_sc[MAX_B * E];
        for (int b = 0; b < B; ++b) for (int e = 0; e < E; ++e) q_sc[b * E + e] = double(r[b * E + e]);
        while (cnt < K) {
            int best_e = -1; double best_s = -1e300;
            for (int e = 0; e < E; ++e) {
                if (avail[e]) continue;
                double s = 0.0; for (int b = 0; b < B; ++b) s += q_sc[b * E + e];
                if (s > best_s) { best_s = s; best_e = e; }
            }
            avail[best_e] = true; cnt++;
        }
        pick_topk_from_pool(B, q_sc, nat, avail, out_ids);
    } else if (c->policy == 6) {
        // MoCCE: sigmoid(z + lam * mean_logit_range[l] * resident) + bias
        const double bonus = param * MOCCE_RANGE[l];
        for (int b = 0; b < B; ++b) {
            int top_id[K]; double top_sc[K]; int cnt = 0;
            for (int e = 0; e < E; ++e) {
                double sc = sigmoid_d(double(z[b * E + e]) + (warm[e] ? bonus : 0.0)) + double(bias[e]);
                if (cnt < K) {
                    int pos = cnt++;
                    while (pos > 0 && (sc > top_sc[pos - 1] || (sc == top_sc[pos - 1] && e < top_id[pos - 1]))) {
                        top_sc[pos] = top_sc[pos - 1]; top_id[pos] = top_id[pos - 1]; --pos;
                    }
                    top_sc[pos] = sc; top_id[pos] = e;
                } else if (sc > top_sc[K - 1] || (sc == top_sc[K - 1] && e < top_id[K - 1])) {
                    int pos = K - 1;
                    while (pos > 0 && (sc > top_sc[pos - 1] || (sc == top_sc[pos - 1] && e < top_id[pos - 1]))) {
                        top_sc[pos] = top_sc[pos - 1]; top_id[pos] = top_id[pos - 1]; --pos;
                    }
                    top_sc[pos] = sc; top_id[pos] = e;
                }
            }
            for (int k = 0; k < K; ++k) out_ids[b * K + k] = top_id[k];
        }
    } else if (c->policy == 7) {
        // CECAR (resident-masked): r + lam * margin[b] * (resident[e] ? norm_VA[e] : 0.0)
        double spow[T + 1];
        bank.fill_spow(spow);
        double vals[E]{};
        double vmax = 0.0;
        for (int e = 0; e < E; ++e) {
            if (warm[e]) {
                vals[e] = bank.compute_VA(j, l, e, spow);
                if (vals[e] > vmax) vmax = vals[e];
            }
        }
        if (vmax > 1e-12) {
            for (int e = 0; e < E; ++e) if (warm[e]) vals[e] /= vmax;
        }
        for (int b = 0; b < B; ++b) {
            double margin = double(r[b * E + nat[b * K + 0]]) - double(r[b * E + nat[b * K + (K - 1)]]);
            int top_id[K]; double top_sc[K]; int cnt = 0;
            for (int e = 0; e < E; ++e) {
                double sc = double(r[b * E + e]) + (warm[e] ? (param * margin * vals[e]) : 0.0);
                if (cnt < K) {
                    int pos = cnt++;
                    while (pos > 0 && (sc > top_sc[pos - 1] || (sc == top_sc[pos - 1] && e < top_id[pos - 1]))) {
                        top_sc[pos] = top_sc[pos - 1]; top_id[pos] = top_id[pos - 1]; --pos;
                    }
                    top_sc[pos] = sc; top_id[pos] = e;
                } else if (sc > top_sc[K - 1] || (sc == top_sc[K - 1] && e < top_id[K - 1])) {
                    int pos = K - 1;
                    while (pos > 0 && (sc > top_sc[pos - 1] || (sc == top_sc[pos - 1] && e < top_id[pos - 1]))) {
                        top_sc[pos] = top_sc[pos - 1]; top_id[pos] = top_id[pos - 1]; --pos;
                    }
                    top_sc[pos] = sc; top_id[pos] = e;
                }
            }
            for (int k = 0; k < K; ++k) out_ids[b * K + k] = top_id[k];
        }
    }
}

int plan_visit_edge(
    void* ptr, int j, const int32_t* ids, int n_ids,
    int32_t* out_wave, int32_t* out_dst, int32_t* out_miss
) {
    auto* c = static_cast<TwoBankCache*>(ptr);
    const int l = SCHEDULE[j];
    auto& bank = c->bank_for(l);
    return bank.commit_waves(j, l, c->policy == 0, c->c, c->evict_mode(), n_ids, ids, out_wave, out_dst, out_miss);
}

int64_t get_cap_hits_edge(void* ptr) {
    auto* c = static_cast<TwoBankCache*>(ptr);
    return c->banks[0].cap_hits + c->banks[1].cap_hits;
}

}  // extern "C"
