// Clean C++20 planner for periodic eviction:
// 1. Two-state Markov Jeffreys demand predictor (zero 513-bin age table, zero 0.95 EMA)
//    + 1 pooled scalar beta (4 bytes; 0 bytes if beta == 0) + observed marginal survival s.
// 2. Two-horizon retention pricing (zero gamma knob):
//    - V^R(l, e): strictly intra-token remaining passes, capped by running optional service value g_{v,x}
//    - V^A(l, e): continuing-stream all-token first-hitting value for eviction
//    - c_{j,e} = lam_j * (1 - V^R_e), preserving exact submodularity & O(BE) dual.
// 3. Optional native-denominator row normalization r_{b,e} / Z_{N_b} (scaled by running/fixed Z_bar).
// 4. Both baseline t_b = tau_b^(k) and 1-step O(BE) coordinate-upgraded LP dual certificate.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include "markov_selectors.h"

namespace {

constexpr int LAYERS = 24;
constexpr int EXPERTS = 128;
constexpr int PAGES = LAYERS * EXPERTS;
constexpr int VISITS = 48;
constexpr int TOPK = 8;
constexpr int MAX_B = 16;

constexpr int SCHEDULE[VISITS] = {
    0, 1, 2, 3, 4, 5,
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23
};

struct LayerPhases {
    int count[LAYERS]{};
    int visits[LAYERS][3]{};
    int next_same[VISITS]{};

    LayerPhases() {
        for (int j = 0; j < VISITS; ++j) {
            int l = SCHEDULE[j];
            visits[l][count[l]++] = j;
            next_same[j] = -1;
        }
        for (int j = 0; j < VISITS; ++j) {
            for (int u = j + 1; u < VISITS; ++u) {
                if (SCHEDULE[u] == SCHEDULE[j]) {
                    next_same[j] = u;
                    break;
                }
            }
        }
    }
};

const LayerPhases LP;

inline double sigmoid_d(double x) {
    if (x > 40.0) return 1.0;
    if (x < -40.0) return 0.0;
    return 1.0 / (1.0 + std::exp(-x));
}

inline double logit_d(double p) {
    p = std::clamp(p, 1e-6, 1.0 - 1e-6);
    return std::log(p / (1.0 - p));
}

struct NextGroup {
    int capacity = 0;
    int logical_batch = 4;

    // Two-state Markov Jeffreys counts per destination visit v and expert e
    int32_t n_phase[VISITS]{};          // total valid transitions observed at destination v
    int32_t n1[VISITS][EXPERTS]{};      // exposures with previous physical-layer membership X = 1
    int32_t a0[VISITS][EXPERTS]{};      // hits with X = 0
    int32_t a1[VISITS][EXPERTS]{};      // hits with X = 1

    // Previous physical-layer membership bit X[l][e] in {-1 (unknown), 0, 1}
    int8_t prev_x[LAYERS][EXPERTS]{};
    // Current-token layer-observed flag and source within-member gate centered diff d_e
    uint8_t layer_seen_tok[LAYERS]{};
    double src_d[LAYERS][EXPERTS]{};
    uint8_t src_has_gate[LAYERS]{};

    // Running optional service value g_{v, x} for hits at visit v with predecessor state x in {0, 1}
    double g_sum[VISITS][2]{};
    int64_t g_cnt[VISITS][2]{};

    // Observed marginal survival counters: s = 1 - evictions / eligible_exposures
    int64_t elig_sum = 0;
    int64_t evict_sum = 0;

    // Cache directory
    int32_t last_access[PAGES]{};
    int32_t lfu_cnt[PAGES]{};
    int32_t slot_of[PAGES]{};
    int32_t occupant[PAGES]{};
    int resident_count = 0;
    int step = 0;
    int64_t misses = 0;

    // Dual certificate telemetry
    int64_t cert_total = 0;
    int64_t cert_closed_orig = 0;
    int64_t cert_closed_1step = 0;
    int64_t cert_warm_total = 0;
    int64_t cert_warm_closed_orig = 0;
    int64_t cert_warm_closed_1step = 0;
    int64_t cert_excl_slack_pos = 0;
    double cert_gap_sum_orig = 0.0;
    double cert_gap_sum_1step = 0.0;
    double cert_gap_max_orig = 0.0;
    double cert_gap_max_1step = 0.0;
    int64_t cold_admit_hist[33]{}; // histogram of cold admissions I in [0..32]
    int64_t cold_admit_sum = 0;
    int64_t cold_admit_max = 0;
    int64_t prefetch_issued = 0;

    // Outer vs core admission counters
    int64_t outer_misses = 0;
    int64_t core_misses = 0;
    int64_t outer_visits = 0;
    int64_t core_visits = 0;

    struct EvictCand { double va; int last; int page; int slot; };
    std::vector<int> victim_buf;
    std::vector<EvictCand> cand_buf;
    void init(int cap, int lbatch) {
        capacity = cap;
        logical_batch = lbatch;
        victim_buf.reserve(EXPERTS);
        cand_buf.reserve(capacity);
        reset();
    }

    void reset() {
        std::memset(n_phase, 0, sizeof(n_phase));
        std::memset(n1, 0, sizeof(n1));
        std::memset(a0, 0, sizeof(a0));
        std::memset(a1, 0, sizeof(a1));
        std::memset(prev_x, -1, sizeof(prev_x));
        std::memset(layer_seen_tok, 0, sizeof(layer_seen_tok));
        std::memset(src_d, 0, sizeof(src_d));
        std::memset(src_has_gate, 0, sizeof(src_has_gate));
        std::memset(g_sum, 0, sizeof(g_sum));
        std::memset(g_cnt, 0, sizeof(g_cnt));
        elig_sum = 0;
        evict_sum = 0;
        for (int p = 0; p < PAGES; ++p) {
            last_access[p] = -1;
            lfu_cnt[p] = 0;
            slot_of[p] = -1;
            occupant[p] = -1;
        }
        resident_count = 0;
        step = 0;
        misses = 0;
        cert_total = 0;
        cert_closed_orig = 0;
        cert_closed_1step = 0;
        cert_warm_total = 0;
        cert_warm_closed_orig = 0;
        cert_warm_closed_1step = 0;
        cert_excl_slack_pos = 0;
        cert_gap_sum_orig = 0.0;
        cert_gap_sum_1step = 0.0;
        cert_gap_max_orig = 0.0;
        cert_gap_max_1step = 0.0;
        std::memset(cold_admit_hist, 0, sizeof(cold_admit_hist));
        cold_admit_sum = 0;
        cold_admit_max = 0;
        prefetch_issued = 0;
        outer_misses = 0;
        core_misses = 0;
        outer_visits = 0;
        core_visits = 0;
    }

    inline double survival_s() const {
        if (elig_sum <= 0) return 1.0;
        return std::clamp(1.0 - double(evict_sum) / double(elig_sum), 0.0, 1.0);
    }

    inline void fill_spow(double* spow) const {
        double s = survival_s();
        spow[0] = 1.0;
        for (int i = 1; i <= VISITS; ++i) spow[i] = spow[i - 1] * s;
    }

    inline double pi_cond(int v, int e, int x) const {
        if (x < 0) {
            int ntot = n_phase[v];
            int atot = a0[v][e] + a1[v][e];
            return (double(atot) + 0.5) / (double(ntot) + 1.0);
        }
        if (x == 1) {
            return (double(a1[v][e]) + 0.5) / (double(n1[v][e]) + 1.0);
        }
        int n0 = std::max(0, n_phase[v] - n1[v][e]);
        return (double(a0[v][e]) + 0.5) / (double(n0) + 1.0);
    }

    inline double hazard_first_visit(int v, int l, int e, double beta_gate) const {
        int x = prev_x[l][e];
        double pi = pi_cond(v, e, x);
        // Gate refinement only on immediate within-token recurrence with X = 1
        if (x == 1 && layer_seen_tok[l] && src_has_gate[l] && beta_gate != 0.0) {
            return sigmoid_d(logit_d(pi) + beta_gate * src_d[l][e]);
        }
        return pi;
    }

    inline double g_mean(int v, int x) const {
        int xi = (x == 1) ? 1 : 0;
        if (g_cnt[v][xi] <= 0) return 0.0;
        return std::clamp(g_sum[v][xi] / double(g_cnt[v][xi]), 0.0, 1.0);
    }

    // Intra-token routing value V^R_j(l, e) in [0, 1]
    // Strictly 0 unless layer l was already seen in THIS token AND has a remaining visit before token end.
    double compute_VR(int visit, int l, int e, const double* spow, double beta_gate) const {
        if (!layer_seen_tok[l]) return 0.0;
        const int np = LP.count[l];
        int fut[3];
        int nf = 0;
        for (int idx = 0; idx < np; ++idx) {
            int u = LP.visits[l][idx];
            if (u > visit) fut[nf++] = u;
        }
        if (nf == 0) return 0.0;

        // Backward finite recursion: W_i = h_i g_i + (1 - h_i) s^{v_{i+1}-v_i} W_{i+1}
        double W = 0.0;
        for (int i = nf - 1; i >= 0; --i) {
            int u = fut[i];
            double h = (i == 0) ? hazard_first_visit(u, l, e, beta_gate) : pi_cond(u, e, 0);
            int x_for_g = (i == 0) ? int(prev_x[l][e]) : 0;
            double gi = g_mean(u, x_for_g);
            double cont = (i + 1 < nf) ? spow[fut[i + 1] - u] * W : 0.0;
            W = h * gi + (1.0 - h) * cont;
        }
        double disc0 = spow[fut[0] - visit - 1];
        return std::clamp(disc0 * W, 0.0, 1.0);
    }

    // Continuing-stream all-token retention value V^A_j(l, e) in [0, 1] for eviction
    double compute_VA(int visit, int l, int e, const double* spow, double beta_gate) const {
        const int np = LP.count[l];
        int u_list[3];
        int v_times[3];
        int k_rem = 0;
        for (int idx = 0; idx < np; ++idx) {
            int u = LP.visits[l][idx];
            if (u > visit) {
                u_list[k_rem] = u;
                v_times[k_rem] = u;
                k_rem++;
            }
        }
        int first_v = (k_rem > 0) ? u_list[0] : LP.visits[l][0];
        int first_t = (k_rem > 0) ? v_times[0] : (VISITS + LP.visits[l][0]);

        const double s_T = spow[VISITS];
        int u0 = LP.visits[l][0];
        double b_per = 0.0, q0 = 1.0;
        for (int idx = 0; idx < np; ++idx) {
            int u = LP.visits[l][idx];
            double h0 = pi_cond(u, e, 0);
            b_per += spow[u - u0] * q0 * h0;
            q0 *= (1.0 - h0);
        }
        double denom = 1.0 - s_T * q0;
        double tail_next_tok = (denom > 1e-12) ? (b_per / denom) : 0.0;

        if (k_rem == 0) {
            double h1 = pi_cond(first_v, e, prev_x[l][e]);
            double rem_b = 0.0, rem_q = 1.0;
            for (int idx = 1; idx < np; ++idx) {
                int u = LP.visits[l][idx];
                double h0 = pi_cond(u, e, 0);
                rem_b += spow[u - u0] * rem_q * h0;
                rem_q *= (1.0 - h0);
            }
            double W_after_first = rem_b + rem_q * s_T * tail_next_tok;
            double W1 = h1 + (1.0 - h1) * W_after_first;
            double disc = spow[first_t - visit - 1];
            return std::clamp(disc * W1, 0.0, 1.0);
        }

        double W = tail_next_tok;
        int next_t = VISITS + u0;
        for (int i = k_rem - 1; i >= 0; --i) {
            int u = u_list[i];
            double h = (i == 0) ? hazard_first_visit(u, l, e, beta_gate) : pi_cond(u, e, 0);
            double cont = spow[next_t - u] * W;
            W = h + (1.0 - h) * cont;
            next_t = u;
        }
        double disc0 = spow[v_times[0] - visit - 1];
        return std::clamp(disc0 * W, 0.0, 1.0);
    }

    // Observe current native packet to update transition counts & source gate feature (AFTER freezing forecast for routing, or BEFORE eviction)
    void observe_packet(
        int visit, int B,
        const int32_t* nat_ids,
        const double* u_unbiased,
        const double* g_obs // [EXPERTS] optional service value at this visit (or nullptr if lossless/prefill)
    ) {
        const int layer = SCHEDULE[visit];
        bool nat_mask[EXPERTS]{};
        for (int i = 0; i < B * TOPK; ++i) {
            int e = nat_ids[i];
            if (e >= 0 && e < EXPERTS) nat_mask[e] = true;
        }

        // 1. Update Markov transition counts using PREVIOUS physical-layer state prev_x[layer][e]
        bool have_prev = (prev_x[layer][0] >= 0);
        if (have_prev) {
            n_phase[visit]++;
            for (int e = 0; e < EXPERTS; ++e) {
                int x = prev_x[layer][e];
                if (x == 1) {
                    n1[visit][e]++;
                    if (nat_mask[e]) a1[visit][e]++;
                } else {
                    if (nat_mask[e]) a0[visit][e]++;
                }
                if (g_obs && nat_mask[e]) {
                    g_sum[visit][x == 1 ? 1 : 0] += g_obs[e];
                    g_cnt[visit][x == 1 ? 1 : 0]++;
                }
            }
        }

        // 2. Update prev_x[layer][e], layer_seen_tok[layer], and centered within-member source gate d_e
        double ze[EXPERTS]{};
        double z_sum = 0.0;
        int z_cnt = 0;
        if (u_unbiased) {
            for (int b = 0; b < B; ++b) {
                for (int k = 0; k < TOPK; ++k) {
                    int e = nat_ids[b * TOPK + k];
                    if (e >= 0 && e < EXPERTS) {
                        double uv = u_unbiased[b * EXPERTS + e];
                        if (uv > ze[e]) ze[e] = uv;
                    }
                }
            }
            for (int e = 0; e < EXPERTS; ++e) {
                if (nat_mask[e]) {
                    z_sum += ze[e];
                    z_cnt++;
                }
            }
        }
        double z_mean = (z_cnt > 0) ? (z_sum / double(z_cnt)) : 0.0;
        layer_seen_tok[layer] = 1;
        src_has_gate[layer] = (u_unbiased != nullptr && z_cnt > 0) ? 1 : 0;
        for (int e = 0; e < EXPERTS; ++e) {
            prev_x[layer][e] = nat_mask[e] ? 1 : 0;
            src_d[layer][e] = (nat_mask[e] && u_unbiased) ? (ze[e] - z_mean) : 0.0;
        }
    }

    int commit_and_evict(
        int visit, int B,
        const int32_t* active_ids,
        double beta_gate,
        int eviction_mode,
        int* out_actions,
        int* out_slots
    ) {
        const int layer = SCHEDULE[visit];
        bool act_mask[EXPERTS]{};
        int act_list[EXPERTS];
        int n_act = 0;
        for (int i = 0; i < B * TOPK; ++i) {
            int e = active_ids[i];
            if (e >= 0 && e < EXPERTS && !act_mask[e]) {
                act_mask[e] = true;
                act_list[n_act++] = e;
            }
        }
        std::sort(act_list, act_list + n_act);

        int miss_list[EXPERTS];
        int n_miss = 0;
        for (int i = 0; i < n_act; ++i) {
            int page = layer * EXPERTS + act_list[i];
            if (slot_of[page] < 0) miss_list[n_miss++] = act_list[i];
        }
        misses += n_miss;
        if (layer < 6 || layer >= 18) {
            outer_misses += n_miss;
            outer_visits++;
        } else {
            core_misses += n_miss;
            core_visits++;
        }

        // Count eligible old residents BEFORE admitting misses (for empirical survival clock s)
        int n_elig = 0;
        for (int sl = 0; sl < capacity; ++sl) {
            int p = occupant[sl];
            if (p < 0) continue;
            int pl = p / EXPERTS, pe = p % EXPERTS;
            if (pl == layer && act_mask[pe]) continue;
            n_elig++;
        }

        // Update LFU counts and last_access for hits
        for (int i = 0; i < n_act; ++i) {
            int page = layer * EXPERTS + act_list[i];
            if (eviction_mode == 3) lfu_cnt[page] += 1;
            if (slot_of[page] >= 0) last_access[page] = step;
        }

        if (n_act > capacity) return -2;
        int action_cnt = 0;
        int n_evicted = 0;
        if (n_miss > 0) {
            int need_evict = (resident_count + n_miss) - capacity;
            auto& victim_slots = victim_buf;
            victim_slots.clear();
            for (int sl = 0; sl < capacity && (int)victim_slots.size() < n_miss; ++sl) {
                if (occupant[sl] < 0) victim_slots.push_back(sl);
            }
            if (need_evict > 0) {
                double spow[VISITS + 1];
                if (eviction_mode == 0) fill_spow(spow);
                auto& cands = cand_buf;
                cands.clear();
                for (int sl = 0; sl < capacity; ++sl) {
                    int p = occupant[sl];
                    if (p < 0) continue;
                    int pl = p / EXPERTS, pe = p % EXPERTS;
                    if (pl == layer && act_mask[pe]) continue;
                    double va = 0.0;
                    if (eviction_mode == 0) va = compute_VA(visit, pl, pe, spow, beta_gate);
                    else if (eviction_mode == 3) va = double(lfu_cnt[p]);
                    cands.push_back({va, last_access[p], p, sl});
                }
                auto cmp = [](const EvictCand& a, const EvictCand& b) {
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
                    resident_count--;
                    victim_slots.push_back(sl);
                    n_evicted++;
                }
            }
            for (int i = 0; i < n_miss; ++i) {
                int e = miss_list[i];
                int page = layer * EXPERTS + e;
                int sl = victim_slots[i];
                occupant[sl] = page;
                slot_of[page] = sl;
                last_access[page] = step;
                resident_count++;
                if (out_actions) {
                    out_actions[2 * action_cnt] = e;
                    out_actions[2 * action_cnt + 1] = sl;
                }
                action_cnt++;
            }
        }

        // Update survival counters from committed bank events
        elig_sum += n_elig;
        evict_sum += n_evicted;

        if (out_slots) {
            for (int i = 0; i < B * TOPK; ++i) {
                int e = active_ids[i];
                out_slots[i] = (e >= 0 && e < EXPERTS) ? slot_of[layer * EXPERTS + e] : -1;
            }
        }
        step++;
        return action_cnt;
    }
};

struct NextEngine {
    int num_groups = 1;
    std::vector<NextGroup> groups;
    double step_weights[VISITS]{};  // multiplicative quality weights w_j >= 0 (no division!)
    double lam = 0.0;
    double beta_gate = 0.0;
    int use_exchange = 1;           // 1: V^R - mu_vic (zero gamma), 0: uniform lam
    int norm_z = 0;                 // 1: divide r_b by native combine sum Z_{N_b} * Z_bar
    double z_bar = 1.0;
    int track_cert = 0;
    int eviction_mode = 0;          // 0: Two-State V^A (default), 1: Unified-LRU
    int selector_mode = 0;          // 0: Batch-Union FL (default), 1: Separable Uniform Bias
};

void separable_select(
    int B,
    const double* q_sc,
    const int32_t* nat_ids,
    const bool* warm_layer,
    const double* cold_prices,
    int32_t* out_ids
) {
    for (int b = 0; b < B; ++b) {
        int top_id[TOPK];
        double top_sc[TOPK];
        int cnt = 0;
        for (int e = 0; e < EXPERTS; ++e) {
            double sc = q_sc[b * EXPERTS + e] - (warm_layer[e] ? 0.0 : cold_prices[e]);
            if (cnt < TOPK) {
                int pos = cnt++;
                while (pos > 0 && (sc > top_sc[pos - 1] || (sc == top_sc[pos - 1] && e < top_id[pos - 1]))) {
                    top_sc[pos] = top_sc[pos - 1];
                    top_id[pos] = top_id[pos - 1];
                    --pos;
                }
                top_sc[pos] = sc;
                top_id[pos] = e;
            } else if (sc > top_sc[TOPK - 1] || (sc == top_sc[TOPK - 1] && e < top_id[TOPK - 1])) {
                int pos = TOPK - 1;
                while (pos > 0 && (sc > top_sc[pos - 1] || (sc == top_sc[pos - 1] && e < top_id[pos - 1]))) {
                    top_sc[pos] = top_sc[pos - 1];
                    top_id[pos] = top_id[pos - 1];
                    --pos;
                }
                top_sc[pos] = sc;
                top_id[pos] = e;
            }
        }
        bool same = true;
        for (int k = 0; k < TOPK; ++k) {
            int ne = nat_ids[b * TOPK + k];
            bool found = false;
            for (int j = 0; j < TOPK; ++j) if (top_id[j] == ne) { found = true; break; }
            if (!found) { same = false; break; }
        }
        if (same) {
            for (int k = 0; k < TOPK; ++k) out_ids[b * TOPK + k] = nat_ids[b * TOPK + k];
        } else {
            for (int k = 0; k < TOPK; ++k) out_ids[b * TOPK + k] = top_id[k];
        }
    }
}


// The native packet is ordered by descending biased score, then ascending ID.
// OEA receives unbiased combine weights in that same order, including their common scale.
void modular_select(int mode, int batch, const float* const* scores, const float* const* masses,
                    const int32_t* native, const bool* warm, double threshold, int32_t* selected) {
    bool available[EXPERTS];
    std::copy_n(warm, EXPERTS, available);
    if (mode == OEA_STD || mode == OEA_CACHE) {
        for (int b = 0; b < batch; ++b) {
            double total = 0.0, mass = 0.0;
            for (int k = 0; k < TOPK; ++k) {
                total += double(masses[b][k]);
                if (mode == OEA_CACHE && warm[native[b * TOPK + k]])
                    mass += double(masses[b][k]);
            }
            const double target = threshold * total;
            for (int k = 0; k < TOPK && mass < target; ++k) {
                int e = native[b * TOPK + k];
                if (mode == OEA_CACHE && warm[e]) continue;
                mass += double(masses[b][k]);
                available[e] = true;
            }
        }
    } else if (mode == XSHARE_TOPK) {
        double score[EXPERTS]{};
        for (int b = 0; b < batch; ++b) {
            for (int k = 0; k < TOPK; ++k) {
                int e = native[b * TOPK + k];
                score[e] += double(scores[b][e]);
            }
        }
        for (int e = 0; e < EXPERTS; ++e) available[e] |= score[e] > threshold;
    } else if (std::count(warm, warm + EXPERTS, true) >= TOPK) {
        // An underfull warm pool has no kth score. The mandatory fill handles it.
        double tau[MAX_B];
        for (int b = 0; b < batch; ++b) {
            float top[TOPK];
            std::fill_n(top, TOPK, -std::numeric_limits<float>::infinity());
            for (int e = 0; e < EXPERTS; ++e) {
                if (!warm[e] || scores[b][e] <= top[TOPK - 1]) continue;
                int k = TOPK - 1;
                while (k > 0 && scores[b][e] > top[k - 1]) {
                    top[k] = top[k - 1];
                    --k;
                }
                top[k] = scores[b][e];
            }
            tau[b] = top[TOPK - 1];
        }
        for (int e = 0; e < EXPERTS; ++e) {
            if (warm[e]) continue;
            double gain = 0.0;
            for (int b = 0; b < batch; ++b)
                gain += std::max(0.0, double(scores[b][e]) - tau[b]);
            available[e] = gain > threshold;
        }
    }

    int size = std::count(available, available + EXPERTS, true);
    while (size < TOPK) {
        int best = -1;
        double best_score = -std::numeric_limits<double>::infinity();
        for (int e = 0; e < EXPERTS; ++e) {
            if (available[e]) continue;
            double sum = 0.0;
            for (int b = 0; b < batch; ++b) sum += double(scores[b][e]);
            if (best < 0 || sum > best_score) {
                best = e;
                best_score = sum;
            }
        }
        available[best] = true;
        ++size;
    }

    int pool[EXPERTS];
    int count = 0;
    for (int e = 0; e < EXPERTS; ++e) {
        if (available[e]) pool[count++] = e;
    }
    // Only the selected union is committed, which prunes every unused cold admission.
    for (int b = 0; b < batch; ++b) {
        auto better = [&](int a, int c) {
            return scores[b][a] > scores[b][c] || (scores[b][a] == scores[b][c] && a < c);
        };
        std::partial_sort_copy(pool, pool + count, selected + b * TOPK,
                               selected + (b + 1) * TOPK, better);
    }
}

void fl_heterogeneous_with_cert(
    int B,
    const double* q_sc,         // [B * EXPERTS]
    const int32_t* nat_ids,     // [B * TOPK]
    const bool* warm_layer,     // [EXPERTS]
    const double* cold_prices,  // [EXPERTS]
    int32_t* out_ids,           // [B * TOPK]
    bool compute_cert,
    double& gap_orig,
    double& gap_1step,
    int& excl_slack_pos,
    int& cold_admit_cnt
) {
    bool avail[EXPERTS];
    int avail_cnt = 0;
    for (int e = 0; e < EXPERTS; ++e) {
        avail[e] = warm_layer[e];
        if (avail[e]) avail_cnt++;
    }
    // Cold-start forced fills ranked by sum_b q_{b,e} - cold_prices[e] (Theory Auditor Thm. 2 fix!)
    while (avail_cnt < TOPK) {
        int best_e = -1;
        double best_s = -1e300;
        for (int e = 0; e < EXPERTS; ++e) {
            if (avail[e]) continue;
            double s = -cold_prices[e];
            for (int b = 0; b < B; ++b) s += q_sc[b * EXPERTS + e];
            if (s > best_s) {
                best_s = s;
                best_e = e;
            }
        }
        avail[best_e] = true;
        avail_cnt++;
    }

    int top_id[MAX_B][TOPK];
    double top_sc[MAX_B][TOPK];
    for (int b = 0; b < B; ++b) {
        int cnt = 0;
        for (int e = 0; e < EXPERTS; ++e) {
            if (!avail[e]) continue;
            double sc = q_sc[b * EXPERTS + e];
            if (cnt < TOPK) {
                int pos = cnt++;
                while (pos > 0 && (sc > top_sc[b][pos - 1] || (sc == top_sc[b][pos - 1] && e < top_id[b][pos - 1]))) {
                    top_sc[b][pos] = top_sc[b][pos - 1];
                    top_id[b][pos] = top_id[b][pos - 1];
                    --pos;
                }
                top_sc[b][pos] = sc;
                top_id[b][pos] = e;
            } else if (sc > top_sc[b][TOPK - 1] || (sc == top_sc[b][TOPK - 1] && e < top_id[b][TOPK - 1])) {
                int pos = TOPK - 1;
                while (pos > 0 && (sc > top_sc[b][pos - 1] || (sc == top_sc[b][pos - 1] && e < top_id[b][pos - 1]))) {
                    top_sc[b][pos] = top_sc[b][pos - 1];
                    top_id[b][pos] = top_id[b][pos - 1];
                    --pos;
                }
                top_sc[b][pos] = sc;
                top_id[b][pos] = e;
            }
        }
    }

    while (true) {
        int best_e = -1;
        double best_net = 1e-12;
        for (int e = 0; e < EXPERTS; ++e) {
            if (avail[e]) continue;
            double gain = 0.0;
            for (int b = 0; b < B; ++b) {
                double diff = q_sc[b * EXPERTS + e] - top_sc[b][TOPK - 1];
                if (diff > 0.0) gain += diff;
            }
            double net = gain - cold_prices[e];
            if (net > best_net) {
                best_net = net;
                best_e = e;
            }
        }
        if (best_e < 0) break;
        avail[best_e] = true;
        for (int b = 0; b < B; ++b) {
            double sc = q_sc[b * EXPERTS + best_e];
            if (sc > top_sc[b][TOPK - 1] || (sc == top_sc[b][TOPK - 1] && best_e < top_id[b][TOPK - 1])) {
                int pos = TOPK - 1;
                while (pos > 0 && (sc > top_sc[b][pos - 1] || (sc == top_sc[b][pos - 1] && best_e < top_id[b][pos - 1]))) {
                    top_sc[b][pos] = top_sc[b][pos - 1];
                    top_id[b][pos] = top_id[b][pos - 1];
                    --pos;
                }
                top_sc[b][pos] = sc;
                top_id[b][pos] = best_e;
            }
        }
    }

    // Optional O(BE) dual certificate: baseline t_b = tau_b^(k) AND 1-step coordinate upgrade toward tau_b^(k+1)
    gap_orig = 0.0;
    gap_1step = 0.0;
    excl_slack_pos = 0;
    cold_admit_cnt = 0;
    if (compute_cert) {
        bool used[EXPERTS]{};
        double primal = 0.0;
        for (int b = 0; b < B; ++b) {
            for (int k = 0; k < TOPK; ++k) {
                primal += top_sc[b][k];
                used[top_id[b][k]] = true;
            }
        }
        for (int e = 0; e < EXPERTS; ++e) {
            if (used[e] && !warm_layer[e]) {
                primal -= cold_prices[e];
                cold_admit_cnt++;
            }
        }

        auto eval_dual = [&](const double* t_vec) {
            double val = 0.0;
            for (int b = 0; b < B; ++b) val += double(TOPK) * t_vec[b];
            for (int e = 0; e < EXPERTS; ++e) {
                double a_e = 0.0;
                for (int b = 0; b < B; ++b) {
                    double d = q_sc[b * EXPERTS + e] - t_vec[b];
                    if (d > 0.0) a_e += d;
                }
                if (warm_layer[e]) val += a_e;
                else if (a_e > cold_prices[e]) val += (a_e - cold_prices[e]);
            }
            return val;
        };

        double t_orig[MAX_B];
        double t_next[MAX_B];
        for (int b = 0; b < B; ++b) {
            t_orig[b] = top_sc[b][TOPK - 1];
            double k1 = -1e300;
            for (int e = 0; e < EXPERTS; ++e) {
                if (!avail[e]) continue;
                bool in_top = false;
                for (int k = 0; k < TOPK; ++k) if (top_id[b][k] == e) { in_top = true; break; }
                if (!in_top && q_sc[b * EXPERTS + e] > k1) k1 = q_sc[b * EXPERTS + e];
            }
            t_next[b] = (k1 > -1e200) ? k1 : t_orig[b];
        }
        // Check excluded slack at t_orig (Thm. 3: strictly 0 by greedy stopping!)
        for (int e = 0; e < EXPERTS; ++e) {
            if (avail[e]) continue;
            double a_e = 0.0;
            for (int b = 0; b < B; ++b) {
                double d = q_sc[b * EXPERTS + e] - t_orig[b];
                if (d > 0.0) a_e += d;
            }
            if (a_e - cold_prices[e] > 1e-9) excl_slack_pos = 1;
        }
        gap_orig = std::max(0.0, eval_dual(t_orig) - primal);

        double t_cur[MAX_B];
        for (int b = 0; b < B; ++b) t_cur[b] = t_orig[b];
        double best_dual = eval_dual(t_cur);
        for (int b = 0; b < B; ++b) {
            double cands[4] = {t_orig[b], t_next[b], 0.5 * (t_orig[b] + t_next[b]), t_orig[b]};
            int rk_e = top_id[b][TOPK - 1];
            if (!warm_layer[rk_e]) {
                double other_a = 0.0;
                for (int b2 = 0; b2 < B; ++b2) {
                    if (b2 == b) continue;
                    double d = q_sc[b2 * EXPERTS + rk_e] - t_cur[b2];
                    if (d > 0.0) other_a += d;
                }
                double kink = q_sc[b * EXPERTS + rk_e] - std::max(0.0, cold_prices[rk_e] - other_a);
                cands[3] = std::clamp(kink, t_next[b], t_orig[b]);
            }
            double best_tb = t_cur[b];
            for (double cand_t : cands) {
                t_cur[b] = cand_t;
                double dv = eval_dual(t_cur);
                if (dv < best_dual) {
                    best_dual = dv;
                    best_tb = cand_t;
                }
            }
            t_cur[b] = best_tb;
        }
        gap_1step = std::max(0.0, best_dual - primal);
    }

    for (int b = 0; b < B; ++b) {
        bool same = true;
        for (int k = 0; k < TOPK; ++k) {
            int ne = nat_ids[b * TOPK + k];
            bool found = false;
            for (int j = 0; j < TOPK; ++j) if (top_id[b][j] == ne) { found = true; break; }
            if (!found) { same = false; break; }
        }
        if (same) {
            for (int k = 0; k < TOPK; ++k) out_ids[b * TOPK + k] = nat_ids[b * TOPK + k];
        } else {
            for (int k = 0; k < TOPK; ++k) out_ids[b * TOPK + k] = top_id[b][k];
        }
    }
}

}  // namespace

extern "C" {

void* batch_union_new(
    int num_groups, int capacity, int logical_batch,
    const double* step_weights,
    double lam, double beta_gate, int use_exchange, int norm_z, double z_bar, int track_cert
) {
    auto* eng = new NextEngine();
    eng->num_groups = num_groups;
    eng->lam = lam;
    eng->beta_gate = beta_gate;
    eng->use_exchange = use_exchange;
    eng->norm_z = norm_z;
    eng->z_bar = z_bar;
    eng->track_cert = track_cert;
    for (int j = 0; j < VISITS; ++j) eng->step_weights[j] = step_weights[j];
    eng->groups.resize(num_groups);
    for (int g = 0; g < num_groups; ++g) eng->groups[g].init(capacity, logical_batch);
    return eng;
}

void batch_union_delete(void* ptr) { delete static_cast<NextEngine*>(ptr); }

void batch_union_reset_all(void* ptr) {
    auto* eng = static_cast<NextEngine*>(ptr);
    for (auto& g : eng->groups) g.reset();
}

void batch_union_reset_group(void* ptr, int group) {
    static_cast<NextEngine*>(ptr)->groups[group].reset();
}

int64_t batch_union_group_misses(void* ptr, int group) {
    return static_cast<NextEngine*>(ptr)->groups[group].misses;
}

void batch_union_group_slots(void* ptr, int group, int32_t* out_slots) {
    auto* eng = static_cast<NextEngine*>(ptr);
    std::memcpy(out_slots, eng->groups[group].slot_of, PAGES * sizeof(int32_t));
}

void batch_union_set_modes(void* ptr, int eviction_mode, int selector_mode) {
    auto* eng = static_cast<NextEngine*>(ptr);
    eng->eviction_mode = eviction_mode;
    eng->selector_mode = selector_mode;
}

void batch_union_stats(void* ptr, int64_t* out_i64, double* out_f64) {
    auto* eng = static_cast<NextEngine*>(ptr);
    int64_t ct = 0, co = 0, c1 = 0, om = 0, cm = 0, ov = 0, cv = 0;
    double go = 0.0, g1 = 0.0;
    for (const auto& g : eng->groups) {
        ct += g.cert_total; co += g.cert_closed_orig; c1 += g.cert_closed_1step;
        om += g.outer_misses; cm += g.core_misses; ov += g.outer_visits; cv += g.core_visits;
        go += g.cert_gap_sum_orig; g1 += g.cert_gap_sum_1step;
    }
    out_i64[0] = ct; out_i64[1] = co; out_i64[2] = c1;
    out_i64[3] = om; out_i64[4] = cm; out_i64[5] = ov; out_i64[6] = cv;
    out_f64[0] = go; out_f64[1] = g1;
}

void batch_union_stats_ex(void* ptr, int64_t* out_i64, double* out_f64, int64_t* out_hist33) {
    auto* eng = static_cast<NextEngine*>(ptr);
    int64_t ct = 0, co = 0, c1 = 0, wt = 0, wo = 0, w1 = 0, exs = 0, csum = 0, cmax = 0, orb = 0;
    double go = 0.0, g1 = 0.0, gmo = 0.0, gm1 = 0.0;
    if (out_hist33) std::memset(out_hist33, 0, 33 * sizeof(int64_t));
    for (const auto& g : eng->groups) {
        ct += g.cert_total; co += g.cert_closed_orig; c1 += g.cert_closed_1step;
        wt += g.cert_warm_total; wo += g.cert_warm_closed_orig; w1 += g.cert_warm_closed_1step;
        exs += g.cert_excl_slack_pos;
        csum += g.cold_admit_sum;
        if (g.cold_admit_max > cmax) cmax = g.cold_admit_max;
        orb += g.prefetch_issued;
        go += g.cert_gap_sum_orig; g1 += g.cert_gap_sum_1step;
        if (g.cert_gap_max_orig > gmo) gmo = g.cert_gap_max_orig;
        if (g.cert_gap_max_1step > gm1) gm1 = g.cert_gap_max_1step;
        if (out_hist33) {
            for (int i = 0; i < 33; ++i) out_hist33[i] += g.cold_admit_hist[i];
        }
    }
    out_i64[0] = ct; out_i64[1] = co; out_i64[2] = c1;
    out_i64[3] = wt; out_i64[4] = wo; out_i64[5] = w1;
    out_i64[6] = exs; out_i64[7] = csum; out_i64[8] = cmax; out_i64[9] = orb;
    out_f64[0] = go; out_f64[1] = g1; out_f64[2] = gmo; out_f64[3] = gm1;
}

int batch_union_prefetch_stage(
    void* ptr, int group, int visit, int target,
    double theta, int budget, int32_t* out_actions
) {
    auto* eng = static_cast<NextEngine*>(ptr);
    if (visit < 0 || visit >= VISITS || target < 0 || target >= VISITS ||
        budget < 0 || budget > 8 || theta < 0.0 || theta > 1.0) return -1;
    if (budget == 0 || eng->lam > 0.0 || eng->eviction_mode != 0) return 0;
    auto& g = eng->groups[group];
    const int layer = SCHEDULE[target];
    const int base = layer * EXPERTS;
    double spow[VISITS + 1];
    g.fill_spow(spow);

    double values[PAGES];
    for (int sl = 0; sl < g.capacity; ++sl) {
        int p = g.occupant[sl];
        if (p < 0) continue;
        values[p] = g.compute_VA(visit, p / EXPERTS, p % EXPERTS, spow, eng->beta_gate);
    }
    double incoming[EXPERTS];
    double hit_prob[EXPERTS];
    for (int e = 0; e < EXPERTS; ++e) {
        hit_prob[e] = g.pi_cond(target, e, g.prev_x[layer][e]);
        incoming[e] = g.compute_VA(visit, layer, e, spow, eng->beta_gate);
    }

    int count = 0;
    for (; count < budget; ++count) {
        int best = -1;
        for (int e = 0; e < EXPERTS; ++e) {
            if (g.slot_of[base + e] >= 0 || hit_prob[e] <= theta) continue;
            if (best < 0 || incoming[e] > incoming[best]) best = e;
        }
        if (best < 0) break;

        int vic_slot = -1;
        int vic_page = -1;
        double vic_val = 1e300;
        int vic_last = 0x7fffffff;
        if (g.resident_count < g.capacity) {
            for (int sl = 0; sl < g.capacity; ++sl) {
                if (g.occupant[sl] < 0) {
                    vic_slot = sl;
                    vic_val = -1e300;
                    break;
                }
            }
        } else {
            for (int sl = 0; sl < g.capacity; ++sl) {
                int p = g.occupant[sl];
                if (p < 0 || g.last_access[p] >= g.step - 1) continue;
                double v = values[p];
                int la = g.last_access[p];
                if (vic_slot < 0 || v < vic_val || (v == vic_val && (la < vic_last || (la == vic_last && p < vic_page)))) {
                    vic_slot = sl;
                    vic_page = p;
                    vic_val = v;
                    vic_last = la;
                }
            }
        }
        if (vic_slot < 0 || incoming[best] <= vic_val) break;
        if (vic_page >= 0) {
            g.slot_of[vic_page] = -1;
            g.occupant[vic_slot] = -1;
            g.resident_count--;
        }
        int page = base + best;
        g.slot_of[page] = vic_slot;
        g.occupant[vic_slot] = page;
        g.last_access[page] = g.step - 1;
        g.resident_count++;
        values[page] = incoming[best];
        out_actions[2 * count] = best;
        out_actions[2 * count + 1] = vic_slot;
    }
    g.prefetch_issued += count;
    return count;
}

int batch_union_prefill_group(
    void* ptr, int group, int visit, int B,
    const int32_t* nat_ids, int* out_actions, int* out_slots
) {
    auto* eng = static_cast<NextEngine*>(ptr);
    if (group < 0 || group >= eng->num_groups || visit < 0 || visit >= VISITS || B < 1 || B > MAX_B) return -1;
    auto& g = eng->groups[group];
    if (B * TOPK > g.capacity) {
        bool seen[EXPERTS]{};
        int count = 0;
        for (int i = 0; i < B * TOPK; ++i) {
            const int e = nat_ids[i];
            if (e >= 0 && e < EXPERTS && !seen[e]) {
                seen[e] = true;
                if (++count > g.capacity) return -2;
            }
        }
    }
    if (visit == 0) std::memset(g.layer_seen_tok, 0, sizeof(g.layer_seen_tok));
    g.observe_packet(visit, B, nat_ids, nullptr, nullptr);
    return g.commit_and_evict(visit, B, nat_ids, eng->beta_gate, eng->eviction_mode, out_actions, out_slots);
}

int batch_union_plan_decode(
    void* ptr, int visit, int rows, int stride, int logits_off,
    const float* packet, const int32_t* members,
    int32_t* out_selected, int32_t* out_slots, int32_t* out_actions, int32_t* out_changed
) {
    auto* eng = static_cast<NextEngine*>(ptr);
    if (visit < 0 || visit >= VISITS) return -1;
    // Stage only geometries in which the union can exceed capacity.
    // Keep observations and counters atomic across packed groups on rejection.
    std::vector<NextGroup> staged;
    if (std::min(EXPERTS, TOPK * eng->groups[0].logical_batch) > eng->groups[0].capacity)
        staged = eng->groups;
    auto& groups = staged.empty() ? eng->groups : staged;
    const int layer = SCHEDULE[visit];
    const double w_j = eng->step_weights[visit];
    std::fill_n(out_selected, rows * TOPK, -1);
    std::fill_n(out_slots, rows * TOPK, -1);
    int total_misses = 0;
    int any_changed = 0;

    for (int g_idx = 0; g_idx < eng->num_groups; ++g_idx) {
        const int mem_stride = std::max(4, eng->groups[g_idx].logical_batch);
        const int32_t* grp_rows = members + g_idx * mem_stride;
        int B = 0;
        while (B < mem_stride && B < MAX_B && grp_rows[B] >= 0) ++B;
        if (B == 0) continue;

        auto& g = groups[g_idx];
        if (visit == 0) std::memset(g.layer_seen_tok, 0, sizeof(g.layer_seen_tok));

        int32_t nat[MAX_B * TOPK];
        double q_sc[MAX_B * EXPERTS];
        double u_unb[MAX_B * EXPERTS];
        const double* u_ptr = nullptr;
        const float* scores[MAX_B];
        const float* masses[MAX_B]{};
        const bool modular = eng->selector_mode >= OEA_STD;
        const bool oea = eng->selector_mode == OEA_STD || eng->selector_mode == OEA_CACHE;
        if (oea && (logits_off <= 0 || logits_off + TOPK > stride)) return -1;

        for (int b = 0; b < B; ++b) {
            const float* row_p = packet + grp_rows[b] * stride;
            std::memcpy(nat + b * TOPK, row_p, TOPK * sizeof(int32_t));
            scores[b] = row_p + TOPK;
            if (modular) {
                if (oea) masses[b] = row_p + logits_off;
                continue;
            }
            double scale_b = w_j;
            if (logits_off > 0) {
                for (int e = 0; e < EXPERTS; ++e) u_unb[b * EXPERTS + e] = sigmoid_d(double(row_p[logits_off + e]));
                u_ptr = u_unb;
                if (eng->norm_z) {
                    double zb = 1e-6;
                    for (int k = 0; k < TOPK; ++k) zb += u_unb[b * EXPERTS + nat[b * TOPK + k]];
                    scale_b *= (eng->z_bar / zb);
                }
            }
            for (int e = 0; e < EXPERTS; ++e) q_sc[b * EXPERTS + e] = double(scores[b][e]) * scale_b;
        }

        double g_obs[EXPERTS]{};
        const double* g_ptr = nullptr;
        if (!modular && eng->lam > 0.0) {
            double k1_sc[MAX_B];
            bool in_nat[MAX_B][EXPERTS]{};
            for (int b = 0; b < B; ++b) {
                for (int k = 0; k < TOPK; ++k) in_nat[b][nat[b * TOPK + k]] = true;
                double best_out = -1e300;
                for (int e = 0; e < EXPERTS; ++e) {
                    if (!in_nat[b][e] && q_sc[b * EXPERTS + e] > best_out) best_out = q_sc[b * EXPERTS + e];
                }
                k1_sc[b] = best_out;
            }
            for (int e = 0; e < EXPERTS; ++e) {
                double surp = 0.0;
                for (int b = 0; b < B; ++b) {
                    if (in_nat[b][e]) {
                        double diff = q_sc[b * EXPERTS + e] - k1_sc[b];
                        if (diff > 0.0) surp += diff;
                    }
                }
                g_obs[e] = std::min(1.0, surp / eng->lam);
            }
            g_ptr = g_obs;
        }

        g.observe_packet(visit, B, nat, u_ptr, g_ptr);

        int32_t sel[MAX_B * TOPK];
        if (modular) {
            bool warm[EXPERTS];
            for (int e = 0; e < EXPERTS; ++e) warm[e] = g.slot_of[layer * EXPERTS + e] >= 0;
            modular_select(eng->selector_mode, B, scores, masses, nat, warm, eng->lam, sel);
        } else if (eng->lam <= 0.0) {
            std::memcpy(sel, nat, B * TOPK * sizeof(int32_t));
        } else {
            bool warm_layer[EXPERTS];
            int warm_cnt = 0;
            for (int e = 0; e < EXPERTS; ++e) {
                warm_layer[e] = (g.slot_of[layer * EXPERTS + e] >= 0);
                if (warm_layer[e]) warm_cnt++;
            }

            double cold_prices[EXPERTS];
            if (eng->use_exchange) {
                double spow[VISITS + 1];
                g.fill_spow(spow);
                for (int e = 0; e < EXPERTS; ++e) {
                    const double reuse = g.compute_VR(visit, layer, e, spow, eng->beta_gate);
                    cold_prices[e] = eng->lam * (1.0 - reuse);
                }
            } else {
                for (int e = 0; e < EXPERTS; ++e) cold_prices[e] = eng->lam;
            }

            if (eng->selector_mode == 1) {
                separable_select(B, q_sc, nat, warm_layer, cold_prices, sel);
            } else {
                double go = 0.0, g1 = 0.0;
                int exs = 0, cadmit = 0;
                fl_heterogeneous_with_cert(B, q_sc, nat, warm_layer, cold_prices, sel, eng->track_cert != 0, go, g1, exs, cadmit);
                if (eng->track_cert) {
                    g.cert_total++;
                    if (go <= 1e-9) g.cert_closed_orig++;
                    if (g1 <= 1e-9) g.cert_closed_1step++;
                    if (warm_cnt >= TOPK) {
                        g.cert_warm_total++;
                        if (go <= 1e-9) g.cert_warm_closed_orig++;
                        if (g1 <= 1e-9) g.cert_warm_closed_1step++;
                    }
                    if (exs) g.cert_excl_slack_pos++;
                    g.cert_gap_sum_orig += go;
                    g.cert_gap_sum_1step += g1;
                    if (go > g.cert_gap_max_orig) g.cert_gap_max_orig = go;
                    if (g1 > g.cert_gap_max_1step) g.cert_gap_max_1step = g1;
                    g.cold_admit_sum += cadmit;
                    if (cadmit > g.cold_admit_max) g.cold_admit_max = cadmit;
                    g.cold_admit_hist[std::min(cadmit, 32)]++;
                }
            }
        }

        int local_actions[2 * MAX_B * TOPK];
        int local_slots[MAX_B * TOPK];
        int cnt = g.commit_and_evict(
            visit, B, sel, eng->beta_gate, eng->eviction_mode,
            (eng->num_groups == 1) ? local_actions : nullptr,
            local_slots
        );
        if (cnt < 0) return cnt;
        if (eng->num_groups == 1 && out_actions) {
            std::memcpy(out_actions, local_actions, 2 * cnt * sizeof(int32_t));
        }
        total_misses += cnt;

        for (int b = 0; b < B; ++b) {
            int out_row = grp_rows[b] * TOPK;
            for (int k = 0; k < TOPK; ++k) {
                int i = b * TOPK + k;
                if (sel[i] != nat[i]) any_changed = 1;
                out_selected[out_row + k] = sel[i];
                out_slots[out_row + k] = local_slots[i];
            }
        }
    }
    *out_changed = any_changed;
    if (!staged.empty()) eng->groups.swap(staged);
    return total_misses;
}

}  // extern "C"
