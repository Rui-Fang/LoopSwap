#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

namespace {

constexpr int LAYERS = 24;
constexpr int EXPERTS = 128;
constexpr int PAGES = LAYERS * EXPERTS;
constexpr int TOPK = 8;
constexpr int VISITS = 48;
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
    LayerPhases() {
        for (int v = 0; v < VISITS; ++v) {
            int l = SCHEDULE[v];
            visits[l][count[l]++] = v;
        }
    }
};

const LayerPhases LP;

inline double sigmoid_d(double x) {
    if (x >= 0.0) {
        double z = std::exp(-x);
        return 1.0 / (1.0 + z);
    }
    double z = std::exp(x);
    return z / (1.0 + z);
}

inline double logit_d(double p) {
    p = std::clamp(p, 1e-6, 1.0 - 1e-6);
    return std::log(p / (1.0 - p));
}

// O(1) zero-safe survival prefix product over [a, b) for 0 <= a <= b <= 2*VISITS
struct SurvProd {
    double pref[2 * VISITS + 1];
    int zcnt[2 * VISITS + 1];
    inline void build_scalar(double s) {
        pref[0] = 1.0;
        zcnt[0] = 0;
        for (int t = 0; t < 2 * VISITS; ++t) {
            if (s <= 0.0) {
                pref[t + 1] = pref[t];
                zcnt[t + 1] = zcnt[t] + 1;
            } else {
                pref[t + 1] = pref[t] * s;
                zcnt[t + 1] = zcnt[t];
            }
        }
    }
    inline void build_phase(const double* s_u) {
        pref[0] = 1.0;
        zcnt[0] = 0;
        for (int t = 0; t < 2 * VISITS; ++t) {
            double su = s_u[t % VISITS];
            if (su <= 0.0) {
                pref[t + 1] = pref[t];
                zcnt[t + 1] = zcnt[t] + 1;
            } else {
                pref[t + 1] = pref[t] * su;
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

struct NextGroup {
    int capacity = 0;
    int logical_batch = 4;
    int step = 0;
    int resident_count = 0;
    std::vector<int> occupant;
    int slot_of[PAGES];
    int last_access[PAGES];
    int32_t lfu_cnt[PAGES]{};

    int n_phase[VISITS]{};
    int a0[VISITS][EXPERTS]{};
    int a1[VISITS][EXPERTS]{};
    int n1[VISITS][EXPERTS]{};
    int8_t prev_x[LAYERS][EXPERTS];
    int8_t layer_seen_tok[LAYERS]{};
    double src_d[LAYERS][EXPERTS]{};
    int8_t src_has_gate[LAYERS]{};
    double g_sum[VISITS][2]{};
    int64_t g_cnt[VISITS][2]{};

    int64_t elig_sum = 0;
    int64_t evict_sum = 0;
    int64_t elig_phase[VISITS]{};
    int64_t evict_phase[VISITS]{};

    int64_t misses = 0;
    int64_t cert_total = 0;
    int64_t cert_closed_orig = 0;
    int64_t cert_closed_1step = 0;
    int64_t cert_closed_eq12 = 0;
    int64_t cert_closed_coord1 = 0;
    int64_t cert_closed_coord2 = 0;
    int64_t cert_warm_total = 0;
    int64_t cert_warm_closed_orig = 0;
    int64_t cert_warm_closed_1step = 0;
    int64_t cert_warm_closed_eq12 = 0;
    int64_t cert_warm_closed_coord1 = 0;
    int64_t cert_warm_closed_coord2 = 0;
    int64_t cert_excl_slack_pos = 0;
    double cert_gap_sum_orig = 0.0;
    double cert_gap_sum_1step = 0.0;
    double cert_gap_sum_coord1 = 0.0;
    double cert_gap_sum_coord2 = 0.0;
    double cert_gap_max_orig = 0.0;
    double cert_gap_max_1step = 0.0;
    double cert_gap_max_coord2 = 0.0;

    int64_t cold_admit_hist[EXPERTS + 1]{};
    int64_t cold_admit_sum = 0;
    int64_t cold_admit_max = 0;
    int64_t preprune_hist[EXPERTS + 1]{};
    int64_t preprune_sum = 0;
    int64_t preprune_max = 0;

    int64_t f0_sum = 0;
    int64_t f0_max = 0;
    int64_t cap_hits = 0;
    int64_t pd_wins = 0;
    double pd_gain_sum = 0.0;
    int64_t core_seq_total = 0;
    int64_t core_inv_cnt_sum = 0;
    int64_t core_warm_or_inv_sum = 0;
    int64_t core_inv_viol = 0;
    int64_t core_def_viol = 0;
    double core_def_actual_sum = 0.0;
    double core_def_bound_sum = 0.0;
    int64_t bypass_cnt_sum = 0;

    int64_t prefetch_issued = 0;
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
        occupant.assign(capacity, -1);
        victim_buf.reserve(EXPERTS);
        cand_buf.reserve(capacity);
        reset();
    }

    void reset() {
        step = 0;
        resident_count = 0;
        std::fill(occupant.begin(), occupant.end(), -1);
        std::fill_n(slot_of, PAGES, -1);
        std::fill_n(last_access, PAGES, -1);
        std::memset(lfu_cnt, 0, sizeof(lfu_cnt));
        std::memset(n_phase, 0, sizeof(n_phase));
        std::memset(a0, 0, sizeof(a0));
        std::memset(a1, 0, sizeof(a1));
        std::memset(n1, 0, sizeof(n1));
        std::memset(prev_x, -1, sizeof(prev_x));
        std::memset(layer_seen_tok, 0, sizeof(layer_seen_tok));
        std::memset(src_d, 0, sizeof(src_d));
        std::memset(src_has_gate, 0, sizeof(src_has_gate));
        std::memset(g_sum, 0, sizeof(g_sum));
        std::memset(g_cnt, 0, sizeof(g_cnt));
        elig_sum = 0;
        evict_sum = 0;
        std::memset(elig_phase, 0, sizeof(elig_phase));
        std::memset(evict_phase, 0, sizeof(evict_phase));
        misses = 0;
        cert_total = 0;
        cert_closed_orig = 0;
        cert_closed_1step = 0;
        cert_closed_eq12 = 0;
        cert_closed_coord1 = 0;
        cert_closed_coord2 = 0;
        cert_warm_total = 0;
        cert_warm_closed_orig = 0;
        cert_warm_closed_1step = 0;
        cert_warm_closed_eq12 = 0;
        cert_warm_closed_coord1 = 0;
        cert_warm_closed_coord2 = 0;
        cert_excl_slack_pos = 0;
        cert_gap_sum_orig = 0.0;
        cert_gap_sum_1step = 0.0;
        cert_gap_sum_coord1 = 0.0;
        cert_gap_sum_coord2 = 0.0;
        cert_gap_max_orig = 0.0;
        cert_gap_max_1step = 0.0;
        cert_gap_max_coord2 = 0.0;
        std::memset(cold_admit_hist, 0, sizeof(cold_admit_hist));
        cold_admit_sum = 0;
        cold_admit_max = 0;
        std::memset(preprune_hist, 0, sizeof(preprune_hist));
        preprune_sum = 0;
        preprune_max = 0;
        f0_sum = 0;
        f0_max = 0;
        cap_hits = 0;
        pd_wins = 0;
        pd_gain_sum = 0.0;
        core_seq_total = 0;
        core_inv_cnt_sum = 0;
        core_warm_or_inv_sum = 0;
        core_inv_viol = 0;
        core_def_viol = 0;
        core_def_actual_sum = 0.0;
        core_def_bound_sum = 0.0;
        bypass_cnt_sum = 0;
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

    inline void build_surv(SurvProd& sp, int surv_mode) const {
        if (surv_mode == 0) {
            sp.build_scalar(survival_s());
        } else {
            double s_glob = survival_s();
            double su[VISITS];
            for (int u = 0; u < VISITS; ++u) {
                if (elig_phase[u] > 0) {
                    su[u] = std::clamp(1.0 - double(evict_phase[u]) / double(elig_phase[u]), 0.0, 1.0);
                } else {
                    su[u] = s_glob;
                }
            }
            sp.build_phase(su);
        }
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

    double compute_VR(int visit, int l, int e, const SurvProd& sp, double beta_gate) const {
        if (!layer_seen_tok[l]) return 0.0;
        const int np = LP.count[l];
        int fut[3];
        int nf = 0;
        for (int idx = 0; idx < np; ++idx) {
            int u = LP.visits[l][idx];
            if (u > visit) fut[nf++] = u;
        }
        if (nf == 0) return 0.0;
        double W = 0.0;
        for (int i = nf - 1; i >= 0; --i) {
            int u = fut[i];
            double h = (i == 0) ? hazard_first_visit(u, l, e, beta_gate) : pi_cond(u, e, 0);
            int x_for_g = (i == 0) ? int(prev_x[l][e]) : 0;
            double gi = g_mean(u, x_for_g);
            double cont = (i + 1 < nf) ? sp.prod(u, fut[i + 1]) * W : 0.0;
            W = h * gi + (1.0 - h) * cont;
        }
        return std::clamp(sp.prod(visit + 1, fut[0]) * W, 0.0, 1.0);
    }

    double compute_VA(int visit, int l, int e, const SurvProd& sp, double beta_gate) const {
        const int np = LP.count[l];
        int u_list[3];
        int k_rem = 0;
        for (int idx = 0; idx < np; ++idx) {
            int u = LP.visits[l][idx];
            if (u > visit) u_list[k_rem++] = u;
        }
        const int u0 = LP.visits[l][0];
        const double s_T = sp.prod(0, VISITS);
        double b_per = 0.0, q0 = 1.0;
        for (int idx = 0; idx < np; ++idx) {
            int u = LP.visits[l][idx];
            double h0 = pi_cond(u, e, 0);
            b_per += sp.prod(u0, u) * q0 * h0;
            q0 *= (1.0 - h0);
        }
        double denom = 1.0 - s_T * q0;
        double tail_next_tok = (denom > 1e-12) ? (b_per / denom) : 0.0;

        if (k_rem == 0) {
            double h1 = pi_cond(u0, e, prev_x[l][e]);
            double rem_b = 0.0, rem_q = 1.0;
            for (int idx = 1; idx < np; ++idx) {
                int u = LP.visits[l][idx];
                double h0 = pi_cond(u, e, 0);
                rem_b += sp.prod(u0, u) * rem_q * h0;
                rem_q *= (1.0 - h0);
            }
            double W_after_first = rem_b + rem_q * s_T * tail_next_tok;
            double W1 = h1 + (1.0 - h1) * W_after_first;
            return std::clamp(sp.prod(visit + 1, VISITS + u0) * W1, 0.0, 1.0);
        }

        double W = tail_next_tok;
        int next_t = VISITS + u0;
        for (int i = k_rem - 1; i >= 0; --i) {
            int u = u_list[i];
            double h = (i == 0) ? hazard_first_visit(u, l, e, beta_gate) : pi_cond(u, e, 0);
            W = h + (1.0 - h) * sp.prod(u, next_t) * W;
            next_t = u;
        }
        return std::clamp(sp.prod(visit + 1, u_list[0]) * W, 0.0, 1.0);
    }

    double compute_VA_scalar_ref(int visit, int l, int e, const double* spow, double beta_gate) const {
        const int np = LP.count[l];
        int u_list[3];
        int k_rem = 0;
        for (int idx = 0; idx < np; ++idx) {
            int u = LP.visits[l][idx];
            if (u > visit) u_list[k_rem++] = u;
        }
        const int u0 = LP.visits[l][0];
        const double s_T = spow[VISITS];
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
            double h1 = pi_cond(u0, e, prev_x[l][e]);
            double rem_b = 0.0, rem_q = 1.0;
            for (int idx = 1; idx < np; ++idx) {
                int u = LP.visits[l][idx];
                double h0 = pi_cond(u, e, 0);
                rem_b += spow[u - u0] * rem_q * h0;
                rem_q *= (1.0 - h0);
            }
            double W_after = rem_b + rem_q * s_T * tail_next_tok;
            double W1 = h1 + (1.0 - h1) * W_after;
            return std::clamp(spow[(VISITS + u0) - visit - 1] * W1, 0.0, 1.0);
        }
        double W = tail_next_tok;
        int next_t = VISITS + u0;
        for (int i = k_rem - 1; i >= 0; --i) {
            int u = u_list[i];
            double h = (i == 0) ? hazard_first_visit(u, l, e, beta_gate) : pi_cond(u, e, 0);
            W = h + (1.0 - h) * spow[next_t - u] * W;
            next_t = u;
        }
        return std::clamp(spow[u_list[0] - visit - 1] * W, 0.0, 1.0);
    }

    void observe_packet(int visit, int B, const int32_t* nat_ids, const double* u_unbiased, const double* g_obs) {
        const int layer = SCHEDULE[visit];
        bool nat_mask[EXPERTS]{};
        for (int i = 0; i < B * TOPK; ++i) {
            int e = nat_ids[i];
            if (e >= 0 && e < EXPERTS) nat_mask[e] = true;
        }
        if (prev_x[layer][0] >= 0) {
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
        layer_seen_tok[layer] = 1;
        if (u_unbiased) {
            double ze[EXPERTS]{};
            double z_sum = 0.0;
            int z_cnt = 0;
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
                if (nat_mask[e]) { z_sum += ze[e]; z_cnt++; }
            }
            double z_mean = (z_cnt > 0) ? (z_sum / double(z_cnt)) : 0.0;
            src_has_gate[layer] = (z_cnt > 0) ? 1 : 0;
            for (int e = 0; e < EXPERTS; ++e) {
                prev_x[layer][e] = nat_mask[e] ? 1 : 0;
                src_d[layer][e] = nat_mask[e] ? (ze[e] - z_mean) : 0.0;
            }
        } else {
            src_has_gate[layer] = 0;
            for (int e = 0; e < EXPERTS; ++e) {
                prev_x[layer][e] = nat_mask[e] ? 1 : 0;
            }
        }
    }

    int commit_and_evict(
        int visit, int B,
        const int32_t* active_ids,
        double beta_gate,
        int eviction_mode,
        int surv_mode,
        int bypass_mode,
        int staging_reserve,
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

        if (bypass_mode == 0 && n_act > capacity) return -2;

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

        const int cap_pers = (bypass_mode != 0) ? std::max(1, capacity - staging_reserve) : capacity;

        int n_elig = 0;
        for (int sl = 0; sl < cap_pers; ++sl) {
            int p = occupant[sl];
            if (p < 0) continue;
            int pl = p / EXPERTS, pe = p % EXPERTS;
            if (pl == layer && act_mask[pe]) continue;
            n_elig++;
        }

        for (int i = 0; i < n_act; ++i) {
            int page = layer * EXPERTS + act_list[i];
            if (eviction_mode == 3) lfu_cnt[page] += 1;
            if (slot_of[page] >= 0) last_access[page] = step;
        }

        int action_cnt = 0;
        int n_evicted = 0;

        if (bypass_mode == 0) {
            if (n_miss > 0) {
                int need_evict = (resident_count + n_miss) - capacity;
                auto& victim_slots = victim_buf;
                victim_slots.clear();
                for (int sl = 0; sl < capacity && (int)victim_slots.size() < n_miss; ++sl) {
                    if (occupant[sl] < 0) victim_slots.push_back(sl);
                }
                if (need_evict > 0) {
                    SurvProd sp;
                    if (eviction_mode == 0) build_surv(sp, surv_mode);
                    auto& cands = cand_buf;
                    cands.clear();
                    for (int sl = 0; sl < capacity; ++sl) {
                        int p = occupant[sl];
                        if (p < 0) continue;
                        int pl = p / EXPERTS, pe = p % EXPERTS;
                        if (pl == layer && act_mask[pe]) continue;
                        double va = 0.0;
                        if (eviction_mode == 0) va = compute_VA(visit, pl, pe, sp, beta_gate);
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
        } else {
            if (n_miss > 0) {
                int free_slots[EXPERTS];
                int n_free = 0;
                for (int sl = 0; sl < cap_pers && n_free < n_miss; ++sl) {
                    if (occupant[sl] < 0) free_slots[n_free++] = sl;
                }
                SurvProd sp;
                build_surv(sp, surv_mode);
                struct ColdCand { double va; int e; };
                ColdCand cold[EXPERTS];
                for (int i = 0; i < n_miss; ++i) {
                    int e = miss_list[i];
                    cold[i] = {compute_VA(visit, layer, e, sp, beta_gate), e};
                }
                std::sort(cold, cold + n_miss, [](const ColdCand& a, const ColdCand& b) {
                    if (a.va != b.va) return a.va > b.va;
                    return a.e < b.e;
                });
                int idx_c = 0;
                while (idx_c < n_miss && idx_c < n_free) {
                    int e = cold[idx_c].e;
                    int sl = free_slots[idx_c];
                    int page = layer * EXPERTS + e;
                    occupant[sl] = page;
                    slot_of[page] = sl;
                    last_access[page] = step;
                    resident_count++;
                    if (out_actions) {
                        out_actions[2 * action_cnt] = e;
                        out_actions[2 * action_cnt + 1] = sl;
                    }
                    action_cnt++;
                    idx_c++;
                }
                int rem_miss = n_miss - idx_c;
                if (rem_miss > 0) {
                    struct IncCand { double va; int last; int page; int slot; };
                    std::vector<IncCand> incs;
                    incs.reserve(resident_count);
                    for (int sl = 0; sl < cap_pers; ++sl) {
                        int p = occupant[sl];
                        if (p < 0) continue;
                        int pl = p / EXPERTS, pe = p % EXPERTS;
                        if (pl == layer && act_mask[pe]) continue;
                        incs.push_back({compute_VA(visit, pl, pe, sp, beta_gate), last_access[p], p, sl});
                    }
                    auto cmp_inc = [](const IncCand& a, const IncCand& b) {
                        if (a.va != b.va) return a.va < b.va;
                        if (a.last != b.last) return a.last < b.last;
                        return a.page < b.page;
                    };
                    int k_chk = std::min(rem_miss, (int)incs.size());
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
                            int e = cold[idx_c].e;
                            int page = layer * EXPERTS + e;
                            occupant[sl] = page;
                            slot_of[page] = sl;
                            last_access[page] = step;
                            n_evicted++;
                            if (out_actions) {
                                out_actions[2 * action_cnt] = e;
                                out_actions[2 * action_cnt + 1] = sl;
                            }
                            action_cnt++;
                            idx_c++;
                        } else {
                            break;
                        }
                    }
                    bypass_cnt_sum += (n_miss - idx_c);
                }
            }
        }

        int evict_for_clock = (bypass_mode != 0) ? std::min(n_elig, n_miss) : n_evicted;
        elig_sum += n_elig;
        evict_sum += evict_for_clock;
        elig_phase[visit] += n_elig;
        evict_phase[visit] += evict_for_clock;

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
    double step_weights[VISITS]{};
    double lam = 0.0;
    double beta_gate = 0.0;
    int use_exchange = 1;
    int norm_z = 0;
    double z_bar = 1.0;
    int track_cert = 0;
    int eviction_mode = 0;
    int selector_mode = 0;
    double mocce_range[LAYERS]{};

    int solver_mode = 0;
    int surv_mode = 0;
    int bypass_mode = 0;
    int cap_limit = 0;
    int staging_reserve = 0;
};

void separable_select(
    int B, const double* q_sc, const int32_t* nat_ids,
    const bool* warm_layer, const double* cold_prices, int32_t* out_ids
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
                    top_sc[pos] = top_sc[pos - 1]; top_id[pos] = top_id[pos - 1]; --pos;
                }
                top_sc[pos] = sc; top_id[pos] = e;
            } else if (sc > top_sc[TOPK - 1] || (sc == top_sc[TOPK - 1] && e < top_id[TOPK - 1])) {
                int pos = TOPK - 1;
                while (pos > 0 && (sc > top_sc[pos - 1] || (sc == top_sc[pos - 1] && e < top_id[pos - 1]))) {
                    top_sc[pos] = top_sc[pos - 1]; top_id[pos] = top_id[pos - 1]; --pos;
                }
                top_sc[pos] = sc; top_id[pos] = e;
            }
        }
        bool same = true;
        for (int k = 0; k < TOPK; ++k) {
            bool found = false;
            for (int j = 0; j < TOPK; ++j) if (top_id[j] == nat_ids[b * TOPK + k]) { found = true; break; }
            if (!found) { same = false; break; }
        }
        for (int k = 0; k < TOPK; ++k) out_ids[b * TOPK + k] = same ? nat_ids[b * TOPK + k] : top_id[k];
    }
}

void mocce_select_cpp(
    int B, const double* r_raw, const double* z_raw,
    const bool* warm_layer, double bonus, int32_t* out_ids
) {
    for (int b = 0; b < B; ++b) {
        int order[EXPERTS];
        float adj[EXPERTS];
        for (int e = 0; e < EXPERTS; ++e) {
            order[e] = e;
            float sc = static_cast<float>(r_raw[b * EXPERTS + e]);
            if (warm_layer[e]) {
                float ze = static_cast<float>(z_raw[b * EXPERTS + e]);
                float s0 = 1.0f / (1.0f + std::exp(-ze));
                float s1 = 1.0f / (1.0f + std::exp(-(ze + static_cast<float>(bonus))));
                adj[e] = sc - s0 + s1;
            } else {
                adj[e] = sc;
            }
        }
        std::partial_sort(order, order + TOPK, order + EXPERTS, [&](int a, int c) {
            return adj[a] == adj[c] ? a < c : adj[a] > adj[c];
        });
        for (int k = 0; k < TOPK; ++k) out_ids[b * TOPK + k] = order[k];
    }
}

double eval_pool_primal(
    int B, const double* q_sc, const bool* warm_layer, const double* cold_prices,
    const bool* avail, int top_id[MAX_B][TOPK], double top_sc[MAX_B][TOPK],
    int& cold_used_cnt
) {
    int pool_ids[EXPERTS];
    int pool_n = 0;
    for (int e = 0; e < EXPERTS; ++e) if (avail[e]) pool_ids[pool_n++] = e;

    bool used[EXPERTS]{};
    double primal = 0.0;
    for (int b = 0; b < B; ++b) {
        int cnt = 0;
        const double* qb = q_sc + b * EXPERTS;
        for (int idx = 0; idx < pool_n; ++idx) {
            int e = pool_ids[idx];
            double sc = qb[e];
            if (cnt < TOPK) {
                int pos = cnt++;
                while (pos > 0 && (sc > top_sc[b][pos - 1] || (sc == top_sc[b][pos - 1] && e < top_id[b][pos - 1]))) {
                    top_sc[b][pos] = top_sc[b][pos - 1]; top_id[b][pos] = top_id[b][pos - 1]; --pos;
                }
                top_sc[b][pos] = sc; top_id[b][pos] = e;
            } else if (sc > top_sc[b][TOPK - 1] || (sc == top_sc[b][TOPK - 1] && e < top_id[b][TOPK - 1])) {
                int pos = TOPK - 1;
                while (pos > 0 && (sc > top_sc[b][pos - 1] || (sc == top_sc[b][pos - 1] && e < top_id[b][pos - 1]))) {
                    top_sc[b][pos] = top_sc[b][pos - 1]; top_id[b][pos] = top_id[b][pos - 1]; --pos;
                }
                top_sc[b][pos] = sc; top_id[b][pos] = e;
            }
        }
        for (int k = 0; k < TOPK; ++k) {
            primal += top_sc[b][k];
            used[top_id[b][k]] = true;
        }
    }
    cold_used_cnt = 0;
    for (int e = 0; e < EXPERTS; ++e) {
        if (used[e] && !warm_layer[e]) {
            primal -= cold_prices[e];
            cold_used_cnt++;
        }
    }
    return primal;
}

double eval_dual_with_cap(
    int B, const double* q_sc, const bool* warm_layer, const double* cold_prices,
    const double* t_vec, int bar_m, double& out_mu
) {
    double val = 0.0;
    for (int b = 0; b < B; ++b) val += double(TOPK) * t_vec[b];
    double cold_s[EXPERTS];
    int n_cold = 0;
    for (int e = 0; e < EXPERTS; ++e) {
        double xi = 0.0;
        for (int b = 0; b < B; ++b) {
            double d = q_sc[b * EXPERTS + e] - t_vec[b];
            if (d > 0.0) xi += d;
        }
        if (warm_layer[e]) {
            val += xi;
        } else {
            double s = std::max(0.0, xi - cold_prices[e]);
            cold_s[n_cold++] = s;
        }
    }
    out_mu = 0.0;
    if (bar_m >= 0 && bar_m < n_cold) {
        std::nth_element(cold_s, cold_s + bar_m, cold_s + n_cold, std::greater<double>());
        out_mu = cold_s[bar_m];
        val += double(bar_m) * out_mu;
        for (int i = 0; i < bar_m; ++i) {
            if (cold_s[i] > out_mu) val += (cold_s[i] - out_mu);
        }
    } else {
        for (int i = 0; i < n_cold; ++i) val += cold_s[i];
    }
    return val;
}

void coord_min_sweep(
    int B, const double* q_sc, const bool* warm_layer, const double* cold_prices,
    double* t_cur, double* xi_cur
) {
    double qtilde[EXPERTS];
    for (int b = 0; b < B; ++b) {
        const double* qb = q_sc + b * EXPERTS;
        const double tb_old = t_cur[b];
        for (int e = 0; e < EXPERTS; ++e) {
            double contrib_b = std::max(0.0, qb[e] - tb_old);
            double h_minus = std::max(0.0, xi_cur[e] - contrib_b);
            if (warm_layer[e]) {
                qtilde[e] = qb[e];
            } else {
                qtilde[e] = qb[e] - std::max(0.0, cold_prices[e] - h_minus);
            }
        }
        std::nth_element(qtilde, qtilde + (TOPK - 1), qtilde + EXPERTS, std::greater<double>());
        double tb_new = qtilde[TOPK - 1];
        t_cur[b] = tb_new;
        for (int e = 0; e < EXPERTS; ++e) {
            double old_c = std::max(0.0, qb[e] - tb_old);
            double new_c = std::max(0.0, qb[e] - tb_new);
            xi_cur[e] = std::max(0.0, xi_cur[e] - old_c + new_c);
        }
    }
}

struct SolverStats {
    double gap_orig = 0.0;
    double gap_eq12 = 0.0;
    double gap_1step = 0.0;
    double gap_coord1 = 0.0;
    double gap_coord2 = 0.0;
    int excl_slack_pos = 0;
    int cold_admit_cnt = 0;
    int preprune_cnt = 0;
    int f0_cnt = 0;
    int cap_hit = 0;
    int pd_won = 0;
    double pd_gain = 0.0;
};

void solve_batch_union(
    int B,
    const double* q_sc,
    const int32_t* nat_ids,
    const bool* warm_layer,
    const double* cold_prices,
    int solver_mode,
    int cap_limit,
    int32_t* out_ids,
    bool compute_cert,
    SolverStats& st
) {
    st = SolverStats{};
    bool avail[EXPERTS];
    int warm_ids[EXPERTS];
    int avail_cnt = 0;
    int warm_cnt = 0;
    for (int e = 0; e < EXPERTS; ++e) {
        avail[e] = warm_layer[e];
        if (avail[e]) {
            warm_ids[warm_cnt++] = e;
            avail_cnt++;
        }
    }
    const int eff_cap = (solver_mode >= 1 && cap_limit >= TOPK && cap_limit < EXPERTS) ? cap_limit : EXPERTS;

    while (avail_cnt < TOPK) {
        int best_e = -1;
        double best_s = -1e300;
        for (int e = 0; e < EXPERTS; ++e) {
            if (avail[e]) continue;
            double s = -cold_prices[e];
            for (int b = 0; b < B; ++b) s += q_sc[b * EXPERTS + e];
            if (s > best_s) { best_s = s; best_e = e; }
        }
        avail[best_e] = true;
        warm_ids[avail_cnt] = best_e;
        avail_cnt++;
        st.preprune_cnt++;
    }

    int top_id[MAX_B][TOPK];
    double top_sc[MAX_B][TOPK];

    if (B == 1 && solver_mode == 1 && !compute_cert && eff_cap >= warm_cnt + TOPK && warm_cnt >= TOPK) {
        // Exact B=1 single-pass top-k (Theorem 3(1)); uses identical IEEE-754 subtraction order (q - thr) - price.
        int w_id[TOPK];
        double w_sc[TOPK];
        int w_n = 0;
        for (int idx = 0; idx < warm_cnt; ++idx) {
            int e = warm_ids[idx];
            double sc = q_sc[e];
            if (w_n < TOPK) {
                int pos = w_n++;
                while (pos > 0 && (sc > w_sc[pos - 1] || (sc == w_sc[pos - 1] && e < w_id[pos - 1]))) {
                    w_sc[pos] = w_sc[pos - 1]; w_id[pos] = w_id[pos - 1]; --pos;
                }
                w_sc[pos] = sc; w_id[pos] = e;
            } else if (sc > w_sc[TOPK - 1] || (sc == w_sc[TOPK - 1] && e < w_id[TOPK - 1])) {
                int pos = TOPK - 1;
                while (pos > 0 && (sc > w_sc[pos - 1] || (sc == w_sc[pos - 1] && e < w_id[pos - 1]))) {
                    w_sc[pos] = w_sc[pos - 1]; w_id[pos] = w_id[pos - 1]; --pos;
                }
                w_sc[pos] = sc; w_id[pos] = e;
            }
        }
        struct ColdCand { double net0; double raw; double price; int e; };
        ColdCand cf0[EXPERTS];
        int cf0_n = 0;
        const double thr0 = w_sc[TOPK - 1];
        for (int e = 0; e < EXPERTS; ++e) {
            if (avail[e]) continue;
            double diff = q_sc[e] - thr0;
            double gain = (diff > 0.0) ? diff : 0.0;
            double net = gain - cold_prices[e];
            if (net > 1e-12) {
                cf0[cf0_n++] = {net, q_sc[e], cold_prices[e], e};
            }
        }
        st.f0_cnt = cf0_n;
        for (int k = 0; k < TOPK; ++k) { top_id[0][k] = w_id[k]; top_sc[0][k] = w_sc[k]; }
        if (cf0_n > 0) {
            // Descending by net0 (= (q - thr0) - price), tie-break by smaller e; exact greedy order at B=1.
            std::sort(cf0, cf0 + cf0_n, [](const ColdCand& a, const ColdCand& b) {
                if (a.net0 != b.net0) return a.net0 > b.net0;
                return a.e < b.e;
            });
            for (int i = 0; i < cf0_n; ++i) {
                double diff = cf0[i].raw - top_sc[0][TOPK - 1];
                double gain = (diff > 0.0) ? diff : 0.0;
                double net = gain - cf0[i].price;
                if (net <= 1e-12) break;
                int e = cf0[i].e;
                double sc = cf0[i].raw;
                st.preprune_cnt++;
                int pos = TOPK - 1;
                while (pos > 0 && (sc > top_sc[0][pos - 1] || (sc == top_sc[0][pos - 1] && e < top_id[0][pos - 1]))) {
                    top_sc[0][pos] = top_sc[0][pos - 1]; top_id[0][pos] = top_id[0][pos - 1]; --pos;
                }
                top_sc[0][pos] = sc; top_id[0][pos] = e;
            }
        }
        bool same = true;
        for (int k = 0; k < TOPK; ++k) {
            int ne = nat_ids[k];
            bool found = false;
            for (int j = 0; j < TOPK; ++j) if (top_id[0][j] == ne) { found = true; break; }
            if (!found) { same = false; break; }
        }
        for (int k = 0; k < TOPK; ++k) out_ids[k] = same ? nat_ids[k] : top_id[0][k];
        return;
    }
    if (solver_mode == 0) {
        for (int b = 0; b < B; ++b) {
            int cnt = 0;
            for (int e = 0; e < EXPERTS; ++e) {
                if (!avail[e]) continue;
                double sc = q_sc[b * EXPERTS + e];
                if (cnt < TOPK) {
                    int pos = cnt++;
                    while (pos > 0 && (sc > top_sc[b][pos - 1] || (sc == top_sc[b][pos - 1] && e < top_id[b][pos - 1]))) {
                        top_sc[b][pos] = top_sc[b][pos - 1]; top_id[b][pos] = top_id[b][pos - 1]; --pos;
                    }
                    top_sc[b][pos] = sc; top_id[b][pos] = e;
                } else if (sc > top_sc[b][TOPK - 1] || (sc == top_sc[b][TOPK - 1] && e < top_id[b][TOPK - 1])) {
                    int pos = TOPK - 1;
                    while (pos > 0 && (sc > top_sc[b][pos - 1] || (sc == top_sc[b][pos - 1] && e < top_id[b][pos - 1]))) {
                        top_sc[b][pos] = top_sc[b][pos - 1]; top_id[b][pos] = top_id[b][pos - 1]; --pos;
                    }
                    top_sc[b][pos] = sc; top_id[b][pos] = e;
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
                if (net > best_net) { best_net = net; best_e = e; }
            }
            if (best_e < 0) break;
            avail[best_e] = true;
            avail_cnt++;
            st.preprune_cnt++;
            for (int b = 0; b < B; ++b) {
                double sc = q_sc[b * EXPERTS + best_e];
                if (sc > top_sc[b][TOPK - 1] || (sc == top_sc[b][TOPK - 1] && best_e < top_id[b][TOPK - 1])) {
                    int pos = TOPK - 1;
                    while (pos > 0 && (sc > top_sc[b][pos - 1] || (sc == top_sc[b][pos - 1] && best_e < top_id[b][pos - 1]))) {
                        top_sc[b][pos] = top_sc[b][pos - 1]; top_id[b][pos] = top_id[b][pos - 1]; --pos;
                    }
                    top_sc[b][pos] = sc; top_id[b][pos] = best_e;
                }
            }
        }
    } else {
        for (int b = 0; b < B; ++b) {
            const double* qb = q_sc + b * EXPERTS;
            int cnt = 0;
            for (int idx = 0; idx < avail_cnt; ++idx) {
                int e = warm_ids[idx];
                double sc = qb[e];
                if (cnt < TOPK) {
                    int pos = cnt++;
                    while (pos > 0 && (sc > top_sc[b][pos - 1] || (sc == top_sc[b][pos - 1] && e < top_id[b][pos - 1]))) {
                        top_sc[b][pos] = top_sc[b][pos - 1]; top_id[b][pos] = top_id[b][pos - 1]; --pos;
                    }
                    top_sc[b][pos] = sc; top_id[b][pos] = e;
                } else if (sc > top_sc[b][TOPK - 1] || (sc == top_sc[b][TOPK - 1] && e < top_id[b][TOPK - 1])) {
                    int pos = TOPK - 1;
                    while (pos > 0 && (sc > top_sc[b][pos - 1] || (sc == top_sc[b][pos - 1] && e < top_id[b][pos - 1]))) {
                        top_sc[b][pos] = top_sc[b][pos - 1]; top_id[b][pos] = top_id[b][pos - 1]; --pos;
                    }
                    top_sc[b][pos] = sc; top_id[b][pos] = e;
                }
            }
        }

        struct LazyCand { int e; double ub; };
        LazyCand f0[EXPERTS];
        int f0_n = 0;
        int best_idx = -1;
        double best_net = 1e-12;
        if (avail_cnt < eff_cap) {
            for (int e = 0; e < EXPERTS; ++e) {
                if (avail[e]) continue;
                double gain = 0.0;
                for (int b = 0; b < B; ++b) {
                    double diff = q_sc[b * EXPERTS + e] - top_sc[b][TOPK - 1];
                    if (diff > 0.0) gain += diff;
                }
                double net = gain - cold_prices[e];
                if (net > 1e-12) {
                    if (net > best_net) { best_net = net; best_idx = f0_n; }
                    f0[f0_n++] = {e, net};
                }
            }
        } else {
            st.cap_hit = 1;
        }
        st.f0_cnt = f0_n;

        auto admit_one = [&](int best_e) {
            avail[best_e] = true;
            avail_cnt++;
            st.preprune_cnt++;
            for (int b = 0; b < B; ++b) {
                double sc = q_sc[b * EXPERTS + best_e];
                if (sc > top_sc[b][TOPK - 1] || (sc == top_sc[b][TOPK - 1] && best_e < top_id[b][TOPK - 1])) {
                    int pos = TOPK - 1;
                    while (pos > 0 && (sc > top_sc[b][pos - 1] || (sc == top_sc[b][pos - 1] && best_e < top_id[b][pos - 1]))) {
                        top_sc[b][pos] = top_sc[b][pos - 1]; top_id[b][pos] = top_id[b][pos - 1]; --pos;
                    }
                    top_sc[b][pos] = sc; top_id[b][pos] = best_e;
                }
            }
        };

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
                if (avail_cnt >= eff_cap) { st.cap_hit = 1; break; }
                int b_idx = -1;
                int b_e = EXPERTS;
                double b_net = 1e-12;
                int write_n = 0;
                for (int i = 0; i < f0_n; ++i) {
                    int e = f0[i].e;
                    double ub = f0[i].ub;
                    if (ub < b_net || (ub == b_net && e > b_e)) {
                        f0[write_n++] = f0[i];
                        continue;
                    }
                    double gain = 0.0;
                    for (int b = 0; b < B; ++b) {
                        double diff = q_sc[b * EXPERTS + e] - top_sc[b][TOPK - 1];
                        if (diff > 0.0) gain += diff;
                    }
                    double net = gain - cold_prices[e];
                    if (net > 1e-12) {
                        f0[write_n] = {e, net};
                        if (net > b_net || (b_idx >= 0 && net == b_net && e < b_e)) {
                            b_net = net; b_e = e; b_idx = write_n;
                        }
                        write_n++;
                    }
                }
                f0_n = write_n;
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

    double primal = 0.0;
    if (solver_mode == 2 || compute_cert) {
        bool used[EXPERTS]{};
        for (int b = 0; b < B; ++b) {
            for (int k = 0; k < TOPK; ++k) {
                primal += top_sc[b][k];
                used[top_id[b][k]] = true;
            }
        }
        st.cold_admit_cnt = 0;
        for (int e = 0; e < EXPERTS; ++e) {
            if (used[e] && !warm_layer[e]) {
                primal -= cold_prices[e];
                st.cold_admit_cnt++;
            }
        }
    }

    const int bar_m = (eff_cap < EXPERTS) ? std::max(0, eff_cap - warm_cnt) : -1;

    if (solver_mode == 2 && B >= 2) {
        double t_pd[MAX_B];
        double xi_pd[EXPERTS]{};
        for (int b = 0; b < B; ++b) t_pd[b] = top_sc[b][TOPK - 1];
        for (int e = 0; e < EXPERTS; ++e) {
            double xi = 0.0;
            for (int b = 0; b < B; ++b) {
                double d = q_sc[b * EXPERTS + e] - t_pd[b];
                if (d > 0.0) xi += d;
            }
            xi_pd[e] = xi;
        }
        coord_min_sweep(B, q_sc, warm_layer, cold_prices, t_pd, xi_pd);
        coord_min_sweep(B, q_sc, warm_layer, cold_prices, t_pd, xi_pd);

        double mu_star = 0.0;
        if (bar_m >= 0) {
            eval_dual_with_cap(B, q_sc, warm_layer, cold_prices, t_pd, bar_m, mu_star);
        }

        struct PdCand { double surp; int e; };
        PdCand pdc[EXPERTS];
        int pdc_n = 0;
        for (int e = 0; e < EXPERTS; ++e) {
            if (warm_layer[e]) continue;
            double s = xi_pd[e] - cold_prices[e] - mu_star;
            if (s >= -1e-12) pdc[pdc_n++] = {s, e};
        }
        if (bar_m >= 0 && pdc_n > bar_m) {
            std::sort(pdc, pdc + pdc_n, [](const PdCand& a, const PdCand& b) {
                if (a.surp != b.surp) return a.surp > b.surp;
                return a.e < b.e;
            });
            pdc_n = bar_m;
        }
        if (warm_cnt + pdc_n >= TOPK) {
            bool avail_pd[EXPERTS];
            for (int e = 0; e < EXPERTS; ++e) avail_pd[e] = warm_layer[e];
            for (int i = 0; i < pdc_n; ++i) avail_pd[pdc[i].e] = true;
            int pd_top_id[MAX_B][TOPK];
            double pd_top_sc[MAX_B][TOPK];
            int pd_cold_used = 0;
            double pd_primal = eval_pool_primal(B, q_sc, warm_layer, cold_prices, avail_pd, pd_top_id, pd_top_sc, pd_cold_used);
            if (pd_primal > primal + 1e-12) {
                st.pd_won = 1;
                st.pd_gain = pd_primal - primal;
                primal = pd_primal;
                st.cold_admit_cnt = pd_cold_used;
                std::memcpy(top_id, pd_top_id, sizeof(top_id));
                std::memcpy(top_sc, pd_top_sc, sizeof(top_sc));
                std::memcpy(avail, avail_pd, sizeof(avail));
            }
        }
    }

    if (compute_cert) {
        double t_orig[MAX_B], t_next[MAX_B];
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
        if (st.cap_hit == 0) {
            for (int e = 0; e < EXPERTS; ++e) {
                if (avail[e]) continue;
                double a_e = 0.0;
                for (int b = 0; b < B; ++b) {
                    double d = q_sc[b * EXPERTS + e] - t_orig[b];
                    if (d > 0.0) a_e += d;
                }
                if (a_e - cold_prices[e] > 1e-9) st.excl_slack_pos = 1;
            }
        }

        double mu_tmp = 0.0;
        st.gap_orig = std::max(0.0, eval_dual_with_cap(B, q_sc, warm_layer, cold_prices, t_orig, bar_m, mu_tmp) - primal);

        {
            double t_eq[MAX_B];
            for (int b = 0; b < B; ++b) t_eq[b] = t_orig[b];
            for (int b = 0; b < B; ++b) {
                double k1 = -1e300;
                for (int e = 0; e < EXPERTS; ++e) {
                    if (!avail[e]) continue;
                    bool in_top = false;
                    for (int k = 0; k < TOPK; ++k) if (top_id[b][k] == e) { in_top = true; break; }
                    if (!in_top && q_sc[b * EXPERTS + e] > k1) k1 = q_sc[b * EXPERTS + e];
                }
                double lb = k1;
                for (int e = 0; e < EXPERTS; ++e) {
                    if (avail[e] || warm_layer[e]) continue;
                    double other = 0.0;
                    for (int i = 0; i < B; ++i) if (i != b) {
                        double d = q_sc[i * EXPERTS + e] - t_eq[i];
                        if (d > 0.0) other += d;
                    }
                    double v = q_sc[b * EXPERTS + e] - cold_prices[e] + other;
                    if (v > lb) lb = v;
                }
                if (lb > -1e200) {
                    t_eq[b] = std::min(t_eq[b], lb);
                } else {
                    double mn = 1e300;
                    for (int e = 0; e < EXPERTS; ++e) {
                        if (!avail[e]) continue;
                        double v = q_sc[b * EXPERTS + e] - (warm_layer[e] ? 0.0 : cold_prices[e]);
                        if (v < mn) mn = v;
                    }
                    t_eq[b] = mn;
                }
            }
            st.gap_eq12 = std::max(0.0, eval_dual_with_cap(B, q_sc, warm_layer, cold_prices, t_eq, bar_m, mu_tmp) - primal);
        }

        {
            double t_cur[MAX_B];
            for (int b = 0; b < B; ++b) t_cur[b] = t_orig[b];
            double best_dual = eval_dual_with_cap(B, q_sc, warm_layer, cold_prices, t_cur, bar_m, mu_tmp);
            for (int b = 0; b < B; ++b) {
                double cands[4] = {t_orig[b], t_next[b], 0.5 * (t_orig[b] + t_next[b]), t_orig[b]};
                int rk_e = top_id[b][TOPK - 1];
                if (!warm_layer[rk_e]) {
                    double other_a = 0.0;
                    for (int b2 = 0; b2 < B; ++b2) if (b2 != b) {
                        double d = q_sc[b2 * EXPERTS + rk_e] - t_cur[b2];
                        if (d > 0.0) other_a += d;
                    }
                    double kink = q_sc[b * EXPERTS + rk_e] - std::max(0.0, cold_prices[rk_e] - other_a);
                    cands[3] = std::clamp(kink, t_next[b], t_orig[b]);
                }
                double best_tb = t_cur[b];
                for (double cand_t : cands) {
                    t_cur[b] = cand_t;
                    double dv = eval_dual_with_cap(B, q_sc, warm_layer, cold_prices, t_cur, bar_m, mu_tmp);
                    if (dv < best_dual) { best_dual = dv; best_tb = cand_t; }
                }
                t_cur[b] = best_tb;
            }
            st.gap_1step = std::max(0.0, best_dual - primal);
        }

        {
            double t_c[MAX_B];
            double xi_c[EXPERTS]{};
            for (int b = 0; b < B; ++b) t_c[b] = t_orig[b];
            for (int e = 0; e < EXPERTS; ++e) {
                double xi = 0.0;
                for (int b = 0; b < B; ++b) {
                    double d = q_sc[b * EXPERTS + e] - t_c[b];
                    if (d > 0.0) xi += d;
                }
                xi_c[e] = xi;
            }
            coord_min_sweep(B, q_sc, warm_layer, cold_prices, t_c, xi_c);
            st.gap_coord1 = std::max(0.0, eval_dual_with_cap(B, q_sc, warm_layer, cold_prices, t_c, bar_m, mu_tmp) - primal);
            coord_min_sweep(B, q_sc, warm_layer, cold_prices, t_c, xi_c);
            st.gap_coord2 = std::max(0.0, eval_dual_with_cap(B, q_sc, warm_layer, cold_prices, t_c, bar_m, mu_tmp) - primal);
        }
    }

    for (int b = 0; b < B; ++b) {
        bool same = true;
        for (int k = 0; k < TOPK; ++k) {
            int ne = nat_ids[b * TOPK + k];
            bool found = false;
            for (int j = 0; j < TOPK; ++j) if (top_id[b][j] == ne) { found = true; break; }
            if (!found) { same = false; break; }
        }
        for (int k = 0; k < TOPK; ++k) out_ids[b * TOPK + k] = same ? nat_ids[b * TOPK + k] : top_id[b][k];
    }
}

}  // namespace

extern "C" {

void* batch_union_new(
    int num_groups, int capacity, int logical_batch,
    const double* step_weights, double lam, double beta_gate,
    int use_exchange, int norm_z, double z_bar, int track_cert
) {
    auto* eng = new NextEngine();
    eng->num_groups = num_groups;
    eng->groups.resize(num_groups);
    for (int g = 0; g < num_groups; ++g) eng->groups[g].init(capacity, logical_batch);
    for (int v = 0; v < VISITS; ++v) eng->step_weights[v] = step_weights[v];
    eng->lam = lam;
    eng->beta_gate = beta_gate;
    eng->use_exchange = use_exchange;
    eng->norm_z = norm_z;
    eng->z_bar = z_bar;
    eng->track_cert = track_cert;
    eng->eviction_mode = 0;
    eng->selector_mode = 0;
    for (int l = 0; l < LAYERS; ++l) eng->mocce_range[l] = 1.0;
    return eng;
}

void batch_union_set_modes(void* ptr, int eviction_mode, int selector_mode) {
    auto* eng = static_cast<NextEngine*>(ptr);
    eng->eviction_mode = eviction_mode;
    eng->selector_mode = selector_mode;
}

void batch_union_set_solver_modes(void* ptr, int solver_mode, int surv_mode, int bypass_mode, int cap_limit, int staging_reserve) {
    auto* eng = static_cast<NextEngine*>(ptr);
    eng->solver_mode = solver_mode;
    eng->surv_mode = surv_mode;
    eng->bypass_mode = bypass_mode;
    eng->cap_limit = cap_limit;
    eng->staging_reserve = staging_reserve;
}

void batch_union_set_mocce_ranges(void* ptr, const double* ranges24) {
    auto* eng = static_cast<NextEngine*>(ptr);
    for (int l = 0; l < LAYERS; ++l) eng->mocce_range[l] = ranges24[l];
}

void batch_union_delete(void* ptr) { delete static_cast<NextEngine*>(ptr); }

void batch_union_reset_all(void* ptr) {
    auto* eng = static_cast<NextEngine*>(ptr);
    for (auto& g : eng->groups) g.reset();
}

void batch_union_reset_group(void* ptr, int group) {
    auto* eng = static_cast<NextEngine*>(ptr);
    eng->groups[group].reset();
}

void batch_union_group_slots(void* ptr, int group, int32_t* out_slots) {
    const auto& g = static_cast<NextEngine*>(ptr)->groups[group];
    std::memcpy(out_slots, g.slot_of, PAGES * sizeof(int32_t));
}

int batch_union_prefetch_stage(void* ptr, int group, int visit, int next_visit, double theta, int pmax, int* out_actions) {
    auto* eng = static_cast<NextEngine*>(ptr);
    if (visit < 0 || visit >= VISITS || next_visit < 0 || next_visit >= VISITS ||
        pmax < 0 || pmax > 8 || theta < 0.0 || theta > 1.0) return -1;
    if (pmax == 0 || eng->lam > 0.0 || eng->eviction_mode != 0) return 0;
    auto& g = eng->groups[group];
    const int next_layer = SCHEDULE[next_visit];
    const int base = next_layer * EXPERTS;

    int cand_e[EXPERTS];
    int n_cand = 0;
    for (int e = 0; e < EXPERTS; ++e) {
        if (g.slot_of[base + e] >= 0) continue;
        if (g.pi_cond(next_visit, e, g.prev_x[next_layer][e]) > theta) {
            cand_e[n_cand++] = e;
        }
    }
    if (n_cand == 0) return 0;

    SurvProd sp;
    g.build_surv(sp, eng->surv_mode);
    double incoming[EXPERTS];
    for (int i = 0; i < n_cand; ++i) {
        int e = cand_e[i];
        incoming[e] = g.compute_VA(visit, next_layer, e, sp, eng->beta_gate);
    }
    double values[PAGES];
    bool values_built = false;
    int count = 0;
    for (; count < pmax; ++count) {
        int best = -1;
        for (int i = 0; i < n_cand; ++i) {
            int e = cand_e[i];
            if (g.slot_of[base + e] >= 0) continue;
            if (best < 0 || incoming[e] > incoming[best]) best = e;
        }
        if (best < 0) break;
        int vic_slot = -1, vic_page = -1, vic_last = 0x7fffffff;
        double vic_val = 1e300;
        if (g.resident_count < g.capacity) {
            for (int sl = 0; sl < g.capacity; ++sl) {
                if (g.occupant[sl] < 0) { vic_slot = sl; vic_val = -1e300; break; }
            }
        } else {
            if (!values_built) {
                for (int sl = 0; sl < g.capacity; ++sl) {
                    int p = g.occupant[sl];
                    if (p < 0 || g.last_access[p] >= g.step - 1) continue;
                    values[p] = g.compute_VA(visit, p / EXPERTS, p % EXPERTS, sp, eng->beta_gate);
                }
                values_built = true;
            }
            for (int sl = 0; sl < g.capacity; ++sl) {
                int p = g.occupant[sl];
                if (p < 0 || g.last_access[p] >= g.step - 1) continue;
                double v = values[p];
                int la = g.last_access[p];
                if (vic_slot < 0 || v < vic_val || (v == vic_val && (la < vic_last || (la == vic_last && p < vic_page)))) {
                    vic_slot = sl; vic_page = p; vic_val = v; vic_last = la;
                }
            }
        }
        if (vic_slot < 0 || incoming[best] <= vic_val) break;
        if (vic_page >= 0) { g.slot_of[vic_page] = -1; g.occupant[vic_slot] = -1; g.resident_count--; }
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
    if (B * TOPK > g.capacity && !eng->bypass_mode) {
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
    return g.commit_and_evict(visit, B, nat_ids, eng->beta_gate, eng->eviction_mode, eng->surv_mode, eng->bypass_mode, eng->staging_reserve, out_actions, out_slots);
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

    const bool need_logits = (logits_off > 0) && (eng->solver_mode == 0 || eng->beta_gate != 0.0 || eng->norm_z != 0 || eng->selector_mode == 2);
    const bool need_gobs = (eng->lam > 0.0) && (eng->solver_mode == 0 || eng->use_exchange != 0);

    for (int g_idx = 0; g_idx < eng->num_groups; ++g_idx) {
        const int mem_stride = std::max(4, eng->groups[g_idx].logical_batch);
        const int32_t* grp_rows = members + g_idx * mem_stride;
        int B = 0;
        while (B < mem_stride && B < MAX_B && grp_rows[B] >= 0) ++B;
        if (B == 0) continue;

        auto& g = groups[g_idx];
        if (visit == 0) std::memset(g.layer_seen_tok, 0, sizeof(g.layer_seen_tok));

        int32_t nat[MAX_B * TOPK];
        double r_raw[MAX_B * EXPERTS];
        double q_sc[MAX_B * EXPERTS];
        double z_raw[MAX_B * EXPERTS];
        double u_unb[MAX_B * EXPERTS];
        const double* u_ptr = nullptr;

        for (int b = 0; b < B; ++b) {
            const float* row_p = packet + grp_rows[b] * stride;
            std::memcpy(nat + b * TOPK, row_p, TOPK * sizeof(int32_t));
            double scale_b = w_j;
            if (need_logits) {
                for (int e = 0; e < EXPERTS; ++e) {
                    double z = double(row_p[logits_off + e]);
                    z_raw[b * EXPERTS + e] = z;
                    u_unb[b * EXPERTS + e] = sigmoid_d(z);
                }
                u_ptr = u_unb;
                if (eng->norm_z) {
                    double zb = 1e-6;
                    for (int k = 0; k < TOPK; ++k) zb += u_unb[b * EXPERTS + nat[b * TOPK + k]];
                    scale_b *= (eng->z_bar / zb);
                }
            }
            for (int e = 0; e < EXPERTS; ++e) {
                double rv = double(row_p[TOPK + e]);
                r_raw[b * EXPERTS + e] = rv;
                q_sc[b * EXPERTS + e] = rv * scale_b;
            }
        }

        double g_obs[EXPERTS]{};
        const double* g_ptr = nullptr;
        if (need_gobs) {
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
        if (eng->lam <= 0.0) {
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
                SurvProd sp;
                g.build_surv(sp, eng->surv_mode);
                double mu_vic = 0.0;
                if (g.resident_count >= g.capacity) {
                    double best_va = 1e300;
                    int best_last = 0x7fffffff;
                    int best_page = -1;
                    for (int sl = 0; sl < g.capacity; ++sl) {
                        int p = g.occupant[sl];
                        if (p < 0) { best_page = -1; break; }
                        int pl = p / EXPERTS, pe = p % EXPERTS;
                        if (pl == layer && warm_layer[pe]) continue;
                        double va = (eng->eviction_mode == 0) ? g.compute_VA(visit, pl, pe, sp, eng->beta_gate) : 0.0;
                        int la = g.last_access[p];
                        if (best_page < 0 || va < best_va || (va == best_va && (la < best_last || (la == best_last && p < best_page)))) {
                            best_va = va; best_last = la; best_page = p;
                        }
                    }
                    if (best_page >= 0) {
                        mu_vic = g.compute_VR(visit, best_page / EXPERTS, best_page % EXPERTS, sp, eng->beta_gate);
                    }
                }
                for (int e = 0; e < EXPERTS; ++e) {
                    double vre = g.compute_VR(visit, layer, e, sp, eng->beta_gate);
                    double net_credit = std::max(0.0, vre - mu_vic);
                    cold_prices[e] = eng->lam * std::max(0.0, 1.0 - net_credit);
                }
            } else {
                for (int e = 0; e < EXPERTS; ++e) cold_prices[e] = eng->lam;
            }

            if (eng->selector_mode == 1) {
                separable_select(B, q_sc, nat, warm_layer, cold_prices, sel);
            } else if (eng->selector_mode == 2) {
                double bonus = eng->lam * eng->mocce_range[layer];
                mocce_select_cpp(B, r_raw, z_raw, warm_layer, bonus, sel);
            } else {
                const int eff_cap = (eng->cap_limit < 0) ? g.capacity : eng->cap_limit;
                SolverStats st;
                solve_batch_union(B, q_sc, nat, warm_layer, cold_prices, eng->solver_mode, eff_cap, sel, eng->track_cert != 0, st);
                g.f0_sum += st.f0_cnt;
                if (st.f0_cnt > g.f0_max) g.f0_max = st.f0_cnt;
                g.cap_hits += st.cap_hit;
                if (st.pd_won) { g.pd_wins++; g.pd_gain_sum += st.pd_gain; }
                if (eng->track_cert) {
                    g.cert_total++;
                    if (st.gap_orig <= 1e-9) g.cert_closed_orig++;
                    if (st.gap_eq12 <= 1e-9) g.cert_closed_eq12++;
                    if (st.gap_1step <= 1e-9) g.cert_closed_1step++;
                    if (st.gap_coord1 <= 1e-9) g.cert_closed_coord1++;
                    if (st.gap_coord2 <= 1e-9) g.cert_closed_coord2++;
                    if (warm_cnt >= TOPK) {
                        g.cert_warm_total++;
                        if (st.gap_orig <= 1e-9) g.cert_warm_closed_orig++;
                        if (st.gap_eq12 <= 1e-9) g.cert_warm_closed_eq12++;
                        if (st.gap_1step <= 1e-9) g.cert_warm_closed_1step++;
                        if (st.gap_coord1 <= 1e-9) g.cert_warm_closed_coord1++;
                        if (st.gap_coord2 <= 1e-9) g.cert_warm_closed_coord2++;
                    }
                    g.cert_excl_slack_pos += st.excl_slack_pos;
                    g.cert_gap_sum_orig += st.gap_orig;
                    g.cert_gap_sum_1step += st.gap_1step;
                    g.cert_gap_sum_coord1 += st.gap_coord1;
                    g.cert_gap_sum_coord2 += st.gap_coord2;
                    if (st.gap_orig > g.cert_gap_max_orig) g.cert_gap_max_orig = st.gap_orig;
                    if (st.gap_1step > g.cert_gap_max_1step) g.cert_gap_max_1step = st.gap_1step;
                    if (st.gap_coord2 > g.cert_gap_max_coord2) g.cert_gap_max_coord2 = st.gap_coord2;
                    int ca = std::clamp(st.cold_admit_cnt, 0, EXPERTS);
                    g.cold_admit_hist[ca]++;
                    g.cold_admit_sum += ca;
                    if (ca > g.cold_admit_max) g.cold_admit_max = ca;
                    int pp = std::clamp(st.preprune_cnt, 0, EXPERTS);
                    g.preprune_hist[pp]++;
                    g.preprune_sum += pp;
                    if (pp > g.preprune_max) g.preprune_max = pp;

                    if (st.cap_hit == 0 && !eng->use_exchange && w_j > 0.0) {
                        for (int b = 0; b < B; ++b) {
                            g.core_seq_total++;
                            bool in_nat[EXPERTS]{};
                            bool in_sel[EXPERTS]{};
                            double nat_sum = 0.0, sel_sum = 0.0;
                            for (int k = 0; k < TOPK; ++k) {
                                int ne = nat[b * TOPK + k];
                                int se = sel[b * TOPK + k];
                                in_nat[ne] = true;
                                in_sel[se] = true;
                                nat_sum += r_raw[b * EXPERTS + ne];
                                sel_sum += r_raw[b * EXPERTS + se];
                            }
                            double tau_k1 = -1e300;
                            for (int e = 0; e < EXPERTS; ++e) {
                                if (!in_nat[e] && q_sc[b * EXPERTS + e] > tau_k1) tau_k1 = q_sc[b * EXPERTS + e];
                            }
                            int inv_cnt = 0;
                            int warm_or_inv_cnt = 0;
                            for (int k = 0; k < TOPK; ++k) {
                                int ne = nat[b * TOPK + k];
                                bool is_inv = (q_sc[b * EXPERTS + ne] - tau_k1 > eng->lam + 1e-12);
                                if (is_inv) {
                                    inv_cnt++;
                                    if (!in_sel[ne]) g.core_inv_viol++;
                                }
                                if (is_inv || warm_layer[ne]) warm_or_inv_cnt++;
                            }
                            double def_act = std::max(0.0, nat_sum - sel_sum);
                            double def_bnd = (eng->lam / w_j) * double(TOPK - inv_cnt);
                            if (def_act > def_bnd + 1e-8) g.core_def_viol++;
                            g.core_inv_cnt_sum += inv_cnt;
                            g.core_warm_or_inv_sum += warm_or_inv_cnt;
                            g.core_def_actual_sum += def_act;
                            g.core_def_bound_sum += def_bnd;
                        }
                    }
                }
            }
        }

        int32_t grp_slots[MAX_B * TOPK];
        int* grp_act = (eng->num_groups == 1) ? out_actions : nullptr;
        int n_miss = g.commit_and_evict(
            visit, B, sel, eng->beta_gate, eng->eviction_mode,
            eng->surv_mode, eng->bypass_mode, eng->staging_reserve,
            grp_act, grp_slots
        );
        if (n_miss < 0) return n_miss;
        total_misses += n_miss;

        for (int b = 0; b < B; ++b) {
            int r = grp_rows[b];
            for (int k = 0; k < TOPK; ++k) {
                out_selected[r * TOPK + k] = sel[b * TOPK + k];
                out_slots[r * TOPK + k] = grp_slots[b * TOPK + k];
                if (sel[b * TOPK + k] != nat[b * TOPK + k]) any_changed = 1;
            }
        }
    }
    if (out_changed) *out_changed = any_changed;
    if (!staged.empty()) eng->groups.swap(staged);
    return total_misses;
}

int64_t batch_union_group_misses(void* ptr, int group) {
    return static_cast<NextEngine*>(ptr)->groups[group].misses;
}

void batch_union_stats(void* ptr, int64_t* out_i64, double* out_f64) {
    auto* eng = static_cast<NextEngine*>(ptr);
    int64_t m = 0, ct = 0, co = 0, c1 = 0, ex = 0, orb = 0, om = 0, cm = 0, ov = 0, cv = 0;
    double gso = 0.0, gs1 = 0.0, gmo = 0.0, gm1 = 0.0, s_sum = 0.0;
    for (const auto& g : eng->groups) {
        m += g.misses; ct += g.cert_total; co += g.cert_closed_orig; c1 += g.cert_closed_1step;
        ex += g.cert_excl_slack_pos; orb += g.prefetch_issued;
        om += g.outer_misses; cm += g.core_misses; ov += g.outer_visits; cv += g.core_visits;
        gso += g.cert_gap_sum_orig; gs1 += g.cert_gap_sum_1step;
        gmo = std::max(gmo, g.cert_gap_max_orig); gm1 = std::max(gm1, g.cert_gap_max_1step);
        s_sum += g.survival_s();
    }
    out_i64[0] = m; out_i64[1] = ct; out_i64[2] = co; out_i64[3] = c1; out_i64[4] = ex;
    out_i64[5] = orb; out_i64[6] = om; out_i64[7] = cm; out_i64[8] = ov; out_i64[9] = cv;
    out_f64[0] = gso; out_f64[1] = gs1; out_f64[2] = gmo; out_f64[3] = gm1;
    out_f64[4] = s_sum / std::max(1, eng->num_groups);
}

void batch_union_stats_b16(void* ptr, int64_t* out_i64, double* out_f64, int64_t* out_hist_cold, int64_t* out_hist_pre) {
    auto* eng = static_cast<NextEngine*>(ptr);
    int64_t ct = 0, co = 0, c1 = 0, wt = 0, wo = 0, w1 = 0, ex = 0, csum = 0, cmax = 0, psum = 0, pmax = 0;
    double gso = 0.0, gs1 = 0.0, gmo = 0.0, gm1 = 0.0;
    if (out_hist_cold) std::memset(out_hist_cold, 0, (EXPERTS + 1) * sizeof(int64_t));
    if (out_hist_pre) std::memset(out_hist_pre, 0, (EXPERTS + 1) * sizeof(int64_t));
    for (const auto& g : eng->groups) {
        ct += g.cert_total; co += g.cert_closed_orig; c1 += g.cert_closed_1step;
        wt += g.cert_warm_total; wo += g.cert_warm_closed_orig; w1 += g.cert_warm_closed_1step;
        ex += g.cert_excl_slack_pos;
        csum += g.cold_admit_sum; cmax = std::max(cmax, g.cold_admit_max);
        psum += g.preprune_sum; pmax = std::max(pmax, g.preprune_max);
        gso += g.cert_gap_sum_orig; gs1 += g.cert_gap_sum_1step;
        gmo = std::max(gmo, g.cert_gap_max_orig); gm1 = std::max(gm1, g.cert_gap_max_1step);
        for (int i = 0; i <= EXPERTS; ++i) {
            if (out_hist_cold) out_hist_cold[i] += g.cold_admit_hist[i];
            if (out_hist_pre) out_hist_pre[i] += g.preprune_hist[i];
        }
    }
    out_i64[0] = ct; out_i64[1] = co; out_i64[2] = c1;
    out_i64[3] = wt; out_i64[4] = wo; out_i64[5] = w1;
    out_i64[6] = ex; out_i64[7] = csum; out_i64[8] = cmax;
    out_i64[9] = 0;  out_i64[10] = psum; out_i64[11] = pmax;
    out_f64[0] = gso; out_f64[1] = gs1; out_f64[2] = gmo; out_f64[3] = gm1;
}

void batch_union_stats_ex(void* ptr, int64_t* out_i64, double* out_f64, int64_t* out_hist33) {
    batch_union_stats(ptr, out_i64, out_f64);
    if (out_hist33) {
        std::memset(out_hist33, 0, 33 * sizeof(int64_t));
        auto* eng = static_cast<NextEngine*>(ptr);
        for (const auto& g : eng->groups) {
            for (int i = 0; i <= 32; ++i) out_hist33[i] += g.cold_admit_hist[i];
        }
    }
}

void batch_union_solver_stats(void* ptr, int64_t* out_i64_24, double* out_f64_16) {
    auto* eng = static_cast<NextEngine*>(ptr);
    std::memset(out_i64_24, 0, 24 * sizeof(int64_t));
    std::memset(out_f64_16, 0, 16 * sizeof(double));
    for (const auto& g : eng->groups) {
        out_i64_24[0] += g.cert_total;
        out_i64_24[1] += g.cert_closed_orig;
        out_i64_24[2] += g.cert_closed_eq12;
        out_i64_24[3] += g.cert_closed_1step;
        out_i64_24[4] += g.cert_closed_coord1;
        out_i64_24[5] += g.cert_closed_coord2;
        out_i64_24[6] += g.cert_warm_total;
        out_i64_24[7] += g.cert_warm_closed_orig;
        out_i64_24[8] += g.cert_warm_closed_eq12;
        out_i64_24[9] += g.cert_warm_closed_1step;
        out_i64_24[10] += g.cert_warm_closed_coord1;
        out_i64_24[11] += g.cert_warm_closed_coord2;
        out_i64_24[12] += g.cert_excl_slack_pos;
        out_i64_24[13] += g.f0_sum;
        out_i64_24[14] = std::max(out_i64_24[14], g.f0_max);
        out_i64_24[15] += g.cap_hits;
        out_i64_24[16] += g.pd_wins;
        out_i64_24[17] += g.core_seq_total;
        out_i64_24[18] += g.core_inv_cnt_sum;
        out_i64_24[19] += g.core_warm_or_inv_sum;
        out_i64_24[20] += g.core_inv_viol;
        out_i64_24[21] += g.core_def_viol;
        out_i64_24[22] += g.bypass_cnt_sum;
        out_i64_24[23] += g.misses;

        out_f64_16[0] += g.cert_gap_sum_orig;
        out_f64_16[1] += g.cert_gap_sum_1step;
        out_f64_16[2] += g.cert_gap_sum_coord1;
        out_f64_16[3] += g.cert_gap_sum_coord2;
        out_f64_16[4] = std::max(out_f64_16[4], g.cert_gap_max_orig);
        out_f64_16[5] = std::max(out_f64_16[5], g.cert_gap_max_1step);
        out_f64_16[6] = std::max(out_f64_16[6], g.cert_gap_max_coord2);
        out_f64_16[7] += g.pd_gain_sum;
        out_f64_16[8] += g.core_def_actual_sum;
        out_f64_16[9] += g.core_def_bound_sum;
    }
}

int batch_union_unit_fl_test(
    int B, const double* q_sc, const int32_t* nat_ids, const int8_t* warm_i8,
    const double* cold_prices, int solver_mode, int cap_limit,
    int32_t* out_ids, double* out_gaps5, int64_t* out_flags4
) {
    bool warm[EXPERTS];
    for (int e = 0; e < EXPERTS; ++e) warm[e] = (warm_i8[e] != 0);
    SolverStats st;
    solve_batch_union(B, q_sc, nat_ids, warm, cold_prices, solver_mode, cap_limit, out_ids, true, st);
    out_gaps5[0] = st.gap_orig;
    out_gaps5[1] = st.gap_eq12;
    out_gaps5[2] = st.gap_1step;
    out_gaps5[3] = st.gap_coord1;
    out_gaps5[4] = st.gap_coord2;
    out_flags4[0] = st.excl_slack_pos;
    out_flags4[1] = st.f0_cnt;
    out_flags4[2] = st.cap_hit;
    out_flags4[3] = st.pd_won;
    return st.cold_admit_cnt;
}

double batch_union_unit_va_diff(double s_const, int visit, int layer, int e) {
    NextGroup g;
    g.init(384, 4);
    g.elig_sum = 1000;
    g.evict_sum = int64_t(std::llround((1.0 - s_const) * 1000.0));
    for (int u = 0; u < VISITS; ++u) {
        g.elig_phase[u] = 1000;
        g.evict_phase[u] = g.evict_sum;
        g.n_phase[u] = 20;
        g.a0[u][e] = (u + e) % 7;
        g.a1[u][e] = (u + 2 * e) % 5;
        g.n1[u][e] = 8;
    }
    g.prev_x[layer][e] = (e % 2);
    double spow[VISITS + 1];
    g.fill_spow(spow);
    SurvProd sp;
    g.build_surv(sp, 1);
    double v_ref = g.compute_VA_scalar_ref(visit, layer, e, spow, 0.0);
    double v_new = g.compute_VA(visit, layer, e, sp, 0.0);
    return std::fabs(v_ref - v_new);
}

}  // extern "C"
