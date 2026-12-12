// CUDA virtual-cache simulator for the periodic eviction two-state Markov pool.
// Bit-exact with batch_union_planner.cpp under --fmad=false (beta_gate=0, norm_z=0).
// Zero renewal history buffers; ~110 KiB state per logical group (~2.6 MiB for 24 groups).

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include "markov_selectors.h"

namespace {

constexpr int LAYERS = 24;
constexpr int EXPERTS = 128;
constexpr int PAGES = LAYERS * EXPERTS;
constexpr int VISITS = 48;
constexpr int TOPK = 8;
constexpr int MAX_B = 4;
constexpr int MAX_CAP = 512;

__device__ __constant__ int D_SCHEDULE[VISITS] = {
    0, 1, 2, 3, 4, 5,
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23
};

__device__ __forceinline__ int layer_count(int l) {
    return (l >= 6 && l < 18) ? 3 : 1;
}

__device__ __forceinline__ int layer_visit(int l, int idx) {
    if (l < 6) return l;
    if (l < 18) return l + 12 * idx;
    return l + 24;
}

__device__ __forceinline__ double clamp_d(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

struct NextGroupState {
    int32_t n_phase[VISITS];
    int32_t n1[VISITS][EXPERTS];
    int32_t a0[VISITS][EXPERTS];
    int32_t a1[VISITS][EXPERTS];
    int8_t prev_x[LAYERS][EXPERTS];
    uint8_t layer_seen_tok[LAYERS];
    double g_sum[VISITS][2];
    int64_t g_cnt[VISITS][2];
    int64_t elig_sum;
    int64_t evict_sum;
    int32_t last_access[PAGES];
    int32_t slot_of[PAGES];
    int32_t occupant[PAGES];
    int32_t resident_count;
    int32_t step;
    int64_t misses;
    int64_t prefill_misses;
};

struct NextScratch {
    int rows[MAX_B];
    int batch;
    int32_t nat[MAX_B][TOPK];
    int32_t sel[MAX_B][TOPK];
    double q_sc[MAX_B][EXPERTS];
    double g_obs[EXPERTS];
    double cold_prices[EXPERTS];
    double s_pow[VISITS + 1];
    int avail[EXPERTS];
    int act_mask[EXPERTS];
    int nat_mask[EXPERTS];
    int act_list[EXPERTS];
    int miss_list[EXPERTS];
    int n_act;
    int n_miss;
    int top_id[MAX_B][TOPK];
    double top_sc[MAX_B][TOPK];
    double cand_va[MAX_CAP];
    int cand_last[MAX_CAP];
    int cand_page[MAX_CAP];
    int cand_taken[MAX_CAP];
    int victim_slots[EXPERTS];
    double red_val[EXPERTS];
    int red_idx[EXPERTS];
    int n_elig;
    int n_evicted;
};

__device__ __forceinline__ double survival_s(const NextGroupState& s) {
    if (s.elig_sum <= 0) return 1.0;
    return clamp_d(1.0 - double(s.evict_sum) / double(s.elig_sum), 0.0, 1.0);
}

__device__ __forceinline__ double pi_cond(const NextGroupState& s, int v, int e, int x) {
    if (x < 0) {
        int ntot = s.n_phase[v];
        int atot = s.a0[v][e] + s.a1[v][e];
        return (double(atot) + 0.5) / (double(ntot) + 1.0);
    }
    if (x == 1) {
        return (double(s.a1[v][e]) + 0.5) / (double(s.n1[v][e]) + 1.0);
    }
    int n0 = s.n_phase[v] - s.n1[v][e];
    if (n0 < 0) n0 = 0;
    return (double(s.a0[v][e]) + 0.5) / (double(n0) + 1.0);
}

__device__ __forceinline__ double g_mean(const NextGroupState& s, int v, int x) {
    int xi = (x == 1) ? 1 : 0;
    if (s.g_cnt[v][xi] <= 0) return 0.0;
    return clamp_d(s.g_sum[v][xi] / double(s.g_cnt[v][xi]), 0.0, 1.0);
}

__device__ __forceinline__ double compute_VR(
    const NextGroupState& s, const double* sp, int visit, int l, int e
) {
    if (!s.layer_seen_tok[l]) return 0.0;
    const int np = layer_count(l);
    int fut[3];
    int nf = 0;
    for (int idx = 0; idx < np; ++idx) {
        int u = layer_visit(l, idx);
        if (u > visit) fut[nf++] = u;
    }
    if (nf == 0) return 0.0;

    double W = 0.0;
    for (int i = nf - 1; i >= 0; --i) {
        int u = fut[i];
        int x = (i == 0) ? int(s.prev_x[l][e]) : 0;
        double h = pi_cond(s, u, e, x);
        double gi = g_mean(s, u, x);
        double cont = (i + 1 < nf) ? sp[fut[i + 1] - u] * W : 0.0;
        W = h * gi + (1.0 - h) * cont;
    }
    double disc0 = sp[fut[0] - visit - 1];
    return clamp_d(disc0 * W, 0.0, 1.0);
}

__device__ __forceinline__ double compute_VA(
    const NextGroupState& s, const double* sp, int visit, int l, int e
) {
    const int np = layer_count(l);
    int u_list[3];
    int k_rem = 0;
    for (int idx = 0; idx < np; ++idx) {
        int u = layer_visit(l, idx);
        if (u > visit) u_list[k_rem++] = u;
    }
    int u0 = layer_visit(l, 0);
    int first_v = (k_rem > 0) ? u_list[0] : u0;
    int first_t = (k_rem > 0) ? u_list[0] : (VISITS + u0);

    double b_per = 0.0, q0 = 1.0;
    for (int idx = 0; idx < np; ++idx) {
        int u = layer_visit(l, idx);
        double h0 = pi_cond(s, u, e, 0);
        b_per += sp[u - u0] * q0 * h0;
        q0 *= (1.0 - h0);
    }
    double denom = 1.0 - sp[VISITS] * q0;
    double tail_next_tok = (denom > 1e-12) ? (b_per / denom) : 0.0;

    if (k_rem == 0) {
        double h1 = pi_cond(s, first_v, e, int(s.prev_x[l][e]));
        double rem_b = 0.0, rem_q = 1.0;
        for (int idx = 1; idx < np; ++idx) {
            int u = layer_visit(l, idx);
            double h0 = pi_cond(s, u, e, 0);
            rem_b += sp[u - u0] * rem_q * h0;
            rem_q *= (1.0 - h0);
        }
        double W_after = rem_b + rem_q * sp[VISITS] * tail_next_tok;
        double W1 = h1 + (1.0 - h1) * W_after;
        double disc = sp[first_t - visit - 1];
        return clamp_d(disc * W1, 0.0, 1.0);
    }

    double W = tail_next_tok;
    int next_t = VISITS + u0;
    for (int i = k_rem - 1; i >= 0; --i) {
        int u = u_list[i];
        int x = (i == 0) ? int(s.prev_x[l][e]) : 0;
        double h = pi_cond(s, u, e, x);
        double cont = sp[next_t - u] * W;
        W = h + (1.0 - h) * cont;
        next_t = u;
    }
    double disc0 = sp[u_list[0] - visit - 1];
    return clamp_d(disc0 * W, 0.0, 1.0);
}

__device__ __forceinline__ void insert_topk_row(
    int* top_id, double* top_sc, int& cnt, int e, double sc
) {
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


__device__ void select_modular(NextGroupState& s, NextScratch& w, int layer, int selector,
                               double threshold, const float* packet, int stride, int mass_offset) {
    const int e = threadIdx.x;
    const bool warm = s.slot_of[layer * EXPERTS + e] >= 0;
    const bool oea = selector == OEA_STD || selector == OEA_CACHE;
    w.avail[e] = warm;
    __syncthreads();
    if (e == 0) {
        w.n_act = 0;
        for (int i = 0; i < EXPERTS; ++i) w.n_act += w.avail[i];
    }
    __syncthreads();

    if (oea && e < w.batch) {
        const float* weights = packet + w.rows[e] * stride + mass_offset;
        double total = 0.0, resident = 0.0;
        for (int k = 0; k < TOPK; ++k) {
            const int id = w.nat[e][k];
            total += double(weights[k]);
            if (selector == OEA_CACHE && w.avail[id]) resident += double(weights[k]);
        }
        const double target = threshold * total;
        for (int k = 0; k < TOPK; ++k) {
            const int id = w.nat[e][k];
            const bool request = resident < target && (selector == OEA_STD || !w.avail[id]);
            w.top_id[e][k] = request ? id : -1;
            if (request) resident += double(weights[k]);
        }
    } else if (selector == XSHARE_WARM_MOD && w.n_act >= TOPK && e < w.batch) {
        const float* scores = packet + w.rows[e] * stride + TOPK;
        int count = 0;
        for (int i = 0; i < EXPERTS; ++i) {
            if (w.avail[i]) insert_topk_row(w.top_id[e], w.top_sc[e], count, i, scores[i]);
        }
    }
    __syncthreads();

    bool admit = false;
    double score = 0.0, sum = 0.0;
    for (int b = 0; b < w.batch; ++b) {
        const double r = packet[w.rows[b] * stride + TOPK + e];
        sum += r;
        if (oea) {
            for (int k = 0; k < TOPK; ++k) admit |= w.top_id[b][k] == e;
        } else if (selector == XSHARE_TOPK) {
            for (int k = 0; k < TOPK; ++k) {
                if (w.nat[b][k] == e) score += r;
            }
        } else if (w.n_act >= TOPK) {
            score += fmax(0.0, r - w.top_sc[b][TOPK - 1]);
        }
    }
    // Underfull XShare-WarmMod pools use mandatory fills below.
    w.avail[e] = warm || (oea ? admit : score > threshold);
    w.red_val[e] = sum;
    __syncthreads();

    if (e == 0) {
        int count = 0;
        for (int i = 0; i < EXPERTS; ++i) count += w.avail[i];
        for (; count < TOPK; ++count) {
            int best = -1;
            for (int i = 0; i < EXPERTS; ++i) {
                if (!w.avail[i] && (best < 0 || w.red_val[i] > w.red_val[best])) best = i;
            }
            w.avail[best] = 1;
        }
    }
    __syncthreads();

    // The commit uses only these routes, leaving unused cold candidates unadmitted.
    if (e < w.batch) {
        const float* scores = packet + w.rows[e] * stride + TOPK;
        int count = 0;
        for (int i = 0; i < EXPERTS; ++i) {
            if (w.avail[i]) insert_topk_row(w.sel[e], w.top_sc[e], count, i, scores[i]);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ bool cand_better(
    double va, int la, int pa, double vb, int lb, int pb
) {
    if (va != vb) return va < vb;
    if (la != lb) return la < lb;
    return pa < pb;  // exact match to batch_union_planner.cpp line 303 (a.page < b.page)
}

__global__ void init_kernel(unsigned char* state_bytes, int num_groups) {
    int g = blockIdx.x;
    int e = threadIdx.x;
    if (g >= num_groups) return;
    NextGroupState& s = reinterpret_cast<NextGroupState*>(state_bytes)[g];
    if (e == 0) {
        s.elig_sum = 0;
        s.evict_sum = 0;
        s.resident_count = 0;
        s.step = 0;
        s.misses = 0;
        s.prefill_misses = 0;
    }
    if (e < VISITS) {
        s.n_phase[e] = 0;
        s.g_sum[e][0] = 0.0; s.g_sum[e][1] = 0.0;
        s.g_cnt[e][0] = 0;   s.g_cnt[e][1] = 0;
    }
    if (e < LAYERS) s.layer_seen_tok[e] = 0;
    for (int j = 0; j < VISITS; ++j) {
        s.n1[j][e] = 0;
        s.a0[j][e] = 0;
        s.a1[j][e] = 0;
    }
    for (int l = 0; l < LAYERS; ++l) s.prev_x[l][e] = -1;
    for (int p = e; p < PAGES; p += EXPERTS) {
        s.last_access[p] = -1;
        s.slot_of[p] = -1;
        s.occupant[p] = -1;
    }
}

__global__ void visit_kernel(
    unsigned char* state_bytes,
    const int32_t* metadata,
    const float* packet,
    int rows, int stride,
    int32_t* selected,
    int visit, int capacity,
    double lam, double w_j, int use_exchange, int selector, int mass_offset
) {
    int g = blockIdx.x;
    int e = threadIdx.x;
    int layer = D_SCHEDULE[visit];
    NextGroupState& s = reinterpret_cast<NextGroupState*>(state_bytes)[g];
    __shared__ NextScratch w;
    const int32_t* meta = metadata + g * 16;
    const bool modular = selector >= OEA_STD;

    for (int phase = 0; phase < 2; ++phase) {
        bool prefill = (phase == 0);
        if (e == 0) {
            w.batch = 0;
            for (int b = 0; b < MAX_B; ++b) {
                int row = meta[(prefill ? 4 : 0) + b];
                if (row >= 0 && row < rows) w.rows[w.batch++] = row;
            }
        }
        __syncthreads();
        if (w.batch == 0) continue;

        if (visit == 0 && e < LAYERS) s.layer_seen_tok[e] = 0;

        for (int b = 0; b < w.batch; ++b) {
            const float* row_p = packet + int64_t(w.rows[b]) * stride;
            if (e < TOPK) {
                w.nat[b][e] = __float_as_int(row_p[e]);
                w.sel[b][e] = w.nat[b][e];
            }
            if (!prefill && !modular) {
                w.q_sc[b][e] = double(row_p[TOPK + e]) * w_j;
            }
        }
        __syncthreads();

        // Compute nat_mask[e] and optional service value g_obs[e] in parallel
        int is_nat = 0;
        for (int b = 0; b < w.batch; ++b) {
            for (int k = 0; k < TOPK; ++k) {
                if (w.nat[b][k] == e) is_nat = 1;
            }
        }
        w.nat_mask[e] = is_nat;

        if (!prefill && !modular && lam > 0.0) {
            // Compute (k+1)-st largest outsider q_sc per row (threads 0..batch-1)
            if (e < w.batch) {
                int b = e;
                double best_out = -1e300;
                for (int i = 0; i < EXPERTS; ++i) {
                    bool in_n = false;
                    for (int k = 0; k < TOPK; ++k) if (w.nat[b][k] == i) { in_n = true; break; }
                    if (!in_n && w.q_sc[b][i] > best_out) best_out = w.q_sc[b][i];
                }
                w.top_sc[b][0] = best_out;  // temporary holder for k1_sc[b]
            }
            __syncthreads();

            double surp = 0.0;
            for (int b = 0; b < w.batch; ++b) {
                bool in_n = false;
                for (int k = 0; k < TOPK; ++k) if (w.nat[b][k] == e) { in_n = true; break; }
                if (in_n) {
                    double diff = w.q_sc[b][e] - w.top_sc[b][0];
                    if (diff > 0.0) surp += diff;
                }
            }
            double gv = surp / lam;
            w.g_obs[e] = (gv < 1.0) ? gv : 1.0;
        }
        __syncthreads();

        // === observe_packet (exact match to C++ order: counts first, then prev_x & layer_seen_tok) ===
        bool have_prev = (s.prev_x[layer][0] >= 0);
        if (have_prev) {
            int x = int(s.prev_x[layer][e]);
            if (x == 1) {
                s.n1[visit][e] += 1;
                if (is_nat) s.a1[visit][e] += 1;
            } else {
                if (is_nat) s.a0[visit][e] += 1;
            }
            if (e == 0) {
                s.n_phase[visit] += 1;
                if (!prefill && !modular && lam > 0.0) {
                    for (int i = 0; i < EXPERTS; ++i) {
                        if (w.nat_mask[i]) {
                            int xi = (s.prev_x[layer][i] == 1) ? 1 : 0;
                            s.g_sum[visit][xi] += w.g_obs[i];
                            s.g_cnt[visit][xi] += 1;
                        }
                    }
                }
            }
        }
        __syncthreads();

        s.prev_x[layer][e] = is_nat ? 1 : 0;
        if (e == 0) s.layer_seen_tok[layer] = 1;

        // Match the host's successive binary64 multiplications for victim tie ordering.
        if (e == 0) {
            const double survival = survival_s(s);
            w.s_pow[0] = 1.0;
            for (int i = 1; i <= VISITS; ++i) w.s_pow[i] = w.s_pow[i - 1] * survival;
        }
        __syncthreads();

        if (!prefill && modular) {
            select_modular(s, w, layer, selector, lam, packet, stride, mass_offset);
        } else if (!prefill && lam > 0.0) {
            w.avail[e] = s.slot_of[layer * EXPERTS + e] >= 0;
            const double reuse = use_exchange ? compute_VR(s, w.s_pow, visit, layer, e) : 0.0;
            w.cold_prices[e] = lam * (1.0 - reuse);
            __syncthreads();

            // Cold-start forced fill ranked by sum_b q_{b,e} - cold_prices[e]
            if (e == 0) {
                int avail_cnt = 0;
                for (int i = 0; i < EXPERTS; ++i) avail_cnt += w.avail[i];
                while (avail_cnt < TOPK) {
                    int best_e = -1;
                    double best_s = -1e300;
                    for (int i = 0; i < EXPERTS; ++i) {
                        if (w.avail[i]) continue;
                        double sum_sc = -w.cold_prices[i];
                        for (int b = 0; b < w.batch; ++b) sum_sc += w.q_sc[b][i];
                        if (sum_sc > best_s) {
                            best_s = sum_sc;
                            best_e = i;
                        }
                    }
                    w.avail[best_e] = 1;
                    avail_cnt++;
                }
            }
            __syncthreads();

            // Initialize sorted top-K per row
            if (e < w.batch) {
                int b = e;
                int cnt = 0;
                for (int i = 0; i < EXPERTS; ++i) {
                    if (!w.avail[i]) continue;
                    insert_topk_row(w.top_id[b], w.top_sc[b], cnt, i, w.q_sc[b][i]);
                }
            }
            __syncthreads();

            // Parallel forward greedy Facility-Location loop
            while (true) {
                double net = -1e300;
                if (!w.avail[e]) {
                    double gain = 0.0;
                    for (int b = 0; b < w.batch; ++b) {
                        double diff = w.q_sc[b][e] - w.top_sc[b][TOPK - 1];
                        if (diff > 0.0) gain += diff;
                    }
                    net = gain - w.cold_prices[e];
                }
                w.red_val[e] = net;
                w.red_idx[e] = e;
                __syncthreads();

                for (int offset = 64; offset > 0; offset >>= 1) {
                    if (e < offset) {
                        double va = w.red_val[e], vb = w.red_val[e + offset];
                        int ia = w.red_idx[e], ib = w.red_idx[e + offset];
                        if (vb > va || (vb == va && ib < ia)) {
                            w.red_val[e] = vb;
                            w.red_idx[e] = ib;
                        }
                    }
                    __syncthreads();
                }

                if (!(w.red_val[0] > 1e-12)) break;
                int best_e = w.red_idx[0];
                if (e == 0) w.avail[best_e] = 1;
                if (e < w.batch) {
                    int b = e;
                    int cnt = TOPK;
                    insert_topk_row(w.top_id[b], w.top_sc[b], cnt, best_e, w.q_sc[b][best_e]);
                }
                __syncthreads();
            }

            if (e < w.batch) {
                int b = e;
                bool same = true;
                for (int k = 0; k < TOPK; ++k) {
                    int ne = w.nat[b][k];
                    bool found = false;
                    for (int t = 0; t < TOPK; ++t) if (w.top_id[b][t] == ne) { found = true; break; }
                    if (!found) { same = false; break; }
                }
                for (int k = 0; k < TOPK; ++k) w.sel[b][k] = same ? w.nat[b][k] : w.top_id[b][k];
            }
            __syncthreads();
        }

        if (!prefill && e < w.batch * TOPK) {
            int b = e / TOPK, k = e % TOPK;
            selected[w.rows[b] * TOPK + k] = w.sel[b][k];
        }

        // === commit_and_evict ===
        int is_act = 0;
        for (int b = 0; b < w.batch; ++b) {
            for (int k = 0; k < TOPK; ++k) {
                if (w.sel[b][k] == e) is_act = 1;
            }
        }
        w.act_mask[e] = is_act;
        __syncthreads();

        if (e == 0) {
            int na = 0, nm = 0;
            for (int i = 0; i < EXPERTS; ++i) {
                if (w.act_mask[i]) {
                    w.act_list[na++] = i;
                    int page = layer * EXPERTS + i;
                    if (s.slot_of[page] < 0) w.miss_list[nm++] = i;
                }
            }
            w.n_act = na;
            w.n_miss = nm;
            s.misses += nm;
            w.n_elig = 0;
            w.n_evicted = 0;
        }
        __syncthreads();

        // Count eligible old residents in parallel
        int local_elig = 0;
        for (int sl = e; sl < capacity; sl += EXPERTS) {
            int p = s.occupant[sl];
            if (p >= 0) {
                int pl = p / EXPERTS, pe = p % EXPERTS;
                if (!(pl == layer && w.act_mask[pe])) local_elig++;
            }
        }
        if (local_elig > 0) atomicAdd(&w.n_elig, local_elig);

        // Update last_access for hits
        if (is_act) {
            int page = layer * EXPERTS + e;
            if (s.slot_of[page] >= 0) s.last_access[page] = s.step;
        }
        __syncthreads();

        if (w.n_miss > 0) {
            int need_evict = (s.resident_count + w.n_miss) - capacity;
            int n_free = 0;
            if (e == 0) {
                for (int sl = 0; sl < capacity && n_free < w.n_miss; ++sl) {
                    if (s.occupant[sl] < 0) w.victim_slots[n_free++] = sl;
                }
            }
            __syncthreads();

            if (need_evict > 0) {
                for (int sl = e; sl < capacity; sl += EXPERTS) {
                    int p = s.occupant[sl];
                    w.cand_taken[sl] = 1;
                    if (p >= 0) {
                        int pl = p / EXPERTS, pe = p % EXPERTS;
                        if (!(pl == layer && w.act_mask[pe])) {
                            w.cand_va[sl] = compute_VA(s, w.s_pow, visit, pl, pe);
                            w.cand_last[sl] = s.last_access[p];
                            w.cand_page[sl] = p;
                            w.cand_taken[sl] = 0;
                        }
                    }
                }
                __syncthreads();

                for (int ev = 0; ev < need_evict; ++ev) {
                    double best_v = 1e300;
                    int best_l = 0x7fffffff;
                    int best_p = -1;
                    int best_sl = -1;
                    for (int sl = e; sl < capacity; sl += EXPERTS) {
                        if (!w.cand_taken[sl]) {
                            double v = w.cand_va[sl];
                            int la = w.cand_last[sl];
                            int pa = w.cand_page[sl];
                            if (best_sl < 0 || cand_better(v, la, pa, best_v, best_l, best_p)) {
                                best_v = v; best_l = la; best_p = pa; best_sl = sl;
                            }
                        }
                    }
                    w.red_idx[e] = best_sl;
                    __syncthreads();

                    for (int offset = 64; offset > 0; offset >>= 1) {
                        if (e < offset) {
                            int sa = w.red_idx[e], sb = w.red_idx[e + offset];
                            if (sb >= 0) {
                                if (sa < 0 || cand_better(w.cand_va[sb], w.cand_last[sb], w.cand_page[sb],
                                                          w.cand_va[sa], w.cand_last[sa], w.cand_page[sa])) {
                                    w.red_idx[e] = sb;
                                }
                            }
                        }
                        __syncthreads();
                    }

                    if (e == 0) {
                        int sl = w.red_idx[0];
                        int old_p = w.cand_page[sl];
                        w.cand_taken[sl] = 1;
                        s.slot_of[old_p] = -1;
                        s.occupant[sl] = -1;
                        s.resident_count--;
                        w.victim_slots[n_free++] = sl;
                        w.n_evicted++;
                    }
                    __syncthreads();
                }
            }

            if (e == 0) {
                for (int i = 0; i < w.n_miss; ++i) {
                    int me = w.miss_list[i];
                    int page = layer * EXPERTS + me;
                    int sl = w.victim_slots[i];
                    s.occupant[sl] = page;
                    s.slot_of[page] = sl;
                    s.last_access[page] = s.step;
                    s.resident_count++;
                }
            }
            __syncthreads();
        }

        if (e == 0) {
            s.elig_sum += w.n_elig;
            s.evict_sum += w.n_evicted;
            s.step++;
            if (prefill && visit == VISITS - 1) s.prefill_misses = s.misses;
        }
        __syncthreads();
    }
}

__global__ void snapshot_kernel(const unsigned char* state_bytes, int32_t* locations, int64_t* counters) {
    int g = blockIdx.x;
    int e = threadIdx.x;
    const NextGroupState& s = reinterpret_cast<const NextGroupState*>(state_bytes)[g];
    for (int p = e; p < PAGES; p += EXPERTS) locations[g * PAGES + p] = s.slot_of[p];
    if (e == 0) {
        counters[g * 3 + 0] = s.misses;
        counters[g * 3 + 1] = s.prefill_misses;
        counters[g * 3 + 2] = s.step;
    }
}

}  // namespace

int64_t state_bytes() { return sizeof(NextGroupState); }

void init(torch::Tensor state) {
    c10::cuda::CUDAGuard guard(state.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    C10_CUDA_CHECK(cudaMemsetAsync(state.data_ptr(), 0, state.numel(), stream));
    init_kernel<<<state.size(0), EXPERTS, 0, stream>>>(state.data_ptr<unsigned char>(), int(state.size(0)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void run(
    torch::Tensor state, torch::Tensor metadata, torch::Tensor packet, torch::Tensor selected,
    int visit, int capacity, double lam, double w_j, int use_exchange, int selector, int mass_offset
) {
    TORCH_CHECK(visit >= 0 && visit < VISITS && capacity >= MAX_B * TOPK && capacity <= MAX_CAP,
                "Invalid Markov visit or capacity");
    TORCH_CHECK((selector != OEA_STD && selector != OEA_CACHE)
                || (mass_offset >= TOPK + EXPERTS && mass_offset + TOPK <= packet.size(1)),
                "OEA requires native mass in its routing packet");
    c10::cuda::CUDAGuard guard(state.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    visit_kernel<<<state.size(0), EXPERTS, 0, stream>>>(
        state.data_ptr<unsigned char>(),
        metadata.data_ptr<int32_t>(),
        packet.data_ptr<float>(),
        int(packet.size(0)), int(packet.size(1)),
        selected.data_ptr<int32_t>(),
        visit, capacity, lam, w_j, use_exchange, selector, mass_offset
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inspect(torch::Tensor state, torch::Tensor locations, torch::Tensor counters) {
    c10::cuda::CUDAGuard guard(state.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    snapshot_kernel<<<state.size(0), EXPERTS, 0, stream>>>(
        state.data_ptr<unsigned char>(), locations.data_ptr<int32_t>(), counters.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("state_bytes", &state_bytes);
    m.def("init", &init);
    m.def("run", &run);
    m.def("inspect", &inspect);
}
