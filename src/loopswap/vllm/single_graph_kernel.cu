// Single-Graph Physical Offloading Kernel (single graph):
// GPU two-state Markov / Unified-LRU / optional incremental V1_kfloor
// + F0-pruned warp-shuffle Batch-Union / B=1 fast path / MoCCE / OEA planner
// paired with alignment-safe Mapped-Pinned UVA vectorized SM page copy kernel (zero CPU sync).
// Note: matches the LoopSwap host formulation; CPU std::exp vs device expf and direct s_pow vs
// prefix-product survival ratios may differ at ULP level on borderline ties.
// Supports B in 1..16 (MAX_B=16) and per-bank capacity in 8..1024 slots
// (BF16 24-layer bank: c <= 42; Humming 20-layer Bank 0: c <= 51, 4-layer Bank 1: 4*c >= 8).

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int LAYERS = 24;
constexpr int EXPERTS = 128;
constexpr int PAGES = LAYERS * EXPERTS;
constexpr int VISITS = 48;
constexpr int TOPK = 8;
constexpr int MAX_B = 16;
constexpr int MAX_CAP = 1024;

constexpr int EV_MARKOV = 0;
constexpr int EV_UNIFIED_LRU = 1;
constexpr int EV_PER_LAYER_LRU = 2;
constexpr int EV_UNIFIED_LFU = 3;

constexpr int SEL_FL = 0;
constexpr int SEL_MOCCE = 2;
constexpr int SEL_OEA_STD = 3;
constexpr int SEL_OEA_CACHE = 4;
constexpr int SEL_XSHARE_TOPK = 5;
constexpr int SEL_CECAR = 6;
constexpr int SEL_DROP_MISS = 7;
constexpr int SEL_ADAPMOE = 8;
constexpr int SEL_MOE_CORE = 9;

__device__ __constant__ int D_SCHEDULE[VISITS] = {
    0, 1, 2, 3, 4, 5,
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23
};

struct DevField {
    const char* host_base;
    char* dev_base;
    int64_t host_stride;
    int64_t dev_stride;
    int64_t bytes;
};

__device__ __forceinline__ int layer_count(int l) {
    return (l >= 6 && l < 18) ? 3 : 1;
}

__device__ __forceinline__ int layer_visit(int l, int idx) {
    if (l < 6) return l;
    if (l < 18) return l + 12 * idx;
    return l + 24;
}

__device__ __forceinline__ int first_future_visit(int visit, int l) {
    const int np = layer_count(l);
    for (int idx = 0; idx < np; ++idx) {
        int u = layer_visit(l, idx);
        if (u > visit) return u;
    }
    return VISITS + layer_visit(l, 0);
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
    int64_t elig_sum;
    int64_t evict_sum;
    int32_t last_access[PAGES];
    int32_t lfu_cnt[PAGES];
    int32_t slot_of[PAGES];
    int32_t occupant[PAGES];
    int32_t resident_count;
    int16_t layer_res[LAYERS];
    int32_t step;
    int32_t ooc_error;
    int64_t misses;
    int64_t prefill_misses;
    int64_t decode_bytes;
};

struct NextScratch {
    int32_t rows[MAX_B];
    int32_t batch;
    int32_t nat[MAX_B][TOPK];
    int32_t sel[MAX_B][TOPK];
    double q_sc[MAX_B][EXPERTS];
    double s_pow[VISITS + 1];
    uint8_t avail[EXPERTS];
    uint8_t act_mask[EXPERTS];
    int16_t miss_list[EXPERTS];
    int16_t warm_ids[EXPERTS];
    int16_t f0_ids[EXPERTS];
    int32_t warp_cnt[4];
    int32_t warm_cnt;
    int32_t f0_cnt;
    int32_t n_act;
    int32_t n_miss;
    int32_t n_free;
    int32_t top_id[MAX_B][TOPK];
    double top_sc[MAX_B][TOPK];
    double cand_va[MAX_CAP];
    double cand_tie[MAX_CAP];
    int32_t cand_last[MAX_CAP];
    int16_t cand_page[MAX_CAP];
    uint8_t cand_taken[MAX_CAP];
    int16_t victim_slots[EXPERTS];
    double red_val[EXPERTS];
    int32_t red_idx[EXPERTS];
    int32_t n_elig;
    int32_t n_evicted;
};

static_assert(sizeof(NextScratch) <= 48 * 1024, "NextScratch must fit within 48 KiB default static shared memory");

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
    int32_t* top_id, double* top_sc, int& cnt, int e, double sc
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

__device__ __forceinline__ bool cand_better(
    double va, double ta, int la, int pa,
    double vb, double tb, int lb, int pb
) {
    if (va != vb) return va < vb;
    if (ta != tb) return ta < tb;
    if (la != lb) return la < lb;
    return pa < pb;
}

__device__ void select_oea_or_xshare(
    NextGroupState& s, NextScratch& w, int layer, int selector,
    double threshold, const float* packet, int stride, int mass_offset
) {
    const int e = threadIdx.x;
    const bool warm = s.slot_of[layer * EXPERTS + e] >= 0;
    const bool oea = (selector == SEL_OEA_STD || selector == SEL_OEA_CACHE);
    w.avail[e] = warm ? 1 : 0;
    __syncthreads();

    if (oea && e < w.batch) {
        const float* weights = packet + int64_t(w.rows[e]) * stride + mass_offset;
        double total = 0.0, resident = 0.0;
        for (int k = 0; k < TOPK; ++k) {
            const int id = w.nat[e][k];
            total += double(weights[k]);
            if (selector == SEL_OEA_CACHE && w.avail[id]) resident += double(weights[k]);
        }
        const double target = threshold * total;
        for (int k = 0; k < TOPK; ++k) {
            const int id = w.nat[e][k];
            const bool request = resident < target && (selector == SEL_OEA_STD || !w.avail[id]);
            w.top_id[e][k] = request ? id : -1;
            if (request) resident += double(weights[k]);
        }
    }
    __syncthreads();

    bool admit = false;
    double xscore = 0.0;
    double sum = 0.0;
    for (int b = 0; b < w.batch; ++b) {
        const double r = double(packet[int64_t(w.rows[b]) * stride + TOPK + e]);
        sum += r;
        if (oea) {
            for (int k = 0; k < TOPK; ++k) admit |= (w.top_id[b][k] == e);
        } else {
            for (int k = 0; k < TOPK; ++k) {
                if (w.nat[b][k] == e) xscore += r;
            }
        }
    }
    w.avail[e] = (warm || (oea ? admit : (xscore > threshold))) ? 1 : 0;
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

    if (e < w.batch) {
        const float* scores = packet + int64_t(w.rows[e]) * stride + TOPK;
        int count = 0;
        for (int i = 0; i < EXPERTS; ++i) {
            if (w.avail[i]) insert_topk_row(w.sel[e], w.top_sc[e], count, i, double(scores[i]));
        }
    }
    __syncthreads();
}

__device__ void select_cecar(
    NextGroupState& s, NextScratch& w, int visit, int layer,
    double price, const float* packet, int stride
) {
    const int e = threadIdx.x;
    const bool warm = s.slot_of[layer * EXPERTS + e] >= 0;
    w.red_val[e] = warm ? compute_VA(s, w.s_pow, visit, layer, e) : 0.0;
    __syncthreads();

    if (e == 0) {
        double max_v = 0.0;
        for (int i = 0; i < EXPERTS; ++i) {
            if (s.slot_of[layer * EXPERTS + i] >= 0 && w.red_val[i] > max_v) max_v = w.red_val[i];
        }
        for (int i = 0; i < EXPERTS; ++i) {
            if (s.slot_of[layer * EXPERTS + i] >= 0) {
                w.red_val[i] = (max_v > 0.0) ? (w.red_val[i] / max_v) : 1.0;
            } else {
                w.red_val[i] = 0.0;
            }
        }
    }
    __syncthreads();

    if (e < w.batch) {
        const int b = e;
        const float* r_raw = packet + int64_t(w.rows[b]) * stride + TOPK;
        const float margin = r_raw[w.nat[b][0]] - r_raw[w.nat[b][TOPK - 1]];
        const float coeff = float(price) * margin;
        int32_t top_id[TOPK];
        double top_sc[TOPK];
        int cnt = 0;
        for (int i = 0; i < EXPERTS; ++i) {
            float sc = r_raw[i];
            if (s.slot_of[layer * EXPERTS + i] >= 0) {
                sc = sc + coeff * float(w.red_val[i]);
            }
            insert_topk_row(top_id, top_sc, cnt, i, double(sc));
        }
        for (int k = 0; k < TOPK; ++k) w.sel[b][k] = top_id[k];
    }
    __syncthreads();
}

__device__ void select_skipping(
    NextGroupState& s, NextScratch& w, int layer, int selector,
    double tau, double w_j, const float* packet, int stride, int logits_offset
) {
    const int e = threadIdx.x;
    if (e < w.batch) {
        const int b = e;
        const float* z_raw = packet + int64_t(w.rows[b]) * stride + logits_offset;
        double logp[TOPK];
        double max_lp = -1e300;
        int strongest = 0;
        for (int k = 0; k < TOPK; ++k) {
            int eid = w.nat[b][k];
            double x = -double(z_raw[eid]);
            double lp = (x > 0.0) ? -(x + log1p(exp(-x))) : -log1p(exp(x));
            logp[k] = lp;
            if (lp > max_lp) {
                max_lp = lp;
                strongest = k;
            }
        }
        const double denom = (selector == SEL_ADAPMOE && w_j > 1.0) ? w_j : 1.0;
        const double thresh = tau / denom;
        for (int k = 0; k < TOPK; ++k) {
            int eid = w.nat[b][k];
            bool warm = (s.slot_of[layer * EXPERTS + eid] >= 0);
            double ratio = exp(logp[k] - max_lp);
            w.sel[b][k] = (warm || k == strongest || ratio >= thresh) ? eid : -1;
        }
    }
    __syncthreads();
}

__device__ void select_moe_core(
    NextGroupState& s, NextScratch& w, int layer,
    double alpha, const float* packet, int stride
) {
    const int e = threadIdx.x;
    if (e < w.batch) {
        const int b = e;
        const float* r_raw = packet + int64_t(w.rows[b]) * stride + TOPK;
        bool in_nat[EXPERTS];
        for (int i = 0; i < EXPERTS; ++i) in_nat[i] = false;
        for (int k = 0; k < TOPK; ++k) in_nat[w.nat[b][k]] = true;

        // 9th largest score = max outsider score
        double boundary = -1e300;
        for (int i = 0; i < EXPERTS; ++i) {
            if (!in_nat[i] && double(r_raw[i]) > boundary) boundary = double(r_raw[i]);
        }
        const double hi = (1.0 + alpha) * boundary;
        const double lo = (1.0 - alpha) * boundary;

        // Cold native experts inside [boundary, (1+alpha)*boundary], ordered by (-score, id)
        int elig_pos[TOPK];
        double elig_sc[TOPK];
        int elig_id[TOPK];
        int n_elig = 0;
        for (int k = 0; k < TOPK; ++k) {
            int eid = w.nat[b][k];
            double sc = double(r_raw[eid]);
            if (s.slot_of[layer * EXPERTS + eid] < 0 && sc >= boundary && sc <= hi) {
                int pos = n_elig++;
                while (pos > 0 && (sc > elig_sc[pos - 1] || (sc == elig_sc[pos - 1] && eid < elig_id[pos - 1]))) {
                    elig_sc[pos] = elig_sc[pos - 1];
                    elig_id[pos] = elig_id[pos - 1];
                    elig_pos[pos] = elig_pos[pos - 1];
                    --pos;
                }
                elig_sc[pos] = sc;
                elig_id[pos] = eid;
                elig_pos[pos] = k;
            }
        }

        // Warm outsider candidates inside [(1-alpha)*boundary, boundary], top n_elig by (-score, id)
        int32_t cand_id[TOPK];
        double cand_sc[TOPK];
        int n_cand = 0;
        if (n_elig > 0) {
            for (int i = 0; i < EXPERTS; ++i) {
                if (in_nat[i] || s.slot_of[layer * EXPERTS + i] < 0) continue;
                double sc = double(r_raw[i]);
                if (sc >= lo && sc <= boundary) {
                    insert_topk_row(cand_id, cand_sc, n_cand, i, sc);
                }
            }
        }
        for (int k = 0; k < TOPK; ++k) w.sel[b][k] = w.nat[b][k];
        int n_rep = (n_elig < n_cand) ? n_elig : n_cand;
        for (int m = 0; m < n_rep; ++m) {
            w.sel[b][elig_pos[m]] = cand_id[m];
        }
    }
    __syncthreads();
}

__device__ void select_mocce(
    NextGroupState& s, NextScratch& w, int layer,
    double bonus, const float* packet, int stride, int logits_offset
) {
    const int e = threadIdx.x;
    const float fbonus = float(bonus);
    if (e < w.batch) {
        const int b = e;
        const float* row_p = packet + int64_t(w.rows[b]) * stride;
        const float* r_raw = row_p + TOPK;
        const float* z_raw = row_p + logits_offset;
        int32_t top_id[TOPK];
        double top_sc[TOPK];
        int cnt = 0;
        for (int i = 0; i < EXPERTS; ++i) {
            float sc = r_raw[i];
            if (s.slot_of[layer * EXPERTS + i] >= 0) {
                float ze = z_raw[i];
                float s0 = 1.0f / (1.0f + expf(-ze));
                float s1 = 1.0f / (1.0f + expf(-(ze + fbonus)));
                sc = sc - s0 + s1;
            }
            insert_topk_row(top_id, top_sc, cnt, i, double(sc));
        }
        for (int k = 0; k < TOPK; ++k) w.sel[b][k] = top_id[k];
    }
    __syncthreads();
}

__global__ void planner_init_kernel(unsigned char* state_bytes, int num_groups) {
    int g = blockIdx.x;
    int e = threadIdx.x;
    if (g >= num_groups) return;
    NextGroupState& s = reinterpret_cast<NextGroupState*>(state_bytes)[g];
    if (e == 0) {
        s.elig_sum = 0;
        s.evict_sum = 0;
        s.resident_count = 0;
        s.step = 0;
        s.ooc_error = 0;
        s.misses = 0;
        s.prefill_misses = 0;
        s.decode_bytes = 0;
    }
    if (e < VISITS) s.n_phase[e] = 0;
    if (e < LAYERS) {
        s.layer_res[e] = 0;
    }
    for (int j = 0; j < VISITS; ++j) {
        s.n1[j][e] = 0;
        s.a0[j][e] = 0;
        s.a1[j][e] = 0;
    }
    for (int l = 0; l < LAYERS; ++l) s.prev_x[l][e] = -1;
    for (int p = e; p < PAGES; p += EXPERTS) {
        s.last_access[p] = -1;
        s.lfu_cnt[p] = 0;
        s.slot_of[p] = -1;
        s.occupant[p] = -1;
    }
}

__global__ void planner_visit_kernel(
    unsigned char* state_bytes,
    const int32_t* metadata,
    const float* packet,
    int rows, int stride,
    int32_t* out_selected,
    int32_t* out_slots,
    int32_t* out_actions,
    int32_t* out_n_miss,
    int visit, int capacity, int per_layer_c,
    double lam, double w_j, double mocce_bonus,
    int eviction_mode, int selector_mode, int vrel_mode,
    int logits_or_mass_offset, int64_t page_bytes, int is_prefill_only
) {
    int g = blockIdx.x;
    int e = threadIdx.x;
    int wid = e >> 5;
    int lane = e & 31;
    int layer = D_SCHEDULE[visit];
    NextGroupState& s = reinterpret_cast<NextGroupState*>(state_bytes)[g];
    __shared__ NextScratch w;
    const int32_t* meta = metadata + g * (2 * MAX_B);

    if (g == 0 && e == 0) out_n_miss[0] = 0;
    if (!is_prefill_only && gridDim.x == 1) {
        // Initialize all rows (including any CUDA-graph padding rows) to -1 so downstream
        // slot GEMMs never read uninitialized or stale physical slot indices.
        for (int idx = e; idx < rows * TOPK; idx += EXPERTS) {
            out_slots[idx] = -1;
        }
    }

    int phase_start = is_prefill_only ? 0 : 1;
    int phase_end = is_prefill_only ? 1 : 2;

    for (int phase = phase_start; phase < phase_end; ++phase) {
        bool prefill = (phase == 0);
        if (e == 0) {
            w.batch = 0;
            for (int b = 0; b < MAX_B; ++b) {
                int row = meta[(prefill ? MAX_B : 0) + b];
                if (row >= 0 && row < rows) w.rows[w.batch++] = row;
            }
        }
        __syncthreads();
        if (w.batch == 0) continue;

        for (int b = 0; b < w.batch; ++b) {
            const float* row_p = packet + int64_t(w.rows[b]) * stride;
            if (e < TOPK) {
                w.nat[b][e] = __float_as_int(row_p[e]);
                w.sel[b][e] = w.nat[b][e];
            }
            if (!prefill && lam > 0.0 && selector_mode == SEL_FL) {
                w.q_sc[b][e] = double(row_p[TOPK + e]) * w_j;
            }
        }
        __syncthreads();

        // Native membership bit per expert
        uint8_t is_nat = 0;
        for (int b = 0; b < w.batch; ++b) {
            for (int k = 0; k < TOPK; ++k) {
                if (w.nat[b][k] == e) is_nat = 1;
            }
        }

        // observe_packet (exact transition counts)
        const int x = int(s.prev_x[layer][e]);
        const bool have_prev = x >= 0;
        if (have_prev) {
            if (x == 1) {
                s.n1[visit][e] += 1;
                if (is_nat) s.a1[visit][e] += 1;
            } else {
                if (is_nat) s.a0[visit][e] += 1;
            }
            if (e == 0) s.n_phase[visit] += 1;
        }
        __syncthreads();

        s.prev_x[layer][e] = is_nat ? 1 : 0;

        if (e == 0) {
            const double survival = survival_s(s);
            w.s_pow[0] = 1.0;
            for (int i = 1; i <= VISITS; ++i) w.s_pow[i] = w.s_pow[i - 1] * survival;
        }
        __syncthreads();

        // Routing selection during decode
        if (!prefill && lam > 0.0) {
            if (selector_mode == SEL_OEA_STD || selector_mode == SEL_OEA_CACHE || selector_mode == SEL_XSHARE_TOPK) {
                select_oea_or_xshare(s, w, layer, selector_mode, lam, packet, stride, logits_or_mass_offset);
            } else if (selector_mode == SEL_MOCCE) {
                select_mocce(s, w, layer, mocce_bonus, packet, stride, logits_or_mass_offset);
            } else if (selector_mode == SEL_CECAR) {
                select_cecar(s, w, visit, layer, lam, packet, stride);
            } else if (selector_mode == SEL_DROP_MISS || selector_mode == SEL_ADAPMOE) {
                select_skipping(s, w, layer, selector_mode, lam, w_j, packet, stride, logits_or_mass_offset);
            } else if (selector_mode == SEL_MOE_CORE) {
                select_moe_core(s, w, layer, lam, packet, stride);
            } else {
                // Batch-union facility location (matches solve_batch_union):
                // 1) 4-warp ballot compaction of warm_ids
                const bool is_warm = (s.slot_of[layer * EXPERTS + e] >= 0);
                w.avail[e] = is_warm ? 1 : 0;
                int t0_warm_cnt = 0;
                {
                    unsigned wm = __ballot_sync(0xffffffffu, is_warm);
                    if (lane == 0) w.warp_cnt[wid] = __popc(wm);
                    __syncthreads();
                    int base = (wid > 0 ? w.warp_cnt[0] : 0)
                             + (wid > 1 ? w.warp_cnt[1] : 0)
                             + (wid > 2 ? w.warp_cnt[2] : 0);
                    if (is_warm) {
                        int pos = base + __popc(wm & ((1u << lane) - 1u));
                        w.warm_ids[pos] = int16_t(e);
                    }
                    if (e == 0) {
                        t0_warm_cnt = w.warp_cnt[0] + w.warp_cnt[1] + w.warp_cnt[2] + w.warp_cnt[3];
                    }
                }
                __syncthreads();

                // 2) Mandatory fill if warm_cnt < TOPK (thread 0 uses register count; zero shared WAR)
                if (e == 0) {
                    int avail_cnt = t0_warm_cnt;
                    while (avail_cnt < TOPK) {
                        int best_e = -1;
                        double best_s = -1e300;
                        for (int i = 0; i < EXPERTS; ++i) {
                            if (w.avail[i]) continue;
                            double sum_sc = -lam;
                            for (int b = 0; b < w.batch; ++b) sum_sc += w.q_sc[b][i];
                            if (sum_sc > best_s) {
                                best_s = sum_sc;
                                best_e = i;
                            }
                        }
                        w.avail[best_e] = 1;
                        w.warm_ids[avail_cnt++] = int16_t(best_e);
                    }
                    w.warm_cnt = avail_cnt;
                }
                __syncthreads();

                // 3) Initial top-k scanning ONLY compacted warm_ids[0..warm_cnt-1]
                if (e < w.batch) {
                    int b = e;
                    int cnt = 0;
                    const int nw = w.warm_cnt;
                    for (int idx = 0; idx < nw; ++idx) {
                        int i = int(w.warm_ids[idx]);
                        insert_topk_row(w.top_id[b], w.top_sc[b], cnt, i, w.q_sc[b][i]);
                    }
                }
                __syncthreads();

                // 4) parallel F0 pre-filtering + 4-warp ballot compaction
                bool in_f0 = false;
                if (!w.avail[e] && w.warm_cnt < capacity) {
                    double gain = 0.0;
                    for (int b = 0; b < w.batch; ++b) {
                        double diff = w.q_sc[b][e] - w.top_sc[b][TOPK - 1];
                        if (diff > 0.0) gain += diff;
                    }
                    if (gain - lam > 1e-12) in_f0 = true;
                }
                {
                    unsigned fm = __ballot_sync(0xffffffffu, in_f0);
                    if (lane == 0) w.warp_cnt[wid] = __popc(fm);
                    __syncthreads();
                    int base = (wid > 0 ? w.warp_cnt[0] : 0)
                             + (wid > 1 ? w.warp_cnt[1] : 0)
                             + (wid > 2 ? w.warp_cnt[2] : 0);
                    if (in_f0) {
                        int pos = base + __popc(fm & ((1u << lane) - 1u));
                        w.f0_ids[pos] = int16_t(e);
                    }
                    if (e == 0) {
                        w.f0_cnt = w.warp_cnt[0] + w.warp_cnt[1] + w.warp_cnt[2] + w.warp_cnt[3];
                    }
                }
                __syncthreads();

                // 5) Greedy admission strictly over pruned F0 (respecting bank capacity guard)
                const int f0_n = w.f0_cnt;
                if (f0_n > 0) {
                    if (w.batch == 1) {
                        if (e == 0) {
                            int cand[EXPERTS];
                            int rem = f0_n;
                            int cur_avail = w.warm_cnt;
                            for (int i = 0; i < rem; ++i) cand[i] = int(w.f0_ids[i]);
                            while (rem > 0 && cur_avail < capacity) {
                                double thr = w.top_sc[0][TOPK - 1];
                                double best_net = -1e300;
                                int best_pos = -1;
                                int best_e = EXPERTS;
                                int write = 0;
                                for (int i = 0; i < rem; ++i) {
                                    int ce = cand[i];
                                    double diff = w.q_sc[0][ce] - thr;
                                    double net = ((diff > 0.0) ? diff : 0.0) - lam;
                                    if (net > 1e-12) {
                                        cand[write] = ce;
                                        if (net > best_net || (net == best_net && ce < best_e)) {
                                            best_net = net;
                                            best_pos = write;
                                            best_e = ce;
                                        }
                                        write++;
                                    }
                                }
                                rem = write;
                                if (best_pos < 0) break;
                                cand[best_pos] = cand[--rem];
                                cur_avail++;
                                int cnt = TOPK;
                                insert_topk_row(w.top_id[0], w.top_sc[0], cnt, best_e, w.q_sc[0][best_e]);
                            }
                        }
                        __syncthreads();
                    } else if (f0_n <= 32) {
                        if (e < 32) {
                            bool active = (e < f0_n);
                            int my_e = active ? int(w.f0_ids[e]) : EXPERTS;
                            int cur_avail = w.warm_cnt;
                            double my_q[4];
                            const bool cache_regs = (w.batch <= 4);
                            if (active && cache_regs) {
                                for (int b = 0; b < w.batch; ++b) my_q[b] = w.q_sc[b][my_e];
                            }
                            while (cur_avail < capacity) {
                                double net = -1e300;
                                if (active) {
                                    double gain = 0.0;
                                    if (cache_regs) {
                                        for (int b = 0; b < w.batch; ++b) {
                                            double diff = my_q[b] - w.top_sc[b][TOPK - 1];
                                            if (diff > 0.0) gain += diff;
                                        }
                                    } else {
                                        for (int b = 0; b < w.batch; ++b) {
                                            double diff = w.q_sc[b][my_e] - w.top_sc[b][TOPK - 1];
                                            if (diff > 0.0) gain += diff;
                                        }
                                    }
                                    net = gain - lam;
                                    if (!(net > 1e-12)) active = false;
                                }
                                double rv = active ? net : -1e300;
                                int re = active ? my_e : EXPERTS;
                                for (int off = 16; off > 0; off >>= 1) {
                                    double ov = __shfl_down_sync(0xffffffffu, rv, off);
                                    int oe = __shfl_down_sync(0xffffffffu, re, off);
                                    if (ov > rv || (ov == rv && oe < re)) { rv = ov; re = oe; }
                                }
                                rv = __shfl_sync(0xffffffffu, rv, 0);
                                re = __shfl_sync(0xffffffffu, re, 0);
                                if (!(rv > 1e-12)) break;
                                if (my_e == re) active = false;
                                cur_avail++;
                                if (e < w.batch) {
                                    int cnt = TOPK;
                                    insert_topk_row(w.top_id[e], w.top_sc[e], cnt, re, w.q_sc[e][re]);
                                }
                                __syncwarp(0xffffffffu);
                            }
                        }
                        __syncthreads();
                    } else {
                        bool active = (e < f0_n);
                        int my_e = active ? int(w.f0_ids[e]) : EXPERTS;
                        int cur_avail = w.warm_cnt;
                        while (cur_avail < capacity) {
                            double net = -1e300;
                            if (active) {
                                double gain = 0.0;
                                for (int b = 0; b < w.batch; ++b) {
                                    double diff = w.q_sc[b][my_e] - w.top_sc[b][TOPK - 1];
                                    if (diff > 0.0) gain += diff;
                                }
                                net = gain - lam;
                                if (!(net > 1e-12)) active = false;
                            }
                            w.red_val[e] = active ? net : -1e300;
                            w.red_idx[e] = active ? my_e : EXPERTS;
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
                            if (my_e == best_e) active = false;
                            cur_avail++;
                            if (e < w.batch) {
                                int cnt = TOPK;
                                insert_topk_row(w.top_id[e], w.top_sc[e], cnt, best_e, w.q_sc[e][best_e]);
                            }
                            __syncthreads();
                        }
                    }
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
        }

        // Write selected IDs (works for any B <= 16)
        if (!prefill) {
            for (int idx = e; idx < w.batch * TOPK; idx += EXPERTS) {
                int b = idx / TOPK, k = idx % TOPK;
                out_selected[w.rows[b] * TOPK + k] = w.sel[b][k];
            }
        }

        // === commit_and_evict ===
        int sl_lo = 0;
        int sl_hi = capacity;
        if (eviction_mode == EV_PER_LAYER_LRU) {
            int local_l = (capacity == 4 * per_layer_c && layer >= 20) ? (layer - 20) : layer;
            sl_lo = local_l * per_layer_c;
            sl_hi = sl_lo + per_layer_c;
        }
        const int eff_cap = sl_hi - sl_lo;

        uint8_t is_act = 0;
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
                    na++;
                    if (prefill && na > eff_cap) {
                        // Prefill executes multi-wave in backend.prefill(); cap cache-seeding
                        // union at bank/layer capacity so oversized prefill tails cannot overflow slots.
                        w.act_mask[i] = 0;
                        continue;
                    }
                    int page = layer * EXPERTS + i;
                    if (s.slot_of[page] < 0) w.miss_list[nm++] = int16_t(i);
                }
            }
            if (prefill && na > eff_cap) na = eff_cap;
            w.n_act = na;
            w.n_miss = nm;
            const int eff_res_0 = (eviction_mode == EV_PER_LAYER_LRU) ? int(s.layer_res[layer]) : s.resident_count;
            w.n_elig = eff_res_0 - (na - nm);
            w.n_evicted = 0;
            w.n_free = 0;
        }
        __syncthreads();

        // Single-wave decode capacity guard: abort commit before mutating state or evicting.
        if (w.n_act > eff_cap) {
            // Selectors read the updated transition estimates. Undo that
            // observation on a rejected visit so a retry sees the same prior.
            s.prev_x[layer][e] = x;
            if (have_prev) {
                if (x == 1) {
                    --s.n1[visit][e];
                    if (is_nat) --s.a1[visit][e];
                } else if (is_nat) {
                    --s.a0[visit][e];
                }
                if (e == 0) --s.n_phase[visit];
            }
            if (e == 0) {
                s.ooc_error = w.n_act;
                if (!prefill && g == 0) out_n_miss[0] = 0;
            }
            __syncthreads();
            continue;
        }

        if (e == 0) {
            s.misses += w.n_miss;
            if (prefill) {
                s.prefill_misses += w.n_miss;
            } else {
                s.decode_bytes += int64_t(w.n_miss) * page_bytes;
            }
        }
        if (w.act_mask[e]) {
            int page = layer * EXPERTS + e;
            if (eviction_mode == EV_UNIFIED_LFU) s.lfu_cnt[page] += 1;
            if (s.slot_of[page] >= 0) s.last_access[page] = s.step;
        }
        __syncthreads();

        if (w.n_miss > 0) {
            const int eff_res = (eviction_mode == EV_PER_LAYER_LRU) ? int(s.layer_res[layer]) : s.resident_count;
            int need_evict = (eff_res + w.n_miss) - eff_cap;
            if (e == 0 && eff_res < eff_cap) {
                int nf = 0;
                for (int sl = sl_lo; sl < sl_hi && nf < w.n_miss; ++sl) {
                    if (s.occupant[sl] < 0) w.victim_slots[nf++] = int16_t(sl);
                }
                w.n_free = nf;
            }
            __syncthreads();

            if (need_evict > 0) {
                const bool fast_kfl = (!prefill && eviction_mode == EV_MARKOV && lam > 0.0 && vrel_mode == 1);
                for (int sl = e; sl < capacity; sl += EXPERTS) {
                    w.cand_taken[sl] = 1;
                    if (sl >= sl_lo && sl < sl_hi) {
                        int p = s.occupant[sl];
                        if (p >= 0) {
                            int pl = p / EXPERTS, pe = p % EXPERTS;
                            if (!(pl == layer && w.act_mask[pe])) {
                                double va = 0.0;
                                if (eviction_mode == EV_MARKOV) {
                                    va = compute_VA(s, w.s_pow, visit, pl, pe);
                                } else if (eviction_mode == EV_UNIFIED_LFU) {
                                    va = double(s.lfu_cnt[p]);
                                }
                                double eff_va = va;
                                if (fast_kfl && pl != layer && s.layer_res[pl] <= TOPK) {
                                    eff_va = w.s_pow[first_future_visit(visit, pl) - visit - 1];
                                }
                                w.cand_va[sl] = eff_va;
                                w.cand_tie[sl] = va;
                                w.cand_last[sl] = s.last_access[p];
                                w.cand_page[sl] = int16_t(p);
                                w.cand_taken[sl] = 0;
                            }
                        }
                    }
                }
                __syncthreads();

                // Fast incremental V1_kfloor: rank ONLY layers with TOPK < layer_res[pl] < TOPK + need_evict
                if (fast_kfl) {
                    if (e < 32) {
                        const bool need_rank = (e < LAYERS) && (e != layer)
                                            && (s.layer_res[e] > TOPK)
                                            && (s.layer_res[e] < TOPK + need_evict);
                        if (__any_sync(0xffffffffu, need_rank)) {
                            if (need_rank) {
                                int pl = e;
                                int top_sl[TOPK];
                                int cnt = 0;
                                for (int sl = 0; sl < capacity; ++sl) {
                                    if (w.cand_taken[sl]) continue;
                                    if ((int(w.cand_page[sl]) / EXPERTS) != pl) continue;
                                    double tv = w.cand_tie[sl];
                                    int tl = w.cand_last[sl];
                                    int tp = int(w.cand_page[sl]);
                                    auto better_desc = [&](int other_sl) {
                                        if (tv != w.cand_tie[other_sl]) return tv > w.cand_tie[other_sl];
                                        if (tl != w.cand_last[other_sl]) return tl > w.cand_last[other_sl];
                                        return tp > int(w.cand_page[other_sl]);
                                    };
                                    if (cnt < TOPK) {
                                        int pos = cnt++;
                                        while (pos > 0 && better_desc(top_sl[pos - 1])) {
                                            top_sl[pos] = top_sl[pos - 1];
                                            --pos;
                                        }
                                        top_sl[pos] = sl;
                                    } else if (better_desc(top_sl[TOPK - 1])) {
                                        int pos = TOPK - 1;
                                        while (pos > 0 && better_desc(top_sl[pos - 1])) {
                                            top_sl[pos] = top_sl[pos - 1];
                                            --pos;
                                        }
                                        top_sl[pos] = sl;
                                    }
                                }
                                int fv = first_future_visit(visit, pl);
                                double cliff_val = w.s_pow[fv - visit - 1];
                                for (int r = 0; r < cnt; ++r) {
                                    w.cand_va[top_sl[r]] = cliff_val;
                                }
                            }
                        }
                    }
                    __syncthreads();
                } else if (!prefill && eviction_mode == 0 && lam > 0.0 && vrel_mode == 2) {
                    // Reference full-scan V1_kfloor (for bit-exact parity check against vrel_mode == 1)
                    if (e < LAYERS) {
                        int pl = e;
                        int n_pinned = (pl == layer) ? w.n_act : 0;
                        int protect = TOPK - n_pinned;
                        if (protect > 0) {
                            int top_sl[TOPK];
                            int cnt = 0;
                            for (int sl = 0; sl < capacity; ++sl) {
                                if (w.cand_taken[sl]) continue;
                                if ((int(w.cand_page[sl]) / EXPERTS) != pl) continue;
                                double tv = w.cand_tie[sl];
                                int tl = w.cand_last[sl];
                                int tp = int(w.cand_page[sl]);
                                auto better_desc = [&](int other_sl) {
                                    if (tv != w.cand_tie[other_sl]) return tv > w.cand_tie[other_sl];
                                    if (tl != w.cand_last[other_sl]) return tl > w.cand_last[other_sl];
                                    return tp > int(w.cand_page[other_sl]);
                                };
                                if (cnt < protect) {
                                    int pos = cnt++;
                                    while (pos > 0 && better_desc(top_sl[pos - 1])) {
                                        top_sl[pos] = top_sl[pos - 1];
                                        --pos;
                                    }
                                    top_sl[pos] = sl;
                                } else if (better_desc(top_sl[protect - 1])) {
                                    int pos = protect - 1;
                                    while (pos > 0 && better_desc(top_sl[pos - 1])) {
                                        top_sl[pos] = top_sl[pos - 1];
                                        --pos;
                                    }
                                    top_sl[pos] = sl;
                                }
                            }
                            int fv = first_future_visit(visit, pl);
                            double cliff_val = w.s_pow[fv - visit - 1];
                            for (int r = 0; r < cnt; ++r) {
                                w.cand_va[top_sl[r]] = cliff_val;
                            }
                        }
                    }
                    __syncthreads();
                }

                for (int ev = 0; ev < need_evict; ++ev) {
                    double best_v = 1e300, best_t = 1e300;
                    int best_l = 0x7fffffff, best_p = -1, best_sl = -1;
                    for (int sl = e; sl < capacity; sl += EXPERTS) {
                        if (!w.cand_taken[sl]) {
                            double v = w.cand_va[sl];
                            double tv = w.cand_tie[sl];
                            int la = w.cand_last[sl];
                            int pa = int(w.cand_page[sl]);
                            if (best_sl < 0 || cand_better(v, tv, la, pa, best_v, best_t, best_l, best_p)) {
                                best_v = v; best_t = tv; best_l = la; best_p = pa; best_sl = sl;
                            }
                        }
                    }
                    w.red_idx[e] = best_sl;
                    __syncthreads();

                    for (int offset = 64; offset > 0; offset >>= 1) {
                        if (e < offset) {
                            int sa = w.red_idx[e], sb = w.red_idx[e + offset];
                            if (sb >= 0) {
                                if (sa < 0 || cand_better(
                                        w.cand_va[sb], w.cand_tie[sb], w.cand_last[sb], int(w.cand_page[sb]),
                                        w.cand_va[sa], w.cand_tie[sa], w.cand_last[sa], int(w.cand_page[sa]))) {
                                    w.red_idx[e] = sb;
                                }
                            }
                        }
                        __syncthreads();
                    }

                    if (e == 0) {
                        int sl = w.red_idx[0];
                        if (sl >= 0) {
                            int old_p = int(w.cand_page[sl]);
                            w.cand_taken[sl] = 1;
                            s.slot_of[old_p] = -1;
                            s.occupant[sl] = -1;
                            s.resident_count--;
                            s.layer_res[old_p / EXPERTS]--;
                            w.victim_slots[w.n_free++] = int16_t(sl);
                            w.n_evicted++;
                        }
                    }
                    __syncthreads();
                }
            }

            if (e == 0) {
                int loaded = 0;
                for (int i = 0; i < w.n_miss && i < w.n_free; ++i) {
                    int me = int(w.miss_list[i]);
                    int page = layer * EXPERTS + me;
                    int sl = int(w.victim_slots[i]);
                    s.occupant[sl] = page;
                    s.slot_of[page] = sl;
                    s.last_access[page] = s.step;
                    s.resident_count++;
                    s.layer_res[layer]++;
                    if (!prefill && g == 0) {
                        out_actions[2 * loaded] = me;
                        out_actions[2 * loaded + 1] = sl;
                    }
                    loaded++;
                }
                if (!prefill && g == 0) out_n_miss[0] = loaded;
            }
            __syncthreads();
        }

        // Write physical slot indices for decode GEMM (-1 preserved for skipped experts)
        if (!prefill) {
            for (int idx = e; idx < w.batch * TOPK; idx += EXPERTS) {
                int b = idx / TOPK, k = idx % TOPK;
                int se = w.sel[b][k];
                out_slots[w.rows[b] * TOPK + k] = (se >= 0) ? s.slot_of[layer * EXPERTS + se] : -1;
            }
        }

        if (e == 0) {
            s.elig_sum += w.n_elig;
            s.evict_sum += w.n_evicted;
            s.step++;
        }
        __syncthreads();
    }
}

__global__ void copy_pages_kernel(
    const DevField* __restrict__ fields,
    int num_fields,
    const int32_t* __restrict__ actions,
    const int32_t* __restrict__ d_n_miss
) {
    const int n_miss = *d_n_miss;
    if (n_miss <= 0) return;

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride_t = gridDim.x * blockDim.x;

    for (int f = 0; f < num_fields; ++f) {
        const char* hbase = fields[f].host_base;
        char* dbase = fields[f].dev_base;
        const int64_t hstride = fields[f].host_stride;
        const int64_t dstride = fields[f].dev_stride;
        const int64_t nbytes = fields[f].bytes;

        const uintptr_t align_mask =
            reinterpret_cast<uintptr_t>(hbase) |
            reinterpret_cast<uintptr_t>(dbase) |
            static_cast<uintptr_t>(hstride) |
            static_cast<uintptr_t>(dstride);

        if (nbytes >= 16 && (align_mask & 15) == 0) {
            const int64_t nvec = nbytes >> 4;
            const int64_t rem_off = nvec << 4;
            for (int m = 0; m < n_miss; ++m) {
                const int expert = actions[2 * m];
                const int slot = actions[2 * m + 1];
                const uint4* __restrict__ src = reinterpret_cast<const uint4*>(hbase + expert * hstride);
                uint4* __restrict__ dst = reinterpret_cast<uint4*>(dbase + slot * dstride);
                for (int64_t i = tid; i < nvec; i += stride_t) {
                    dst[i] = __ldg(src + i);
                }
                if (rem_off < nbytes) {
                    const char* sb = hbase + expert * hstride + rem_off;
                    char* db = dbase + slot * dstride + rem_off;
                    for (int64_t i = tid; i < (nbytes - rem_off); i += stride_t) {
                        db[i] = sb[i];
                    }
                }
            }
        } else if (nbytes >= 4 && (align_mask & 3) == 0) {
            const int64_t nwords = nbytes >> 2;
            const int64_t rem_off = nwords << 2;
            for (int m = 0; m < n_miss; ++m) {
                const int expert = actions[2 * m];
                const int slot = actions[2 * m + 1];
                const uint32_t* __restrict__ src = reinterpret_cast<const uint32_t*>(hbase + expert * hstride);
                uint32_t* __restrict__ dst = reinterpret_cast<uint32_t*>(dbase + slot * dstride);
                for (int64_t i = tid; i < nwords; i += stride_t) {
                    dst[i] = __ldg(src + i);
                }
                if (rem_off < nbytes) {
                    const char* sb = hbase + expert * hstride + rem_off;
                    char* db = dbase + slot * dstride + rem_off;
                    for (int64_t i = tid; i < (nbytes - rem_off); i += stride_t) {
                        db[i] = sb[i];
                    }
                }
            }
        } else {
            for (int m = 0; m < n_miss; ++m) {
                const int expert = actions[2 * m];
                const int slot = actions[2 * m + 1];
                const char* sb = hbase + expert * hstride;
                char* db = dbase + slot * dstride;
                for (int64_t i = tid; i < nbytes; i += stride_t) {
                    db[i] = sb[i];
                }
            }
        }
    }
}

__global__ void planner_snapshot_kernel(const unsigned char* state_bytes, int32_t* locations, int64_t* counters) {
    int g = blockIdx.x;
    int e = threadIdx.x;
    const NextGroupState& s = reinterpret_cast<const NextGroupState*>(state_bytes)[g];
    for (int p = e; p < PAGES; p += EXPERTS) locations[g * PAGES + p] = s.slot_of[p];
    if (e == 0) {
        counters[g * 5 + 0] = s.misses;
        counters[g * 5 + 1] = s.prefill_misses;
        counters[g * 5 + 2] = s.step;
        counters[g * 5 + 3] = s.decode_bytes;
        counters[g * 5 + 4] = s.ooc_error;
    }
}

}  // namespace

int64_t state_bytes() { return sizeof(NextGroupState); }

int64_t get_dev_ptr(int64_t host_ptr) {
    void* dev_p = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(&dev_p, reinterpret_cast<void*>(host_ptr), 0);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return -int64_t(err);
    }
    return reinterpret_cast<int64_t>(dev_p);
}

void check_state(const torch::Tensor& state) {
    TORCH_CHECK(state.is_cuda() && state.is_contiguous() && state.scalar_type() == torch::kUInt8
                && state.dim() == 2 && state.size(0) > 0 && state.size(1) == int64_t(sizeof(NextGroupState)),
                "expected packed CUDA planner state");
}

void init(torch::Tensor state) {
    check_state(state);
    c10::cuda::CUDAGuard guard(state.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    C10_CUDA_CHECK(cudaMemsetAsync(state.data_ptr(), 0, state.numel(), stream));
    planner_init_kernel<<<state.size(0), EXPERTS, 0, stream>>>(state.data_ptr<unsigned char>(), int(state.size(0)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void visit_and_copy(
    torch::Tensor state,
    torch::Tensor metadata,
    torch::Tensor packet,
    torch::Tensor out_selected,
    torch::Tensor out_slots,
    torch::Tensor out_actions,
    torch::Tensor out_n_miss,
    torch::Tensor field_buf,
    int num_fields,
    int visit, int capacity, int per_layer_c,
    double lam, double w_j, double mocce_bonus,
    int eviction_mode, int selector_mode, int vrel_mode,
    int logits_or_mass_offset, int64_t page_bytes,
    int is_prefill_only, int do_copy, int copy_blocks
) {
    TORCH_CHECK(visit >= 0 && visit < VISITS, "visit out of range [0, 47]");
    TORCH_CHECK(capacity >= TOPK && capacity <= MAX_CAP, "capacity must be in [8, 1024]");
    TORCH_CHECK(eviction_mode != EV_PER_LAYER_LRU || (per_layer_c >= TOPK && capacity % per_layer_c == 0),
                "EV_PER_LAYER_LRU requires per_layer_c >= 8 dividing capacity");
    check_state(state);
    for (const auto& buffer : {metadata, packet, out_selected, out_slots, out_actions, out_n_miss, field_buf}) {
        TORCH_CHECK(buffer.device() == state.device() && buffer.is_contiguous(), "invalid planner buffer");
    }
    TORCH_CHECK(!do_copy || (state.size(0) == 1 && copy_blocks > 0 && num_fields >= 0
                && field_buf.numel() * field_buf.element_size() >= size_t(num_fields) * sizeof(DevField)),
                "invalid copy descriptors or group count");
    if (eviction_mode == EV_PER_LAYER_LRU) {
        const int layer = visit < 6 ? visit : (visit < 42 ? 6 + (visit - 6) % 12 : visit - 24);
        const int local = capacity == 4 * per_layer_c && layer >= 20 ? layer - 20 : layer;
        TORCH_CHECK(local < capacity / per_layer_c, "layer outside per-layer bank");
    }
    TORCH_CHECK(metadata.dim() == 2 && metadata.size(0) >= state.size(0) && metadata.size(1) == 2 * MAX_B, "invalid metadata shape");
    TORCH_CHECK(packet.dim() == 2 && packet.size(1) >= TOPK, "invalid packet shape");
    TORCH_CHECK(out_selected.numel() >= packet.size(0) * TOPK, "out_selected buffer too small");
    TORCH_CHECK(out_slots.numel() >= packet.size(0) * TOPK, "out_slots buffer too small");
    TORCH_CHECK(out_actions.numel() >= 2 * EXPERTS, "out_actions buffer too small");
    TORCH_CHECK(out_n_miss.numel() >= 1, "out_n_miss buffer too small");
    if (!is_prefill_only && lam > 0.0) {
        TORCH_CHECK(packet.size(1) >= TOPK + EXPERTS, "decode packet stride too small");
        if (selector_mode == SEL_MOCCE || selector_mode == SEL_DROP_MISS || selector_mode == SEL_ADAPMOE) {
            TORCH_CHECK(logits_or_mass_offset >= TOPK + EXPERTS && logits_or_mass_offset + EXPERTS <= packet.size(1),
                        "logits_offset out of packet bounds");
        } else if (selector_mode == SEL_OEA_STD || selector_mode == SEL_OEA_CACHE) {
            TORCH_CHECK(logits_or_mass_offset >= TOPK + EXPERTS && logits_or_mass_offset + TOPK <= packet.size(1),
                        "OEA mass_offset out of packet bounds");
        }
    }
    c10::cuda::CUDAGuard guard(state.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    // Packed groups cannot synchronize slot initialization across blocks.
    if (!is_prefill_only && state.size(0) > 1) {
        C10_CUDA_CHECK(cudaMemsetAsync(out_slots.data_ptr<int32_t>(), 0xff,
                                      packet.size(0) * TOPK * sizeof(int32_t), stream));
    }
    planner_visit_kernel<<<state.size(0), EXPERTS, 0, stream>>>(
        state.data_ptr<unsigned char>(),
        metadata.data_ptr<int32_t>(),
        packet.data_ptr<float>(),
        int(packet.size(0)), int(packet.size(1)),
        out_selected.data_ptr<int32_t>(),
        out_slots.data_ptr<int32_t>(),
        out_actions.data_ptr<int32_t>(),
        out_n_miss.data_ptr<int32_t>(),
        visit, capacity, per_layer_c, lam, w_j, mocce_bonus,
        eviction_mode, selector_mode, vrel_mode,
        logits_or_mass_offset, page_bytes, is_prefill_only
    );
    if (do_copy && num_fields > 0) {
        const DevField* fp = reinterpret_cast<const DevField*>(field_buf.data_ptr());
        copy_pages_kernel<<<copy_blocks, 256, 0, stream>>>(
            fp, num_fields,
            out_actions.data_ptr<int32_t>(),
            out_n_miss.data_ptr<int32_t>()
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inspect(torch::Tensor state, torch::Tensor locations, torch::Tensor counters) {
    check_state(state);
    TORCH_CHECK(locations.device() == state.device() && counters.device() == state.device()
                && locations.is_contiguous() && counters.is_contiguous(), "invalid snapshot buffers");
    TORCH_CHECK(locations.numel() >= state.size(0) * PAGES, "locations buffer too small");
    TORCH_CHECK(counters.dim() == 2 && counters.size(0) >= state.size(0) && counters.size(1) == 5,
                "counters tensor must have shape [G, 5]");
    c10::cuda::CUDAGuard guard(state.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    planner_snapshot_kernel<<<state.size(0), EXPERTS, 0, stream>>>(
        state.data_ptr<unsigned char>(), locations.data_ptr<int32_t>(), counters.data_ptr<int64_t>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("state_bytes", &state_bytes);
    m.def("get_dev_ptr", &get_dev_ptr);
    m.def("init", &init);
    m.def("visit_and_copy", &visit_and_copy);
    m.def("inspect", &inspect);
}
