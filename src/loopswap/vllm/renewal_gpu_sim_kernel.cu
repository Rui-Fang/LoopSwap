// GPU-only resident simulator. Physical paging continues to use cache_bridge.cpp.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cassert>
#include <climits>
#include <cstdint>
#include <type_traits>
#include "gpu_sim_math.cuh"

namespace {
constexpr int E = 128, V = 48, L = 24, K = 8, B = 4, P = L * E;
constexpr int payload = 62, chunk_bytes = 128;
struct HistoryChunk {
    int next;
    uint16_t time[payload];
};
static_assert(sizeof(HistoryChunk) == chunk_bytes);

// Each 128-thread tile has its own barrier; barrier zero belongs to the CTA.
__device__ void tile_sync(int b = 0) {
    asm volatile("bar.sync %0, 128;" :: "r"(b+1) : "memory");
}

struct Victim {
    double priority;
    int last, expert;
};
__device__ bool earlier(Victim a, Victim b) {
    return a.priority < b.priority || (a.priority == b.priority &&
        (a.last < b.last || (a.last == b.last && a.expert < b.expert)));
}
struct Calibration {
    int exposures, pending_exposures, hits[E], pending[E];
    double ratios[E];
};
struct Group {
    int step, next_unused, virtual_token, rhac_token;
    int64_t misses, union_size, prefill_misses;
    double normalization;
    int location[P], last[P], occupants[P];
    double context[B][V][E], hazard[B][V][E];
    double united_context[V][E], united_hazard[V][E];
    int turn[B][V][E], roll[B][V][E];
    unsigned char flags[B][V];
    Calibration cal[B][2][2];
    int head[B][V][E], tail[B][V][E], tail_pos[B][V][E];
    int history_last[B][V][E], events[B][V][E], chunks[B][V];
    double frequency[P], recent[P], ema[P], age[P], scores[P];
    unsigned char current[P], window[32][P], pending[P];
    double priority[P];
};
struct Scratch {
    int rows[B], batch, ids[B][K], unique[32], count, misses;
    int chosen[32], active[E], best[B][K], distance[L];
    double values[E], powers[V + 1], extrema[8];
    float adjusted[B][E], rank_scores[B][E];
    int order[B][E];
    Victim victims[512];
};
__device__ int layer_of(int j) { return j < 18 ? j : j < 30 ? j - 12 : j - 24; }
__device__ int phase_of(int j) { return j < 18 || j >= 42 ? 0 : j < 30 ? 1 : 2; }
__device__ int phases(int l) { return l >= 6 && l < 18 ? 3 : 1; }
__device__ int visit_of(int l, int p) { return l < 18 ? l + 12*p : l + 24; }
__device__ double odds(double p, double r) { return p*r / (1-p+p*r); }
__device__ bool better(float a, int ai, float b, int bi) { return a > b || (a == b && ai < bi); }
__device__ int rank_of(const float* scores, int e) {
    int rank = 0;
    float target = scores[e];
    #pragma unroll 8
    for (int i = 0; i < E; ++i) rank += better(scores[i], i, target, e);
    return rank;
}
__device__ void insert(int* ids, const float* scores, int e) {
    int k = K-1;
    if (ids[k] >= 0 && !better(scores[e], e, scores[ids[k]], ids[k])) return;
    for (; k > 0 && (ids[k-1] < 0 || better(scores[e], e, scores[ids[k-1]], ids[k-1])); --k)
        ids[k] = ids[k-1];
    ids[k] = e;
}
__device__ void append_event(Group& s, HistoryChunk* bank, int b, int j, int e,
                             int chunks, int token) {
    if (s.head[b][j][e] < 0 || s.tail_pos[b][j][e] == payload) {
        int index = atomicAdd(&s.chunks[b][j], 1);
        assert(index < chunks);
        bank[index].next = -1;
        if (s.head[b][j][e] < 0) s.head[b][j][e] = index;
        else bank[s.tail[b][j][e]].next = index;
        s.tail[b][j][e] = index;
        s.tail_pos[b][j][e] = 0;
    }
    bank[s.tail[b][j][e]].time[s.tail_pos[b][j][e]++] = token;
    s.history_last[b][j][e] = token;
    ++s.events[b][j][e];
}

__device__ double renewal(const Group& s, const HistoryChunk* bank, int b, int j, int e,
                          int token, double q, const double* harmonic) {
    int remaining = s.events[b][j][e], chunk = s.head[b][j][e];
    while (remaining > 0) {
        int count = min(remaining, payload);
        const HistoryChunk& events = bank[chunk];
        int n = 0;
        for (; n+7 < count; n += 8) {
            // Preserve the original chronological binary64 addition order.
            #pragma unroll
            for (int offset = 0; offset < 8; ++offset)
                q += harmonic[token-events.time[n+offset]+1];
        }
        for (; n < count; ++n) q += harmonic[token-events.time[n]+1];
        remaining -= count;
        if (remaining) chunk = events.next;
    }
    return q;
}

__global__ void initialize(unsigned char* bytes, const double* prior, const double* initial_scores,
                           int groups) {
    int g = blockIdx.x, e = threadIdx.x;
    Group& s = reinterpret_cast<Group*>(bytes)[g];
    if (!e) s.normalization = 1.;
    for (int l = 0; l < L; ++l) {
        int p = l*E+e;
        s.location[p] = s.last[p] = s.occupants[p] = -1;
        s.scores[p] = initial_scores[p];
    }
    for (int j = 0; j < V; ++j) {
        s.united_context[j][e] = prior[j*E+e];
        for (int b = 0; b < B; ++b) {
            s.context[b][j][e] = prior[j*E+e];
            s.hazard[b][j][e] = b ? prior[j*E+e] : 0.;
            s.head[b][j][e] = s.tail[b][j][e] = s.history_last[b][j][e] = -1;
        }
    }
}

__device__ int staged_rank(Scratch& w, int b, const float* scores, int e) {
    float* buffer = w.rank_scores[b];
    buffer[e] = scores[e];
    tile_sync(b);
    int rank = rank_of(buffer, e);
    tile_sync(b);
    return rank;
}

__device__ void forecast(Group& s, Scratch& w, int b, int dst, const float* scores, bool rolling, int e) {
    int rank = staged_rank(w, b, scores, e);
    (rolling ? s.roll[b][dst][e] : s.turn[b][dst][e]) = rank;
    s.hazard[b][dst][e] = odds(s.context[b][dst][e], s.cal[b][rolling][phase_of(dst)-1].ratios[rank]);
    if (!e) s.flags[b][dst] |= rolling ? 2 : 1;
}

__device__ void observe(Group& s, Scratch& w, unsigned char* history, int chunks, int limit,
                        int j, const float* packet, int stride, int turn, int roll, int delayed,
                        const double* prior, const double* transition, const double* ages,
                        const double* harmonic) {
    int b = threadIdx.x/E, e = threadIdx.x%E, token = s.step/V, phase = phase_of(j), layer = layer_of(j);
    assert(token < limit);
    if (!j && !threadIdx.x) s.normalization += harmonic[token+1];
    __syncthreads();
    if (b < w.batch) {
        const float* data = packet+w.rows[b]*stride;
        if (!j) {
            for (int type = 0; type < 2; ++type) for (int pass = 0; pass < 2; ++pass) {
                auto& c = s.cal[b][type][pass];
                if (!e) { c.exposures += c.pending_exposures; c.pending_exposures = 0; }
                tile_sync(b);
                c.hits[e] += c.pending[e];
                c.pending[e] = 0;
                c.ratios[e] = 15*(c.hits[e]+1./16)/(c.exposures-c.hits[e]+15./16);
            }
            for (int u = 0; u < V; ++u) {
                s.hazard[b][u][e] = s.context[b][u][e];
                if (!e) s.flags[b][u] = 0;
            }
        }
        tile_sync(b);
        if (turn) {
            for (int i = 0; i < 12; ++i) forecast(s, w, b, j+i, data+turn+i*E, false, e);
            if (delayed) forecast(s, w, b, j, data+delayed, true, e);
        }
        tile_sync(b);
        if (!e) for (int type = 0; type < 2; ++type) {
            if (!(s.flags[b][j] & (type ? 2 : 1)) || (type && layer == 6)) continue;
            auto& c = s.cal[b][type][phase-1];
            ++c.pending_exposures;
            for (int k = 0; k < K; ++k) if (w.ids[b][k] >= 0) {
                int id = w.ids[b][k];
                ++c.pending[type ? s.roll[b][j][id] : s.turn[b][j][id]];
            }
        }
        auto* bank = reinterpret_cast<HistoryChunk*>(history)+(b*V+j)*chunks;
        for (int k = 0; k < K; ++k) if (w.ids[b][k] == e)
            append_event(s, bank, b, j, e, chunks, token);
        int age = s.events[b][j][e] ? min(511, token-s.history_last[b][j][e]) : 512;
        double q = renewal(s, bank, b, j, e, token, prior[j*E+e], harmonic);
        s.context[b][j][e] = odds(q/s.normalization, ages[j*513+age]);
        if (phase+1 < phases(layer)) {
            int rank = staged_rank(w, b, data+K, e);
            for (int p = phase+1; p < phases(layer); ++p) {
                int dst = visit_of(layer, p);
                if (!(s.flags[b][dst] & 3))
                    s.hazard[b][dst][e] = odds(s.context[b][dst][e], transition[(j*3+p)*E+rank]);
            }
        }
        if (roll) forecast(s, w, b, j+1, data+roll, true, e);
    }
    __syncthreads();
    if (b) return;
    for (int u = 0; u < V; ++u) {
        bool ctx = !j || u == j;
        bool haz = ctx || (turn && u >= j && u < j+12) || (roll && u == j+1);
        for (int p = phase+1; p < phases(layer); ++p) haz |= u == visit_of(layer, p);
        if (ctx || haz) {
            double c = 1., h = 1.;
            for (int b = 0; b < w.batch; ++b) {
                c *= 1.-s.context[b][u][e];
                h *= 1.-s.hazard[b][u][e];
            }
            if (ctx) s.united_context[u][e] = w.batch == 1 ? s.context[0][u][e] : 1.-c;
            if (haz) s.united_hazard[u][e] = w.batch == 1 ? s.hazard[0][u][e] : 1.-h;
        }
    }
}

__device__ void renewal_priorities(Group& s, Scratch& w, int j, int capacity) {
    int e = threadIdx.x;
    if (!e) {
        double active = double(s.union_size)/(s.step+1);
        double rho = exp(-(double(s.misses)/(s.step+1))/fmax(1., capacity-active));
        w.powers[0] = 1.;
        for (int u = 1; u <= V; ++u) w.powers[u] = w.powers[u-1]*rho;
    }
    tile_sync();
    for (int slot = e; slot < capacity; slot += E) {
        int expert = s.occupants[slot];
        if (expert < 0 || s.last[expert] == s.step) continue;
        int l = expert/E, id = expert%E;
        double a = 0, survival = 1, b = 0, q = 1;
        for (int p = 0; p < phases(l); ++p) {
            int u = visit_of(l, p);
            double c = s.united_context[u][id], h = s.united_hazard[u][id];
            b += w.powers[u]*q*c; q *= 1-c;
            if (u > j) { a += w.powers[u]*survival*h; survival *= 1-h; }
        }
        double denom = 1.-w.powers[V]*q;
        s.priority[expert] = denom <= 1.e-15 ? a : a+survival*w.powers[V]*b/denom;
    }
}

__device__ void cecar_values(Group& s, Scratch& w, int j, int capacity) {
    int e = threadIdx.x, l = layer_of(j);
    double steps = max(1, s.step), active = s.union_size/steps;
    double rho = exp(-(s.misses/steps)/fmax(1., capacity-active)), cycle = pow(rho, V);
    double a = 0, survival = 1, b = 0, q = 1;
    for (int p = 0; p < phases(l); ++p) {
        int u = visit_of(l, p);
        double c = s.united_context[u][e], h = s.united_hazard[u][e];
        if (!s.step) { c = 1.-pow(1.-c, w.batch); h = c; }
        double discount = pow(rho, u);
        b += discount*q*c; q *= 1-c;
        if (u > j) { a += discount*survival*h; survival *= 1-h; }
    }
    bool res = s.location[l*E+e] >= 0;
    w.values[e] = !res ? 0.0 : (cycle == 1 && q == 1 ? a : a+survival*cycle*b/(1-cycle*q));
    tile_sync();
    if (!e) {
        double maximum = 0.0;
        for (int i = 0; i < E; ++i)
            if (s.location[l*E+i] >= 0) maximum = fmax(maximum, w.values[i]);
        w.extrema[0] = maximum;
    }
    tile_sync();
    w.values[e] = !res ? 0.0 : (w.extrema[0] > 0.0 ? double(float(w.values[e]/w.extrema[0])) : 1.0);
}

__device__ void facility(Group& s, Scratch& w, const float* packet, int stride, int l, double price) {
    int e = threadIdx.x, lane = e%32, warp = e/32;
    w.active[e] = s.location[l*E+e] >= 0;
    unsigned int resident = __ballot_sync(0xffffffff, w.active[e]);
    if (!lane) w.chosen[warp] = __popc(resident);
    tile_sync();
    if (!e) w.count = w.chosen[0] + w.chosen[1] + w.chosen[2] + w.chosen[3];
    if (e < w.batch) {
        const float* score = packet+w.rows[e]*stride+K;
        for (int k = 0; k < K; ++k) w.best[e][k] = -1;
        for (int id = 0; id < E; ++id)
            if (w.active[id]) insert(w.best[e], score, id);
    }
    tile_sync();
    while (w.count < E) {
        bool fill = w.count < K;
        double gain = 0.;
        for (int b = 0; b < w.batch; ++b) {
            const float* score = packet+w.rows[b]*stride+K;
            double margin = double(score[e])-(fill ? 0. : score[w.best[b][K-1]]);
            gain += fill ? margin : fmax(0., margin);
        }
        double threshold = fill ? -INFINITY : price;
        int winner = !w.active[e] && gain > threshold ? e : E;
        if (winner == E) gain = threshold;
        for (int delta = 16; delta; delta /= 2) {
            double other = __shfl_down_sync(0xffffffff, gain, delta);
            int id = __shfl_down_sync(0xffffffff, winner, delta);
            if (other > gain || (other == gain && id < winner)) {
                gain = other;
                winner = id;
            }
        }
        if (!lane) {
            w.values[warp] = gain;
            w.chosen[warp] = winner;
        }
        tile_sync();
        if (!e) {
            winner = E;
            gain = threshold;
            for (int i = 0; i < E/32; ++i) {
                if (w.values[i] > gain) {
                    gain = w.values[i];
                    winner = w.chosen[i];
                }
            }
            w.chosen[0] = winner;
            if (winner < E) {
                w.active[winner] = 1;
                ++w.count;
            }
        }
        tile_sync();
        winner = w.chosen[0];
        if (winner == E) break;
        if (e < w.batch) insert(w.best[e], packet+w.rows[e]*stride+K, winner);
        tile_sync();
    }
    if (e < w.batch*K) w.ids[e/K][e%K] = w.best[e/K][e%K];
}

__device__ void refresh(Group& s, Scratch& w, int capacity) {
    // Refreshes are infrequent; deterministic serial ordering matches NumPy's stable sorts.
    if (threadIdx.x) return;
    for (int p = 0; p < P; ++p) s.priority[p] = 0.;
    for (int l = 0; l < L; ++l) for (int k = 0; k < K; ++k) {
        int best = -1;
        for (int e = 0; e < E; ++e) {
            int p = l*E+e;
            if (!s.priority[p] && (best < 0 || s.frequency[p] > s.frequency[best])) best = p;
        }
        s.priority[best] = 1.;
    }
    for (int k = L*K; k < capacity; ++k) {
        int best = -1;
        for (int p = 0; p < P; ++p)
            if (!s.priority[p] && (best < 0 || s.frequency[p] > s.frequency[best])) best = p;
        s.priority[best] = 1.;
    }
    for (int slot = 0; slot < capacity; ++slot) {
        int p = s.occupants[slot];
        if (p >= 0 && !s.priority[p]) { s.location[p] = -1; s.occupants[slot] = -1; }
    }
    for (int p = 0, slot = 0; p < P; ++p) {
        s.pending[p] = 0;
        if (!s.priority[p] || s.location[p] >= 0) continue;
        while (s.occupants[slot] >= 0) ++slot;
        s.location[p] = slot; s.occupants[slot] = p; s.pending[p] = 1;
    }
}

__device__ void rhac_observe(Group& s, Scratch& w, int l, const float* packet, int stride) {
    int e = threadIdx.x, p = l*E+e;
    float maximum = -INFINITY;
    for (int b = 0; b < w.batch; ++b) {
        const float* data = packet+w.rows[b]*stride;
        const int* ids = reinterpret_cast<const int*>(data);
        maximum = fmaxf(maximum, data[K+e]);
        for (int k = 0; k < K; ++k) if (ids[k] == e) s.current[p] = 1;
    }
    s.scores[p] = maximum;
}
__device__ void rhac_priorities(Group& s, Scratch& w, const int* quotas) {
    int e = threadIdx.x;
    for (int l = 0; l < L; ++l) {
        if (!e) {
            int occupancy = 0;
            for (int k = 0; k < 4; ++k) { w.extrema[k*2] = INFINITY; w.extrema[k*2+1] = -INFINITY; }
            for (int i = 0; i < E; ++i) {
                int p = l*E+i;
                occupancy += s.location[p] >= 0;
                double v[] = {s.recent[p]+s.current[p], s.ema[p], s.scores[p], s.age[p]};
                for (int k = 0; k < 4; ++k) {
                    w.extrema[k*2] = fmin(w.extrema[k*2], v[k]);
                    w.extrema[k*2+1] = fmax(w.extrema[k*2+1], v[k]);
                }
            }
            w.count = max(1, occupancy);
        }
        tile_sync();
        int p = l*E+e;
        double v[] = {s.recent[p]+s.current[p], s.ema[p], s.scores[p], s.age[p]};
        for (int k = 0; k < 4; ++k)
            v[k] = (v[k]-w.extrema[k*2])/fmax(w.extrema[k*2+1]-w.extrema[k*2], 1.e-12);
        s.priority[p] = float((v[0]+v[1]+v[2]-.25*v[3]+.25)*(double(quotas[l])/w.count));
        tile_sync();
    }
}
__device__ void rhac_end(Group& s) {
    int e = threadIdx.x, slot = s.rhac_token%32;
    for (int l = 0; l < L; ++l) {
        int p = l*E+e;
        s.recent[p] += s.current[p];
        if (s.rhac_token >= 32) s.recent[p] -= s.window[slot][p];
        s.window[slot][p] = s.current[p];
        s.ema[p] *= .9;
        s.ema[p] += (1.-.9)*s.current[p];
        s.age[p] = s.current[p] ? 0. : s.age[p]+1;
        s.current[p] = 0;
    }
    if (!e) ++s.rhac_token;
}

template<bool Track>
__device__ void select(Group& s, Scratch& w, int j, int policy, double price, double chi,
                       double spread, int capacity, const float* packet, int stride, int logits,
                       const float* bias) {
    int e = threadIdx.x, l = layer_of(j);
    if (policy == 1 && price > 0) { facility(s, w, packet, stride, l, price/chi); return; }
    if (!policy || (policy != 7 && price == 0)) return;
    if (Track && policy == 4) cecar_values(s, w, j, capacity);
    for (int b = 0; b < w.batch; ++b) {
        const float* data = packet+w.rows[b]*stride;
        const int* native = reinterpret_cast<const int*>(data);
        bool resident = s.location[l*E+e] >= 0;
        float score = data[K+e];
        if (policy == 2) score += float(price)*resident;
        if (policy == 3) {
            float z = data[logits+e];
            float gate_bias = bias ? bias[e] : data[K+e]-reference_exp(reference_logsig(z));
            score = reference_exp(reference_logsig(z+float(price*spread)*resident))+gate_bias;
        }
        if (Track && policy == 4 && resident) score += (float(price)*(data[K+native[0]]-data[K+native[7]]))*float(w.values[e]);
        if (policy == 7 && !resident) score = -INFINITY;
        w.adjusted[b][e] = score;
    }
    tile_sync();
    if (!Track && policy == 8) {
        for (int b = 0; b < w.batch; ++b) {
            int rank = rank_of(w.adjusted[b], e);
            w.order[b][rank] = e;
        }
        tile_sync();
    }
    if (e >= w.batch) return;
    {
        int b = e;
        const float* data = packet+w.rows[b]*stride;
        const int* native = reinterpret_cast<const int*>(data);
        if (policy == 5 || policy == 6) {
            float lp[K], maximum = -INFINITY;
            int strongest = 0;
            for (int k = 0; k < K; ++k) {
                lp[k] = reference_logsig(data[logits+native[k]]);
                if (lp[k] > maximum) { maximum = lp[k]; strongest = k; }
            }
            for (int k = 0; k < K; ++k)
                if (s.location[l*E+native[k]] < 0 && k != strongest &&
                    reference_exp(lp[k]-maximum) < float(policy == 6 ? price/chi : price)) w.ids[b][k] = -1;
        } else if (!Track && policy == 8) {
            const int* order = w.order[b];
            float boundary = data[K+order[K]];
            int eligible[K], candidates[E], n = 0, m = 0;
            for (int r = 0; r < E; ++r) {
                int id = order[r]; bool in_native = false;
                for (int k = 0; k < K; ++k) in_native |= native[k] == id;
                if (in_native && s.location[l*E+id] < 0 && boundary <= data[K+id] && data[K+id] <= float(1+price)*boundary)
                    eligible[n++] = id;
                if (!in_native && s.location[l*E+id] >= 0 && float(1-price)*boundary <= data[K+id] && data[K+id] <= boundary)
                    candidates[m++] = id;
            }
            for (int i = 0; i < min(n, m); ++i)
                for (int k = 0; k < K; ++k) if (native[k] == eligible[i]) w.ids[b][k] = candidates[i];
        } else {
            for (int k = 0; k < K; ++k) w.ids[b][k] = -1;
            for (int id = 0; id < E; ++id) insert(w.ids[b], w.adjusted[b], id);
        }
    }
}

__device__ void demand(Group& s, Scratch& w, int j, int capacity) {
    if (threadIdx.x) return;
    int l = layer_of(j);
    uint32_t seen[E/32] = {};
    w.count = w.misses = 0;
    for (int b = 0; b < w.batch; ++b) for (int k = 0; k < K; ++k) {
        int id = w.ids[b][k];
        if (id < 0) continue;
        uint32_t bit = uint32_t(1) << (id%32);
        if (seen[id/32] & bit) continue;
        seen[id/32] |= bit;
        w.unique[w.count++] = id;
        w.misses += s.location[l*E+id] < 0;
        s.last[l*E+id] = s.step;
    }
    s.misses += w.misses;
    s.union_size += w.count;
}
__device__ void admit(Group& s, Scratch& w, int j, int capacity) {
    int e = threadIdx.x;
    int empty = min(w.misses, capacity-s.next_unused);
    tile_sync();
    if (empty < w.misses && capacity <= 512) {
        int size = 32;
        while (size < capacity) size *= 2;
        for (int slot = e; slot < size; slot += E) {
            int p = slot < capacity ? s.occupants[slot] : -1;
            w.victims[slot] = p >= 0 && s.last[p] != s.step
                ? Victim{s.priority[p], s.last[p], p} : Victim{INFINITY, INT_MAX, INT_MAX};
        }
        tile_sync();
        for (int span = 2; span <= size; span *= 2) {
            for (int stride = span/2; stride; stride /= 2) {
                for (int pair = e; pair < size/2; pair += E) {
                    int lo = ((pair & ~(stride-1)) << 1) | (pair & (stride-1));
                    int hi = lo+stride;
                    Victim a = w.victims[lo], b = w.victims[hi];
                    if ((lo & span) ? earlier(a, b) : earlier(b, a)) {
                        w.victims[lo] = b;
                        w.victims[hi] = a;
                    }
                }
                tile_sync();
            }
        }
    }
    if (e) return;
    for (int k = 0; k < empty; ++k) w.chosen[k] = s.next_unused++;
    for (int k = empty; k < w.misses; ++k) {
        int best = -1;
        if (capacity <= 512) {
            best = w.victims[k-empty].expert;
        } else {
            for (int slot = 0; slot < capacity; ++slot) {
                int p = s.occupants[slot];
                if (p < 0 || s.last[p] == s.step) continue;
                if (best < 0 || earlier({s.priority[p], s.last[p], p},
                                       {s.priority[best], s.last[best], best})) best = p;
            }
        }
        assert(best >= 0 && best < P);
        w.chosen[k] = s.location[best];
        s.occupants[s.location[best]] = -1;
        s.location[best] = -1;
    }
    for (int k = 0, victim = 0; k < w.count; ++k) {
        int p = layer_of(j)*E+w.unique[k];
        if (s.location[p] >= 0) continue;
        int slot = w.chosen[victim++];
        s.location[p] = slot;
        s.occupants[slot] = p;
    }
    ++s.step;
}

// Metadata per group: four decode rows, four final-prefill rows, four [begin,end) spans.
template<bool Observe>
__global__ __launch_bounds__(Observe ? E*B : E) void visit(unsigned char* state, unsigned char* history, int chunks, int limit,
                      const int* metadata, const float* packet, int rows, int stride,
                      int* selected, const double* prior, const double* transition,
                      const double* ages, const double* harmonic, const int* quotas,
                      const float* bias, int j, int policy, double price, double chi,
                      double spread, int capacity, int refresh_interval, int eviction, int turn, int roll,
                      int delayed, int logits) {
    int g = blockIdx.x, e = threadIdx.x, l = layer_of(j);
    Group& s = reinterpret_cast<Group*>(state)[g];
    __shared__ Scratch w;
    const int* meta = metadata+g*16;
    for (int phase = 0; phase < 2; ++phase) {
        bool prefill = phase == 0;
        if (!e) {
            w.batch = 0;
            for (int b = 0; b < B; ++b) {
                int row = meta[(prefill ? 4 : 0)+b];
                if (row >= 0) { assert(row < rows); w.rows[w.batch++] = row; }
            }
        }
        __syncthreads();
        if (!w.batch) continue;
        if (e < w.batch*K) {
            int b = e/K, k = e%K;
            w.ids[b][k] = reinterpret_cast<const int*>(packet+w.rows[b]*stride)[k];
        }
        __syncthreads();
        if (!Observe && e < E && policy == 7) {
            if (prefill) {
                double count = 0;
                for (int b = 0; b < B; ++b) for (int r = meta[8+2*b]; r >= 0 && r < meta[9+2*b]; ++r) {
                    const int* ids = reinterpret_cast<const int*>(packet+r*stride);
                    for (int k = 0; k < K; ++k) count += ids[k] == e;
                }
                s.frequency[l*E+e] += count;
                tile_sync();
                if (j == V-1) {
                    refresh(s, w, capacity);
                    tile_sync();
                    for (int p = e; p < P; p += E) s.pending[p] = 0;
                }
            } else {
                if (!j && s.virtual_token && s.virtual_token%refresh_interval == 0) refresh(s, w, capacity);
                tile_sync();
                for (int b = 0; b < w.batch; ++b) for (int k = 0; k < K; ++k)
                    s.frequency[l*E+e] += w.ids[b][k] == e;
                select<Observe>(s, w, j, policy, price, chi, spread, capacity, packet, stride, logits, bias);
                tile_sync();
                if (!e) {
                    for (int i = 0; i < E; ++i) { s.misses += s.pending[l*E+i]; s.pending[l*E+i] = 0; }
                    if (j == V-1) ++s.virtual_token;
                }
            }
        } else if (e < E) {
            if (!Observe && policy == 8) rhac_observe(s, w, l, packet, stride);
            if (!prefill) select<Observe>(s, w, j, policy, price, chi, spread, capacity, packet, stride, logits, bias);
            tile_sync();
            demand(s, w, j, capacity);
            tile_sync();
        }
        if constexpr (Observe) {
            __syncthreads();
            unsigned char* hist = history + int64_t(g)*B*V*chunks*chunk_bytes;
            observe(s, w, hist, chunks, limit, j, packet, stride,
                        prefill ? 0 : turn, prefill ? 0 : roll, prefill ? 0 : delayed,
                        prior, transition, ages, harmonic);
            __syncthreads();
        }
        if (e < E && policy != 7) {
            // Save the active-union size: RHAC uses scratch.count for layer occupancy.
            int active = w.count;
            if (w.misses > capacity-s.next_unused) {
                if (eviction == 3) {
                    if (e < L) {
                        for (int d = 1; d <= V; ++d) {
                            if (layer_of((j+d)%V) == e) {
                                w.distance[e] = d;
                                break;
                            }
                        }
                    }
                    tile_sync();
                    for (int slot = e; slot < capacity; slot += E) {
                        int p = s.occupants[slot];
                        if (p >= 0) s.priority[p] = -w.distance[p/E];
                    }
                } else if (eviction != 1) {
                    if (!Observe && policy == 8) rhac_priorities(s, w, quotas);
                    else renewal_priorities(s, w, j, capacity);
                }
            }
            tile_sync();
            if (!e) w.count = active;
            tile_sync();
            admit(s, w, j, capacity);
            tile_sync();
            if (!Observe && policy == 8 && !prefill && j == V-1) rhac_end(s);
        }
        __syncthreads();
        if (!prefill && e < w.batch*K) selected[w.rows[e/K]*K+e%K] = w.ids[e/K][e%K];
        if (prefill && j == V-1 && !e) s.prefill_misses = s.misses;
        __syncthreads();
    }
}

__global__ void snapshot(const unsigned char* state, int* locations, int64_t* counters) {
    int g = blockIdx.x, e = threadIdx.x;
    const Group& s = reinterpret_cast<const Group*>(state)[g];
    for (int p = e; p < P; p += E) locations[g*P+p] = s.location[p];
    if (!e) {
        counters[g*3] = s.misses;
        counters[g*3+1] = s.prefill_misses;
        counters[g*3+2] = s.step;
    }
}
__global__ void math_probe_kernel(const float* input, float* output, int n) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    output[3*i] = reference_exp(input[i]);
    output[3*i+1] = reference_logsig(input[i]);
    output[3*i+2] = reference_exp(reference_logsig(input[i]));
}
}  // namespace

int64_t state_bytes() { return sizeof(Group); }
void init(torch::Tensor state, torch::Tensor prior, torch::Tensor scores) {
    c10::cuda::CUDAGuard guard(state.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    C10_CUDA_CHECK(cudaMemsetAsync(state.data_ptr(), 0, state.numel(), stream));
    initialize<<<state.size(0), E, 0, stream>>>(state.data_ptr<unsigned char>(),
        prior.data_ptr<double>(), scores.data_ptr<double>(), state.size(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void run(torch::Tensor state, torch::Tensor history, torch::Tensor metadata, torch::Tensor packet,
         torch::Tensor selected, torch::Tensor prior, torch::Tensor transition, torch::Tensor ages,
         torch::Tensor harmonic, torch::Tensor quotas, torch::Tensor bias, int j, int policy,
         double price, double chi, double spread, int capacity, int refresh_interval, int eviction,
         int turn, int roll, int delayed, int logits) {
    TORCH_CHECK(state.is_cuda() && packet.is_cuda() && metadata.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(j >= 0 && j < V && metadata.size(1) == 16, "Invalid visit metadata");
    c10::cuda::CUDAGuard guard(state.device());
    const bool observe = policy < 7 && (policy == 4 || (eviction != 1 && eviction != 3));
    const auto launch = [&](auto enabled) {
        constexpr bool track = decltype(enabled)::value;
        visit<track><<<state.size(0), track ? E*B : E, 0, c10::cuda::getCurrentCUDAStream()>>>(
            state.data_ptr<unsigned char>(), history.data_ptr<unsigned char>(), history.size(3),
            harmonic.numel()-1, metadata.data_ptr<int>(), packet.data_ptr<float>(), packet.size(0),
            packet.size(1), selected.data_ptr<int>(), prior.data_ptr<double>(), transition.data_ptr<double>(),
            ages.data_ptr<double>(), harmonic.data_ptr<double>(), quotas.data_ptr<int>(),
            bias.numel() ? bias.data_ptr<float>() : nullptr, j, policy, price, chi, spread, capacity,
            refresh_interval, eviction, turn, roll, delayed, logits);
    };
    if (observe) launch(std::true_type{});
    else launch(std::false_type{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void inspect(torch::Tensor state, torch::Tensor locations, torch::Tensor counters) {
    c10::cuda::CUDAGuard guard(state.device());
    snapshot<<<state.size(0), E, 0, c10::cuda::getCurrentCUDAStream()>>>(
        state.data_ptr<unsigned char>(), locations.data_ptr<int>(), counters.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
torch::Tensor math_probe(torch::Tensor input) {
    c10::cuda::CUDAGuard guard(input.device());
    auto output = torch::empty({input.numel(), int64_t(3)}, input.options());
    math_probe_kernel<<<(input.numel()+127)/128, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), input.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("state_bytes", &state_bytes);
    m.def("init", &init);
    m.def("run", &run);
    m.def("inspect", &inspect);
    m.def("math_probe", &math_probe);
}
