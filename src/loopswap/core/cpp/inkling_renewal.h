// Unified Inkling paging. Included by inkling_cache.cpp for both replay and CUDA dispatch.
#include <tuple>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

namespace renewal {
constexpr int visits = 48, layers = 24, experts = 128, pages = layers * experts, top = 8;
constexpr int graph_max_batch = 4, max_batch = 5, max_active = max_batch * top;
constexpr int ranks = 3, age_bins = 513;
constexpr int eat_horizon = 8, eat_neighbors = 8;
constexpr uint8_t skipped = 255;
enum Policy { periodic, belady, lru, lfu, b1ms, infinity, rhac };

constexpr int layer_of(int j) {
    return j < 18 ? j : j < 30 ? j - 12 : j - 24;
}
constexpr int phase_of(int j) {
    return j < 18 || j >= 42 ? 0 : j < 30 ? 1 : 2;
}
constexpr bool rolling(int j) { return j >= 18 && j < 41 && j != 29; }
constexpr int turn_offset = 136, roll_offset = turn_offset + 12 * experts;

using Row = std::array<double, experts>;
using IntRow = std::array<int, experts>;

void facility_location(int batch, const float* scores, int stride, bool* active,
                       double price, uint8_t* selected) {
    int count = 0;
    int best[max_batch][top];
    for (int b = 0; b < batch; ++b) std::fill_n(best[b], top, -1);
    auto update = [&](int e) {
        for (int b = 0; b < batch; ++b) {
            const float* row = scores + b*stride;
            int* ids = best[b];
            int k = top-1;
            auto better = [&](int other) {
                return other < 0 || row[e] > row[other] || (row[e] == row[other] && e < other);
            };
            if (!better(ids[k])) continue;
            for (; k > 0 && better(ids[k-1]); --k) ids[k] = ids[k-1];
            ids[k] = e;
        }
    };
    for (int e = 0; e < experts; ++e) if (active[e]) {
        update(e);
        ++count;
    }
    while (count < experts) {
        int winner = -1;
        const bool fill = count < top;
        double largest = fill ? -std::numeric_limits<double>::infinity() : price;
        double tau[max_batch];
        for (int b = 0; b < batch; ++b)
            tau[b] = fill ? 0. : scores[b*stride+best[b][top-1]];
        for (int e = 0; e < experts; ++e) {
            if (active[e]) continue;
            double gain = 0.;
            for (int b = 0; b < batch; ++b) {
                const double margin = double(scores[b*stride+e])-tau[b];
                gain += fill ? margin : std::max(0., margin);
            }
            if (gain > largest) {
                largest = gain;
                winner = e;
            }
        }
        if (winner < 0) break;
        active[winner] = true;
        update(winner);
        ++count;
    }
    for (int b = 0; b < batch; ++b)
        std::copy_n(best[b], top, selected+b*top);
}

double odds(double p, double ratio) { return p * ratio / (1 - p + p * ratio); }

double value(double a, double s, double b, double q, double cycle) {
    if (cycle == 1 && q == 1) return a;
    return a + s * cycle * b / (1 - cycle * q);
}

struct Calibration {
    int exposures = 0, pending_exposures = 0;
    IntRow hits{}, pending_hits{};
    Row ratios{};

    void advance() {
        exposures += pending_exposures;
        pending_exposures = 0;
        for (int r = 0; r < experts; ++r) {
            hits[r] += pending_hits[r];
            ratios[r] = 15 * (hits[r] + 1. / 16) / (exposures - hits[r] + 15. / 16);
        }
        pending_hits.fill(0);
    }
};

// Sort 128 exact (score, expert) keys. A bitonic network avoids data-dependent branches.
#ifdef __AVX512F__
template<int Width, int Stride>
inline __attribute__((always_inline)) void sort_rank_stage(__m512i* v) {
    constexpr int lanes = 8;
    constexpr __mmask8 high[lanes] = {0, 0xaa, 0xcc, 0, 0xf0};
    if constexpr (Stride < lanes) {
        const auto perm = _mm512_setr_epi64(0^Stride, 1^Stride, 2^Stride, 3^Stride,
                                            4^Stride, 5^Stride, 6^Stride, 7^Stride);
        #pragma GCC unroll 16
        for (int b = 0; b < experts/lanes; ++b) {
            const auto partner = _mm512_permutexvar_epi64(perm, v[b]);
            const auto low = _mm512_min_epu64(v[b], partner);
            const auto upper = _mm512_max_epu64(v[b], partner);
            const auto descending = Width < lanes ? high[Width] : (b*lanes & Width) ? 0xff : 0;
            v[b] = _mm512_mask_blend_epi64(high[Stride]^descending, low, upper);
        }
    } else {
        #pragma GCC unroll 16
        for (int b = 0; b < experts/lanes; ++b) {
            const int partner = b ^ (Stride/lanes);
            if (partner < b) continue;
            const auto low = _mm512_min_epu64(v[b], v[partner]);
            const auto upper = _mm512_max_epu64(v[b], v[partner]);
            const bool descending = (b*lanes & Width) != 0;
            v[b] = descending ? upper : low;
            v[partner] = descending ? low : upper;
        }
    }
    if constexpr (Stride > 1) sort_rank_stage<Width, Stride/2>(v);
    else if constexpr (Width < experts) sort_rank_stage<Width*2, Width>(v);
}

void sort_rank_keys(std::array<uint64_t, experts>& keys) {
    constexpr int lanes = 8, blocks = experts/lanes;
    __m512i v[blocks];
    for (int b = 0; b < blocks; ++b) v[b] = _mm512_loadu_si512(keys.data()+b*lanes);
    sort_rank_stage<2, 1>(v);
    for (int b = 0; b < blocks; ++b) _mm512_storeu_si512(keys.data()+b*lanes, v[b]);
}
#endif

IntRow rank_scores(const float* scores) {
    std::array<uint64_t, experts> order;
    IntRow rank;
    for (int e = 0; e < experts; ++e) {
        uint32_t bits;
        std::memcpy(&bits, scores+e, sizeof(bits));
        if (bits == 0x80000000u) bits = 0;
        // Sort finite float scores descending and break ties by ascending expert ID.
        const uint32_t ascending = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
        order[e] = uint64_t(~ascending)*experts + e;
    }
#ifdef __AVX512F__
    sort_rank_keys(order);
#else
    std::sort(order.begin(), order.end());
#endif
    for (int r = 0; r < experts; ++r) rank[order[r]%experts] = r;
    return rank;
}

struct Phase {
    Row context{}, hazard{};
    IntRow turn{}, roll{};
    std::array<std::vector<int>, experts> history;
    bool has_turn = false, has_roll = false;
};

struct StreamState {
    std::array<Phase, visits> states{};
    std::array<std::array<Calibration, 2>, 2> calibrations{};
};

struct Staged {
    int page = -1, slot = -1;
};

struct Victim {
    double value;
    int last, page, slot;

    bool operator<(const Victim& other) const {
        return std::tie(value, last, page, slot) < std::tie(other.value, other.last, other.page, other.slot);
    }
};

struct Residents {
    IntRow experts{}, index{};
    int count = 0;

    void add(int expert) {
        index[expert] = count;
        experts[count++] = expert;
    }

    void remove(int expert) {
        const int pos = index[expert], moved = experts[--count];
        experts[pos] = moved;
        index[moved] = pos;
    }
};

struct Pool {
    const int capacity, reserve;
    const double *prior, *transition, *age_ratio;
    const Policy policy;
    int eviction_override = 0;
    double ema_prior = double(top)/experts;
    std::vector<std::array<double, 513>> ema_age;
    std::vector<std::array<int, experts>> ema_last;
    const uint8_t* correlation_ids;
    const float* correlation_weights;
    const bool oracle;
    const float* core_priority = nullptr;
    std::array<int, pages> counts{};
    std::array<std::array<double, 4>, pages> binary{};
    std::array<double, pages> priority{};
    Row next_probability{};
    int step = 0;
    int next_unused = 0;
    int64_t main_misses = 0, copies = 0, issued = 0, used = 0, total_active_union = 0;
    int64_t core_first_union = 0, core_p2_union = 0, core_p3_union = 0;
    int64_t core_3pass_union = 0, full_48_union = 0, union_steps = 0;
    std::array<std::array<uint64_t, 2>, layers> step_layer_mask{};
    std::array<std::array<uint64_t, 2>, 12> core_3pass_mask{};
    double normalization = 1;
    std::vector<double> harmonic{0};
    std::array<Phase, visits> states;
    std::vector<StreamState> streams;
    std::array<std::array<int, ranks>, layers> schedule{};
    std::array<int, layers> nphases{};
    std::array<int, pages> location, last, future{};
    std::array<Residents, layers> resident;
    std::vector<int> occupants;
    std::array<Staged, 4> ring{};

    Pool(int total, int staging, const double* m, const double* trans, const double* age,
         Policy method, const uint8_t* neighbors, const float* weights)
        : capacity(total - staging), reserve(staging), prior(m), transition(trans), age_ratio(age),
          policy(method), correlation_ids(neighbors), correlation_weights(weights), oracle(method == belady) {
        location.fill(-1);
        last.fill(-1);
        occupants.assign(total, -1);
        streams.resize(1);
        for (int i = 0; i < reserve; ++i) ring[i].slot = capacity + i;
        for (int j = 0; j < visits; ++j) {
            int l = layer_of(j);
            schedule[l][nphases[l]++] = j;
            if (policy == periodic) {
                std::copy_n(prior + j * experts, experts, states[j].context.begin());
                std::copy_n(prior + j * experts, experts, streams[0].states[j].context.begin());
            }
        }
    }

    void ensure_streams(int batch) {
        if (batch <= int(streams.size())) return;
        const int old = int(streams.size());
        streams.resize(batch);
        if (policy == periodic) {
            for (int b = old; b < batch; ++b) {
                for (int j = 0; j < visits; ++j) {
                    std::copy_n(prior + j * experts, experts, streams[b].states[j].context.begin());
                    streams[b].states[j].hazard = streams[b].states[j].context;
                }
            }
        }
    }

    void forecast_stream(StreamState& st, int dst, const float* scores, bool is_roll) {
        auto& state = st.states[dst];
        auto& table = st.calibrations[is_roll][phase_of(dst) - 1];
        auto& rank = is_roll ? state.roll : state.turn;
        rank = rank_scores(scores);
        for (int e = 0; e < experts; ++e)
            state.hazard[e] = odds(state.context[e], table.ratios[rank[e]]);
        (is_roll ? state.has_roll : state.has_turn) = true;
    }

    void observe_stream(int b, int j, const uint8_t* active, const float* scores, const float* turn,
                        const float* roll, const float* delayed, int size) {
        auto& st = streams[b];
        const int token = step / visits, phase = phase_of(j), layer = layer_of(j);
        if (!j) {
            for (auto& pass : st.calibrations) for (auto& table : pass) table.advance();
            for (auto& state : st.states) {
                state.hazard = state.context;
                state.has_turn = state.has_roll = false;
            }
        }

        if (turn) {
            for (int i = 0; i < 12; ++i) forecast_stream(st, j+i, turn+i*experts, false);
            if (delayed) forecast_stream(st, j, delayed, true);
        }

        auto& state = st.states[j];
        for (int type = 0; type < 2; ++type) {
            // The delayed L6 forecast has its own eligibility and shares no calibration exposures.
            if (!(type ? state.has_roll && layer != 6 : state.has_turn)) continue;
            auto& cal = st.calibrations[type][phase-1];
            const auto& rank = type ? state.roll : state.turn;
            ++cal.pending_exposures;
            for (int k = 0; k < size; ++k) ++cal.pending_hits[rank[active[k]]];
        }

        for (int k = 0; k < size; ++k) state.history[active[k]].push_back(token);
        for (int e = 0; e < experts; ++e) {
            const auto& history = state.history[e];
            const int age = history.empty() ? age_bins - 1 : std::min(age_bins - 2, token-history.back());
            double q = prior[j*experts+e];
            for (int t : history) q += harmonic[token-t+1];
            state.context[e] = odds(q/normalization, age_ratio[j*age_bins+age]);
        }

        if (phase + 1 < nphases[layer]) {
            const auto rank = rank_scores(scores);
            for (int p = phase+1; p < nphases[layer]; ++p) {
                auto& dest = st.states[schedule[layer][p]];
                if (dest.has_turn || dest.has_roll) continue;
                const auto* ratio = transition + (j*ranks+p)*experts;
                for (int e = 0; e < experts; ++e)
                    dest.hazard[e] = odds(dest.context[e], ratio[rank[e]]);
            }
        }
        if (roll) forecast_stream(st, j+1, roll, true);
    }

    void combine_union(int batch, int j, bool has_turn, bool has_roll) {
        if (batch == 1) {
            const auto& src = streams[0].states;
            if (!j) {
                for (int u = 0; u < visits; ++u) {
                    states[u].context = src[u].context;
                    states[u].hazard = src[u].hazard;
                }
                return;
            }
            states[j].context = src[j].context;
            states[j].hazard = src[j].hazard;
            if (has_turn) {
                for (int i = 0; i < 12; ++i) states[j+i].hazard = src[j+i].hazard;
            }
            const int phase = phase_of(j), layer = layer_of(j);
            for (int p = phase + 1; p < nphases[layer]; ++p) {
                const int u = schedule[layer][p];
                states[u].hazard = src[u].hazard;
            }
            if (has_roll) states[j+1].hazard = src[j+1].hazard;
            return;
        }
        auto merge_context = [&](int u) {
            for (int e = 0; e < experts; ++e) {
                double miss = 1.0;
                for (int b = 0; b < batch; ++b) miss *= (1.0 - streams[b].states[u].context[e]);
                states[u].context[e] = 1.0 - miss;
            }
        };
        auto merge_hazard = [&](int u) {
            for (int e = 0; e < experts; ++e) {
                double miss = 1.0;
                for (int b = 0; b < batch; ++b) miss *= (1.0 - streams[b].states[u].hazard[e]);
                states[u].hazard[e] = 1.0 - miss;
            }
        };
        if (!j) {
            for (int u = 0; u < visits; ++u) {
                merge_context(u);
                merge_hazard(u);
            }
            return;
        }
        merge_context(j);
        merge_hazard(j);
        if (has_turn) {
            for (int i = 0; i < 12; ++i) merge_hazard(j + i);
        }
        const int phase = phase_of(j), layer = layer_of(j);
        for (int p = phase + 1; p < nphases[layer]; ++p) merge_hazard(schedule[layer][p]);
        if (has_roll) merge_hazard(j + 1);
    }

    void update_eat(int base, const uint8_t* active, int size) {
        // EAT stores the exponentially decayed activation frequency of each physical expert.
        constexpr double decay = .9892280131939755;  // 64 physical visits per half-life.
        for (int e = 0; e < experts; ++e) binary[base+e][0] *= decay;
        for (int k = 0; k < size; ++k) binary[base+active[k]][0] += 1-decay;
    }

    void observe_baseline(int j, const uint8_t* active, int size) {
        const int base = layer_of(j)*experts;
        if (policy == lfu)
            for (int k = 0; k < size; ++k) ++counts[base+active[k]];
        if (policy == b1ms) {
            constexpr double rates[] = {.5, .125, .03125, .0078125};
            for (int e = 0; e < experts; ++e) {
                const int page = base+e;
                double sum = 0;
                for (int i = 0; i < 4; ++i) {
                    auto& value = binary[page][i];
                    value += rates[i]*((last[page] == step)-value);
                    sum += value;
                }
                priority[page] = sum/4;
            }
        }
        if (policy != infinity) return;
        update_eat(base, active, size);
        for (int p = 0; p < pages; ++p) priority[p] = binary[p][0];
        for (int h = 0; h < eat_horizon; ++h) {
            Row correlated{};
            for (int k = 0; k < size; ++k) {
                const int row = ((j*eat_horizon+h)*experts+active[k])*eat_neighbors;
                for (int i = 0; i < eat_neighbors; ++i)
                    correlated[correlation_ids[row+i]] += correlation_weights[row+i]/size;
            }
            const int dest = layer_of((j+h+1)%visits)*experts;
            for (int e = 0; e < experts; ++e) {
                const double probability = .5*(binary[dest+e][0]+correlated[e]);
                priority[dest+e] += probability;
                if (h == 0) next_probability[e] = probability;
            }
        }
    }

    bool can_stage(int j) const {
        return reserve && (policy != periodic || rolling(j));
    }

    template<int N>
    void priorities(int layer, int j, const double* pow, Row& result) const {
        const auto& visits_for_layer = schedule[layer];
        std::array<const double*, N> context, hazard;
        std::array<double, N> discount;
        int next_phase = 0;
        for (int k = 0; k < N; ++k) {
            const int u = visits_for_layer[k];
            context[k] = states[u].context.data();
            hazard[k] = states[u].hazard.data();
            discount[k] = pow[u];
            next_phase += u <= j;
        }
        const double cycle = pow[visits];
        const auto& held = resident[layer];
        for (int i = 0; i < held.count; ++i) {
            const int e = held.experts[i];
            double a = 0, s = 1, b = 0, q = 1;
            for (int k = 0; k < N; ++k) {
                b += discount[k] * q * context[k][e];
                q *= 1-context[k][e];
                if (k >= next_phase) {
                    a += discount[k] * s * hazard[k][e];
                    s *= 1-hazard[k][e];
                }
            }
            // This scan runs only after a miss, so the repeat discount is strictly below one.
            const double denom = 1.0 - cycle * q;
            result[i] = denom <= 1e-15 ? a : a + s * cycle * b / denom;
        }
    }

    void find_victims(int j, int misses, std::array<Victim, max_active>& candidates) {
        const int empty = std::min(misses, capacity-next_unused);
        for (int k = 0; k < empty; ++k)
            candidates[k] = {-std::numeric_limits<double>::infinity(), -1, -1, next_unused++};
        if (empty == misses) return;

        auto first = candidates.begin()+empty;
        auto end = candidates.begin()+misses;
        std::fill(first, end, Victim{std::numeric_limits<double>::infinity(), -1, -1, -1});
        auto consider = [&](int page, int slot, double priority) {
            const Victim v{priority, last[page], page, slot};
            if (v < *first) {
                std::pop_heap(first, end);
                end[-1] = v;
                std::push_heap(first, end);
            }
        };
        if (eviction_override == 1 || eviction_override == 3 || eviction_override == 5 || (policy != periodic && eviction_override != 2)) {
            for (int slot = 0; slot < int(occupants.size()); ++slot) {
                const int page = occupants[slot];
                if (page < 0 || last[page] == step) continue;
                double score = priority[page];
                if (oracle) score = -future[page];
                if (policy == lfu || eviction_override == 5) score = counts[page];
                if (policy == rhac) score = core_priority[page];
                if (eviction_override == 1) score = 0.;
                if (eviction_override == 3) {
                    int distance = visits;
                    for (int d = 1; d <= visits; ++d)
                        if (layer_of((j+d)%visits) == page/experts) { distance = d; break; }
                    score = -distance;
                }
                consider(page, slot, score);
            }
        } else {
            double pow[visits+1]{1};
            const double mean_active = double(total_active_union) / (step + 1);
            const double denom = std::max(1.0, double(capacity) - mean_active);
            const double rho = std::exp(-(double(main_misses) / (step + 1)) / denom);
            for (int i = 1; i <= visits; ++i) pow[i] = pow[i-1]*rho;
            for (int layer = 0; layer < layers; ++layer) {
                const auto& held = resident[layer];
                if (!held.count) continue;
                Row values;
                if (nphases[layer] == 1) priorities<1>(layer, j, pow, values);
                else priorities<3>(layer, j, pow, values);
                const int base = layer*experts;
                int i = 0;
#ifdef __AVX512F__
                for (; i+8 <= held.count; i += 8) {
                    const auto threshold = _mm512_set1_pd(first->value);
                    const auto priorities = _mm512_loadu_pd(values.data()+i);
                    unsigned mask = _mm512_cmp_pd_mask(priorities, threshold, _CMP_LE_OQ);
                    while (mask) {
                        const int pos = i+__builtin_ctz(mask);
                        const int page = base+held.experts[pos];
                        if (last[page] != step) consider(page, location[page], values[pos]);
                        mask &= mask - 1;
                    }
                }
#endif
                for (; i < held.count; ++i) {
                    if (values[i] > first->value) continue;
                    const int page = base+held.experts[i];
                    if (last[page] != step) consider(page, location[page], values[i]);
                }
            }
        }
        std::sort_heap(first, end);
    }

    int demand_batch(int j, int batch, const uint8_t* ids, const float* scores, int score_stride,
                     const float* turn, int turn_stride, const float* roll, int roll_stride,
                     const float* delayed, int delayed_stride, const int* next,
                     int* actions, int* slots, int& matched) {
        if (batch < 1 || batch > max_batch) return -1;
        ensure_streams(batch);
        const int base = layer_of(j)*experts;
        std::array<bool, experts> seen{};
        uint8_t unique_active[max_active];
        uint8_t per_token[max_batch][top];
        int per_token_size[max_batch]{};
        uint8_t first_active[max_batch]{};
        bool has_active[max_batch]{};
        int u = 0, misses = 0;
        matched = 0;
        for (int b = 0; b < batch; ++b) {
            for (int k = 0; k < top; ++k) {
                const uint8_t e = ids[b*top + k];
                if (e == skipped) continue;
                if (!has_active[b]) {
                    first_active[b] = e;
                    has_active[b] = true;
                }
                per_token[b][per_token_size[b]++] = e;
                if (!seen[e]) {
                    seen[e] = true;
                    unique_active[u++] = e;
                    const int page = base + e;
                    misses += location[page] < 0;
                    last[page] = step;
                    if (eviction_override == 5) ++counts[page];
                    if (oracle) future[page] = next[b*top + k];
                }
            }
        }
        if (u > capacity) return -1;
        main_misses += misses;
        total_active_union += u;
        if (j == 0) {
            for (auto& m : step_layer_mask) m = {0, 0};
            for (auto& m : core_3pass_mask) m = {0, 0};
        }
        const int cur_layer = layer_of(j);
        for (int i = 0; i < u; ++i) {
            const uint8_t e = unique_active[i];
            const int word = e >> 6;
            const uint64_t bit = uint64_t(1) << (e & 63);
            if ((step_layer_mask[cur_layer][word] & bit) == 0) {
                step_layer_mask[cur_layer][word] |= bit;
                ++full_48_union;
            }
            if (j >= 6 && j < 42) {
                const int pass_idx = (j - 6) / 12;
                if (pass_idx == 0) ++core_first_union;
                else if (pass_idx == 1) ++core_p2_union;
                else ++core_p3_union;
                const int cl = cur_layer - 6;
                if ((core_3pass_mask[cl][word] & bit) == 0) {
                    core_3pass_mask[cl][word] |= bit;
                    ++core_3pass_union;
                }
            }
        }
        if (j == visits - 1) ++union_steps;
        if (eviction_override == 4 || ((eviction_override == 1 || eviction_override == 5) && !ema_age.empty())) {
            // Online per-visit activation EMA; no offline renewal or lookahead prior.
            bool active[experts]{};
            for (int i = 0; i < u; ++i) active[unique_active[i]] = true;
            const int token = step / visits;
            std::array<int, 513> exposures{}, hits{};
            for (int e = 0; e < experts; ++e) {
                int age = std::min(512, token - ema_last[j][e]);
                ++exposures[age];
                hits[age] += active[e];
                if (active[e]) ema_last[j][e] = token;
                states[j].context[e] = .95 * states[j].context[e] + .05 * active[e];
            }
            for (int age = 0; age <= 512; ++age)
                if (exposures[age]) ema_age[j][age] = .95 * ema_age[j][age] + .05 * double(hits[age])/exposures[age];
            for (int e = 0; e < experts; ++e) {
                int age = std::min(512, token + 1 - ema_last[j][e]);
                states[j].hazard[e] = std::clamp(states[j].context[e] * ema_age[j][age] / ema_prior, 0., 1.);
            }
        } else if (policy == periodic) {
            const int token = step / visits;
            if (!j) {
                harmonic.push_back(1. / (token + 1));
                normalization += harmonic.back();
            }
            for (int b = 0; b < batch; ++b) {
                observe_stream(b, j, per_token[b],
                               scores ? scores + b * score_stride : nullptr,
                               turn ? turn + b * turn_stride : nullptr,
                               roll ? roll + b * roll_stride : nullptr,
                               delayed ? delayed + b * delayed_stride : nullptr,
                               per_token_size[b]);
            }
            combine_union(batch, j, turn != nullptr, roll != nullptr);
        } else {
            observe_baseline(j, unique_active, u);
        }

        std::array<Victim, max_active> candidates;
        if (misses) find_victims(j, misses, candidates);

        int count = 0, victim = 0;
        for (int i = 0; i < u; ++i) {
            const uint8_t e = unique_active[i];
            const int page = base + e;
            if (location[page] < 0) {
                const auto v = candidates[victim++];
                if (v.page >= 0) {
                    location[v.page] = -1;
                    resident[v.page/experts].remove(v.page%experts);
                }
                int slot = v.slot;
                for (int r = 0; r < reserve; ++r) {
                    if (ring[r].page != page) continue;
                    std::swap(slot, ring[r].slot);
                    ring[r].page = -1;
                    occupants[v.slot] = -2;
                    matched |= 1 << r;
                    break;
                }
                if (slot == v.slot) {
                    actions[2*count] = e;
                    actions[2*count+1] = slot;
                    ++count;
                }
                occupants[slot] = page;
                location[page] = slot;
                resident[page/experts].add(e);
            }
        }
        for (int b = 0; b < batch; ++b) {
            const int first_slot = has_active[b] ? location[base + first_active[b]] : -1;
            for (int k = 0; k < top; ++k) {
                const uint8_t e = ids[b*top + k];
                slots[b*top + k] = (e == skipped) ? first_slot : location[base + e];
            }
        }
        for (int r = 0; r < reserve; ++r) ring[r].page = -1;
        copies += count;
        for (int r = 0; r < reserve; ++r) used += (matched >> r) & 1;
        ++step;
        return count;
    }

    int demand(int j, const uint8_t* ids, const float* scores, const float* turn, const float* roll,
               const float* delayed, const int* next, int* actions, int* slots, int& matched) {
        return demand_batch(j, 1, ids, scores, 0, turn, 0, roll, 0, delayed, 0, next, actions, slots, matched);
    }

    int plan_batch(int j, int batch, const float* packet, int stride, double facility_price,
                   const int* next, uint8_t* selected, int* actions, int* slots, int& matched) {
        if (batch < 1 || batch > max_batch) return -1;
        if (facility_price >= 0.) {
            std::array<bool, experts> active{};
            const auto& held = resident[layer_of(j)];
            for (int i = 0; i < held.count; ++i) active[held.experts[i]] = true;
            facility_location(batch, packet+top, stride, active.data(), facility_price, selected);
        } else {
            for (int b = 0; b < batch; ++b)
                std::copy_n(packet+b*stride, top, selected+b*top);
        }
        const bool turn = policy == periodic && (j == 18 || j == 30);
        const bool roll = policy == periodic && rolling(j);
        return demand_batch(j, batch, selected, packet+top, stride,
                            turn ? packet+turn_offset : nullptr, stride,
                            roll ? packet+turn_offset : nullptr, stride,
                            turn ? packet+roll_offset : nullptr, stride,
                            next, actions, slots, matched);
    }

    int stage(int j, double page_time, double slack, int* plan) {
        if (!can_stage(j)) return 0;
        const int next = (j+1)%visits, layer = layer_of(next), base = layer*experts;
        const auto probability = [&](int e) {
            if (policy == rhac) return double(core_priority[base+e])/nphases[layer];
            if (policy == infinity) return next_probability[e];
            return states[next].hazard[e];
        };
        int count = 0;
        for (; count < reserve && slack > 0; ++count, slack -= page_time) {
            int best = -1;
            for (int e = 0; e < experts; ++e) {
                if (location[base+e] >= 0 || (best >= 0 && probability(e) <= probability(best))) continue;
                bool pending = false;
                for (int r = 0; r < count; ++r) pending |= ring[r].page == base+e;
                if (!pending) best = e;
            }
            if (best < 0 || probability(best)*page_time <= std::max(0., page_time-slack)) break;
            ring[count].page = base+best;
            plan[2*count] = best;
            plan[2*count+1] = ring[count].slot;
        }
        issued += count;
        return count;
    }

    void visibility(int layer, float* out) const {
        for (int e = 0; e < experts; ++e) out[e] = location[layer*experts+e] >= 0;
    }
};
}

extern "C" void renewal_facility_location(int batch, const float* scores, bool* active,
                                         double price, uint8_t* selected) {
    renewal::facility_location(batch, scores, renewal::experts, active, price, selected);
}
extern "C" int renewal_plan_batch(renewal::Pool* pool, int j, int batch, const float* packet,
                                 int stride, double facility_price, uint8_t* selected) {
    int actions[2*renewal::max_active], slots[renewal::max_active], matched;
    return pool->plan_batch(j, batch, packet, stride, facility_price, nullptr,
                            selected, actions, slots, matched);
}
extern "C" int renewal_independent_facility(renewal::Pool* const* pools, int j, int batch,
                                           const float* packet, int stride, double price,
                                           uint8_t* selected) {
    int copies = 0;
    for (int b = 0; b < batch; ++b) {
        const int count = renewal_plan_batch(pools[b], j, 1, packet+b*stride, stride, price,
                                           selected+b*renewal::top);
        if (count < 0) return count;
        copies += count;
    }
    return copies;
}

extern "C" renewal::Pool* renewal_new(int capacity, int ring, const double* prior,
                                  const double* transitions, const double* ages, int method,
                                  const uint8_t* neighbors, const float* weights) {
    auto* pool = new renewal::Pool(capacity, ring, prior, transitions, ages,
                                 static_cast<renewal::Policy>(method), neighbors, weights);
    for (int i = capacity-ring; i < capacity; ++i) pool->occupants[i] = -2;
    return pool;
}
extern "C" void renewal_seed_eat(renewal::Pool* pool, int tokens, const uint8_t* ids) {
    for (int t = 0; t < tokens; ++t)
        for (int j = 0; j < renewal::visits; ++j, ids += renewal::top)
            pool->update_eat(renewal::layer_of(j)*renewal::experts, ids, renewal::top);
}
extern "C" void renewal_set_priority(renewal::Pool* pool, const float* priority) {
    pool->core_priority = priority;
}
extern "C" void renewal_delete(renewal::Pool* pool) { delete pool; }
extern "C" void renewal_stats(const renewal::Pool* pool, int64_t* stats) {
    stats[0] = pool->copies;
    stats[1] = pool->issued;
    stats[2] = pool->issued-pool->used;
    stats[3] = pool->main_misses;
}
extern "C" void renewal_union_stats(const renewal::Pool* pool, int64_t* out) {
    out[0] = pool->total_active_union;
    out[1] = pool->core_first_union;
    out[2] = pool->core_p2_union;
    out[3] = pool->core_p3_union;
    out[4] = pool->core_3pass_union;
    out[5] = pool->full_48_union;
    out[6] = pool->union_steps;
}
extern "C" double renewal_value(double a, double s, double b, double q, double cycle) {
    return renewal::value(a,s,b,q,cycle);
}
extern "C" int renewal_demand(renewal::Pool* pool, int j, const uint8_t* ids, const float* scores,
                            const float* turn, const float* roll, const float* delayed, const int* next,
                            int* actions, int* slots) {
    int matched;
    return pool->demand(j,ids,scores,turn,roll,delayed,next,actions,slots,matched);
}
extern "C" int renewal_demand_batch(renewal::Pool* pool, int j, int batch, const uint8_t* ids,
                                  const float* scores, int score_stride, const float* turn, int turn_stride,
                                  const float* roll, int roll_stride, const float* delayed, int delayed_stride,
                                  const int* next, int* actions, int* slots) {
    int matched;
    return pool->demand_batch(j, batch, ids, scores, score_stride, turn, turn_stride,
                              roll, roll_stride, delayed, delayed_stride, next, actions, slots, matched);
}
extern "C" int renewal_stage(renewal::Pool* pool, int j, double page, double slack, int* actions) {
    return pool->stage(j,page,slack,actions);
}
extern "C" void renewal_visible(const renewal::Pool* pool, int layer, float* out) {
    pool->visibility(layer,out);
}
extern "C" void renewal_replay(renewal::Pool* pool, int n, const uint8_t* ids, const float* scores,
        const float* turn, const float* roll, const int* next, double page_ns, double compute_ns,
        int64_t* out) {
    double now = 0, dma = 0;
    std::array<double,4> stage_end{};
    for (int t = 0; t < n; ++t) for (int j = 0; j < renewal::visits; ++j) {
        int step = t*renewal::visits+j, actions[16], slots[8], matched;
        const bool new_turn = j == 18 || j == 30;
        const auto* turn_scores = turn && new_turn ? turn+(t*24+j-18)*renewal::experts : nullptr;
        const auto* roll_scores = roll && renewal::rolling(j) ? roll+(t*24+j+1-18)*renewal::experts : nullptr;
        const auto* delayed = roll && new_turn ? roll+(t*24+j-18)*renewal::experts : nullptr;
        int m = pool->demand(j, ids+step*8, scores ? scores+step*renewal::experts : nullptr,
                             turn_scores, roll_scores, delayed, next ? next+step*8 : nullptr,
                             actions, slots, matched);
        if (m) {
            dma = std::max(dma, now)+m*page_ns;
            now = dma;
        } else {
            for (int r = 0; r < pool->reserve; ++r)
                if (matched & (1 << r)) now = std::max(now, stage_end[r]);
        }
        const double start = std::max(now, dma);
        now += compute_ns;
        const int count = step+1 < n*renewal::visits ? pool->stage(j, page_ns, now-start, actions) : 0;
        for (int r = 0; r < count; ++r) stage_end[r] = start+(r+1)*page_ns;
        if (count) dma = stage_end[count-1];
    }
    renewal_stats(pool, out);
    out[4] = std::llround(now-n*renewal::visits*compute_ns);
}

extern "C" void renewal_replay_batch(renewal::Pool* pool, int n, int batch, const uint8_t* ids, const float* scores,
        const float* turn, const float* roll, const int* next, double page_ns, double compute_ns,
        int64_t* out) {
    double now = 0, dma = 0;
    std::array<double, 4> stage_end{};
    const int b8 = batch * renewal::top;
    const int bE = batch * renewal::experts;
    for (int t = 0; t < n; ++t) for (int j = 0; j < renewal::visits; ++j) {
        int step = t * renewal::visits + j, actions[2 * renewal::max_active], slots[renewal::max_active], matched;
        const bool new_turn = j == 18 || j == 30;
        const auto* turn_scores = turn && new_turn ? turn + (t * batch * 24 + (j - 18)) * renewal::experts : nullptr;
        const auto* roll_scores = roll && renewal::rolling(j) ? roll + (t * batch * 24 + (j + 1 - 18)) * renewal::experts : nullptr;
        const auto* delayed = roll && new_turn ? roll + (t * batch * 24 + (j - 18)) * renewal::experts : nullptr;
        int m = pool->demand_batch(
            j, batch, ids + step * b8,
            scores ? scores + step * bE : nullptr, renewal::experts,
            turn_scores, 24 * renewal::experts,
            roll_scores, 24 * renewal::experts,
            delayed, 24 * renewal::experts,
            next ? next + step * b8 : nullptr,
            actions, slots, matched);
        if (m < 0) return;
        if (m) {
            dma = std::max(dma, now) + m * page_ns;
            now = dma;
        } else {
            for (int r = 0; r < pool->reserve; ++r)
                if (matched & (1 << r)) now = std::max(now, stage_end[r]);
        }
        const double start = std::max(now, dma);
        now += compute_ns;
        const int count = step + 1 < n * renewal::visits ? pool->stage(j, page_ns, now - start, actions) : 0;
        for (int r = 0; r < count; ++r) stage_end[r] = start + (r + 1) * page_ns;
        if (count) dma = stage_end[count - 1];
    }
    renewal_stats(pool, out);
    out[4] = std::llround(now - n * renewal::visits * compute_ns);
}

extern "C" void renewal_batch_step(renewal::Pool* const* pools, int batch, int j, const float* packet,
                                 int stride) {
    for (int i = 0; i < batch; ++i, packet += stride) {
        uint8_t active[8];
        for (int k = 0; k < 8; ++k) active[k] = static_cast<uint8_t>(packet[k]);
        int actions[16], slots[8], matched;
        const bool turn = j == 18 || j == 30;
        pools[i]->demand(j, active, packet+8, turn ? packet+renewal::turn_offset : nullptr,
                          renewal::rolling(j) ? packet+renewal::turn_offset : nullptr,
                          turn ? packet+renewal::roll_offset : nullptr, nullptr, actions,slots,matched);
    }
}
extern "C" int64_t renewal_batch_copies(renewal::Pool* const* pools, int batch) {
    int64_t copies = 0;
    for (int i = 0; i < batch; ++i) copies += pools[i]->copies;
    return copies;
}
extern "C" void renewal_batch_copies_each(renewal::Pool* const* pools, int batch, int64_t* out) {
    for (int i = 0; i < batch; ++i) out[i] = pools[i]->copies;
}
extern "C" void renewal_batch_visible(renewal::Pool* const* pools, int batch, int l, float* visible) {
    for (int i = 0; i < batch; ++i) pools[i]->visibility(l,visible+i*renewal::experts);
}
