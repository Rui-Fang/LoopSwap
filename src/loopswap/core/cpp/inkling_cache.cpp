// Token-batched physical paging. Trace replay and CUDA dispatch call the same step.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <limits>

namespace {
constexpr int E = 128;
using Field = std::array<float,E>;

struct RouterField {
    int passes = 1;
    bool binary = false;
    float tau = 1.f, horizon = 1.f;
    float weights[3]{}, alpha[4]{}, logistic[2][2][2][5]{};
    Field prior, context_logit, temporal, latest{}, sum{}, velocity[2]{}, bank[4], demand{};

    void refresh(int e) {
        float p = std::clamp(prior[e], .00001f, .99999f);
        context_logit[e] = std::log(p / (1.f-p));
        temporal[e] = std::pow(1.f-prior[e], horizon);
    }

    void potential(int source, const float* roll, float* out) const {
        for (int e=0; e<E; ++e) {
            float no_hit = temporal[e];
            for (int q=source+1; !binary && q<passes; ++q) {
                bool native = roll && q==source+1;
                const auto& w = logistic[source][q-1][native];
                float z = w[0]+w[1]*velocity[q-1][e]+w[2]*latest[e]+w[3]*context_logit[e];
                if (native) z += w[4]*roll[e];
                no_hit *= 1.f-1.f/(1.f+std::exp(-z));
            }
            out[e] = 1.f-no_hit;
        }
    }

    void observe(int phase, const uint8_t* ids, const float* scores, const float* vel) {
        Field active{};
        float boundary = 0.f;
        if (binary) {
            for (int i=0; i<8; ++i)
                if (ids[i] < E) active[ids[i]]=1.f;
        } else {
            // Relaxed shell routing can change the selected IDs.
            Field sorted;
            std::copy_n(scores,E,sorted.begin());
            std::nth_element(sorted.begin(),sorted.begin()+E-8,sorted.end());
            boundary=sorted[E-8];
            if (!phase && passes==3)
                for (int q=0;q<2;++q) std::copy_n(vel+q*E,E,velocity[q].begin());
        }
        constexpr float rates[] = {.5f,.125f,.03125f,.0078125f};
        for (int e=0;e<E;++e) {
            latest[e]=scores[e]-boundary;
            float incidence=binary ? active[e] : 1.f/(1.f+std::exp(-latest[e]/tau));
            sum[e]+=weights[phase]*incidence;
            if (phase+1==passes) {
                prior[e]=0.f;
                for (int s=0;s<4;++s) {
                    bank[s][e]+=rates[s]*(sum[e]-bank[s][e]);
                    prior[e]+=alpha[s]*bank[s][e];
                }
                refresh(e);
                sum[e]=0.f;
            }
        }
        potential(phase,nullptr,demand.data());
    }

    void observe_batch(int phase, int batch_size, const float* packet, int stride) {
        Field active{};
        if (binary) {
            for (int b=0; b<batch_size; ++b) {
                const float* pkt = packet + b*stride;
                const float* scores = pkt + 8;
                for (int i=0; i<8; ++i) {
                    const uint8_t id = static_cast<uint8_t>(pkt[i]);
                    if (id < E) active[id] = 1.f;
                }
                for (int e=0; e<E; ++e)
                    latest[e] = b ? std::max(latest[e], scores[e]) : scores[e];
            }
        } else {
            const bool use_velocity = !phase && passes==3 && stride >= 136 + 2*E;
            for (int b=0; b<batch_size; ++b) {
                const float* pkt = packet + b*stride;
                const float* scores = pkt + 8;
                Field sorted;
                std::copy_n(scores, E, sorted.begin());
                std::nth_element(sorted.begin(), sorted.begin()+E-8, sorted.end());
                const float boundary = sorted[E-8];
                for (int e=0; e<E; ++e) {
                    const float margin = scores[e] - boundary;
                    const float inc = 1.f / (1.f + std::exp(-margin / tau));
                    latest[e] = b ? std::max(latest[e], margin) : margin;
                    active[e] = b ? std::max(active[e], inc) : inc;
                }
                if (use_velocity) {
                    for (int q=0; q<2; ++q) {
                        const float* vel = pkt + 136 + q*E;
                        if (!b) std::copy_n(vel, E, velocity[q].begin());
                        else for (int e=0; e<E; ++e) velocity[q][e] = std::max(velocity[q][e], vel[e]);
                    }
                }
            }
        }
        constexpr float rates[] = {.5f,.125f,.03125f,.0078125f};
        for (int e=0; e<E; ++e) {
            sum[e] += weights[phase] * active[e];
            if (phase+1==passes) {
                prior[e] = 0.f;
                for (int s=0; s<4; ++s) {
                    bank[s][e] += rates[s]*(sum[e] - bank[s][e]);
                    prior[e] += alpha[s]*bank[s][e];
                }
                refresh(e);
                sum[e] = 0.f;
            }
        }
        potential(phase, nullptr, demand.data());
    }
};

struct Cache {
    RouterField router;
    int capacity, visits = 0, clock = 0;
    std::array<int,E> slot, last{};
    std::array<float,E> rate{};
    std::array<bool,E> unused{};
    int demand = 0, prefetch = 0, waste = 0, size = 0;
    explicit Cache(int c): capacity(c) { slot.fill(-1); }

    void step(int policy, const uint8_t* ids, int k, const float* field,
              float cost, int* actions, int& count, int group_width=0, const int* quotas=nullptr) {
        std::array<bool,E> active{};
        count = 0;
        for (int j=0; j<k; ++j) if (ids[j] < E) active[ids[j]] = true;
        if (k) {
            ++visits;
            if (policy==1) {
                for (int e=0; e<E; ++e)
                    rate[e] = .9375f*rate[e] + .0625f*active[e];
            }
            // Simultaneous top-8; use ascending physical ID for LRU ties.
            for (int e=0; e<E; ++e) if (active[e]) {
                last[e] = ++clock;
                unused[e] = false;
            }
        }
        auto priority = [&](int e) {
            if (policy==0) return static_cast<float>(last[e]);
            if (policy==1) return rate[e];
            return field[e];
        };
        auto victim = [&]() {
            int v = -1;
            std::array<int,E> occupancy{};
            int incoming=0;
            if (quotas) {
                incoming=ids[0]/group_width;
                for (int e=0;e<E;++e) if (slot[e]>=0) ++occupancy[e/group_width];
            }
            for (int e=0;e<E;++e) {
                if (slot[e]<0 || active[e]) continue;
                if (quotas) {
                    int g=e/group_width;
                    // An incoming page can reclaim its layer's loan or replace its own page.
                    if (occupancy[incoming]>=quotas[incoming] ? g!=incoming : occupancy[g]<=quotas[g])
                        continue;
                }
                if (v<0 || priority(e)<priority(v)) v=e;
            }
            return v;
        };
        auto load = [&](int e, int v) {
            if (v < 0 && size >= capacity) return;
            int index;
            if (v<0) index = size++;
            else {
                waste += unused[v];
                unused[v] = false;
                index = slot[v];
                slot[v] = -1;
            }
            slot[e] = index;
            unused[e] = !k;
            actions[2*count] = e;
            actions[2*count+1] = index;
            ++count;
        };
        if (k) {
            for (int e=0; e<E; ++e) if (active[e] && slot[e]<0) {
                ++demand;
                load(e,size==capacity ? victim() : -1);
            }
        } else if (size<E) {
            int best=-1;
            for (int e=0; e<E; ++e)
                if (slot[e]<0 && (best<0 || field[e]>field[best])) best=e;
            int v = size==capacity ? victim() : -1;
            if (field[best] - (v<0 ? 0.f : field[v]) > cost) {
                ++prefetch;
                load(best,v);
            }
        }
    }
};
}

extern "C" {
void* cache_new(int c) { return new Cache(c); }
void field_config(Cache* c,int passes,int binary,float tau,float horizon,const float* weights,
                  const float* alpha,const float* logistic) {
    auto& f=c->router;
    f.passes=passes;
    f.binary=binary;
    f.tau=tau;
    f.horizon=horizon;
    std::copy_n(weights,passes,f.weights);
    std::copy_n(alpha,4,f.alpha);
    std::memcpy(f.logistic,logistic,sizeof(f.logistic));
    f.prior.fill(8.f/E);
    for (auto& b:f.bank) b=f.prior;
    for (int e=0;e<E;++e) f.refresh(e);
}
void field_observe(Cache* c,int phase,const uint8_t* ids,const float* scores,const float* vel,float* out) {
    c->router.observe(phase,ids,scores,vel);
    std::copy_n(c->router.demand.data(),E,out);
}
void field_pre(Cache* c,int phase,const float* roll,float* out) {
    if (roll) c->router.potential(phase-1,roll,out);
    else std::copy_n(c->router.demand.data(),E,out);
}
void cache_delete(Cache* c) { delete c; }
int cache_step(Cache* c,int policy,const uint8_t* ids,int k,const float* field,float cost,int* actions,int* slots) {
    int count;
    c->step(policy,ids,k,field,cost,actions,count);
    int first_slot = -1;
    for (int j=0;j<k;++j) if (ids[j] < E) { first_slot = c->slot[ids[j]]; break; }
    for (int j=0;j<k;++j) slots[j] = (ids[j] < E) ? c->slot[ids[j]] : first_slot;
    return count;
}
void cache_stats(Cache* c,int* out) {
    out[0]=c->demand;
    out[1]=c->prefetch;
    out[2]=c->waste+std::count(c->unused.begin(),c->unused.end(),true);
}
void replay(int capacity,int policy,int n,int visits,int length,const uint8_t* ids,const float* demand,
            const float* pre,int speculate,float cost,int* out) {
    std::fill(out,out+3,0);
    for (int start=0;start<n;start+=length) {
        Cache cache(capacity);
        int actions[16], count, counts[3];
        for(int j=start*visits;j<(start+length)*visits;++j) {
            for (int window=0; window<speculate; ++window)
                cache.step(policy,nullptr,0,pre+j*E,cost,actions,count);
            cache.step(policy,ids+j*8,8,demand+j*E,cost,actions,count);
        }
        cache_stats(&cache,counts);
        for (int i=0;i<3;++i) out[i]+=counts[i];
    }
}
void distances(const uint8_t* ids,int n,int visits,int length,int* bins) {
    std::fill(bins,bins+129,0);
    for (int start=0;start<n;start+=length) {
        std::array<int,E> stack;
        stack.fill(-1);
        int size=0;
        for (int j=start*visits;j<(start+length)*visits;++j) {
            std::array<int,8> hits;
            std::copy(ids+j*8,ids+j*8+8,hits.begin());
            std::sort(hits.begin(),hits.end());
            for(int e:hits) {
                int d=std::find(stack.begin(),stack.begin()+size,e)-stack.begin();
                ++bins[d==size?128:d];
            }
            for(int e:hits) {
                int d=std::find(stack.begin(),stack.begin()+size,e)-stack.begin();
                if (d==size) ++size;
                std::move_backward(stack.begin(),stack.begin()+d,stack.begin()+d+1);
                stack[0]=e;
            }
        }
    }
}
}

#include <set>
#include <vector>
// Independent interval-packing certificate for mandatory simultaneous active sets.
extern "C" int optimum(const uint8_t* ids,int n,int visits,int length,int capacity) {
    int saved=0;
    for (int start=0;start<n;start+=length) {
        int steps=length*visits;
        std::vector<std::vector<int>> starts(steps);
        std::array<int,E> prev;
        prev.fill(-1);
        for (int t=0;t<steps;++t) for (int k=0;k<8;++k) {
            int e=ids[(start*visits+t)*8+k], s=prev[e];
            prev[e]=t;
            if (s<0) continue;
            ++saved;
            if (s+1<t) starts[s+1].push_back(t);
        }
        std::multiset<int> end;
        for(int t=0;t<steps;++t) {
            end.erase(end.begin(),end.upper_bound(t));
            end.insert(starts[t].begin(),starts[t].end());
            while(static_cast<int>(end.size())>capacity-8) {
                end.erase(std::prev(end.end()));
                --saved;
            }
        }
    }
    return n*visits*8-saved;
}

// One sequence and one physical layer. The prototype contains the cold fitted state.
extern "C" void field_replay(const Cache* prototype,int n,const uint8_t* ids,const float* scores,
                            const float* vel,const float* roll,int windows,float cost,int* out) {
    Cache c=*prototype;
    Field pre;
    int actions[16], count;
    const int passes=c.router.passes;
    for (int t=0;t<n;++t) {
        for (int p=0;p<passes;++p) {
            int j=t*passes+p;
            if (windows && p) {
                field_pre(&c,p,roll ? roll+(t*2+p-1)*E : nullptr,pre.data());
                for (int w=0;w<windows;++w) {
                    c.step(2,nullptr,0,pre.data(),cost,actions,count);
                    if (!count) break;
                }
            }
            c.router.observe(p,ids+j*8,scores+j*E,vel ? vel+t*2*E : nullptr);
            c.step(2,ids+j*8,8,c.router.demand.data(),cost,actions,count);
        }
    }
    cache_stats(&c,out);
}

// Top-two LoopMoE traces have at most 64 physical pages across the whole core.
// Each call starts cold. Fields are token, pass, layer, expert in contiguous order.
extern "C" void family_replay(int n,int layers,int passes,int experts,const int* caps,int unified,
        int policy,const uint8_t* ids,const float* fields,const float* kappa,const int* windows,int* out) {
    const int steps=n*passes*layers;
    std::vector<Cache> caches;
    int capacity=0;
    for (int l=0;l<layers;++l) capacity+=caps[l];
    if (unified) caches.emplace_back(capacity);
    else for (int l=0;l<layers;++l) caches.emplace_back(caps[l]);
    std::vector<int> next;
    if (policy==3) {
        next.resize(steps*2);
        std::vector<int> ahead(layers*experts,steps+1);
        for (int j=steps-1;j>=0;--j) for (int k=0;k<2;++k) {
            int id=(j%layers)*experts+ids[2*j+k];
            next[2*j+k]=ahead[id];
            ahead[id]=j;
        }
    }
    Field priority{};
    priority.fill(2.f/experts);
    int actions[16],count;
    for (int j=0;j<steps;++j) {
        int l=j%layers, base=l*experts;
        auto& c=caches[unified ? 0 : l];
        uint8_t active[2];
        for (int k=0;k<2;++k) active[k]=base+ids[2*j+k];
        for (int w=0;(j/layers)%passes>0 && w<windows[l];++w) {
            // Only the upcoming layer is eligible for speculative admission.
            int best=-1,victim=-1;
            for (int e=0;e<layers*experts;++e) {
                if (c.slot[e]>=0 && (victim<0 || priority[e]<priority[victim])) victim=e;
                if (e>=base && e<base+experts && c.slot[e]<0 && (best<0 || priority[e]>priority[best])) best=e;
            }
            if (best>=0 && priority[best]-(c.size<c.capacity ? 0.f : priority[victim])>kappa[l]) {
                Field candidates=priority;
                for (int e=0;e<E;++e)
                    if (c.slot[e]<0 && e!=best) candidates[e]=-1.f;
                c.step(2,nullptr,0,candidates.data(),kappa[l],actions,count);
            } else break;
        }
        if (policy==3) {
            for (int k=0;k<2;++k) priority[active[k]]=-next[2*j+k];
        } else if (policy==2) std::copy_n(fields+j*experts,experts,priority.data()+base);
        c.step(std::min(2,policy),active,2,priority.data(),0.f,actions,count,experts,unified==2 ? caps : nullptr);
    }
    std::fill_n(out,3,0);
    for (auto& c:caches) {
        int counts[3];
        cache_stats(&c,counts);
        for (int i=0;i<3;++i) out[i]+=counts[i];
    }
}

extern "C" void field_visible(Cache* c,float* out) {
    for (int e=0;e<E;++e) {
        out[e]=c->visits ? c->router.demand[e] : 1.f-c->router.temporal[e];
        out[E+e]=c->slot[e]>=0;
    }
}

// Independent simultaneous streams for teacher-forced, token-major shell evaluation.
extern "C" void* field_batch_new(const Cache* cold,int batch) {
    return new std::vector<Cache>(batch,*cold);
}
extern "C" void field_batch_delete(std::vector<Cache>* batch) { delete batch; }
extern "C" void field_batch_step(std::vector<Cache>* batch,int p,const float* packet,int stride,float* visible) {
    for (auto& c:*batch) {
        uint8_t active[8];
        for (int i=0;i<8;++i) active[i]=static_cast<uint8_t>(packet[i]);
        c.router.observe(p,active,packet+8,packet+136);
        int actions[16],count;
        c.step(2,active,8,c.router.demand.data(),0.f,actions,count);
        field_visible(&c,visible);
        visible+=2*E;
        packet+=stride;
    }
}

// The current demand and the next layer's speculative plan share one FFI call.
extern "C" int visit_plan(Cache* c,int policy,int use_field,int phase,const float* packet,
        const float* oracle,int* actions,int* slots,Cache* next,int next_phase,const float* roll,
        int windows,float cost,int* pf_actions,int* pf_count) {
    uint8_t active[8];
    for (int i=0;i<8;++i) active[i]=static_cast<uint8_t>(packet[i]);
    if (use_field) c->router.observe(phase,active,packet+8,packet+136);
    const float* field=oracle ? oracle : c->router.demand.data();
    int count=cache_step(c,policy,active,8,field,0.f,actions,slots);
    *pf_count=0;
    if (next) {
        Field pre;
        field_pre(next,next_phase,roll,pre.data());
        for (int w=0;w<windows;++w) {
            int issued;
            next->step(2,nullptr,0,pre.data(),cost,pf_actions+2*w,issued);
            if (!issued) break;
            ++*pf_count;
        }
    }
    return count;
}

extern "C" int field_batch_misses(const std::vector<Cache>* batch) {
    int total=0;
    for (const auto& c:*batch) total+=c.demand;
    return total;
}

#include "inkling_renewal.h"

#ifdef LOOPSWAP_CUDA_GRAPH
#include <cuda_runtime_api.h>
#include <chrono>

// Python owns the tensors, graph executables, streams, and events for the whole run.
// The descriptor array is immutable during replay. All DMA sources are pinned.
struct PageBank {
    Cache* cache;
    const char* host[2];
    char* device[2];
    size_t bytes[2];
    cudaEvent_t prefetch_ready;
    int pending_prefetch;
};

struct GraphVisit {
    cudaGraphExec_t pre, post;
    PageBank *current, *next;
    float* packet;
    int64_t* host_slots;
    float* host_visible;
    const float* oracle;
    cudaEvent_t post_done;
    int phase, passes, next_phase, windows, roll_offset, layer, next_layer, packet_stride;
    float cost;
    int64_t* host_selected;
    double facility_price;
    int wave_width;
    cudaGraphExec_t waves[2*renewal::graph_max_batch-1];
};

struct GraphStreams {
    cudaStream_t compute, demand, prefetch;
    cudaEvent_t decision, ready, staged[4];
};

struct GraphTiming {
    double host, decision_sync, stall_ms;
    double graph_submit, planner, event_query, demand_submit, prefetch_submit;
};

#define CUDA_CHECK(call) do { auto status = (call); if (status != cudaSuccess) return status; } while (0)

namespace {
cudaError_t copy_pages(const PageBank& bank, const int* plan, int count, cudaStream_t stream) {
    for (int k=0; k<count; ++k) {
        const int expert=plan[2*k], slot=plan[2*k+1];
        for (int i=0; i<2; ++i) {
            const size_t bytes=bank.bytes[i];
            CUDA_CHECK(cudaMemcpyAsync(bank.device[i]+slot*bytes, bank.host[i]+expert*bytes,
                                       bytes, cudaMemcpyHostToDevice, stream));
        }
    }
    return cudaSuccess;
}
}

// All 48 decisions, including the native-roll forecast, are replayed in one FFI call.
// The next decision's readback fences all earlier compute readers. Prefetch always
// targets a different physical layer, so its retired slots have no outstanding readers.
extern "C" int graph_decode(GraphVisit* visits, GraphStreams* s, int token, int policy,
        int use_field, cudaEvent_t* wait_begin, cudaEvent_t* wait_end, GraphTiming* times,
        renewal::Pool* pool, double page_ms, int final_token, int batch_size) {
    if (batch_size < 1 || batch_size > renewal::graph_max_batch) return -1;
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    auto mark=start;
    auto interval=[&]() {
        auto end=Clock::now();
        double seconds=std::chrono::duration<double>(end-mark).count();
        mark=end;
        return seconds;
    };
    double sync_seconds=0;
    for (int j=0; j<48; ++j) {
        auto& v=visits[j];
        CUDA_CHECK(cudaGraphLaunch(v.pre,s->compute));
        CUDA_CHECK(cudaEventRecord(s->decision,s->compute));
        times->graph_submit+=interval();
        CUDA_CHECK(cudaEventSynchronize(s->decision));
        sync_seconds+=interval();

        auto& bank=*v.current;
        int actions[2 * renewal::max_active], slots[renewal::max_active], pf_actions[8], pf_count=0, matched=0, count;
        const int stride = v.packet_stride ? v.packet_stride : (pool && pool->policy == renewal::periodic ? 1800 : 520);
        const float* roll=v.roll_offset ? v.packet+v.roll_offset : nullptr;
        if (v.wave_width) {
            // B0a owns only its physical layer's slots. Finish reading those slots
            // before letting the next wave evict pages from the same partition.
            const int total = batch_size*renewal::top;
            const int wave_count = (total+v.wave_width-1)/v.wave_width;
            if (v.wave_width > bank.cache->capacity || wave_count > 2*renewal::graph_max_batch) return -1;
            for (int begin = 0, wave = 0; begin < total; begin += v.wave_width, ++wave) {
                const int n = std::min(v.wave_width, total-begin);
                uint8_t active[renewal::max_active];
                for (int k = 0; k < n; ++k) {
                    const int i = begin+k;
                    active[k] = static_cast<uint8_t>(v.packet[(i/renewal::top)*stride+i%renewal::top]);
                }
                bank.cache->step(policy, active, n, nullptr, 0.f, actions, count);
                for (int k = 0; k < n; ++k) v.host_slots[begin+k] = bank.cache->slot[active[k]];
                times->planner+=interval();
                if (token) {
                    float stall_ms;
                    const int i = j*wave_count+wave;
                    CUDA_CHECK(cudaEventElapsedTime(&stall_ms,wait_begin[i],wait_end[i]));
                    times->stall_ms+=stall_ms;
                    times->event_query+=interval();
                }
                if (count) {
                    CUDA_CHECK(copy_pages(bank,actions,count,s->demand));
                    CUDA_CHECK(cudaEventRecord(s->ready,s->demand));
                }
                times->demand_submit+=interval();
                const bool final_wave = wave == wave_count-1;
                CUDA_CHECK(cudaGraphLaunch(final_wave ? v.post : v.waves[wave],s->compute));
                if (!final_wave) CUDA_CHECK(cudaEventRecord(s->decision,s->compute));
                times->graph_submit+=interval();
                if (!final_wave) {
                    CUDA_CHECK(cudaEventSynchronize(s->decision));
                    sync_seconds+=interval();
                }
            }
            continue;
        }
        if (pool) {
            uint8_t selected[renewal::max_active];
            const auto* next_use = v.oracle ? reinterpret_cast<const int*>(v.oracle)+token*48*batch_size*8 : nullptr;
            count = pool->plan_batch(j, batch_size, v.packet, stride,
                                     v.host_selected ? v.facility_price : -1., next_use,
                                     selected, actions, slots, matched);
            if (count < 0) return -1;
            if (v.host_selected) std::copy_n(selected, batch_size*renewal::top, v.host_selected);
            if (v.host_visible) pool->visibility(v.next_layer,v.host_visible+E);
        } else if (batch_size == 1) {
            const float* oracle=v.oracle ? v.oracle+(token*v.passes+v.phase)*E : nullptr;
            count=visit_plan(bank.cache,policy,use_field,v.phase,v.packet,oracle,actions,slots,
                             v.windows ? v.next->cache : nullptr,v.next_phase,roll,
                             v.windows,v.cost,pf_actions,&pf_count);
            if (v.host_visible) field_visible(bank.cache,v.host_visible);
        } else {
            std::array<bool, E> seen{};
            uint8_t unique_active[renewal::max_active];
            uint8_t first_active[renewal::max_batch]{};
            bool has_active[renewal::max_batch]{};
            int u = 0;
            for (int b=0; b<batch_size; ++b) {
                const float* pkt = v.packet + b*stride;
                for (int k=0; k<8; ++k) {
                    const uint8_t e = static_cast<uint8_t>(pkt[k]);
                    if (e == renewal::skipped) continue;
                    if (!has_active[b]) {
                        first_active[b] = e;
                        has_active[b] = true;
                    }
                    if (!seen[e]) {
                        seen[e] = true;
                        unique_active[u++] = e;
                    }
                }
            }
            if (u > bank.cache->capacity) return -1;
            const float* oracle=v.oracle ? v.oracle+(token*v.passes+v.phase)*E : nullptr;
            if (use_field) {
                bank.cache->router.observe_batch(v.phase, batch_size, v.packet, stride);
            }
            const float* field = oracle ? oracle : bank.cache->router.demand.data();
            bank.cache->step(policy, unique_active, u, field, 0.f, actions, count);
            pf_count = 0;
            if (v.windows && v.next->cache) {
                Field pre;
                Field roll_union;
                const float* roll_ptr = roll;
                if (roll) {
                    std::copy_n(roll, E, roll_union.begin());
                    for (int b=1; b<batch_size; ++b) {
                        const float* rb = v.packet + b*stride + v.roll_offset;
                        for (int e=0; e<E; ++e) roll_union[e] = std::max(roll_union[e], rb[e]);
                    }
                    roll_ptr = roll_union.data();
                }
                field_pre(v.next->cache, v.next_phase, roll_ptr, pre.data());
                for (int w=0; w<v.windows; ++w) {
                    int issued = 0;
                    v.next->cache->step(2, nullptr, 0, pre.data(), v.cost, pf_actions+2*w, issued);
                    if (!issued) break;
                    ++pf_count;
                }
            }
            for (int b=0; b<batch_size; ++b) {
                const float* pkt = v.packet + b*stride;
                const int first_slot = has_active[b] ? bank.cache->slot[first_active[b]] : -1;
                for (int k=0; k<8; ++k) {
                    const uint8_t e = static_cast<uint8_t>(pkt[k]);
                    slots[b*8+k] = (e == renewal::skipped) ? first_slot : bank.cache->slot[e];
                }
            }
            if (v.host_visible) field_visible(bank.cache, v.host_visible);
        }
        for (int k=0; k<batch_size*8; ++k) v.host_slots[k]=slots[k];
        times->planner+=interval();
        // The previous token's observations are complete after this pre-graph's decision fence.
        float slack=0;
        if (token) {
            float stall_ms;
            CUDA_CHECK(cudaEventElapsedTime(&stall_ms,wait_begin[j],wait_end[j]));
            times->stall_ms+=stall_ms;
            if (pool && pool->can_stage(j) && !(final_token && j == 47))
                CUDA_CHECK(cudaEventElapsedTime(&slack,wait_end[j],v.post_done));
            times->event_query+=interval();
        }
        if (bank.pending_prefetch) {
            CUDA_CHECK(cudaStreamWaitEvent(s->demand,bank.prefetch_ready,0));
        }
        if (count) CUDA_CHECK(copy_pages(bank,actions,count,s->demand));
        if (count || bank.pending_prefetch) {
            CUDA_CHECK(cudaEventRecord(s->ready,s->demand));
        } else if (matched) {
            for (int r = 0; r < pool->reserve; ++r)
                if (matched & (1 << r)) CUDA_CHECK(cudaStreamWaitEvent(s->prefetch,s->staged[r],0));
            CUDA_CHECK(cudaEventRecord(s->ready,s->prefetch));
        }
        bank.pending_prefetch=0;
        times->demand_submit+=interval();
        // The post graph uploads pinned metadata and brackets its external ready-event wait.
        const auto post_launch = Clock::now();
        CUDA_CHECK(cudaGraphLaunch(v.post,s->compute));
        times->graph_submit+=interval();
        if (pool && slack > 0) {
            // New demand is queued ahead of speculation on the same serialized H2D stream.
            // If an earlier transfer is still running on an otherwise idle visit, skip admission.
            auto busy = count ? cudaSuccess : cudaStreamQuery(s->demand);
            if (busy != cudaSuccess && busy != cudaErrorNotReady) return busy;
            if (busy == cudaSuccess) {
                const double elapsed = std::chrono::duration<double,std::milli>(Clock::now()-post_launch).count();
                pf_count = pool->stage(j,page_ms,slack-elapsed,pf_actions);
                for (int r = 0; r < pf_count; ++r) {
                    CUDA_CHECK(copy_pages(*v.next,pf_actions+2*r,1,s->demand));
                    CUDA_CHECK(cudaEventRecord(s->staged[r],s->demand));
                }
            }
            times->prefetch_submit+=interval();
        } else if (pf_count) {
            CUDA_CHECK(copy_pages(*v.next,pf_actions,pf_count,s->prefetch));
            CUDA_CHECK(cudaEventRecord(v.next->prefetch_ready,s->prefetch));
            v.next->pending_prefetch=1;
            times->prefetch_submit+=interval();
        }
    }
    times->host+=std::chrono::duration<double>(Clock::now()-start).count()-sync_seconds;
    times->decision_sync+=sync_seconds;
    return cudaSuccess;
}
#undef CUDA_CHECK
#endif
