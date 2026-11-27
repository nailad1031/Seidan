#pragma once
#include <cstdint>
#include <cstddef>

namespace strata::glm::chain {
// Contract v1: explicit RN, gradual underflow, including in fast_math TUs.
__device__ __forceinline__ float mul(float a, float b) {
    float c; asm("mul.rn.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b)); return c;
}
__device__ __forceinline__ float fma(float a, float b, float c) {
    float d; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c)); return d;
}
__device__ __forceinline__ float add(float a, float b) {
    float c; asm("add.rn.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b)); return c;
}
template<class Metadata>
__device__ __forceinline__ float weighted_column(const float* parts, const Metadata* m, int count, int H, int t, int c) {
    float sum=0;bool first=true;
    for(int j=0;j<count;++j) {
        const int i=m->order[j];if(m->row_tok[i]!=t)continue;
        sum=first?mul(parts[(size_t)i*H+c],m->weight[i]):fma(parts[(size_t)i*H+c],m->weight[i],sum);
        first=false;
    }
    return sum;
}
enum class Mode : int { none, rows, weighted };
struct Receipt {
    uint64_t epoch = 0;
    int layer = -1, tokens = 0;
    Mode mode = Mode::none;
    unsigned valid = 0;
    int k[4] = {};
    bool complete = false;
};
struct Expected { uint64_t epoch; int layer, tokens; };
__host__ __device__ inline bool valid(const Receipt& r, const Expected& e) {
    if (!r.complete || !r.epoch || r.epoch != e.epoch || r.layer != e.layer || r.tokens != e.tokens ||
        e.tokens < 1 || e.tokens > 4 || (r.valid >> e.tokens) ||
        (r.mode != Mode::none && r.mode != Mode::rows && r.mode != Mode::weighted)) return false;
    for (int t = 0; t < e.tokens; ++t)
        if (r.k[t] < 0 || r.k[t] > 8 || bool(r.valid & (1u << t)) != (r.mode != Mode::none && r.k[t] > 0)) return false;
    return true;
}
// Expected is written before launch and remains stable until the stream completes.
// Host writes precede launch; stream completion orders reuse of each layer's entry.
__device__ __forceinline__ Expected load_expected(const Expected* p) {
    Expected e;
    e.epoch=p->epoch;
    e.layer=p->layer; e.tokens=p->tokens;
    return e;
}
__device__ __forceinline__ void order_slots(const int32_t* ids, const int32_t* rank, int (&order)[8]) {
    for (int j = 0; j < 8; ++j) {
        const int id = ids[j];
        if (id < 0 || id >= 288 || rank[id] < 0) { asm volatile("trap;"); return; }
        for (int i = 0; i < j; ++i) if (ids[i] == id) { asm volatile("trap;"); return; }
        int i=j;order[i]=j;
        while(i && rank[ids[order[i-1]]] > rank[id]) {order[i]=order[i-1];--i;order[i]=j;}
    }
}
__device__ __forceinline__ float finish_column(const float* parts,const float* weights,const int (&order)[8],
                                               int H,int c,int k,float prefix,float shared) {
    float sum;int j;
    if(k>0){sum=prefix;j=k;}
    else{const int s=order[0];sum=mul(parts[(size_t)s*H+c],weights[s]);j=1;}
    for(;j<8;++j){const int s=order[j];sum=fma(parts[(size_t)s*H+c],weights[s],sum);}
    return add(sum,shared);
}
// Each thread owns one output column. Original slot/weight correspondence is untouched.
__global__ inline void combine(const float* parts, const float* weights, const int32_t* ids,
                              const int32_t* rank, int hosted, const float* prefix, const float* shared,
                              float* out, int H, int T, const Receipt* receipt, const Expected* expected) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (t >= T) return;
    // The permutation and receipt are column-independent. Compute/check once per
    // block, including the mapped Expected read, then broadcast to every column.
    // Keep all device trap checks and the same slot/weight and RN arithmetic order.
    __shared__ int order[8], prefix_k;
    if (threadIdx.x == 0) {
        if (receipt && (!expected || !valid(*receipt, load_expected(expected)))) { asm volatile("trap;"); return; }
        int local_order[8];
        order_slots(ids+t*8,rank,local_order);
        int k = 0;
        while (k < 8 && rank[ids[t * 8 + local_order[k]]] < hosted) ++k;
        if (receipt && receipt->mode != Mode::none && receipt->k[t] != k) { asm volatile("trap;"); return; }
        for (int j = 0; j < 8; ++j) order[j] = local_order[j];
        prefix_k = receipt && receipt->mode == Mode::weighted ? k : 0;
    }
    __syncthreads(); // out-of-range columns must participate before returning
    if (c >= H) return;
    const int k = prefix_k;
    out[(size_t)t * H + c] = finish_column(parts+(size_t)t*8*H,weights+t*8,order,H,c,
                                         k,k?prefix[(size_t)t*H+c]:0.0f,shared[(size_t)t*H+c]);
}
// W8-SMALL (opt-in STRATA_GLM_SMALL_COMBINE): combine's output and traps, with the block's metadata read in parallel
// instead of thread 0's chain of dependent loads.  Threads 0..7 read ids[t*8+j] and rank[id] (only for an id in range,
// as order_slots); thread 32 reads the receipt and the mapped Expected at the same time.  Thread 0 then runs
// order_slots' checks and insertion order, the k count and the receipt checks on those values (the same values the
// original reads, so the same order / k / traps).  finish_column is unchanged.  Launch: as combine, 256 threads.
__global__ inline void combine_par(const float* parts, const float* weights, const int32_t* ids,
                                  const int32_t* rank, int hosted, const float* prefix, const float* shared,
                                  float* out, int H, int T, const Receipt* receipt, const Expected* expected) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (t >= T) return;
    __shared__ int order[8], prefix_k;
    __shared__ int sid[8], srank[8];
    __shared__ int s_ok, s_mode, s_kt;
    const int tid = threadIdx.x;
    if (tid < 8) {
        const int id = ids[t * 8 + tid];
        sid[tid] = id;
        srank[tid] = (id < 0 || id >= 288) ? -1 : rank[id];
    } else if (tid == 32 && receipt) {
        const Receipt r = *receipt;
        s_ok = expected && valid(r, load_expected(expected)) ? 1 : 0;
        s_mode = (int) r.mode;
        s_kt = r.k[t];
    }
    __syncthreads();
    if (tid == 0) {
        if (receipt && !s_ok) { asm volatile("trap;"); return; }
        int local_order[8];
        for (int j = 0; j < 8; ++j) {                   // order_slots on the values read above
            const int id = sid[j];
            if (id < 0 || id >= 288 || srank[j] < 0) { asm volatile("trap;"); return; }
            for (int i = 0; i < j; ++i) if (sid[i] == id) { asm volatile("trap;"); return; }
            int i = j; local_order[i] = j;
            while (i && srank[local_order[i - 1]] > srank[j]) { local_order[i] = local_order[i - 1]; --i; local_order[i] = j; }
        }
        int k = 0;
        while (k < 8 && srank[local_order[k]] < hosted) ++k;
        if (receipt && Mode(s_mode) != Mode::none && s_kt != k) { asm volatile("trap;"); return; }
        for (int j = 0; j < 8; ++j) order[j] = local_order[j];
        prefix_k = receipt && Mode(s_mode) == Mode::weighted ? k : 0;
    }
    __syncthreads(); // out-of-range columns must participate before returning
    if (c >= H) return;
    const int k = prefix_k;
    out[(size_t)t * H + c] = finish_column(parts+(size_t)t*8*H,weights+t*8,order,H,c,
                                         k,k?prefix[(size_t)t*H+c]:0.0f,shared[(size_t)t*H+c]);
}
}
