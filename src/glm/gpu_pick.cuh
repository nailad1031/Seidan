// W8-GPUSAMP (GLMNEXT-26): device-side picks between decode passes. Opt-in, default OFF; nothing here runs unless
//   * STRATA_GLM_DRAFT_PICK_WIDE=1 (engine open): the NextN draft's (token, p) by draft_pick_wide() instead of the
//     one-CTA argmax_p_kernel - the same id and the bitwise same p (the same 1,024 per-lane double sums in the same
//     order and the same tree), from 3 small kernels over many SMs;
//   * STRATA_GLM_TRUNK_PICK=1 (serve): the verify pass's logits rows stay on the device; row_pick() returns per row
//     the 64 best (score desc, id asc) ids with their float scores, the argmax and an all-finite flag into mapped
//     host memory (~0.5 KB a row instead of 619,520 bytes).  The host sampler law needs exactly those 64 (top_k is
//     capped at 64, serve_protocol.hpp distribution()), the greedy argmax only the first.  A row with a non-finite
//     value is reported, and the caller falls back to the full row copy and the unchanged host code.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::glm::gpupick {

constexpr int kTop = 64;            // = the host sampler's widest list (serve_protocol.hpp distribution())
constexpr int kChunks = 64;         // stage 1 blocks per row
constexpr int kSort = 4096;         // keys a block sorts (chunk <= kSort; 154,880 / 64 = 2,420)
constexpr int kThreads = 1024;

struct RowPick {                    // mapped host, one per verify row
    int32_t nonfinite;              // != 0: some value of the row is NaN / inf (the caller falls back)
    int32_t argmax;                 // = ids[0]
    int32_t ids[kTop];              // (score desc, id asc), the order of serve_protocol.hpp's partial_sort
    float vals[kTop];               // the row's own float values at ids (bit for bit)
};

/// Larger key = earlier in (score desc, id asc).  Finite values only (a non-finite row is reported and not used);
/// -0.0 maps to the key of +0.0 because the host comparator treats them as equal (then the lower id first).
__device__ __forceinline__ uint64_t row_key(float x, int i) {
    // the zero test on the bits: engine.cu is built with -use_fast_math (FTZ), where x == 0.0f would also hold for a
    // denormal x, which the host comparator orders by value
    uint32_t b = __float_as_uint(x);
    if ((b & 0x7FFFFFFFu) == 0) b = 0;
    b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return ((uint64_t) b << 32) | (uint64_t) (0xFFFFFFFFu - (uint32_t) i);
}

/// Bitonic sort of kSort keys in shared memory, descending, by kThreads threads.
__device__ __forceinline__ void bitonic_desc(uint64_t* k) {
    const int t = threadIdx.x;
    for (int size = 2; size <= kSort; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int p = t; p < kSort / 2; p += blockDim.x) {
                const int lo = 2 * p - (p & (stride - 1));
                const int hi = lo + stride;
                const bool desc = (lo & size) == 0;
                const uint64_t a = k[lo], b = k[hi];
                if ((a < b) == desc) { k[lo] = b; k[hi] = a; }
            }
            __syncthreads();
        }
    }
}

/// grid (kChunks, rows), kThreads threads, kSort * 8 bytes of dynamic shared memory.
__global__ void __launch_bounds__(kThreads) row_pick_stage1(const float* __restrict__ v, int n,
                                                             uint64_t* __restrict__ cand, int32_t* __restrict__ bad) {
    extern __shared__ uint64_t sk[];
    const int row = blockIdx.y, c = blockIdx.x;
    const int per = (n + kChunks - 1) / kChunks;
    const int b0 = c * per, b1 = min(n, b0 + per);
    const float* x = v + (size_t) row * n;
    int nf = 0;
    for (int j = threadIdx.x; j < kSort; j += blockDim.x) {
        const int i = b0 + j;
        uint64_t key = 0;                                  // below every real key (they have the top bit or b >= 1)
        if (i < b1) {
            const float f = x[i];
            if (!isfinite(f)) nf = 1;
            key = row_key(f, i);
        }
        sk[j] = key;
    }
    nf = __syncthreads_or(nf);
    bitonic_desc(sk);
    if (threadIdx.x < kTop) cand[((size_t) row * kChunks + c) * kTop + threadIdx.x] = sk[threadIdx.x];
    if (threadIdx.x == 0) bad[row * kChunks + c] = nf;
}

/// grid (rows), kThreads threads, kSort * 8 bytes of dynamic shared memory (kChunks * kTop == kSort).
__global__ void __launch_bounds__(kThreads) row_pick_stage2(const float* __restrict__ v, int n,
                                                             const uint64_t* __restrict__ cand,
                                                             const int32_t* __restrict__ bad, RowPick* out) {
    extern __shared__ uint64_t sk[];
    const int row = blockIdx.x;
    for (int j = threadIdx.x; j < kSort; j += blockDim.x) sk[j] = cand[(size_t) row * kSort + j];
    const int nf = __syncthreads_or(threadIdx.x < kChunks ? bad[row * kChunks + threadIdx.x] : 0);
    bitonic_desc(sk);
    RowPick& o = out[row];
    if (threadIdx.x < kTop) {
        const int id = (int) (0xFFFFFFFFu - (uint32_t) (sk[threadIdx.x] & 0xFFFFFFFFull));
        o.ids[threadIdx.x] = id;
        o.vals[threadIdx.x] = v[(size_t) row * n + id];
        if (threadIdx.x == 0) { o.argmax = id; o.nonfinite = nf; }
    }
}

inline cudaError_t row_pick(const float* v, int n, int rows, uint64_t* cand, int32_t* bad, RowPick* out,
                            cudaStream_t s) {
    static_assert(kChunks * kTop == kSort, "stage 2 sorts every stage 1 survivor at once");
    if (n <= 0 || rows <= 0 || (n + kChunks - 1) / kChunks > kSort || (n + kChunks - 1) / kChunks < kTop)
        return cudaErrorInvalidValue;
    static_assert(kSort * 8 <= 48 * 1024, "within the default dynamic shared memory limit");
    row_pick_stage1<<<dim3(kChunks, rows), kThreads, kSort * 8, s>>>(v, n, cand, bad);
    row_pick_stage2<<<rows, kThreads, kSort * 8, s>>>(v, n, cand, bad, out);
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------------------------------- the draft
// argmax_p_kernel (engine.cu) in one CTA: lane t (0..1023) scans i = t, t + 1024, ... keeping the first strict max
// (from -inf, index 0x7fffffff), a 1,024-lane tree takes the larger value or on == the lower index; then lane t sums
// (double) expf(v[i] - mx) over the same i in increasing order and a 1,024-lane tree adds them.  The argmax does not
// depend on how the indices are split (the order (value desc, index asc) over the values > -inf is total), so stage A
// splits them over many blocks; stage B keeps each lane's sum sequential (the same double additions in the same order)
// but gives each block 32 lanes and loads their inputs in parallel through shared memory; stage C is the same tree.
constexpr int kLanes = 1024;        // argmax_p_kernel's blockDim.x (its sums are per lane)
constexpr int kArgBlocks = 64;      // stage A
constexpr int kLanesPerBlock = 32;  // stage B: kLanes / 32 = 32 blocks
constexpr int kMaxPerLane = 160;    // ceil(154,880 / 1,024) = 152

struct DraftPickOut { int32_t id; float p; };   // = engine.cu's DraftPick
struct ArgPart { float m; int32_t i; };

__device__ __forceinline__ void arg_better(float& m, int& mi, float a, int ai) {
    if (a > m || (a == m && ai < mi)) { m = a; mi = ai; }
}

/// grid kArgBlocks, 256 threads
__global__ void __launch_bounds__(256) draft_argmax_stage(const float* __restrict__ v, int n, ArgPart* part) {
    __shared__ float sm[256];
    __shared__ int si[256];
    const int per = (n + kArgBlocks - 1) / kArgBlocks;
    const int b0 = blockIdx.x * per, b1 = min(n, b0 + per);
    float m = -INFINITY;
    int mi = 0x7fffffff;
    for (int i = b0 + threadIdx.x; i < b1; i += blockDim.x) {
        const float x = v[i];
        if (x > m) { m = x; mi = i; }
    }
    sm[threadIdx.x] = m; si[threadIdx.x] = mi;
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h >>= 1) {
        if (threadIdx.x < h) {
            float a = sm[threadIdx.x]; int ai = si[threadIdx.x];
            arg_better(a, ai, sm[threadIdx.x + h], si[threadIdx.x + h]);
            sm[threadIdx.x] = a; si[threadIdx.x] = ai;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) part[blockIdx.x] = {sm[0], si[0]};
}

/// grid kLanes / kLanesPerBlock, 256 threads: lanes [blockIdx.x * 32, +32) of argmax_p_kernel's sum loop.
__global__ void __launch_bounds__(256) draft_sum_stage(const float* __restrict__ v, int n, const ArgPart* part,
                                                       double* lane_sum, ArgPart* best) {
    __shared__ float xs[kLanesPerBlock * kMaxPerLane];
    __shared__ float smx;
    if (threadIdx.x < 32) {                             // the global (max, first index): the 64 block results
        float m = -INFINITY; int mi = 0x7fffffff;
        for (int k = threadIdx.x; k < kArgBlocks; k += 32) arg_better(m, mi, part[k].m, part[k].i);
        for (int o = 16; o > 0; o >>= 1) {
            const float a = __shfl_down_sync(0xffffffffu, m, o);
            const int ai = __shfl_down_sync(0xffffffffu, mi, o);
            arg_better(m, mi, a, ai);
        }
        if (threadIdx.x == 0) { smx = m; if (blockIdx.x == 0) *best = {m, mi}; }
    }
    const int lane0 = blockIdx.x * kLanesPerBlock;
    const int rounds = (n + kLanes - 1) / kLanes;       // <= kMaxPerLane
    for (int j = threadIdx.x; j < kLanesPerBlock * rounds; j += blockDim.x) {
        const int k = j / kLanesPerBlock, lane = j % kLanesPerBlock;
        const int i = lane0 + lane + k * kLanes;
        xs[k * kLanesPerBlock + lane] = i < n ? v[i] : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < kLanesPerBlock) {
        const float mx = smx;
        const int t = lane0 + threadIdx.x;
        double z = 0;
        for (int k = 0; k < rounds; ++k)                // argmax_p_kernel: for (i = t; i < n; i += 1024)
            if (t + k * kLanes < n) z += (double) expf(xs[k * kLanesPerBlock + threadIdx.x] - mx);
        lane_sum[t] = z;
    }
}

/// one block of kLanes threads: argmax_p_kernel's sum tree, then its output
__global__ void __launch_bounds__(kLanes) draft_tree_stage(const double* lane_sum, const ArgPart* best,
                                                           DraftPickOut* out) {
    __shared__ double ssum[kLanes];
    const int t = threadIdx.x;
    ssum[t] = lane_sum[t];
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h >>= 1) {
        if (t < h) ssum[t] += ssum[t + h];
        __syncthreads();
    }
    if (t == 0) { out->id = best->i; out->p = (float) (1.0 / ssum[0]); }
}

inline cudaError_t draft_pick_wide(const float* v, int n, ArgPart* part, double* lane_sum, ArgPart* best,
                                   DraftPickOut* out, cudaStream_t s) {
    if (n <= 0 || (n + kLanes - 1) / kLanes > kMaxPerLane) return cudaErrorInvalidValue;
    draft_argmax_stage<<<kArgBlocks, 256, 0, s>>>(v, n, part);
    draft_sum_stage<<<kLanes / kLanesPerBlock, 256, 0, s>>>(v, n, part, lane_sum, best);
    draft_tree_stage<<<1, kLanes, 0, s>>>(lane_sum, best, out);
    return cudaGetLastError();
}

}  // namespace strata::glm::gpupick
