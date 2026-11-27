#include "strata/glm/mtp_moe.hpp"

#include <cuda_runtime.h>
#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"

#include <cmath>
#include <stdexcept>

namespace strata::glm {
namespace {
constexpr int routes = 8, max_embd = 4096, max_ff = 2048, warps = 4;

// Each lane visits the same packed byte through its four 2-bit planes.
// Q3's hmask has one bit per 32-value group; scales hold 16 signed 6-bit values.
__device__ __forceinline__ float dot(const block_q2_K* row, const float* x, int nb) {
    const int lane = threadIdx.x & 31;
    float sum = 0;
    for (int b = 0; b < nb; ++b) {
        const float d = __half2float(row[b].data.d), dm = __half2float(row[b].data.dmin);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const unsigned q = row[b].qs[half * 32 + lane];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned sc = row[b].scales[half * 8 + j * 2 + lane / 16];
                const float v = __fsub_rn(__fmul_rn(d * (sc & 15), (q >> (2*j)) & 3), dm * (sc >> 4));
                sum = fmaf(v, x[b * 256 + half * 128 + j * 32 + lane], sum);
            }
        }
    }
    return sum;
}
__device__ __forceinline__ float dot(const block_q3_K* row, const float* x, int nb) {
    const int lane = threadIdx.x & 31;
    float sum = 0;
    for (int b = 0; b < nb; ++b) {
        const float d = __half2float(row[b].d);
        const unsigned hm = row[b].hmask[lane];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const unsigned q = row[b].qs[half * 32 + lane];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int s = half * 8 + j * 2 + lane / 16;
                const int lo = (row[b].scales[s & 7] >> (s >= 8 ? 4 : 0)) & 15;
                const int hi = (row[b].scales[8 + (s & 3)] >> (2 * (s / 4))) & 3;
                const int quant = int((q >> (2*j)) & 3) - ((hm & (1u << (half*4+j))) ? 0 : 4);
                const float v = (d * ((lo | (hi << 4)) - 32)) * quant;
                sum = fmaf(v, x[b * 256 + half * 128 + j * 32 + lane], sum);
            }
        }
    }
    return sum;
}
__device__ __forceinline__ float reduce(float s) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) s += __shfl_down_sync(0xffffffff, s, d);
    return s;
}

template<class Q>
__global__ void gate_up(MtpExperts E, const float* __restrict__ x,
                        const int32_t* __restrict__ ids, float limit, float* __restrict__ h) {
    const int r = blockIdx.y, row = blockIdx.x * warps + threadIdx.x / 32;
    if (row >= E.n_ff) return;
    const uint8_t* blob = E.base + size_t(ids[r]) * E.blob;
    const int nb = E.n_embd / 256;
    const float* inp = x + size_t(r / routes) * E.n_embd;
    float g = reduce(dot(reinterpret_cast<const Q*>(blob) + size_t(row) * nb, inp, nb));
    float u = reduce(dot(reinterpret_cast<const Q*>(blob + E.up_off) + size_t(row) * nb, inp, nb));
    if ((threadIdx.x & 31) == 0) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
        h[size_t(r) * E.n_ff + row] = g / (1.0f + expf(-g)) * u;
    }
}
template<class Q>
__global__ void down(MtpExperts E, const float* __restrict__ h, const int32_t* __restrict__ ids,
                     float* __restrict__ out) {
    const int r = blockIdx.y, row = blockIdx.x * warps + threadIdx.x / 32;
    if (row >= E.n_embd) return;
    const auto* weights = reinterpret_cast<const Q*>(E.base + size_t(ids[r]) * E.blob + E.down_off);
    const int nb = E.n_ff / 256;
    const float v = reduce(dot(weights + size_t(row) * nb, h + size_t(r) * E.n_ff, nb));
    if ((threadIdx.x & 31) == 0) out[size_t(r) * E.n_embd + row] = v;
}
// W8-VRAM: copies of gate_up / down whose route r reads the blob at blobs[r] (the expert cache's address) instead of
// E.base + ids[r] * E.blob.  The bodies are otherwise the same lines, so the arithmetic and its order are unchanged.
template<class Q>
__global__ void gate_up_blobs(MtpExperts E, const uint64_t* __restrict__ blobs, const float* __restrict__ x,
                              float limit, float* __restrict__ h) {
    const int r = blockIdx.y, row = blockIdx.x * warps + threadIdx.x / 32;
    if (row >= E.n_ff) return;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(blobs[r]);
    const int nb = E.n_embd / 256;
    const float* inp = x + size_t(r / routes) * E.n_embd;
    float g = reduce(dot(reinterpret_cast<const Q*>(blob) + size_t(row) * nb, inp, nb));
    float u = reduce(dot(reinterpret_cast<const Q*>(blob + E.up_off) + size_t(row) * nb, inp, nb));
    if ((threadIdx.x & 31) == 0) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
        h[size_t(r) * E.n_ff + row] = g / (1.0f + expf(-g)) * u;
    }
}
template<class Q>
__global__ void down_blobs(MtpExperts E, const float* __restrict__ h, const uint64_t* __restrict__ blobs,
                           float* __restrict__ out) {
    const int r = blockIdx.y, row = blockIdx.x * warps + threadIdx.x / 32;
    if (row >= E.n_embd) return;
    const auto* weights = reinterpret_cast<const Q*>(reinterpret_cast<const uint8_t*>(blobs[r]) + E.down_off);
    const int nb = E.n_ff / 256;
    const float v = reduce(dot(weights + size_t(row) * nb, h + size_t(r) * E.n_ff, nb));
    if ((threadIdx.x & 31) == 0) out[size_t(r) * E.n_embd + row] = v;
}
// W226 C1-a: gate_up_blobs / down_blobs over a listed subset of the routes: blockIdx.y indexes the list, r = the
// route (its input row r / routes, its h / out rows and its blob); the rest are the lines above, unchanged.
template<class Q>
__global__ void gate_up_blobs_idx(MtpExperts E, const uint64_t* __restrict__ blobs, const float* __restrict__ x,
                                  float limit, MtpRouteList rl, float* __restrict__ h) {
    const int r = rl.r[blockIdx.y], row = blockIdx.x * warps + threadIdx.x / 32;
    if (row >= E.n_ff) return;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(blobs[r]);
    const int nb = E.n_embd / 256;
    const float* inp = x + size_t(r / routes) * E.n_embd;
    float g = reduce(dot(reinterpret_cast<const Q*>(blob) + size_t(row) * nb, inp, nb));
    float u = reduce(dot(reinterpret_cast<const Q*>(blob + E.up_off) + size_t(row) * nb, inp, nb));
    if ((threadIdx.x & 31) == 0) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
        h[size_t(r) * E.n_ff + row] = g / (1.0f + expf(-g)) * u;
    }
}
template<class Q>
__global__ void down_blobs_idx(MtpExperts E, const float* __restrict__ h, const uint64_t* __restrict__ blobs,
                               MtpRouteList rl, float* __restrict__ out) {
    const int r = rl.r[blockIdx.y], row = blockIdx.x * warps + threadIdx.x / 32;
    if (row >= E.n_embd) return;
    const auto* weights = reinterpret_cast<const Q*>(reinterpret_cast<const uint8_t*>(blobs[r]) + E.down_off);
    const int nb = E.n_ff / 256;
    const float v = reduce(dot(weights + size_t(row) * nb, h + size_t(r) * E.n_ff, nb));
    if ((threadIdx.x & 31) == 0) out[size_t(r) * E.n_embd + row] = v;
}
__global__ void combine(const float* __restrict__ out, const float* __restrict__ w,
                        float* __restrict__ y, int n_embd, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * n_embd) return;
    const int t = i / n_embd, row = i % n_embd;
    float sum = 0;
    #pragma unroll
    for (int k = 0; k < routes; ++k)
        sum = fmaf(w[t * routes + k], out[size_t(t * routes + k) * n_embd + row], sum);
    y[i] = sum;
}
size_t row_bytes(int type, int n) { return size_t(n / 256) * (type == 10 ? sizeof(block_q2_K) : sizeof(block_q3_K)); }
} // namespace

size_t mtp_moe_scratch_bytes(int T) {
    if (T < 0 || T > 1152) throw std::invalid_argument("mtp_moe: T must be in [0,1152]");
    return size_t(T) * routes * (max_ff + max_embd) * sizeof(float);
}
void mtp_moe(const MtpExperts& E, const float* x, const int32_t* ids, const float* w,
             float clamp, float* y, int T, void* scratch, void* stream) {
    mtp_moe_scratch_bytes(T);
    if (T == 0) return;
    if ((E.gu_type != 10 && E.gu_type != 11) || (E.d_type != 10 && E.d_type != 11) ||
        E.n_embd <= 0 || E.n_embd > max_embd || E.n_embd % 256 ||
        E.n_ff <= 0 || E.n_ff > max_ff || E.n_ff % 256 || !(clamp >= 0) ||
        !E.base || !x || !ids || !w || !y || !scratch)
        throw std::invalid_argument("mtp_moe: invalid shape, type, clamp or pointer");
    const size_t gu = row_bytes(E.gu_type, E.n_embd) * E.n_ff;
    const size_t d = row_bytes(E.d_type, E.n_ff) * E.n_embd;
    const size_t gu_align = E.gu_type == 10 ? alignof(block_q2_K) : alignof(block_q3_K);
    const size_t d_align = E.d_type == 10 ? alignof(block_q2_K) : alignof(block_q3_K);
    const size_t base_align = gu_align > d_align ? gu_align : d_align;
    if (E.up_off < gu || E.down_off < E.up_off || E.down_off - E.up_off < gu ||
        E.blob < E.down_off || E.blob - E.down_off < d ||
        (reinterpret_cast<uintptr_t>(E.base) % base_align) || (E.blob % base_align) ||
        (E.up_off % gu_align) || (E.down_off % d_align) ||
        (reinterpret_cast<uintptr_t>(scratch) % alignof(float)))
        throw std::invalid_argument("mtp_moe: invalid blob layout or alignment");
    auto s = reinterpret_cast<cudaStream_t>(stream);
    auto* h = static_cast<float*>(scratch);
    auto* out = h + size_t(T) * routes * max_ff;
    const dim3 gu_grid((E.n_ff + warps - 1) / warps, T * routes);
    const dim3 d_grid((E.n_embd + warps - 1) / warps, T * routes);
    if (E.gu_type == 10) gate_up<block_q2_K><<<gu_grid, 32 * warps, 0, s>>>(E, x, ids, clamp, h);
    else gate_up<block_q3_K><<<gu_grid, 32 * warps, 0, s>>>(E, x, ids, clamp, h);
    if (E.d_type == 10) down<block_q2_K><<<d_grid, 32 * warps, 0, s>>>(E, h, ids, out);
    else down<block_q3_K><<<d_grid, 32 * warps, 0, s>>>(E, h, ids, out);
    combine<<<(T * E.n_embd + 255) / 256, 256, 0, s>>>(out, w, y, E.n_embd, T);
}
void mtp_moe_blobs(const MtpExperts& E, const uint64_t* blobs, const float* x, const float* w,
                   float clamp, float* y, int T, void* scratch, void* stream) {
    mtp_moe_scratch_bytes(T);
    if (T == 0) return;
    if ((E.gu_type != 10 && E.gu_type != 11) || (E.d_type != 10 && E.d_type != 11) ||
        E.n_embd <= 0 || E.n_embd > max_embd || E.n_embd % 256 ||
        E.n_ff <= 0 || E.n_ff > max_ff || E.n_ff % 256 || !(clamp >= 0) ||
        !blobs || !x || !w || !y || !scratch)
        throw std::invalid_argument("mtp_moe_blobs: invalid shape, type, clamp or pointer");
    const size_t gu = row_bytes(E.gu_type, E.n_embd) * E.n_ff;
    const size_t d = row_bytes(E.d_type, E.n_ff) * E.n_embd;
    const size_t gu_align = E.gu_type == 10 ? alignof(block_q2_K) : alignof(block_q3_K);
    const size_t d_align = E.d_type == 10 ? alignof(block_q2_K) : alignof(block_q3_K);
    if (E.up_off < gu || E.down_off < E.up_off || E.down_off - E.up_off < gu ||
        E.blob < E.down_off || E.blob - E.down_off < d ||
        (E.up_off % gu_align) || (E.down_off % d_align) ||
        (reinterpret_cast<uintptr_t>(scratch) % alignof(float)))
        throw std::invalid_argument("mtp_moe_blobs: invalid blob layout or alignment");
    auto s = reinterpret_cast<cudaStream_t>(stream);
    auto* h = static_cast<float*>(scratch);
    auto* out = h + size_t(T) * routes * max_ff;
    const dim3 gu_grid((E.n_ff + warps - 1) / warps, T * routes);
    const dim3 d_grid((E.n_embd + warps - 1) / warps, T * routes);
    if (E.gu_type == 10) gate_up_blobs<block_q2_K><<<gu_grid, 32 * warps, 0, s>>>(E, blobs, x, clamp, h);
    else gate_up_blobs<block_q3_K><<<gu_grid, 32 * warps, 0, s>>>(E, blobs, x, clamp, h);
    if (E.d_type == 10) down_blobs<block_q2_K><<<d_grid, 32 * warps, 0, s>>>(E, h, blobs, out);
    else down_blobs<block_q3_K><<<d_grid, 32 * warps, 0, s>>>(E, h, blobs, out);
    combine<<<(T * E.n_embd + 255) / 256, 256, 0, s>>>(out, w, y, E.n_embd, T);
}
void mtp_moe_blobs_routes(const MtpExperts& E, const uint64_t* blobs, const float* x, float clamp, int T,
                          MtpRouteList rl, int n_routes, void* scratch, void* stream) {
    mtp_moe_scratch_bytes(T);
    if (n_routes < 0 || n_routes > routes) throw std::invalid_argument("mtp_moe_blobs_routes: n_routes must be in [0,8]");
    if (T == 0 || n_routes == 0) return;                 // M6-4: nothing to compute
    for (int k = 0; k < n_routes; ++k)
        if (rl.r[k] < 0 || rl.r[k] >= T * routes) throw std::invalid_argument("mtp_moe_blobs_routes: route out of range");
    if ((E.gu_type != 10 && E.gu_type != 11) || (E.d_type != 10 && E.d_type != 11) ||
        E.n_embd <= 0 || E.n_embd > max_embd || E.n_embd % 256 ||
        E.n_ff <= 0 || E.n_ff > max_ff || E.n_ff % 256 || !(clamp >= 0) ||
        !blobs || !x || !scratch)
        throw std::invalid_argument("mtp_moe_blobs_routes: invalid shape, type, clamp or pointer");
    const size_t gu = row_bytes(E.gu_type, E.n_embd) * E.n_ff;
    const size_t d = row_bytes(E.d_type, E.n_ff) * E.n_embd;
    const size_t gu_align = E.gu_type == 10 ? alignof(block_q2_K) : alignof(block_q3_K);
    const size_t d_align = E.d_type == 10 ? alignof(block_q2_K) : alignof(block_q3_K);
    if (E.up_off < gu || E.down_off < E.up_off || E.down_off - E.up_off < gu ||
        E.blob < E.down_off || E.blob - E.down_off < d ||
        (E.up_off % gu_align) || (E.down_off % d_align) ||
        (reinterpret_cast<uintptr_t>(scratch) % alignof(float)))
        throw std::invalid_argument("mtp_moe_blobs_routes: invalid blob layout or alignment");
    auto s = reinterpret_cast<cudaStream_t>(stream);
    auto* h = static_cast<float*>(scratch);
    auto* out = h + size_t(T) * routes * max_ff;          // M6-5: mtp_moe_blobs(T)'s layout
    const dim3 gu_grid((E.n_ff + warps - 1) / warps, n_routes);
    const dim3 d_grid((E.n_embd + warps - 1) / warps, n_routes);
    if (E.gu_type == 10) gate_up_blobs_idx<block_q2_K><<<gu_grid, 32 * warps, 0, s>>>(E, blobs, x, clamp, rl, h);
    else gate_up_blobs_idx<block_q3_K><<<gu_grid, 32 * warps, 0, s>>>(E, blobs, x, clamp, rl, h);
    if (E.d_type == 10) down_blobs_idx<block_q2_K><<<d_grid, 32 * warps, 0, s>>>(E, h, blobs, rl, out);
    else down_blobs_idx<block_q3_K><<<d_grid, 32 * warps, 0, s>>>(E, h, blobs, rl, out);
}
void mtp_moe_combine(const MtpExperts& E, const float* w, float* y, int T, void* scratch, void* stream) {
    mtp_moe_scratch_bytes(T);
    if (T == 0) return;
    if (E.n_embd <= 0 || E.n_embd > max_embd || E.n_embd % 256 || !w || !y || !scratch ||
        (reinterpret_cast<uintptr_t>(scratch) % alignof(float)))
        throw std::invalid_argument("mtp_moe_combine: invalid shape or pointer");
    auto s = reinterpret_cast<cudaStream_t>(stream);
    auto* out = static_cast<float*>(scratch) + size_t(T) * routes * max_ff;
    combine<<<(T * E.n_embd + 255) / 256, 256, 0, s>>>(out, w, y, E.n_embd, T);
}
} // namespace strata::glm
