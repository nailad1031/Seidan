// src/glm/dsa.cu - see include/strata/glm/dsa.hpp.  NumPy twin: ref/glm/ref.py (DSA part).
#include "strata/glm/dsa.hpp"
#include "strata/glm/kv_quant.hpp"
#include "sparsion_env.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cassert>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "../kernels/cuda/native_gemm.cuh"

namespace strata::glm {

namespace {

cudaStream_t S(void* s) { return (cudaStream_t) s; }

__device__ __forceinline__ float bf16_to_f32(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }
__device__ __forceinline__ float bf16_round(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xFFFF0000u);
}
__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ uint16_t f2h(float f) { return __half_as_ushort(__float2half_rn(f)); }
__device__ __forceinline__ float f16_round(float f) { return __half2float(__float2half_rn(f)); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}
__device__ float block_sum(float v, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float s = 0.0f;
    for (int w = 0; w < nw; ++w) s += red[w];
    return s;
}
__device__ float block_max(float v, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float m = -CUDART_INF_F;
    for (int w = 0; w < nw; ++w) m = fmaxf(m, red[w]);
    return m;
}

// ------------------------------------------------------------------------------------------------ small matvecs

__global__ void layer_norm_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                                  float* __restrict__ y, int width, float eps) {
    __shared__ float red[32];
    const float* xr = x + (size_t) blockIdx.x * width;
    float s = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s, red) / (float) width;
    float v = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) v += (xr[i] - mean) * (xr[i] - mean);
    const float inv = rsqrtf(block_sum(v, red) / (float) width + eps);
    float* yr = y + (size_t) blockIdx.x * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

__global__ void gemv_bf16_kernel(const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                 int rows, int cols) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = blockIdx.y;
    if (r >= rows) return;
    const uint16_t* w = W + (size_t) r * cols;
    const float* xt = x + (size_t) t * cols;
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) acc += bf16_to_f32(w[c]) * bf16_round(xt[c]);
    acc = warp_sum(acc);
    if (lane == 0) y[(size_t) t * rows + r] = acc;
}

__global__ void gemv_bf16_multi_kernel(Bf16Set g, const float* __restrict__ x, int cols) {
    int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, t = blockIdx.y;
    int k = 0;
    while (k < g.n && r >= g.rows[k]) r -= g.rows[k++];
    if (k >= g.n) return;
    const uint16_t* w = g.W[k] + (size_t) r * cols;
    const float* xt = x + (size_t) t * cols;
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) acc += bf16_to_f32(w[c]) * bf16_round(xt[c]);
    acc = warp_sum(acc);
    if (lane == 0) g.y[k][(size_t) t * g.rows[k] + r] = acc;
}

// Four independent reference-order recurrences. No cross-token reduction or conversion.
// The reference is compiled with FMA enabled and FTZ (the existing -use_fast_math build).
__device__ __forceinline__ void bf16_exact_row(const uint16_t* w, const float* x, float* y,
                                             int rows, int cols, int r, int t0, int T) {
    const int lane = threadIdx.x & 31;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = lane; c < cols; c += 32) {
        const float wf = bf16_to_f32(w[c]);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (t0 + j < T)
                acc[j] = __fmaf_rn(wf, bf16_round(x[(size_t)(t0+j)*cols+c]), acc[j]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (t0+j < T) {
            float v = acc[j];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
            if (lane == 0) y[(size_t)(t0+j)*rows+r] = v;
        }
    }
}
__global__ void gemv_bf16_exact_batch_kernel(const uint16_t* __restrict__ W, const float* __restrict__ x,
                                           float* __restrict__ y, int rows, int cols, int T) {
    const int r = 8*blockIdx.x+(threadIdx.x>>5);
    if (r >= rows) return;
    bf16_exact_row(W+(size_t)r*cols,x,y,rows,cols,r,4*blockIdx.y,T);
}
__global__ void gemv_bf16_multi_exact_batch_kernel(Bf16Set g, const float* __restrict__ x, int cols, int T) {
    int r = 8*blockIdx.x+(threadIdx.x>>5), k = 0;
    while (k < g.n && r >= g.rows[k]) r -= g.rows[k++];
    if (k >= g.n) return;
    bf16_exact_row(g.W[k]+(size_t)r*cols,x,g.y[k],g.rows[k],cols,r,4*blockIdx.y,T);
}

__global__ void gemv_f32_kernel(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                int rows, int cols, float scale) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = blockIdx.y;
    if (r >= rows) return;
    const float* w = W + (size_t) r * cols;
    const float* xt = x + (size_t) t * cols;
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) acc += w[c] * xt[c];
    acc = warp_sum(acc);
    if (lane == 0) y[(size_t) t * rows + r] = acc * scale;
}

/// ggml quantize_row_q8_0_ref: amax over the block, d = amax/127, q = roundf(x * (1/d)), stored d = F16(d).
/// One warp per block of 32.
__global__ void q8_0_round_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t nblocks) {
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (b >= nblocks) return;
    const int lane = threadIdx.x & 31;
    const float v = x[b * 32 + lane];
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    y[b * 32 + lane] = roundf(v * id) * __half2float(__float2half_rn(d));
}

/// Q8_0: blocks of 32 values, 34 bytes each (f16 scale, 32 int8).  One warp per (row, head, token).
__global__ void q8_0_head_gemv_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                      int heads, int rows, int cols) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int h = blockIdx.y, t = blockIdx.z;
    if (r >= rows) return;
    const size_t row_bytes = (size_t) cols / 32 * 34;
    const uint8_t* w = W + ((size_t) h * rows + r) * row_bytes;
    const float* xh = x + ((size_t) t * heads + h) * cols;
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        const uint8_t* blk = w + (size_t) (c >> 5) * 34;
        const float d = __half2float(__ushort_as_half((uint16_t) (blk[0] | (blk[1] << 8))));
        acc += d * (float) (int8_t) blk[2 + (c & 31)] * xh[c];
    }
    acc = warp_sum(acc);
    if (lane == 0) y[((size_t) t * heads + h) * rows + r] = acc;
}

// Independent reference-order candidate: reuse each decoded weight across four tokens.
// Inputs are already rounded F32; retaining them avoids signed-zero loss from int8 packing.
__global__ void q8_0_head_gemv_exact_batch_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                           float* __restrict__ y, int heads, int rows, int cols, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = 8 * blockIdx.x + warp, h = blockIdx.y, t0 = 4 * blockIdx.z;
    if (r >= rows || t0 >= T) return; // whole-warp predicates; no CTA barriers
    const size_t row_bytes = (size_t) cols / 32 * 34;
    const uint8_t* w = W + ((size_t) h * rows + r) * row_bytes;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = lane; c < cols; c += 32) {
        const uint8_t* blk = w + (size_t) (c >> 5) * 34;
        const float d = __half2float(__ushort_as_half((uint16_t) (blk[0] | (blk[1] << 8))));
        const float wf = __fmul_rn(d, (float) (int8_t) blk[2 + (c & 31)]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = t0 + j;
            if (t < T) {
                const size_t xi = ((size_t) t * heads + h) * cols + c;
                acc[j] = __fmaf_rn(wf, x[xi], acc[j]); // same ascending lane recurrence per output
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = t0 + j;
        if (t < T) { // uniform across each warp: all 32 lanes participate in every shuffle
            float v = acc[j];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
            if (lane == 0) y[((size_t) t * heads + h) * rows + r] = v;
        }
    }
}

// ----------------------------------------------------------------------------------------- prompt head packing

namespace HeadMma = strata::kernels::gemm_detail;
static_assert(sizeof(HeadMma::SharedTile<32, 64>) == 31232, "head GEMM shared tile size");
static_assert(sizeof(block_q8_0) == 34 && alignof(block_q8_0) == 2, "Q8_0 head weight layout");
static_assert(sizeof(block_q8_1) == 36 && alignof(block_q8_1) == 4 &&
              offsetof(block_q8_1, qs) == 4, "packed head activation layout");

// One warp per original 32-value block. The unused Q8_1 sum half is deliberately zero:
// only the head GEMM below may consume this private representation.
__global__ void q8_0_pack_heads_kernel(const float* __restrict__ x, block_q8_1* __restrict__ packed,
                                      int heads, int cols, int T) {
    const int b = 8 * blockIdx.x + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= cols / 32) return; // Whole warp returns; remaining warps keep a full shuffle mask.
    const int h = blockIdx.y, t = blockIdx.z;
    const float v = x[((size_t) t * heads + h) * cols + b * 32 + lane];
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    auto& out = packed[((size_t) h * T + t) * (cols / 32) + b];
    out.qs[lane] = (int8_t) roundf(v * id);
    if (lane == 0) out.ds = __halves2half2(__float2half_rn(d), __float2half_rn(0.0f));
}

// Tile traversal follows gemm_detail::tile in native_gemm.cuh (MIT, third_party/ggml/LICENSE).
// Four warps cover 32 weight rows x 64 tokens. All heads share one launch; the epilogue
// writes [token,head,row] directly instead of the dense helper's contiguous matrix layout.
__global__ void q8_0_head_gemm_kernel(const uint8_t* __restrict__ W, const block_q8_1* __restrict__ packed,
                                     float* __restrict__ y, int heads, int rows, int cols, int T) {
    __shared__ HeadMma::SharedTile<32, 64> sm;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, h = blockIdx.z;
    const int rm = 16 * (warp % 2), cm = 32 * (warp / 2);
    const int row_base = 32 * blockIdx.x, col_base = 64 * blockIdx.y;
    const int r0 = row_base + rm, c0 = col_base + cm, r = r0 + lane / 4;
    const int kp = 4 * (lane % 4), blocks = cols / 32;
    const size_t row_bytes = (size_t) blocks * sizeof(block_q8_0);
    const auto* w = W + (size_t) h * rows * row_bytes;
    const auto* xh = packed + (size_t) h * T * blocks;
    float acc[4][4] = {};

    for (int k0 = 0; k0 < cols; k0 += 256) {
        for (int i = threadIdx.x; i < 32 * 64; i += blockDim.x) {
            const int rr = i / 64, kk = 4 * (i % 64);
            sm.a[rr][i % 64] = row_base + rr < rows && k0 + kk < cols
                ? HeadMma::unpack4<8>(w + (size_t) (row_base + rr) * row_bytes, k0 + kk) : 0;
        }
        for (int i = threadIdx.x; i < 32 * 8; i += blockDim.x) {
            const int rr = i / 8, kk = k0 + 32 * (i % 8);
            const auto* row = w + (size_t) (row_base + rr < rows ? row_base + rr : 0) * row_bytes;
            sm.dw[rr][i % 8] = kk < cols ? HeadMma::block_scale<8>(row, kk) : 0;
            sm.sc[rr][2 * (i % 8)] = kk < cols ? HeadMma::subscale<8>(row, kk, 0) : 0;
            sm.sc[rr][2 * (i % 8) + 1] = kk < cols ? HeadMma::subscale<8>(row, kk, 1) : 0;
        }
        for (int i = threadIdx.x; i < 64 * 64; i += blockDim.x) {
            const int cc = col_base + i / 64, kb = k0 / 32 + (i % 64) / 8;
            sm.b[i / 64][i % 64] = cc < T && kb < blocks
                ? ((const int*) xh[(size_t) cc * blocks + kb].qs)[i % 8] : 0;
        }
        for (int i = threadIdx.x; i < 64 * 8; i += blockDim.x) {
            const int cc = col_base + i / 8, kb = k0 / 32 + i % 8;
            sm.dx[i / 8][i % 8] = cc < T && kb < blocks
                ? __low2float(xh[(size_t) cc * blocks + kb].ds) : 0;
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int kr = 8 * ks + kp / 4, ar = rm + lane / 4;
            int a[4] = {sm.a[ar][kr], sm.a[ar + 8][kr], sm.a[ar][kr + 4], sm.a[ar + 8][kr + 4]};
            float dw[2] = {sm.dw[ar][ks], sm.dw[ar + 8][ks]};
            int sc[2] = {sm.sc[ar][2 * ks], sm.sc[ar + 8][2 * ks]};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int bc = cm + 8 * j + lane / 4;
                const int b0 = sm.b[bc][kr], b1 = sm.b[bc][kr + 4];
                const float dx = sm.dx[bc][ks];
                int d[4] = {};
                HeadMma::mma32(d, a, b0, b1);
#pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const int half = z / 2;
                    const float scale = dw[half] * __shfl_sync(0xFFFFFFFFu, dx, (2 * (lane % 4) + z % 2) * 4);
                    acc[j][z] += scale * (d[z] * sc[half]);
                }
            }
        }
        __syncthreads(); // Finish consuming this tile before its shared arrays are overwritten.
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int z = 0; z < 4; ++z) {
            const int rr = r + 8 * (z / 2), cc = c0 + 8 * j + 2 * (lane % 4) + z % 2;
            if (rr < rows && cc < T) y[((size_t) cc * heads + h) * rows + rr] = acc[j][z];
        }
    }
}

// New APIs validate host-visible contracts only. Allocation sizes/device residency and
// physical aliases at distinct virtual addresses remain caller preconditions.
void head_pack_shape(int heads, int cols, int T) {
    if (heads != kMlaHeads || (cols != 256 && cols != 512) || T < 64 || T > 2048)
        throw std::invalid_argument("Q8_0 head pack requires H=64, K=256/512, T=64..2048");
}

struct HeadRange { uintptr_t begin, end; };
HeadRange head_range(const void* p, size_t bytes, size_t alignment, const char* name) {
    const uintptr_t begin = reinterpret_cast<uintptr_t>(p);
    if (!p || begin % alignment != 0)
        throw std::invalid_argument(std::string("Q8_0 head null/misaligned pointer: ") + name);
    if (bytes > (std::numeric_limits<uintptr_t>::max)() - begin)
        throw std::invalid_argument(std::string("Q8_0 head address range overflows: ") + name);
    return {begin, begin + bytes};
}
void head_disjoint(HeadRange a, HeadRange b) {
    if (a.begin < b.end && b.begin < a.end)
        throw std::invalid_argument("Q8_0 head accessed ranges must not overlap");
}
void head_launch_check(const char* name) {
    const cudaError_t err = cudaPeekAtLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(err));
}

// ------------------------------------------------------------------------------------------------ cache writes

__device__ __forceinline__ int64_t position_value(int64_t p) { return p; }
__device__ __forceinline__ int64_t position_value(const int64_t* p) { return *p; }

template <class Position>
__global__ void dsa_write_kernel(DsaCache c, const float* __restrict__ key, const float* __restrict__ gate,
                                 const float* __restrict__ latent, Position pos0) {
    const int t = blockIdx.x, i = threadIdx.x;          // 128 threads
    const int64_t pos = position_value(pos0) + t;
    const int64_t raw = dsa_raw_address(c, pos);
    c.key[raw * kIdxDim + i] = f2h(key[(size_t) t * kIdxDim + i]);
    c.gate[raw * kIdxDim + i] = f2h(gate[(size_t) t * kIdxDim + i]);
    for (int j = i; j < kLatent; j += blockDim.x) c.latent[pos * kLatent + j] = f2h(latent[(size_t) t * kLatent + j]);
}

// ---- KV cache quantization (opt-in --kv-cache-quant q8|q4; kv_quant.hpp).  fp16 never reaches these kernels.
/// One warp quantizes group g of a row: lane = element 32g + lane, x its F32 value.  The bytes are kvq::quantize_row's.
template <int Q>
__device__ __forceinline__ void kvq_group(float x, int lane, uint8_t* row, int g) {
    if constexpr (Q == kvq::kQ8) {
        const uint16_t dh = kvq::q8_scale(warp_max(fabsf(x)));
        row[g * kvq::kGroup + lane] = (uint8_t) (int8_t) kvq::q8_code(x, h2f(dh));
        if (lane == 0) *(uint16_t*) (row + kvq::scale_offset(Q) + 2 * g) = dh;
    } else {
        const uint16_t dh = kvq::q4_scale(kvq::q4_extreme(warp_max(x), -warp_max(-x)));
        const int n = kvq::q4_code(x, h2f(dh));
        const int hi = __shfl_down_sync(0xFFFFFFFFu, n, 1);
        if ((lane & 1) == 0) row[g * (kvq::kGroup / 2) + (lane >> 1)] = (uint8_t) (n | (hi << 4));
        if (lane == 0) *(uint16_t*) (row + kvq::scale_offset(Q) + 2 * g) = dh;
    }
}
/// dsa_write_kernel for a quantized latent: key / gate exactly as dsa_write_kernel, the latent row quantized from F32.
template <int Q, class Position>
__global__ void dsa_write_q_kernel(DsaCache c, const float* __restrict__ key, const float* __restrict__ gate,
                                   const float* __restrict__ latent, Position pos0) {
    const int t = blockIdx.x, i = threadIdx.x;          // 128 threads = 4 warps, 4 groups each
    const int64_t pos = position_value(pos0) + t;
    const int64_t raw = dsa_raw_address(c, pos);
    c.key[raw * kIdxDim + i] = f2h(key[(size_t) t * kIdxDim + i]);
    c.gate[raw * kIdxDim + i] = f2h(gate[(size_t) t * kIdxDim + i]);
    uint8_t* row = reinterpret_cast<uint8_t*>(c.latent) + pos * kvq::row_bytes(Q);
    const int warp = i >> 5, lane = i & 31;
    for (int g = warp; g < kvq::kGroups; g += 4)
        kvq_group<Q>(latent[(size_t) t * kLatent + g * kvq::kGroup + lane], lane, row, g);
}
/// import: F16 rows -> quantized rows (one block of 128 threads per row).
template <int Q>
__global__ void dsa_latent_import_kernel(DsaCache c, const uint16_t* __restrict__ src, int64_t row0) {
    const int64_t r = blockIdx.x;
    uint8_t* row = reinterpret_cast<uint8_t*>(c.latent) + (row0 + r) * kvq::row_bytes(Q);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int g = warp; g < kvq::kGroups; g += 4)
        kvq_group<Q>(h2f(src[r * kLatent + g * kvq::kGroup + lane]), lane, row, g);
}
template <int Q>
__device__ __forceinline__ float kvq_value(const uint8_t* row, int j) {
    const float d = h2f(*(const uint16_t*) (row + kvq::scale_offset(Q) + 2 * (j / kvq::kGroup)));
    if constexpr (Q == kvq::kQ8) return kvq::q8_value((int8_t) row[j], d);
    else {
        const uint8_t b = row[j >> 1];
        return kvq::q4_value((j & 1) ? (b >> 4) : (b & 15), d);
    }
}
/// export: quantized rows -> F16 rows (kvq::dequant_row_f16).
template <int Q>
__global__ void dsa_latent_export_kernel(DsaCache c, uint16_t* __restrict__ dst, int64_t row0) {
    const int64_t r = blockIdx.x;
    const uint8_t* row = reinterpret_cast<const uint8_t*>(c.latent) + (row0 + r) * kvq::row_bytes(Q);
    for (int j = threadIdx.x; j < kLatent; j += blockDim.x) dst[r * kLatent + j] = f2h(kvq_value<Q>(row, j));
}

/// The pool whose last member is pos0 + t: feature-wise softmax over its 4 members of (gate + ape), weighted keys.
template <class Position>
__global__ void dsa_pool_kernel(DsaCache c, const float* __restrict__ ape, Position pos0) {
    const int64_t pos = position_value(pos0) + blockIdx.x;
    if ((pos + 1) % kPool != 0) return;
    const int d = threadIdx.x;                         // 128 threads, one feature each
    const int64_t first = pos + 1 - kPool;
    float lg[kPool], mx = -CUDART_INF_F;
    for (int a = 0; a < kPool; ++a) {
        lg[a] = h2f(c.gate[dsa_raw_address(c, first + a) * kIdxDim + d]) + ape[a * kIdxDim + d];
        mx = fmaxf(mx, lg[a]);
    }
    float sum = 0.0f;
    for (int a = 0; a < kPool; ++a) sum += (lg[a] = expf(lg[a] - mx));
    float acc = 0.0f;
    for (int a = 0; a < kPool; ++a) acc += lg[a] / sum * h2f(c.key[dsa_raw_address(c, first + a) * kIdxDim + d]);
    c.pooled[(pos / kPool) * kIdxDim + d] = f2h(acc);
}

// ------------------------------------------------------------------------------------------------ scores

template <class Position>
__global__ void dsa_scores_kernel(DsaCache c, const float* __restrict__ iq, const float* __restrict__ w, Position pos0,
                                  int64_t max_pools, float* __restrict__ scores) {
    __shared__ float iqT[kIdxDim][kIdxHeads];          // [d][h]: lane h reads its head without bank conflicts
    __shared__ float row[kScoreWarps][kIdxDim];
    __shared__ float ws[kIdxHeads];
    const int t = blockIdx.y;
    for (int e = threadIdx.x; e < kIdxDim * kIdxHeads; e += blockDim.x) {
        const int h = e / kIdxDim, d = e % kIdxDim;
        iqT[d][h] = f16_round(iq[((size_t) t * kIdxHeads + h) * kIdxDim + d]);
    }
    if (threadIdx.x < kIdxHeads) ws[threadIdx.x] = w[(size_t) t * kIdxHeads + threadIdx.x];
    __syncthreads();
    const int64_t n_complete = (position_value(pos0) + t + 1) / kPool;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int k = 0; k < kPoolsPerWarp; ++k) {
        const int64_t p = (int64_t) blockIdx.x * kPoolsPerBlock + warp * kPoolsPerWarp + k;
        if (p >= max_pools) return;
        float s = -CUDART_INF_F;
        if (p < n_complete) {
            for (int d = lane; d < kIdxDim; d += 32) row[warp][d] = h2f(c.pooled[p * kIdxDim + d]);
            __syncwarp();
            float dot = 0.0f;
            for (int d = 0; d < kIdxDim; ++d) dot += iqT[d][lane] * row[warp][d];
            s = warp_sum(fmaxf(dot, 0.0f) * ws[lane]);
            __syncwarp();
        }
        if (lane == 0) scores[(size_t) t * max_pools + p] = s;
    }
}

/// Switch dsa_scores_compact: dsa_scores_kernel with the early exit.  pos0 is device memory here (the grid is
/// fixed when the decode graph is captured, so a block decides at run time), and the block reads iq into shared
/// only when part of its pool range is below the row's own n_complete.  The condition depends on blockIdx and
/// t alone, so the whole block takes it together: no barrier is skipped by one warp only.  A block that stays
/// writes every value dsa_scores_kernel writes for p < n_complete; the dropped ones are -inf beyond it, which
/// dsa_select_kernel never reads (p < n_complete only).
template <class Position>
__global__ void dsa_scores_kernel_compact(DsaCache c, const float* __restrict__ iq, const float* __restrict__ w,
                                          Position pos0, int64_t max_pools, float* __restrict__ scores) {
    __shared__ float iqT[kIdxDim][kIdxHeads];          // [d][h]: lane h reads its head without bank conflicts
    __shared__ float row[kScoreWarps][kIdxDim];
    __shared__ float ws[kIdxHeads];
    const int t = blockIdx.y;
    const int64_t n_complete = (position_value(pos0) + t + 1) / kPool;
    if ((int64_t) blockIdx.x * kPoolsPerBlock >= n_complete) return;   // every pool here is beyond the query's
    for (int e = threadIdx.x; e < kIdxDim * kIdxHeads; e += blockDim.x) {
        const int h = e / kIdxDim, d = e % kIdxDim;
        iqT[d][h] = f16_round(iq[((size_t) t * kIdxHeads + h) * kIdxDim + d]);
    }
    if (threadIdx.x < kIdxHeads) ws[threadIdx.x] = w[(size_t) t * kIdxHeads + threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int k = 0; k < kPoolsPerWarp; ++k) {
        const int64_t p = (int64_t) blockIdx.x * kPoolsPerBlock + warp * kPoolsPerWarp + k;
        if (p >= max_pools) return;
        float s = -CUDART_INF_F;
        if (p < n_complete) {
            for (int d = lane; d < kIdxDim; d += 32) row[warp][d] = h2f(c.pooled[p * kIdxDim + d]);
            __syncwarp();
            float dot = 0.0f;
            for (int d = 0; d < kIdxDim; ++d) dot += iqT[d][lane] * row[warp][d];
            s = warp_sum(fmaxf(dot, 0.0f) * ws[lane]);
            __syncwarp();
        }
        if (lane == 0) scores[(size_t) t * max_pools + p] = s;
    }
}

/// Build 3 A2 (opt-in --dsa-scores-reg): dsa_scores_kernel_compact with q in registers.  Every (t, p, h) dot is the same
/// 128-step chain dot = 0; dot += q[d] * r_p[d] for d = 0..127 (FFMA.FTZ, the first with RZ), q[d] = f16_round(iq) and
/// r_p[d] = h2f(pooled) as there, then warp_sum(fmaxf(dot, 0) * w[h]) with the same xor tree: the score of every
/// p < n_complete is bitwise the compact kernel's.  Block: 4 warps (lane = head), 32 pools per warp, Ilp pools at a time
/// as Ilp independent chains (they hide the FMA latency; each chain stays one serial chain).  The pooled rows go to
/// shared and are read as float4 broadcasts (1 LDS.128 per 4 FFMA per chain).  iqT (phase 1) and row (phase 2) share
/// one union: the second __syncthreads() keeps every warp's q copy ahead of the first row write.  The early exit is
/// block-uniform (before both barriers); after them a warp returns alone (only __syncwarp follows).
template <int Ilp, class Position>
__global__ void __launch_bounds__(kScoreRegWarps * 32)
dsa_scores_kernel_reg(DsaCache c, const float* __restrict__ iq, const float* __restrict__ w, Position pos0,
                      int64_t max_pools, float* __restrict__ scores) {
    static_assert(kScoreRegPoolsPerWarp % Ilp == 0, "a warp's pools are whole groups");
    static_assert(kIdxHeads == 32 && kIdxDim % 32 == 0 && kIdxDim % 4 == 0, "lane = head, float4 rows");
    union __align__(16) Smem {
        float iqT[kIdxDim][kIdxHeads];                     // phase 1: [d][h], 16,384 B
        float row[kScoreRegWarps][Ilp][kIdxDim];           // phase 2: each warp's Ilp pooled rows
    };
    __shared__ Smem sm;
    __shared__ float ws[kIdxHeads];
    const int t = blockIdx.y;
    const int64_t n_complete = (position_value(pos0) + t + 1) / kPool;
    if ((int64_t) blockIdx.x * kScoreRegPoolsPerBlock >= n_complete) return;   // block-uniform, before any barrier
    for (int e = threadIdx.x; e < kIdxDim * kIdxHeads; e += blockDim.x) {
        const int h = e / kIdxDim, d = e % kIdxDim;
        sm.iqT[d][h] = f16_round(iq[((size_t) t * kIdxHeads + h) * kIdxDim + d]);
    }
    if (threadIdx.x < kIdxHeads) ws[threadIdx.x] = w[(size_t) t * kIdxHeads + threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float q[kIdxDim];
#pragma unroll
    for (int d = 0; d < kIdxDim; ++d) q[d] = sm.iqT[d][lane];
    const float w_lane = ws[lane];
    __syncthreads();                                       // every q copy done before row overwrites iqT
    const int64_t base = (int64_t) blockIdx.x * kScoreRegPoolsPerBlock + (int64_t) warp * kScoreRegPoolsPerWarp;
    const int64_t lim = n_complete < max_pools ? n_complete : max_pools;
#pragma unroll 1
    for (int k = 0; k < kScoreRegPoolsPerWarp; k += Ilp) {
        const int64_t p0 = base + k;
        if (p0 >= max_pools) return;
        if (p0 + Ilp <= lim) {                             // a full group: Ilp chains at once
#pragma unroll
            for (int j = 0; j < Ilp; ++j)
#pragma unroll
                for (int i = 0; i < kIdxDim / 32; ++i)
                    sm.row[warp][j][lane + 32 * i] = h2f(c.pooled[(p0 + j) * kIdxDim + lane + 32 * i]);
            __syncwarp();
            float dot[Ilp];
#pragma unroll
            for (int j = 0; j < Ilp; ++j) dot[j] = 0.0f;
#pragma unroll
            for (int d = 0; d < kIdxDim; d += 4) {
                float4 rv[Ilp];
#pragma unroll
                for (int j = 0; j < Ilp; ++j) rv[j] = *reinterpret_cast<const float4*>(&sm.row[warp][j][d]);
#pragma unroll
                for (int j = 0; j < Ilp; ++j) {
                    dot[j] += q[d + 0] * rv[j].x;
                    dot[j] += q[d + 1] * rv[j].y;
                    dot[j] += q[d + 2] * rv[j].z;
                    dot[j] += q[d + 3] * rv[j].w;
                }
            }
            __syncwarp();                                  // the rows are read before the next group writes them
#pragma unroll
            for (int j = 0; j < Ilp; ++j) {
                const float s = warp_sum(fmaxf(dot[j], 0.0f) * w_lane);
                if (lane == 0) scores[(size_t) t * max_pools + (p0 + j)] = s;
            }
        } else {                                           // the row's end (or max_pools): one pool at a time
#pragma unroll 1
            for (int j = 0; j < Ilp; ++j) {
                const int64_t p = p0 + j;
                if (p >= max_pools) return;
                float s = -CUDART_INF_F;
                if (p < n_complete) {
#pragma unroll
                    for (int i = 0; i < kIdxDim / 32; ++i)
                        sm.row[warp][0][lane + 32 * i] = h2f(c.pooled[p * kIdxDim + lane + 32 * i]);
                    __syncwarp();
                    float dot = 0.0f;
#pragma unroll
                    for (int d = 0; d < kIdxDim; d += 4) {
                        const float4 rv = *reinterpret_cast<const float4*>(&sm.row[warp][0][d]);
                        dot += q[d + 0] * rv.x;
                        dot += q[d + 1] * rv.y;
                        dot += q[d + 2] * rv.z;
                        dot += q[d + 3] * rv.w;
                    }
                    s = warp_sum(fmaxf(dot, 0.0f) * w_lane);
                    __syncwarp();
                }
                if (lane == 0) scores[(size_t) t * max_pools + p] = s;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ selection

constexpr int kSelThreads = 512;

// BP1 experiment: only the exact value "1" opts in. Cached for this process so a
// captured graph and later launches cannot disagree after an environment edit.
bool dsa_parallel_eq_enabled() {
    static const bool enabled = [] {
        const char* value = sparsion::getenv_prefixed("STRATA_GLM_DSA_SELECT_PARALLEL_EQ");
        const bool on = value && std::strcmp(value, "1") == 0;
        std::fprintf(stderr, "glm BP1: dsa_select_parallel_eq=%d (process-fixed)\n", int(on));
        return on;
    }();
    return enabled;
}

__device__ __forceinline__ uint32_t order_key(float f) {   // larger float -> larger key
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

template <bool ParallelEq, class Position>
__global__ void __launch_bounds__(kSelThreads) dsa_select_kernel(const float* __restrict__ scores, Position pos0,
                                                                 int64_t max_pools, int32_t* __restrict__ sel,
                                                                 int32_t* __restrict__ n_sel) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_need;
    __shared__ int s_cnt_gt;
    __shared__ float key[kTopPools];
    __shared__ int idx[kTopPools];
    const int t = blockIdx.x, tid = threadIdx.x;
    const int64_t pos = position_value(pos0) + t;
    const int64_t n_complete = (pos + 1) / kPool;
    const float* sc = scores + (size_t) t * max_pools;
    const int n_top = (int) (n_complete < kTopPools ? n_complete : kTopPools);

    // threshold: the n_top-th largest key (radix select, 4 x 8 bits), only when there are more pools than slots
    uint32_t thr = 0;
    if (n_complete > kTopPools) {
        if (tid == 0) { s_prefix = 0; s_need = (uint32_t) kTopPools; }
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int b = tid; b < 256; b += blockDim.x) hist[b] = 0;
            __syncthreads();
            const uint32_t prefix = s_prefix;
            const uint32_t hi_mask = shift == 24 ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (int64_t p = tid; p < n_complete; p += blockDim.x) {
                const uint32_t k = order_key(sc[p]);
                if ((k & hi_mask) == prefix) atomicAdd(&hist[(k >> shift) & 0xFFu], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t need = s_need, acc = 0;
                int b = 255;
                for (; b > 0; --b) {
                    if (acc + hist[b] >= need) break;
                    acc += hist[b];
                }
                s_need = need - acc;
                s_prefix = prefix | ((uint32_t) b << shift);
            }
            __syncthreads();
        }
        thr = s_prefix;
    }
    // gather: every pool above the threshold, then pools equal to it by ascending index until n_top are taken
    if (tid == 0) s_cnt_gt = 0;
    for (int i = tid; i < kTopPools; i += blockDim.x) { key[i] = -CUDART_INF_F; idx[i] = 0x7FFFFFFF; }
    __syncthreads();
    if (n_complete <= kTopPools) {
        for (int64_t p = tid; p < n_complete; p += blockDim.x) { key[p] = sc[p]; idx[p] = (int) p; }
    } else {
        for (int64_t p = tid; p < n_complete; p += blockDim.x) {
            const uint32_t k = order_key(sc[p]);
            if (k > thr) { const int s = atomicAdd(&s_cnt_gt, 1); key[s] = sc[p]; idx[s] = (int) p; }
        }
        __syncthreads();
        const int n_eq = n_top - s_cnt_gt;
        // Isolated BP1: instantiate both paths; choose once on the host before graph capture.
        if constexpr (ParallelEq) {
        constexpr int kWarps = kSelThreads / 32;
        static_assert(kSelThreads % 32 == 0 && kWarps <= 32,
                      "parallel equal gather needs full warps and one prefix warp");
        __shared__ int eq_offsets[kWarps];
        const int lane = tid & 31, warp = tid >> 5;
        // Ordered, disjoint, contiguous warp segments; lanes read coalesced tiles.
        const int64_t per = ((n_complete + kSelThreads - 1) / kSelThreads) * 32;
        const int64_t lo = (int64_t) warp * per;
        const int64_t hi = lo + per < n_complete ? lo + per : n_complete;
        int eq_count = 0;
        for (int64_t base = lo; base < hi; base += 32) {
            const int64_t p = base + lane;
            const bool equal = p < hi && order_key(sc[p]) == thr;
            const unsigned mask = __ballot_sync(0xffffffffu, equal);
            eq_count += __popc(mask);                 // uniform within this warp
        }
        if (lane == 0) eq_offsets[warp] = eq_count;
        __syncthreads();
        if (warp == 0) {
            const int count = lane < kWarps ? eq_offsets[lane] : 0;
            int inclusive = count;
            for (int delta = 1; delta < 32; delta <<= 1) {
                const int prior = __shfl_up_sync(0xffffffffu, inclusive, delta);
                if (lane >= delta) inclusive += prior;
            }
            if (lane < kWarps) eq_offsets[lane] = inclusive - count;
        }
        __syncthreads();
        const int before = eq_offsets[warp];
        int seen = 0;
        // A warp can stop once all its remaining equal keys exceed the budget.
        // The loop condition is warp-uniform; all 32 lanes execute every ballot.
        for (int64_t base = lo; base < hi && before + seen < n_eq; base += 32) {
            const int64_t p = base + lane;
            const float value = p < hi ? sc[p] : 0.0f;
            const bool equal = p < hi && order_key(value) == thr;
            const unsigned mask = __ballot_sync(0xffffffffu, equal);
            const unsigned lower_lanes = (1u << lane) - 1u;
            const int rank = before + seen + __popc(mask & lower_lanes);
            if (equal && rank < n_eq) {
                key[s_cnt_gt + rank] = value;
                idx[s_cnt_gt + rank] = (int) p;
            }
            seen += __popc(mask);
        }
        } else {
        // equal keys: take the lowest indices (a serial scan by one thread; ties are rare)
        if (tid == 0) {
            int taken = 0;
            for (int64_t p = 0; p < n_complete && taken < n_eq; ++p)
                if (order_key(sc[p]) == thr) { key[s_cnt_gt + taken] = sc[p]; idx[s_cnt_gt + taken] = (int) p; ++taken; }
        }
        }
    }
    __syncthreads();
    // bitonic sort of the 512 slots: descending score, ascending pool index on ties; padding (-inf) sinks
    for (int size = 2; size <= kTopPools; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int i = tid, j = i ^ stride;
            if (j > i) {
                const bool desc = (i & size) == 0;
                const bool i_first = key[i] > key[j] || (key[i] == key[j] && idx[i] < idx[j]);
                if (desc != i_first) {
                    const float kk = key[i]; key[i] = key[j]; key[j] = kk;
                    const int ii = idx[i]; idx[i] = idx[j]; idx[j] = ii;
                }
            }
            __syncthreads();
        }
    }
    int32_t* out = sel + (size_t) t * kSelCap;
    for (int i = tid; i < kSelCap; i += blockDim.x) {
        int32_t cell = -1;
        if (i < n_top * kPool) {
            cell = idx[i / kPool] * kPool + (i % kPool);
        } else {
            const int k = i - n_top * kPool;                       // the tail: the incomplete pool's cells
            const int64_t first = n_complete * kPool;
            if (k < kPool - 1 && first + k <= pos) cell = (int32_t) (first + k);
        }
        out[i] = cell;
    }
    if (tid == 0) n_sel[t] = n_top * kPool + (int) (pos + 1 - n_complete * kPool);
}

// ------------------------------------------------------------------------------------------------ W219-A1 split select
// Two kernels, the same output as dsa_select_kernel bit for bit (DESIGN w240 §2.1).  The order is the strict total order
// p < q  <=>  K(p) > K(q) or (K(p) == K(q) and p < q), K = order_key.  dsa_select_kernel takes Top_512 of it (Prop. 1)
// and its output is a function of that set only (Prop. 2: the bitonic sort orders by float desc / index asc, a strict
// total order on distinct indices).  Lemma 3: Top_512 of the union of each chunk's Top_512 is Top_512 of the row.
//   K1 dsa_select_local_kernel  grid (nb, T): chunk b of row t writes its Top_512 (by the order above, not by float)
//                               to cand_*[t][b][0..cand_n) in ascending pool index (ordered compaction, no atomics).
//   K2 dsa_select_merge_kernel  grid T: the rule of dsa_select_kernel over the candidates (chunk order x ascending
//                               index = ascending index), then the same bitonic sort and the same cells.  A row with
//                               n_complete <= chunk skips K1 and K2 reads the scores directly (one kernel as today).

// exclusive prefix of `flag` over the block in thread order; `total` = the block's count.  Two barriers.
__device__ __forceinline__ int split_block_scan(bool flag, int* s_warp, int& total) {
    constexpr int kWarps = kSelThreads / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned m = __ballot_sync(0xffffffffu, flag);
    if (lane == 0) s_warp[warp] = __popc(m);
    __syncthreads();
    int before = 0, tot = 0;
    for (int w = 0; w < kWarps; ++w) {
        const int c = s_warp[w];
        before += w < warp ? c : 0;
        tot += c;
    }
    __syncthreads();                                         // s_warp is rewritten by the next call
    total = tot;
    return before + __popc(m & ((1u << lane) - 1u));
}

template <class Position>
__global__ void __launch_bounds__(kSelThreads) dsa_select_local_kernel(const float* __restrict__ scores, Position pos0,
                                                                       int64_t max_pools, int chunk, int nb,
                                                                       float* __restrict__ cand_key,
                                                                       int32_t* __restrict__ cand_idx,
                                                                       int32_t* __restrict__ cand_n) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_need;
    __shared__ int s_warp[kSelThreads / 32];
    const int b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int64_t pos = position_value(pos0) + t;
    const int64_t n_complete = (pos + 1) / kPool;
    if (n_complete <= chunk) return;                         // block-uniform: K2 takes the row directly
    const int64_t lo = (int64_t) b * chunk;
    if (lo >= n_complete) return;                            // block-uniform: a chunk beyond the row
    const int64_t hi = lo + chunk < n_complete ? lo + chunk : n_complete;
    const float* sc = scores + (size_t) t * max_pools;
    const size_t out0 = ((size_t) t * nb + b) * kTopPools;
    const bool all = hi - lo <= kTopPools;                   // the row's last chunk may be short: every pool is a candidate
    uint32_t thr = 0;
    int n_eq = 0;                                            // pools equal to thr this chunk keeps (lowest indices)
    if (!all) {                                              // the same radix select as dsa_select_kernel, over [lo, hi)
        if (tid == 0) { s_prefix = 0; s_need = (uint32_t) kTopPools; }
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
            __syncthreads();
            const uint32_t prefix = s_prefix;
            const uint32_t hi_mask = shift == 24 ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (int64_t p = lo + tid; p < hi; p += blockDim.x) {
                const uint32_t k = order_key(sc[p]);
                if ((k & hi_mask) == prefix) atomicAdd(&hist[(k >> shift) & 0xFFu], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t need = s_need, acc = 0;
                int bin = 255;
                for (; bin > 0; --bin) {
                    if (acc + hist[bin] >= need) break;
                    acc += hist[bin];
                }
                s_need = need - acc;
                s_prefix = prefix | ((uint32_t) bin << shift);
            }
            __syncthreads();
        }
        thr = s_prefix;
        n_eq = (int) s_need;                                 // = 512 - #{K > thr} in the chunk
    }
    // ordered compaction: tiles of 512 pools in index order, the kept ones written in index order
    int out = 0, eq_seen = 0;                                // block-uniform running counts
    for (int64_t base = lo; base < hi; base += kSelThreads) {
        const int64_t p = base + tid;
        const bool in = p < hi;
        const float v = in ? sc[p] : 0.0f;
        const uint32_t k = order_key(v);
        bool take = in;
        if (!all) {
            const bool eq = in && k == thr;
            int eq_tot = 0;
            const int eq_rank = eq_seen + split_block_scan(eq, s_warp, eq_tot);
            take = in && (k > thr || (eq && eq_rank < n_eq));
            eq_seen += eq_tot;
        }
        int tot = 0;
        const int at = out + split_block_scan(take, s_warp, tot);
        if (take) { cand_key[out0 + at] = v; cand_idx[out0 + at] = (int32_t) p; }
        out += tot;
    }
    if (tid == 0) cand_n[(size_t) t * nb + b] = out;
}

template <class Position>
__global__ void __launch_bounds__(kSelThreads) dsa_select_merge_kernel(const float* __restrict__ scores, Position pos0,
                                                                       int64_t max_pools, int chunk, int nb,
                                                                       const float* __restrict__ cand_key,
                                                                       const int32_t* __restrict__ cand_idx,
                                                                       const int32_t* __restrict__ cand_n,
                                                                       int32_t* __restrict__ sel,
                                                                       int32_t* __restrict__ n_sel) {
    constexpr int kWarps = kSelThreads / 32;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_need;
    __shared__ int s_cnt_gt;
    __shared__ float key[kTopPools];
    __shared__ int idx[kTopPools];
    __shared__ int s_cn[kSelSplitMaxBlocks];
    __shared__ int eq_offsets[kWarps];
    const int t = blockIdx.x, tid = threadIdx.x;
    const int64_t pos = position_value(pos0) + t;
    const int64_t n_complete = (pos + 1) / kPool;
    const float* sc = scores + (size_t) t * max_pools;
    const int n_top = (int) (n_complete < kTopPools ? n_complete : kTopPools);
    const bool direct = n_complete <= chunk;                 // K1 returned for this row: read the scores
    const int nact = direct ? 0 : (int) ((n_complete + chunk - 1) / chunk);
    const float* ck = cand_key + (size_t) t * nb * kTopPools;
    const int32_t* ci = cand_idx + (size_t) t * nb * kTopPools;
    for (int i = tid; i < nact; i += blockDim.x) s_cn[i] = cand_n[(size_t) t * nb + i];
    __syncthreads();
    // the sequence j = 0..M-1 in ascending pool index: the row itself, or chunk-major candidates (holes skipped)
    const int64_t M = direct ? n_complete : (int64_t) nact * kTopPools;
    auto valid = [&](int64_t j) { return direct ? j < n_complete : (int) (j & (kTopPools - 1)) < s_cn[j / kTopPools]; };
    auto value = [&](int64_t j) { return direct ? sc[j] : ck[j]; };
    auto index = [&](int64_t j) { return direct ? (int) j : (int) ci[j]; };

    uint32_t thr = 0;
    if (n_complete > kTopPools) {
        if (tid == 0) { s_prefix = 0; s_need = (uint32_t) kTopPools; }
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int b = tid; b < 256; b += blockDim.x) hist[b] = 0;
            __syncthreads();
            const uint32_t prefix = s_prefix;
            const uint32_t hi_mask = shift == 24 ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (int64_t j = tid; j < M; j += blockDim.x) {
                if (!valid(j)) continue;
                const uint32_t k = order_key(value(j));
                if ((k & hi_mask) == prefix) atomicAdd(&hist[(k >> shift) & 0xFFu], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t need = s_need, acc = 0;
                int b = 255;
                for (; b > 0; --b) {
                    if (acc + hist[b] >= need) break;
                    acc += hist[b];
                }
                s_need = need - acc;
                s_prefix = prefix | ((uint32_t) b << shift);
            }
            __syncthreads();
        }
        thr = s_prefix;
    }
    if (tid == 0) s_cnt_gt = 0;
    for (int i = tid; i < kTopPools; i += blockDim.x) { key[i] = -CUDART_INF_F; idx[i] = 0x7FFFFFFF; }
    __syncthreads();
    if (n_complete <= kTopPools) {                           // only on the direct path (chunk >= 512)
        for (int64_t p = tid; p < n_complete; p += blockDim.x) { key[p] = sc[p]; idx[p] = (int) p; }
    } else {
        for (int64_t j = tid; j < M; j += blockDim.x) {
            if (!valid(j)) continue;
            const float v = value(j);
            if (order_key(v) > thr) { const int s = atomicAdd(&s_cnt_gt, 1); key[s] = v; idx[s] = index(j); }
        }
        __syncthreads();
        const int n_eq = n_top - s_cnt_gt;
        // equal keys by ascending index: ordered, disjoint, contiguous warp segments of the sequence
        const int lane = tid & 31, warp = tid >> 5;
        const int64_t per = ((M + kSelThreads - 1) / kSelThreads) * 32;
        const int64_t lo = (int64_t) warp * per;
        const int64_t hi = lo + per < M ? lo + per : M;
        int eq_count = 0;
        for (int64_t base = lo; base < hi; base += 32) {
            const int64_t j = base + lane;
            const bool equal = j < hi && valid(j) && order_key(value(j)) == thr;
            eq_count += __popc(__ballot_sync(0xffffffffu, equal));
        }
        if (lane == 0) eq_offsets[warp] = eq_count;
        __syncthreads();
        if (warp == 0) {
            const int count = lane < kWarps ? eq_offsets[lane] : 0;
            int inclusive = count;
            for (int delta = 1; delta < 32; delta <<= 1) {
                const int prior = __shfl_up_sync(0xffffffffu, inclusive, delta);
                if (lane >= delta) inclusive += prior;
            }
            if (lane < kWarps) eq_offsets[lane] = inclusive - count;
        }
        __syncthreads();
        const int before = eq_offsets[warp];
        int seen = 0;
        for (int64_t base = lo; base < hi && before + seen < n_eq; base += 32) {
            const int64_t j = base + lane;
            const bool ok = j < hi && valid(j);
            const float v = ok ? value(j) : 0.0f;
            const bool equal = ok && order_key(v) == thr;
            const unsigned mask = __ballot_sync(0xffffffffu, equal);
            const int rank = before + seen + __popc(mask & ((1u << lane) - 1u));
            if (equal && rank < n_eq) { key[s_cnt_gt + rank] = v; idx[s_cnt_gt + rank] = index(j); }
            seen += __popc(mask);
        }
    }
    __syncthreads();
    // from here on dsa_select_kernel's code: the bitonic sort and the cells
    for (int size = 2; size <= kTopPools; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int i = tid, j = i ^ stride;
            if (j > i) {
                const bool desc = (i & size) == 0;
                const bool i_first = key[i] > key[j] || (key[i] == key[j] && idx[i] < idx[j]);
                if (desc != i_first) {
                    const float kk = key[i]; key[i] = key[j]; key[j] = kk;
                    const int ii = idx[i]; idx[i] = idx[j]; idx[j] = ii;
                }
            }
            __syncthreads();
        }
    }
    int32_t* outp = sel + (size_t) t * kSelCap;
    for (int i = tid; i < kSelCap; i += blockDim.x) {
        int32_t cell = -1;
        if (i < n_top * kPool) {
            cell = idx[i / kPool] * kPool + (i % kPool);
        } else {
            const int k = i - n_top * kPool;
            const int64_t first = n_complete * kPool;
            if (k < kPool - 1 && first + k <= pos) cell = (int32_t) (first + k);
        }
        outp[i] = cell;
    }
    if (tid == 0) n_sel[t] = n_top * kPool + (int) (pos + 1 - n_complete * kPool);
}

template <class Position>
void dsa_select_split_launch(const float* scores, Position pos0, int T, int64_t max_pools, int chunk, void* scratch,
                             int32_t* sel, int32_t* n_sel, void* stream) {
    if (!dsa_select_split_chunk_ok(chunk)) throw std::invalid_argument("dsa_select_split: chunk must be a multiple of 512 in 512..65536");
    const int nb = dsa_select_split_blocks(max_pools, chunk);
    if (nb > kSelSplitMaxBlocks) throw std::invalid_argument("dsa_select_split: max_pools / chunk exceeds kSelSplitMaxBlocks");
    if (!scratch) throw std::invalid_argument("dsa_select_split: no scratch");
    float* ck = (float*) scratch;
    int32_t* ci = (int32_t*) (ck + (size_t) T * nb * kTopPools);
    int32_t* cn = ci + (size_t) T * nb * kTopPools;
    dsa_select_local_kernel<<<dim3((unsigned) nb, (unsigned) T), kSelThreads, 0, S(stream)>>>(scores, pos0, max_pools,
                                                                                               chunk, nb, ck, ci, cn);
    dsa_select_merge_kernel<<<T, kSelThreads, 0, S(stream)>>>(scores, pos0, max_pools, chunk, nb, ck, ci, cn, sel, n_sel);
}

// ------------------------------------------------------------------------------------------------ attention

constexpr int kAttnChunk = 128;
constexpr int kAttnChunks = (kSelCap + kAttnChunk - 1) / kAttnChunk;     // 17
constexpr int kPartial = 2 + kLatent;                                    // m, l, acc[512]

/// One block per (head, chunk of 128 selected cells, token): the chunk's max, sum and weighted latent sum.
__global__ void __launch_bounds__(128) dsa_attn_partial_kernel(DsaCache c, const float* __restrict__ q_abs,
                                                               const int32_t* __restrict__ sel,
                                                               const int32_t* __restrict__ n_sel, float scale,
                                                               float* __restrict__ work) {
    __shared__ float q[kLatent];
    __shared__ float lg[kAttnChunk];
    __shared__ int cells[kAttnChunk];
    __shared__ float red[4];
    const int h = blockIdx.x, ch = blockIdx.y, t = blockIdx.z, tid = threadIdx.x;
    const int ns = n_sel[t];
    const int c0 = ch * kAttnChunk;
    float* part = work + (((size_t) t * kMlaHeads + h) * kAttnChunks + ch) * kPartial;
    if (c0 >= ns) {                                   // an empty chunk
        if (tid == 0) { part[0] = -CUDART_INF_F; part[1] = 0.0f; }
        for (int d = tid; d < kLatent; d += blockDim.x) part[2 + d] = 0.0f;
        return;
    }
    for (int d = tid; d < kLatent; d += blockDim.x)
        q[d] = f16_round(q_abs[((size_t) t * kMlaHeads + h) * kLatent + d]);   // the oracle's F16 dot
    const int n = min(kAttnChunk, ns - c0);
    const int32_t* sl = sel + (size_t) t * kSelCap + c0;
    // `sel` lists the pools' cells first and the tail after them; the padding (-1) only follows the tail
    for (int i = tid; i < kAttnChunk; i += blockDim.x) cells[i] = i < n ? sl[i] : -1;
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    for (int i = warp; i < kAttnChunk; i += 4) {
        float s = -CUDART_INF_F;
        if (cells[i] >= 0) {
            const uint16_t* lat = c.latent + (int64_t) cells[i] * kLatent;
            float dot = 0.0f;
            for (int d = lane; d < kLatent; d += 32) dot += q[d] * h2f(lat[d]);
            s = warp_sum(dot) * scale;
        }
        if (lane == 0) lg[i] = s;
    }
    __syncthreads();
    const float m = block_max(tid < kAttnChunk ? lg[tid] : -CUDART_INF_F, red);
    const float p = cells[tid] >= 0 ? expf(lg[tid] - m) : 0.0f;
    __syncthreads();
    lg[tid] = p;
    const float l = block_sum(p, red);
    // each thread accumulates 4 of the 512 latent features over the chunk's cells
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < n; ++i) {
        const uint16_t* lat = c.latent + (int64_t) cells[i] * kLatent + tid * 4;
        const float pi = lg[i];
        for (int k = 0; k < 4; ++k) acc[k] += pi * h2f(lat[k]);
    }
    if (tid == 0) { part[0] = m; part[1] = l; }
    for (int k = 0; k < 4; ++k) part[2 + tid * 4 + k] = acc[k];
}

/// dsa_attn_partial_kernel (opt-in, switch dsa_lean) without two redundant memory operations:
///  (1) an empty chunk writes only its max (-inf) and sum; its 512 weighted sums are left as they are in `work`
///      (dsa_attn_combine_kernel tests the chunk's max against -inf before it reads anything else of the chunk);
///  (2) the weighted sum reads a thread's 4 latent features of a cell with one 8-byte load instead of four 2-byte
///      loads (the launcher checks the 8-byte alignment of the latent base).
/// Every float operation, its operands and its order are the legacy kernel's (FFMA.FTZ(p_i, latent, acc_k), i
/// ascending, in the sm_120 production binary); the code up to the weighted sum is the legacy text.
__global__ void __launch_bounds__(128) dsa_attn_partial_lean_kernel(DsaCache c, const float* __restrict__ q_abs,
                                                                    const int32_t* __restrict__ sel,
                                                                    const int32_t* __restrict__ n_sel, float scale,
                                                                    float* __restrict__ work) {
    __shared__ float q[kLatent];
    __shared__ float lg[kAttnChunk];
    __shared__ int cells[kAttnChunk];
    __shared__ float red[4];
    const int h = blockIdx.x, ch = blockIdx.y, t = blockIdx.z, tid = threadIdx.x;
    const int ns = n_sel[t];
    const int c0 = ch * kAttnChunk;
    float* part = work + (((size_t) t * kMlaHeads + h) * kAttnChunks + ch) * kPartial;
    if (c0 >= ns) {                                   // an empty chunk: the combine reads part[0] only
        if (tid == 0) { part[0] = -CUDART_INF_F; part[1] = 0.0f; }
        return;
    }
    for (int d = tid; d < kLatent; d += blockDim.x)
        q[d] = f16_round(q_abs[((size_t) t * kMlaHeads + h) * kLatent + d]);   // the oracle's F16 dot
    const int n = min(kAttnChunk, ns - c0);
    const int32_t* sl = sel + (size_t) t * kSelCap + c0;
    // `sel` lists the pools' cells first and the tail after them; the padding (-1) only follows the tail
    for (int i = tid; i < kAttnChunk; i += blockDim.x) cells[i] = i < n ? sl[i] : -1;
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    for (int i = warp; i < kAttnChunk; i += 4) {
        float s = -CUDART_INF_F;
        if (cells[i] >= 0) {
            const uint16_t* lat = c.latent + (int64_t) cells[i] * kLatent;
            float dot = 0.0f;
            for (int d = lane; d < kLatent; d += 32) dot += q[d] * h2f(lat[d]);
            s = warp_sum(dot) * scale;
        }
        if (lane == 0) lg[i] = s;
    }
    __syncthreads();
    const float m = block_max(tid < kAttnChunk ? lg[tid] : -CUDART_INF_F, red);
    const float p = cells[tid] >= 0 ? expf(lg[tid] - m) : 0.0f;
    __syncthreads();
    lg[tid] = p;
    const float l = block_sum(p, red);
    // each thread accumulates 4 of the 512 latent features over the chunk's cells: one 8-byte load per cell
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int i = 0; i < n; ++i) {
        const uint64_t w = *(const uint64_t*) (c.latent + (int64_t) cells[i] * kLatent + tid * 4);
        const float pi = lg[i];
        acc0 = __fmaf_rn(pi, h2f((uint16_t) w), acc0);
        acc1 = __fmaf_rn(pi, h2f((uint16_t) (w >> 16)), acc1);
        acc2 = __fmaf_rn(pi, h2f((uint16_t) (w >> 32)), acc2);
        acc3 = __fmaf_rn(pi, h2f((uint16_t) (w >> 48)), acc3);
    }
    if (tid == 0) { part[0] = m; part[1] = l; }
    part[2 + tid * 4] = acc0;
    part[2 + tid * 4 + 1] = acc1;
    part[2 + tid * 4 + 2] = acc2;
    part[2 + tid * 4 + 3] = acc3;
}

/// Switch dsa_partial_v2 (GLM53FLASH-84): dsa_attn_partial_kernel with H heads (1, 2 or 4) of one token per block,
/// still 128 threads; grid dim3(kMlaHeads / H, kAttnChunks, T).  A latent row is loaded once and used for the H
/// heads: in the dot, lane L loads and converts latent[d] for d = L, L + 32, ... once and feeds it to H independent
/// chains (dot[j] += q[j][d] * x, d ascending, so each head's chain is the legacy chain with the same operands);
/// each head's warp butterfly is the legacy one; the max and sum of every head combine the head's 128 logits as
/// block_max / block_sum do (a butterfly per warp, then warps 0..3 ascending from -inf / 0, with a run-time trip
/// count like theirs so the compiler keeps the first fmaxf / add); in the weighted sum thread tid loads its four
/// features of a cell once (8 bytes, as dsa_attn_partial_lean_kernel) and accumulates them into the H heads' sums
/// (cells ascending, FFMA(p, latent, acc) as the legacy kernel).  Every float operation, its operands and its order
/// are therefore the legacy kernel's for every head, and part[] of every non-empty chunk and o_lat are bitwise the
/// legacy values.  The L2 traffic for the latent falls by H (the legacy kernel fetched every row once per head and
/// twice per block, 2 KB per (head, cell)), the F16 conversions and loads per (head, cell) fall by H as well, and
/// the H chains give the warp H-fold instruction-level parallelism in the dot and the butterflies.  The blocks
/// per launch fall by H, so for the decode (T = 1..3, 1088 legacy blocks) the engine can keep the legacy kernel
/// (knob dsa_partial_v2_min_t).  Memory operations are dsa_attn_partial_lean_kernel's: an empty chunk writes the H
/// heads' max and sum only (the combine reads part[0] first) and the launcher checks the latent base's 8-byte
/// alignment.  `sel`, n_sel[t] and the cells are read once per block, not once per head.
/// Registers: 12 blocks/SM (48 warps, the legacy occupancy) cap the kernel at 40 registers; H = 4 needs more (16
/// accumulators in the weighted sum: it spilled at 40), so it runs 8 blocks/SM (32 warps) with up to 64.
template <int H>
__global__ void __launch_bounds__(128, H == 4 ? 8 : 12) dsa_attn_partial_v2_kernel(DsaCache c,
                                                                                    const float* __restrict__ q_abs,
                                                                                    const int32_t* __restrict__ sel,
                                                                                    const int32_t* __restrict__ n_sel,
                                                                                    float scale,
                                                                                    float* __restrict__ work) {
    static_assert(H == 1 || H == 2 || H == 4, "dsa_attn_partial_v2_kernel: 1, 2 or 4 heads per block");
    constexpr size_t kHeadStride = (size_t) kAttnChunks * kPartial;     // part[] of head h0 + j is part + j * this
    __shared__ float q[H][kLatent];
    __shared__ float lg[H][kAttnChunk];
    __shared__ int cells[kAttnChunk];
    __shared__ float red[H][4];
    const int hg = blockIdx.x, ch = blockIdx.y, t = blockIdx.z, tid = threadIdx.x;
    const int h0 = hg * H;
    const int ns = n_sel[t];
    const int c0 = ch * kAttnChunk;
    float* part = work + (((size_t) t * kMlaHeads + h0) * kAttnChunks + ch) * kPartial;
    if (c0 >= ns) {                                   // an empty chunk: the combine reads part[0] only
        if (tid < H) { part[tid * kHeadStride] = -CUDART_INF_F; part[tid * kHeadStride + 1] = 0.0f; }
        return;
    }
    for (int e = tid; e < H * kLatent; e += blockDim.x)                // the H heads' q are contiguous in q_abs
        q[e / kLatent][e % kLatent] = f16_round(q_abs[((size_t) t * kMlaHeads + h0) * kLatent + e]);   // the oracle's F16 dot
    const int n = min(kAttnChunk, ns - c0);
    const int32_t* sl = sel + (size_t) t * kSelCap + c0;
    // `sel` lists the pools' cells first and the tail after them; the padding (-1) only follows the tail
    for (int i = tid; i < kAttnChunk; i += blockDim.x) cells[i] = i < n ? sl[i] : -1;
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    for (int i = warp; i < kAttnChunk; i += 4) {
        if (cells[i] >= 0) {
            const uint16_t* lat = c.latent + (int64_t) cells[i] * kLatent;
            float dot[H];
#pragma unroll
            for (int j = 0; j < H; ++j) dot[j] = 0.0f;
#pragma unroll                                        // all 16 loads of the row in flight at once (the legacy shape)
            for (int d = lane; d < kLatent; d += 32) {
                const float x = h2f(lat[d]);          // one load and one conversion for the H heads
#pragma unroll
                for (int j = 0; j < H; ++j) dot[j] += q[j][d] * x;
            }
#pragma unroll
            for (int j = 0; j < H; ++j) {
                const float s = warp_sum(dot[j]) * scale;
                if (lane == 0) lg[j][i] = s;
            }
        } else if (lane < H) {
            lg[lane][i] = -CUDART_INF_F;
        }
    }
    __syncthreads();
    // every head's max and sum: block_max / block_sum of the legacy kernel over the head's 128 logits
    const int nw = (int) (blockDim.x >> 5);
    float m[H], p[H];
#pragma unroll
    for (int j = 0; j < H; ++j) {
        const float v = warp_max(lg[j][tid]);
        if (lane == 0) red[j][warp] = v;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < H; ++j) {
        m[j] = -CUDART_INF_F;
#pragma unroll 1                                      // a compact loop (a run-time trip count: no unroll-by-4 code)
        for (int w = 0; w < nw; ++w) m[j] = fmaxf(m[j], red[j][w]);
        p[j] = cells[tid] >= 0 ? expf(lg[j][tid] - m[j]) : 0.0f;
        if (tid == 0) part[j * kHeadStride] = m[j];
    }
    __syncthreads();                                  // every read of the logits and of the max partials is done
#pragma unroll
    for (int j = 0; j < H; ++j) {
        lg[j][tid] = p[j];
        const float v = warp_sum(p[j]);
        if (lane == 0) red[j][warp] = v;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < H; ++j) {
        float l = 0.0f;
#pragma unroll 1
        for (int w = 0; w < nw; ++w) l += red[j][w];
        if (tid == 0) part[j * kHeadStride + 1] = l;
    }
    // thread tid accumulates features 4 * tid .. 4 * tid + 3 of the H heads over the chunk's cells ascending: one
    // 8-byte load and four conversions per cell, H x 4 FFMA
    float acc[H][4];
#pragma unroll
    for (int j = 0; j < H; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    for (int i = 0; i < n; ++i) {
        const uint64_t w = *(const uint64_t*) (c.latent + (int64_t) cells[i] * kLatent + tid * 4);
        const float x0 = h2f((uint16_t) w), x1 = h2f((uint16_t) (w >> 16));
        const float x2 = h2f((uint16_t) (w >> 32)), x3 = h2f((uint16_t) (w >> 48));
#pragma unroll
        for (int j = 0; j < H; ++j) {
            const float pi = lg[j][i];
            acc[j][0] = __fmaf_rn(pi, x0, acc[j][0]);
            acc[j][1] = __fmaf_rn(pi, x1, acc[j][1]);
            acc[j][2] = __fmaf_rn(pi, x2, acc[j][2]);
            acc[j][3] = __fmaf_rn(pi, x3, acc[j][3]);
        }
    }
#pragma unroll
    for (int j = 0; j < H; ++j) {
        float* pj = part + j * kHeadStride;
        pj[2 + tid * 4] = acc[j][0];
        pj[2 + tid * 4 + 1] = acc[j][1];
        pj[2 + tid * 4 + 2] = acc[j][2];
        pj[2 + tid * 4 + 3] = acc[j][3];
    }
}

/// KV cache quantization (q8 / q4): dsa_attn_partial_lean_kernel over a quantized latent (its memory operations: an
/// empty chunk writes max and sum only).  The dot: lane L reads elements L + 32k (k = group) of a row and dequantizes
/// them with the group's scale; the weighted sum: thread tid's features 4 tid .. 4 tid + 3 lie in group tid / 8, one
/// 4-byte (q8) / 2-byte (q4) load per cell.  Accumulation order and F32 arithmetic follow the legacy kernel; only the
/// latent values are the dequantized ones.
template <int Q>
__global__ void __launch_bounds__(128) dsa_attn_partial_q_kernel(DsaCache c, const float* __restrict__ q_abs,
                                                                 const int32_t* __restrict__ sel,
                                                                 const int32_t* __restrict__ n_sel, float scale,
                                                                 float* __restrict__ work) {
    constexpr int64_t RB = kvq::row_bytes(Q);
    constexpr int SO = kvq::scale_offset(Q);
    __shared__ float q[kLatent];
    __shared__ float lg[kAttnChunk];
    __shared__ int cells[kAttnChunk];
    __shared__ float red[4];
    const int h = blockIdx.x, ch = blockIdx.y, t = blockIdx.z, tid = threadIdx.x;
    const int ns = n_sel[t];
    const int c0 = ch * kAttnChunk;
    float* part = work + (((size_t) t * kMlaHeads + h) * kAttnChunks + ch) * kPartial;
    if (c0 >= ns) {                                   // an empty chunk: the combine reads part[0] only
        if (tid == 0) { part[0] = -CUDART_INF_F; part[1] = 0.0f; }
        return;
    }
    for (int d = tid; d < kLatent; d += blockDim.x)
        q[d] = f16_round(q_abs[((size_t) t * kMlaHeads + h) * kLatent + d]);   // the oracle's F16 dot
    const int n = min(kAttnChunk, ns - c0);
    const int32_t* sl = sel + (size_t) t * kSelCap + c0;
    for (int i = tid; i < kAttnChunk; i += blockDim.x) cells[i] = i < n ? sl[i] : -1;
    __syncthreads();
    const uint8_t* base = reinterpret_cast<const uint8_t*>(c.latent);
    const int warp = tid >> 5, lane = tid & 31;
    for (int i = warp; i < kAttnChunk; i += 4) {
        float s = -CUDART_INF_F;
        if (cells[i] >= 0) {
            const uint8_t* row = base + (int64_t) cells[i] * RB;
            const uint16_t* sc = (const uint16_t*) (row + SO);
            float dot = 0.0f;
#pragma unroll
            for (int k = 0; k < kvq::kGroups; ++k) {
                const int d = lane + 32 * k;
                const float dk = h2f(sc[k]);
                float x;
                if constexpr (Q == kvq::kQ8) x = kvq::q8_value((int8_t) row[d], dk);
                else {
                    const uint8_t b = row[d >> 1];
                    x = kvq::q4_value((d & 1) ? (b >> 4) : (b & 15), dk);
                }
                dot += q[d] * x;
            }
            s = warp_sum(dot) * scale;
        }
        if (lane == 0) lg[i] = s;
    }
    __syncthreads();
    const float m = block_max(tid < kAttnChunk ? lg[tid] : -CUDART_INF_F, red);
    const float p = cells[tid] >= 0 ? expf(lg[tid] - m) : 0.0f;
    __syncthreads();
    lg[tid] = p;
    const float l = block_sum(p, red);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const int g = tid >> 3;                           // features 4 tid .. 4 tid + 3: group tid / 8
    for (int i = 0; i < n; ++i) {
        const uint8_t* row = base + (int64_t) cells[i] * RB;
        const float dg = h2f(*(const uint16_t*) (row + SO + 2 * g));
        float x0, x1, x2, x3;
        if constexpr (Q == kvq::kQ8) {
            const uint32_t w = *(const uint32_t*) (row + tid * 4);
            x0 = kvq::q8_value((int8_t) (w & 0xFFu), dg);
            x1 = kvq::q8_value((int8_t) ((w >> 8) & 0xFFu), dg);
            x2 = kvq::q8_value((int8_t) ((w >> 16) & 0xFFu), dg);
            x3 = kvq::q8_value((int8_t) (w >> 24), dg);
        } else {
            const uint32_t w = *(const uint16_t*) (row + tid * 2);
            x0 = kvq::q4_value((int) (w & 15u), dg);
            x1 = kvq::q4_value((int) ((w >> 4) & 15u), dg);
            x2 = kvq::q4_value((int) ((w >> 8) & 15u), dg);
            x3 = kvq::q4_value((int) ((w >> 12) & 15u), dg);
        }
        const float pi = lg[i];
        acc0 = __fmaf_rn(pi, x0, acc0);
        acc1 = __fmaf_rn(pi, x1, acc1);
        acc2 = __fmaf_rn(pi, x2, acc2);
        acc3 = __fmaf_rn(pi, x3, acc3);
    }
    if (tid == 0) { part[0] = m; part[1] = l; }
    part[2 + tid * 4] = acc0;
    part[2 + tid * 4 + 1] = acc1;
    part[2 + tid * 4 + 2] = acc2;
    part[2 + tid * 4 + 3] = acc3;
}

/// Multi-head (H in {1, 2, 4}) quantized (Q in {kQ8, kQ4}) DSA partial attention: one 128-thread block covers H
/// consecutive heads of one token, loading and dequantizing each latent row once into registers and sharing it across
/// the H heads.  Grid: dim3(kMlaHeads / H, kAttnChunks, T).  Static shared memory matches dsa_attn_partial_v2_kernel
/// (10,816 B at H=4, 0 extra staging smem).  Every per-head float operation, operand and accumulation order matches
/// dsa_attn_partial_q_kernel<Q> bitwise (scale preload via warp __shfl_sync preserves IEEE F32 bits; cells[i] >= 0 is
/// warp-uniform; Phase 2 uses the same runtime-nw unroll-1 reductions; Phase 3 uses __fmaf_rn in ascending cell order).
/// Precondition: DsaCache::latent is at least 4-byte aligned for Q8 and 2-byte aligned for Q4 (cudaMalloc is 256 B).
template <int H, int Q>
__global__ void __launch_bounds__(128, H == 4 ? 8 : 12) dsa_attn_partial_v2_q_kernel(DsaCache c,
                                                                                     const float* __restrict__ q_abs,
                                                                                     const int32_t* __restrict__ sel,
                                                                                     const int32_t* __restrict__ n_sel,
                                                                                     float scale,
                                                                                     float* __restrict__ work) {
    static_assert(H == 1 || H == 2 || H == 4, "dsa_attn_partial_v2_q_kernel: 1, 2 or 4 heads per block");
    static_assert(Q == kvq::kQ8 || Q == kvq::kQ4, "dsa_attn_partial_v2_q_kernel: Q8 or Q4 only");
    constexpr int64_t RB = kvq::row_bytes(Q);
    constexpr int SO = kvq::scale_offset(Q);
    constexpr size_t kHeadStride = (size_t) kAttnChunks * kPartial;     // part[] of head h0 + j is part + j * this
    __shared__ float q[H][kLatent];
    __shared__ float lg[H][kAttnChunk];
    __shared__ int cells[kAttnChunk];
    __shared__ float red[H][4];
    const int hg = blockIdx.x, ch = blockIdx.y, t = blockIdx.z, tid = threadIdx.x;
    const int h0 = hg * H;
    const int ns = n_sel[t];
    const int c0 = ch * kAttnChunk;
    float* part = work + (((size_t) t * kMlaHeads + h0) * kAttnChunks + ch) * kPartial;
    if (c0 >= ns) {                                   // an empty chunk: the combine reads part[0] only
        if (tid < H) { part[tid * kHeadStride] = -CUDART_INF_F; part[tid * kHeadStride + 1] = 0.0f; }
        return;
    }
    for (int e = tid; e < H * kLatent; e += blockDim.x)
        q[e / kLatent][e % kLatent] = f16_round(q_abs[((size_t) t * kMlaHeads + h0) * kLatent + e]);
    const int n = min(kAttnChunk, ns - c0);
    const int32_t* sl = sel + (size_t) t * kSelCap + c0;
    for (int i = tid; i < kAttnChunk; i += blockDim.x) cells[i] = i < n ? sl[i] : -1;
    __syncthreads();
    const uint8_t* base = reinterpret_cast<const uint8_t*>(c.latent);
    const int warp = tid >> 5, lane = tid & 31;
    for (int i = warp; i < kAttnChunk; i += 4) {
        if (cells[i] >= 0) {                          // warp-uniform: all 32 lanes inspect the same cells[i]
            const uint8_t* row = base + (int64_t) cells[i] * RB;
            const uint16_t* sc = reinterpret_cast<const uint16_t*>(row + SO);
            const float d_lane = lane < kvq::kGroups ? h2f(sc[lane]) : 0.0f;
            float dot[H];
#pragma unroll
            for (int j = 0; j < H; ++j) dot[j] = 0.0f;
#pragma unroll
            for (int k = 0; k < kvq::kGroups; ++k) {
                const int d = lane + 32 * k;
                const float dk = __shfl_sync(0xFFFFFFFFu, d_lane, k);
                float x;
                if constexpr (Q == kvq::kQ8) {
                    x = kvq::q8_value((int8_t) row[d], dk);
                } else {
                    const uint8_t b = row[d >> 1];
                    x = kvq::q4_value((d & 1) ? (b >> 4) : (b & 15), dk);
                }
#pragma unroll
                for (int j = 0; j < H; ++j) dot[j] += q[j][d] * x;
            }
#pragma unroll
            for (int j = 0; j < H; ++j) {
                const float s = warp_sum(dot[j]) * scale;
                if (lane == 0) lg[j][i] = s;
            }
        } else if (lane < H) {
            lg[lane][i] = -CUDART_INF_F;
        }
    }
    __syncthreads();
    // every head's max and sum: matches block_max / block_sum of dsa_attn_partial_q_kernel bitwise
    const int nw = (int) (blockDim.x >> 5);
    float m[H], p[H];
#pragma unroll
    for (int j = 0; j < H; ++j) {
        const float v = warp_max(lg[j][tid]);
        if (lane == 0) red[j][warp] = v;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < H; ++j) {
        m[j] = -CUDART_INF_F;
#pragma unroll 1
        for (int w = 0; w < nw; ++w) m[j] = fmaxf(m[j], red[j][w]);
        p[j] = cells[tid] >= 0 ? expf(lg[j][tid] - m[j]) : 0.0f;
        if (tid == 0) part[j * kHeadStride] = m[j];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < H; ++j) {
        lg[j][tid] = p[j];
        const float v = warp_sum(p[j]);
        if (lane == 0) red[j][warp] = v;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < H; ++j) {
        float l = 0.0f;
#pragma unroll 1
        for (int w = 0; w < nw; ++w) l += red[j][w];
        if (tid == 0) part[j * kHeadStride + 1] = l;
    }
    // thread tid accumulates features 4 * tid .. 4 * tid + 3 (all in group tid / 8) for all H heads
    float acc[H][4];
#pragma unroll
    for (int j = 0; j < H; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    const int g = tid >> 3;
    for (int i = 0; i < n; ++i) {
        const uint8_t* row = base + (int64_t) cells[i] * RB;
        const float dg = h2f(*reinterpret_cast<const uint16_t*>(row + SO + 2 * g));
        float x0, x1, x2, x3;
        if constexpr (Q == kvq::kQ8) {
            const uint32_t w = *reinterpret_cast<const uint32_t*>(row + tid * 4);
            x0 = kvq::q8_value((int8_t) (w & 0xFFu), dg);
            x1 = kvq::q8_value((int8_t) ((w >> 8) & 0xFFu), dg);
            x2 = kvq::q8_value((int8_t) ((w >> 16) & 0xFFu), dg);
            x3 = kvq::q8_value((int8_t) (w >> 24), dg);
        } else {
            const uint32_t w = *reinterpret_cast<const uint16_t*>(row + tid * 2);
            x0 = kvq::q4_value((int) (w & 15u), dg);
            x1 = kvq::q4_value((int) ((w >> 4) & 15u), dg);
            x2 = kvq::q4_value((int) ((w >> 8) & 15u), dg);
            x3 = kvq::q4_value((int) ((w >> 12) & 15u), dg);
        }
#pragma unroll
        for (int j = 0; j < H; ++j) {
            const float pi = lg[j][i];
            acc[j][0] = __fmaf_rn(pi, x0, acc[j][0]);
            acc[j][1] = __fmaf_rn(pi, x1, acc[j][1]);
            acc[j][2] = __fmaf_rn(pi, x2, acc[j][2]);
            acc[j][3] = __fmaf_rn(pi, x3, acc[j][3]);
        }
    }
#pragma unroll
    for (int j = 0; j < H; ++j) {
        float* pj = part + j * kHeadStride;
        pj[2 + tid * 4] = acc[j][0];
        pj[2 + tid * 4 + 1] = acc[j][1];
        pj[2 + tid * 4 + 2] = acc[j][2];
        pj[2 + tid * 4 + 3] = acc[j][3];
    }
}

__global__ void __launch_bounds__(128) dsa_attn_combine_kernel(const float* __restrict__ work, float* __restrict__ o_lat) {
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float* part = work + ((size_t) t * kMlaHeads + h) * kAttnChunks * kPartial;
    float M = -CUDART_INF_F;
    for (int ch = 0; ch < kAttnChunks; ++ch) M = fmaxf(M, part[ch * kPartial]);
    float L = 0.0f, acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int ch = 0; ch < kAttnChunks; ++ch) {
        const float m = part[ch * kPartial];
        if (m == -CUDART_INF_F) continue;
        const float f = expf(m - M);
        L += part[ch * kPartial + 1] * f;
        for (int k = 0; k < 4; ++k) acc[k] += part[ch * kPartial + 2 + tid * 4 + k] * f;
    }
    float* o = o_lat + ((size_t) t * kMlaHeads + h) * kLatent;
    for (int k = 0; k < 4; ++k) o[tid * 4 + k] = acc[k] / L;
}

// ------------------------------------------------------------------------------------ host-pinned sparse latent KV

/// Direct-write FP16 append to GPU raw key/gate, mapped host_latent_d, and (for the trailing <= hot_cap rows) hot_ring.
/// Restricting hot_ring writes to t >= T - hot_cap guarantees distinct ring slots even when 0 < hot_cap < T.
template <class Position>
__global__ void __launch_bounds__(kIdxDim)
dsa_write_host_kernel(DsaCache c, DsaHostLayer h, const float* __restrict__ key, const float* __restrict__ gate,
                      const float* __restrict__ latent, Position pos0, int T) {
    const int t = blockIdx.x, i = threadIdx.x;          // 128 threads
    const int64_t pos = position_value(pos0) + t;
    const int64_t raw = dsa_raw_address(c, pos);
    c.key[raw * kIdxDim + i] = f2h(key[(size_t) t * kIdxDim + i]);
    c.gate[raw * kIdxDim + i] = f2h(gate[(size_t) t * kIdxDim + i]);
    const float* src_lat = latent + (size_t) t * kLatent + i * 4;
    const uint64_t packed =
        static_cast<uint64_t>(f2h(src_lat[0])) |
        (static_cast<uint64_t>(f2h(src_lat[1])) << 16) |
        (static_cast<uint64_t>(f2h(src_lat[2])) << 32) |
        (static_cast<uint64_t>(f2h(src_lat[3])) << 48);
    constexpr int64_t kFp16RowBytes = int64_t(kLatent) * 2;
    *reinterpret_cast<uint64_t*>(h.host_latent_d + pos * kFp16RowBytes + i * 8) = packed;
    if (h.hot_ring && h.hot_cap > 0 && t >= T - h.hot_cap) {
        const int64_t slot = pos & int64_t(h.hot_cap - 1);
        *reinterpret_cast<uint64_t*>(h.hot_ring + slot * kFp16RowBytes + i * 8) = packed;
    }
}

/// Direct-write quantized (Q8 / Q4) append: quantizes into shared memory using kvq_group<Q> (bitwise identical to
/// dsa_write_q_kernel), then emits coalesced 128-bit uint4 stores to host_latent_d and (when active) hot_ring.
template <int Q, class Position>
__global__ void __launch_bounds__(kIdxDim)
dsa_write_q_host_kernel(DsaCache c, DsaHostLayer h, const float* __restrict__ key, const float* __restrict__ gate,
                        const float* __restrict__ latent, Position pos0, int T) {
    constexpr int64_t RB = kvq::row_bytes(Q);
    constexpr int kVecCount = int(RB >> 4);             // 34 (Q8) or 18 (Q4)
    __shared__ __align__(16) uint8_t s_row[RB];
    const int t = blockIdx.x, i = threadIdx.x;          // 128 threads = 4 warps
    const int64_t pos = position_value(pos0) + t;
    const int64_t raw = dsa_raw_address(c, pos);
    c.key[raw * kIdxDim + i] = f2h(key[(size_t) t * kIdxDim + i]);
    c.gate[raw * kIdxDim + i] = f2h(gate[(size_t) t * kIdxDim + i]);
    const int warp = i >> 5, lane = i & 31;
    for (int g = warp; g < kvq::kGroups; g += 4) {
        kvq_group<Q>(latent[(size_t) t * kLatent + g * kvq::kGroup + lane], lane, s_row, g);
    }
    __syncthreads();
    if (i < kVecCount) {
        const uint4 v = reinterpret_cast<const uint4*>(s_row)[i];
        reinterpret_cast<uint4*>(h.host_latent_d + pos * RB)[i] = v;
        if (h.hot_ring && h.hot_cap > 0 && t >= T - h.hot_cap) {
            const int64_t slot = pos & int64_t(h.hot_cap - 1);
            reinterpret_cast<uint4*>(h.hot_ring + slot * RB)[i] = v;
        }
    }
}

/// Fibonacci multiplicative hash mapping a pool ID to [0, 4095] using the upper 12 bits for better mixing.
__device__ __forceinline__ uint32_t host_pool_hash(int32_t pid) {
    return (static_cast<uint32_t>(pid) * 2654435761u) >> 20;
}

/// 1-CTA (512-thread) pool deduplication and cell remapping for T in [1, 4] queries (<= 2052 unique pools).
/// Excludes negative cell entries before pool shifting, validates cell < min(cap, pos_end) (rejecting future cells
/// inside an incomplete trailing pool or pos_end <= 0), sorts unique pools ascending when SortPools is true
/// (reusing ht_val[4096] as scratch so total static smem stays ~40 KiB < 48 KiB), and fails closed on any error
/// (n_unique=0, n_sel_staged=0, sel_staged=-1, atomicOr to d_dedup_err).
template <bool SortPools, class Position>
__global__ void __launch_bounds__(kSelThreads)
dsa_host_dedup_remap_kernel(const int32_t* __restrict__ sel,
                            const int32_t* __restrict__ n_sel,
                            int T,
                            int64_t cap,
                            Position pos0_arg,
                            int T_append,
                            int32_t stage_pool_cap,
                            int32_t* __restrict__ sel_staged,
                            int32_t* __restrict__ n_sel_staged,
                            int32_t* __restrict__ uniq_pools_out,
                            int32_t* __restrict__ n_unique_out,
                            uint32_t* __restrict__ d_dedup_err) {
    constexpr int kHashCap = 4096;
    constexpr uint32_t kHashMask = kHashCap - 1u;
    __shared__ int32_t ht_key[kHashCap];
    __shared__ int32_t ht_val[kHashCap];
    __shared__ int32_t s_uniq[DsaHostStage::kDecMaxPools];
    __shared__ int32_t s_count;
    __shared__ uint32_t s_err;

    const int tid = threadIdx.x;
    for (int i = tid; i < kHashCap; i += kSelThreads) ht_key[i] = -1;
    if (tid == 0) {
        s_count = 0;
        s_err = 0u;
    }
    __syncthreads();

    if (tid < T) {
        const int ns = n_sel[tid];
        if (ns < 0 || ns > kSelCap) atomicOr(&s_err, kDsaHostErrBadNsel);
    }
    __syncthreads();

    const int64_t pos_end = position_value(pos0_arg) + int64_t(T_append);
    const int64_t cell_lim = pos_end < cap ? pos_end : cap;
    const int total_cells = T * kSelCap;
    const int eff_cap = stage_pool_cap < DsaHostStage::kDecMaxPools ? stage_pool_cap : DsaHostStage::kDecMaxPools;

    // Phase A: union insertion of all valid pool IDs with consecutive-duplicate fast skip.
    for (int idx = tid; idx < total_cells; idx += kSelThreads) {
        const int t = idx / kSelCap;
        const int j = idx - t * kSelCap;
        int ns = n_sel[t];
        if (ns < 0) ns = 0;
        if (ns > kSelCap) ns = kSelCap;
        if (j >= ns) continue;
        const int32_t cell = sel[idx];
        if (cell < 0) continue;                         // negative padding excluded before >> 2
        if (int64_t(cell) >= cell_lim) {
            atomicOr(&s_err, kDsaHostErrBadCell);
            continue;
        }
        const int32_t pid = cell >> 2;
        if (j > 0) {
            const int32_t prev = sel[idx - 1];
            if (prev >= 0 && int64_t(prev) < cell_lim && (prev >> 2) == pid) continue;
        }
        uint32_t slot = host_pool_hash(pid);
        bool done = false;
        for (int probe = 0; probe < kHashCap; ++probe) {
            const int32_t old = atomicCAS(&ht_key[slot], -1, pid);
            if (old == -1) {
                const int u = atomicAdd(&s_count, 1);
                if (u < eff_cap) {
                    s_uniq[u] = pid;
                } else {
                    atomicOr(&s_err, kDsaHostErrOverflow);
                }
                done = true;
                break;
            }
            if (old == pid) {
                done = true;
                break;
            }
            slot = (slot + 1u) & kHashMask;
        }
        if (!done) atomicOr(&s_err, kDsaHostErrProbeFull);
    }
    __syncthreads();

    // Snapshot s_err into a register and synchronize before any warp can enter Publish and write s_err.
    const uint32_t err0 = s_err;
    __syncthreads();
    if (err0 != 0u) {
        if (tid == 0) {
            *n_unique_out = 0;
            atomicOr(d_dedup_err, err0);
        }
        if (tid < T) n_sel_staged[tid] = 0;
        for (int idx = tid; idx < total_cells; idx += kSelThreads) sel_staged[idx] = -1;
        return;
    }

    // Phase B: optional deterministic ascending sort of all n_u pools (handles up to 2052 via power-of-two <= 4096).
    const int n_u = s_count;
    if constexpr (SortPools) {
        if (n_u > 1) {
            int sort_n = 2;
            while (sort_n < n_u) sort_n <<= 1;          // <= 4096 since n_u <= 2052
            for (int i = tid; i < sort_n; i += kSelThreads) {
                ht_val[i] = i < n_u ? s_uniq[i] : 0x7FFFFFFF;
            }
            __syncthreads();
            const int half_n = sort_n >> 1;
            for (int size = 2; size <= sort_n; size <<= 1) {
                for (int stride = size >> 1; stride > 0; stride >>= 1) {
                    const int low_mask = stride - 1;
                    for (int k = tid; k < half_n; k += kSelThreads) {
                        const int i = ((k & ~low_mask) << 1) | (k & low_mask);
                        const int j = i | stride;
                        const bool asc = (i & size) == 0;
                        const int32_t a = ht_val[i];
                        const int32_t b = ht_val[j];
                        if (asc ? (a > b) : (a < b)) {
                            ht_val[i] = b;
                            ht_val[j] = a;
                        }
                    }
                    __syncthreads();
                }
            }
            for (int i = tid; i < n_u; i += kSelThreads) s_uniq[i] = ht_val[i];
            __syncthreads();
        }
    }

    // Publish uniq_pools_out and populate ht_val[slot] -> compacted pool index u.
    for (int u = tid; u < n_u; u += kSelThreads) {
        const int32_t pid = s_uniq[u];
        uniq_pools_out[u] = pid;
        uint32_t slot = host_pool_hash(pid);
        bool found = false;
        for (int probe = 0; probe < kHashCap; ++probe) {
            if (ht_key[slot] == pid) {
                ht_val[slot] = u;
                found = true;
                break;
            }
            slot = (slot + 1u) & kHashMask;
        }
        if (!found) atomicOr(&s_err, kDsaHostErrLookupMiss);
    }
    if (tid == 0) *n_unique_out = n_u;
    __syncthreads();

    // Phase C: remap selection cell IDs into staged pool coordinates.
    for (int idx = tid; idx < total_cells; idx += kSelThreads) {
        const int t = idx / kSelCap;
        const int j = idx - t * kSelCap;
        const int ns = n_sel[t];
        if (j >= ns) {
            sel_staged[idx] = -1;
            continue;
        }
        const int32_t cell = sel[idx];
        if (cell < 0) {
            sel_staged[idx] = -1;
            continue;
        }
        const int32_t pid = cell >> 2;
        const int32_t off = cell & 3;
        uint32_t slot = host_pool_hash(pid);
        int32_t mapped = -1;
        for (int probe = 0; probe < kHashCap; ++probe) {
            const int32_t k = ht_key[slot];
            if (k == pid) {
                mapped = ht_val[slot] * kPool + off;
                break;
            }
            if (k == -1) break;
            slot = (slot + 1u) & kHashMask;
        }
        if (mapped < 0) atomicOr(&s_err, kDsaHostErrLookupMiss);
        sel_staged[idx] = mapped;
    }
    __syncthreads();

    if (s_err != 0u) {
        if (tid == 0) {
            *n_unique_out = 0;
            atomicOr(d_dedup_err, s_err);
        }
        if (tid < T) n_sel_staged[tid] = 0;
        for (int idx = tid; idx < total_cells; idx += kSelThreads) sel_staged[idx] = -1;
    } else {
        if (tid < T) n_sel_staged[tid] = n_sel[tid];
    }
}

/// Non-deduplicating per-query remap path (bypasses hash table; packs contiguous pool runs per query).
template <class Position>
__global__ void __launch_bounds__(kSelThreads)
dsa_host_nodedup_remap_kernel(const int32_t* __restrict__ sel,
                              const int32_t* __restrict__ n_sel,
                              int T,
                              int64_t cap,
                              Position pos0_arg,
                              int T_append,
                              int32_t stage_pool_cap,
                              int32_t* __restrict__ sel_staged,
                              int32_t* __restrict__ n_sel_staged,
                              int32_t* __restrict__ uniq_pools_out,
                              int32_t* __restrict__ n_unique_out,
                              uint32_t* __restrict__ d_dedup_err) {
    __shared__ int s_warp[kSelThreads / 32];
    __shared__ uint32_t s_err;
    const int tid = threadIdx.x;
    if (tid == 0) s_err = 0u;
    __syncthreads();

    if (tid < T) {
        const int ns = n_sel[tid];
        if (ns < 0 || ns > kSelCap) atomicOr(&s_err, kDsaHostErrBadNsel);
    }
    __syncthreads();

    // Snapshot s_err into a register and synchronize before any warp enters the scan loop and writes BadCell/Overflow,
    // guaranteeing uniform early return and preventing __syncthreads() divergence inside split_block_scan.
    const uint32_t err0 = s_err;
    __syncthreads();
    const int total_cells = T * kSelCap;
    if (err0 != 0u) {
        if (tid == 0) {
            *n_unique_out = 0;
            atomicOr(d_dedup_err, err0);
        }
        if (tid < T) n_sel_staged[tid] = 0;
        for (int idx = tid; idx < total_cells; idx += kSelThreads) sel_staged[idx] = -1;
        return;
    }

    const int64_t pos_end = position_value(pos0_arg) + int64_t(T_append);
    const int64_t cell_lim = pos_end < cap ? pos_end : cap;

    int u_base = 0;
    for (int t = 0; t < T; ++t) {
        const int ns = n_sel[t];
        const int row_off = t * kSelCap;
        for (int base = 0; base < kSelCap; base += kSelThreads) {
            const int j = base + tid;
            const bool in_row = j < kSelCap;
            const bool active = j < ns;
            const int32_t cell = active ? sel[row_off + j] : -1;
            bool valid = false;
            if (active && cell >= 0) {
                if (int64_t(cell) >= cell_lim) {
                    atomicOr(&s_err, kDsaHostErrBadCell);
                } else {
                    valid = true;
                }
            }
            bool new_run = false;
            if (valid) {
                if (j == 0) {
                    new_run = true;
                } else {
                    const int32_t prev = sel[row_off + j - 1];
                    new_run = (prev < 0 || int64_t(prev) >= cell_lim || (prev >> 2) != (cell >> 2));
                }
            }
            int tile_runs = 0;
            const int rank = split_block_scan(new_run, s_warp, tile_runs);
            if (valid) {
                const int slot = u_base + (new_run ? rank : (rank - 1));
                if (slot < 0 || slot >= stage_pool_cap) {
                    atomicOr(&s_err, kDsaHostErrOverflow);
                    sel_staged[row_off + j] = -1;
                } else {
                    if (new_run) uniq_pools_out[slot] = cell >> 2;
                    sel_staged[row_off + j] = slot * kPool + (cell & 3);
                }
            } else if (in_row) {
                sel_staged[row_off + j] = -1;
            }
            u_base += tile_runs;
        }
    }
    __syncthreads();

    if (s_err != 0u) {
        if (tid == 0) {
            *n_unique_out = 0;
            atomicOr(d_dedup_err, s_err);
        }
        if (tid < T) n_sel_staged[tid] = 0;
        for (int idx = tid; idx < total_cells; idx += kSelThreads) sel_staged[idx] = -1;
    } else {
        if (tid == 0) *n_unique_out = u_base;
        if (tid < T) n_sel_staged[tid] = n_sel[tid];
    }
}

/// Persistent-CTA coalesced gather from GPU hot_ring (recent valid window) or mapped host_latent_d (UVA).
/// Copies only valid_rows = min(4, pos_end - 4*pid) rows for each pool so trailing unwritten rows are never touched.
/// Any out-of-range pool (pid < 0 or 4*pid >= pos_end, or pos_end <= 0 with n_u > 0) flags kDsaHostErrBadCell in d_err.
constexpr int kHostGatherCtas = 128;

template <class Position, DsaHostLoadMode LoadMode>
__global__ void __launch_bounds__(128)
dsa_host_gather_kernel(const uint8_t* __restrict__ host_latent_d,
                       const uint8_t* __restrict__ hot_ring,
                       int32_t hot_cap,
                       const int64_t* __restrict__ d_hot_valid_lo,
                       Position pos0_arg,
                       int T_append,
                       const int32_t* __restrict__ uniq_pools,
                       const int32_t* __restrict__ d_n_unique,
                       const int32_t* __restrict__ d_overflow,
                       uint8_t* __restrict__ stage_buf,
                       int64_t row_bytes,
                       uint32_t* __restrict__ d_err) {
    if (d_overflow && *d_overflow != 0) return;
    const int n_u = *d_n_unique;
    if (n_u <= 0) return;

    const int64_t pos_end = position_value(pos0_arg) + int64_t(T_append);
    if (pos_end <= 0) {
        if (blockIdx.x == 0 && threadIdx.x == 0) atomicOr(d_err, kDsaHostErrBadCell);
        return;
    }

    int64_t hot_lo_pool = 0x7FFFFFFFFFFFFFFFll;
    int64_t hot_hi_pool = -1;
    if (hot_ring && hot_cap > 0) {
        const int64_t safety_span = int64_t(hot_cap) - int64_t(DsaHostStage::kHotSafetyToks);
        const int64_t ring_lo = pos_end > safety_span ? (pos_end - safety_span) : 0ll;
        const int64_t valid_lo = d_hot_valid_lo ? *d_hot_valid_lo : 0ll;
        const int64_t eff_lo = valid_lo > ring_lo ? valid_lo : ring_lo;
        if (eff_lo < pos_end) {
            hot_lo_pool = (eff_lo + 3ll) >> 2;
            hot_hi_pool = (pos_end - 1ll) >> 2;
        }
    }

    const int64_t pool_stride_bytes = int64_t(kPool) * row_bytes;
    const int64_t hot_pool_mask = hot_cap > 0 ? (int64_t(hot_cap >> 2) - 1ll) : 0ll;
    for (int u = blockIdx.x; u < n_u; u += gridDim.x) {
        const int64_t pid = int64_t(uniq_pools[u]);
        if (pid < 0 || (pid << 2) >= pos_end) {
            if (threadIdx.x == 0) atomicOr(d_err, kDsaHostErrBadCell);
            continue;
        }
        const int64_t pool_base = pid << 2;
        const int valid_rows = (pool_base + 4ll <= pos_end) ? 4 : int(pos_end - pool_base);
        const int n_vec = int((int64_t(valid_rows) * row_bytes) >> 4);

        uint4* dst = reinterpret_cast<uint4*>(stage_buf + int64_t(u) * pool_stride_bytes);
        if (pid >= hot_lo_pool && pid <= hot_hi_pool) {
            const int64_t slot_pool = pid & hot_pool_mask;
            const uint4* src = reinterpret_cast<const uint4*>(hot_ring + slot_pool * pool_stride_bytes);
            for (int v = threadIdx.x; v < n_vec; v += 128) dst[v] = src[v];
        } else {
            const uint4* src = reinterpret_cast<const uint4*>(host_latent_d + pid * pool_stride_bytes);
            for (int v = threadIdx.x; v < n_vec; v += 128) {
                if constexpr (LoadMode == DsaHostLoadMode::StreamCs) {
                    dst[v] = __ldcs(src + v);
                } else if constexpr (LoadMode == DsaHostLoadMode::GlobalCg) {
                    dst[v] = __ldcg(src + v);
                } else {
                    dst[v] = src[v];
                }
            }
        }
    }
}

void validate_host_layer(const DsaHostLayer& h, const char* fn) {
    if (!dsa_host_ptr_aligned16(h.host_latent_d))
        throw std::invalid_argument(std::string(fn) + ": host_latent_d must be non-null and 16-byte aligned");
    if (h.hot_cap != 0) {
        if (!dsa_host_hot_window_valid(h.hot_cap))
            throw std::invalid_argument(std::string(fn) + ": hot_cap must be 0 or a power of two in [64, 32768]");
        if (!dsa_host_ptr_aligned16(h.hot_ring))
            throw std::invalid_argument(std::string(fn) + ": hot_ring must be non-null and 16-byte aligned");
    }
}

template <class Position>
void dsa_host_append_launch(DsaCache c, DsaHostLayer h, const float* key, const float* gate, const float* latent,
                            const float* ape, Position pos0, int T, void* stream) {
    if (T < 0) throw std::invalid_argument("dsa_host_append: T must be non-negative");
    if constexpr (std::is_pointer_v<Position>) {
        if (!pos0) throw std::invalid_argument("dsa_host_append_graph: pos0 must be non-null");
    }
    if (T == 0) return;
    validate_host_layer(h, "dsa_host_append");
    if (!kvq::valid_mode(c.latent_quant))
        throw std::invalid_argument("dsa_host_append: invalid latent_quant");
    if (c.latent_quant == kvq::kQ8)
        dsa_write_q_host_kernel<kvq::kQ8><<<T, kIdxDim, 0, S(stream)>>>(c, h, key, gate, latent, pos0, T);
    else if (c.latent_quant == kvq::kQ4)
        dsa_write_q_host_kernel<kvq::kQ4><<<T, kIdxDim, 0, S(stream)>>>(c, h, key, gate, latent, pos0, T);
    else
        dsa_write_host_kernel<<<T, kIdxDim, 0, S(stream)>>>(c, h, key, gate, latent, pos0, T);
    dsa_pool_kernel<<<T, kIdxDim, 0, S(stream)>>>(c, ape, pos0);
}

template <class Position>
void dsa_host_dedup_remap_launch(const int32_t* sel, const int32_t* n_sel, int T, int64_t cap,
                                 Position pos0, int T_append, int32_t stage_pool_cap,
                                 int32_t* sel_staged, int32_t* n_sel_staged,
                                 int32_t* uniq_pools_out, int32_t* n_unique_out,
                                 uint32_t* d_dedup_err, void* stream, bool sort_pools, const char* fn) {
    if (T < 1 || T > 4) throw std::invalid_argument(std::string(fn) + ": T must be in [1, 4]");
    if (cap < kPool || (cap % kPool) != 0)
        throw std::invalid_argument(std::string(fn) + ": cap must be a positive multiple of 4");
    if (T_append < 0) throw std::invalid_argument(std::string(fn) + ": T_append must be non-negative");
    if constexpr (std::is_pointer_v<Position>) {
        if (!pos0) throw std::invalid_argument(std::string(fn) + ": d_pos0 must be non-null");
    }
    if (stage_pool_cap < 1) throw std::invalid_argument(std::string(fn) + ": stage_pool_cap must be positive");
    if (!sel || !n_sel || !sel_staged || !n_sel_staged || !uniq_pools_out || !n_unique_out || !d_dedup_err)
        throw std::invalid_argument(std::string(fn) + ": required pointer argument is null");
    if (sort_pools) {
        dsa_host_dedup_remap_kernel<true, Position><<<1, kSelThreads, 0, S(stream)>>>(
            sel, n_sel, T, cap, pos0, T_append, stage_pool_cap, sel_staged, n_sel_staged,
            uniq_pools_out, n_unique_out, d_dedup_err);
    } else {
        dsa_host_dedup_remap_kernel<false, Position><<<1, kSelThreads, 0, S(stream)>>>(
            sel, n_sel, T, cap, pos0, T_append, stage_pool_cap, sel_staged, n_sel_staged,
            uniq_pools_out, n_unique_out, d_dedup_err);
    }
}

template <class Position>
void dsa_host_nodedup_remap_launch(const int32_t* sel, const int32_t* n_sel, int T, int64_t cap,
                                   Position pos0, int T_append, int32_t stage_pool_cap,
                                   int32_t* sel_staged, int32_t* n_sel_staged,
                                   int32_t* uniq_pools_out, int32_t* n_unique_out,
                                   uint32_t* d_dedup_err, void* stream, const char* fn) {
    if (T < 1 || T > 4) throw std::invalid_argument(std::string(fn) + ": T must be in [1, 4]");
    if (cap < kPool || (cap % kPool) != 0)
        throw std::invalid_argument(std::string(fn) + ": cap must be a positive multiple of 4");
    if (T_append < 0) throw std::invalid_argument(std::string(fn) + ": T_append must be non-negative");
    if constexpr (std::is_pointer_v<Position>) {
        if (!pos0) throw std::invalid_argument(std::string(fn) + ": d_pos0 must be non-null");
    }
    if (stage_pool_cap < 1) throw std::invalid_argument(std::string(fn) + ": stage_pool_cap must be positive");
    if (!sel || !n_sel || !sel_staged || !n_sel_staged || !uniq_pools_out || !n_unique_out || !d_dedup_err)
        throw std::invalid_argument(std::string(fn) + ": required pointer argument is null");
    dsa_host_nodedup_remap_kernel<Position><<<1, kSelThreads, 0, S(stream)>>>(
        sel, n_sel, T, cap, pos0, T_append, stage_pool_cap, sel_staged, n_sel_staged,
        uniq_pools_out, n_unique_out, d_dedup_err);
}

template <class Position>
void dsa_host_gather_launch(DsaHostLayer h, const int64_t* d_hot_valid_lo, Position pos0, int T_append,
                            const int32_t* uniq_pools, const int32_t* d_n_unique, const int32_t* d_overflow,
                            uint8_t* stage_buf, int64_t row_bytes, uint32_t* d_err, void* stream,
                            DsaHostLoadMode load_mode) {
    if (T_append < 0) throw std::invalid_argument("dsa_host_gather: T_append must be non-negative");
    if constexpr (std::is_pointer_v<Position>) {
        if (!pos0) throw std::invalid_argument("dsa_host_gather_graph: d_pos0 must be non-null");
    }
    validate_host_layer(h, "dsa_host_gather");
    if (!dsa_host_ptr_aligned16(stage_buf))
        throw std::invalid_argument("dsa_host_gather: stage_buf must be non-null and 16-byte aligned");
    if (row_bytes <= 0 || (row_bytes % 32) != 0)
        throw std::invalid_argument("dsa_host_gather: row_bytes must be a positive multiple of 32");
    if (!uniq_pools || !d_n_unique || !d_err)
        throw std::invalid_argument("dsa_host_gather: uniq_pools, d_n_unique, and d_err must be non-null");
    if (load_mode == DsaHostLoadMode::Default) {
        dsa_host_gather_kernel<Position, DsaHostLoadMode::Default><<<kHostGatherCtas, 128, 0, S(stream)>>>(
            h.host_latent_d, h.hot_ring, h.hot_cap, d_hot_valid_lo, pos0, T_append,
            uniq_pools, d_n_unique, d_overflow, stage_buf, row_bytes, d_err);
    } else if (load_mode == DsaHostLoadMode::GlobalCg) {
        dsa_host_gather_kernel<Position, DsaHostLoadMode::GlobalCg><<<kHostGatherCtas, 128, 0, S(stream)>>>(
            h.host_latent_d, h.hot_ring, h.hot_cap, d_hot_valid_lo, pos0, T_append,
            uniq_pools, d_n_unique, d_overflow, stage_buf, row_bytes, d_err);
    } else {
        dsa_host_gather_kernel<Position, DsaHostLoadMode::StreamCs><<<kHostGatherCtas, 128, 0, S(stream)>>>(
            h.host_latent_d, h.hot_ring, h.hot_cap, d_hot_valid_lo, pos0, T_append,
            uniq_pools, d_n_unique, d_overflow, stage_buf, row_bytes, d_err);
    }
}

}  // namespace

void layer_norm(const float* x, const float* w, const float* b, float* y, int rows, int width, float eps, void* stream) {
    layer_norm_kernel<<<rows, 128, 0, S(stream)>>>(x, w, b, y, width, eps);
}

void gemv_bf16(const uint16_t* W, const float* x, float* y, int rows, int cols, int T, void* stream) {
    gemv_bf16_kernel<<<dim3((rows + 7) / 8, T), 256, 0, S(stream)>>>(W, x, y, rows, cols);
}

void gemv_bf16_multi(const Bf16Set& set, const float* x, int cols, int T, void* stream) {
    int rows = 0;
    for (int k = 0; k < set.n; ++k) rows += set.rows[k];
    gemv_bf16_multi_kernel<<<dim3((rows + 7) / 8, T), 256, 0, S(stream)>>>(set, x, cols);
}

void gemv_f32(const float* W, const float* x, float* y, int rows, int cols, int T, float scale, void* stream) {
    gemv_f32_kernel<<<dim3((rows + 7) / 8, T), 256, 0, S(stream)>>>(W, x, y, rows, cols, scale);
}

void q8_0_round(const float* x, float* y, int64_t n, void* stream) {
    const int64_t nb = n / 32;
    q8_0_round_kernel<<<(unsigned) ((nb + 7) / 8), 256, 0, S(stream)>>>(x, y, nb);
}

void q8_0_head_gemv(const uint8_t* W, const float* x, float* y, int heads, int rows, int cols, int T, void* stream) {
    q8_0_head_gemv_kernel<<<dim3((rows + 7) / 8, heads, T), 256, 0, S(stream)>>>(W, x, y, heads, rows, cols);
}

void q8_0_head_gemv_exact_batch(const uint8_t* W, const float* x, float* y,
                          int heads, int rows, int cols, int T, void* stream) {
    head_pack_shape(heads, cols, T); // bounded H/K/T before computing byte counts
    if (rows != (cols == 256 ? 512 : 256))
        throw std::invalid_argument("Q8_0 head GEMV exact batch requires (M,K)=(512,256)/(256,512)");
    const auto wr = head_range(W, (size_t) heads * rows * (cols / 32) * sizeof(block_q8_0), 2, "W");
    const auto xr = head_range(x, (size_t) T * heads * cols * sizeof(float), 4, "x");
    const auto yr = head_range(y, (size_t) T * heads * rows * sizeof(float), 4, "y");
    head_disjoint(wr, xr);
    head_disjoint(wr, yr);
    head_disjoint(xr, yr);
    q8_0_head_gemv_exact_batch_kernel<<<dim3((rows + 7) / 8, heads, (T + 3) / 4), 256, 0, S(stream)>>>(
        W, x, y, heads, rows, cols, T);
    head_launch_check("q8_0_head_gemv_exact_batch");
}

bool q8_0_head_gemv_exact_batch_supported() {
    cudaFuncAttributes a{};
    const auto e = cudaFuncGetAttributes(&a,q8_0_head_gemv_exact_batch_kernel);
    if(e!=cudaSuccess)throw std::runtime_error(std::string("MLA exact image query: ")+cudaGetErrorString(e));
    return a.binaryVersion==120 && a.ptxVersion==120;
}
bool bf16_gemv_exact_batch_supported() {
    cudaFuncAttributes a{}, b{};
    auto e = cudaFuncGetAttributes(&a,gemv_bf16_exact_batch_kernel);
    if(e==cudaSuccess)e=cudaFuncGetAttributes(&b,gemv_bf16_multi_exact_batch_kernel);
    if(e!=cudaSuccess)throw std::runtime_error(std::string("BF16 exact image query: ")+cudaGetErrorString(e));
    return a.binaryVersion==120 && a.ptxVersion==120 && b.binaryVersion==120 && b.ptxVersion==120;
}
void gemv_bf16_exact_batch(const uint16_t* W,const float* x,float* y,int rows,int cols,int T,void* stream) {
    if(rows<1 || rows>std::numeric_limits<int>::max()-7 || cols<1 || T<2 || T>2048)throw std::invalid_argument("BF16 exact batch geometry");
    const auto wr=head_range(W,(size_t)rows*cols*sizeof(uint16_t),2,"W");
    const auto xr=head_range(x,(size_t)T*cols*sizeof(float),4,"x");
    const auto yr=head_range(y,(size_t)T*rows*sizeof(float),4,"y");
    head_disjoint(wr,xr);head_disjoint(wr,yr);head_disjoint(xr,yr);
    gemv_bf16_exact_batch_kernel<<<dim3((rows+7)/8,(T+3)/4),256,0,S(stream)>>>(W,x,y,rows,cols,T);
    head_launch_check("gemv_bf16_exact_batch");
}
void gemv_bf16_multi_exact_batch(const Bf16Set& g,const float* x,int cols,int T,void* stream) {
    if(g.n<1 || g.n>3 || cols<1 || T<2 || T>2048)throw std::invalid_argument("BF16 multi exact batch geometry");
    const auto xr=head_range(x,(size_t)T*cols*sizeof(float),4,"x");
    int64_t rows=0;
    for(int k=0;k<g.n;++k) {
        if(g.rows[k]<1)throw std::invalid_argument("BF16 multi exact batch rows");
        const auto wr=head_range(g.W[k],(size_t)g.rows[k]*cols*sizeof(uint16_t),2,"W");
        const auto yr=head_range(g.y[k],(size_t)T*g.rows[k]*sizeof(float),4,"y");
        head_disjoint(wr,xr);head_disjoint(wr,yr);head_disjoint(xr,yr);
        for(int j=0;j<g.n;++j) {
            if(g.rows[j]<1)throw std::invalid_argument("BF16 multi exact batch rows");
            head_disjoint(yr,head_range(g.W[j],(size_t)g.rows[j]*cols*sizeof(uint16_t),2,"W"));
            if(j<k)head_disjoint(yr,head_range(g.y[j],(size_t)T*g.rows[j]*sizeof(float),4,"y"));
        }
        rows+=g.rows[k];
    }
    if(rows>std::numeric_limits<int>::max()-7)throw std::invalid_argument("BF16 multi exact batch total rows");
    gemv_bf16_multi_exact_batch_kernel<<<dim3((unsigned)(rows+7)/8,(T+3)/4),256,0,S(stream)>>>(g,x,cols,T);
    head_launch_check("gemv_bf16_multi_exact_batch");
}

bool q8_0_head_gemm_supported() {
    cudaFuncAttributes attributes{};
    const cudaError_t result=cudaFuncGetAttributes(&attributes,q8_0_head_gemm_kernel);
    if(result!=cudaSuccess)throw std::runtime_error(std::string("MLA head CUDA image query: ")+cudaGetErrorString(result));
    // A pre120 PTX JIT can have a new binary architecture yet still contain the source's compiled trap.
    return attributes.binaryVersion>=120 && attributes.ptxVersion>=120;
}

size_t q8_0_pack_heads_bytes(int heads, int cols, int T) {
    head_pack_shape(heads, cols, T);
    // Validated bounds fit size_t even on a 32-bit host (maximum 72 MiB).
    return (size_t) heads * T * (cols / 32) * sizeof(block_q8_1);
}

void q8_0_pack_heads(const float* x, void* packed, int heads, int cols, int T, void* stream) {
    const size_t packed_bytes = q8_0_pack_heads_bytes(heads, cols, T);
    const auto xr = head_range(x, (size_t) T * heads * cols * sizeof(float), 4, "x");
    const auto pr = head_range(packed, packed_bytes, 4, "packed");
    head_disjoint(xr, pr);
    q8_0_pack_heads_kernel<<<dim3((cols / 32 + 7) / 8, heads, T), 256, 0, S(stream)>>>(
        x, (block_q8_1*) packed, heads, cols, T);
    head_launch_check("q8_0_pack_heads");
}

void q8_0_head_gemm(const uint8_t* W, const void* packed, float* y, int heads, int rows, int cols, int T, void* stream) {
    const size_t packed_bytes = q8_0_pack_heads_bytes(heads, cols, T);
    if (rows != (cols == 256 ? 512 : 256))
        throw std::invalid_argument("Q8_0 head GEMM requires (M,K)=(512,256)/(256,512)");
    const auto wr = head_range(W, (size_t) heads * rows * (cols / 32) * sizeof(block_q8_0), 2, "W");
    const auto pr = head_range(packed, packed_bytes, 4, "packed");
    const auto yr = head_range(y, (size_t) T * heads * rows * sizeof(float), 4, "y");
    head_disjoint(wr, pr);
    head_disjoint(wr, yr);
    head_disjoint(pr, yr);
    q8_0_head_gemm_kernel<<<dim3((rows + 31) / 32, (T + 63) / 64, heads), 128, 0, S(stream)>>>(
        W, (const block_q8_1*) packed, y, heads, rows, cols, T);
    head_launch_check("q8_0_head_gemm");
}

void dsa_append(DsaCache c, const float* key, const float* gate, const float* latent, const float* ape, int64_t pos0,
                int T, void* stream) {
    if (c.latent_quant == kvq::kQ8) dsa_write_q_kernel<kvq::kQ8><<<T, kIdxDim, 0, S(stream)>>>(c, key, gate, latent, pos0);
    else if (c.latent_quant == kvq::kQ4) dsa_write_q_kernel<kvq::kQ4><<<T, kIdxDim, 0, S(stream)>>>(c, key, gate, latent, pos0);
    else dsa_write_kernel<<<T, kIdxDim, 0, S(stream)>>>(c, key, gate, latent, pos0);
    dsa_pool_kernel<<<T, kIdxDim, 0, S(stream)>>>(c, ape, pos0);
}

void dsa_append_graph(DsaCache c, const float* key, const float* gate, const float* latent, const float* ape,
                      const int64_t* pos0, int T, void* stream) {
    if (c.latent_quant == kvq::kQ8) dsa_write_q_kernel<kvq::kQ8><<<T, kIdxDim, 0, S(stream)>>>(c, key, gate, latent, pos0);
    else if (c.latent_quant == kvq::kQ4) dsa_write_q_kernel<kvq::kQ4><<<T, kIdxDim, 0, S(stream)>>>(c, key, gate, latent, pos0);
    else dsa_write_kernel<<<T, kIdxDim, 0, S(stream)>>>(c, key, gate, latent, pos0);
    dsa_pool_kernel<<<T, kIdxDim, 0, S(stream)>>>(c, ape, pos0);
}

void dsa_scores(DsaCache c, const float* iq, const float* w, int64_t pos0, int T, int64_t max_pools, float* scores,
                void* stream) {
    const unsigned nb = (unsigned) ((max_pools + kPoolsPerBlock - 1) / kPoolsPerBlock);
    dsa_scores_kernel<<<dim3(nb, T), kScoreWarps * 32, 0, S(stream)>>>(c, iq, w, pos0, max_pools, scores);
}

void dsa_scores_graph(DsaCache c, const float* iq, const float* w, const int64_t* pos0, int T, int64_t max_pools,
                      float* scores, void* stream) {
    const unsigned nb = (unsigned) ((max_pools + kPoolsPerBlock - 1) / kPoolsPerBlock);
    dsa_scores_kernel<<<dim3(nb, T), kScoreWarps * 32, 0, S(stream)>>>(c, iq, w, pos0, max_pools, scores);
}

void dsa_scores_compact(DsaCache c, const float* iq, const float* w, int64_t pos0, int T, int64_t max_pools,
                        float* scores, void* stream) {
    const unsigned nb = (unsigned) dsa_scores_compact_blocks(pos0, T, max_pools);
    dsa_scores_kernel<<<dim3(nb, T), kScoreWarps * 32, 0, S(stream)>>>(c, iq, w, pos0, max_pools, scores);
}

void dsa_scores_graph_compact(DsaCache c, const float* iq, const float* w, const int64_t* pos0, int T,
                              int64_t max_pools, float* scores, void* stream) {
    const unsigned nb = (unsigned) ((max_pools + kPoolsPerBlock - 1) / kPoolsPerBlock);
    dsa_scores_kernel_compact<<<dim3(nb, T), kScoreWarps * 32, 0, S(stream)>>>(c, iq, w, pos0, max_pools, scores);
}

void dsa_scores_reg_compact(DsaCache c, const float* iq, const float* w, int64_t pos0, int T, int64_t max_pools,
                            float* scores, void* stream) {
    const unsigned nb = (unsigned) dsa_scores_reg_compact_blocks(pos0, T, max_pools);
    dsa_scores_kernel_reg<kScoreRegIlp><<<dim3(nb, T), kScoreRegWarps * 32, 0, S(stream)>>>(c, iq, w, pos0, max_pools,
                                                                                             scores);
}

void dsa_scores_reg_graph_compact(DsaCache c, const float* iq, const float* w, const int64_t* pos0, int T,
                                  int64_t max_pools, float* scores, void* stream) {
    const unsigned nb = (unsigned) ((max_pools + kScoreRegPoolsPerBlock - 1) / kScoreRegPoolsPerBlock);
    dsa_scores_kernel_reg<kScoreRegIlp><<<dim3(nb, T), kScoreRegWarps * 32, 0, S(stream)>>>(c, iq, w, pos0, max_pools,
                                                                                             scores);
}

void dsa_select(const float* scores, int64_t pos0, int T, int64_t max_pools, int32_t* sel, int32_t* n_sel,
                void* stream) {
    if (dsa_parallel_eq_enabled())
        dsa_select_kernel<true><<<T, kSelThreads, 0, S(stream)>>>(scores, pos0, max_pools, sel, n_sel);
    else
        dsa_select_kernel<false><<<T, kSelThreads, 0, S(stream)>>>(scores, pos0, max_pools, sel, n_sel);
}

void dsa_select_graph(const float* scores, const int64_t* pos0, int T, int64_t max_pools, int32_t* sel,
                      int32_t* n_sel, void* stream) {
    if (dsa_parallel_eq_enabled())
        dsa_select_kernel<true><<<T, kSelThreads, 0, S(stream)>>>(scores, pos0, max_pools, sel, n_sel);
    else
        dsa_select_kernel<false><<<T, kSelThreads, 0, S(stream)>>>(scores, pos0, max_pools, sel, n_sel);
}

void dsa_select_split(const float* scores, int64_t pos0, int T, int64_t max_pools, int chunk, void* scratch,
                      int32_t* sel, int32_t* n_sel, void* stream) {
    dsa_select_split_launch(scores, pos0, T, max_pools, chunk, scratch, sel, n_sel, stream);
}

void dsa_select_split_graph(const float* scores, const int64_t* pos0, int T, int64_t max_pools, int chunk,
                            void* scratch, int32_t* sel, int32_t* n_sel, void* stream) {
    dsa_select_split_launch(scores, pos0, T, max_pools, chunk, scratch, sel, n_sel, stream);
}

// KV cache quantization: every attention entry point (legacy / lean / v2) runs the quantized partial for q8 / q4.
static bool dsa_attention_quant(DsaCache c, const float* q_abs, const int32_t* sel, const int32_t* n_sel, float* o_lat, int T,
                         float scale, float* work, void* stream) {
    if (c.latent_quant == kvq::kQ8)
        dsa_attn_partial_q_kernel<kvq::kQ8><<<dim3(kMlaHeads, kAttnChunks, T), 128, 0, S(stream)>>>(c, q_abs, sel, n_sel,
                                                                                                    scale, work);
    else if (c.latent_quant == kvq::kQ4)
        dsa_attn_partial_q_kernel<kvq::kQ4><<<dim3(kMlaHeads, kAttnChunks, T), 128, 0, S(stream)>>>(c, q_abs, sel, n_sel,
                                                                                                    scale, work);
    else return false;
    dsa_attn_combine_kernel<<<dim3(kMlaHeads, T), 128, 0, S(stream)>>>(work, o_lat);
    return true;
}

void dsa_attention(DsaCache c, const float* q_abs, const int32_t* sel, const int32_t* n_sel, float* o_lat, int T,
                   float scale, float* work, void* stream) {
    if (c.latent_quant && dsa_attention_quant(c, q_abs, sel, n_sel, o_lat, T, scale, work, stream)) return;
    dsa_attn_partial_kernel<<<dim3(kMlaHeads, kAttnChunks, T), 128, 0, S(stream)>>>(c, q_abs, sel, n_sel, scale, work);
    dsa_attn_combine_kernel<<<dim3(kMlaHeads, T), 128, 0, S(stream)>>>(work, o_lat);
}

void dsa_attention_lean(DsaCache c, const float* q_abs, const int32_t* sel, const int32_t* n_sel, float* o_lat, int T,
                        float scale, float* work, void* stream) {
    if (c.latent_quant && dsa_attention_quant(c, q_abs, sel, n_sel, o_lat, T, scale, work, stream)) return;
    // the 8-byte loads: a cell's row is 1024 bytes and a thread's offset 8 * tid, so only the base's alignment matters
    if (((uintptr_t) c.latent & 7u) != 0) {
        dsa_attention(c, q_abs, sel, n_sel, o_lat, T, scale, work, stream);
        return;
    }
    dsa_attn_partial_lean_kernel<<<dim3(kMlaHeads, kAttnChunks, T), 128, 0, S(stream)>>>(c, q_abs, sel, n_sel, scale,
                                                                                          work);
    dsa_attn_combine_kernel<<<dim3(kMlaHeads, T), 128, 0, S(stream)>>>(work, o_lat);
}

bool dsa_attention_v2_heads_ok(int heads_per_block) {
    return heads_per_block == 1 || heads_per_block == 2 || heads_per_block == 4;
}

template <int Q>
static void dsa_attention_v2_quant_launch(DsaCache c, const float* q_abs, const int32_t* sel, const int32_t* n_sel,
                                          float* o_lat, int T, float scale, float* work, int heads_per_block,
                                          void* stream) {
    if (heads_per_block == 1)
        dsa_attn_partial_v2_q_kernel<1, Q><<<dim3(kMlaHeads / 1, kAttnChunks, T), 128, 0, S(stream)>>>(
            c, q_abs, sel, n_sel, scale, work);
    else if (heads_per_block == 2)
        dsa_attn_partial_v2_q_kernel<2, Q><<<dim3(kMlaHeads / 2, kAttnChunks, T), 128, 0, S(stream)>>>(
            c, q_abs, sel, n_sel, scale, work);
    else
        dsa_attn_partial_v2_q_kernel<4, Q><<<dim3(kMlaHeads / 4, kAttnChunks, T), 128, 0, S(stream)>>>(
            c, q_abs, sel, n_sel, scale, work);
    dsa_attn_combine_kernel<<<dim3(kMlaHeads, T), 128, 0, S(stream)>>>(work, o_lat);
}

static bool dsa_attention_v2_quant(DsaCache c, const float* q_abs, const int32_t* sel, const int32_t* n_sel,
                                   float* o_lat, int T, float scale, float* work, int heads_per_block, void* stream) {
    if (c.latent_quant != kvq::kQ8 && c.latent_quant != kvq::kQ4) return false;
    // Alignment (Q8: 4 B, Q4: 2 B) is a DsaCache precondition (cudaMalloc is 256 B aligned); the 1-head
    // dsa_attn_partial_q_kernel performs the same load widths, so falling back on misaligned input is not safe.
    assert((((uintptr_t) c.latent) & (c.latent_quant == kvq::kQ8 ? 3u : 1u)) == 0);
    if (!dsa_attention_v2_heads_ok(heads_per_block))
        return dsa_attention_quant(c, q_abs, sel, n_sel, o_lat, T, scale, work, stream);
    if (c.latent_quant == kvq::kQ8)
        dsa_attention_v2_quant_launch<kvq::kQ8>(c, q_abs, sel, n_sel, o_lat, T, scale, work, heads_per_block, stream);
    else
        dsa_attention_v2_quant_launch<kvq::kQ4>(c, q_abs, sel, n_sel, o_lat, T, scale, work, heads_per_block, stream);
    return true;
}

void dsa_attention_v2(DsaCache c, const float* q_abs, const int32_t* sel, const int32_t* n_sel, float* o_lat, int T,
                      float scale, float* work, int heads_per_block, void* stream) {
    if (c.latent_quant && dsa_attention_v2_quant(c, q_abs, sel, n_sel, o_lat, T, scale, work, heads_per_block, stream))
        return;
    // the 8-byte loads: a cell's row is 1024 bytes and a thread's offset 8 * tid, so only the base's alignment matters
    if (((uintptr_t) c.latent & 7u) != 0 || !dsa_attention_v2_heads_ok(heads_per_block)) {
        dsa_attention(c, q_abs, sel, n_sel, o_lat, T, scale, work, stream);
        return;
    }
    if (heads_per_block == 1)
        dsa_attn_partial_v2_kernel<1><<<dim3(kMlaHeads / 1, kAttnChunks, T), 128, 0, S(stream)>>>(c, q_abs, sel, n_sel,
                                                                                                    scale, work);
    else if (heads_per_block == 2)
        dsa_attn_partial_v2_kernel<2><<<dim3(kMlaHeads / 2, kAttnChunks, T), 128, 0, S(stream)>>>(c, q_abs, sel, n_sel,
                                                                                                    scale, work);
    else
        dsa_attn_partial_v2_kernel<4><<<dim3(kMlaHeads / 4, kAttnChunks, T), 128, 0, S(stream)>>>(c, q_abs, sel, n_sel,
                                                                                                    scale, work);
    dsa_attn_combine_kernel<<<dim3(kMlaHeads, T), 128, 0, S(stream)>>>(work, o_lat);
}

int64_t dsa_attention_work_floats(int T) { return (int64_t) T * kMlaHeads * kAttnChunks * kPartial; }

void dsa_latent_import_f16(DsaCache c, const uint16_t* src, int64_t row0, int64_t rows, void* stream) {
    if (rows <= 0) return;
    if (c.latent_quant == kvq::kQ8) dsa_latent_import_kernel<kvq::kQ8><<<(unsigned) rows, 128, 0, S(stream)>>>(c, src, row0);
    else if (c.latent_quant == kvq::kQ4) dsa_latent_import_kernel<kvq::kQ4><<<(unsigned) rows, 128, 0, S(stream)>>>(c, src, row0);
    else throw std::invalid_argument("dsa_latent_import_f16: the cache is not quantized");
}

void dsa_latent_export_f16(DsaCache c, uint16_t* dst, int64_t row0, int64_t rows, void* stream) {
    if (rows <= 0) return;
    if (c.latent_quant == kvq::kQ8) dsa_latent_export_kernel<kvq::kQ8><<<(unsigned) rows, 128, 0, S(stream)>>>(c, dst, row0);
    else if (c.latent_quant == kvq::kQ4) dsa_latent_export_kernel<kvq::kQ4><<<(unsigned) rows, 128, 0, S(stream)>>>(c, dst, row0);
    else throw std::invalid_argument("dsa_latent_export_f16: the cache is not quantized");
}

void dsa_host_append(DsaCache c, DsaHostLayer h, const float* key, const float* gate, const float* latent,
                     const float* ape, int64_t pos0, int T, void* stream) {
    dsa_host_append_launch(c, h, key, gate, latent, ape, pos0, T, stream);
}

void dsa_host_append_graph(DsaCache c, DsaHostLayer h, const float* key, const float* gate, const float* latent,
                           const float* ape, const int64_t* pos0, int T, void* stream) {
    dsa_host_append_launch(c, h, key, gate, latent, ape, pos0, T, stream);
}

void dsa_host_dedup_remap(const int32_t* sel, const int32_t* n_sel, int T, int64_t cap, int64_t pos_end,
                          int32_t stage_pool_cap, int32_t* sel_staged, int32_t* n_sel_staged,
                          int32_t* uniq_pools_out, int32_t* n_unique_out, uint32_t* d_dedup_err,
                          void* stream, bool sort_pools) {
    dsa_host_dedup_remap_launch(sel, n_sel, T, cap, pos_end, 0, stage_pool_cap, sel_staged, n_sel_staged,
                                uniq_pools_out, n_unique_out, d_dedup_err, stream, sort_pools, "dsa_host_dedup_remap");
}

void dsa_host_dedup_remap_graph(const int32_t* sel, const int32_t* n_sel, int T, int64_t cap,
                                const int64_t* d_pos0, int T_append, int32_t stage_pool_cap,
                                int32_t* sel_staged, int32_t* n_sel_staged,
                                int32_t* uniq_pools_out, int32_t* n_unique_out, uint32_t* d_dedup_err,
                                void* stream, bool sort_pools) {
    dsa_host_dedup_remap_launch(sel, n_sel, T, cap, d_pos0, T_append, stage_pool_cap, sel_staged, n_sel_staged,
                                uniq_pools_out, n_unique_out, d_dedup_err, stream, sort_pools,
                                "dsa_host_dedup_remap_graph");
}

void dsa_host_nodedup_remap(const int32_t* sel, const int32_t* n_sel, int T, int64_t cap, int64_t pos_end,
                            int32_t stage_pool_cap, int32_t* sel_staged, int32_t* n_sel_staged,
                            int32_t* uniq_pools_out, int32_t* n_unique_out, uint32_t* d_dedup_err,
                            void* stream) {
    dsa_host_nodedup_remap_launch(sel, n_sel, T, cap, pos_end, 0, stage_pool_cap, sel_staged, n_sel_staged,
                                  uniq_pools_out, n_unique_out, d_dedup_err, stream, "dsa_host_nodedup_remap");
}

void dsa_host_nodedup_remap_graph(const int32_t* sel, const int32_t* n_sel, int T, int64_t cap,
                                  const int64_t* d_pos0, int T_append, int32_t stage_pool_cap,
                                  int32_t* sel_staged, int32_t* n_sel_staged,
                                  int32_t* uniq_pools_out, int32_t* n_unique_out, uint32_t* d_dedup_err,
                                  void* stream) {
    dsa_host_nodedup_remap_launch(sel, n_sel, T, cap, d_pos0, T_append, stage_pool_cap, sel_staged, n_sel_staged,
                                  uniq_pools_out, n_unique_out, d_dedup_err, stream, "dsa_host_nodedup_remap_graph");
}

void dsa_host_gather(DsaHostLayer h, const int64_t* d_hot_valid_lo, int64_t pos0, int T_append,
                     const int32_t* uniq_pools, const int32_t* d_n_unique, const int32_t* d_overflow,
                     uint8_t* stage_buf, int64_t row_bytes, uint32_t* d_err, void* stream,
                     DsaHostLoadMode load_mode) {
    dsa_host_gather_launch(h, d_hot_valid_lo, pos0, T_append, uniq_pools, d_n_unique, d_overflow,
                           stage_buf, row_bytes, d_err, stream, load_mode);
}

void dsa_host_gather_graph(DsaHostLayer h, const int64_t* d_hot_valid_lo, const int64_t* d_pos0, int T_append,
                           const int32_t* uniq_pools, const int32_t* d_n_unique, const int32_t* d_overflow,
                           uint8_t* stage_buf, int64_t row_bytes, uint32_t* d_err, void* stream,
                           DsaHostLoadMode load_mode) {
    dsa_host_gather_launch(h, d_hot_valid_lo, d_pos0, T_append, uniq_pools, d_n_unique, d_overflow,
                           stage_buf, row_bytes, d_err, stream, load_mode);
}

}  // namespace strata::glm
