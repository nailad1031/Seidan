// src/glm/kernels.cu - see include/strata/glm/kernels.hpp.  NumPy twins: ref/glm/ref.py.
#include "strata/glm/kernels.hpp"

#include <cuda_runtime.h>

#include <math_constants.h>

#include <algorithm>
#include <cmath>

namespace strata::glm {

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

/// ggml's F32 -> BF16 -> F32 (round to nearest even).  The oracle multiplies BF16 weights with BF16 activations.
__device__ __forceinline__ float bf16_round(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

/// Block-wide sum; every thread gets the result.  `red` needs blockDim.x / 32 floats.
__device__ float block_sum(float v, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();                       // `red` may still be read by a previous call
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float s = 0.0f;
    for (int w = 0; w < nw; ++w) s += red[w];
    return s;
}

cudaStream_t S(void* s) { return (cudaStream_t) s; }

// ------------------------------------------------------------------------------------------------ mHC

constexpr int kHcFlat = kHc * kEmbd;      // 16384
constexpr int kHcThreads = kHcMix * 32;   // one warp per coefficient

__global__ void hc_pre_kernel(const float* __restrict__ X, const uint16_t* __restrict__ fn,
                              const float* __restrict__ scale, const float* __restrict__ base, float* __restrict__ U,
                              float* __restrict__ post_out, float* __restrict__ comb_out, Eps eps) {
    __shared__ float red[kHcThreads / 32];
    __shared__ float M[kHcMix];
    __shared__ float pre[kHc];
    const int t = blockIdx.x;
    const float* x = X + (size_t) t * kHcFlat;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < kHcFlat; i += blockDim.x) ss += x[i] * x[i];
    const float inv = rsqrtf(block_sum(ss, red) / (float) kHcFlat + eps.rms);

    // one warp per output row of fn: z_i = bf16(x_i * inv) computed on the fly (x is re-read from L1/L2)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint16_t* row = fn + (size_t) warp * kHcFlat;
    float acc = 0.0f;
    for (int i = lane; i < kHcFlat; i += 32) acc += bf16_to_f32(row[i]) * bf16_round(x[i] * inv);
    acc = warp_sum(acc);
    if (lane == 0) M[warp] = acc;
    __syncthreads();

    if (threadIdx.x == 0) {
        float* post = post_out + (size_t) t * kHc;
        float* comb = comb_out + (size_t) t * kHc * kHc;
        for (int s = 0; s < kHc; ++s) {
            pre[s] = sigmoidf(M[s] * scale[0] + base[s]) + eps.hc;
            post[s] = 2.0f * sigmoidf(M[kHc + s] * scale[1] + base[kHc + s]);
        }
        // C[dst][src]; the coefficient of (dst, src) sits at 2*hc + dst + hc*src
        float C[kHc][kHc];
        for (int src = 0; src < kHc; ++src) {
            float a[kHc], mx = -CUDART_INF_F;
            for (int dst = 0; dst < kHc; ++dst) {
                const int m = 2 * kHc + dst + kHc * src;
                a[dst] = M[m] * scale[2] + base[m];
                mx = fmaxf(mx, a[dst]);
            }
            float sum = 0.0f;
            for (int dst = 0; dst < kHc; ++dst) sum += (a[dst] = expf(a[dst] - mx));
            for (int dst = 0; dst < kHc; ++dst) C[dst][src] = a[dst] / sum + eps.hc;    // softmax over dst, + eps
        }
        auto norm_rows = [&]() {          // divide each dst row by its sum over src (+ eps)
            for (int dst = 0; dst < kHc; ++dst) {
                float s = 0.0f;
                for (int src = 0; src < kHc; ++src) s += C[dst][src];
                s += eps.hc;
                for (int src = 0; src < kHc; ++src) C[dst][src] /= s;
            }
        };
        auto norm_cols = [&]() {          // divide each src column by its sum over dst (+ eps)
            for (int src = 0; src < kHc; ++src) {
                float s = 0.0f;
                for (int dst = 0; dst < kHc; ++dst) s += C[dst][src];
                s += eps.hc;
                for (int dst = 0; dst < kHc; ++dst) C[dst][src] /= s;
            }
        };
        norm_rows();                      // the reference calls this one "norm_cols" (it sums over src)
        for (int it = 1; it < 20; ++it) {
            norm_cols();
            norm_rows();
        }
        for (int dst = 0; dst < kHc; ++dst)
            for (int src = 0; src < kHc; ++src) comb[dst * kHc + src] = C[dst][src];
    }
    __syncthreads();

    float* u = U + (size_t) t * kEmbd;
    for (int i = threadIdx.x; i < kEmbd; i += blockDim.x) {
        float v = x[i] * pre[0];
        for (int s = 1; s < kHc; ++s) v += x[s * kEmbd + i] * pre[s];
        u[i] = v;
    }
}

// Decode (T <= kHcSplitT): the one-block-per-token kernel above runs on one SM (33 us per call on the 5090, 90 calls
// per token).  Split: (1) partial sums of squares over 64 chunks of 256, (2) per chunk, z = bf16(x * inv) and the 24
// partial dot products with fn (every block derives the same inv from the same 64 partials, in the same order),
// (3) per 256 columns of U, the 24 coefficients (64 partials each), the gates / Sinkhorn and the stream mix.
constexpr int kHcSplit = kHcFlat / 256;   // 64 chunks
constexpr int kHcSplitT = 8;
// scratch layout: ss [kHcSplitT][64], then dot [kHcSplitT][64][24]  (per call, the caller's buffer)
constexpr size_t kHcScratch = (size_t) kHcSplitT * kHcSplit * (1 + kHcMix);

__global__ void __launch_bounds__(256) hc_ss_kernel(const float* __restrict__ X, float* __restrict__ g_hc_ss) {
    __shared__ float red[8];
    const int t = blockIdx.y;
    const float v = X[(size_t) t * kHcFlat + blockIdx.x * 256 + threadIdx.x];
    const float ss = block_sum(v * v, red);
    if (threadIdx.x == 0) g_hc_ss[t * kHcSplit + blockIdx.x] = ss;
}

__device__ __forceinline__ float hc_inv(const float* g_hc_ss, int t, float eps_rms) {   // the same in every block / warp
    const int lane = threadIdx.x & 31;
    float ss = g_hc_ss[t * kHcSplit + lane] + g_hc_ss[t * kHcSplit + 32 + lane];
    ss = warp_sum(ss);
    return rsqrtf(ss / (float) kHcFlat + eps_rms);
}

__global__ void __launch_bounds__(256) hc_dot_kernel(const float* __restrict__ X, const uint16_t* __restrict__ fn,
                                                     float eps_rms, const float* __restrict__ g_hc_ss,
                                                     float* __restrict__ g_hc_dot) {
    __shared__ __align__(16) float z[256];
    const int t = blockIdx.y, c0 = blockIdx.x * 256;
    const float inv = hc_inv(g_hc_ss, t, eps_rms);
    z[threadIdx.x] = bf16_round(X[(size_t) t * kHcFlat + c0 + threadIdx.x] * inv);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int r = warp; r < kHcMix; r += 8) {              // a row's 256 weights: 8 per lane, one 16-byte load
        const uint4 w = *(const uint4*) (fn + (size_t) r * kHcFlat + c0 + lane * 8);
        const float* zz = z + lane * 8;
        const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc += __uint_as_float(ww[k] << 16) * zz[2 * k];
            acc += __uint_as_float(ww[k] & 0xFFFF0000u) * zz[2 * k + 1];
        }
        acc = warp_sum(acc);
        if (lane == 0) g_hc_dot[(t * kHcSplit + blockIdx.x) * kHcMix + r] = acc;
    }
}

__global__ void __launch_bounds__(256) hc_finish_kernel(const float* __restrict__ X, const float* __restrict__ scale,
                                                        const float* __restrict__ base, float* __restrict__ U,
                                                        float* __restrict__ post_out, float* __restrict__ comb_out,
                                                        Eps eps, const float* __restrict__ g_hc_dot) {
    __shared__ float M[kHcMix];
    __shared__ float pre[kHc];
    const int t = blockIdx.y;
    if (threadIdx.x < kHcMix) {
        float m = 0.0f;
        for (int b = 0; b < kHcSplit; ++b) m += g_hc_dot[(t * kHcSplit + b) * kHcMix + threadIdx.x];
        M[threadIdx.x] = m;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float post[kHc];
        for (int s = 0; s < kHc; ++s) {
            pre[s] = sigmoidf(M[s] * scale[0] + base[s]) + eps.hc;
            post[s] = 2.0f * sigmoidf(M[kHc + s] * scale[1] + base[kHc + s]);
        }
        if (blockIdx.x == 0) {
            for (int s = 0; s < kHc; ++s) post_out[(size_t) t * kHc + s] = post[s];
            float C[kHc][kHc];
            for (int src = 0; src < kHc; ++src) {
                float a[kHc], mx = -CUDART_INF_F;
                for (int dst = 0; dst < kHc; ++dst) {
                    const int m = 2 * kHc + dst + kHc * src;
                    a[dst] = M[m] * scale[2] + base[m];
                    mx = fmaxf(mx, a[dst]);
                }
                float sum = 0.0f;
                for (int dst = 0; dst < kHc; ++dst) sum += (a[dst] = expf(a[dst] - mx));
                for (int dst = 0; dst < kHc; ++dst) C[dst][src] = a[dst] / sum + eps.hc;
            }
            auto norm_rows = [&]() {
                for (int dst = 0; dst < kHc; ++dst) {
                    float s = 0.0f;
                    for (int src = 0; src < kHc; ++src) s += C[dst][src];
                    s += eps.hc;
                    for (int src = 0; src < kHc; ++src) C[dst][src] /= s;
                }
            };
            auto norm_cols = [&]() {
                for (int src = 0; src < kHc; ++src) {
                    float s = 0.0f;
                    for (int dst = 0; dst < kHc; ++dst) s += C[dst][src];
                    s += eps.hc;
                    for (int dst = 0; dst < kHc; ++dst) C[dst][src] /= s;
                }
            };
            norm_rows();
            for (int it = 1; it < 20; ++it) {
                norm_cols();
                norm_rows();
            }
            float* comb = comb_out + (size_t) t * kHc * kHc;
            for (int dst = 0; dst < kHc; ++dst)
                for (int src = 0; src < kHc; ++src) comb[dst * kHc + src] = C[dst][src];
        }
    }
    __syncthreads();
    const float* x = X + (size_t) t * kHcFlat;
    const int i = blockIdx.x * 256 + threadIdx.x;
    float v = x[i] * pre[0];
    for (int s = 1; s < kHc; ++s) v += x[s * kEmbd + i] * pre[s];
    U[(size_t) t * kEmbd + i] = v;
}

__global__ void hc_post_kernel(const float* __restrict__ Y, const float* __restrict__ R,
                               const float* __restrict__ post, const float* __restrict__ comb,
                               float* __restrict__ out) {
    const int t = blockIdx.y, dst = blockIdx.z;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kEmbd) return;
    const float* c = comb + ((size_t) t * kHc + dst) * kHc;
    const float* r = R + (size_t) t * kHcFlat;
    float v = Y[(size_t) t * kEmbd + i] * post[t * kHc + dst];
    for (int src = 0; src < kHc; ++src) v += r[src * kEmbd + i] * c[src];
    out[((size_t) t * kHc + dst) * kEmbd + i] = v;
}

__global__ void hc_mean_kernel(const float* __restrict__ X, float* __restrict__ out) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kEmbd) return;
    const float* x = X + (size_t) t * kHcFlat;
    out[(size_t) t * kEmbd + i] = (((x[i] + x[kEmbd + i]) + x[2 * kEmbd + i]) + x[3 * kEmbd + i]) * 0.25f;
}

// ------------------------------------------------------------------------------------------------ element-wise

__global__ void rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                                int width, float eps) {
    __shared__ float red[32];
    const float* xr = x + (size_t) blockIdx.x * width;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) ss += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum(ss, red) / (float) width + eps);
    float* yr = y + (size_t) blockIdx.x * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) yr[i] = xr[i] * inv * (w ? w[i] : 1.0f);
}

// rms_norm_kernel with a thread's loads issued together (opt-in, switch rms_batchload).  The legacy loops issue one
// load, wait for it, use it and only then issue the next: 16 + 16 serial round trips per thread at width 4096.  Here a
// thread loads a group of 16 / 8 / 4 / 2 / 1 of its elements first and then runs the legacy chain over the group, in
// the same ascending order.  The arithmetic is the sm_120 production binary's, operation for operation:
//   ss = fma(x_i, x_i, ss) from 0 over i = tid, tid + B, ... (FFMA.FTZ);  warp butterfly, then the warps in order;
//   inv = rsq(fma(rcp(width), sum, eps))  (MUFU.RCP, FFMA.FTZ, MUFU.RSQ: the legacy expression, left as it is);
//   y_i = (inv * x_i) * w_i  (two FMUL.FTZ; w null: y_i = inv * x_i).
// Thread count, stride and launch geometry are the legacy kernel's: a thread sums the same elements in the same order.
template <int N>
__device__ __forceinline__ float rms_ss_group(const float* p, int stride, float ss) {
    float v[N];
#pragma unroll
    for (int k = 0; k < N; ++k) v[k] = p[(size_t) k * stride];
#pragma unroll
    for (int k = 0; k < N; ++k) ss = __fmaf_rn(v[k], v[k], ss);
    return ss;
}

template <int N>
__device__ __forceinline__ void rms_scale_group(const float* p, const float* w, float* y, int stride, float inv) {
    float v[N], g[N];
#pragma unroll
    for (int k = 0; k < N; ++k) v[k] = p[(size_t) k * stride];
    if (w) {
#pragma unroll
        for (int k = 0; k < N; ++k) g[k] = w[(size_t) k * stride];
#pragma unroll
        for (int k = 0; k < N; ++k) y[(size_t) k * stride] = __fmul_rn(__fmul_rn(inv, v[k]), g[k]);
    } else {
#pragma unroll
        for (int k = 0; k < N; ++k) y[(size_t) k * stride] = __fmul_rn(inv, v[k]);
    }
}

__global__ void rms_norm_batch_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                                      int width, float eps) {
    __shared__ float red[32];
    const int B = blockDim.x;
    const float* xr = x + (size_t) blockIdx.x * width;
    float ss = 0.0f;
    int i = threadIdx.x;
    for (; i + 15 * B < width; i += 16 * B) ss = rms_ss_group<16>(xr + i, B, ss);
    if (i + 7 * B < width) { ss = rms_ss_group<8>(xr + i, B, ss); i += 8 * B; }
    if (i + 3 * B < width) { ss = rms_ss_group<4>(xr + i, B, ss); i += 4 * B; }
    if (i + B < width) { ss = rms_ss_group<2>(xr + i, B, ss); i += 2 * B; }
    if (i < width) ss = rms_ss_group<1>(xr + i, B, ss);
    const float inv = rsqrtf(block_sum(ss, red) / (float) width + eps);     // the legacy text, token for token
    float* yr = y + (size_t) blockIdx.x * width;
    i = threadIdx.x;
    for (; i + 15 * B < width; i += 16 * B) rms_scale_group<16>(xr + i, w ? w + i : nullptr, yr + i, B, inv);
    if (i + 7 * B < width) { rms_scale_group<8>(xr + i, w ? w + i : nullptr, yr + i, B, inv); i += 8 * B; }
    if (i + 3 * B < width) { rms_scale_group<4>(xr + i, w ? w + i : nullptr, yr + i, B, inv); i += 4 * B; }
    if (i + B < width) { rms_scale_group<2>(xr + i, w ? w + i : nullptr, yr + i, B, inv); i += 2 * B; }
    if (i < width) rms_scale_group<1>(xr + i, w ? w + i : nullptr, yr + i, B, inv);
}

__global__ void swiglu_clamp_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ h,
                                    int64_t n, float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gc = fminf(g[i], limit);
    const float uc = fminf(fmaxf(u[i], -limit), limit);
    h[i] = gc / (1.0f + expf(-gc)) * uc;
}

// ------------------------------------------------------------------------------------------------ router

// The router: the logits with one warp per expert over 36 blocks per token (one block per token read the 4.7 MB F32
// matrix on one SM, 61 us per call), then one warp per token selects the top 8 (ties to the lower expert index).
__global__ void __launch_bounds__(256) router_logits_kernel(const float* __restrict__ U, const float* __restrict__ W,
                                                            float* __restrict__ logits_out) {
    const int t = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.x * 8 + warp;
    if (e >= kExperts) return;
    const float4* w = (const float4*) (W + (size_t) e * kEmbd);
    const float4* u = (const float4*) (U + (size_t) t * kEmbd);
    float acc = 0.0f;
#pragma unroll 4
    for (int i = lane; i < kEmbd / 4; i += 32) {
        const float4 a = w[i], b = u[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) logits_out[(size_t) t * kExperts + e] = acc;
}

__global__ void router_select_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                     int32_t* __restrict__ ids_out, float* __restrict__ weights_out, float scale) {
    __shared__ float prob[kExperts];
    __shared__ float sel[kExperts];
    const int t = blockIdx.x, lane = threadIdx.x;
    for (int e = lane; e < kExperts; e += 32) {
        prob[e] = sigmoidf(logits[(size_t) t * kExperts + e]);
        sel[e] = prob[e] + bias[e];
    }
    __syncwarp();
    unsigned taken[(kExperts + 31) / 32] = {};
    int ids[kExpertsUsed];
    for (int r = 0; r < kExpertsUsed; ++r) {
        float best = -CUDART_INF_F;
        int bi = kExperts;
        for (int j = 0, e = lane; e < kExperts; ++j, e += 32)
            if (!(taken[j] & 1u) && (sel[e] > best || (sel[e] == best && e < bi))) { best = sel[e]; bi = e; }
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xFFFFFFFFu, best, o);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
        }
        ids[r] = bi;
        if ((bi & 31) == lane) taken[bi >> 5] |= 1u;
    }
    if (lane == 0) {
        float sum = 0.0f;
        for (int r = 0; r < kExpertsUsed; ++r) sum += prob[ids[r]];
        sum = fmaxf(sum, 6.103515625e-5f);
        for (int r = 0; r < kExpertsUsed; ++r) {
            ids_out[(size_t) t * kExpertsUsed + r] = ids[r];
            weights_out[(size_t) t * kExpertsUsed + r] = prob[ids[r]] / sum * scale;
        }
    }
}

// ------------------------------------------------------------------------------------------------ KDA

__global__ void kda_conv_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ hist,
                                float* __restrict__ y, int T, float* __restrict__ hist0, float* __restrict__ hist1) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kKdaInner) return;
    float h0 = hist[c], h1 = hist[kKdaInner + c], h2 = hist[2 * kKdaInner + c];
    const float w0 = w[c * kConv], w1 = w[c * kConv + 1], w2 = w[c * kConv + 2], w3 = w[c * kConv + 3];
    for (int t = 0; t < T; ++t) {
        const float xt = x[(size_t) t * kKdaInner + c];
        const float v = h0 * w0 + h1 * w1 + h2 * w2 + xt * w3;
        y[(size_t) t * kKdaInner + c] = v / (1.0f + expf(-v));
        h0 = h1; h1 = h2; h2 = xt;
        if (t == 0 && hist0) { hist0[c] = h0; hist0[kKdaInner + c] = h1; hist0[2 * kKdaInner + c] = h2; }
        if (t == 1 && hist1) { hist1[c] = h0; hist1[kKdaInner + c] = h1; hist1[2 * kKdaInner + c] = h2; }
    }
    hist[c] = h0; hist[kKdaInner + c] = h1; hist[2 * kKdaInner + c] = h2;
}

__global__ void kda_gates_kernel(const float* __restrict__ z, const float* __restrict__ dt_bias,
                                 const float* __restrict__ A, float* __restrict__ g, float* __restrict__ beta,
                                 int T, float lower) {
    const int64_t n = (int64_t) T * kKdaInner;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const int c = (int) (i % kKdaInner), h = c / kKdaDim;
        g[i] = lower * sigmoidf(-(z[i] + dt_bias[c]) * A[h]);
    }
    if (i < (int64_t) T * kKdaHeads) beta[i] = sigmoidf(beta[i]);
}

/// One block per head, one thread per value column j; the column S[:, j] lives in registers for all T tokens.
__global__ void __launch_bounds__(kKdaDim) kda_recurrence_kernel(float* __restrict__ state, const float* __restrict__ q,
                                                                 const float* __restrict__ k, const float* __restrict__ v,
                                                                 const float* __restrict__ g, const float* __restrict__ beta,
                                                                 float* __restrict__ o, int T, float eps_l2,
                                                                 float* __restrict__ state0, float* __restrict__ state1) {
    __shared__ float qs[kKdaDim], ks[kKdaDim], eg[kKdaDim];
    __shared__ float red[kKdaDim / 32];
    const int h = blockIdx.x, j = threadIdx.x;
    float* S = state + (size_t) h * kKdaDim * kKdaDim;
    float s[kKdaDim];
#pragma unroll
    for (int i = 0; i < kKdaDim; ++i) s[i] = S[i * kKdaDim + j];

    const float out_scale = rsqrtf((float) kKdaDim);
    for (int t = 0; t < T; ++t) {
        const size_t base = ((size_t) t * kKdaHeads + h) * kKdaDim;
        const float qj = q[base + j], kj = k[base + j];
        const float rq = rsqrtf(block_sum(qj * qj, red) + eps_l2);
        const float rk = rsqrtf(block_sum(kj * kj, red) + eps_l2);
        qs[j] = qj * rq;
        ks[j] = kj * rk;
        eg[j] = expf(g[base + j]);
        __syncthreads();
        float pred = 0.0f;
#pragma unroll
        for (int i = 0; i < kKdaDim; ++i) {
            s[i] *= eg[i];
            pred += s[i] * ks[i];
        }
        const float delta = beta[(size_t) t * kKdaHeads + h] * (v[base + j] - pred);
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < kKdaDim; ++i) {
            s[i] += ks[i] * delta;
            acc += s[i] * qs[i];
        }
        o[base + j] = acc * out_scale;
        if (t == 0 && state0) {
            float* S0 = state0 + (size_t) h * kKdaDim * kKdaDim;
#pragma unroll
            for (int i = 0; i < kKdaDim; ++i) S0[i * kKdaDim + j] = s[i];
        }
        if (t == 1 && state1) {                // the state after the second token (MTP depth 2's verify of three)
            float* S1 = state1 + (size_t) h * kKdaDim * kKdaDim;
#pragma unroll
            for (int i = 0; i < kKdaDim; ++i) S1[i * kKdaDim + j] = s[i];
        }
        __syncthreads();                   // qs/ks/eg are rewritten by the next token
    }
#pragma unroll
    for (int i = 0; i < kKdaDim; ++i) S[i * kKdaDim + j] = s[i];
}

// Exact arithmetic of the production sm_120 binary, with short-lived shared operands.
// Keep the eleven arguments and snapshot indices 0/9/10 identical to the legacy kernel.
__global__ void __launch_bounds__(kKdaDim) kda_recurrence_reg_kernel(float* __restrict__ state, const float* __restrict__ q,
                                                                 const float* __restrict__ k, const float* __restrict__ v,
                                                                 const float* __restrict__ g, const float* __restrict__ beta,
                                                                 float* __restrict__ o, int T, float eps_l2,
                                                                 float* __restrict__ state0, float* __restrict__ state1) {
    __shared__ float qs[kKdaDim], ks[kKdaDim], eg[kKdaDim];
    __shared__ float red[kKdaDim / 32];
    const volatile float* veg = eg;
    const volatile float* vks = ks;
    const int h = blockIdx.x, j = threadIdx.x;
    float* S = state + (size_t) h * kKdaDim * kKdaDim;
    float s[kKdaDim];
#pragma unroll
    for (int i = 0; i < kKdaDim; ++i) s[i] = S[i * kKdaDim + j];
    const float out_scale = rsqrtf((float) kKdaDim);
    for (int t = 0; t < T; ++t) {
        const size_t base = ((size_t) t * kKdaHeads + h) * kKdaDim;
        const float qj = q[base + j], kj = k[base + j];
        const float rq = rsqrtf(block_sum(qj * qj, red) + eps_l2);
        const float rk = rsqrtf(block_sum(kj * kj, red) + eps_l2);
        qs[j] = qj * rq;
        ks[j] = kj * rk;
        eg[j] = expf(g[base + j]);
        __syncthreads();
        float pred = 0.0f;
#pragma unroll
        for (int i = 0; i < kKdaDim; ++i) {
            const float ei = veg[i], ki = vks[i];
            pred = __fmaf_rn(__fmul_rn(ei, s[i]), ki, pred);
        }
        const float delta = __fmul_rn(beta[(size_t) t * kKdaHeads + h], __fsub_rn(v[base + j], pred));
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < kKdaDim; ++i) {
            const float ei = veg[i], ki = vks[i];
            s[i] = __fmaf_rn(ei, s[i], __fmul_rn(delta, ki));
            acc = __fmaf_rn(s[i], qs[i], acc);
        }
        o[base + j] = acc * out_scale;
        if (t == 0 && state0) {
            float* S0 = state0 + (size_t) h * kKdaDim * kKdaDim;
#pragma unroll
            for (int i = 0; i < kKdaDim; ++i) S0[i * kKdaDim + j] = s[i];
        }
        if (t == 1 && state1) {
            float* S1 = state1 + (size_t) h * kKdaDim * kKdaDim;
#pragma unroll
            for (int i = 0; i < kKdaDim; ++i) S1[i * kKdaDim + j] = s[i];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < kKdaDim; ++i) S[i * kKdaDim + j] = s[i];
}

// Prompt-only preparation; destroys q/k/g after convolution history has been committed.
// The 128-thread reduction tree and expressions match the original recurrence.
__global__ void kda_prepare_prompt_kernel(float* __restrict__ q, float* __restrict__ k,
                                          float* __restrict__ g, float eps_l2) {
    __shared__ float red[kKdaDim / 32];
    const int h=blockIdx.x, t=blockIdx.y, j=threadIdx.x;
    const size_t base=((size_t)t*kKdaHeads+h)*kKdaDim;
    const float qj=q[base+j], kj=k[base+j];
    const float rq=rsqrtf(block_sum(qj*qj,red)+eps_l2);
    const float rk=rsqrtf(block_sum(kj*kj,red)+eps_l2);
    q[base+j]=qj*rq;
    k[base+j]=kj*rk;
    g[base+j]=expf(g[base+j]);
}

// Each CTA owns 32 disjoint value columns. Tokens and key-axis updates remain sequential.
__global__ void __launch_bounds__(32) kda_value_split_kernel(float* __restrict__ state,
        const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
        const float* __restrict__ eg_in, const float* __restrict__ beta, float* __restrict__ o, int T) {
    __shared__ float qs[kKdaDim], ks[kKdaDim], eg[kKdaDim];
    const int h=blockIdx.x, lane=threadIdx.x, j=32*blockIdx.y+lane;
    float* S=state+(size_t)h*kKdaDim*kKdaDim;
    float st[kKdaDim];
#pragma unroll
    for(int i=0;i<kKdaDim;++i) st[i]=S[i*kKdaDim+j];
    const float out_scale=rsqrtf((float)kKdaDim);
    for(int t=0;t<T;++t) {
        const size_t base=((size_t)t*kKdaHeads+h)*kKdaDim;
        for(int i=lane;i<kKdaDim;i+=32) {qs[i]=q[base+i];ks[i]=k[base+i];eg[i]=eg_in[base+i];}
        __syncthreads();
        float pred=0.0f;
#pragma unroll
        for(int i=0;i<kKdaDim;++i) {
            st[i]*=eg[i];
            pred+=st[i]*ks[i];
        }
        const float delta=beta[(size_t)t*kKdaHeads+h]*(v[base+j]-pred);
        float acc=0.0f;
#pragma unroll
        for(int i=0;i<kKdaDim;++i) {
            st[i]+=ks[i]*delta;
            acc+=st[i]*qs[i];
        }
        o[base+j]=acc*out_scale;
        __syncthreads();
    }
#pragma unroll
    for(int i=0;i<kKdaDim;++i) S[i*kKdaDim+j]=st[i];
}

__global__ void kda_out_gate_kernel(const float* __restrict__ o, const float* __restrict__ w,
                                    const float* __restrict__ g2, float* __restrict__ y, float eps) {
    __shared__ float red[kKdaDim / 32];
    const size_t row = (size_t) blockIdx.x * kKdaDim;
    const int j = threadIdx.x;
    const float x = o[row + j];
    const float inv = rsqrtf(block_sum(x * x, red) / (float) kKdaDim + eps);
    y[row + j] = x * inv * w[j] * sigmoidf(g2[row + j]);
}

// ------------------------------------------------------------------------------------------------ W8-SMALL (opt-in)

/// router_select_kernel's result with one thread per expert: rank = the experts ahead in (sel descending, lower index
/// first).  The 8 warp rounds of router_select_kernel pick exactly ranks 0..7 in that order (the order is a strict
/// weak order without NaN: -0 == +0 and, under -ftz, denormals == 0 in both kernels' compares).  A NaN anywhere: the
/// original warp loop, verbatim, on the first warp.  Lane 0's weights: the same statements in the same r order.
__global__ void __launch_bounds__(kExperts) router_select_par_kernel(const float* __restrict__ logits,
                                                                    const float* __restrict__ bias,
                                                                    int32_t* __restrict__ ids_out,
                                                                    float* __restrict__ weights_out, float scale) {
    __shared__ float prob[kExperts];
    __shared__ __align__(16) float sel[kExperts];
    __shared__ int sid[kExpertsUsed];
    __shared__ int any_nan;
    const int t = blockIdx.x, e = threadIdx.x;
    if (e == 0) any_nan = 0;
    prob[e] = sigmoidf(logits[(size_t) t * kExperts + e]);
    sel[e] = prob[e] + bias[e];
    __syncthreads();
    const float me = sel[e];
    if (isnan(me)) any_nan = 1;                    // same value from every writer
    __syncthreads();
    if (any_nan) {                                 // router_select_kernel's body (one warp), unchanged
        if (e >= 32) return;
        const int lane = e;
        unsigned taken[(kExperts + 31) / 32] = {};
        int ids[kExpertsUsed];
        for (int r = 0; r < kExpertsUsed; ++r) {
            float best = -CUDART_INF_F;
            int bi = kExperts;
            for (int j = 0, x = lane; x < kExperts; ++j, x += 32)
                if (!(taken[j] & 1u) && (sel[x] > best || (sel[x] == best && x < bi))) { best = sel[x]; bi = x; }
            for (int o = 16; o > 0; o >>= 1) {
                const float ob = __shfl_xor_sync(0xFFFFFFFFu, best, o);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
                if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
            }
            ids[r] = bi;
            if ((bi & 31) == lane) taken[bi >> 5] |= 1u;
        }
        if (lane == 0) {
            float sum = 0.0f;
            for (int r = 0; r < kExpertsUsed; ++r) sum += prob[ids[r]];
            sum = fmaxf(sum, 6.103515625e-5f);
            for (int r = 0; r < kExpertsUsed; ++r) {
                ids_out[(size_t) t * kExpertsUsed + r] = ids[r];
                weights_out[(size_t) t * kExpertsUsed + r] = prob[ids[r]] / sum * scale;
            }
        }
        return;
    }
    static_assert(kExperts % 4 == 0, "float4 reads of sel");
    int rank = 0;
    const float4* sel4 = reinterpret_cast<const float4*>(sel);
#pragma unroll 8
    for (int j4 = 0; j4 < kExperts / 4; ++j4) {
        const float4 o = sel4[j4];
        const int j = 4 * j4;
        rank += (o.x > me || (o.x == me && j + 0 < e)) ? 1 : 0;
        rank += (o.y > me || (o.y == me && j + 1 < e)) ? 1 : 0;
        rank += (o.z > me || (o.z == me && j + 2 < e)) ? 1 : 0;
        rank += (o.w > me || (o.w == me && j + 3 < e)) ? 1 : 0;
    }
    if (rank < kExpertsUsed) sid[rank] = e;
    __syncthreads();
    if (e == 0) {
        int ids[kExpertsUsed];
        for (int r = 0; r < kExpertsUsed; ++r) ids[r] = sid[r];
        float sum = 0.0f;
        for (int r = 0; r < kExpertsUsed; ++r) sum += prob[ids[r]];
        sum = fmaxf(sum, 6.103515625e-5f);
        for (int r = 0; r < kExpertsUsed; ++r) {
            ids_out[(size_t) t * kExpertsUsed + r] = ids[r];
            weights_out[(size_t) t * kExpertsUsed + r] = prob[ids[r]] / sum * scale;
        }
    }
}

/// kda_recurrence_reg_kernel with grid (64 heads, 4) x 32 threads: CTA y owns value columns 32y .. 32y+31.  The q / k
/// norms: block_sum's per-warp xor trees (warp w held elements 32w + lane) and its 0 + r0 + r1 + r2 + r3, computed by
/// this one warp for all four warps; qs / ks / eg for all 128 keys with the same expressions.  The column loop is
/// kda_recurrence_reg_kernel's text.  Eleven arguments, snapshots at 9 / 10.
__global__ void __launch_bounds__(32) kda_recurrence_reg_split_kernel(float* __restrict__ state, const float* __restrict__ q,
                                                                      const float* __restrict__ k, const float* __restrict__ v,
                                                                      const float* __restrict__ g, const float* __restrict__ beta,
                                                                      float* __restrict__ o, int T, float eps_l2,
                                                                      float* __restrict__ state0, float* __restrict__ state1) {
    __shared__ float qs[kKdaDim], ks[kKdaDim], eg[kKdaDim];
    const volatile float* veg = eg;
    const volatile float* vks = ks;
    const int h = blockIdx.x, lane = threadIdx.x, j = 32 * blockIdx.y + lane;
    float* S = state + (size_t) h * kKdaDim * kKdaDim;
    float s[kKdaDim];
#pragma unroll
    for (int i = 0; i < kKdaDim; ++i) s[i] = S[i * kKdaDim + j];
    const float out_scale = rsqrtf((float) kKdaDim);
    constexpr int kW = kKdaDim / 32;
    for (int t = 0; t < T; ++t) {
        const size_t base = ((size_t) t * kKdaHeads + h) * kKdaDim;
        float qv[kW], kv[kW], rq_w[kW], rk_w[kW];
#pragma unroll
        for (int w = 0; w < kW; ++w) { qv[w] = q[base + 32 * w + lane]; kv[w] = k[base + 32 * w + lane]; }
#pragma unroll
        for (int w = 0; w < kW; ++w) {             // red[w] = lane 0's warp_sum (every lane holds the same sum)
            rq_w[w] = __shfl_sync(0xFFFFFFFFu, warp_sum(qv[w] * qv[w]), 0);
            rk_w[w] = __shfl_sync(0xFFFFFFFFu, warp_sum(kv[w] * kv[w]), 0);
        }
        float sq = 0.0f, sk = 0.0f;
        for (int w = 0; w < kW; ++w) sq += rq_w[w];
        for (int w = 0; w < kW; ++w) sk += rk_w[w];
        const float rq = rsqrtf(sq + eps_l2);
        const float rk = rsqrtf(sk + eps_l2);
#pragma unroll
        for (int w = 0; w < kW; ++w) {
            qs[32 * w + lane] = qv[w] * rq;
            ks[32 * w + lane] = kv[w] * rk;
            eg[32 * w + lane] = expf(g[base + 32 * w + lane]);
        }
        __syncthreads();
        float pred = 0.0f;
#pragma unroll
        for (int i = 0; i < kKdaDim; ++i) {
            const float ei = veg[i], ki = vks[i];
            pred = __fmaf_rn(__fmul_rn(ei, s[i]), ki, pred);
        }
        const float delta = __fmul_rn(beta[(size_t) t * kKdaHeads + h], __fsub_rn(v[base + j], pred));
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < kKdaDim; ++i) {
            const float ei = veg[i], ki = vks[i];
            s[i] = __fmaf_rn(ei, s[i], __fmul_rn(delta, ki));
            acc = __fmaf_rn(s[i], qs[i], acc);
        }
        o[base + j] = acc * out_scale;
        if (t == 0 && state0) {
            float* S0 = state0 + (size_t) h * kKdaDim * kKdaDim;
#pragma unroll
            for (int i = 0; i < kKdaDim; ++i) S0[i * kKdaDim + j] = s[i];
        }
        if (t == 1 && state1) {
            float* S1 = state1 + (size_t) h * kKdaDim * kKdaDim;
#pragma unroll
            for (int i = 0; i < kKdaDim; ++i) S1[i * kKdaDim + j] = s[i];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < kKdaDim; ++i) S[i * kKdaDim + j] = s[i];
}

// argmax_p over CTAs (engine.cu's argmax_p_kernel: 1 CTA, 1024 threads, thread t owns i = t, t + 1024, ...).
constexpr int kApThreads = 1024;                   // the original's blockDim: the strides and the tree's leaves
constexpr int kApMaxBlocks = 64, kApMaxThreads = 256;
constexpr int kApSumBlocks = 32, kApSumThreads = kApThreads / kApSumBlocks;
constexpr int kApUnroll = 8;
struct ApScratch { float m[kApMaxBlocks]; int mi[kApMaxBlocks]; double z[kApThreads]; };

__device__ __forceinline__ bool ap_better(float a, int ai, float m, int mi) { return a > m || (a == m && ai < mi); }

/// Pass 1: (max, lowest index) per CTA.  The pair is the order's greatest element, so no partition changes it.
__global__ void __launch_bounds__(kApMaxThreads) argmax_p_max_kernel(const float* __restrict__ v, int n,
                                                                     ApScratch* __restrict__ sc) {
    __shared__ float sm[kApMaxThreads];
    __shared__ int si[kApMaxThreads];
    const int t = threadIdx.x;
    float m = -INFINITY;
    int mi = 0x7fffffff;
    for (int i = blockIdx.x * kApMaxThreads + t; i < n; i += gridDim.x * kApMaxThreads) {
        const float x = v[i];
        if (x > m) { m = x; mi = i; }
    }
    sm[t] = m;
    si[t] = mi;
    __syncthreads();
    for (int hh = kApMaxThreads / 2; hh > 0; hh >>= 1) {
        if (t < hh && ap_better(sm[t + hh], si[t + hh], sm[t], si[t])) { sm[t] = sm[t + hh]; si[t] = si[t + hh]; }
        __syncthreads();
    }
    if (t == 0) { sc->m[blockIdx.x] = sm[0]; sc->mi[blockIdx.x] = si[0]; }
}

__device__ __forceinline__ void ap_final_max(const ApScratch* sc, int blocks, float& mx, int& id) {
    mx = sc->m[0];
    id = sc->mi[0];
    for (int b = 1; b < blocks; ++b)
        if (ap_better(sc->m[b], sc->mi[b], mx, id)) { mx = sc->m[b]; id = sc->mi[b]; }
}

/// Pass 2: virtual thread u (0..1023) = the original thread u: its double sum of float exps in index order.  The
/// loads of 8 strides are issued together; the adds stay in order.
__global__ void __launch_bounds__(kApSumThreads) argmax_p_sum_kernel(const float* __restrict__ v, int n, int blocks,
                                                                     ApScratch* __restrict__ sc) {
    float mx;
    int id;
    ap_final_max(sc, blocks, mx, id);
    const int u = blockIdx.x * kApSumThreads + threadIdx.x;
    double z = 0;
    int i = u;
    for (; i + (kApUnroll - 1) * kApThreads < n; i += kApUnroll * kApThreads) {
        float x[kApUnroll];
#pragma unroll
        for (int r = 0; r < kApUnroll; ++r) x[r] = v[i + r * kApThreads];
#pragma unroll
        for (int r = 0; r < kApUnroll; ++r) z += (double) expf(x[r] - mx);
    }
    for (; i < n; i += kApThreads) z += (double) expf(v[i] - mx);
    sc->z[u] = z;
}

/// Pass 3: the original's 1024-leaf tree (ssum[t] += ssum[t + h], h = 512 .. 1) and its output statement.
__global__ void __launch_bounds__(kApThreads) argmax_p_tree_kernel(int blocks, const ApScratch* __restrict__ sc,
                                                                   ArgmaxPick* __restrict__ out) {
    __shared__ double ssum[kApThreads];
    const int t = threadIdx.x;
    ssum[t] = sc->z[t];
    __syncthreads();
    for (int hh = kApThreads / 2; hh > 0; hh >>= 1) {
        if (t < hh) ssum[t] += ssum[t + hh];
        __syncthreads();
    }
    if (t == 0) {
        float mx;
        int id;
        ap_final_max(sc, blocks, mx, id);
        out->id = id;
        out->p = (float) (1.0 / ssum[0]);
    }
}

}  // namespace

void hc_pre(const float* X, const uint16_t* fn, const float* scale, const float* base, float* U, float* post,
            float* comb, int T, Eps eps, void* stream, float* scratch) {
    if (scratch && T <= kHcSplitT) {
        float* ss = scratch;
        float* dot = scratch + (size_t) kHcSplitT * kHcSplit;
        hc_ss_kernel<<<dim3(kHcSplit, T), 256, 0, S(stream)>>>(X, ss);
        hc_dot_kernel<<<dim3(kHcSplit, T), 256, 0, S(stream)>>>(X, fn, eps.rms, ss, dot);
        hc_finish_kernel<<<dim3(kEmbd / 256, T), 256, 0, S(stream)>>>(X, scale, base, U, post, comb, eps, dot);
        return;
    }
    hc_pre_kernel<<<T, kHcThreads, 0, S(stream)>>>(X, fn, scale, base, U, post, comb, eps);
}

size_t hc_pre_scratch_floats() { return kHcScratch; }

void hc_post(const float* Y, const float* R, const float* post, const float* comb, float* out, int T, void* stream) {
    hc_post_kernel<<<dim3(kEmbd / 256, T, kHc), 256, 0, S(stream)>>>(Y, R, post, comb, out);
}

void hc_mean(const float* X, float* out, int T, void* stream) {
    hc_mean_kernel<<<dim3(kEmbd / 256, T), 256, 0, S(stream)>>>(X, out);
}

void rms_norm(const float* x, const float* w, float* y, int rows, int width, float eps, void* stream) {
    rms_norm_kernel<<<rows, 256, 0, S(stream)>>>(x, w, y, width, eps);
}

void rms_norm_batch(const float* x, const float* w, float* y, int rows, int width, float eps, void* stream) {
    rms_norm_batch_kernel<<<rows, 256, 0, S(stream)>>>(x, w, y, width, eps);
}

void swiglu_clamp(const float* g, const float* u, float* h, int64_t n, float limit, void* stream) {
    swiglu_clamp_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, S(stream)>>>(g, u, h, n, limit);
}

void router(const float* U, const float* W, const float* bias, float* logits, int32_t* ids, float* weights, int T,
            float scale, void* stream) {
    router_logits_kernel<<<dim3((kExperts + 7) / 8, T), 256, 0, S(stream)>>>(U, W, logits);
    router_select_kernel<<<T, 32, 0, S(stream)>>>(logits, bias, ids, weights, scale);
}

void kda_conv(const float* x, const float* w, float* hist, float* y, int T, void* stream, float* hist0, float* hist1) {
    kda_conv_kernel<<<kKdaInner / 256, 256, 0, S(stream)>>>(x, w, hist, y, T, hist0, hist1);
}

void kda_gates(const float* z, const float* dt_bias, const float* A, float* g, float* beta, int T, float lower,
               void* stream) {
    const int64_t n = (int64_t) T * kKdaInner;
    kda_gates_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, S(stream)>>>(z, dt_bias, A, g, beta, T, lower);
}

void kda_recurrence(float* state, const float* q, const float* k, const float* v, const float* g,
                    const float* beta, float* o, int T, float eps_l2, void* stream, float* state0, float* state1) {
    kda_recurrence_kernel<<<kKdaHeads, kKdaDim, 0, S(stream)>>>(state, q, k, v, g, beta, o, T, eps_l2, state0, state1);
}

void kda_prepare_prompt(float* q,float* k,float* g,int T,float eps_l2,void* stream) {
    kda_prepare_prompt_kernel<<<dim3(kKdaHeads,T),kKdaDim,0,S(stream)>>>(q,k,g,eps_l2);
}
void kda_recurrence_value_split(float* state,const float* q,const float* k,const float* v,
                                const float* exp_g,const float* beta,float* o,int T,void* stream) {
    kda_value_split_kernel<<<dim3(kKdaHeads,4),32,0,S(stream)>>>(state,q,k,v,exp_g,beta,o,T);
}

void kda_out_gate(const float* o, const float* w, const float* g2, float* y, int T, float eps, void* stream) {
    kda_out_gate_kernel<<<T * kKdaHeads, kKdaDim, 0, S(stream)>>>(o, w, g2, y, eps);
}

void kda_recurrence_reg(float* state, const float* q, const float* k, const float* v, const float* g,
                        const float* beta, float* o, int T, float eps_l2, void* stream, float* state0, float* state1) {
    kda_recurrence_reg_kernel<<<kKdaHeads, kKdaDim, 0, S(stream)>>>(state, q, k, v, g, beta, o, T, eps_l2, state0, state1);
}

// W8-SMALL (opt-in)
void router_par(const float* U, const float* W, const float* bias, float* logits, int32_t* ids, float* weights, int T,
                float scale, void* stream) {
    router_logits_kernel<<<dim3((kExperts + 7) / 8, T), 256, 0, S(stream)>>>(U, W, logits);
    router_select_par_kernel<<<T, kExperts, 0, S(stream)>>>(logits, bias, ids, weights, scale);
}

void kda_recurrence_reg_split(float* state, const float* q, const float* k, const float* v, const float* g,
                              const float* beta, float* o, int T, float eps_l2, void* stream, float* state0,
                              float* state1) {
    kda_recurrence_reg_split_kernel<<<dim3(kKdaHeads, kKdaDim / 32), 32, 0, S(stream)>>>(state, q, k, v, g, beta, o, T,
                                                                                        eps_l2, state0, state1);
}

size_t argmax_p_split_scratch() { return sizeof(ApScratch); }

void argmax_p_split(const float* v, int n, ArgmaxPick* out, void* scratch, void* stream) {
    auto* sc = static_cast<ApScratch*>(scratch);
    const int blocks = std::max(1, std::min(kApMaxBlocks, (n + kApMaxThreads - 1) / kApMaxThreads));
    argmax_p_max_kernel<<<blocks, kApMaxThreads, 0, S(stream)>>>(v, n, sc);
    argmax_p_sum_kernel<<<kApSumBlocks, kApSumThreads, 0, S(stream)>>>(v, n, blocks, sc);
    argmax_p_tree_kernel<<<1, kApThreads, 0, S(stream)>>>(blocks, sc, out);
}

}  // namespace strata::glm
