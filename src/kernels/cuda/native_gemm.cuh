// Selected integer unpacking and MMA fragments adapted from llama.cpp
// ggml-cuda/{mmq-load-tiles.cuh,mma.cuh,mmid.cuh}, MIT (third_party/ggml/LICENSE).
// Strata's Q8_1 layout, entry indirection, scale arithmetic and dispatch are local.
#pragma once
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <array>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#ifndef GGML_COMMON_DECL_CUDA
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#endif

namespace strata::kernels::gemm_detail {
constexpr int expert_threshold = 16; // 5090 crossover: 12 marginal, 16 consistently beneficial.

// Per-TU, per-device thread-safe admission cache for sm_120 integer MMA kernels.
// Each TU instantiates its own DeviceTcProbeCache for its own representative kernel symbol.
class DeviceTcProbeCache {
public:
    NativeInt8TcProbe probe(int requested_device, const void* symbol) {
        int dev = requested_device;
        if (dev < 0) {
            const cudaError_t ge = cudaGetDevice(&dev);
            if (ge != cudaSuccess) {
                throw std::runtime_error(std::string("native INT8 TC probe cudaGetDevice: ") + cudaGetErrorString(ge));
            }
        }
        if (dev < 0) {
            throw std::invalid_argument("native INT8 TC probe: invalid device");
        }
        RawProbe raw{};
        if (!try_get_cached(dev, raw)) {
            std::lock_guard<std::mutex> lock(mu_);
            if (!try_get_cached_locked(dev, raw)) {
                raw = probe_uncached(dev, symbol);
                store_locked(dev, raw);
            }
        }
        const NativeInt8TcEnv env = read_native_int8_tc_env();
        return resolve_native_int8_tc(dev, raw.cc_major, raw.cc_minor, raw.attr_ok, raw.binary_version,
                                      raw.ptx_version, env.disabled, env.name);
    }

    bool lazy_available(void* stream, const void* symbol, const char* label) {
        const NativeInt8TcEnv env = read_native_int8_tc_env();
        if (env.disabled) return false;
        int dev = -1;
        const cudaError_t ge = cudaGetDevice(&dev);
        if (ge != cudaSuccess) {
            throw std::runtime_error(std::string("native INT8 TC cudaGetDevice: ") + cudaGetErrorString(ge));
        }
        RawProbe raw{};
        if (try_get_cached(dev, raw)) {
            return resolve_native_int8_tc(dev, raw.cc_major, raw.cc_minor, raw.attr_ok, raw.binary_version,
                                          raw.ptx_version, false, nullptr)
                .available;
        }
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const cudaError_t ce = cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &cap);
        bool capturing = false;
        if (ce == cudaErrorStreamCaptureImplicit) {
            (void) cudaGetLastError();
            capturing = true;
        } else if (ce != cudaSuccess) {
            throw std::runtime_error(std::string("native INT8 TC cudaStreamIsCapturing: ") + cudaGetErrorString(ce));
        } else {
            capturing = (cap != cudaStreamCaptureStatusNone);
        }
        if (capturing) {
            if (!capture_warned_.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "INFO %s capture_deferred=1 device=%d reason=capture_unprobed "
                             "(DP4A fallback for this call; not cached)\n",
                             label, dev);
            }
            return false;
        }
        return probe(dev, symbol).available;
    }

private:
    struct RawProbe {
        int cc_major = 0;
        int cc_minor = 0;
        bool attr_ok = false;
        int binary_version = 0;
        int ptx_version = 0;
    };
    struct FastSlot {
        std::atomic<bool> ready{false};
        RawProbe raw{};
    };
    static constexpr int kFastDevices = 64;

    bool try_get_cached(int dev, RawProbe& out) {
        if (dev >= 0 && dev < kFastDevices) {
            const FastSlot& slot = fast_[size_t(dev)];
            if (slot.ready.load(std::memory_order_acquire)) {
                out = slot.raw;
                return true;
            }
            return false;
        }
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = overflow_.find(dev);
        if (it == overflow_.end()) return false;
        out = it->second;
        return true;
    }

    bool try_get_cached_locked(int dev, RawProbe& out) const {
        if (dev >= 0 && dev < kFastDevices) {
            const FastSlot& slot = fast_[size_t(dev)];
            if (slot.ready.load(std::memory_order_relaxed)) {
                out = slot.raw;
                return true;
            }
            return false;
        }
        const auto it = overflow_.find(dev);
        if (it == overflow_.end()) return false;
        out = it->second;
        return true;
    }

    void store_locked(int dev, const RawProbe& raw) {
        if (dev >= 0 && dev < kFastDevices) {
            FastSlot& slot = fast_[size_t(dev)];
            slot.raw = raw;
            slot.ready.store(true, std::memory_order_release);
        } else {
            overflow_[dev] = raw;
        }
    }

    static RawProbe probe_uncached(int dev, const void* symbol) {
        RawProbe raw{};
        cudaError_t e = cudaDeviceGetAttribute(&raw.cc_major, cudaDevAttrComputeCapabilityMajor, dev);
        if (e != cudaSuccess) {
            throw std::runtime_error(std::string("native INT8 TC probe cc_major: ") + cudaGetErrorString(e));
        }
        e = cudaDeviceGetAttribute(&raw.cc_minor, cudaDevAttrComputeCapabilityMinor, dev);
        if (e != cudaSuccess) {
            throw std::runtime_error(std::string("native INT8 TC probe cc_minor: ") + cudaGetErrorString(e));
        }
        if (raw.cc_major < 12) return raw;

        int prev_dev = -1;
        const cudaError_t ge = cudaGetDevice(&prev_dev);
        if (ge != cudaSuccess) {
            throw std::runtime_error(std::string("native INT8 TC probe cudaGetDevice: ") + cudaGetErrorString(ge));
        }
        bool switched = false;
        if (prev_dev != dev) {
            const cudaError_t se = cudaSetDevice(dev);
            if (se != cudaSuccess) {
                throw std::runtime_error(std::string("native INT8 TC probe cudaSetDevice: ") + cudaGetErrorString(se));
            }
            switched = true;
        }

        cudaFuncAttributes attr{};
        const cudaError_t ae = cudaFuncGetAttributes(&attr, symbol);
        std::string query_err;
        if (ae == cudaSuccess) {
            raw.attr_ok = true;
            raw.binary_version = attr.binaryVersion;
            raw.ptx_version = attr.ptxVersion;
        } else if (ae == cudaErrorInvalidDeviceFunction || ae == cudaErrorNoKernelImageForDevice) {
            (void) cudaGetLastError();
            raw.attr_ok = false;
        } else {
            query_err = std::string("native INT8 TC image query: ") + cudaGetErrorString(ae);
        }

        if (switched) {
            const cudaError_t re = cudaSetDevice(prev_dev);
            if (re != cudaSuccess) {
                const std::string restore_err =
                    std::string("native INT8 TC probe restore cudaSetDevice: ") + cudaGetErrorString(re);
                if (!query_err.empty()) {
                    throw std::runtime_error(query_err + "; " + restore_err);
                }
                throw std::runtime_error(restore_err);
            }
        }
        if (!query_err.empty()) {
            throw std::runtime_error(query_err);
        }
        return raw;
    }

    std::array<FastSlot, kFastDevices> fast_{};
    std::mutex mu_;
    std::unordered_map<int, RawProbe> overflow_;
    std::atomic<bool> capture_warned_{false};
};

// Four consecutive, signed quantized values in logical K order. No FP16 weight
// reconstruction: subscales are applied to the integer MMA results in FP32.
template<int TY>
__device__ __forceinline__ int unpack4(const unsigned char* row, int k) {
    [[maybe_unused]] const int b = k / 256, t = k % 256, s = t / 32, p = t % 32;
    if constexpr (TY == 8) {
        const auto* w = (const block_q8_0*) row + k / 32;
        // GGUF Q8_0 rows/blocks need only 2-byte alignment.
        const auto* q = (const unsigned short*) (w->qs + p);
        return int(unsigned(q[0]) | (unsigned(q[1]) << 16));
    } else if constexpr (TY == 14) {
        const auto* w = (const block_q6_K*) row + b;
        unsigned v = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t + j, h = i / 128, l = i % 32, seg = (i % 128) / 32;
            const int lo = (w->ql[h*64 + l + (seg%2)*32] >> (4*(seg/2))) & 15;
            const int hi = (w->qh[h*32 + l] >> (2*seg)) & 3;
            v |= unsigned(((lo | (hi << 4)) - 32) & 255) << (8*j);
        }
        return v;
    } else if constexpr (TY == 22) {
        const auto* w = (const block_iq2_s*) row + b;
        const int l = p / 8;
        const int ix = w->qs[4*s+l] | (((w->qh[s] >> (2*l)) & 3) << 8);
        const int grid = ((const int*) (iq2s_grid + ix))[(p%8)/4];
        const unsigned signs = w->qs[32+4*s+l] >> (p%8);
        const int mask = __vcmpne4(int((signs&3)<<7 | (signs&12)<<21), 0);
        return __vsub4(grid ^ mask, mask);
    } else if constexpr (TY == 21) {
        const auto* w = (const block_iq3_s*) row + b;
        const int l = p / 4;
        const int ix = w->qs[8*s+l] | (((w->qh[s] >> l) & 1) << 8);
        const int grid = iq3s_grid[ix];
        const unsigned signs = w->signs[4*s+p/8] >> (p%8);
        const int mask = __vcmpne4(int((signs&3)<<7 | (signs&12)<<21), 0);
        return __vsub4(grid ^ mask, mask);
    } else if constexpr (TY == 16) {
        // IQ2_XXS (GLM53FLASH-87, the Q2 file's gate/up): sub-block s = 4 u16, bytes 0..3 the grid indices of its four
        // 8-value groups, the u32 at 4..7 four 7-bit sign indices (+ parity bit = ksigns_iq2xs) and the 4-bit scale.
        const auto* w = (const block_iq2_xxs*) row + b;
        const int l = p / 8;
        const unsigned short* q2 = w->qs + 4*s;
        const unsigned aux32 = unsigned(q2[2]) | (unsigned(q2[3]) << 16);
        const int grid = ((const int*) (iq2xxs_grid + ((const unsigned char*) q2)[l]))[(p%8)/4];
        const unsigned k7 = (aux32 >> (7*l)) & 127;
        const unsigned signs = (k7 | ((__popc(k7) & 1) << 7)) >> (p%8);
        const int mask = __vcmpne4(int((signs&3)<<7 | (signs&12)<<21), 0);
        return __vsub4(grid ^ mask, mask);
    } else if constexpr (TY == 18) {
        // IQ3_XXS (GLM53FLASH-87, the Q2 file's down): qs[0..63] one grid byte per 4 values, then per sub-block a u32
        // of four 7-bit sign indices and the 4-bit scale (as IQ2_XXS).
        const auto* w = (const block_iq3_xxs*) row + b;
        const int l = p / 8;
        const int grid = iq3xxs_grid[w->qs[8*s + p/4]];
        const unsigned short* gas = (const unsigned short*) (w->qs + QK_K/4) + 2*s;
        const unsigned aux32 = unsigned(gas[0]) | (unsigned(gas[1]) << 16);
        const unsigned k7 = (aux32 >> (7*l)) & 127;
        const unsigned signs = (k7 | ((__popc(k7) & 1) << 7)) >> (p%8);
        const int mask = __vcmpne4(int((signs&3)<<7 | (signs&12)<<21), 0);
        return __vsub4(grid ^ mask, mask);
    } else { // IQ4_XS
        const auto* w = (const block_iq4_xs*) row + b;
        unsigned v = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = (w->qs[16*s + (p+j)%16] >> (4*((p+j)/16))) & 15;
            v |= unsigned(int(kvalues_iq4nl[q]) & 255) << (8*j);
        }
        return v;
    }
}

template<int TY>
__device__ __forceinline__ float block_scale(const unsigned char* row, int k) {
    if constexpr (TY == 8) return __half2float(((const block_q8_0*) row)[k/32].d);
    if constexpr (TY == 14) return __half2float(((const block_q6_K*) row)[k/256].d);
    if constexpr (TY == 22) return __half2float(((const block_iq2_s*) row)[k/256].d);
    if constexpr (TY == 21) return __half2float(((const block_iq3_s*) row)[k/256].d);
    if constexpr (TY == 23) return __half2float(((const block_iq4_xs*) row)[k/256].d);
    if constexpr (TY == 16) return __half2float(((const block_iq2_xxs*) row)[k/256].d);
    if constexpr (TY == 18) return __half2float(((const block_iq3_xxs*) row)[k/256].d);
    return 0;
}

template<int TY>
__device__ __forceinline__ int subscale(const unsigned char* row, int k, int half) {
    [[maybe_unused]] const int s = (k%256)/32;
    if constexpr (TY == 14) return ((const block_q6_K*) row)[k/256].scales[2*s+half];
    if constexpr (TY == 22) return (((const block_iq2_s*) row)[k/256].scales[s] >> (4*half)) & 15;
    if constexpr (TY == 21) return 1+2*((((const block_iq3_s*) row)[k/256].scales[s/2] >> (4*(s%2))) & 15);
    if constexpr (TY == 23) {
        const auto& w = ((const block_iq4_xs*) row)[k/256];
        return ((w.scales_l[s/2] >> (4*(s%2))) & 15) + (((w.scales_h >> (2*s)) & 3) << 4) - 32;
    }
    if constexpr (TY == 16) {   // MMVQ's ls = aux32 >> 27 | 1 (= 2 * scale + 1)
        const unsigned short* q2 = ((const block_iq2_xxs*) row)[k/256].qs + 4*s;
        return int(((unsigned(q2[2]) | (unsigned(q2[3]) << 16)) >> 27) | 1);
    }
    if constexpr (TY == 18) {   // MMVQ's ls = aux32 >> 28
        const unsigned short* gas = (const unsigned short*) (((const block_iq3_xxs*) row)[k/256].qs + QK_K/4) + 2*s;
        return int((unsigned(gas[0]) | (unsigned(gas[1]) << 16)) >> 28);
    }
    return 1;
}

__device__ __forceinline__ void mma16(int (&d)[4], int a0, int a1, int b) {
#if __CUDA_ARCH__ >= 1200
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a1), "r"(b));
#else
    asm volatile("trap;"); // This prefill path is built/used for sm_120 only.
#endif
}
__device__ __forceinline__ void mma32(int (&d)[4], const int (&a)[4], int b0, int b1) {
#if __CUDA_ARCH__ >= 1200
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    asm volatile("trap;");
#endif
}

template<int MR, int NT> struct SharedTile {
    // 16 bytes of padding per row prevents MMA fragment bank conflicts (MMQ).
    int a[MR][68], b[NT][68];
    float dw[MR][8], dx[NT][8];
    int sc[MR][16];
};

// One warp owns 16 weight rows by NC tokens. A is row major, B column major.
// The MMA accumulator lane owns rows lane/4 and lane/4+8, cols 2*(lane%4)+{0,1}.
// Grouped mode gathers B by ent_tok; down mode scatters C by ent_dst.
template<int TY, int MR, int NC, bool GROUPED, bool DOWN>
__device__ __forceinline__ void tile(const unsigned char* w, size_t rb, const block_q8_1* x,
                                   float* y, float* up, int ni, int no, int r0, int c0, int end,
                                   const int* tok, const int* dst, SharedTile<MR, 2*NC>& sm) {
    const int lane = threadIdx.x & 31, r = r0 + lane/4, kp = 4*(lane%4);
    const int warp = threadIdx.x/32, rm = 16*(warp%(MR/16)), cm = NC*(warp/(MR/16));
    const int row_base = r0-rm, col_base = c0-cm;
    float acc[NC/8][4] = {};
    for (int k0 = 0; k0 < ni; k0 += 256) {
        // A full GGUF block per row is decoded cooperatively, then reused by
        // both token warps. Unlike repeated GEMV, global reads are coalesced.
        for (int i = threadIdx.x; i < MR*64; i += blockDim.x) {
            const int rr = i/64, kk = 4*(i%64);
            sm.a[rr][i%64] = row_base+rr < no && k0+kk < ni ? unpack4<TY>(w+size_t(row_base+rr)*rb,k0+kk) : 0;
        }
        for (int i = threadIdx.x; i < MR*8; i += blockDim.x) {
            const int rr = i/8, kk = k0+32*(i%8);
            const auto* row = w+size_t(row_base+rr < no ? row_base+rr : 0)*rb;
            sm.dw[rr][i%8] = kk < ni ? block_scale<TY>(row,kk) : 0;
            sm.sc[rr][2*(i%8)] = kk < ni ? subscale<TY>(row,kk,0) : 0;
            sm.sc[rr][2*(i%8)+1] = kk < ni ? subscale<TY>(row,kk,1) : 0;
        }
        for (int i = threadIdx.x; i < 2*NC*64; i += blockDim.x) {
            const int cc = col_base+i/64, kk = k0/32+(i%64)/8;
            const int t = cc < end ? (GROUPED && !DOWN ? tok[cc] : cc) : 0;
            sm.b[i/64][i%64] = cc < end && kk < ni/32 ? ((const int*)x[size_t(t)*(ni/32)+kk].qs)[i%8] : 0;
        }
        for (int i = threadIdx.x; i < 2*NC*8; i += blockDim.x) {
            const int cc = col_base+i/8, kk = k0/32+i%8;
            const int t = cc < end ? (GROUPED && !DOWN ? tok[cc] : cc) : 0;
            sm.dx[i/8][i%8] = cc < end && kk < ni/32 ? __low2float(x[size_t(t)*(ni/32)+kk].ds) : 0;
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
        const int kr = 8*ks+kp/4, ar = rm+lane/4;
        int a[4] = {sm.a[ar][kr],sm.a[ar+8][kr],sm.a[ar][kr+4],sm.a[ar+8][kr+4]};
        float dw[2] = {sm.dw[ar][ks],sm.dw[ar+8][ks]};
        int sc[2][2] = {{sm.sc[ar][2*ks],sm.sc[ar][2*ks+1]},
                        {sm.sc[ar+8][2*ks],sm.sc[ar+8][2*ks+1]}};
#pragma unroll
        for (int j = 0; j < NC/8; ++j) {
            const int bc = cm+8*j+lane/4;
            const int b0 = sm.b[bc][kr], b1 = sm.b[bc][kr+4];
            const float dx = sm.dx[bc][ks];
            int d[4] = {};
            [[maybe_unused]] int e[4] = {};
            if constexpr (TY == 14 || TY == 22) {
                mma16(d, a[0], a[1], b0);
                mma16(e, a[2], a[3], b1);
            } else mma32(d, a, b0, b1);
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const int h = z/2;
                const float scale = dw[h] * __shfl_sync(0xffffffff, dx, (2*(lane%4)+(z%2))*4);
                int v;
                if constexpr (TY == 22) // Match MMVQ's integer truncations before applying d.
                    v = (d[z]*sc[h][0] + e[z]*sc[h][1] + (d[z]+e[z])/2)/4;
                else if constexpr (TY == 14) v = d[z]*sc[h][0] + e[z]*sc[h][1];
                else if constexpr (TY == 16) v = d[z]*sc[h][0]/8;                 // MMVQ: sumi * ls / 8
                else if constexpr (TY == 18) v = (sc[h][0]*d[z] + d[z]/2)/2;      // MMVQ: (ls * sumi + sumi / 2) / 2
                else v = d[z]*sc[h][0];
                acc[j][z] += scale * v;
            }
        }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < NC/8; ++j) {
#pragma unroll
        for (int z = 0; z < 4; ++z) {
            const int rr = r + 8*(z/2), cc = c0 + 8*j + 2*(lane%4) + z%2;
            if (rr < no && cc < end) {
                if constexpr (GROUPED && !DOWN) {
                    const int nf = no/2;
                    (rr < nf ? y : up)[size_t(cc)*nf + rr%nf] = acc[j][z];
                } else y[size_t(GROUPED ? dst[cc] : cc)*no + rr] = acc[j][z];
            }
        }
    }
}

template<int TY>
__global__ void dense(const unsigned char* w, size_t rb, const block_q8_1* x, float* y, int ni, int no, int nt) {
    __shared__ SharedTile<32,64> sm;
    const int warp = threadIdx.x/32;
    tile<TY, 32, 32, false, false>(w, rb, x, y, nullptr, ni, no, 32*blockIdx.x+16*(warp%2),
                              64*blockIdx.y+32*(warp/2), nt, nullptr, nullptr, sm);
}

template<int TY, bool DOWN>
__global__ void grouped(const unsigned long long* ptr, const int* start, const int* ng,
                        const int* tok, const int* dst, const block_q8_1* x, NativeExpertLayout l,
                        float* y, float* up) {
    __shared__ SharedTile<32,32> sm;
    const int g = blockIdx.y;
    if (g >= *ng) return;
    const int begin = start[g], end = start[g+1];
    if (end-begin < expert_threshold) return;
    const int warp = threadIdx.x/32;
    const auto* w = (const unsigned char*) ptr[g] + (DOWN ? l.down_off : 0);
    for (int c0 = begin; c0 < end; c0 += 32)
        tile<TY, 32, 16, true, DOWN>(w, DOWN ? l.d_row : l.gu_row, x, y, up,
                                int(DOWN ? l.n_ff : l.n_embd), int(DOWN ? l.n_embd : 2*l.n_ff),
                                32*blockIdx.x+16*(warp%2), c0+16*(warp/2), end, tok, dst, sm);
}
} // namespace strata::kernels::gemm_detail
