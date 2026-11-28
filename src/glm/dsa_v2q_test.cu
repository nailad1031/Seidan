// src/glm/dsa_v2q_test.cu - synthetic CUDA parity test & microbenchmark for quantized multi-head DSA partial
// attention (dsa_attn_partial_v2_q_kernel<H, Q>, H in {1, 2, 4}, Q in {kQ8, kQ4}) vs 1-head dsa_attn_partial_q_kernel.
//
// No model weights required.  Requires explicit `--run` flag (GPU permission guard).
// Usage: strata-glm-dsa-v2q-test --run [--bench] [--bench-only]
#include "strata/glm/dsa.hpp"
#include "strata/glm/kv_quant.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::glm;

#define CK(x)                                                                                                  \
    do {                                                                                                       \
        cudaError_t e_ = (x);                                                                                  \
        if (e_ != cudaSuccess) {                                                                               \
            std::fprintf(stderr, "CUDA %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(3);                                                                                      \
        }                                                                                                      \
    } while (0)

namespace {

constexpr int kAttnChunk = 128;
constexpr int kAttnChunks = (kSelCap + kAttnChunk - 1) / kAttnChunk;   // 17
constexpr int kPartial = 2 + kLatent;                                  // 514
constexpr float kScale = 1.0f / 16.0f;
constexpr uint32_t kSentinelRef = 0x7FC00001u;
constexpr uint32_t kSentinelV2 = 0x7FC00002u;

__global__ void fill_u32_kernel(uint32_t* p, size_t n, uint32_t val) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = val;
}

void poison_f32(float* p, size_t count, uint32_t sentinel, cudaStream_t st) {
    const unsigned blocks = (unsigned) ((count + 255u) / 256u);
    fill_u32_kernel<<<blocks, 256, 0, st>>>(reinterpret_cast<uint32_t*>(p), count, sentinel);
    CK(cudaGetLastError());
}

enum Dist {
    RealisticOutliers = 0,
    AllZero,
    SignedZeros,
    ExtremeScale,
    TinyFtz,
    Q4AsymExtreme,
    kStandardDists,
};

const char* dist_name(int d) {
    static const char* kNames[] = {
        "realistic_outliers", "all_zero", "signed_zeros", "extreme_scale", "tiny_ftz", "q4_asym_extreme"
    };
    return kNames[d];
}

struct CacheAlloc {
    DsaCache c{};
    void alloc(int64_t cap, int latent_quant, int64_t raw_cap = 0) {
        c = DsaCache{};
        c.cap = cap;
        c.raw_cap = raw_cap > 0 ? raw_cap : cap;
        c.latent_quant = latent_quant;
        const size_t lat_bytes = (size_t) cap * (size_t) kvq::row_bytes(latent_quant);
        CK(cudaMalloc(&c.latent, lat_bytes));
        CK(cudaMemset(c.latent, 0, lat_bytes));
        // Host-side precondition assertion: cudaMalloc is 256-byte aligned, satisfying Q8 (4B), Q4 (2B), FP16 (8B).
        const uintptr_t align = latent_quant == kvq::kQ8 ? 4u : latent_quant == kvq::kQ4 ? 2u : 8u;
        const bool aligned = (reinterpret_cast<uintptr_t>(c.latent) & (align - 1u)) == 0;
        assert(aligned);
        if (!aligned) {
            std::fprintf(stderr, "FATAL: c.latent %p is not %zu-byte aligned for mode %s\n",
                         (void*) c.latent, (size_t) align, kvq::name(latent_quant));
            std::exit(4);
        }
        const size_t raw_bytes = (size_t) c.raw_cap * kIdxDim * sizeof(uint16_t);
        const size_t pool_bytes = (size_t) (cap / kPool) * kIdxDim * sizeof(uint16_t);
        CK(cudaMalloc(&c.key, raw_bytes));
        CK(cudaMalloc(&c.gate, raw_bytes));
        CK(cudaMalloc(&c.pooled, pool_bytes));
        CK(cudaMemset(c.key, 0, raw_bytes));
        CK(cudaMemset(c.gate, 0, raw_bytes));
        CK(cudaMemset(c.pooled, 0, pool_bytes));
    }
    void free() {
        if (c.latent) cudaFree(c.latent);
        if (c.key) cudaFree(c.key);
        if (c.gate) cudaFree(c.gate);
        if (c.pooled) cudaFree(c.pooled);
        c = DsaCache{};
    }
    ~CacheAlloc() { free(); }
};

void fill_latents(std::vector<float>& lat, int rows, int dist, std::mt19937& rng) {
    lat.assign((size_t) rows * kLatent, 0.0f);
    std::normal_distribution<float> n01(0.0f, 1.0f);
    std::lognormal_distribution<float> gain(0.0f, 0.5f);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::uniform_int_distribution<int> small(0, 7);

    std::vector<float> ch_gain(kLatent, 1.0f);
    if (dist == RealisticOutliers) {
        for (int j = 0; j < kLatent; ++j) ch_gain[j] = 0.08f * gain(rng);
        for (int j = 0; j < kLatent; j += 61) ch_gain[j] *= 12.0f;
    }

    for (int r = 0; r < rows; ++r) {
        float* row = lat.data() + (size_t) r * kLatent;
        switch (dist) {
        case RealisticOutliers:
            for (int j = 0; j < kLatent; ++j) {
                float v = ch_gain[j] * n01(rng);
                if (u(rng) < 0.002f) v *= 20.0f;
                row[j] = v;
            }
            break;
        case AllZero:
            break;
        case SignedZeros:
            for (int j = 0; j < kLatent; ++j) {
                const int s = small(rng);
                row[j] = s < 5 ? ((s & 1) ? -0.0f : 0.0f) : 0.25f * n01(rng);
            }
            break;
        case ExtremeScale:
            for (int j = 0; j < kLatent; ++j) {
                const float sgn = (small(rng) & 1) ? 1.0f : -1.0f;
                row[j] = sgn * (250.0f + 100.0f * u(rng));
            }
            break;
        case TinyFtz:
            for (int j = 0; j < kLatent; ++j) {
                const int s = small(rng);
                row[j] = s < 2 ? ((s & 1) ? -0.0f : 0.0f)
                               : ((s & 1) ? 1.0f : -1.0f) * std::ldexp(1.0f + u(rng) * 0.5f, -15 - s);
            }
            break;
        case Q4AsymExtreme:
            for (int g = 0; g < kvq::kGroups; ++g) {
                const float base = 1.5f + 0.5f * float(g & 3);
                row[g * kvq::kGroup + 0] = -base * 8.0f;          // -8 exact extreme
                row[g * kvq::kGroup + 1] = base * 7.99f;          // clamps to +7
                for (int k = 2; k < kvq::kGroup; ++k) {
                    const int step = (k % 16) - 8;
                    row[g * kvq::kGroup + k] = base * float(step);
                }
            }
            break;
        default:
            break;
        }
    }
}

void fill_q(std::vector<float>& q, int T, int dist, std::mt19937& rng) {
    q.assign((size_t) T * kMlaHeads * kLatent, 0.0f);
    std::normal_distribution<float> n01(0.0f, 1.0f);
    std::uniform_int_distribution<int> small(0, 7);
    for (size_t i = 0; i < q.size(); ++i) {
        switch (dist) {
        case AllZero:
            q[i] = 0.0f;
            break;
        case SignedZeros: {
            const int s = small(rng);
            q[i] = s < 5 ? ((s & 1) ? -0.0f : 0.0f) : 0.5f * std::fabs(n01(rng));
            break;
        }
        case ExtremeScale:
            q[i] = 3.0f * n01(rng);
            break;
        case TinyFtz: {
            const int s = small(rng);
            q[i] = ((s & 1) ? 1.0f : -1.0f) * std::ldexp(1.0f + std::fabs(n01(rng)) * 0.2f, -18 - s);
            break;
        }
        default:
            q[i] = 1.0001f * n01(rng);
            break;
        }
    }
}

/// Populate `rows` starting at `pos0` using the real device quantizer (dsa_append).
void populate_rows(DsaCache c, int64_t pos0, const std::vector<float>& h_lat, int rows,
                   float* d_key, float* d_gate, float* d_lat, float* d_ape, int max_chunk, cudaStream_t st) {
    for (int off = 0; off < rows; off += max_chunk) {
        const int n = std::min(max_chunk, rows - off);
        CK(cudaMemcpyAsync(d_lat, h_lat.data() + (size_t) off * kLatent, (size_t) n * kLatent * sizeof(float),
                           cudaMemcpyHostToDevice, st));
        dsa_append(c, d_key, d_gate, d_lat, d_ape, pos0 + off, n, st);
    }
    CK(cudaStreamSynchronize(st));
}

/// Inject -0.0f F16 scales into selected quantized rows so SignedZeros exercises -0.0f dequant outputs too.
void inject_signed_zero_scales(DsaCache c, int rows, cudaStream_t st) {
    if (c.latent_quant != kvq::kQ8 && c.latent_quant != kvq::kQ4) return;
    const size_t rb = (size_t) kvq::row_bytes(c.latent_quant);
    const size_t so = (size_t) kvq::scale_offset(c.latent_quant);
    std::vector<uint8_t> raw((size_t) rows * rb);
    CK(cudaMemcpy(raw.data(), c.latent, raw.size(), cudaMemcpyDeviceToHost));
    for (int r = 0; r < rows; r += 3) {
        uint8_t* row = raw.data() + (size_t) r * rb;
        std::memset(row, 0, so);
        for (int g = 0; g < kvq::kGroups; ++g) {
            const uint16_t neg_zero = 0x8000u;
            std::memcpy(row + so + 2 * g, &neg_zero, 2);
        }
    }
    CK(cudaMemcpyAsync(c.latent, raw.data(), raw.size(), cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
}

struct ParityContext {
    float* d_q = nullptr;
    float* d_o_ref = nullptr;
    float* d_o_v2 = nullptr;
    float* d_work_ref = nullptr;
    float* d_work_v2 = nullptr;
    int32_t* d_sel = nullptr;
    int32_t* d_nsel = nullptr;
    int max_t = 0;
    long checks = 0;
    int fails = 0;

    void init(int Tmax) {
        max_t = Tmax;
        const size_t o_elems = (size_t) Tmax * kMlaHeads * kLatent;
        const size_t w_elems = (size_t) dsa_attention_work_floats(Tmax);
        CK(cudaMalloc(&d_q, o_elems * sizeof(float)));
        CK(cudaMalloc(&d_o_ref, o_elems * sizeof(float)));
        CK(cudaMalloc(&d_o_v2, o_elems * sizeof(float)));
        CK(cudaMalloc(&d_work_ref, w_elems * sizeof(float)));
        CK(cudaMalloc(&d_work_v2, w_elems * sizeof(float)));
        CK(cudaMalloc(&d_sel, (size_t) Tmax * kSelCap * sizeof(int32_t)));
        CK(cudaMalloc(&d_nsel, (size_t) Tmax * sizeof(int32_t)));
    }
    ~ParityContext() {
        if (d_q) cudaFree(d_q);
        if (d_o_ref) cudaFree(d_o_ref);
        if (d_o_v2) cudaFree(d_o_v2);
        if (d_work_ref) cudaFree(d_work_ref);
        if (d_work_v2) cudaFree(d_work_v2);
        if (d_sel) cudaFree(d_sel);
        if (d_nsel) cudaFree(d_nsel);
    }

    bool verify(int mode, int H, int T, const std::vector<int32_t>& h_nsel, const std::string& tag) {
        ++checks;
        const size_t o_elems = (size_t) T * kMlaHeads * kLatent;
        const size_t w_elems = (size_t) dsa_attention_work_floats(T);
        std::vector<uint32_t> o_ref(o_elems), o_v2(o_elems);
        std::vector<uint32_t> w_ref(w_elems), w_v2(w_elems);
        CK(cudaMemcpy(o_ref.data(), d_o_ref, o_elems * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o_v2.data(), d_o_v2, o_elems * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(w_ref.data(), d_work_ref, w_elems * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(w_v2.data(), d_work_v2, w_elems * 4, cudaMemcpyDeviceToHost));

        // 1. o_lat: every element overwritten (no sentinel left) and bitwise identical
        for (size_t i = 0; i < o_elems; ++i) {
            if (o_ref[i] == kSentinelRef || o_v2[i] == kSentinelV2) {
                if (fails++ < 20)
                    std::fprintf(stderr, "FAIL %s: o_lat sentinel remained at idx %zu (ref=0x%08X v2=0x%08X)\n",
                                 tag.c_str(), i, o_ref[i], o_v2[i]);
                return false;
            }
        }
        if (std::memcmp(o_ref.data(), o_v2.data(), o_elems * 4) != 0) {
            if (fails++ < 20) {
                size_t i = 0;
                while (i < o_elems && o_ref[i] == o_v2[i]) ++i;
                std::fprintf(stderr, "FAIL %s: o_lat mismatch at idx %zu (ref=0x%08X v2=0x%08X)\n",
                             tag.c_str(), i, o_ref[i], o_v2[i]);
            }
            return false;
        }

        // 2. work: check all chunks' part[0..1], non-empty chunks' part[2..513], and empty chunks' sentinel preservation
        for (int t = 0; t < T; ++t) {
            const int ns = h_nsel[(size_t) t];
            for (int h = 0; h < kMlaHeads; ++h) {
                for (int ch = 0; ch < kAttnChunks; ++ch) {
                    const size_t off = (((size_t) t * kMlaHeads + h) * kAttnChunks + ch) * kPartial;
                    const bool empty = ch * kAttnChunk >= ns;
                    if (w_ref[off] == kSentinelRef || w_ref[off + 1] == kSentinelRef ||
                        w_v2[off] == kSentinelV2 || w_v2[off + 1] == kSentinelV2) {
                        if (fails++ < 20)
                            std::fprintf(stderr, "FAIL %s: work header sentinel at t=%d h=%d ch=%d\n",
                                         tag.c_str(), t, h, ch);
                        return false;
                    }
                    if (std::memcmp(w_ref.data() + off, w_v2.data() + off, 2 * sizeof(uint32_t)) != 0) {
                        if (fails++ < 20)
                            std::fprintf(stderr, "FAIL %s: work header mismatch at t=%d h=%d ch=%d "
                                                 "(ref=[0x%08X,0x%08X] v2=[0x%08X,0x%08X])\n",
                                         tag.c_str(), t, h, ch, w_ref[off], w_ref[off + 1], w_v2[off], w_v2[off + 1]);
                        return false;
                    }
                    if (!empty) {
                        for (int k = 0; k < kLatent; ++k) {
                            if (w_ref[off + 2 + k] == kSentinelRef || w_v2[off + 2 + k] == kSentinelV2) {
                                if (fails++ < 20)
                                    std::fprintf(stderr, "FAIL %s: non-empty work sentinel at t=%d h=%d ch=%d k=%d\n",
                                                 tag.c_str(), t, h, ch, k);
                                return false;
                            }
                        }
                        if (std::memcmp(w_ref.data() + off + 2, w_v2.data() + off + 2, kLatent * sizeof(uint32_t)) != 0) {
                            if (fails++ < 20) {
                                int k = 0;
                                while (k < kLatent && w_ref[off + 2 + k] == w_v2[off + 2 + k]) ++k;
                                std::fprintf(stderr, "FAIL %s: non-empty work mismatch at t=%d h=%d ch=%d k=%d "
                                                     "(ref=0x%08X v2=0x%08X)\n",
                                             tag.c_str(), t, h, ch, k, w_ref[off + 2 + k], w_v2[off + 2 + k]);
                            }
                            return false;
                        }
                    } else if (mode == kvq::kFp16 && !dsa_attention_v2_heads_ok(H)) {
                        // FP16 fallback (e.g. H=3) dispatches to legacy dsa_attn_partial_kernel which zeroes part[2..513].
                        if (std::memcmp(w_ref.data() + off + 2, w_v2.data() + off + 2, kLatent * sizeof(uint32_t)) != 0) {
                            if (fails++ < 20)
                                std::fprintf(stderr, "FAIL %s: empty chunk fp16 fallback mismatch at t=%d h=%d ch=%d\n",
                                             tag.c_str(), t, h, ch);
                            return false;
                        }
                    } else {
                        for (int k = 0; k < kLatent; ++k) {
                            if (w_v2[off + 2 + k] != kSentinelV2) {
                                if (fails++ < 20)
                                    std::fprintf(stderr, "FAIL %s: empty chunk v2 overwrote part[%d] at t=%d h=%d ch=%d "
                                                         "(got 0x%08X, want sentinel 0x%08X)\n",
                                                 tag.c_str(), 2 + k, t, h, ch, w_v2[off + 2 + k], kSentinelV2);
                                return false;
                            }
                            if (mode != kvq::kFp16 && w_ref[off + 2 + k] != kSentinelRef) {
                                if (fails++ < 20)
                                    std::fprintf(stderr, "FAIL %s: empty chunk ref overwrote part[%d] at t=%d h=%d ch=%d "
                                                         "(got 0x%08X, want sentinel 0x%08X)\n",
                                                 tag.c_str(), 2 + k, t, h, ch, w_ref[off + 2 + k], kSentinelRef);
                                return false;
                            }
                        }
                    }
                }
            }
        }
        return true;
    }

    void run_direct_case(DsaCache c, int H, int T, const std::vector<float>& h_q, const std::vector<int32_t>& h_sel,
                         const std::vector<int32_t>& h_nsel, cudaStream_t st, const std::string& tag) {
        const size_t o_elems = (size_t) T * kMlaHeads * kLatent;
        const size_t w_elems = (size_t) dsa_attention_work_floats(T);
        poison_f32(d_o_ref, o_elems, kSentinelRef, st);
        poison_f32(d_o_v2, o_elems, kSentinelV2, st);
        poison_f32(d_work_ref, w_elems, kSentinelRef, st);
        poison_f32(d_work_v2, w_elems, kSentinelV2, st);
        CK(cudaMemcpyAsync(d_q, h_q.data(), o_elems * sizeof(float), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_sel, h_sel.data(), (size_t) T * kSelCap * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_nsel, h_nsel.data(), (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        dsa_attention(c, d_q, d_sel, d_nsel, d_o_ref, T, kScale, d_work_ref, st);
        dsa_attention_v2(c, d_q, d_sel, d_nsel, d_o_v2, T, kScale, d_work_v2, H, st);
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(st));
        verify(c.latent_quant, H, T, h_nsel, tag);
    }
};

void build_sel(std::vector<int32_t>& h_sel, std::vector<int32_t>& h_nsel, int T, const std::vector<int>& nsel_per_t,
               const std::vector<int32_t>& pool_cells, std::mt19937& rng) {
    h_sel.assign((size_t) T * kSelCap, -1);
    h_nsel.resize((size_t) T);
    for (int t = 0; t < T; ++t) {
        const int ns = nsel_per_t[(size_t) t];
        h_nsel[(size_t) t] = ns;
        std::vector<int32_t> perm = pool_cells;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int i = 0; i < ns; ++i) h_sel[(size_t) t * kSelCap + i] = perm[(size_t) i % perm.size()];
    }
}

void run_parity(cudaStream_t st) {
    constexpr int kMaxT = 32;
    constexpr int kStdCap = 2060;   // multiple of 4, >= kSelCap (2051)
    constexpr int kAppendChunk = 64;

    ParityContext ctx;
    ctx.init(kMaxT);

    float *d_key = nullptr, *d_gate = nullptr, *d_lat = nullptr, *d_ape = nullptr;
    CK(cudaMalloc(&d_key, (size_t) kAppendChunk * kIdxDim * sizeof(float)));
    CK(cudaMalloc(&d_gate, (size_t) kAppendChunk * kIdxDim * sizeof(float)));
    CK(cudaMalloc(&d_lat, (size_t) kAppendChunk * kLatent * sizeof(float)));
    CK(cudaMalloc(&d_ape, (size_t) kPool * kIdxDim * sizeof(float)));
    CK(cudaMemset(d_key, 0, (size_t) kAppendChunk * kIdxDim * sizeof(float)));
    CK(cudaMemset(d_gate, 0, (size_t) kAppendChunk * kIdxDim * sizeof(float)));
    CK(cudaMemset(d_ape, 0, (size_t) kPool * kIdxDim * sizeof(float)));

    std::vector<int32_t> std_cells(kStdCap);
    for (int i = 0; i < kStdCap; ++i) std_cells[(size_t) i] = i;

    const int nsel_bounds[] = {1, 3, 4, 127, 128, 129, 255, 256, 257, 1024, 2048, 2051};
    const int batch_sizes[] = {1, 2, 3, 4, 16, 32};
    const int modes[] = {kvq::kQ8, kvq::kQ4, kvq::kFp16};

    std::mt19937 rng(20261128u);

    // 1. Standard distributions x modes x H in {1, 2, 4} (+ H=3 fallback) x T x n_sel boundaries
    for (int mode : modes) {
        CacheAlloc cache;
        cache.alloc(kStdCap, mode);
        for (int dist = 0; dist < kStandardDists; ++dist) {
            std::vector<float> h_lat;
            fill_latents(h_lat, kStdCap, dist, rng);
            populate_rows(cache.c, 0, h_lat, kStdCap, d_key, d_gate, d_lat, d_ape, kAppendChunk, st);
            if (dist == SignedZeros) inject_signed_zero_scales(cache.c, kStdCap, st);

            // Full boundary sweep on RealisticOutliers, representative subset on the other distributions
            if (dist == RealisticOutliers) {
                for (int T : batch_sizes) {
                    std::vector<float> h_q;
                    fill_q(h_q, T, dist, rng);
                    for (int ns : nsel_bounds) {
                        std::vector<int> ns_vec((size_t) T, ns);
                        std::vector<int32_t> h_sel, h_nsel;
                        build_sel(h_sel, h_nsel, T, ns_vec, std_cells, rng);
                        for (int H : {1, 2, 4}) {
                            const std::string tag = std::string(kvq::name(mode)) + "/" + dist_name(dist) +
                                                    "/H=" + std::to_string(H) + "/T=" + std::to_string(T) +
                                                    "/ns=" + std::to_string(ns);
                            ctx.run_direct_case(cache.c, H, T, h_q, h_sel, h_nsel, st, tag);
                        }
                    }
                    // Mixed n_sel across tokens in one batch (empty + partial + full chunks)
                    if (T >= 4) {
                        const int mixed_pat[] = {1, 128, 129, 2051};
                        std::vector<int> ns_vec((size_t) T);
                        for (int t = 0; t < T; ++t) ns_vec[(size_t) t] = mixed_pat[t % 4];
                        std::vector<int32_t> h_sel, h_nsel;
                        build_sel(h_sel, h_nsel, T, ns_vec, std_cells, rng);
                        for (int H : {1, 2, 4}) {
                            const std::string tag = std::string(kvq::name(mode)) + "/" + dist_name(dist) +
                                                    "/H=" + std::to_string(H) + "/T=" + std::to_string(T) + "/ns=mixed";
                            ctx.run_direct_case(cache.c, H, T, h_q, h_sel, h_nsel, st, tag);
                        }
                    }
                }
                // Invalid heads_per_block fallback check (H=3 -> 1-head dsa_attention_quant / dsa_attention)
                {
                    std::vector<float> h_q;
                    fill_q(h_q, 3, dist, rng);
                    std::vector<int32_t> h_sel, h_nsel;
                    build_sel(h_sel, h_nsel, 3, {127, 256, 2051}, std_cells, rng);
                    ctx.run_direct_case(cache.c, 3, 3, h_q, h_sel, h_nsel, st,
                                        std::string(kvq::name(mode)) + "/fallback_H=3");
                }
            } else {
                for (int T : {1, 3, 4, 32}) {
                    std::vector<float> h_q;
                    fill_q(h_q, T, dist, rng);
                    const int mixed_pat[] = {1, 128, 129, 2051};
                    std::vector<int> ns_vec((size_t) T);
                    for (int t = 0; t < T; ++t) ns_vec[(size_t) t] = (T == 1) ? 2051 : mixed_pat[t % 4];
                    std::vector<int32_t> h_sel, h_nsel;
                    build_sel(h_sel, h_nsel, T, ns_vec, std_cells, rng);
                    for (int H : {1, 2, 4}) {
                        const std::string tag = std::string(kvq::name(mode)) + "/" + dist_name(dist) +
                                                "/H=" + std::to_string(H) + "/T=" + std::to_string(T);
                        ctx.run_direct_case(cache.c, H, T, h_q, h_sel, h_nsel, st, tag);
                    }
                }
            }
        }

        // 2. CUDA Graph capture & multi-replay parity (Q8 and Q4)
        if (mode != kvq::kFp16) {
            std::vector<float> h_lat;
            fill_latents(h_lat, kStdCap, RealisticOutliers, rng);
            populate_rows(cache.c, 0, h_lat, kStdCap, d_key, d_gate, d_lat, d_ape, kAppendChunk, st);

            for (int T : {1, 3, 32}) {
                const size_t o_elems = (size_t) T * kMlaHeads * kLatent;
                const size_t w_elems = (size_t) dsa_attention_work_floats(T);
                for (int H : {1, 2, 4}) {
                    cudaGraph_t graph = nullptr;
                    cudaGraphExec_t exec = nullptr;
                    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                    dsa_attention_v2(cache.c, ctx.d_q, ctx.d_sel, ctx.d_nsel, ctx.d_o_v2, T, kScale, ctx.d_work_v2, H, st);
                    CK(cudaStreamEndCapture(st, &graph));
                    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

                    const int replay_ns[] = {1, 128, 129, 2051};
                    for (int rep = 0; rep < 4; ++rep) {
                        std::vector<float> h_q;
                        fill_q(h_q, T, RealisticOutliers, rng);
                        std::vector<int> ns_vec((size_t) T);
                        for (int t = 0; t < T; ++t) ns_vec[(size_t) t] = replay_ns[(rep + t) % 4];
                        std::vector<int32_t> h_sel, h_nsel;
                        build_sel(h_sel, h_nsel, T, ns_vec, std_cells, rng);

                        poison_f32(ctx.d_o_ref, o_elems, kSentinelRef, st);
                        poison_f32(ctx.d_o_v2, o_elems, kSentinelV2, st);
                        poison_f32(ctx.d_work_ref, w_elems, kSentinelRef, st);
                        poison_f32(ctx.d_work_v2, w_elems, kSentinelV2, st);
                        CK(cudaMemcpyAsync(ctx.d_q, h_q.data(), o_elems * sizeof(float), cudaMemcpyHostToDevice, st));
                        CK(cudaMemcpyAsync(ctx.d_sel, h_sel.data(), (size_t) T * kSelCap * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, st));
                        CK(cudaMemcpyAsync(ctx.d_nsel, h_nsel.data(), (size_t) T * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, st));
                        dsa_attention(cache.c, ctx.d_q, ctx.d_sel, ctx.d_nsel, ctx.d_o_ref, T, kScale, ctx.d_work_ref, st);
                        CK(cudaGraphLaunch(exec, st));
                        CK(cudaStreamSynchronize(st));
                        const std::string tag = std::string(kvq::name(mode)) + "/graph/H=" + std::to_string(H) +
                                                "/T=" + std::to_string(T) + "/rep=" + std::to_string(rep);
                        ctx.verify(mode, H, T, h_nsel, tag);
                    }
                    CK(cudaGraphExecDestroy(exec));
                    CK(cudaGraphDestroy(graph));
                }
            }

            // 3. Negative control: flip 1 byte in a selected quantized cell and confirm memcmp detects it
            {
                const int T = 1;
                const size_t o_elems = (size_t) T * kMlaHeads * kLatent;
                std::vector<float> h_q;
                fill_q(h_q, T, RealisticOutliers, rng);
                std::vector<int32_t> h_sel, h_nsel;
                build_sel(h_sel, h_nsel, T, {128}, std_cells, rng);
                ctx.run_direct_case(cache.c, 4, T, h_q, h_sel, h_nsel, st,
                                    std::string(kvq::name(mode)) + "/neg_ctrl_baseline");
                std::vector<uint32_t> o_ref(o_elems), o_mut(o_elems);
                CK(cudaMemcpy(o_ref.data(), ctx.d_o_ref, o_elems * 4, cudaMemcpyDeviceToHost));

                const int32_t target_cell = h_sel[0];
                uint8_t* cell_byte = reinterpret_cast<uint8_t*>(cache.c.latent) +
                                     (int64_t) target_cell * kvq::row_bytes(mode);
                uint8_t b = 0;
                CK(cudaMemcpy(&b, cell_byte, 1, cudaMemcpyDeviceToHost));
                const uint8_t flipped = uint8_t(b ^ 0x55u);
                CK(cudaMemcpy(cell_byte, &flipped, 1, cudaMemcpyHostToDevice));
                dsa_attention_v2(cache.c, ctx.d_q, ctx.d_sel, ctx.d_nsel, ctx.d_o_v2, T, kScale, ctx.d_work_v2, 4, st);
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(o_mut.data(), ctx.d_o_v2, o_elems * 4, cudaMemcpyDeviceToHost));
                ++ctx.checks;
                if (std::memcmp(o_ref.data(), o_mut.data(), o_elems * 4) == 0) {
                    ++ctx.fails;
                    std::fprintf(stderr, "FAIL %s/neg_ctrl: 1-byte mutation was not detected\n", kvq::name(mode));
                }
            }
        }
    }

    // 4. HighIndex256K: cap = 262144 with sel spanning 0, 131071, 131072, 262140..262143
    for (int mode : {kvq::kQ8, kvq::kQ4}) {
        constexpr int64_t kCap256 = 262144;
        CacheAlloc cache;
        cache.alloc(kCap256, mode, /*raw_cap=*/kAppendChunk);
        const int64_t seg_starts[] = {0, 65536, 130816, 261616};
        const int seg_lens[] = {512, 512, 512, 528};
        std::vector<int32_t> cells_256;
        cells_256.reserve(2064);
        for (int s = 0; s < 4; ++s) {
            std::vector<float> h_lat;
            fill_latents(h_lat, seg_lens[s], RealisticOutliers, rng);
            populate_rows(cache.c, seg_starts[s], h_lat, seg_lens[s], d_key, d_gate, d_lat, d_ape, kAppendChunk, st);
            for (int k = 0; k < seg_lens[s]; ++k) cells_256.push_back((int32_t) (seg_starts[s] + k));
        }
        // Guarantee the key boundary cells appear first in every selection
        const int32_t must_cells[] = {0, 131071, 131072, 262140, 262141, 262142, 262143};
        for (int T : {1, 4, 32}) {
            std::vector<float> h_q;
            fill_q(h_q, T, RealisticOutliers, rng);
            std::vector<int32_t> h_sel((size_t) T * kSelCap, -1);
            std::vector<int32_t> h_nsel((size_t) T, kSelCap);
            for (int t = 0; t < T; ++t) {
                int idx = 0;
                for (int32_t mc : must_cells) h_sel[(size_t) t * kSelCap + idx++] = mc;
                for (int32_t c_id : cells_256) {
                    if (idx >= kSelCap) break;
                    bool dup = false;
                    for (int32_t mc : must_cells) dup = dup || (c_id == mc);
                    if (!dup) h_sel[(size_t) t * kSelCap + idx++] = c_id;
                }
            }
            for (int H : {1, 2, 4}) {
                const std::string tag = std::string(kvq::name(mode)) + "/high_index_256k/H=" + std::to_string(H) +
                                        "/T=" + std::to_string(T);
                ctx.run_direct_case(cache.c, H, T, h_q, h_sel, h_nsel, st, tag);
            }
        }
    }

    cudaFree(d_key);
    cudaFree(d_gate);
    cudaFree(d_lat);
    cudaFree(d_ape);

    if (ctx.fails > 0) {
        std::fprintf(stderr, "strata-glm-dsa-v2q-test: %d FAILED out of %ld checks\n", ctx.fails, ctx.checks);
        std::exit(1);
    }
    std::printf("strata-glm-dsa-v2q-test: %ld parity checks PASS (0 bit diffs)\n", ctx.checks);
}

double bench_one(DsaCache c, bool use_v2, int H, int T, const float* d_q, const int32_t* d_sel,
                 const int32_t* d_nsel, float* d_o, float* d_work, cudaStream_t st) {
    constexpr int kCallsPerGraph = 20;
    constexpr int kReplays = 200;
    constexpr int kTrials = 5;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int k = 0; k < kCallsPerGraph; ++k) {
        if (use_v2) dsa_attention_v2(c, d_q, d_sel, d_nsel, d_o, T, kScale, d_work, H, st);
        else dsa_attention(c, d_q, d_sel, d_nsel, d_o, T, kScale, d_work, st);
    }
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int w = 0; w < 20; ++w) CK(cudaGraphLaunch(exec, st));
    CK(cudaStreamSynchronize(st));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    double samples[kTrials];
    for (int tr = 0; tr < kTrials; ++tr) {
        CK(cudaEventRecord(ev0, st));
        for (int r = 0; r < kReplays; ++r) CK(cudaGraphLaunch(exec, st));
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        samples[tr] = (double(ms) * 1000.0) / double(kReplays * kCallsPerGraph);
    }
    std::sort(samples, samples + kTrials);
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    return samples[kTrials / 2];
}

void run_bench(cudaStream_t st) {
    constexpr int kMaxT = 32;
    constexpr int kCap = 2060;
    constexpr int kAppendChunk = 64;

    float *d_q = nullptr, *d_o = nullptr, *d_work = nullptr;
    float *d_key = nullptr, *d_gate = nullptr, *d_lat = nullptr, *d_ape = nullptr;
    int32_t *d_sel = nullptr, *d_nsel = nullptr;
    CK(cudaMalloc(&d_q, (size_t) kMaxT * kMlaHeads * kLatent * sizeof(float)));
    CK(cudaMalloc(&d_o, (size_t) kMaxT * kMlaHeads * kLatent * sizeof(float)));
    CK(cudaMalloc(&d_work, (size_t) dsa_attention_work_floats(kMaxT) * sizeof(float)));
    CK(cudaMalloc(&d_sel, (size_t) kMaxT * kSelCap * sizeof(int32_t)));
    CK(cudaMalloc(&d_nsel, (size_t) kMaxT * sizeof(int32_t)));
    CK(cudaMalloc(&d_key, (size_t) kAppendChunk * kIdxDim * sizeof(float)));
    CK(cudaMalloc(&d_gate, (size_t) kAppendChunk * kIdxDim * sizeof(float)));
    CK(cudaMalloc(&d_lat, (size_t) kAppendChunk * kLatent * sizeof(float)));
    CK(cudaMalloc(&d_ape, (size_t) kPool * kIdxDim * sizeof(float)));
    CK(cudaMemset(d_key, 0, (size_t) kAppendChunk * kIdxDim * sizeof(float)));
    CK(cudaMemset(d_gate, 0, (size_t) kAppendChunk * kIdxDim * sizeof(float)));
    CK(cudaMemset(d_ape, 0, (size_t) kPool * kIdxDim * sizeof(float)));

    std::mt19937 rng(42u);
    std::vector<float> h_lat, h_q;
    fill_latents(h_lat, kCap, RealisticOutliers, rng);
    fill_q(h_q, kMaxT, RealisticOutliers, rng);
    CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<int32_t> std_cells(kCap), h_sel, h_nsel;
    for (int i = 0; i < kCap; ++i) std_cells[(size_t) i] = i;
    build_sel(h_sel, h_nsel, kMaxT, std::vector<int>(kMaxT, kSelCap), std_cells, rng);
    CK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_nsel, h_nsel.data(), h_nsel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    CacheAlloc c_fp16, c_q8, c_q4;
    c_fp16.alloc(kCap, kvq::kFp16);
    c_q8.alloc(kCap, kvq::kQ8);
    c_q4.alloc(kCap, kvq::kQ4);
    populate_rows(c_fp16.c, 0, h_lat, kCap, d_key, d_gate, d_lat, d_ape, kAppendChunk, st);
    populate_rows(c_q8.c, 0, h_lat, kCap, d_key, d_gate, d_lat, d_ape, kAppendChunk, st);
    populate_rows(c_q4.c, 0, h_lat, kCap, d_key, d_gate, d_lat, d_ape, kAppendChunk, st);

    std::printf("\nbench (n_sel=%d, 20 calls/graph x 200 replays, median of 5 trials, us/call):\n", kSelCap);
    std::printf("%-4s | %-11s %-11s %-11s %-7s | %-11s %-11s %-11s %-7s | %-11s %-11s\n",
                "T", "q8_old(H1)", "q8_v2(H2)", "q8_v2(H4)", "q8_x",
                "q4_old(H1)", "q4_v2(H2)", "q4_v2(H4)", "q4_x", "fp16_v2(H2)", "fp16_v2(H4)");
    for (int T : {1, 2, 3, 32}) {
        const double q8_old = bench_one(c_q8.c, false, 1, T, d_q, d_sel, d_nsel, d_o, d_work, st);
        const double q8_h2 = bench_one(c_q8.c, true, 2, T, d_q, d_sel, d_nsel, d_o, d_work, st);
        const double q8_h4 = bench_one(c_q8.c, true, 4, T, d_q, d_sel, d_nsel, d_o, d_work, st);
        const double q4_old = bench_one(c_q4.c, false, 1, T, d_q, d_sel, d_nsel, d_o, d_work, st);
        const double q4_h2 = bench_one(c_q4.c, true, 2, T, d_q, d_sel, d_nsel, d_o, d_work, st);
        const double q4_h4 = bench_one(c_q4.c, true, 4, T, d_q, d_sel, d_nsel, d_o, d_work, st);
        const double fp_h2 = bench_one(c_fp16.c, true, 2, T, d_q, d_sel, d_nsel, d_o, d_work, st);
        const double fp_h4 = bench_one(c_fp16.c, true, 4, T, d_q, d_sel, d_nsel, d_o, d_work, st);
        std::printf("%-4d | %11.2f %11.2f %11.2f %6.2fx | %11.2f %11.2f %11.2f %6.2fx | %11.2f %11.2f\n",
                    T, q8_old, q8_h2, q8_h4, q8_old / q8_h4,
                    q4_old, q4_h2, q4_h4, q4_old / q4_h4, fp_h2, fp_h4);
    }

    cudaFree(d_q);
    cudaFree(d_o);
    cudaFree(d_work);
    cudaFree(d_sel);
    cudaFree(d_nsel);
    cudaFree(d_key);
    cudaFree(d_gate);
    cudaFree(d_lat);
    cudaFree(d_ape);
}

}  // namespace

int main(int argc, char** argv) {
    bool run = false, do_bench = false, bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--run") == 0) run = true;
        else if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (std::strcmp(argv[i], "--bench-only") == 0) { do_bench = true; bench_only = true; }
        else {
            std::fprintf(stderr, "usage: %s --run [--bench | --bench-only]\n", argv[0]);
            return 2;
        }
    }
    if (!run) {
        std::fprintf(stderr, "GPU permission required: %s --run [--bench | --bench-only]\n", argv[0]);
        return 2;
    }

    if (dsa_attention_work_floats(1) != (int64_t) kMlaHeads * kAttnChunks * kPartial) {
        std::fprintf(stderr, "work buffer geometry mismatch\n");
        return 1;
    }

    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("strata-glm-dsa-v2q-test: device=%s sm_%d%d\n", prop.name, prop.major, prop.minor);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    if (!bench_only) run_parity(st);
    if (do_bench) run_bench(st);
    CK(cudaStreamDestroy(st));
    return 0;
}
