// src/glm/dsa_host_kv_test.cu - synthetic CUDA bitwise parity suite (--verify) and all-cold UVA gather
// bandwidth + dedup latency microbenchmark (--bench-gather) for host-pinned sparse latent KV.
//
// No model weights required.  Requires explicit `--run` flag (GPU permission guard).
// Usage:
//   strata-glm-dsa-host-kv-test --run --verify [--device 0] [--expect-name "5090"]
//   strata-glm-dsa-host-kv-test --run --bench-gather [--device 0] [--expect-name "5090"] [--bench-ctx 262144] [--bench-iters 80]
//   strata-glm-dsa-host-kv-test --run [--device 0] [--expect-name "5090"]   (runs both --verify and --bench-gather)
#include "strata/glm/dsa.hpp"
#include "strata/glm/kv_quant.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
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

constexpr float kAttnScale = 1.0f / 16.0f;
constexpr int kMaxPfT = 256;
constexpr int64_t kRawRingCap = 8256;

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                                        \
    do {                                                                                        \
        if (cond) {                                                                             \
            ++g_pass;                                                                           \
        } else {                                                                                \
            ++g_fail;                                                                           \
            std::fprintf(stderr, "FAIL %s:%d (%s): %s\n", __FILE__, __LINE__, msg, #cond);      \
        }                                                                                       \
    } while (0)

__global__ void synth_append_inputs_kernel(float* key, float* gate, float* latent,
                                           int64_t pos0, int T, uint32_t seed) {
    const int t = blockIdx.x;
    const int64_t pos = pos0 + t;
    const uint64_t h0 = static_cast<uint64_t>(pos) * 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(seed);
    for (int d = threadIdx.x; d < kIdxDim; d += blockDim.x) {
        uint64_t x = h0 ^ (static_cast<uint64_t>(d + 1) * 0xBF58476D1CE4E5B9ull);
        x ^= x >> 29;
        x *= 0x94D049BB133111EBull;
        const int32_t sv = static_cast<int32_t>(x & 0x1FFFu) - 4096;
        key[(size_t) t * kIdxDim + d] = static_cast<float>(sv) * (1.0f / 2048.0f);
        const int32_t gv = static_cast<int32_t>((x >> 16) & 0x3FFu) - 512;
        gate[(size_t) t * kIdxDim + d] = static_cast<float>(gv) * (1.0f / 256.0f);
    }
    for (int d = threadIdx.x; d < kLatent; d += blockDim.x) {
        uint64_t x = h0 ^ (static_cast<uint64_t>(d + 17) * 0x2545F4914F6CDD1Dull);
        x ^= x >> 27;
        x *= 0x369DEA0F31A53F85ull;
        const int32_t lv = static_cast<int32_t>(x & 0x3FFFu) - 8192;
        float v = static_cast<float>(lv) * (1.0f / 2048.0f);
        if ((d & 63) == 7) v *= 6.0f;   // channel outlier stress for Q8/Q4 scaling
        latent[(size_t) t * kLatent + d] = v;
    }
}

__global__ void fill_bytes_kernel(uint8_t* p, size_t n, uint8_t val) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) p[i] = val;
}

void fill_bytes(uint8_t* p, size_t n, uint8_t val, cudaStream_t st) {
    if (n == 0) return;
    const unsigned blocks = static_cast<unsigned>((n + 255u) / 256u);
    fill_bytes_kernel<<<blocks, 256, 0, st>>>(p, n, val);
    CK(cudaGetLastError());
}

__global__ void set_i64_kernel(int64_t* dst, int64_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *dst = val;
}

void set_i64_async(int64_t* dst, int64_t val, cudaStream_t st) {
    set_i64_kernel<<<1, 1, 0, st>>>(dst, val);
    CK(cudaGetLastError());
}

__global__ void set_i32_kernel(int32_t* dst, int32_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *dst = val;
}

void set_i32_async(int32_t* dst, int32_t val, cudaStream_t st) {
    set_i32_kernel<<<1, 1, 0, st>>>(dst, val);
    CK(cudaGetLastError());
}

__global__ void flush_l2_kernel(uint4* buf, size_t n_vec, uint32_t tag) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4 val = make_uint4(tag, tag ^ 0x5A5A5A5Au, tag + 1u, tag ^ 0xA5A5A5A5u);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec; i += stride) {
        buf[i] = val;
    }
}

void flush_l2(uint8_t* d_buf, size_t bytes, uint32_t tag, cudaStream_t st) {
    const size_t n_vec = bytes >> 4;
    if (n_vec == 0) return;
    flush_l2_kernel<<<512, 256, 0, st>>>(reinterpret_cast<uint4*>(d_buf), n_vec, tag);
    CK(cudaGetLastError());
}

struct GpuRefCache {
    DsaCache c{};
    void alloc(int64_t cap, int quant) {
        free();
        c.cap = cap;
        c.raw_cap = cap > kRawRingCap ? kRawRingCap : cap;
        c.latent_quant = quant;
        const size_t lat_bytes = static_cast<size_t>(cap) * static_cast<size_t>(kvq::row_bytes(quant));
        const size_t raw_bytes = static_cast<size_t>(c.raw_cap) * kIdxDim * sizeof(uint16_t);
        const size_t pool_bytes = static_cast<size_t>(cap / kPool) * kIdxDim * sizeof(uint16_t);
        CK(cudaMalloc(&c.latent, lat_bytes));
        CK(cudaMalloc(&c.key, raw_bytes));
        CK(cudaMalloc(&c.gate, raw_bytes));
        CK(cudaMalloc(&c.pooled, pool_bytes));
        CK(cudaMemset(c.latent, 0, lat_bytes));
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
    ~GpuRefCache() { free(); }
};

struct HostKvFixture {
    DsaCache c{};           // c.latent stays nullptr
    DsaHostLayer layer{};
    uint8_t* hot_ring_storage = nullptr;
    int32_t hot_ring_alloc_cap = 0;

    void alloc(int64_t cap, int quant, int32_t max_hot_cap) {
        free();
        c.cap = cap;
        c.raw_cap = cap > kRawRingCap ? kRawRingCap : cap;
        c.latent_quant = quant;
        c.latent = nullptr;
        const int64_t rb = kvq::row_bytes(quant);
        const size_t lat_bytes = static_cast<size_t>(cap) * static_cast<size_t>(rb);
        const size_t raw_bytes = static_cast<size_t>(c.raw_cap) * kIdxDim * sizeof(uint16_t);
        const size_t pool_bytes = static_cast<size_t>(cap / kPool) * kIdxDim * sizeof(uint16_t);
        CK(cudaMalloc(&c.key, raw_bytes));
        CK(cudaMalloc(&c.gate, raw_bytes));
        CK(cudaMalloc(&c.pooled, pool_bytes));
        CK(cudaMemset(c.key, 0, raw_bytes));
        CK(cudaMemset(c.gate, 0, raw_bytes));
        CK(cudaMemset(c.pooled, 0, pool_bytes));

        CK(cudaHostAlloc(&layer.host_latent_h, lat_bytes, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&layer.host_latent_d, layer.host_latent_h, 0));
        std::memset(layer.host_latent_h, 0, lat_bytes);
        if (!dsa_host_ptr_aligned16(layer.host_latent_h) || !dsa_host_ptr_aligned16(layer.host_latent_d)) {
            std::fprintf(stderr, "FATAL: mapped host latent is not 16-byte aligned\n");
            std::exit(4);
        }

        if (max_hot_cap > 0) {
            hot_ring_alloc_cap = max_hot_cap;
            const size_t hot_bytes = static_cast<size_t>(max_hot_cap) * static_cast<size_t>(rb);
            CK(cudaMalloc(&hot_ring_storage, hot_bytes));
            CK(cudaMemset(hot_ring_storage, 0, hot_bytes));
            if (!dsa_host_ptr_aligned16(hot_ring_storage)) {
                std::fprintf(stderr, "FATAL: hot_ring is not 16-byte aligned\n");
                std::exit(4);
            }
        }
        set_hot_window(0);
    }

    void set_hot_window(int32_t w_hot) {
        if (w_hot > 0) {
            assert(w_hot <= hot_ring_alloc_cap);
            layer.hot_ring = hot_ring_storage;
            layer.hot_cap = w_hot;
        } else {
            layer.hot_ring = nullptr;
            layer.hot_cap = 0;
        }
    }

    void free() {
        if (c.key) cudaFree(c.key);
        if (c.gate) cudaFree(c.gate);
        if (c.pooled) cudaFree(c.pooled);
        if (hot_ring_storage) cudaFree(hot_ring_storage);
        if (layer.host_latent_h) cudaFreeHost(layer.host_latent_h);
        c = DsaCache{};
        layer = DsaHostLayer{};
        hot_ring_storage = nullptr;
        hot_ring_alloc_cap = 0;
    }
    ~HostKvFixture() { free(); }
};

struct StageFixture {
    DsaHostStage st{};
    void alloc(int64_t row_bytes, int max_queries, int32_t pool_cap = DsaHostStage::kPfMaxPools) {
        free();
        st.stage_pool_cap = pool_cap;
        const size_t buf_bytes = static_cast<size_t>(pool_cap) * kPool * static_cast<size_t>(row_bytes);
        CK(cudaMalloc(&st.buf[0], buf_bytes));
        CK(cudaMemset(st.buf[0], 0, buf_bytes));
        CK(cudaMalloc(&st.sel_staged[0], static_cast<size_t>(max_queries) * kSelCap * sizeof(int32_t)));
        CK(cudaMalloc(&st.n_sel_staged[0], static_cast<size_t>(max_queries) * sizeof(int32_t)));
        CK(cudaMalloc(&st.uniq_pools[0], static_cast<size_t>(pool_cap) * sizeof(int32_t)));
        CK(cudaMalloc(&st.n_unique[0], sizeof(int32_t)));
        CK(cudaHostAlloc(&st.h_dedup_err, sizeof(uint32_t), cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&st.d_dedup_err, st.h_dedup_err, 0));
        *st.h_dedup_err = 0u;
        CK(cudaMalloc(&st.d_hot_valid_lo_trunk, sizeof(int64_t)));
        CK(cudaMemset(st.d_hot_valid_lo_trunk, 0, sizeof(int64_t)));
    }
    void set_hot_valid_lo(int64_t v, cudaStream_t stream) {
        set_i64_async(st.d_hot_valid_lo_trunk, v, stream);
    }
    void free() {
        if (st.buf[0]) cudaFree(st.buf[0]);
        if (st.sel_staged[0]) cudaFree(st.sel_staged[0]);
        if (st.n_sel_staged[0]) cudaFree(st.n_sel_staged[0]);
        if (st.uniq_pools[0]) cudaFree(st.uniq_pools[0]);
        if (st.n_unique[0]) cudaFree(st.n_unique[0]);
        if (st.h_dedup_err) cudaFreeHost(st.h_dedup_err);
        if (st.d_hot_valid_lo_trunk) cudaFree(st.d_hot_valid_lo_trunk);
        st = DsaHostStage{};
    }
    ~StageFixture() { free(); }
};

struct QueryScratch {
    float* d_key = nullptr;
    float* d_gate = nullptr;
    float* d_lat = nullptr;
    float* d_ape = nullptr;
    float* d_iq = nullptr;
    float* d_w = nullptr;
    float* d_scores = nullptr;
    float* d_qabs = nullptr;
    float* d_work = nullptr;
    float* d_o_ref = nullptr;
    float* d_o_host = nullptr;
    int32_t* d_sel = nullptr;
    int32_t* d_nsel = nullptr;
    float* h_iq = nullptr;
    float* h_w = nullptr;
    float* h_q = nullptr;
    cudaEvent_t h2d_done = nullptr;
    bool h2d_pending = false;
    int max_t_cap = 0;
    int64_t max_pools_cap = 0;

    void alloc(int max_t, int64_t max_pools) {
        free();
        max_t_cap = max_t;
        max_pools_cap = max_pools;
        const int append_t = std::max(max_t, 2048);
        CK(cudaMalloc(&d_key, static_cast<size_t>(append_t) * kIdxDim * sizeof(float)));
        CK(cudaMalloc(&d_gate, static_cast<size_t>(append_t) * kIdxDim * sizeof(float)));
        CK(cudaMalloc(&d_lat, static_cast<size_t>(append_t) * kLatent * sizeof(float)));
        CK(cudaMalloc(&d_ape, static_cast<size_t>(kPool) * kIdxDim * sizeof(float)));
        CK(cudaMalloc(&d_iq, static_cast<size_t>(max_t) * kIdxHeads * kIdxDim * sizeof(float)));
        CK(cudaMalloc(&d_w, static_cast<size_t>(max_t) * kIdxHeads * sizeof(float)));
        CK(cudaMalloc(&d_scores, static_cast<size_t>(max_t) * static_cast<size_t>(max_pools) * sizeof(float)));
        CK(cudaMalloc(&d_qabs, static_cast<size_t>(max_t) * kMlaHeads * kLatent * sizeof(float)));
        CK(cudaMalloc(&d_work, static_cast<size_t>(dsa_attention_work_floats(max_t)) * sizeof(float)));
        CK(cudaMalloc(&d_o_ref, static_cast<size_t>(max_t) * kMlaHeads * kLatent * sizeof(float)));
        CK(cudaMalloc(&d_o_host, static_cast<size_t>(max_t) * kMlaHeads * kLatent * sizeof(float)));
        CK(cudaMalloc(&d_sel, static_cast<size_t>(max_t) * kSelCap * sizeof(int32_t)));
        CK(cudaMalloc(&d_nsel, static_cast<size_t>(max_t) * sizeof(int32_t)));

        CK(cudaHostAlloc(&h_iq, static_cast<size_t>(max_t) * kIdxHeads * kIdxDim * sizeof(float), cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_w, static_cast<size_t>(max_t) * kIdxHeads * sizeof(float), cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_q, static_cast<size_t>(max_t) * kMlaHeads * kLatent * sizeof(float), cudaHostAllocDefault));
        CK(cudaEventCreateWithFlags(&h2d_done, cudaEventDisableTiming));
        h2d_pending = false;

        std::vector<float> h_ape(kPool * kIdxDim);
        for (size_t i = 0; i < h_ape.size(); ++i) h_ape[i] = static_cast<float>(int(i % 19) - 9) * 0.0625f;
        CK(cudaMemcpy(d_ape, h_ape.data(), h_ape.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    void wait_h2d() {
        if (h2d_pending && h2d_done) {
            CK(cudaEventSynchronize(h2d_done));
            h2d_pending = false;
        }
    }
    void fill_queries(int T, uint32_t seed, cudaStream_t st) {
        assert(T > 0 && T <= max_t_cap);
        wait_h2d();
        std::mt19937 rng(seed);
        std::normal_distribution<float> n01(0.0f, 1.0f);
        const size_t iq_n = static_cast<size_t>(T) * kIdxHeads * kIdxDim;
        const size_t w_n = static_cast<size_t>(T) * kIdxHeads;
        const size_t q_n = static_cast<size_t>(T) * kMlaHeads * kLatent;
        for (size_t i = 0; i < iq_n; ++i) h_iq[i] = 0.5f * n01(rng);
        for (size_t i = 0; i < w_n; ++i) h_w[i] = 0.125f * n01(rng);
        for (size_t i = 0; i < q_n; ++i) h_q[i] = 0.8f * n01(rng);
        CK(cudaMemcpyAsync(d_iq, h_iq, iq_n * sizeof(float), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_w, h_w, w_n * sizeof(float), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_qabs, h_q, q_n * sizeof(float), cudaMemcpyHostToDevice, st));
        CK(cudaEventRecord(h2d_done, st));
        h2d_pending = true;
    }
    void free() {
        wait_h2d();
        if (h2d_done) { cudaEventDestroy(h2d_done); h2d_done = nullptr; }
        auto cfh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        cfh(h_iq); cfh(h_w); cfh(h_q);
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_key); cf(d_gate); cf(d_lat); cf(d_ape); cf(d_iq); cf(d_w);
        cf(d_scores); cf(d_qabs); cf(d_work); cf(d_o_ref); cf(d_o_host); cf(d_sel); cf(d_nsel);
        max_t_cap = 0;
        max_pools_cap = 0;
    }
    ~QueryScratch() { free(); }
};

void run_host_baseline_attention(DsaCache base_c, DsaHostLayer h, StageFixture& sf,
                                 const float* d_qabs, const int32_t* d_sel, const int32_t* d_nsel,
                                 float* d_o_host, float* d_work, int64_t pos0, int T,
                                 bool dedup, DsaHostLoadMode load_mode, int heads_per_block, cudaStream_t st) {
    const int64_t rb = kvq::row_bytes(base_c.latent_quant);
    const int64_t pos_end = pos0 + int64_t(T);
    const int step = dedup ? DsaHostStage::kSafePfSubBatch : (T <= 4 ? T : 1);
    DsaCache staged_c = base_c;
    staged_c.latent = reinterpret_cast<uint16_t*>(sf.st.buf[0]);
    for (int q0 = 0; q0 < T; q0 += step) {
        const int nq = std::min(step, T - q0);
        if (dedup) {
            dsa_host_dedup_remap(d_sel + static_cast<size_t>(q0) * kSelCap, d_nsel + q0, nq, base_c.cap, pos_end,
                                 sf.st.stage_pool_cap, sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                 sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st, true);
        } else {
            dsa_host_nodedup_remap(d_sel + static_cast<size_t>(q0) * kSelCap, d_nsel + q0, nq, base_c.cap, pos_end,
                                   sf.st.stage_pool_cap, sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                   sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st);
        }
        dsa_host_gather(h, sf.st.d_hot_valid_lo_trunk, pos0, T, sf.st.uniq_pools[0], sf.st.n_unique[0],
                        nullptr, sf.st.buf[0], rb, sf.st.d_dedup_err, st, load_mode);
        dsa_attention_v2(staged_c, d_qabs + static_cast<size_t>(q0) * kMlaHeads * kLatent,
                         sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                         d_o_host + static_cast<size_t>(q0) * kMlaHeads * kLatent,
                         nq, kAttnScale, d_work, heads_per_block, st);
    }
}

bool compare_o_lat_bitwise(const float* d_ref, const float* d_host, int T, const char* label) {
    const size_t n_floats = static_cast<size_t>(T) * kMlaHeads * kLatent;
    const size_t n_bytes = n_floats * sizeof(float);
    std::vector<uint8_t> h_ref(n_bytes), h_host(n_bytes);
    CK(cudaMemcpy(h_ref.data(), d_ref, n_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_host.data(), d_host, n_bytes, cudaMemcpyDeviceToHost));
    const bool eq = std::memcmp(h_ref.data(), h_host.data(), n_bytes) == 0;
    if (!eq) {
        const float* a = reinterpret_cast<const float*>(h_ref.data());
        const float* b = reinterpret_cast<const float*>(h_host.data());
        for (size_t i = 0; i < n_floats; ++i) {
            uint32_t ua = 0, ub = 0;
            std::memcpy(&ua, a + i, 4);
            std::memcpy(&ub, b + i, 4);
            if (ua != ub) {
                std::fprintf(stderr, "MISMATCH %s at float[%zu]: ref=%g (0x%08x) host=%g (0x%08x)\n",
                             label, i, a[i], ua, b[i], ub);
                break;
            }
        }
    }
    CHECK(eq, label);
    return eq;
}

void populate_both(GpuRefCache& ref, HostKvFixture& hf, QueryScratch& qs,
                   int64_t pos0, int64_t count, uint32_t seed, cudaStream_t st) {
    for (int64_t done = 0; done < count;) {
        const int chunk = static_cast<int>(std::min<int64_t>(2048, count - done));
        const int64_t cur = pos0 + done;
        synth_append_inputs_kernel<<<chunk, 128, 0, st>>>(qs.d_key, qs.d_gate, qs.d_lat, cur, chunk, seed);
        dsa_append(ref.c, qs.d_key, qs.d_gate, qs.d_lat, qs.d_ape, cur, chunk, st);
        dsa_host_append(hf.c, hf.layer, qs.d_key, qs.d_gate, qs.d_lat, qs.d_ape, cur, chunk, st);
        done += chunk;
    }
}

void verify_append_bytes(const DsaCache& ref_c, const DsaHostLayer& h, int64_t pos0, int64_t count,
                         int64_t rb, bool check_full_hot_ring, const char* label) {
    if (count > 0) {
        const size_t bytes = static_cast<size_t>(count) * static_cast<size_t>(rb);
        std::vector<uint8_t> gpu_rows(bytes);
        CK(cudaMemcpy(gpu_rows.data(),
                      reinterpret_cast<const uint8_t*>(ref_c.latent) + pos0 * rb,
                      bytes, cudaMemcpyDeviceToHost));
        const bool host_eq = std::memcmp(gpu_rows.data(), h.host_latent_h + pos0 * rb, bytes) == 0;
        CHECK(host_eq, label);
    }
    if (h.hot_ring && h.hot_cap > 0) {
        const int64_t pos_end = pos0 + count;
        const int64_t hot_rows = check_full_hot_ring
            ? std::min<int64_t>(pos_end, int64_t(h.hot_cap))
            : std::min<int64_t>(count, int64_t(h.hot_cap));
        if (hot_rows > 0) {
            const int64_t hot_start = pos_end - hot_rows;
            const size_t hot_bytes = static_cast<size_t>(hot_rows) * static_cast<size_t>(rb);
            std::vector<uint8_t> ref_rows(hot_bytes);
            std::vector<uint8_t> ring_rows(hot_bytes);
            CK(cudaMemcpy(ref_rows.data(),
                          reinterpret_cast<const uint8_t*>(ref_c.latent) + hot_start * rb,
                          hot_bytes, cudaMemcpyDeviceToHost));
            const int64_t slot0 = hot_start & int64_t(h.hot_cap - 1);
            const int64_t first_rows = std::min<int64_t>(hot_rows, int64_t(h.hot_cap) - slot0);
            const size_t first_bytes = static_cast<size_t>(first_rows) * static_cast<size_t>(rb);
            CK(cudaMemcpy(ring_rows.data(), h.hot_ring + slot0 * rb, first_bytes, cudaMemcpyDeviceToHost));
            if (first_rows < hot_rows) {
                const size_t rem_bytes = hot_bytes - first_bytes;
                CK(cudaMemcpy(ring_rows.data() + first_bytes, h.hot_ring, rem_bytes, cudaMemcpyDeviceToHost));
            }
            const bool ring_eq = std::memcmp(ref_rows.data(), ring_rows.data(), hot_bytes) == 0;
            CHECK(ring_eq, label);
        }
    }
}

void verify_parity_matrix(cudaStream_t st) {
    std::printf("[VERIFY] Bit-exact parity matrix (ctx x quant x W_hot x T x DEDUP)...\n");
    const int64_t ctxs[] = {4096, 65536, 262144, 524288};
    const int quants[] = {kvq::kFp16, kvq::kQ8, kvq::kQ4};
    const int32_t whots[] = {0, 64, 4096};
    const int Ts[] = {1, 2, 3, 4, 32, 256};

    QueryScratch qs;
    qs.alloc(kMaxPfT, 524288 / kPool);

    for (int64_t ctx : ctxs) {
        for (int qmode : quants) {
            const int64_t rb = kvq::row_bytes(qmode);
            const int64_t max_pools = ctx / kPool;
            GpuRefCache ref;
            HostKvFixture hf;
            StageFixture sf;
            ref.alloc(ctx, qmode);
            hf.alloc(ctx, qmode, 4096);
            sf.alloc(rb, DsaHostStage::kSafePfSubBatch);

            // Contiguous prefix leaving room for T <= 256; vary base_end mod 4 across quant modes.
            const int64_t base_end = ctx - 256 - (qmode + 1);
            hf.set_hot_window(0);
            populate_both(ref, hf, qs, 0, base_end, 0x100u + static_cast<uint32_t>(qmode), st);
            CK(cudaStreamSynchronize(st));

            // Verify direct host write produced exact same latent and pooled bytes as GPU dsa_append.
            const int64_t check_rows = std::min<int64_t>(base_end, 1024);
            const int64_t check_start = base_end - check_rows;
            std::vector<uint8_t> gpu_tail(static_cast<size_t>(check_rows) * static_cast<size_t>(rb));
            CK(cudaMemcpy(gpu_tail.data(),
                          reinterpret_cast<const uint8_t*>(ref.c.latent) + check_start * rb,
                          gpu_tail.size(), cudaMemcpyDeviceToHost));
            const bool append_eq =
                std::memcmp(gpu_tail.data(), hf.layer.host_latent_h + check_start * rb, gpu_tail.size()) == 0;
            CHECK(append_eq, "dsa_host_append latent byte equality vs dsa_append");

            const int64_t n_complete_pools = base_end / kPool;
            const size_t pooled_bytes = static_cast<size_t>(n_complete_pools) * kIdxDim * sizeof(uint16_t);
            std::vector<uint8_t> ref_pooled(pooled_bytes), host_pooled(pooled_bytes);
            CK(cudaMemcpy(ref_pooled.data(), ref.c.pooled, pooled_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(host_pooled.data(), hf.c.pooled, pooled_bytes, cudaMemcpyDeviceToHost));
            CHECK(std::memcmp(ref_pooled.data(), host_pooled.data(), pooled_bytes) == 0,
                  "dsa_host_append pooled byte equality vs dsa_append");

            for (int32_t whot : whots) {
                hf.set_hot_window(whot);
                if (whot > 0) {
                    const int64_t warm = std::min<int64_t>(base_end, int64_t(whot) + 64);
                    const int64_t warm_lo = base_end - warm;
                    sf.set_hot_valid_lo(warm_lo, st);
                    populate_both(ref, hf, qs, warm_lo, warm, 0x100u + static_cast<uint32_t>(qmode), st);
                    CK(cudaStreamSynchronize(st));
                    verify_append_bytes(ref.c, hf.layer, warm_lo, warm, rb, true,
                                        "warm hot_ring wrap byte equality vs dsa_append");
                } else {
                    sf.set_hot_valid_lo(0, st);
                }

                for (int T : Ts) {
                    const int64_t pos0 = base_end;
                    synth_append_inputs_kernel<<<T, 128, 0, st>>>(
                        qs.d_key, qs.d_gate, qs.d_lat, pos0, T, 0x700u + static_cast<uint32_t>(T));
                    dsa_append(ref.c, qs.d_key, qs.d_gate, qs.d_lat, qs.d_ape, pos0, T, st);
                    dsa_host_append(hf.c, hf.layer, qs.d_key, qs.d_gate, qs.d_lat, qs.d_ape, pos0, T, st);
                    qs.fill_queries(T, 0x900u + static_cast<uint32_t>(T + qmode * 17), st);
                    dsa_scores_compact(ref.c, qs.d_iq, qs.d_w, pos0, T, max_pools, qs.d_scores, st);
                    dsa_select(qs.d_scores, pos0, T, max_pools, qs.d_sel, qs.d_nsel, st);
                    dsa_attention_v2(ref.c, qs.d_qabs, qs.d_sel, qs.d_nsel, qs.d_o_ref, T, kAttnScale, qs.d_work, 4, st);

                    for (int dedup : {0, 1}) {
                        *sf.st.h_dedup_err = 0u;
                        run_host_baseline_attention(hf.c, hf.layer, sf, qs.d_qabs, qs.d_sel, qs.d_nsel,
                                                    qs.d_o_host, qs.d_work, pos0, T, dedup != 0,
                                                    DsaHostLoadMode::StreamCs, 4, st);
                        CK(cudaStreamSynchronize(st));
                        char label[128];
                        std::snprintf(label, sizeof(label), "ctx=%lld q=%s W_hot=%d T=%d dedup=%d",
                                      static_cast<long long>(ctx), kvq::name(qmode), whot, T, dedup);
                        if (dedup == 0) {
                            verify_append_bytes(ref.c, hf.layer, pos0, T, rb, false,
                                                "T-loop rewritten rows + hot_ring byte equality");
                        }
                        CHECK(*sf.st.h_dedup_err == 0u, label);
                        compare_o_lat_bitwise(qs.d_o_ref, qs.d_o_host, T, label);
                    }
                }
            }

            // Also verify dsa_attention and dsa_attention_lean parity on ctx == 4096.
            if (ctx == 4096) {
                const int T = 3;
                const int64_t pos0 = base_end;
                hf.set_hot_window(64);
                sf.set_hot_valid_lo(base_end - 64, st);
                populate_both(ref, hf, qs, base_end - 64, 64, 0x100u + static_cast<uint32_t>(qmode), st);
                synth_append_inputs_kernel<<<T, 128, 0, st>>>(qs.d_key, qs.d_gate, qs.d_lat, pos0, T, 0x711u);
                dsa_append(ref.c, qs.d_key, qs.d_gate, qs.d_lat, qs.d_ape, pos0, T, st);
                dsa_host_append(hf.c, hf.layer, qs.d_key, qs.d_gate, qs.d_lat, qs.d_ape, pos0, T, st);
                qs.fill_queries(T, 0x911u, st);
                dsa_scores_compact(ref.c, qs.d_iq, qs.d_w, pos0, T, max_pools, qs.d_scores, st);
                dsa_select(qs.d_scores, pos0, T, max_pools, qs.d_sel, qs.d_nsel, st);

                *sf.st.h_dedup_err = 0u;
                dsa_host_dedup_remap(qs.d_sel, qs.d_nsel, T, ctx, pos0 + T, sf.st.stage_pool_cap,
                                     sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                     sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st, true);
                dsa_host_gather(hf.layer, sf.st.d_hot_valid_lo_trunk, pos0, T, sf.st.uniq_pools[0],
                                sf.st.n_unique[0], nullptr, sf.st.buf[0], rb, sf.st.d_dedup_err, st);
                DsaCache staged_c = hf.c;
                staged_c.latent = reinterpret_cast<uint16_t*>(sf.st.buf[0]);

                dsa_attention(ref.c, qs.d_qabs, qs.d_sel, qs.d_nsel, qs.d_o_ref, T, kAttnScale, qs.d_work, st);
                dsa_attention(staged_c, qs.d_qabs, sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                              qs.d_o_host, T, kAttnScale, qs.d_work, st);
                CK(cudaStreamSynchronize(st));
                compare_o_lat_bitwise(qs.d_o_ref, qs.d_o_host, T, "dsa_attention parity");

                dsa_attention_lean(ref.c, qs.d_qabs, qs.d_sel, qs.d_nsel, qs.d_o_ref, T, kAttnScale, qs.d_work, st);
                dsa_attention_lean(staged_c, qs.d_qabs, sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                   qs.d_o_host, T, kAttnScale, qs.d_work, st);
                CK(cudaStreamSynchronize(st));
                compare_o_lat_bitwise(qs.d_o_ref, qs.d_o_host, T, "dsa_attention_lean parity");
            }
        }
    }
}

void verify_whot64_t256_and_ring_wrap(cudaStream_t st) {
    std::printf("[VERIFY] W_hot=64 T=256 split and tail ring wrap...\n");
    constexpr int64_t ctx = 8192;
    constexpr int64_t max_pools = ctx / kPool;
    QueryScratch qs;
    qs.alloc(256, max_pools);

    struct Case { int32_t whot; int64_t pos0; int T; const char* name; };
    const Case cases[] = {
        {64, 0, 256, "whot64_t256_from_0"},
        {64, 64 - 13, 256, "whot64_t256_wrap_51"},
        {4096, 4096 - 13, 256, "whot4096_t256_wrap_4083"},
    };

    for (int qmode : {kvq::kFp16, kvq::kQ8, kvq::kQ4}) {
        const int64_t rb = kvq::row_bytes(qmode);
        GpuRefCache ref;
        HostKvFixture hf;
        StageFixture sf;
        ref.alloc(ctx, qmode);
        hf.alloc(ctx, qmode, 4096);
        sf.alloc(rb, DsaHostStage::kSafePfSubBatch);

        for (const Case& tc : cases) {
            hf.set_hot_window(tc.whot);
            sf.set_hot_valid_lo(0, st);
            if (tc.pos0 > 0) {
                populate_both(ref, hf, qs, 0, tc.pos0, 0x222u, st);
            }
            synth_append_inputs_kernel<<<tc.T, 128, 0, st>>>(qs.d_key, qs.d_gate, qs.d_lat, tc.pos0, tc.T, 0x333u);
            dsa_append(ref.c, qs.d_key, qs.d_gate, qs.d_lat, qs.d_ape, tc.pos0, tc.T, st);
            dsa_host_append(hf.c, hf.layer, qs.d_key, qs.d_gate, qs.d_lat, qs.d_ape, tc.pos0, tc.T, st);

            qs.fill_queries(tc.T, 0x444u + static_cast<uint32_t>(qmode), st);
            dsa_scores_compact(ref.c, qs.d_iq, qs.d_w, tc.pos0, tc.T, max_pools, qs.d_scores, st);
            dsa_select(qs.d_scores, tc.pos0, tc.T, max_pools, qs.d_sel, qs.d_nsel, st);
            dsa_attention_v2(ref.c, qs.d_qabs, qs.d_sel, qs.d_nsel, qs.d_o_ref, tc.T, kAttnScale, qs.d_work, 4, st);

            *sf.st.h_dedup_err = 0u;
            run_host_baseline_attention(hf.c, hf.layer, sf, qs.d_qabs, qs.d_sel, qs.d_nsel,
                                        qs.d_o_host, qs.d_work, tc.pos0, tc.T, true,
                                        DsaHostLoadMode::StreamCs, 4, st);
            CK(cudaStreamSynchronize(st));
            char label[128];
            std::snprintf(label, sizeof(label), "%s q=%s", tc.name, kvq::name(qmode));
            verify_append_bytes(ref.c, hf.layer, tc.pos0, tc.T, rb, true, label);
            CHECK(*sf.st.h_dedup_err == 0u, label);
            compare_o_lat_bitwise(qs.d_o_ref, qs.d_o_host, tc.T, label);
        }
    }
}

void verify_incomplete_tail_poison(cudaStream_t st) {
    std::printf("[VERIFY] Incomplete tail pool unused-row poison isolation...\n");
    constexpr int64_t ctx = 4096;
    constexpr int64_t max_pools = ctx / kPool;
    QueryScratch qs;
    qs.alloc(4, max_pools);

    for (int qmode : {kvq::kFp16, kvq::kQ8, kvq::kQ4}) {
        const int64_t rb = kvq::row_bytes(qmode);
        GpuRefCache ref;
        HostKvFixture hf;
        StageFixture sf;
        ref.alloc(ctx, qmode);
        hf.alloc(ctx, qmode, 4096);
        sf.alloc(rb, 4);

        for (int32_t whot : {0, 4096}) {
            hf.set_hot_window(whot);
            sf.set_hot_valid_lo(0, st);
            for (int tail_rem : {1, 2, 3}) {
                const int64_t pos_end = 512 + tail_rem;   // tail pool pid = 128, valid_rows = tail_rem
                const int64_t tail_pid = pos_end >> 2;
                populate_both(ref, hf, qs, 0, pos_end, 0x555u + static_cast<uint32_t>(tail_rem), st);
                CK(cudaStreamSynchronize(st));

                // Poison unused (4 - tail_rem) rows of the tail pool in BOTH host_latent_h and hot_ring.
                const int unused_rows = kPool - tail_rem;
                const size_t unused_bytes = static_cast<size_t>(unused_rows) * static_cast<size_t>(rb);
                const int64_t unused_pos = tail_pid * kPool + tail_rem;
                std::memset(hf.layer.host_latent_h + unused_pos * rb, 0xFF, unused_bytes);
                if (whot > 0) {
                    const int64_t hot_slot = (tail_pid & ((whot >> 2) - 1)) * kPool + tail_rem;
                    fill_bytes(hf.layer.hot_ring + hot_slot * rb, unused_bytes, 0xFF, st);
                }

                // Poison stage_buf with 0x5A so any write to the unused tail rows is immediately caught.
                fill_bytes(sf.st.buf[0], static_cast<size_t>(sf.st.stage_pool_cap) * kPool * static_cast<size_t>(rb),
                           0x5A, st);

                const int T = 1;
                const int64_t qpos = pos_end - 1;
                qs.fill_queries(T, 0x666u + static_cast<uint32_t>(tail_rem), st);
                dsa_scores_compact(ref.c, qs.d_iq, qs.d_w, qpos, T, max_pools, qs.d_scores, st);
                dsa_select(qs.d_scores, qpos, T, max_pools, qs.d_sel, qs.d_nsel, st);
                dsa_attention_v2(ref.c, qs.d_qabs, qs.d_sel, qs.d_nsel, qs.d_o_ref, T, kAttnScale, qs.d_work, 4, st);

                *sf.st.h_dedup_err = 0u;
                dsa_host_dedup_remap(qs.d_sel, qs.d_nsel, T, ctx, pos_end, sf.st.stage_pool_cap,
                                     sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                     sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st, true);
                dsa_host_gather(hf.layer, sf.st.d_hot_valid_lo_trunk, qpos, T, sf.st.uniq_pools[0],
                                sf.st.n_unique[0], nullptr, sf.st.buf[0], rb, sf.st.d_dedup_err, st);
                DsaCache staged_c = hf.c;
                staged_c.latent = reinterpret_cast<uint16_t*>(sf.st.buf[0]);
                dsa_attention_v2(staged_c, qs.d_qabs, sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                 qs.d_o_host, T, kAttnScale, qs.d_work, 4, st);
                CK(cudaStreamSynchronize(st));

                // Locate tail_pid in uniq_pools and verify unused rows in stage_buf remain 0x5A untouched.
                int32_t n_u = 0;
                CK(cudaMemcpy(&n_u, sf.st.n_unique[0], sizeof(n_u), cudaMemcpyDeviceToHost));
                const bool nu_ok = (n_u >= 0 && n_u <= sf.st.stage_pool_cap);
                CHECK(nu_ok, "tail_poison n_u in range");
                int tail_slot = -1;
                if (nu_ok) {
                    std::vector<int32_t> h_uniq(static_cast<size_t>(n_u));
                    CK(cudaMemcpy(h_uniq.data(), sf.st.uniq_pools[0], h_uniq.size() * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost));
                    for (int u = 0; u < n_u; ++u) {
                        if (h_uniq[static_cast<size_t>(u)] == static_cast<int32_t>(tail_pid)) { tail_slot = u; break; }
                    }
                }
                CHECK(tail_slot >= 0, "tail pool present in uniq_pools");
                if (tail_slot >= 0) {
                    std::vector<uint8_t> staged_unused(unused_bytes);
                    const int64_t off = (static_cast<int64_t>(tail_slot) * kPool + tail_rem) * rb;
                    CK(cudaMemcpy(staged_unused.data(), sf.st.buf[0] + off, unused_bytes, cudaMemcpyDeviceToHost));
                    bool untouched = true;
                    for (uint8_t b : staged_unused) { if (b != 0x5A) { untouched = false; break; } }
                    CHECK(untouched, "unused tail rows in stage_buf untouched");
                }
                char label[128];
                std::snprintf(label, sizeof(label), "tail_poison q=%s W_hot=%d rem=%d", kvq::name(qmode), whot, tail_rem);
                CHECK(*sf.st.h_dedup_err == 0u, label);
                compare_o_lat_bitwise(qs.d_o_ref, qs.d_o_host, T, label);
            }
        }
    }
}

void verify_dedup_2052_and_malformed_inputs(cudaStream_t st) {
    std::printf("[VERIFY] n_u=2052 determinism, interior -1, malformed inputs & fail-closed...\n");
    constexpr int64_t cap = 524288;
    constexpr int64_t rb = kvq::row_bytes(kvq::kFp16);

    StageFixture sf;
    sf.alloc(rb, 4, DsaHostStage::kPfMaxPools);
    int32_t* d_sel = nullptr;
    int32_t* d_nsel = nullptr;
    CK(cudaMalloc(&d_sel, 4 * kSelCap * sizeof(int32_t)));
    CK(cudaMalloc(&d_nsel, 4 * sizeof(int32_t)));

    // 1) Bitonic sort ascending & permutation-invariance across power-of-two boundaries up to n_u = 2052.
    std::vector<int32_t> all_pools(static_cast<size_t>(cap / kPool));
    std::iota(all_pools.begin(), all_pools.end(), 0);
    std::mt19937 rng1(42), rng2(1337);
    std::shuffle(all_pools.begin(), all_pools.end(), rng1);

    auto run_sorted_check = [&](const std::vector<int32_t>& pids, std::vector<int32_t>& out_uniq, const char* tag) {
        const int target_nu = static_cast<int>(pids.size());
        const int T = std::max(1, (target_nu + 512) / 513);
        std::vector<int32_t> h_sel(static_cast<size_t>(T) * kSelCap, -1);
        int32_t h_nsel[4] = {0, 0, 0, 0};
        int off = 0;
        for (int t = 0; t < T; ++t) {
            const int cnt = std::min(513, target_nu - off);
            int32_t* row = h_sel.data() + static_cast<size_t>(t) * kSelCap;
            const int full_pools = std::min(cnt, kTopPools);
            for (int k = 0; k < full_pools; ++k) {
                const int32_t p = pids[static_cast<size_t>(off + k)];
                for (int r = 0; r < 4; ++r) row[k * 4 + r] = p * 4 + r;
            }
            if (cnt > kTopPools) {
                const int32_t tail_p = pids[static_cast<size_t>(off + kTopPools)];
                for (int r = 0; r < 3; ++r) row[kTopPools * 4 + r] = tail_p * 4 + r;
                h_nsel[t] = kSelCap;
            } else {
                h_nsel[t] = cnt * 4;
            }
            off += cnt;
        }
        CK(cudaMemcpyAsync(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_nsel, h_nsel, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        *sf.st.h_dedup_err = 0u;
        dsa_host_dedup_remap(d_sel, d_nsel, T, cap, cap, sf.st.stage_pool_cap,
                             sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                             sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st, true);
        CK(cudaStreamSynchronize(st));
        CHECK(*sf.st.h_dedup_err == 0u, tag);
        int32_t n_u = -1;
        CK(cudaMemcpy(&n_u, sf.st.n_unique[0], sizeof(n_u), cudaMemcpyDeviceToHost));
        CHECK(n_u == target_nu, tag);
        out_uniq.clear();
        if (n_u >= 0 && n_u <= sf.st.stage_pool_cap) {
            out_uniq.resize(static_cast<size_t>(n_u));
            CK(cudaMemcpy(out_uniq.data(), sf.st.uniq_pools[0], out_uniq.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
            bool strictly_asc = true;
            for (size_t i = 1; i < out_uniq.size(); ++i) {
                if (out_uniq[i - 1] >= out_uniq[i]) { strictly_asc = false; break; }
            }
            CHECK(strictly_asc, tag);
        }
    };
    const int sort_sizes[] = {2, 3, 511, 512, 513, 1024, 1025, 2048, 2049, 2052};
    for (int sz : sort_sizes) {
        std::vector<int32_t> pids(all_pools.begin(), all_pools.begin() + sz);
        std::vector<int32_t> expected = pids;
        std::sort(expected.begin(), expected.end());
        std::vector<int32_t> pids_perm = pids;
        std::shuffle(pids_perm.begin(), pids_perm.end(), rng2);
        std::vector<int32_t> uniq_a, uniq_b;
        char tag[64];
        std::snprintf(tag, sizeof(tag), "sort n_u=%d", sz);
        run_sorted_check(pids, uniq_a, tag);
        run_sorted_check(pids_perm, uniq_b, tag);
        CHECK(uniq_a == expected, tag);
        CHECK(uniq_b == expected, tag);
        CHECK(uniq_a == uniq_b, tag);
    }

    // 2) Interior -1 diagnostic input (negative excluded before >> 2; cell right after -1 preserved).
    for (int dedup : {0, 1}) {
        std::vector<int32_t> h_sel(kSelCap, -1);
        // Pool 10 cells split by interior -1, followed by pool 25, interior -1, pool 25 cell 3.
        h_sel[0] = 40;
        h_sel[1] = -1;
        h_sel[2] = 42;
        h_sel[3] = 100;
        h_sel[4] = -1;
        h_sel[5] = 103;
        int32_t h_nsel[1] = {6};
        CK(cudaMemcpyAsync(d_sel, h_sel.data(), kSelCap * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_nsel, h_nsel, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        *sf.st.h_dedup_err = 0u;
        if (dedup) {
            dsa_host_dedup_remap(d_sel, d_nsel, 1, cap, cap, sf.st.stage_pool_cap,
                                 sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                 sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st, true);
        } else {
            dsa_host_nodedup_remap(d_sel, d_nsel, 1, cap, cap, sf.st.stage_pool_cap,
                                   sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                   sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st);
        }
        CK(cudaStreamSynchronize(st));
        CHECK(*sf.st.h_dedup_err == 0u, dedup ? "interior -1 dedup ok" : "interior -1 nodedup ok");
        int32_t n_u = -1;
        CK(cudaMemcpy(&n_u, sf.st.n_unique[0], sizeof(n_u), cudaMemcpyDeviceToHost));
        const bool nu_in_range = (n_u >= 0 && n_u <= sf.st.stage_pool_cap);
        CHECK(nu_in_range, "interior -1 n_u in range");
        if (nu_in_range) {
            std::vector<int32_t> h_uniq(static_cast<size_t>(n_u));
            std::vector<int32_t> h_staged(kSelCap);
            CK(cudaMemcpy(h_uniq.data(), sf.st.uniq_pools[0], h_uniq.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_staged.data(), sf.st.sel_staged[0], h_staged.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (dedup) CHECK(n_u == 2 && h_uniq[0] == 10 && h_uniq[1] == 25, "interior -1 dedup uniq={10,25}");
            CHECK(h_staged[1] == -1 && h_staged[4] == -1, "interior -1 stays -1");
            for (int idx : {0, 2, 3, 5}) {
                const int32_t sc = h_staged[static_cast<size_t>(idx)];
                const bool mapped_ok = (sc >= 0 && (sc >> 2) < n_u);
                CHECK(mapped_ok, "interior -1 valid cell mapped");
                if (mapped_ok) {
                    const int32_t orig_cell = h_sel[static_cast<size_t>(idx)];
                    CHECK(h_uniq[static_cast<size_t>(sc >> 2)] == (orig_cell >> 2) && (sc & 3) == (orig_cell & 3),
                          "interior -1 mapping matches original cell");
                }
            }
        }
    }

    // 3) Malformed inputs -> fail-closed: d_dedup_err != 0, n_unique=0, n_sel_staged=0, sel_staged=-1,
    //    and subsequent gather + attention runs safely without touching poisoned stage_buf.
    HostKvFixture hf;
    hf.alloc(4096, kvq::kFp16, 0);
    QueryScratch qs;
    qs.alloc(4, 4096 / kPool);
    qs.fill_queries(4, 0xABCu, st);
    int64_t* d_pos_chk = nullptr;
    CK(cudaMalloc(&d_pos_chk, sizeof(int64_t)));

    // mode: 0 = eager nodedup, 1 = eager dedup, 2 = graph nodedup, 3 = graph dedup.
    auto check_fail_closed = [&](const char* name, int mode, int T, int64_t pos_end, int32_t pool_cap,
                                 const std::vector<int32_t>& h_sel, const int32_t* h_nsel, uint32_t expect_mask) {
        const bool is_dedup = (mode == 1 || mode == 3);
        const bool is_graph = (mode == 2 || mode == 3);
        // Fill uniq_pools canary past pool_cap and poison stage_buf.
        std::vector<int32_t> canary(static_cast<size_t>(sf.st.stage_pool_cap), 0x12345678);
        CK(cudaMemcpyAsync(sf.st.uniq_pools[0], canary.data(), canary.size() * sizeof(int32_t),
                           cudaMemcpyHostToDevice, st));
        fill_bytes(sf.st.buf[0], 64 * kPool * rb, 0xA5, st);
        CK(cudaMemcpyAsync(d_sel, h_sel.data(), static_cast<size_t>(T) * kSelCap * sizeof(int32_t),
                           cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_nsel, h_nsel, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        const int64_t pos0_val = pos_end - int64_t(T);
        if (is_graph) set_i64_async(d_pos_chk, pos0_val, st);
        *sf.st.h_dedup_err = 0u;

        if (!is_graph) {
            if (is_dedup) {
                dsa_host_dedup_remap(d_sel, d_nsel, T, 4096, pos_end, pool_cap,
                                     sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                     sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st, true);
            } else {
                dsa_host_nodedup_remap(d_sel, d_nsel, T, 4096, pos_end, pool_cap,
                                       sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                       sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st);
            }
            // Run gather + attention immediately (as inside a captured graph without host branch).
            dsa_host_gather(hf.layer, sf.st.d_hot_valid_lo_trunk, pos0_val, T, sf.st.uniq_pools[0],
                            sf.st.n_unique[0], nullptr, sf.st.buf[0], rb, sf.st.d_dedup_err, st);
            DsaCache staged_c = hf.c;
            staged_c.latent = reinterpret_cast<uint16_t*>(sf.st.buf[0]);
            dsa_attention_v2(staged_c, qs.d_qabs, sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                             qs.d_o_host, T, kAttnScale, qs.d_work, 4, st);
        } else {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t gx = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            if (is_dedup) {
                dsa_host_dedup_remap_graph(d_sel, d_nsel, T, 4096, d_pos_chk, T, pool_cap,
                                           sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                           sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st, true);
            } else {
                dsa_host_nodedup_remap_graph(d_sel, d_nsel, T, 4096, d_pos_chk, T, pool_cap,
                                             sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                             sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st);
            }
            dsa_host_gather_graph(hf.layer, sf.st.d_hot_valid_lo_trunk, d_pos_chk, T, sf.st.uniq_pools[0],
                                  sf.st.n_unique[0], nullptr, sf.st.buf[0], rb, sf.st.d_dedup_err, st);
            DsaCache staged_c = hf.c;
            staged_c.latent = reinterpret_cast<uint16_t*>(sf.st.buf[0]);
            dsa_attention_v2(staged_c, qs.d_qabs, sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                             qs.d_o_host, T, kAttnScale, qs.d_work, 4, st);
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0));
            CK(cudaGraphDestroy(g));
            CK(cudaGraphLaunch(gx, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaGraphExecDestroy(gx));
        }
        CK(cudaStreamSynchronize(st));

        CHECK((*sf.st.h_dedup_err & expect_mask) != 0u, name);
        int32_t n_u = -1;
        int32_t out_nsel[4] = {-1, -1, -1, -1};
        std::vector<int32_t> out_sel(static_cast<size_t>(T) * kSelCap, 0);
        CK(cudaMemcpy(&n_u, sf.st.n_unique[0], sizeof(n_u), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(out_nsel, sf.st.n_sel_staged[0], static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(out_sel.data(), sf.st.sel_staged[0], out_sel.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK(n_u == 0, name);
        for (int t = 0; t < T; ++t) CHECK(out_nsel[t] == 0, name);
        bool all_neg1 = true;
        for (int32_t v : out_sel) { if (v != -1) { all_neg1 = false; break; } }
        CHECK(all_neg1, name);

        // Verify canary past pool_cap untouched and stage_buf untouched.
        std::vector<int32_t> post_canary(static_cast<size_t>(sf.st.stage_pool_cap));
        CK(cudaMemcpy(post_canary.data(), sf.st.uniq_pools[0], post_canary.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        bool canary_ok = true;
        for (int i = pool_cap; i < std::min(pool_cap + 64, sf.st.stage_pool_cap); ++i) {
            if (post_canary[static_cast<size_t>(i)] != 0x12345678) { canary_ok = false; break; }
        }
        CHECK(canary_ok, name);

        std::vector<uint8_t> post_stage(64 * kPool * rb);
        CK(cudaMemcpy(post_stage.data(), sf.st.buf[0], post_stage.size(), cudaMemcpyDeviceToHost));
        bool stage_untouched = true;
        for (uint8_t b : post_stage) { if (b != 0xA5) { stage_untouched = false; break; } }
        CHECK(stage_untouched, name);
    };

    const char* mode_names[4] = {"nodedup", "dedup", "graph_nodedup", "graph_dedup"};
    for (int mode = 0; mode < 4; ++mode) {
        char lbl[128];
        {
            std::vector<int32_t> s(kSelCap, -1);
            s[0] = 4096;   // == cap -> out of bounds
            int32_t ns[1] = {1};
            std::snprintf(lbl, sizeof(lbl), "bad_cell_cap_%s", mode_names[mode]);
            check_fail_closed(lbl, mode, 1, 4096, 64, s, ns, kDsaHostErrBadCell);
        }
        {
            std::vector<int32_t> s(kSelCap, 0);
            int32_t ns[1] = {kSelCap + 1};
            std::snprintf(lbl, sizeof(lbl), "bad_nsel_hi_%s", mode_names[mode]);
            check_fail_closed(lbl, mode, 1, 1024, 64, s, ns, kDsaHostErrBadNsel);
        }
        {
            std::vector<int32_t> s(kSelCap, 0);
            int32_t ns[1] = {-5};
            std::snprintf(lbl, sizeof(lbl), "bad_nsel_lo_%s", mode_names[mode]);
            check_fail_closed(lbl, mode, 1, 1024, 64, s, ns, kDsaHostErrBadNsel);
        }
        {
            std::vector<int32_t> s(kSelCap, -1);
            for (int p = 0; p < 32; ++p) for (int r = 0; r < 4; ++r) s[static_cast<size_t>(p * 4 + r)] = p * 4 + r;
            int32_t ns[1] = {128};
            std::snprintf(lbl, sizeof(lbl), "overflow_%s", mode_names[mode]);
            check_fail_closed(lbl, mode, 1, 1024, 16, s, ns, kDsaHostErrOverflow);
        }
        {
            // pos_end <= 0 with a non-negative cell must fail closed with kDsaHostErrBadCell.
            std::vector<int32_t> s(kSelCap, -1);
            s[0] = 0;
            int32_t ns[1] = {1};
            std::snprintf(lbl, sizeof(lbl), "pos_end_zero_%s", mode_names[mode]);
            check_fail_closed(lbl, mode, 1, 0, 64, s, ns, kDsaHostErrBadCell);
        }

        // Incomplete trailing pool boundary: pos_end % 4 in {1, 2, 3}.
        // Verify last valid cell (pos_end - 1) succeeds while keeping unused tail rows poisoned,
        // and first future cell (pos_end) fails closed both standalone and right after (pos_end - 1).
        for (int tail_rem : {1, 2, 3}) {
            const int64_t pos_end = 1024 + tail_rem;
            const bool is_dedup = (mode == 1 || mode == 3);
            const bool is_graph = (mode == 2 || mode == 3);

            // (a) Last valid cell (pos_end - 1): must succeed; gather must keep stage rows [tail_rem, 4) as 0xA5.
            {
                std::vector<int32_t> s(kSelCap, -1);
                s[0] = static_cast<int32_t>(pos_end - 1);
                int32_t ns[1] = {1};
                std::memset(hf.layer.host_latent_h + 1024 * rb, 0x3C, static_cast<size_t>(tail_rem) * static_cast<size_t>(rb));
                std::memset(hf.layer.host_latent_h + pos_end * rb, 0xFF, static_cast<size_t>(kPool - tail_rem) * static_cast<size_t>(rb));
                fill_bytes(sf.st.buf[0], 4 * kPool * rb, 0xA5, st);
                CK(cudaMemcpyAsync(d_sel, s.data(), kSelCap * sizeof(int32_t), cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(d_nsel, ns, sizeof(int32_t), cudaMemcpyHostToDevice, st));
                if (is_graph) set_i64_async(d_pos_chk, pos_end - 1, st);
                *sf.st.h_dedup_err = 0u;
                if (!is_graph) {
                    if (is_dedup) {
                        dsa_host_dedup_remap(d_sel, d_nsel, 1, 4096, pos_end, 64,
                                             sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                             sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st, true);
                    } else {
                        dsa_host_nodedup_remap(d_sel, d_nsel, 1, 4096, pos_end, 64,
                                               sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                               sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st);
                    }
                    dsa_host_gather(hf.layer, sf.st.d_hot_valid_lo_trunk, pos_end - 1, 1, sf.st.uniq_pools[0],
                                    sf.st.n_unique[0], nullptr, sf.st.buf[0], rb, sf.st.d_dedup_err, st);
                } else {
                    cudaGraph_t g = nullptr;
                    cudaGraphExec_t gx = nullptr;
                    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                    if (is_dedup) {
                        dsa_host_dedup_remap_graph(d_sel, d_nsel, 1, 4096, d_pos_chk, 1, 64,
                                                   sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                                   sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st, true);
                    } else {
                        dsa_host_nodedup_remap_graph(d_sel, d_nsel, 1, 4096, d_pos_chk, 1, 64,
                                                     sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                                     sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st);
                    }
                    dsa_host_gather_graph(hf.layer, sf.st.d_hot_valid_lo_trunk, d_pos_chk, 1, sf.st.uniq_pools[0],
                                          sf.st.n_unique[0], nullptr, sf.st.buf[0], rb, sf.st.d_dedup_err, st);
                    CK(cudaStreamEndCapture(st, &g));
                    CK(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0));
                    CK(cudaGraphDestroy(g));
                    CK(cudaGraphLaunch(gx, st));
                    CK(cudaStreamSynchronize(st));
                    CK(cudaGraphExecDestroy(gx));
                }
                CK(cudaStreamSynchronize(st));
                std::snprintf(lbl, sizeof(lbl), "tail_valid_rem%d_%s", tail_rem, mode_names[mode]);
                CHECK(*sf.st.h_dedup_err == 0u, lbl);
                int32_t n_u = -1, out_ns = -1, out_pid = -1, out_sc = -1;
                CK(cudaMemcpy(&n_u, sf.st.n_unique[0], sizeof(n_u), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&out_ns, sf.st.n_sel_staged[0], sizeof(out_ns), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&out_pid, sf.st.uniq_pools[0], sizeof(out_pid), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&out_sc, sf.st.sel_staged[0], sizeof(out_sc), cudaMemcpyDeviceToHost));
                CHECK(n_u == 1 && out_ns == 1 && out_pid == 256 && out_sc == (tail_rem - 1), lbl);
                std::vector<uint8_t> staged_pool(kPool * rb);
                CK(cudaMemcpy(staged_pool.data(), sf.st.buf[0], staged_pool.size(), cudaMemcpyDeviceToHost));
                bool valid_ok = true, poison_ok = true;
                for (int64_t bi = 0; bi < tail_rem * rb; ++bi) {
                    if (staged_pool[static_cast<size_t>(bi)] != 0x3C) { valid_ok = false; break; }
                }
                for (int64_t bi = tail_rem * rb; bi < kPool * rb; ++bi) {
                    if (staged_pool[static_cast<size_t>(bi)] != 0xA5) { poison_ok = false; break; }
                }
                CHECK(valid_ok && poison_ok, lbl);
            }

            // (b) First future cell (pos_end) standalone -> fail-closed.
            {
                std::vector<int32_t> s(kSelCap, -1);
                s[0] = static_cast<int32_t>(pos_end);
                int32_t ns[1] = {1};
                std::snprintf(lbl, sizeof(lbl), "tail_future_single_rem%d_%s", tail_rem, mode_names[mode]);
                check_fail_closed(lbl, mode, 1, pos_end, 64, s, ns, kDsaHostErrBadCell);
            }

            // (c) Last valid cell followed immediately by first future cell in the same incomplete pool -> fail-closed.
            {
                std::vector<int32_t> s(kSelCap, -1);
                s[0] = static_cast<int32_t>(pos_end - 1);
                s[1] = static_cast<int32_t>(pos_end);
                int32_t ns[1] = {2};
                std::snprintf(lbl, sizeof(lbl), "tail_future_pair_rem%d_%s", tail_rem, mode_names[mode]);
                check_fail_closed(lbl, mode, 1, pos_end, 64, s, ns, kDsaHostErrBadCell);
            }
        }
    }

    // 4) Direct standalone gather error guards (pid < 0, pos_end <= 0, 4*pid >= pos_end) for eager and graph variants.
    {
        auto check_gather_bad = [&](const char* lbl, bool is_graph, int32_t bad_pid, int64_t pos0_val, int T_app) {
            fill_bytes(sf.st.buf[0], 4 * kPool * rb, 0xA5, st);
            set_i32_async(sf.st.uniq_pools[0], bad_pid, st);
            set_i32_async(sf.st.n_unique[0], 1, st);
            if (is_graph) set_i64_async(d_pos_chk, pos0_val, st);
            *sf.st.h_dedup_err = 0u;
            if (!is_graph) {
                dsa_host_gather(hf.layer, sf.st.d_hot_valid_lo_trunk, pos0_val, T_app, sf.st.uniq_pools[0],
                                sf.st.n_unique[0], nullptr, sf.st.buf[0], rb, sf.st.d_dedup_err, st);
            } else {
                cudaGraph_t g = nullptr;
                cudaGraphExec_t gx = nullptr;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                dsa_host_gather_graph(hf.layer, sf.st.d_hot_valid_lo_trunk, d_pos_chk, T_app, sf.st.uniq_pools[0],
                                      sf.st.n_unique[0], nullptr, sf.st.buf[0], rb, sf.st.d_dedup_err, st);
                CK(cudaStreamEndCapture(st, &g));
                CK(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0));
                CK(cudaGraphDestroy(g));
                CK(cudaGraphLaunch(gx, st));
                CK(cudaStreamSynchronize(st));
                CK(cudaGraphExecDestroy(gx));
            }
            CK(cudaStreamSynchronize(st));
            CHECK((*sf.st.h_dedup_err & kDsaHostErrBadCell) != 0u, lbl);
            std::vector<uint8_t> post_stage(4 * kPool * rb);
            CK(cudaMemcpy(post_stage.data(), sf.st.buf[0], post_stage.size(), cudaMemcpyDeviceToHost));
            bool stage_untouched = true;
            for (uint8_t b : post_stage) { if (b != 0xA5) { stage_untouched = false; break; } }
            CHECK(stage_untouched, lbl);
        };
        for (bool is_graph : {false, true}) {
            check_gather_bad(is_graph ? "gather_graph_neg_pid" : "gather_neg_pid", is_graph, -1, 0, 1024);
            check_gather_bad(is_graph ? "gather_graph_pos_end_0" : "gather_pos_end_0", is_graph, 0, 0, 0);
            check_gather_bad(is_graph ? "gather_graph_pos_end_neg" : "gather_pos_end_neg", is_graph, 0, -4, 0);
            check_gather_bad(is_graph ? "gather_graph_pid_ge_end" : "gather_pid_ge_end", is_graph, 256, 0, 1024);
        }
    }

    cudaFree(d_pos_chk);
    cudaFree(d_sel);
    cudaFree(d_nsel);
}

void verify_graph_capture_and_load_modes(cudaStream_t st) {
    std::printf("[VERIFY] CUDA Graph capture/replay & load-mode parity...\n");
    constexpr int64_t ctx = 4096;
    constexpr int64_t max_pools = ctx / kPool;
    int64_t* d_pos = nullptr;
    CK(cudaMalloc(&d_pos, sizeof(int64_t)));

    QueryScratch qs;
    qs.alloc(4, max_pools);

    for (int qmode : {kvq::kFp16, kvq::kQ8, kvq::kQ4}) {
        const int64_t rb = kvq::row_bytes(qmode);
        GpuRefCache ref;
        HostKvFixture hf;
        StageFixture sf;
        ref.alloc(ctx, qmode);
        hf.alloc(ctx, qmode, 64);
        hf.set_hot_window(64);
        sf.alloc(rb, 4);

        const int64_t init_pos = 128;
        populate_both(ref, hf, qs, 0, init_pos, 0x801u + static_cast<uint32_t>(qmode), st);
        sf.set_hot_valid_lo(init_pos - 64, st);
        CK(cudaStreamSynchronize(st));

        // Capture decode graph for T = 3 on stream `st`.
        constexpr int T = 3;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        dsa_host_append_graph(hf.c, hf.layer, qs.d_key, qs.d_gate, qs.d_lat, qs.d_ape, d_pos, T, st);
        dsa_scores_graph_compact(hf.c, qs.d_iq, qs.d_w, d_pos, T, max_pools, qs.d_scores, st);
        dsa_select_graph(qs.d_scores, d_pos, T, max_pools, qs.d_sel, qs.d_nsel, st);
        dsa_host_dedup_remap_graph(qs.d_sel, qs.d_nsel, T, ctx, d_pos, T, sf.st.stage_pool_cap,
                                   sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                   sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st, true);
        dsa_host_gather_graph(hf.layer, sf.st.d_hot_valid_lo_trunk, d_pos, T, sf.st.uniq_pools[0],
                              sf.st.n_unique[0], nullptr, sf.st.buf[0], rb, sf.st.d_dedup_err, st,
                              DsaHostLoadMode::StreamCs);
        DsaCache staged_c = hf.c;
        staged_c.latent = reinterpret_cast<uint16_t*>(sf.st.buf[0]);
        dsa_attention_v2(staged_c, qs.d_qabs, sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                         qs.d_o_host, T, kAttnScale, qs.d_work, 4, st);
        CK(cudaStreamEndCapture(st, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CK(cudaGraphDestroy(graph));

        // Replay 16 steps across hot_ring wrap and dynamic d_hot_valid_lo invalidation.
        int64_t pos = init_pos;
        for (int step = 0; step < 16; ++step) {
            if (step == 8 || step == 11) {
                // Simulate restore invalidation mid-replay (both 4-aligned at step 8 and non-4-aligned at step 11),
                // then poison all prior hot_ring slots [old, valid_lo) so any read below valid_lo fails parity.
                sf.set_hot_valid_lo(pos, st);
                fill_bytes(hf.layer.hot_ring, static_cast<size_t>(hf.layer.hot_cap) * static_cast<size_t>(rb), 0xEE, st);
            }
            synth_append_inputs_kernel<<<T, 128, 0, st>>>(qs.d_key, qs.d_gate, qs.d_lat, pos, T,
                                                          0x900u + static_cast<uint32_t>(step));
            qs.fill_queries(T, 0xA00u + static_cast<uint32_t>(step), st);
            set_i64_async(d_pos, pos, st);
            *sf.st.h_dedup_err = 0u;
            CK(cudaGraphLaunch(exec, st));

            // Eager GPU reference on the exact same inputs.
            dsa_append(ref.c, qs.d_key, qs.d_gate, qs.d_lat, qs.d_ape, pos, T, st);
            dsa_scores_compact(ref.c, qs.d_iq, qs.d_w, pos, T, max_pools, qs.d_scores, st);
            dsa_select(qs.d_scores, pos, T, max_pools, qs.d_sel, qs.d_nsel, st);
            dsa_attention_v2(ref.c, qs.d_qabs, qs.d_sel, qs.d_nsel, qs.d_o_ref, T, kAttnScale, qs.d_work, 4, st);
            CK(cudaStreamSynchronize(st));

            char label[96];
            std::snprintf(label, sizeof(label), "graph_replay q=%s step=%d", kvq::name(qmode), step);
            CHECK(*sf.st.h_dedup_err == 0u, label);
            compare_o_lat_bitwise(qs.d_o_ref, qs.d_o_host, T, label);
            pos += T;
        }
        CK(cudaGraphExecDestroy(exec));

        // Load mode parity (StreamCs vs Default vs GlobalCg).
        hf.set_hot_window(0);
        for (DsaHostLoadMode lm : {DsaHostLoadMode::StreamCs, DsaHostLoadMode::Default, DsaHostLoadMode::GlobalCg}) {
            *sf.st.h_dedup_err = 0u;
            run_host_baseline_attention(hf.c, hf.layer, sf, qs.d_qabs, qs.d_sel, qs.d_nsel,
                                        qs.d_o_host, qs.d_work, pos - T, T, true, lm, 4, st);
            CK(cudaStreamSynchronize(st));
            char label[96];
            std::snprintf(label, sizeof(label), "load_mode=%d q=%s", static_cast<int>(lm), kvq::name(qmode));
            CHECK(*sf.st.h_dedup_err == 0u, label);
            compare_o_lat_bitwise(qs.d_o_ref, qs.d_o_host, T, label);
        }
    }

    cudaFree(d_pos);
}

void run_bench_gather(int64_t bench_ctx, int iters, cudaStream_t st) {
    std::printf("\n[BENCH] Host-pinned UVA Gather Bandwidth & Dedup Latency Benchmark\n");
    std::printf("Config: min_ctx=%lld (slab >= 512 MiB, hot_cap=0, disjoint per-mode slices, "
                "256 MiB L2 flush, 3-round cyclic mode order), iters=%d\n\n",
                static_cast<long long>(bench_ctx), iters);

    const int quants[] = {kvq::kFp16, kvq::kQ8, kvq::kQ4};
    const int nus[] = {513, 650, 2052};
    struct LoadEntry { DsaHostLoadMode mode; const char* name; };
    const LoadEntry loads[3] = {
        {DsaHostLoadMode::Default,  "uint4"},
        {DsaHostLoadMode::StreamCs, "__ldcs"},
        {DsaHostLoadMode::GlobalCg, "__ldcg"},
    };

    int32_t* d_n_unique = nullptr;
    uint32_t* h_bench_err = nullptr;
    uint32_t* d_bench_err = nullptr;
    uint8_t* d_l2_flush = nullptr;
    constexpr size_t kL2FlushBytes = 256ull * 1024ull * 1024ull;   // > 2.5x large GPU L2 for full eviction
    CK(cudaMalloc(&d_n_unique, sizeof(int32_t)));
    CK(cudaHostAlloc(&h_bench_err, sizeof(uint32_t), cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&d_bench_err, h_bench_err, 0));
    *h_bench_err = 0u;
    CK(cudaMalloc(&d_l2_flush, kL2FlushBytes));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    uint32_t flush_tag = 1u;
    std::printf("%-6s %-7s %-8s %6s %10s %10s %10s %10s\n",
                "quant", "n_u", "load", "iters", "MiB/layer", "us/layer", "12L_ms", "GB/s");
    constexpr size_t kMinSlabBytes = 512ull * 1024ull * 1024ull;   // >= 512 MiB host slab
    for (int qmode : quants) {
        const int64_t rb = kvq::row_bytes(qmode);
        const int64_t min_rows = static_cast<int64_t>((kMinSlabBytes + static_cast<size_t>(rb) - 1) / static_cast<size_t>(rb));
        const int64_t slab_rows = ((std::max(bench_ctx, min_rows) + kPool - 1) / kPool) * kPool;
        const int64_t slab_pools = slab_rows / kPool;
        const size_t lat_bytes = static_cast<size_t>(slab_rows) * static_cast<size_t>(rb);

        uint8_t* h_lat = nullptr;
        uint8_t* d_lat = nullptr;
        uint8_t* d_stage = nullptr;
        int32_t* d_pool_slices = nullptr;
        CK(cudaHostAlloc(&h_lat, lat_bytes, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&d_lat, h_lat, 0));
        // Touch pages on host so OS commits physical frames before timing.
        for (size_t off = 0; off < lat_bytes; off += 4096) h_lat[off] = static_cast<uint8_t>((off >> 12) & 0xFFu);
        CK(cudaMalloc(&d_stage, static_cast<size_t>(DsaHostStage::kPfMaxPools) * kPool * static_cast<size_t>(rb)));
        CK(cudaMalloc(&d_pool_slices, static_cast<size_t>(slab_pools) * sizeof(int32_t)));

        DsaHostLayer layer{};
        layer.host_latent_h = h_lat;
        layer.host_latent_d = d_lat;
        layer.hot_ring = nullptr;
        layer.hot_cap = 0;

        for (int n_u : nus) {
            const int n_slices = std::max(1, static_cast<int>(slab_pools / n_u));
            std::mt19937 rng(0x5E1Du + static_cast<uint32_t>(n_u) + static_cast<uint32_t>(qmode * 97));
            std::vector<int32_t> perm(static_cast<size_t>(slab_pools));
            std::iota(perm.begin(), perm.end(), 0);
            std::shuffle(perm.begin(), perm.end(), rng);
            // Sort each disjoint slice of n_u pools ascending (matching sorted dedup output).
            for (int s = 0; s < n_slices; ++s) {
                std::sort(perm.begin() + static_cast<ptrdiff_t>(s) * n_u,
                          perm.begin() + static_cast<ptrdiff_t>(s + 1) * n_u);
            }
            CK(cudaMemcpyAsync(d_pool_slices, perm.data(), static_cast<size_t>(n_slices) * static_cast<size_t>(n_u) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_n_unique, &n_u, sizeof(n_u), cudaMemcpyHostToDevice, st));
            CK(cudaStreamSynchronize(st));

            const double bytes_per_launch = static_cast<double>(n_u) * static_cast<double>(kPool * rb);
            const double mib_per_launch = bytes_per_launch / (1024.0 * 1024.0);
            // Reserve warmup slices [0, warmup) and split remaining slices into 3 completely disjoint mode ranges.
            const int warmup = std::min(6, std::max(1, n_slices / 8));
            const int avail = std::max(3, n_slices - warmup);
            const int per_mode_slices = std::max(1, avail / 3);
            const int total_timed = std::min(std::max(1, iters), per_mode_slices);

            double total_ms[3] = {0.0, 0.0, 0.0};
            int total_cnt[3] = {0, 0, 0};
            int slice_cursor[3] = {0, 0, 0};

            // 3 cyclic rounds rotating mode order: (0,1,2), (1,2,0), (2,0,1).
            for (int round = 0; round < 3; ++round) {
                const int round_chunk = total_timed / 3 + (round < (total_timed % 3) ? 1 : 0);
                if (round_chunk <= 0) continue;
                for (int ord = 0; ord < 3; ++ord) {
                    const int m = (round + ord) % 3;
                    const int part_base = warmup + m * per_mode_slices;
                    const int start_off = slice_cursor[m];
                    slice_cursor[m] += round_chunk;

                    // Warm clocks on separate warmup slices, then flush L2 (256 MiB) before timing cold slices.
                    for (int w = 0; w < warmup; ++w) {
                        dsa_host_gather(layer, nullptr, slab_rows, 0,
                                        d_pool_slices + static_cast<size_t>(w % n_slices) * static_cast<size_t>(n_u),
                                        d_n_unique, nullptr, d_stage, rb, d_bench_err, st, loads[m].mode);
                    }
                    flush_l2(d_l2_flush, kL2FlushBytes, flush_tag++, st);
                    CK(cudaStreamSynchronize(st));
                    *h_bench_err = 0u;

                    CK(cudaEventRecord(ev0, st));
                    for (int it = 0; it < round_chunk; ++it) {
                        const int s_idx = (part_base + start_off + it) % n_slices;
                        dsa_host_gather(layer, nullptr, slab_rows, 0,
                                        d_pool_slices + static_cast<size_t>(s_idx) * static_cast<size_t>(n_u),
                                        d_n_unique, nullptr, d_stage, rb, d_bench_err, st, loads[m].mode);
                    }
                    CK(cudaEventRecord(ev1, st));
                    CK(cudaEventSynchronize(ev1));
                    if (*h_bench_err != 0u) {
                        std::fprintf(stderr, "FATAL: gather bench %s n_u=%d %s reported err=0x%x\n",
                                     kvq::name(qmode), n_u, loads[m].name, *h_bench_err);
                        std::exit(5);
                    }
                    float ms = 0.0f;
                    CK(cudaEventElapsedTime(&ms, ev0, ev1));
                    total_ms[m] += static_cast<double>(ms);
                    total_cnt[m] += round_chunk;
                }
            }

            for (int m = 0; m < 3; ++m) {
                const double us_per = (total_ms[m] * 1000.0) / static_cast<double>(total_cnt[m]);
                const double ms_12 = us_per * 12.0 / 1000.0;
                const double gbps = bytes_per_launch / (us_per * 1e3);
                std::printf("%-6s %-7d %-8s %6d %10.2f %10.1f %10.3f %10.2f\n",
                            kvq::name(qmode), n_u, loads[m].name, total_cnt[m], mib_per_launch, us_per, ms_12, gbps);
            }
        }
        cudaFree(d_pool_slices);
        cudaFree(d_stage);
        cudaFreeHost(h_lat);
    }

    const int64_t max_pools = bench_ctx / kPool;
    assert(max_pools >= DsaHostStage::kDecMaxPools);

    // Deterministic permutation of [0, max_pools) for collision-free dedup sample construction across any valid bench_ctx.
    std::vector<int32_t> pool_perm(static_cast<size_t>(max_pools));
    std::iota(pool_perm.begin(), pool_perm.end(), 0);
    std::mt19937 dedup_rng(0xD3D0u + static_cast<uint32_t>(max_pools));
    for (int i = 0; i < DsaHostStage::kDecMaxPools; ++i) {
        std::uniform_int_distribution<int64_t> dist(i, max_pools - 1);
        std::swap(pool_perm[static_cast<size_t>(i)], pool_perm[static_cast<size_t>(dist(dedup_rng))]);
    }

    // Dedup kernel timing (sorted vs unsorted vs nodedup) for T=1 (513), T=3 (650), T=4 (2052).
    std::printf("\n[BENCH] Dedup/Remap Kernel Latency:\n");
    std::printf("%-14s %-4s %-7s %10s %10s\n", "mode", "T", "n_u", "us/layer", "12L_us");
    StageFixture sf;
    sf.alloc(kvq::row_bytes(kvq::kFp16), 4);
    int32_t* d_sel = nullptr;
    int32_t* d_nsel = nullptr;
    CK(cudaMalloc(&d_sel, 4 * kSelCap * sizeof(int32_t)));
    CK(cudaMalloc(&d_nsel, 4 * sizeof(int32_t)));

    struct DedupCase { int T; int target_nu; };
    const DedupCase dcases[] = {{1, 513}, {3, 650}, {4, 2052}};
    for (const DedupCase& dc : dcases) {
        std::vector<int32_t> h_sel(static_cast<size_t>(dc.T) * kSelCap, -1);
        int32_t h_nsel[4] = {kSelCap, kSelCap, kSelCap, kSelCap};
        // Construct realistic overlapping or disjoint pool selections matching target_nu exactly.
        const int extra_per_t = dc.T > 1 ? (dc.target_nu - 513) / (dc.T - 1) : 0;
        for (int t = 0; t < dc.T; ++t) {
            int32_t* row = h_sel.data() + static_cast<size_t>(t) * kSelCap;
            const int base_shift = (t == dc.T - 1 && dc.T > 1) ? (dc.target_nu - 513) : (t * extra_per_t);
            for (int k = 0; k < kTopPools; ++k) {
                const int32_t pid = pool_perm[static_cast<size_t>(base_shift + k)];
                for (int r = 0; r < 4; ++r) row[k * 4 + r] = pid * 4 + r;
            }
            const int32_t tail_pid = pool_perm[static_cast<size_t>(base_shift + kTopPools)];
            for (int r = 0; r < 3; ++r) row[kTopPools * 4 + r] = tail_pid * 4 + r;
        }
        CK(cudaMemcpyAsync(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_nsel, h_nsel, static_cast<size_t>(dc.T) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));

        auto time_dedup = [&](const char* name, int kind) {
            *sf.st.h_dedup_err = 0u;
            for (int w = 0; w < 20; ++w) {
                if (kind == 0)
                    dsa_host_dedup_remap(d_sel, d_nsel, dc.T, bench_ctx, bench_ctx, sf.st.stage_pool_cap,
                                         sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                         sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st, true);
                else if (kind == 1)
                    dsa_host_dedup_remap(d_sel, d_nsel, dc.T, bench_ctx, bench_ctx, sf.st.stage_pool_cap,
                                         sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                         sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st, false);
                else
                    dsa_host_nodedup_remap(d_sel, d_nsel, dc.T, bench_ctx, bench_ctx, sf.st.stage_pool_cap,
                                           sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                           sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st);
            }
            CK(cudaStreamSynchronize(st));
            if (*sf.st.h_dedup_err != 0u) {
                std::fprintf(stderr, "FATAL: dedup bench %s T=%d reported err=0x%x\n", name, dc.T, *sf.st.h_dedup_err);
                std::exit(5);
            }
            int32_t actual_nu = 0;
            CK(cudaMemcpy(&actual_nu, sf.st.n_unique[0], sizeof(actual_nu), cudaMemcpyDeviceToHost));
            const int32_t expected_nu = (kind == 2) ? (dc.T * (kTopPools + 1)) : dc.target_nu;
            if (actual_nu != expected_nu) {
                std::fprintf(stderr, "FATAL: dedup bench %s T=%d actual_nu=%d != expected=%d\n",
                             name, dc.T, actual_nu, expected_nu);
                std::exit(5);
            }
            const int d_iters = 400;
            CK(cudaEventRecord(ev0, st));
            for (int it = 0; it < d_iters; ++it) {
                if (kind == 0)
                    dsa_host_dedup_remap(d_sel, d_nsel, dc.T, bench_ctx, bench_ctx, sf.st.stage_pool_cap,
                                         sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                         sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st, true);
                else if (kind == 1)
                    dsa_host_dedup_remap(d_sel, d_nsel, dc.T, bench_ctx, bench_ctx, sf.st.stage_pool_cap,
                                         sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                         sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st, false);
                else
                    dsa_host_nodedup_remap(d_sel, d_nsel, dc.T, bench_ctx, bench_ctx, sf.st.stage_pool_cap,
                                           sf.st.sel_staged[0], sf.st.n_sel_staged[0],
                                           sf.st.uniq_pools[0], sf.st.n_unique[0], sf.st.d_dedup_err, st);
            }
            CK(cudaEventRecord(ev1, st));
            CK(cudaEventSynchronize(ev1));
            if (*sf.st.h_dedup_err != 0u) {
                std::fprintf(stderr, "FATAL: dedup bench %s T=%d reported err=0x%x after timed loop\n",
                             name, dc.T, *sf.st.h_dedup_err);
                std::exit(5);
            }
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            const double us_per = (static_cast<double>(ms) * 1000.0) / static_cast<double>(d_iters);
            std::printf("%-14s %-4d %-7d %10.2f %10.1f\n", name, dc.T, actual_nu, us_per, us_per * 12.0);
        };
        time_dedup("dedup_sorted", 0);
        time_dedup("dedup_unsorted", 1);
        time_dedup("nodedup", 2);
    }

    cudaFree(d_sel);
    cudaFree(d_nsel);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_l2_flush);
    cudaFreeHost(h_bench_err);
    cudaFree(d_n_unique);
}

bool parse_strict_i64(const char* s, int64_t& out) {
    if (!s || *s == '\0') return false;
    const char* p = s;
    if (*p == '-') ++p;
    if (*p < '0' || *p > '9') return false;
    for (const char* q = p; *q != '\0'; ++q) {
        if (*q < '0' || *q > '9') return false;
    }
    errno = 0;
    char* end = nullptr;
    const long long val = std::strtoll(s, &end, 10);
    if (errno == ERANGE || end == s || *end != '\0') return false;
    out = static_cast<int64_t>(val);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    constexpr int64_t kMinBenchCtx = int64_t(DsaHostStage::kDecMaxPools) * kPool;   // 2052 * 4 = 8208
    constexpr int64_t kMaxBenchCtx = int64_t(DsaHostStage::kMaxHostContext);        // 524288
    constexpr int64_t kMinBenchIters = 1;
    constexpr int64_t kMaxBenchIters = 100000;

    bool do_run = false;
    bool do_verify = false;
    bool do_bench = false;
    int dev_id = 0;
    const char* expect_name = nullptr;
    int64_t bench_ctx = 262144;
    int bench_iters = 80;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--run") == 0) {
            do_run = true;
        } else if (std::strcmp(argv[i], "--verify") == 0) {
            do_verify = true;
        } else if (std::strcmp(argv[i], "--bench-gather") == 0) {
            do_bench = true;
        } else if (std::strcmp(argv[i], "--device") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for --device\n");
                return 2;
            }
            const char* val = argv[++i];
            int64_t parsed = 0;
            if (!parse_strict_i64(val, parsed) || parsed < 0 || parsed > 1024) {
                std::fprintf(stderr, "Invalid --device \"%s\": expected integer in [0, 1024]\n", val);
                return 2;
            }
            dev_id = static_cast<int>(parsed);
        } else if (std::strcmp(argv[i], "--expect-name") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for --expect-name\n");
                return 2;
            }
            expect_name = argv[++i];
        } else if (std::strcmp(argv[i], "--bench-ctx") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for --bench-ctx\n");
                return 2;
            }
            const char* val = argv[++i];
            int64_t parsed = 0;
            if (!parse_strict_i64(val, parsed) || parsed < kMinBenchCtx || parsed > kMaxBenchCtx || (parsed % kPool) != 0) {
                std::fprintf(stderr,
                             "Invalid --bench-ctx \"%s\": expected integer multiple of %d in [%lld, %lld]\n",
                             val, kPool, static_cast<long long>(kMinBenchCtx), static_cast<long long>(kMaxBenchCtx));
                return 2;
            }
            bench_ctx = parsed;
        } else if (std::strcmp(argv[i], "--bench-iters") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for --bench-iters\n");
                return 2;
            }
            const char* val = argv[++i];
            int64_t parsed = 0;
            if (!parse_strict_i64(val, parsed) || parsed < kMinBenchIters || parsed > kMaxBenchIters) {
                std::fprintf(stderr, "Invalid --bench-iters \"%s\": expected integer in [%lld, %lld]\n",
                             val, static_cast<long long>(kMinBenchIters), static_cast<long long>(kMaxBenchIters));
                return 2;
            }
            bench_iters = static_cast<int>(parsed);
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    if (!do_run) {
        std::fprintf(stderr,
                     "GPU permission required. Usage:\n"
                     "  %s --run --verify [--device 0] [--expect-name \"5090\"]\n"
                     "  %s --run --bench-gather [--device 0] [--expect-name \"5090\"] [--bench-ctx 262144] [--bench-iters 80]\n"
                     "  %s --run [--device 0] [--expect-name \"5090\"]\n",
                     argv[0], argv[0], argv[0]);
        return 2;
    }
    if (!do_verify && !do_bench) {
        do_verify = true;
        do_bench = true;
    }

    int dev_count = 0;
    CK(cudaGetDeviceCount(&dev_count));
    if (dev_id < 0 || dev_id >= dev_count) {
        std::fprintf(stderr, "FATAL: --device %d out of range (visible devices: %d)\n", dev_id, dev_count);
        return 1;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev_id));
    int can_map = 0, uva = 0;
    CK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev_id));
    CK(cudaDeviceGetAttribute(&uva, cudaDevAttrUnifiedAddressing, dev_id));
    std::printf("Device[%d]: %s (sm_%d%d, pci=%04x:%02x:%02x, canMapHost=%d, uva=%d)\n",
                dev_id, prop.name, prop.major, prop.minor,
                prop.pciDomainID, prop.pciBusID, prop.pciDeviceID, can_map, uva);
    if (expect_name && std::strstr(prop.name, expect_name) == nullptr) {
        std::fprintf(stderr, "FATAL: device %d name \"%s\" does not contain expected substring \"%s\"\n",
                     dev_id, prop.name, expect_name);
        return 1;
    }
    if (!can_map || !uva) {
        std::fprintf(stderr, "FATAL: device %d lacks mapped host memory (canMap=%d, uva=%d)\n", dev_id, can_map, uva);
        return 4;
    }
    CK(cudaSetDevice(dev_id));
    CK(cudaSetDeviceFlags(cudaDeviceMapHost));
    CK(cudaFree(nullptr));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    if (do_verify) {
        verify_parity_matrix(st);
        verify_whot64_t256_and_ring_wrap(st);
        verify_incomplete_tail_poison(st);
        verify_dedup_2052_and_malformed_inputs(st);
        verify_graph_capture_and_load_modes(st);
        if (g_fail == 0) {
            std::printf("[VERIFY] PASS (%d checks)\n", g_pass);
        } else {
            std::fprintf(stderr, "[VERIFY] FAIL (%d failed, %d passed)\n", g_fail, g_pass);
        }
    }

    if (do_bench && g_fail == 0) {
        run_bench_gather(bench_ctx, bench_iters, st);
    }

    CK(cudaStreamDestroy(st));
    return g_fail == 0 ? 0 : 1;
}
