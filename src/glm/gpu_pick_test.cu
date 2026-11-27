// W8-GPUSAMP GPU test (GPU window only; no model, a few seconds on the 5090): the kernels of gpu_pick.cuh against
//  * argmax_p_kernel (copied verbatim from engine.cu, the production draft pick): id and p bit for bit;
//  * the host order of serve_protocol.hpp distribution() (std::partial_sort, score desc / id asc): the 64 ids and the
//    value bits, the argmax == std::max_element, the non-finite flag;
// and their device time (cudaEvent, 200 repetitions, the median).  Built with -use_fast_math like strata_glm_gpu.
//   strata-glm-gpu-pick-test [device]     exit 0 = all identical
#include "gpu_pick.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace strata::glm::gpupick;

// ---- engine.cu (0017a8cc) lines 140-178, unchanged
struct DraftPick { int32_t id; float p; };
__global__ void __launch_bounds__(1024) argmax_p_kernel(const float* __restrict__ v, int n, DraftPick* out) {
    __shared__ float smax[1024];
    __shared__ int sidx[1024];
    __shared__ double ssum[1024];
    const int t = threadIdx.x;
    float m = -INFINITY;
    int mi = 0x7fffffff;
    for (int i = t; i < n; i += blockDim.x) {
        const float x = v[i];
        if (x > m) { m = x; mi = i; }                    // i grows per thread: the first max of this thread's stride
    }
    smax[t] = m;
    sidx[t] = mi;
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h >>= 1) {
        if (t < h) {
            const float a = smax[t + h];
            const int ai = sidx[t + h];
            if (a > smax[t] || (a == smax[t] && ai < sidx[t])) { smax[t] = a; sidx[t] = ai; }
        }
        __syncthreads();
    }
    const float mx = smax[0];
    double z = 0;
    for (int i = t; i < n; i += blockDim.x) z += (double) expf(v[i] - mx);   // float exp (FP64 is 1/64 rate here)
    ssum[t] = z;
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h >>= 1) {
        if (t < h) ssum[t] += ssum[t + h];
        __syncthreads();
    }
    if (t == 0) { out->id = sidx[0]; out->p = (float) (1.0 / ssum[0]); }
}

static int failures = 0;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s: %s\n", #x, cudaGetErrorString(e_)); return 2; } } while (0)
static void check(bool ok, const char* what, int row) { if (!ok) { ++failures; std::printf("FAIL %s (row %d)\n", what, row); } }
static uint32_t bits(float x) { uint32_t b; std::memcpy(&b, &x, 4); return b; }

static std::vector<float> make_row(std::mt19937& g, int n, int kind) {
    std::vector<float> r(n);
    std::normal_distribution<float> nd(0.f, 3.f);
    for (auto& x : r) x = nd(g);
    if (kind == 1) for (auto& x : r) x = std::round(x * 2.f) / 2.f;
    if (kind == 2) { for (int i = 0; i < n; i += 7) r[i] = (i & 1) ? -0.0f : 0.0f; }
    if (kind == 3) { for (auto& x : r) x = -50.f + nd(g) * 0.01f; r[n / 3] = 12.f; r[n - 1] = 12.f; }
    if (kind == 4) { for (auto& x : r) x = 0.0f; for (int i = 0; i < n; i += 3) r[i] = -0.0f; }
    if (kind == 5) { for (auto& x : r) x = nd(g) * 30.f; }
    if (kind == 6) { for (auto& x : r) x = -1.f + nd(g) * 0.001f; for (int i = 0; i < 100; ++i) r[(size_t) i * 997] = (i & 1 ? -1.f : 1.f) * 1e-40f * float(1 + i % 3); }
    if (kind == 7) { for (auto& x : r) x = -INFINITY; }
    if (kind == 8) { r[5] = std::numeric_limits<float>::quiet_NaN(); }
    if (kind == 9) { r[0] = std::numeric_limits<float>::quiet_NaN(); r[77777] = INFINITY; }
    return r;
}

int main(int argc, char** argv) {
    int dev = argc > 1 ? std::atoi(argv[1]) : -1, count = 0;
    CK(cudaGetDeviceCount(&count));
    for (int d = 0; dev < 0 && d < count; ++d) {          // as serve: the first device with compute capability >= 12
        cudaDeviceProp p{}; CK(cudaGetDeviceProperties(&p, d));
        if (p.major >= 12) dev = d;
    }
    if (dev < 0) { std::printf("no device with compute capability >= 12\n"); return 2; }
    CK(cudaSetDevice(dev));
    { cudaDeviceProp p{}; CK(cudaGetDeviceProperties(&p, dev)); std::printf("device %d: %s\n", dev, p.name); }
    const int n = 154880, R = 3;
    float* d_v; CK(cudaMalloc(&d_v, sizeof(float) * n * R));
    uint64_t* cand; CK(cudaMalloc(&cand, sizeof(uint64_t) * kSort * R));
    int32_t* bad; CK(cudaMalloc(&bad, sizeof(int32_t) * kChunks * R));
    RowPick* h_out; CK(cudaHostAlloc((void**) &h_out, sizeof(RowPick) * R, cudaHostAllocMapped));
    RowPick* d_out; CK(cudaHostGetDevicePointer((void**) &d_out, h_out, 0));
    DraftPick* h_p; CK(cudaHostAlloc((void**) &h_p, sizeof(DraftPick) * 2, cudaHostAllocMapped));
    DraftPick* d_p; CK(cudaHostGetDevicePointer((void**) &d_p, h_p, 0));
    ArgPart *part, *best; double* lane;
    CK(cudaMalloc(&part, sizeof(ArgPart) * kArgBlocks)); CK(cudaMalloc(&best, sizeof(ArgPart))); CK(cudaMalloc(&lane, sizeof(double) * kLanes));
    cudaStream_t s; CK(cudaStreamCreate(&s));
    std::mt19937 g(20261117);
    int rows = 0;
    for (int kind = 0; kind <= 9; ++kind)
        for (int rep = 0; rep < 4; ++rep, ++rows) {
            std::vector<float> all;
            for (int r = 0; r < R; ++r) { auto x = make_row(g, n, r == 0 ? kind : (kind + r) % 7); all.insert(all.end(), x.begin(), x.end()); }
            CK(cudaMemcpy(d_v, all.data(), sizeof(float) * n * R, cudaMemcpyHostToDevice));
            // draft pick: row 0
            argmax_p_kernel<<<1, 1024, 0, s>>>(d_v, n, d_p);
            CK(draft_pick_wide(d_v, n, part, lane, best, (DraftPickOut*) (d_p + 1), s));
            CK(cudaStreamSynchronize(s));
            check(h_p[0].id == h_p[1].id && bits(h_p[0].p) == bits(h_p[1].p), "draft_pick_wide == argmax_p_kernel", rows);
            // row pick: all R rows
            CK(row_pick(d_v, n, R, cand, bad, d_out, s));
            CK(cudaStreamSynchronize(s));
            for (int r = 0; r < R; ++r) {
                const float* x = all.data() + (size_t) r * n;
                bool nf = false;
                for (int i = 0; i < n; ++i) nf = nf || !std::isfinite(x[i]);
                check((h_out[r].nonfinite != 0) == nf, "non-finite flag", rows);
                if (nf) continue;
                std::vector<int32_t> order(n); std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin() + kTop, order.end(), [&](int32_t a, int32_t b) {
                    return x[a] == x[b] ? a < b : x[a] > x[b];
                });
                bool same = h_out[r].argmax == (int32_t) (std::max_element(x, x + n) - x);
                for (int j = 0; same && j < kTop; ++j)
                    same = h_out[r].ids[j] == order[j] && bits(h_out[r].vals[j]) == bits(x[order[j]]);
                check(same, "row_pick == partial_sort order / max_element", rows);
            }
        }
    // timing (device, events): the old 1-CTA draft pick, the wide one, row_pick for T = 1, 2, 3
    auto time_it = [&](auto&& launch) {
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        std::vector<float> ms;
        for (int i = 0; i < 200; ++i) {
            cudaEventRecord(a, s); launch(); cudaEventRecord(b, s); cudaEventSynchronize(b);
            float t = 0; cudaEventElapsedTime(&t, a, b); ms.push_back(t * 1000.f);
        }
        std::sort(ms.begin(), ms.end());
        cudaEventDestroy(a); cudaEventDestroy(b);
        return ms[ms.size() / 2];
    };
    const float t_old = time_it([&] { argmax_p_kernel<<<1, 1024, 0, s>>>(d_v, n, d_p); });
    const float t_wide = time_it([&] { draft_pick_wide(d_v, n, part, lane, best, (DraftPickOut*) (d_p + 1), s); });
    float t_rows[4] = {0, 0, 0, 0};
    for (int T = 1; T <= 3; ++T) t_rows[T] = time_it([&] { row_pick(d_v, n, T, cand, bad, d_out, s); });
    std::printf("gpu_pick_test: %s (%d row sets x %d rows)\n", failures ? "FAILED" : "OK", rows, R);
    std::printf("timing_us_median argmax_p_kernel=%.1f draft_pick_wide=%.1f row_pick_T1=%.1f row_pick_T2=%.1f row_pick_T3=%.1f\n",
                t_old, t_wide, t_rows[1], t_rows[2], t_rows[3]);
    return failures ? 1 : 0;
}
