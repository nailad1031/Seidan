// W8-SMALL: the opt-in small kernels against the production kernels, bitwise, on the GPU (no model, no engine).
//
//   strata-glm-small-kernels-test [--iters N]
//
// kernels.cu is compiled into this file (same -use_fast_math as strata_glm_gpu), so router_select_kernel and
// kda_recurrence_reg_kernel are the production source; argmax_p_kernel is engine.cu's text, copied below verbatim
// (engine.cu is not linkable on its own).  Checks: router ids / weights, KDA o / state / state0 / state1, argmax (id,
// p) - every value compared as bits.  Then a timing per pair (cudaEvent, N launches each, after a warm-up).
// rc 0 = every comparison equal; 1 = a difference (printed); 2 = a CUDA error.
#include "kernels.cu"
#include "moe_chain.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace sg = strata::glm;
using sg::kExperts;
using sg::kExpertsUsed;
using sg::kKdaDim;
using sg::kKdaHeads;

namespace {

// ---- engine.cu:144-176 (0017a8cc), verbatim ------------------------------------------------------------------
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
// ---------------------------------------------------------------------------------------------------------------

int g_fail = 0;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

template <class T> T* dev(size_t n) { T* p = nullptr; CK(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T))); return p; }
template <class T> void up(T* d, const std::vector<T>& h) { CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h;
}
template <class T> bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}
void report(const char* what, const std::string& cas, bool ok) {
    std::printf("%-8s %-34s %s\n", what, cas.c_str(), ok ? "bitwise equal" : "DIFFERENT");
    if (!ok) ++g_fail;
}

float timed(const std::function<void()>& f, int iters) {
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int i = 0; i < 20; ++i) f();
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) f();
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return ms * 1000.0f / iters;   // us per launch (back to back: throughput-ish, includes launch gaps)
}

// ---- router -----------------------------------------------------------------------------------------------------
void router_case(const std::string& name, const std::vector<float>& logits, const std::vector<float>& bias, int T) {
    float* dl = dev<float>(logits.size()); float* db = dev<float>(bias.size());
    up(dl, logits); up(db, bias);
    int32_t* i0 = dev<int32_t>((size_t) T * kExpertsUsed); int32_t* i1 = dev<int32_t>((size_t) T * kExpertsUsed);
    float* w0 = dev<float>((size_t) T * kExpertsUsed); float* w1 = dev<float>((size_t) T * kExpertsUsed);
    CK(cudaMemset(i0, 0x55, T * kExpertsUsed * 4)); CK(cudaMemset(i1, 0x55, T * kExpertsUsed * 4));
    CK(cudaMemset(w0, 0x55, T * kExpertsUsed * 4)); CK(cudaMemset(w1, 0x55, T * kExpertsUsed * 4));
    const float scale = 2.5f;
    sg::router_select_kernel<<<T, 32>>>(dl, db, i0, w0, scale);
    sg::router_select_par_kernel<<<T, kExperts>>>(dl, db, i1, w1, scale);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    const bool ok = same_bits(down(i0, T * kExpertsUsed), down(i1, T * kExpertsUsed)) &&
                    same_bits(down(w0, T * kExpertsUsed), down(w1, T * kExpertsUsed));
    report("router", name + " T=" + std::to_string(T), ok);
    for (void* p : {(void*) dl, (void*) db, (void*) i0, (void*) i1, (void*) w0, (void*) w1}) cudaFree(p);
}

void router_tests(std::mt19937& rng, int iters) {
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> bias(kExperts);
    for (float& b : bias) b = nd(rng) * 0.01f;
    for (int T : {1, 2, 3, 4, 64, 2048}) {
        for (int rep = 0; rep < 8; ++rep) {
            std::vector<float> lg((size_t) T * kExperts);
            for (float& x : lg) x = nd(rng);
            router_case("random#" + std::to_string(rep), lg, bias, T);
        }
    }
    {   // ties: many equal values (bias 0 -> equal sel), +0 / -0, +-inf, huge
        std::vector<float> zero(kExperts, 0.0f);
        std::vector<float> lg((size_t) 4 * kExperts, 1.0f);
        router_case("all-equal", lg, zero, 4);
        for (int e = 0; e < kExperts; ++e) lg[e] = (e % 3) ? 0.5f : 0.75f;
        router_case("three-way ties", lg, zero, 4);
        std::vector<float> sz(kExperts);
        for (int e = 0; e < kExperts; ++e) sz[e] = (e & 1) ? -0.0f : 0.0f;
        std::vector<float> lg2((size_t) kExperts, -INFINITY);   // p = 0 -> sel = bias (+0 / -0)
        router_case("+0/-0 sel", lg2, sz, 1);
        std::vector<float> lg3((size_t) kExperts);
        for (int e = 0; e < kExperts; ++e) lg3[e] = (e % 5 == 0) ? INFINITY : (e % 7 == 0 ? -INFINITY : nd(rng));
        router_case("+-inf logits", lg3, bias, 1);
        std::vector<float> lg4((size_t) kExperts, -INFINITY);
        std::vector<float> nb(kExperts, -INFINITY);
        for (int e = 0; e < 5; ++e) nb[e * 50] = 0.0f;
        router_case("sel -inf (5 finite)", lg4, nb, 1);
        std::vector<float> lg5((size_t) 2 * kExperts);
        for (float& x : lg5) x = nd(rng);
        lg5[17] = NAN; lg5[kExperts + 200] = NAN;
        router_case("NaN logits (fallback)", lg5, bias, 2);
        std::vector<float> dn(kExperts);
        for (int e = 0; e < kExperts; ++e) dn[e] = (float) (e % 4) * 1e-40f;     // denormal biases
        router_case("denormal bias, p=0", lg2, dn, 1);
    }
    // timing, T = 1 and 3 (decode / verify)
    for (int T : {1, 3}) {
        std::vector<float> lg((size_t) T * kExperts);
        for (float& x : lg) x = nd(rng);
        float* dl = dev<float>(lg.size()); float* db = dev<float>(kExperts); up(dl, lg); up(db, bias);
        int32_t* id = dev<int32_t>(T * kExpertsUsed); float* w = dev<float>(T * kExpertsUsed);
        const float a = timed([&] { sg::router_select_kernel<<<T, 32>>>(dl, db, id, w, 1.0f); }, iters);
        const float b = timed([&] { sg::router_select_par_kernel<<<T, kExperts>>>(dl, db, id, w, 1.0f); }, iters);
        std::printf("time     router_select T=%d: old %.2f us, new %.2f us\n", T, a, b);
        for (void* p : {(void*) dl, (void*) db, (void*) id, (void*) w}) cudaFree(p);
    }
}

// ---- KDA recurrence ---------------------------------------------------------------------------------------------
void kda_tests(std::mt19937& rng, int iters) {
    const size_t SS = (size_t) kKdaHeads * kKdaDim * kKdaDim;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(-3.0f, -0.01f), bd(0.05f, 0.95f);
    for (int T : {1, 2, 3, 4}) {
        for (int rep = 0; rep < 4; ++rep) {
            const size_t TN = (size_t) T * kKdaHeads * kKdaDim;
            std::vector<float> st(SS), q(TN), k(TN), v(TN), g(TN), beta((size_t) T * kKdaHeads);
            for (float& x : st) x = nd(rng) * 0.05f;
            for (float& x : q) x = nd(rng);
            for (float& x : k) x = nd(rng);
            for (float& x : v) x = nd(rng);
            for (float& x : g) x = ud(rng);
            for (float& x : beta) x = bd(rng);
            if (rep == 3) for (size_t i = 0; i < (size_t) kKdaDim; ++i) q[i] = 0.0f;   // a zero row (eps only)
            float *dsA = dev<float>(SS), *dsB = dev<float>(SS), *dq = dev<float>(TN), *dk = dev<float>(TN),
                  *dv = dev<float>(TN), *dg = dev<float>(TN), *db = dev<float>(beta.size()), *oA = dev<float>(TN),
                  *oB = dev<float>(TN), *s0A = dev<float>(SS), *s0B = dev<float>(SS), *s1A = dev<float>(SS),
                  *s1B = dev<float>(SS);
            up(dsA, st); up(dsB, st); up(dq, q); up(dk, k); up(dv, v); up(dg, g); up(db, beta);
            for (float* p : {s0A, s0B, s1A, s1B}) CK(cudaMemset(p, 0x77, SS * 4));
            const bool snap0 = T >= 2, snap1 = T >= 3;
            sg::kda_recurrence_reg_kernel<<<kKdaHeads, kKdaDim>>>(dsA, dq, dk, dv, dg, db, oA, T, 1e-6f,
                                                                  snap0 ? s0A : nullptr, snap1 ? s1A : nullptr);
            sg::kda_recurrence_reg_split_kernel<<<dim3(kKdaHeads, kKdaDim / 32), 32>>>(dsB, dq, dk, dv, dg, db, oB, T,
                                                                  1e-6f, snap0 ? s0B : nullptr, snap1 ? s1B : nullptr);
            CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            bool ok = same_bits(down(oA, TN), down(oB, TN)) && same_bits(down(dsA, SS), down(dsB, SS)) &&
                      same_bits(down(s0A, SS), down(s0B, SS)) && same_bits(down(s1A, SS), down(s1B, SS));
            report("kda", "random#" + std::to_string(rep) + " T=" + std::to_string(T), ok);
            if (rep == 0 && (T == 1 || T == 3)) {
                const float a = timed([&] { sg::kda_recurrence_reg_kernel<<<kKdaHeads, kKdaDim>>>(dsA, dq, dk, dv, dg, db,
                                                oA, T, 1e-6f, snap0 ? s0A : nullptr, snap1 ? s1A : nullptr); }, iters);
                const float b = timed([&] { sg::kda_recurrence_reg_split_kernel<<<dim3(kKdaHeads, kKdaDim / 32), 32>>>(
                                                dsB, dq, dk, dv, dg, db, oB, T, 1e-6f, snap0 ? s0B : nullptr,
                                                snap1 ? s1B : nullptr); }, iters);
                std::printf("time     kda_recurrence T=%d: old %.2f us, new %.2f us\n", T, a, b);
            }
            for (float* p : {dsA, dsB, dq, dk, dv, dg, db, oA, oB, s0A, s0B, s1A, s1B}) cudaFree(p);
        }
    }
}

// ---- argmax_p -----------------------------------------------------------------------------------------------------
void argmax_case(const std::string& name, const std::vector<float>& v, void* scratch) {
    const int n = (int) v.size();
    float* dv = dev<float>(v.size()); up(dv, v);
    DraftPick* a = dev<DraftPick>(1); sg::ArgmaxPick* b = dev<sg::ArgmaxPick>(1);
    CK(cudaMemset(a, 0x33, 8)); CK(cudaMemset(b, 0x44, 8));
    argmax_p_kernel<<<1, 1024>>>(dv, n, a);
    sg::argmax_p_split(dv, n, b, scratch, nullptr);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    const auto ha = down(a, 1); const auto hb = down(b, 1);
    const bool ok = std::memcmp(&ha[0], &hb[0], 8) == 0;
    report("argmax", name + " n=" + std::to_string(n), ok);
    if (!ok) std::printf("         old (%d, %.9g)  new (%d, %.9g)\n", ha[0].id, ha[0].p, hb[0].id, hb[0].p);
    cudaFree(dv); cudaFree(a); cudaFree(b);
}

void argmax_tests(std::mt19937& rng, int iters) {
    constexpr int kVocab = 154880;
    void* scratch = dev<uint8_t>(sg::argmax_p_split_scratch());
    std::normal_distribution<float> nd(0.0f, 3.0f);
    for (int rep = 0; rep < 8; ++rep) {
        std::vector<float> v(kVocab);
        for (float& x : v) x = nd(rng);
        if (rep >= 4) v[(size_t) (rng() % kVocab)] = 30.0f + rep;     // a confident draft
        argmax_case("random#" + std::to_string(rep), v, scratch);
    }
    {
        std::vector<float> v(kVocab);
        for (float& x : v) x = nd(rng);
        v[1000] = v[90000] = v[150000] = v[5] = 50.0f;            // ties at the max (lowest index wins)
        argmax_case("ties at max", v, scratch);
        v[5] = -0.0f; v[1000] = v[90000] = v[150000] = 0.0f;
        for (float& x : v) if (x > 0) x = -x;
        argmax_case("max +0/-0 ties", v, scratch);
        std::vector<float> ninf(kVocab, -INFINITY);
        argmax_case("all -inf", ninf, scratch);
        std::vector<float> w(kVocab);
        for (float& x : w) x = nd(rng);
        w[77] = NAN; w[100000] = NAN;
        argmax_case("NaNs", w, scratch);
        w[3] = INFINITY;
        argmax_case("+inf", w, scratch);
        for (int n : {1, 31, 1023, 1024, 1025, 8191, 8193, 65537}) {
            std::vector<float> s(n);
            for (float& x : s) x = nd(rng);
            argmax_case("short", s, scratch);
        }
    }
    std::vector<float> v(kVocab);
    for (float& x : v) x = nd(rng);
    float* dv = dev<float>(kVocab); up(dv, v);
    DraftPick* a = dev<DraftPick>(1); sg::ArgmaxPick* b = dev<sg::ArgmaxPick>(1);
    const float ta = timed([&] { argmax_p_kernel<<<1, 1024>>>(dv, kVocab, a); }, iters);
    const float tb = timed([&] { sg::argmax_p_split(dv, kVocab, b, scratch, nullptr); }, iters);
    std::printf("time     argmax_p n=%d: old %.2f us, new (3 kernels) %.2f us\n", kVocab, ta, tb);
    cudaFree(dv); cudaFree(a); cudaFree(b); cudaFree(scratch);
}

// ---- rank combine (moe_chain.cuh): combine vs combine_par, valid inputs only (a trap would end the context) -------
void combine_tests(std::mt19937& rng, int iters) {
    namespace ch = strata::glm::chain;
    constexpr int H = 4096;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int T : {1, 2, 3, 4}) for (int mode = 0; mode < 4; ++mode) {   // 0: no receipt; 1 none; 2 rows; 3 weighted
        std::vector<int32_t> rank(kExperts);
        for (int e = 0; e < kExperts; ++e) rank[(size_t) e] = e;
        std::shuffle(rank.begin(), rank.end(), rng);
        const int hosted = 90;
        std::vector<int32_t> ids((size_t) T * 8);
        ch::Receipt rc{};
        rc.epoch = 7; rc.layer = 5; rc.tokens = T; rc.complete = true;
        rc.mode = mode <= 1 ? ch::Mode::none : (mode == 2 ? ch::Mode::rows : ch::Mode::weighted);
        for (int t = 0; t < T; ++t) {
            std::vector<int> pool(kExperts);
            for (int e = 0; e < kExperts; ++e) pool[(size_t) e] = e;
            std::shuffle(pool.begin(), pool.end(), rng);
            int k = 0;
            for (int j = 0; j < 8; ++j) { ids[(size_t) (t * 8 + j)] = pool[(size_t) j]; if (rank[(size_t) pool[(size_t) j]] < hosted) ++k; }
            rc.k[t] = rc.mode == ch::Mode::none ? 0 : k;   // sorted by rank, the hosted ones lead
            if (rc.mode != ch::Mode::none && k > 0) rc.valid |= 1u << t;
        }
        const ch::Expected ex{7, 5, T};
        std::vector<float> parts((size_t) T * 8 * H), w((size_t) T * 8), pre((size_t) T * H), sh((size_t) T * H);
        for (float& x : parts) x = nd(rng);
        for (float& x : w) x = std::fabs(nd(rng)) * 0.1f;
        for (float& x : pre) x = nd(rng);
        for (float& x : sh) x = nd(rng);
        float *dp = dev<float>(parts.size()), *dw = dev<float>(w.size()), *dpre = dev<float>(pre.size()),
              *dsh = dev<float>(sh.size()), *o0 = dev<float>((size_t) T * H), *o1 = dev<float>((size_t) T * H);
        int32_t *did = dev<int32_t>(ids.size()), *drank = dev<int32_t>(rank.size());
        ch::Receipt* drc = dev<ch::Receipt>(1); ch::Expected* dex = dev<ch::Expected>(1);
        up(dp, parts); up(dw, w); up(dpre, pre); up(dsh, sh); up(did, ids); up(drank, rank);
        CK(cudaMemcpy(drc, &rc, sizeof rc, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dex, &ex, sizeof ex, cudaMemcpyHostToDevice));
        const ch::Receipt* r = mode ? drc : nullptr;
        const ch::Expected* e = mode ? dex : nullptr;
        ch::combine<<<dim3(H / 256, T), 256>>>(dp, dw, did, drank, hosted, dpre, dsh, o0, H, T, r, e);
        ch::combine_par<<<dim3(H / 256, T), 256>>>(dp, dw, did, drank, hosted, dpre, dsh, o1, H, T, r, e);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        report("combine", "mode " + std::to_string(mode) + " T=" + std::to_string(T),
               same_bits(down(o0, (size_t) T * H), down(o1, (size_t) T * H)));
        if (mode == 3 && (T == 1 || T == 3)) {
            const float a = timed([&] { ch::combine<<<dim3(H / 256, T), 256>>>(dp, dw, did, drank, hosted, dpre, dsh, o0, H, T, r, e); }, iters);
            const float b = timed([&] { ch::combine_par<<<dim3(H / 256, T), 256>>>(dp, dw, did, drank, hosted, dpre, dsh, o1, H, T, r, e); }, iters);
            std::printf("time     rank combine T=%d (device receipt; production reads it mapped): old %.2f us, new %.2f us\n", T, a, b);
        }
        for (void* p : {(void*) dp, (void*) dw, (void*) dpre, (void*) dsh, (void*) o0, (void*) o1, (void*) did,
                        (void*) drank, (void*) drc, (void*) dex}) cudaFree(p);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int iters = 2000;
    for (int i = 1; i + 1 < argc; ++i) if (!std::strcmp(argv[i], "--iters")) iters = std::atoi(argv[i + 1]);
    int dev_count = 0;
    CK(cudaGetDeviceCount(&dev_count));
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, 0));
    std::printf("device 0: %s (sm_%d%d), CUDA_VISIBLE_DEVICES=%s\n", p.name, p.major, p.minor,
                std::getenv("CUDA_VISIBLE_DEVICES") ? std::getenv("CUDA_VISIBLE_DEVICES") : "(unset)");
    if (p.major != 12) { std::fprintf(stderr, "device 0 is not the sm_120 GPU\n"); return 2; }
    std::mt19937 rng(20261116);
    router_tests(rng, iters);
    kda_tests(rng, iters);
    argmax_tests(rng, iters);
    combine_tests(rng, iters);
    std::printf("%s: %d difference(s)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
