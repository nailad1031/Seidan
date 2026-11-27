// W219-A1 GPU unit test + P4 bench (no model): dsa_select_split / dsa_select_split_graph against dsa_select /
// dsa_select_graph on synthetic scores, memcmp of sel [T][2051] and n_sel [T].  Rows past n_complete hold +inf
// (a kernel that read them would select them).  The graph part captures once per (T, chunk) with a device pos and
// replays after rewriting pos and the scores (no recapture), every replay checked.  P4: microseconds per select in a
// captured graph of 20 back-to-back calls, 1-kernel vs split C=4096 vs C=8192, N = 32768 (131k) and 65536 (256K).
// Linked to strata_glm_gpu: the kernels are the engine's, same TU and flags.  STRATA_GLM_DSA_SELECT_PARALLEL_EQ applies
// to the 1-kernel side as in the engine (R5: 1).
//
// W229 build 3 A2 (scores part): dsa_scores_reg_compact / dsa_scores_reg_graph_compact against dsa_scores_compact /
// dsa_scores_graph_compact on synthetic pooled / iq / w (7 distributions), memcmp of scores[t][p] for p < n_complete
// (both outputs poisoned with different NaN bits first; rows >= T must stay poisoned), T = 1..4, N = 0..65536 around the
// 64 / 128 block and the ILP-4 group edges, max_pools 65536 / 32768 / 333, direct launches and one graph capture per
// (T, max_pools) replayed over rewritten device pos (no recapture), plus graph-vs-direct.  P4 scores bench: microseconds
// per score call in a captured graph of 20 calls, compact vs reg, the 256K (65,536 pools) and 131k (32,768) configs.
// Usage: [--select-only | --scores-only] [--bench-only]   (no flag: everything)
#include "strata/glm/dsa.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace strata::glm;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__); std::exit(3); } } while (0)

namespace {

float from_bits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

enum Dist { Uniform, AllEqual, TieAtThreshold, TieAcrossChunks, SignedZeros, WithInf, FewValues, OneChunkTop, ReluLike, TinyFtz, kDists, RawDenormal };
const char* dname(int d) {
    static const char* n[] = {"uniform", "all_equal", "tie_at_threshold", "tie_across_chunks", "signed_zeros", "with_inf",
                              "few_values", "one_chunk_top", "relu_like", "tiny_ftz", "", "raw_denormal"};
    return n[d];
}

void fill_row(float* row, int64_t n, int64_t max_pools, int d, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(-4.0f, 4.0f);
    std::uniform_int_distribution<int> small(0, 7);
    for (int64_t p = 0; p < max_pools; ++p) {
        float v = std::numeric_limits<float>::infinity();             // beyond n_complete: never read
        if (p < n) {
            v = u(rng);
            switch (d) {
            case AllEqual: v = 0.75f; break;
            case TieAtThreshold: v = (p % 3 == 0) ? 1.5f : u(rng); break;
            case TieAcrossChunks: v = ((p % 4096) >= 3796 || (p % 4096) < 300) ? 2.0f : u(rng) - 3.0f; break;
            case SignedZeros: v = small(rng) < 4 ? ((small(rng) & 1) ? 0.0f : -0.0f) : -std::fabs(u(rng)); break;
            case WithInf: v = small(rng) == 0 ? std::numeric_limits<float>::infinity()
                             : small(rng) == 1 ? -std::numeric_limits<float>::infinity() : u(rng); break;
            case FewValues: v = (float) small(rng) * 0.25f; break;
            case OneChunkTop: v = (p / 8192) == (n / 8192) / 2 ? 10.0f + u(rng) : u(rng); break;
            case ReluLike: v = small(rng) < 3 ? 0.0f : std::fabs(u(rng)) * 1e-2f; break;
            // FTZ-domain values at the bottom of the range (the scores are -use_fast_math outputs: never denormal)
            case TinyFtz: v = small(rng) < 3 ? ((small(rng) & 1) ? 0.0f : -0.0f)
                             : from_bits(0x00800000u + (uint32_t) (rng() % 64u) + ((small(rng) & 1) ? 0x80000000u : 0u)); break;
            case RawDenormal: v = from_bits((uint32_t) (rng() & 0x007FFFFFu) | ((small(rng) & 1) ? 0x80000000u : 0u)); break;
            default: break;
            }
        }
        row[p] = v;
    }
}

struct Bufs {
    float* sc = nullptr;
    int32_t *sel_a = nullptr, *sel_b = nullptr, *ns_a = nullptr, *ns_b = nullptr;
    int64_t* dpos = nullptr;
    void* scratch = nullptr;
};

int fails = 0;
long checks = 0;

bool compare(const Bufs& b, int T, const std::string& what) {
    std::vector<int32_t> a((size_t) T * kSelCap), c((size_t) T * kSelCap), na((size_t) T), nc((size_t) T);
    CK(cudaMemcpy(a.data(), b.sel_a, a.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(c.data(), b.sel_b, c.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(na.data(), b.ns_a, na.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(nc.data(), b.ns_b, nc.size() * 4, cudaMemcpyDeviceToHost));
    ++checks;
    const bool ok = std::memcmp(a.data(), c.data(), a.size() * 4) == 0 && std::memcmp(na.data(), nc.data(), na.size() * 4) == 0;
    if (!ok && fails++ < 20) {
        size_t i = 0;
        while (i < a.size() && a[i] == c[i]) ++i;
        std::printf("FAIL %s: first cell %zu (row %zu col %zu) 1-kernel %d split %d; n_sel", what.c_str(), i, i / kSelCap,
                    i % kSelCap, i < a.size() ? a[i] : 0, i < c.size() ? c[i] : 0);
        for (int t = 0; t < T; ++t) std::printf(" %d/%d", na[(size_t) t], nc[(size_t) t]);
        std::printf("\n");
    }
    return ok;
}

void poison(const Bufs& b, int T, cudaStream_t st) {   // on st: a legacy-stream memset would not order against st
    CK(cudaMemsetAsync(b.sel_a, 0x5A, (size_t) T * kSelCap * 4, st));
    CK(cudaMemsetAsync(b.sel_b, 0xA5, (size_t) T * kSelCap * 4, st));
    CK(cudaMemsetAsync(b.ns_a, 0x5A, (size_t) T * 4, st));
    CK(cudaMemsetAsync(b.ns_b, 0xA5, (size_t) T * 4, st));
    CK(cudaStreamSynchronize(st));
}


// ------------------------------------------------------------------------------------------------ W229 A2 scores
enum SDist { SUniform, SSignedZeros, SAllNegativeDot, STinyFtz, SLargeFinite, SSparseHead, SAllEqual, kSDists };
const char* sdname(int d) {
    static const char* n[] = {"uniform", "signed_zeros", "all_negative_dot", "tiny_ftz", "large_finite", "sparse_head",
                              "all_equal"};
    return n[d];
}
uint16_t h_bits(float f) { const __half_raw r = __float2half_rn(f); return r.x; }

// pooled [pools][128] F16 bits for distribution d (the whole cache, uploaded once per distribution)
void fill_pooled(std::vector<uint16_t>& pooled, int d, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);
    std::uniform_int_distribution<int> small(0, 7);
    for (size_t i = 0; i < pooled.size(); ++i) {
        float v = u(rng);
        switch (d) {
        case SSignedZeros: v = small(rng) < 5 ? ((small(rng) & 1) ? 0.0f : -0.0f) : u(rng); break;
        case SAllNegativeDot: v = -std::fabs(u(rng)) - 0.01f; break;                       // with iq >= 0: dot < 0
        case STinyFtz:                                                                     // F16 normals near 2^-14..-21
            v = small(rng) < 2 ? 0.0f : ((small(rng) & 1) ? 1.0f : -1.0f) * std::ldexp(1.0f + u(rng) * 0.25f, -14 - small(rng));
            break;
        case SLargeFinite: v = ((small(rng) & 1) ? 1.0f : -1.0f) * (60000.0f + 500.0f * std::fabs(u(rng))); break;
        case SAllEqual: v = 0.375f; break;
        default: break;
        }
        pooled[i] = h_bits(v);
    }
    if (d == SSignedZeros)   // whole pools of -0: with iq >= 0 every product is -0 / +0 (an FMUL chain head would differ)
        for (size_t p = 0; p < pooled.size() / kIdxDim; p += 3)
            for (int k = 0; k < kIdxDim; ++k) pooled[p * kIdxDim + k] = 0x8000u;
}

// iq [T][32][128] and w [T][32] F32 for distribution d
void fill_qw(std::vector<float>& iq, std::vector<float>& w, int d, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(-2.0f, 2.0f), uw(-1.0f, 1.0f);
    std::uniform_int_distribution<int> small(0, 7);
    for (size_t i = 0; i < iq.size(); ++i) {
        const int h = (int) ((i / kIdxDim) % kIdxHeads);
        float v = u(rng) * 1.0001f;                                          // not F16-exact: f16_round matters
        switch (d) {
        case SSignedZeros: v = small(rng) < 5 ? 0.0f : std::fabs(u(rng)); break;
        case SAllNegativeDot: v = std::fabs(u(rng)) + 0.01f; break;
        case STinyFtz: v = ((small(rng) & 1) ? 1.0f : -1.0f) * std::ldexp(1.0f + std::fabs(u(rng)) * 0.2f, -20 - small(rng)); break;
        case SLargeFinite: v = ((small(rng) & 1) ? 1.0f : -1.0f) * (30000.0f + 1000.0f * std::fabs(u(rng))); break;
        case SSparseHead: v = h == 5 ? u(rng) : 0.0f; break;
        case SAllEqual: v = 0.625f; break;
        default: break;
        }
        iq[i] = v;
    }
    for (size_t i = 0; i < w.size(); ++i) {
        float v = uw(rng);
        switch (d) {
        case STinyFtz:                                                         // dot * w near / below 2^-126 (FTZ)
            v = small(rng) < 2 ? from_bits((uint32_t) (rng() & 0x007FFFFFu) | ((small(rng) & 1) ? 0x80000000u : 0u))
                               : ((small(rng) & 1) ? 1.0f : -1.0f) * std::ldexp(1.0f, -100 - small(rng) * 3);
            break;
        case SLargeFinite: v = ((small(rng) & 1) ? 1.0f : -1.0f) * std::ldexp(1.0f, 60 + small(rng) * 10); break;  // some inf
        case SAllEqual: v = 0.5f; break;
        case SSignedZeros: v = small(rng) < 2 ? ((small(rng) & 1) ? 0.0f : -0.0f) : uw(rng); break;
        default: break;
        }
        w[i] = v;
    }
}

struct SBufs {
    DsaCache c{};
    float *iq = nullptr, *w = nullptr, *ref = nullptr, *reg = nullptr;
    int64_t* dpos = nullptr;
};
constexpr int kST = 4;
constexpr int64_t kSPools = 65536;
constexpr uint32_t kPoisonRef = 0x7FC00001u, kPoisonReg = 0x7FC00002u;
long s_checks = 0;
int s_fails = 0;
bool s_expect_diff = false;                               // the negative control: a difference is the expected result

void s_poison(const SBufs& b, cudaStream_t st) {
    static std::vector<uint32_t> pr((size_t) kST * kSPools, kPoisonRef), pg((size_t) kST * kSPools, kPoisonReg);
    CK(cudaMemcpyAsync(b.ref, pr.data(), pr.size() * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(b.reg, pg.data(), pg.size() * 4, cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
}

// rows t < T: ref and reg bitwise equal for p < min(n_complete, mp) and no poison left there; rows t >= T of reg
// untouched (row stride mp)
bool s_compare(const SBufs& b, int64_t pos0, int T, int64_t mp, const std::string& what) {
    std::vector<uint32_t> a((size_t) kST * mp), c((size_t) kST * mp);
    CK(cudaMemcpy(a.data(), b.ref, a.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(c.data(), b.reg, c.size() * 4, cudaMemcpyDeviceToHost));
    ++s_checks;
    bool ok = true;
    std::string why;
    for (int t = 0; t < T && ok; ++t) {
        const int64_t n = std::min<int64_t>((pos0 + t + 1) / kPool, mp);
        const uint32_t* ra = a.data() + (size_t) t * mp;
        const uint32_t* rc = c.data() + (size_t) t * mp;
        if (n > 0 && std::memcmp(ra, rc, (size_t) n * 4) != 0) {
            int64_t p = 0;
            while (ra[p] == rc[p]) ++p;
            char buf[160];
            std::snprintf(buf, sizeof buf, "row %d pool %lld of %lld: compact %08x reg %08x", t, (long long) p,
                          (long long) n, ra[p], rc[p]);
            why = buf;
            ok = false;
        }
        for (int64_t p = 0; p < n && ok; ++p)
            if (rc[p] == kPoisonReg || ra[p] == kPoisonRef) { why = "unwritten pool " + std::to_string(p); ok = false; }
    }
    for (size_t i = (size_t) T * mp; i < c.size() && ok; ++i)
        if (c[i] != kPoisonReg) { why = "row >= T written at " + std::to_string(i); ok = false; }
    if (!ok && s_expect_diff) std::printf("expected difference, %s: %s\n", what.c_str(), why.c_str());
    else if (!ok && s_fails++ < 20) std::printf("FAIL scores %s: %s\n", what.c_str(), why.c_str());
    return ok;
}

void upload_qw(const SBufs& b, const std::vector<float>& iq, const std::vector<float>& w) {
    CK(cudaMemcpy(b.iq, iq.data(), iq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.w, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
}

void scores_tests(SBufs& b, cudaStream_t st, std::mt19937& rng) {
    std::vector<uint16_t> pooled((size_t) kSPools * kIdxDim);
    std::vector<float> iq((size_t) kST * kIdxHeads * kIdxDim), w((size_t) kST * kIdxHeads);
    const int64_t Ns[] = {0, 1, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 131, 513, 2048, 32768, 65533, 65536};
    const int64_t mps[] = {kSPools, 32768, 333};
    long direct = 0, replays = 0;
    for (int d = 0; d < kSDists; ++d) {
        fill_pooled(pooled, d, rng);
        CK(cudaMemcpy(b.c.pooled, pooled.data(), pooled.size() * 2, cudaMemcpyHostToDevice));
        // ---- direct: max_pools x T x N x pos offset
        for (int64_t mp : mps)
            for (int T = 1; T <= kST; ++T)
                for (int64_t N : Ns)
                    for (int off = 0; off < 4; ++off) {
                        const int64_t pos0 = 4 * N - 1 + off;
                        if (pos0 < 0 || pos0 + T > 4 * mp) continue;   // positions inside the cache (cap = 4 * max_pools)
                        fill_qw(iq, w, d, rng);
                        upload_qw(b, iq, w);
                        s_poison(b, st);
                        DsaCache c = b.c;
                        c.cap = 4 * mp;
                        dsa_scores_compact(c, b.iq, b.w, pos0, T, mp, b.ref, st);
                        dsa_scores_reg_compact(c, b.iq, b.w, pos0, T, mp, b.reg, st);
                        CK(cudaStreamSynchronize(st));
                        CK(cudaGetLastError());
                        s_compare(b, pos0, T, mp, "direct " + std::string(sdname(d)) + " N=" + std::to_string(N) +
                                                      " T=" + std::to_string(T) + " off=" + std::to_string(off) +
                                                      " mp=" + std::to_string(mp));
                        ++direct;
                    }
        // ---- graphs: one capture per (T, max_pools) and kernel, replayed over rewritten device pos (no recapture)
        for (int64_t mp : {kSPools, (int64_t) 32768})
            for (int T = 1; T <= kST; ++T) {
                DsaCache c = b.c;
                c.cap = 4 * mp;
                cudaGraph_t ga, gb;
                cudaGraphExec_t ea, eb;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                dsa_scores_graph_compact(c, b.iq, b.w, b.dpos, T, mp, b.ref, st);
                CK(cudaStreamEndCapture(st, &ga));
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                dsa_scores_reg_graph_compact(c, b.iq, b.w, b.dpos, T, mp, b.reg, st);
                CK(cudaStreamEndCapture(st, &gb));
                CK(cudaGraphInstantiate(&ea, ga, 0));
                CK(cudaGraphInstantiate(&eb, gb, 0));
                const int64_t pools[] = {0, 1, 64, 65, 127, 128, 129, 2000, 2048, 4097, 8192, 8193, 16383, 24577, 32767,
                                         32768, 40000, 49153, 65533, 65535, 65536, 513, 3, 32769, 129};
                for (int64_t N : pools) {
                    const int64_t pos0 = std::max<int64_t>(0, 4 * N - 1 + (int64_t) (rng() % 4));
                    if (pos0 + T > 4 * mp) continue;
                    fill_qw(iq, w, d, rng);
                    upload_qw(b, iq, w);
                    CK(cudaMemcpy(b.dpos, &pos0, 8, cudaMemcpyHostToDevice));
                    s_poison(b, st);
                    CK(cudaGraphLaunch(ea, st));
                    CK(cudaGraphLaunch(eb, st));
                    CK(cudaStreamSynchronize(st));
                    s_compare(b, pos0, T, mp, "graph " + std::string(sdname(d)) + " N=" + std::to_string(N) + " T=" +
                                                  std::to_string(T) + " mp=" + std::to_string(mp));
                    // the reg graph against the direct compact launch too
                    s_poison(b, st);
                    CK(cudaGraphLaunch(eb, st));
                    dsa_scores_compact(c, b.iq, b.w, pos0, T, mp, b.ref, st);
                    CK(cudaStreamSynchronize(st));
                    s_compare(b, pos0, T, mp, "graph-vs-direct " + std::string(sdname(d)) + " N=" + std::to_string(N) +
                                                  " T=" + std::to_string(T) + " mp=" + std::to_string(mp));
                    ++replays;
                }
                CK(cudaGraphExecDestroy(ea)); CK(cudaGraphExecDestroy(eb));
                CK(cudaGraphDestroy(ga)); CK(cudaGraphDestroy(gb));
            }
        std::printf("scores %-16s: %ld compares so far, %d failures\n", sdname(d), s_checks, s_fails);
    }
    std::printf("scores direct: %ld cases, graph replays: %ld (one capture per T x max_pools x kernel)\n", direct, replays);
    {   // negative control (not counted): one iq element changed by more than 1 F16 ulp on the reg side must be reported
        fill_pooled(pooled, SUniform, rng);
        CK(cudaMemcpy(b.c.pooled, pooled.data(), pooled.size() * 2, cudaMemcpyHostToDevice));
        fill_qw(iq, w, SUniform, rng);
        const int64_t pos0 = 4 * 4097 - 1;
        upload_qw(b, iq, w);
        s_poison(b, st);
        dsa_scores_compact(b.c, b.iq, b.w, pos0, 1, kSPools, b.ref, st);
        CK(cudaStreamSynchronize(st));
        iq[7] = iq[7] + std::fabs(iq[7]) * (1.0f / 256.0f) + 1e-3f;    // > 1 ulp of F16 (2^-10 relative)
        upload_qw(b, iq, w);
        dsa_scores_reg_compact(b.c, b.iq, b.w, pos0, 1, kSPools, b.reg, st);
        CK(cudaStreamSynchronize(st));
        const long c0 = s_checks;
        s_expect_diff = true;
        const bool same = s_compare(b, pos0, 1, kSPools, "negative control");
        s_expect_diff = false;
        s_checks = c0;
        if (same) { std::printf("FAIL: negative control not detected\n"); ++s_fails; }
        else std::printf("negative control: a changed iq element was detected (as expected)\n");
    }
    std::printf("%s: scores %ld compares, %d failures\n", s_fails ? "FAIL" : "PASS", s_checks, s_fails);
}

void scores_bench(SBufs& b, cudaStream_t st, std::mt19937& rng) {
    std::vector<uint16_t> pooled((size_t) kSPools * kIdxDim);
    std::vector<float> iq((size_t) kST * kIdxHeads * kIdxDim), w((size_t) kST * kIdxHeads);
    fill_pooled(pooled, SUniform, rng);
    CK(cudaMemcpy(b.c.pooled, pooled.data(), pooled.size() * 2, cudaMemcpyHostToDevice));
    fill_qw(iq, w, SUniform, rng);
    upload_qw(b, iq, w);
    std::printf("P4 scores bench (us per score call; graph of 20 calls x 200 replays, median of 5 runs)\n");
    std::printf("%-8s %-3s %-10s %12s %12s %8s\n", "N", "T", "max_pools", "compact", "reg", "speedup");
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    struct Cfg { int64_t n, mp; };
    for (Cfg cfg : {Cfg{8192, 65536}, Cfg{32768, 32768}, Cfg{32768, 65536}, Cfg{65536, 65536}})
        for (int T : {1, 3}) {
            const int64_t mp = cfg.mp, pos0 = 4 * cfg.n - T;   // the last row sees exactly N pools
            DsaCache c = b.c;
            c.cap = 4 * mp;
            CK(cudaMemcpy(b.dpos, &pos0, 8, cudaMemcpyHostToDevice));
            double us[2] = {};
            for (int arm = 0; arm < 2; ++arm) {
                cudaGraph_t g;
                cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                for (int k = 0; k < 20; ++k) {
                    if (arm == 0) dsa_scores_graph_compact(c, b.iq, b.w, b.dpos, T, mp, b.ref, st);
                    else dsa_scores_reg_graph_compact(c, b.iq, b.w, b.dpos, T, mp, b.reg, st);
                }
                CK(cudaStreamEndCapture(st, &g));
                CK(cudaGraphInstantiate(&ge, g, 0));
                for (int k = 0; k < 20; ++k) CK(cudaGraphLaunch(ge, st));
                std::vector<double> runs;
                for (int r = 0; r < 5; ++r) {
                    CK(cudaEventRecord(e0, st));
                    for (int k = 0; k < 200; ++k) CK(cudaGraphLaunch(ge, st));
                    CK(cudaEventRecord(e1, st));
                    CK(cudaEventSynchronize(e1));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    runs.push_back(1000.0 * ms / (200.0 * 20.0));
                }
                std::sort(runs.begin(), runs.end());
                us[arm] = runs[2];
                CK(cudaGraphExecDestroy(ge));
                CK(cudaGraphDestroy(g));
            }
            s_poison(b, st);
            dsa_scores_graph_compact(c, b.iq, b.w, b.dpos, T, mp, b.ref, st);
            dsa_scores_reg_graph_compact(c, b.iq, b.w, b.dpos, T, mp, b.reg, st);
            CK(cudaStreamSynchronize(st));
            const bool ok = s_compare(b, pos0, T, mp, "bench N=" + std::to_string(cfg.n));
            std::printf("%-8lld %-3d %-10lld %12.2f %12.2f %7.2fx   (bitwise %s)\n", (long long) cfg.n, T, (long long) mp,
                        us[0], us[1], us[0] / us[1], ok ? "equal" : "DIFFERENT");
        }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
}

}  // namespace

int main(int argc, char** argv) {
    bool bench_only = false, do_select = true, do_scores = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench-only") == 0) bench_only = true;
        else if (std::strcmp(argv[i], "--select-only") == 0) do_scores = false;
        else if (std::strcmp(argv[i], "--scores-only") == 0) do_select = false;
        else { std::printf("usage: %s [--select-only | --scores-only] [--bench-only]\n", argv[0]); return 2; }
    }
    if (!do_select && !do_scores) { std::printf("--select-only and --scores-only exclude each other\n"); return 2; }
    int count = 0, dev = -1;                              // the primary GPU as serve picks it: the first cc >= 12
    CK(cudaGetDeviceCount(&count));
    cudaDeviceProp prop{};
    for (int d = 0; d < count && dev < 0; ++d) {
        CK(cudaGetDeviceProperties(&prop, d));
        if (prop.major >= 12) dev = d;
    }
    if (dev < 0) { std::printf("FAIL: no device with cc >= 12\n"); return 3; }
    CK(cudaSetDevice(dev));
    std::printf("device %d: %s (cc %d.%d)\n", dev, prop.name, prop.major, prop.minor);
    const char* peq = std::getenv("STRATA_GLM_DSA_SELECT_PARALLEL_EQ");
    std::printf("STRATA_GLM_DSA_SELECT_PARALLEL_EQ=%s\n", peq ? peq : "(unset)");
    constexpr int kT = 4;
    const int64_t max_pools = 65536;
    Bufs b;
    CK(cudaMalloc(&b.sc, (size_t) kT * max_pools * 4));
    CK(cudaMalloc(&b.sel_a, (size_t) kT * kSelCap * 4));
    CK(cudaMalloc(&b.sel_b, (size_t) kT * kSelCap * 4));
    CK(cudaMalloc(&b.ns_a, kT * 4));
    CK(cudaMalloc(&b.ns_b, kT * 4));
    CK(cudaMalloc(&b.dpos, 8));
    const size_t scratch_bytes = std::max(dsa_select_split_scratch_bytes(kT, max_pools, 4096),
                                          dsa_select_split_scratch_bytes(kT, max_pools, 8192));
    CK(cudaMalloc(&b.scratch, scratch_bytes));
    std::printf("scratch: C=4096 %zu B, C=8192 %zu B (T=4, max_pools 65536)\n",
                dsa_select_split_scratch_bytes(kT, max_pools, 4096), dsa_select_split_scratch_bytes(kT, max_pools, 8192));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(20261125u);
    if (do_scores) {                                      // W229 A2 (the select buffers are not used by it)
        SBufs sb;
        CK(cudaMalloc(&sb.c.pooled, (size_t) kSPools * kIdxDim * 2));
        sb.c.cap = 4 * kSPools;
        CK(cudaMalloc(&sb.iq, (size_t) kST * kIdxHeads * kIdxDim * 4));
        CK(cudaMalloc(&sb.w, (size_t) kST * kIdxHeads * 4));
        CK(cudaMalloc(&sb.ref, (size_t) kST * kSPools * 4));
        CK(cudaMalloc(&sb.reg, (size_t) kST * kSPools * 4));
        CK(cudaMalloc(&sb.dpos, 8));
        std::mt19937 srng(20261129u);
        if (!bench_only) scores_tests(sb, st, srng);
        scores_bench(sb, st, srng);
        for (void* p : {(void*) sb.c.pooled, (void*) sb.iq, (void*) sb.w, (void*) sb.ref, (void*) sb.reg, (void*) sb.dpos})
            CK(cudaFree(p));
    }
    std::vector<float> h((size_t) kT * max_pools);
    auto upload_rows = [&](int T, int64_t pos0, int d) {
        for (int t = 0; t < T; ++t) {
            const int64_t n = (pos0 + t + 1) / kPool;
            fill_row(h.data() + (size_t) t * max_pools, n, max_pools, d, rng);
        }
        CK(cudaMemcpy(b.sc, h.data(), (size_t) T * max_pools * 4, cudaMemcpyHostToDevice));
    };

    if (do_select && !bench_only) {
        // ---- direct launches: N x distribution x T x chunk x pos offset
        const int64_t Ns[] = {1, 511, 512, 513, 2048, 4095, 4096, 4097, 8191, 8192, 8193, 16385, 32768, 65533};
        long direct = 0;
        for (int chunk : {4096, 8192})
            for (int T = 1; T <= 3; ++T)
                for (int64_t N : Ns)
                    for (int d = 0; d < kDists; ++d)
                        for (int off = 0; off < 4; ++off) {
                            const int64_t pos0 = 4 * N - 1 + off;
                            upload_rows(T, pos0, d);
                            poison(b, T, st);
                            dsa_select(b.sc, pos0, T, max_pools, b.sel_a, b.ns_a, st);
                            dsa_select_split(b.sc, pos0, T, max_pools, chunk, b.scratch, b.sel_b, b.ns_b, st);
                            CK(cudaStreamSynchronize(st));
                            CK(cudaGetLastError());
                            compare(b, T, "direct " + std::string(dname(d)) + " N=" + std::to_string(N) + " T=" +
                                              std::to_string(T) + " C=" + std::to_string(chunk) + " off=" + std::to_string(off));
                            ++direct;
                        }
        std::printf("direct: %ld cases\n", direct);
        // ---- graphs: one capture per (T, chunk), replays over pos 2k..65k pools (no recapture)
        long replays = 0;
        for (int chunk : {4096, 8192})
            for (int T = 1; T <= 3; ++T) {
                cudaGraph_t ga, gb;
                cudaGraphExec_t ea, eb;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                dsa_select_graph(b.sc, b.dpos, T, max_pools, b.sel_a, b.ns_a, st);
                CK(cudaStreamEndCapture(st, &ga));
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                dsa_select_split_graph(b.sc, b.dpos, T, max_pools, chunk, b.scratch, b.sel_b, b.ns_b, st);
                CK(cudaStreamEndCapture(st, &gb));
                CK(cudaGraphInstantiate(&ea, ga, 0));
                CK(cudaGraphInstantiate(&eb, gb, 0));
                const int64_t pools[] = {2000, 2048, 4096, 4097, 8192, 8193, 12000, 16384, 24577, 32768, 40000, 49153, 65533,
                                         8192, 513, 65533, 300, 32769};
                for (int64_t N : pools)
                    for (int d : {(int) Uniform, (int) TieAtThreshold, (int) SignedZeros, (int) FewValues}) {
                        const int64_t pos0 = 4 * N - 1 + (int64_t) (rng() % 4);
                        upload_rows(T, pos0, d);
                        CK(cudaMemcpy(b.dpos, &pos0, 8, cudaMemcpyHostToDevice));
                        poison(b, T, st);
                        CK(cudaGraphLaunch(ea, st));
                        CK(cudaGraphLaunch(eb, st));
                        CK(cudaStreamSynchronize(st));
                        compare(b, T, "graph " + std::string(dname(d)) + " N=" + std::to_string(N) + " T=" + std::to_string(T) +
                                          " C=" + std::to_string(chunk));
                        // the split graph against the direct 1-kernel too (the graph side is not checked only by itself)
                        CK(cudaMemsetAsync(b.sel_a, 0x33, (size_t) T * kSelCap * 4, st));
                        CK(cudaMemsetAsync(b.ns_a, 0x33, (size_t) T * 4, st));
                        dsa_select(b.sc, pos0, T, max_pools, b.sel_a, b.ns_a, st);
                        CK(cudaStreamSynchronize(st));
                        compare(b, T, "graph-vs-direct " + std::string(dname(d)) + " N=" + std::to_string(N));
                        ++replays;
                    }
                CK(cudaGraphExecDestroy(ea)); CK(cudaGraphExecDestroy(eb));
                CK(cudaGraphDestroy(ga)); CK(cudaGraphDestroy(gb));
            }
        std::printf("graph replays: %ld (one capture per T x chunk)\n", replays);
        std::printf("%s: %ld compares, %d failures\n", fails ? "FAIL" : "PASS", checks, fails);
        // ---- diagnostic (not a pass/fail case): raw denormal scores, outside the engine's domain.  Under -use_fast_math
        // the bitonic compare sees them as 0, so the old kernel's own output may depend on its atomicAdd gather order;
        // count how often the old kernel disagrees with itself (two launches) and with the split.
        long dcases = 0, self_diff = 0, split_diff = 0, split_diff_self_same = 0;
        std::vector<int32_t> s1((size_t) kSelCap), s2((size_t) kSelCap);
        const char* dump_path = std::getenv("DSA_SPLIT_DUMP_DIAG");   // the old kernel's diag outputs, to compare modes
        FILE* dump = dump_path && *dump_path ? std::fopen(dump_path, "wb") : nullptr;
        auto both = [&](bool split, int chunk, int64_t pos0) {
            poison(b, 1, st);
            dsa_select(b.sc, pos0, 1, max_pools, b.sel_a, b.ns_a, st);
            if (split) dsa_select_split(b.sc, pos0, 1, max_pools, chunk, b.scratch, b.sel_b, b.ns_b, st);
            else dsa_select(b.sc, pos0, 1, max_pools, b.sel_b, b.ns_b, st);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(s1.data(), b.sel_a, s1.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(s2.data(), b.sel_b, s2.size() * 4, cudaMemcpyDeviceToHost));
            return s1 == s2;
        };
        for (int chunk : {4096, 8192})
            for (int64_t N : {(int64_t) 2048, (int64_t) 8191, (int64_t) 16385, (int64_t) 32768, (int64_t) 65533})
                for (int off = 0; off < 4; ++off) {
                    const int64_t pos0 = 4 * N - 1 + off;
                    upload_rows(1, pos0, RawDenormal);
                    const bool same_self = both(false, chunk, pos0);
                    if (dump) std::fwrite(s1.data(), 4, s1.size(), dump);
                    const bool same_split = both(true, chunk, pos0);
                    ++dcases;
                    self_diff += !same_self;
                    split_diff += !same_split;
                    split_diff_self_same += !same_split && same_self;
                }
        if (dump) std::fclose(dump);
        std::printf("diagnostic raw_denormal (outside the domain, not counted): %ld cases, old-vs-old differ %ld, "
                    "old-vs-split differ %ld (of them with old-vs-old equal %ld)\n", dcases, self_diff, split_diff,
                    split_diff_self_same);
    }

    // ---- P4 bench: us per select, a graph of 20 calls replayed
    if (do_select) {
    std::printf("P4 bench (us per select call; graph of 20 calls x 200 replays, median of 5 runs)\n");
    std::printf("%-8s %-3s %-10s %12s %12s %12s\n", "N", "T", "max_pools", "1-kernel", "split4096", "split8192");
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (int64_t N : {(int64_t) 32768, (int64_t) 65536})
        for (int T : {1, 3}) {
            const int64_t mp = N;                       // the 131k / 256K configs: max_pools = context / 4
            const int64_t pos0 = 4 * N - T;             // the last row sees exactly N pools
            for (int t = 0; t < T; ++t) fill_row(h.data() + (size_t) t * mp, (pos0 + t + 1) / kPool, mp, Uniform, rng);
            CK(cudaMemcpy(b.sc, h.data(), (size_t) T * mp * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(b.dpos, &pos0, 8, cudaMemcpyHostToDevice));
            double us[3] = {};
            for (int arm = 0; arm < 3; ++arm) {
                cudaGraph_t g;
                cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                for (int k = 0; k < 20; ++k) {
                    if (arm == 0) dsa_select_graph(b.sc, b.dpos, T, mp, b.sel_a, b.ns_a, st);
                    else dsa_select_split_graph(b.sc, b.dpos, T, mp, arm == 1 ? 4096 : 8192, b.scratch, b.sel_b, b.ns_b, st);
                }
                CK(cudaStreamEndCapture(st, &g));
                CK(cudaGraphInstantiate(&ge, g, 0));
                for (int w = 0; w < 20; ++w) CK(cudaGraphLaunch(ge, st));
                std::vector<double> runs;
                for (int r = 0; r < 5; ++r) {
                    CK(cudaEventRecord(e0, st));
                    for (int k = 0; k < 200; ++k) CK(cudaGraphLaunch(ge, st));
                    CK(cudaEventRecord(e1, st));
                    CK(cudaEventSynchronize(e1));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    runs.push_back(1000.0 * ms / (200.0 * 20.0));
                }
                std::sort(runs.begin(), runs.end());
                us[arm] = runs[2];
                CK(cudaGraphExecDestroy(ge));
                CK(cudaGraphDestroy(g));
            }
            // and the outputs agree on this input
            dsa_select(b.sc, pos0, T, mp, b.sel_a, b.ns_a, st);
            CK(cudaStreamSynchronize(st));
            const bool ok4 = (dsa_select_split(b.sc, pos0, T, mp, 4096, b.scratch, b.sel_b, b.ns_b, st), cudaStreamSynchronize(st), compare(b, T, "bench C=4096"));
            const bool ok8 = (dsa_select_split(b.sc, pos0, T, mp, 8192, b.scratch, b.sel_b, b.ns_b, st), cudaStreamSynchronize(st), compare(b, T, "bench C=8192"));
            std::printf("%-8lld %-3d %-10lld %12.2f %12.2f %12.2f   (bitwise %s)\n", (long long) N, T, (long long) mp, us[0], us[1],
                        us[2], ok4 && ok8 ? "equal" : "DIFFERENT");
        }
    }
    std::printf("%s: total %ld compares, %d failures (select %ld / %d, scores %ld / %d)\n",
                fails + s_fails ? "FAIL" : "PASS", checks + s_checks, fails + s_fails, checks, fails, s_checks, s_fails);
    return fails + s_fails ? 1 : 0;
}
