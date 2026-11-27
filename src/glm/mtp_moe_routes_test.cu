// GLMNEXT-26 W226 C1-a: mtp_moe_blobs_routes + mtp_moe_combine against mtp_moe_blobs, bitwise (GPU, no model).
// Synthetic Q2_K / Q3_K expert blobs (sane fp16 scales), random inputs and router weights.  For each case the
// reference is one mtp_moe_blobs call; the candidate splits the T*8 routes into hit groups and single-route misses in
// random order (the async path's shape), optionally with the miss blobs copied on a second stream and each miss launch
// waiting for its copy event, then one combine.  y must be memcmp-equal.  The scratch is poisoned before every run.
// Also: n_routes == 0 is a no-op, out-of-range routes / n_routes throw.

#include "strata/glm/mtp_moe.hpp"
#include <cuda_runtime.h>
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::glm;
namespace {
void check(cudaError_t e, const char* expr) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(expr) + ": " + cudaGetErrorString(e));
}
#define CK(e) check((e), #e)
long g_cmp = 0, g_fail = 0;

uint16_t rand_half(std::mt19937_64& rng) {          // +-[2^-7, 2^-3): normal fp16, small enough to never overflow
    const uint16_t exp = uint16_t(8 + rng() % 4), mant = uint16_t(rng() % 1024), sign = uint16_t(rng() % 2);
    return uint16_t((sign << 15) | (exp << 10) | mant);
}
size_t row_bytes(int type, int n) { return size_t(n / 256) * (type == 10 ? sizeof(block_q2_K) : sizeof(block_q3_K)); }
void fill_rows(uint8_t* p, int type, size_t rows, int n, std::mt19937_64& rng) {
    const size_t nb = size_t(n / 256) * rows;
    for (size_t b = 0; b < nb; ++b) {
        if (type == 10) {
            block_q2_K q;
            for (auto& v : q.scales) v = uint8_t(rng());
            for (auto& v : q.qs) v = uint8_t(rng());
            q.data.data.d = rand_half(rng); q.data.data.dmin = rand_half(rng);
            std::memcpy(p + b * sizeof q, &q, sizeof q);
        } else {
            block_q3_K q;
            for (auto& v : q.hmask) v = uint8_t(rng());
            for (auto& v : q.qs) v = uint8_t(rng());
            for (auto& v : q.scales) v = uint8_t(rng());
            q.d = rand_half(rng);
            std::memcpy(p + b * sizeof q, &q, sizeof q);
        }
    }
}

struct Case { int gu, dt, n_embd, n_ff, T; float clamp; bool dup; bool stream2; };

void run_case(const Case& c, int trial, std::mt19937_64& rng, cudaStream_t s, cudaStream_t xs) {
    MtpExperts E{};
    E.gu_type = c.gu; E.d_type = c.dt; E.n_embd = c.n_embd; E.n_ff = c.n_ff;
    const size_t gu = row_bytes(c.gu, c.n_embd) * c.n_ff, d = row_bytes(c.dt, c.n_ff) * c.n_embd;
    E.up_off = gu; E.down_off = 2 * gu; E.blob = (2 * gu + d + 255) / 256 * 256;
    E.base = nullptr;
    const int R = c.T * 8, n_blob = 12;
    std::vector<uint8_t> hb(E.blob * n_blob, 0);
    for (int k = 0; k < n_blob; ++k) {
        uint8_t* b = hb.data() + size_t(k) * E.blob;
        fill_rows(b, c.gu, size_t(c.n_ff), c.n_embd, rng);
        fill_rows(b + E.up_off, c.gu, size_t(c.n_ff), c.n_embd, rng);
        fill_rows(b + E.down_off, c.dt, size_t(c.n_embd), c.n_ff, rng);
    }
    std::vector<float> hx(static_cast<size_t>(c.T) * c.n_embd), hw(static_cast<size_t>(R));
    std::uniform_real_distribution<float> u(-1.0f, 1.0f), uw(0.0f, 1.0f);
    for (auto& v : hx) v = u(rng);
    for (auto& v : hw) v = uw(rng);
    // the blob of each route: a slot per route (duplicates share one when c.dup)
    std::vector<int> blob_of(static_cast<size_t>(R));
    for (int r = 0; r < R; ++r) blob_of[size_t(r)] = c.dup ? int(rng() % 4) : int((r + trial) % n_blob);
    uint8_t *d_blobs = nullptr, *d_slots = nullptr;
    float *d_x = nullptr, *d_w = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
    uint64_t* d_addr = nullptr;
    void *scr0 = nullptr, *scr1 = nullptr;
    const size_t scr = mtp_moe_scratch_bytes(c.T);
    CK(cudaMalloc(&d_blobs, hb.size()));
    CK(cudaMalloc(&d_slots, E.blob * size_t(R)));       // the "cache slots" the async path copies misses into
    CK(cudaMalloc(&d_x, hx.size() * sizeof(float)));
    CK(cudaMalloc(&d_w, hw.size() * sizeof(float)));
    CK(cudaMalloc(&d_y0, hx.size() * sizeof(float)));
    CK(cudaMalloc(&d_y1, hx.size() * sizeof(float)));
    CK(cudaMalloc(&d_addr, size_t(R) * sizeof(uint64_t)));
    CK(cudaMalloc(&scr0, scr));
    CK(cudaMalloc(&scr1, scr));
    CK(cudaMemcpy(d_blobs, hb.data(), hb.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice));
    // reference: every route reads its blob in d_blobs
    std::vector<uint64_t> addr0(static_cast<size_t>(R));
    for (int r = 0; r < R; ++r) addr0[size_t(r)] = uint64_t(uintptr_t(d_blobs + size_t(blob_of[size_t(r)]) * E.blob));
    CK(cudaMemcpy(d_addr, addr0.data(), addr0.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CK(cudaMemsetAsync(scr0, 0xff, scr, s));            // NaN-patterned scratch: every row must be written
    CK(cudaMemsetAsync(d_y0, 0x7f, hx.size() * sizeof(float), s));
    mtp_moe_blobs(E, d_addr, d_x, d_w, c.clamp, d_y0, c.T, scr0, s);
    CK(cudaStreamSynchronize(s));
    CK(cudaGetLastError());
    // candidate: hits = a random subset (grouped launches of at most 8), misses = single routes in random order; miss
    // blobs are copies in d_slots (copied on xs + event when stream2, else before), hits read d_blobs directly
    std::vector<int> perm(static_cast<size_t>(R));
    for (int r = 0; r < R; ++r) perm[size_t(r)] = r;
    std::shuffle(perm.begin(), perm.end(), rng);
    const int n_hits = int(rng() % (size_t(R) + 1));
    std::vector<int> hits(perm.begin(), perm.begin() + n_hits), miss(perm.begin() + n_hits, perm.end());
    std::sort(hits.begin(), hits.end());
    std::vector<uint64_t> addr1(addr0);
    for (int r : miss) addr1[size_t(r)] = uint64_t(uintptr_t(d_slots + size_t(r) * E.blob));
    uint64_t* d_addr1 = nullptr;
    CK(cudaMalloc(&d_addr1, size_t(R) * sizeof(uint64_t)));
    CK(cudaMemcpy(d_addr1, addr1.data(), addr1.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_slots, 0, E.blob * size_t(R)));
    std::vector<cudaEvent_t> ev(miss.size(), nullptr);
    CK(cudaMemsetAsync(scr1, 0xff, scr, s));
    CK(cudaMemsetAsync(d_y1, 0x7f, hx.size() * sizeof(float), s));
    CK(cudaStreamSynchronize(s));
    for (size_t m = 0; m < miss.size(); ++m) {
        const int r = miss[m];
        if (c.stream2) {
            CK(cudaEventCreateWithFlags(&ev[m], cudaEventDisableTiming));
            CK(cudaMemcpyAsync(d_slots + size_t(r) * E.blob, hb.data() + size_t(blob_of[size_t(r)]) * E.blob, E.blob,
                               cudaMemcpyHostToDevice, xs));
            CK(cudaEventRecord(ev[m], xs));
        } else {
            CK(cudaMemcpy(d_slots + size_t(r) * E.blob, hb.data() + size_t(blob_of[size_t(r)]) * E.blob, E.blob,
                          cudaMemcpyHostToDevice));
        }
    }
    for (size_t k = 0; k < hits.size(); k += 8) {       // hit groups (n_routes <= 8)
        MtpRouteList rl{};
        const int n = int(std::min<size_t>(8, hits.size() - k));
        for (int j = 0; j < n; ++j) rl.r[j] = hits[k + size_t(j)];
        mtp_moe_blobs_routes(E, d_addr1, d_x, c.clamp, c.T, rl, n, scr1, s);
    }
    if (hits.empty()) mtp_moe_blobs_routes(E, d_addr1, d_x, c.clamp, c.T, MtpRouteList{}, 0, scr1, s);   // no-op
    for (size_t m = 0; m < miss.size(); ++m) {
        if (c.stream2) CK(cudaStreamWaitEvent(s, ev[m], 0));
        MtpRouteList one{};
        one.r[0] = miss[m];
        mtp_moe_blobs_routes(E, d_addr1, d_x, c.clamp, c.T, one, 1, scr1, s);
    }
    mtp_moe_combine(E, d_w, d_y1, c.T, scr1, s);
    CK(cudaStreamSynchronize(s));
    CK(cudaGetLastError());
    std::vector<float> y0(hx.size()), y1(hx.size());
    CK(cudaMemcpy(y0.data(), d_y0, y0.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y1.data(), d_y1, y1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    ++g_cmp;
    bool finite = true;
    for (float v : y0) finite = finite && std::isfinite(v);
    if (std::memcmp(y0.data(), y1.data(), y0.size() * sizeof(float)) != 0 || !finite) {
        ++g_fail;
        size_t bad = 0;
        for (size_t i = 0; i < y0.size(); ++i) bad += std::memcmp(&y0[i], &y1[i], sizeof(float)) != 0;
        std::fprintf(stderr, "MISMATCH gu=%d d=%d embd=%d ff=%d T=%d clamp=%g dup=%d s2=%d hits=%d: %zu of %zu differ, "
                     "finite=%d\n", c.gu, c.dt, c.n_embd, c.n_ff, c.T, (double) c.clamp, int(c.dup), int(c.stream2),
                     n_hits, bad, y0.size(), int(finite));
    }
    for (auto e : ev) if (e) cudaEventDestroy(e);
    for (void* p : {(void*) d_blobs, (void*) d_slots, (void*) d_x, (void*) d_w, (void*) d_y0, (void*) d_y1,
                    (void*) d_addr, (void*) d_addr1, scr0, scr1})
        cudaFree(p);
}

void argument_checks(cudaStream_t s) {
    MtpExperts E{};
    E.gu_type = 10; E.d_type = 10; E.n_embd = 256; E.n_ff = 256;
    const size_t gu = row_bytes(10, 256) * 256, d = row_bytes(10, 256) * 256;
    E.up_off = gu; E.down_off = 2 * gu; E.blob = (2 * gu + d + 255) / 256 * 256;
    void* scr = nullptr;
    float* x = nullptr;
    uint64_t* a = nullptr;
    CK(cudaMalloc(&scr, mtp_moe_scratch_bytes(1)));
    CK(cudaMalloc(&x, 256 * sizeof(float)));
    CK(cudaMalloc(&a, 8 * sizeof(uint64_t)));
    CK(cudaMemset(scr, 0x5a, mtp_moe_scratch_bytes(1)));
    MtpRouteList rl{};
    mtp_moe_blobs_routes(E, a, x, 1.0f, 1, rl, 0, scr, s);   // n_routes 0: nothing launched
    CK(cudaStreamSynchronize(s));
    std::vector<uint8_t> h(mtp_moe_scratch_bytes(1));
    CK(cudaMemcpy(h.data(), scr, h.size(), cudaMemcpyDeviceToHost));
    ++g_cmp;
    if (std::any_of(h.begin(), h.end(), [](uint8_t v) { return v != 0x5a; })) { ++g_fail; std::fprintf(stderr, "n_routes 0 wrote\n"); }
    auto throws = [&](MtpRouteList l, int n, int T) {
        try { mtp_moe_blobs_routes(E, a, x, 1.0f, T, l, n, scr, s); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    MtpRouteList bad{}; bad.r[0] = 8;
    MtpRouteList neg{}; neg.r[0] = -1;
    MtpRouteList t2{}; t2.r[0] = 16;                     // T = 2 has routes 0..15 (route 15 itself runs in the cases)
    const bool ok = throws(rl, 9, 1) && throws(rl, -1, 1) && throws(bad, 1, 1) && throws(neg, 1, 1) && throws(t2, 1, 2);
    CK(cudaStreamSynchronize(s));
    ++g_cmp;
    if (!ok) { ++g_fail; std::fprintf(stderr, "argument checks failed\n"); }
    cudaFree(scr); cudaFree(x); cudaFree(a);
}
} // namespace

int main(int argc, char** argv) {
    int trials = argc > 1 ? std::atoi(argv[1]) : 12;
    try {
        int n = 0, dev = -1;
        CK(cudaGetDeviceCount(&n));
        for (int i = 0; i < n; ++i) {
            cudaDeviceProp p{};
            CK(cudaGetDeviceProperties(&p, i));
            if (p.major >= 12) { dev = i; std::printf("device %d: %s (cc %d.%d)\n", i, p.name, p.major, p.minor); break; }
        }
        if (dev < 0) throw std::runtime_error("no cc >= 12 device");
        CK(cudaSetDevice(dev));
        cudaStream_t s = nullptr, xs = nullptr;
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&xs, cudaStreamNonBlocking));
        argument_checks(s);
        std::mt19937_64 rng(226201);
        const int shapes[][2] = {{256, 256}, {2048, 1024}, {4096, 2048}, {4096, 1536}};
        long cases = 0;
        for (int gu : {10, 11})
            for (int dt : {10, 11})
                for (auto sh : shapes)
                    for (int T : {1, 2})
                        for (float clamp : {7.0f, std::numeric_limits<float>::infinity()})
                            for (int t = 0; t < trials; ++t) {
                                if ((sh[1] % 256) != 0) continue;
                                Case c{gu, dt, sh[0], sh[1], T, clamp, t % 3 == 0, t % 2 == 1};
                                run_case(c, t, rng, s, xs);
                                ++cases;
                            }
        cudaStreamDestroy(s); cudaStreamDestroy(xs);
        std::printf("mtp_moe_blobs_routes + mtp_moe_combine vs mtp_moe_blobs: %ld cases (types 2x2, 4 shapes, T 1/2, "
                    "clamp 7/inf, dup / distinct blobs, xs copies + events / sync copies), %ld compares, %ld failures\n",
                    cases, g_cmp, g_fail);
        if (g_fail) { std::printf("FAIL\n"); return 1; }
        std::printf("PASS (GPU, no model)\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
