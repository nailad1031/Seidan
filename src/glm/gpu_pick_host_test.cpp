// W8-GPUSAMP host test (CPU only): the logic of gpu_pick.cuh emulated on the host, and the host law over the top rows.
//  1. row pick: per-chunk top 64 by the 64-bit key, then the top 64 of the 4,096 survivors == the order of
//     serve_protocol.hpp distribution()'s partial_sort (score desc, id asc; -0 == +0), ids and value bits;
//  2. distribution_top(top rows) == distribution(full row): ids and probabilities bit for bit, over sampling settings;
//  3. verify_sampling_top == verify_sampling: emitted, accepted and the RNG counter, over many rounds;
//  4. the wide draft pick (64-block argmax + per-lane sequential double sums + the same tree) == the one-CTA
//     argmax_p_kernel's arithmetic (emulated with the same host expf), id and p bits, incl. ties, +-0, -inf, NaN.
// The CUDA kernels themselves are checked on the GPU by gpu_pick_test.cu (window only).
#include "serve_protocol.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace strata::glm::serve;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) { ++failures; std::printf("FAIL %s\n", what); }
}
static uint32_t bits(float x) { uint32_t b; std::memcpy(&b, &x, 4); return b; }
static uint64_t dbits(double x) { uint64_t b; std::memcpy(&b, &x, 8); return b; }

// ---- gpu_pick.cuh row_pick emulation
constexpr int kTop = 64, kChunks = 64, kSort = 4096;
static uint64_t row_key(float x, int i) {
    uint32_t b = bits(x);
    if ((b & 0x7FFFFFFFu) == 0) b = 0;                    // as gpu_pick.cuh (a bit test, FTZ-proof)
    b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return ((uint64_t) b << 32) | (uint64_t) (0xFFFFFFFFu - (uint32_t) i);
}
struct Pick { bool nonfinite; std::vector<int32_t> ids; std::vector<float> vals; };
static Pick emulate_row_pick(const float* x, int n) {
    std::vector<uint64_t> cand;
    bool nf = false;
    const int per = (n + kChunks - 1) / kChunks;
    for (int c = 0; c < kChunks; ++c) {
        std::vector<uint64_t> k(kSort, 0);
        for (int j = 0; j < kSort; ++j) {
            const int i = c * per + j;
            if (j < per && i < n) { if (!std::isfinite(x[i])) nf = true; k[j] = row_key(x[i], i); }
        }
        std::sort(k.begin(), k.end(), std::greater<uint64_t>());
        cand.insert(cand.end(), k.begin(), k.begin() + kTop);
    }
    std::sort(cand.begin(), cand.end(), std::greater<uint64_t>());
    Pick p{nf, {}, {}};
    for (int j = 0; j < kTop; ++j) {
        const int id = (int) (0xFFFFFFFFu - (uint32_t) (cand[j] & 0xFFFFFFFFull));
        p.ids.push_back(id); p.vals.push_back(x[id]);
    }
    return p;
}
static std::vector<int32_t> reference_order(const float* s, int n, int k) {   // distribution()'s partial_sort
    std::vector<int32_t> order(n); std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int32_t a, int32_t b) {
        return s[a] == s[b] ? a < b : s[a] > s[b];
    });
    order.resize(k);
    return order;
}

// ---- argmax_p_kernel emulation (engine.cu): 1,024 lanes
constexpr int kLanes = 1024;
struct DP { int32_t id; float p; };
static DP emulate_argmax_p_1cta(const float* v, int n) {
    std::vector<float> smax(kLanes); std::vector<int> sidx(kLanes); std::vector<double> ssum(kLanes);
    for (int t = 0; t < kLanes; ++t) {
        float m = -INFINITY; int mi = 0x7fffffff;
        for (int i = t; i < n; i += kLanes) { const float x = v[i]; if (x > m) { m = x; mi = i; } }
        smax[t] = m; sidx[t] = mi;
    }
    for (int h = kLanes / 2; h > 0; h >>= 1)
        for (int t = 0; t < h; ++t) {
            const float a = smax[t + h]; const int ai = sidx[t + h];
            if (a > smax[t] || (a == smax[t] && ai < sidx[t])) { smax[t] = a; sidx[t] = ai; }
        }
    const float mx = smax[0];
    for (int t = 0; t < kLanes; ++t) {
        double z = 0;
        for (int i = t; i < n; i += kLanes) z += (double) expf(v[i] - mx);
        ssum[t] = z;
    }
    for (int h = kLanes / 2; h > 0; h >>= 1) for (int t = 0; t < h; ++t) ssum[t] += ssum[t + h];
    return {sidx[0], (float) (1.0 / ssum[0])};
}
static void better(float& m, int& mi, float a, int ai) { if (a > m || (a == m && ai < mi)) { m = a; mi = ai; } }
static DP emulate_draft_pick_wide(const float* v, int n) {
    constexpr int kArgBlocks = 64, kThr = 256, kLanesPerBlock = 32;
    // stage A: 64 blocks of 256 threads, contiguous chunks, strided threads, a 256-tree
    std::vector<float> pm(kArgBlocks); std::vector<int> pi(kArgBlocks);
    const int per = (n + kArgBlocks - 1) / kArgBlocks;
    for (int b = 0; b < kArgBlocks; ++b) {
        std::vector<float> sm(kThr); std::vector<int> si(kThr);
        const int b0 = b * per, b1 = std::min(n, b0 + per);
        for (int t = 0; t < kThr; ++t) {
            float m = -INFINITY; int mi = 0x7fffffff;
            for (int i = b0 + t; i < b1; i += kThr) { const float x = v[i]; if (x > m) { m = x; mi = i; } }
            sm[t] = m; si[t] = mi;
        }
        for (int h = kThr / 2; h > 0; h >>= 1)
            for (int t = 0; t < h; ++t) { float a = sm[t]; int ai = si[t]; better(a, ai, sm[t + h], si[t + h]); sm[t] = a; si[t] = ai; }
        pm[b] = sm[0]; pi[b] = si[0];
    }
    // stage B: a warp over the 64 parts (lane l: parts l, l + 32; then a shuffle-down tree)
    std::vector<float> wm(32); std::vector<int> wi(32);
    for (int l = 0; l < 32; ++l) {
        float m = -INFINITY; int mi = 0x7fffffff;
        for (int k = l; k < kArgBlocks; k += 32) better(m, mi, pm[k], pi[k]);
        wm[l] = m; wi[l] = mi;
    }
    for (int o = 16; o > 0; o >>= 1)
        for (int l = 0; l < 32; ++l) if (l + o < 32) { float a = wm[l]; int ai = wi[l]; better(a, ai, wm[l + o], wi[l + o]); wm[l] = a; wi[l] = ai; }
    const float mx = wm[0]; const int id = wi[0];
    std::vector<double> lane(kLanes);
    const int rounds = (n + kLanes - 1) / kLanes;
    for (int t = 0; t < kLanes; ++t) {
        double z = 0;
        for (int k = 0; k < rounds; ++k) if (t + k * kLanes < n) z += (double) expf(v[t + k * kLanes] - mx);
        lane[t] = z;
    }
    (void) kLanesPerBlock;
    for (int h = kLanes / 2; h > 0; h >>= 1) for (int t = 0; t < h; ++t) lane[t] += lane[t + h];
    return {id, (float) (1.0 / lane[0])};
}

// ---- rows
static std::vector<float> make_row(std::mt19937& g, int n, int kind) {
    std::vector<float> r(n);
    std::normal_distribution<float> nd(0.f, 3.f);
    for (auto& x : r) x = nd(g);
    if (kind == 1) for (auto& x : r) x = std::round(x * 2.f) / 2.f;              // many ties
    if (kind == 2) { for (int i = 0; i < n; i += 7) r[i] = (i & 1) ? -0.0f : 0.0f; for (int i = 0; i < n; i += 5) if (r[i] < 0) r[i] = -0.0f; }
    if (kind == 3) { for (auto& x : r) x = -50.f + nd(g) * 0.01f; r[n / 3] = 12.f; r[n - 1] = 12.f; } // a peaked row with a tie at the top
    if (kind == 4) { for (auto& x : r) x = 0.0f; for (int i = 0; i < n; i += 3) r[i] = -0.0f; }      // all zeros, +-0
    if (kind == 5) { for (auto& x : r) x = nd(g) * 30.f; }                                             // wide (exp over/underflow)
    if (kind == 6) { for (auto& x : r) x = -1.f + nd(g) * 0.001f; for (int i = 0; i < 100; ++i) r[(size_t) i * 997] = (i & 1 ? -1.f : 1.f) * 1e-40f * float(1 + i % 3); r[400] = 0.0f; r[401] = -0.0f; }  // denormals around 0 at the top
    return r;
}

int main(int argc, char** argv) {
    const int n = 154880;
    std::mt19937 g(20261116);
    // 1. row pick order
    for (int kind = 0; kind <= 6; ++kind)
        for (int rep = 0; rep < 3; ++rep) {
            auto r = make_row(g, n, kind);
            auto p = emulate_row_pick(r.data(), n);
            auto ref = reference_order(r.data(), n, kTop);
            bool same = !p.nonfinite && p.ids == ref;
            for (int j = 0; same && j < kTop; ++j) same = bits(p.vals[j]) == bits(r[(size_t) ref[j]]);
            check(same, "row pick == partial_sort order (ids, value bits)");
            check(p.ids[0] == (int32_t) (std::max_element(r.begin(), r.end()) - r.begin()), "row pick argmax == std::max_element");
        }
    {   // a non-finite value is reported
        auto r = make_row(g, n, 0); r[777] = std::numeric_limits<float>::quiet_NaN();
        check(emulate_row_pick(r.data(), n).nonfinite, "NaN reported");
        r[777] = INFINITY; check(emulate_row_pick(r.data(), n).nonfinite, "inf reported");
    }
    // 2./3. host law over the top rows
    std::vector<Sampling> laws;
    for (float t : {0.6f, 1.0f, 0.3f, 2.0f})
        for (float tp : {0.95f, 1.0f, 0.5f})
            for (int tk : {20, 0, 64, 100, 1, 40})
                for (float mp : {0.0f, 0.05f}) {
                    Sampling s; s.temperature = t; s.top_p = tp; s.top_k = tk; s.min_p = mp; s.seed = 20261031; laws.push_back(s);
                }
    int dist_cmp = 0;
    for (int kind = 0; kind <= 6; ++kind) {
        auto r = make_row(g, n, kind);
        auto p = emulate_row_pick(r.data(), n);
        TopRow tr{p.ids.data(), p.vals.data()};
        for (const auto& s : laws) {
            const auto a = distribution(r.data(), n, s);
            const auto b = distribution_top(tr, kTop, n, s);
            bool same = a.ids == b.ids && a.probabilities.size() == b.probabilities.size();
            for (size_t j = 0; same && j < a.probabilities.size(); ++j) same = dbits(a.probabilities[j]) == dbits(b.probabilities[j]);
            check(same, "distribution_top == distribution");
            ++dist_cmp;
        }
    }
    int verify_rounds = 0;
    for (int round = 0; round < 60; ++round) {
        const int count = round % 3;
        std::vector<float> rows;
        std::vector<Pick> picks;
        for (int i = 0; i <= count; ++i) {
            auto r = make_row(g, n, round % 4 == 3 ? 3 : 0);
            picks.push_back(emulate_row_pick(r.data(), n));
            rows.insert(rows.end(), r.begin(), r.end());
        }
        TopRow trs[3];
        for (int i = 0; i <= count; ++i) trs[i] = {picks[i].ids.data(), picks[i].vals.data()};
        int32_t drafts[2] = {picks[0].ids[round % 5 == 0 ? 3 : 0], count > 1 ? picks[1].ids[round % 7 == 0 ? 1 : 0] : 0};
        for (const auto& s0 : {laws[0], laws[13], laws[50]}) {
            Sampling s = s0; s.seed = 1000 + round;
            uint64_t c1 = 5 + round, c2 = 5 + round;
            std::vector<int32_t> e1, e2;
            const std::vector<int64_t> stops = {154827};
            const int a1 = verify_sampling(drafts, count, rows, s, c1, stops, e1);
            const int a2 = verify_sampling_top(drafts, count, trs, kTop, n, s, c2, stops, e2);
            check(a1 == a2 && e1 == e2 && c1 == c2, "verify_sampling_top == verify_sampling");
            ++verify_rounds;
        }
    }
    // 4. draft pick
    int draft_cmp = 0;
    auto cmp_draft = [&](const std::vector<float>& r, const char* what) {
        const DP a = emulate_argmax_p_1cta(r.data(), (int) r.size()), b = emulate_draft_pick_wide(r.data(), (int) r.size());
        check(a.id == b.id && bits(a.p) == bits(b.p), what);
        ++draft_cmp;
    };
    for (int kind = 0; kind <= 6; ++kind) for (int rep = 0; rep < 2; ++rep) cmp_draft(make_row(g, n, kind), "wide draft pick == argmax_p_kernel");
    { std::vector<float> r(n, -INFINITY); cmp_draft(r, "all -inf"); }
    { auto r = make_row(g, n, 0); r[5] = std::numeric_limits<float>::quiet_NaN(); r[90000] = 40.f; cmp_draft(r, "NaN present"); }
    { auto r = make_row(g, n, 0); r[0] = std::numeric_limits<float>::quiet_NaN(); cmp_draft(r, "NaN first"); }
    { std::vector<float> r(n, -INFINITY); r[154879] = 1.f; r[3] = 1.f; cmp_draft(r, "two maxima among -inf"); }
    std::printf("gpu_pick_host_test: %s (row pick rows, %d law comparisons, %d verify rounds, %d draft rows)\n",
                failures ? "FAILED" : "OK", dist_cmp, verify_rounds, draft_cmp);
    // 5. host time between passes (CPU microbench, informational; --no-timing skips): the OFF host work per verify
    // round on T = 1..3 rows (the fresh pageable vector the D2H lands in + its copy, the greedy argmax per row or
    // verify_sampling, the last row into last_logits) against the ON host work (verify_sampling_top / argmax read).
    if (!(argc > 1 && std::strcmp(argv[1], "--no-timing") == 0)) {
        using C = std::chrono::steady_clock;
        std::vector<float> src;
        for (int i = 0; i < 3; ++i) { auto r = make_row(g, n, 0); src.insert(src.end(), r.begin(), r.end()); }
        std::vector<Pick> pk;
        for (int i = 0; i < 3; ++i) pk.push_back(emulate_row_pick(src.data() + (size_t) i * n, n));
        Sampling s; s.temperature = 0.6f; s.top_p = 0.95f; s.top_k = 20; s.seed = 7;
        const std::vector<int64_t> stops = {154827};
        auto median = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        for (int T = 1; T <= 3; ++T) {
            std::vector<double> g_off, s_off, s_on;
            int32_t drafts[2] = {pk[0].ids[0], pk[1].ids[0]};     // accepted drafts: every row is read
            TopRow trs[3];
            for (int i = 0; i < 3; ++i) trs[i] = {pk[(size_t) i].ids.data(), pk[(size_t) i].vals.data()};
            volatile int32_t sink = 0;
            for (int it = 0; it < 60; ++it) {
                auto t0 = C::now();
                {   // OFF greedy: lg (fresh), copy-in, argmax per row, last row into last_logits
                    std::vector<float> lg((size_t) T * n);
                    std::memcpy(lg.data(), src.data(), lg.size() * 4);
                    for (int i = 0; i < T; ++i) sink = sink + (int32_t) (std::max_element(lg.begin() + (size_t) i * n, lg.begin() + (size_t) (i + 1) * n) - lg.begin());
                    std::vector<float> last; last.assign(lg.begin() + (size_t) (T - 1) * n, lg.begin() + (size_t) T * n);
                    sink = sink + (int32_t) last.size();
                }
                auto t1 = C::now();
                {   // OFF sampling: lg (fresh), copy-in, verify_sampling, last row
                    std::vector<float> lg((size_t) T * n);
                    std::memcpy(lg.data(), src.data(), lg.size() * 4);
                    uint64_t c = 1; std::vector<int32_t> em;
                    sink = sink + verify_sampling(drafts, T - 1, lg, s, c, stops, em);
                    std::vector<float> last; last.assign(lg.begin() + (size_t) (T - 1) * n, lg.begin() + (size_t) T * n);
                }
                auto t2 = C::now();
                {   // ON sampling: verify_sampling_top over the mapped rows
                    uint64_t c = 1; std::vector<int32_t> em;
                    sink = sink + verify_sampling_top(drafts, T - 1, trs, kTop, n, s, c, stops, em);
                }
                auto t3 = C::now();
                g_off.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                s_off.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
                s_on.push_back(std::chrono::duration<double, std::micro>(t3 - t2).count());
            }
            std::printf("host_us_median T=%d greedy_off=%.1f sampling_off=%.1f sampling_on=%.1f\n", T, median(g_off),
                        median(s_off), median(s_on));
        }
    }
    return failures ? 1 : 0;
}
