// W8-SMALL: CPU-only check that the opt-in small kernels' orders give the production kernels' results.
// The GPU kernels are emulated lane by lane in plain C++ (IEEE float / double, no FTZ): this checks the
// algorithms (selection order, partitions, reduction trees), not the GPU's instructions (that is
// strata-glm-small-kernels-test, on the GPU).  rc 0 = all equal.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

constexpr int kExperts = 288, kUsed = 8, kVocab = 154880;
int g_fail = 0, g_cases = 0;
void check(bool ok, const char* what, int cas) {
    ++g_cases;
    if (!ok) { ++g_fail; std::printf("DIFFERENT: %s case %d\n", what, cas); }
}
bool same(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }

// ---- router_select_kernel (kernels.cu:359-393): 32 lanes, lane owns e = lane, lane + 32, ...; xor tree --------
void select_warp(const std::vector<float>& sel, int (&ids)[kUsed]) {
    unsigned taken[32][(kExperts + 31) / 32] = {};
    for (int r = 0; r < kUsed; ++r) {
        float best[32]; int bi[32];
        for (int lane = 0; lane < 32; ++lane) {
            best[lane] = -std::numeric_limits<float>::infinity(); bi[lane] = kExperts;
            for (int j = 0, e = lane; e < kExperts; ++j, e += 32)
                if (!(taken[lane][j] & 1u) && (sel[e] > best[lane] || (sel[e] == best[lane] && e < bi[lane]))) {
                    best[lane] = sel[e]; bi[lane] = e;
                }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float nb[32]; int ni[32];
            for (int lane = 0; lane < 32; ++lane) {
                const float ob = best[lane ^ o]; const int oi = bi[lane ^ o];
                nb[lane] = best[lane]; ni[lane] = bi[lane];
                if (ob > best[lane] || (ob == best[lane] && oi < bi[lane])) { nb[lane] = ob; ni[lane] = oi; }
            }
            std::copy(nb, nb + 32, best); std::copy(ni, ni + 32, bi);
        }
        ids[r] = bi[0];
        for (int lane = 0; lane < 32; ++lane) {
            if (bi[lane] != bi[0]) { std::printf("lanes disagree\n"); ++g_fail; }
            if (bi[lane] < kExperts && (bi[lane] & 31) == lane) taken[lane][bi[lane] >> 5] |= 1u;
        }
    }
}
// router_select_par_kernel: rank per expert
void select_rank(const std::vector<float>& sel, int (&ids)[kUsed]) {
    for (int r = 0; r < kUsed; ++r) ids[r] = -1;
    for (int e = 0; e < kExperts; ++e) {
        const float me = sel[e];
        int rank = 0;
        for (int j = 0; j < kExperts; ++j) rank += (sel[j] > me || (sel[j] == me && j < e)) ? 1 : 0;
        if (rank < kUsed) ids[rank] = e;
    }
}

void router_tests(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float inf = std::numeric_limits<float>::infinity();
    for (int cas = 0; cas < 3000; ++cas) {
        std::vector<float> sel(kExperts);
        const int kind = cas % 6;
        for (int e = 0; e < kExperts; ++e) {
            float x = nd(rng);
            if (kind == 1) x = std::round(x * 2.0f) / 2.0f;                 // many ties
            if (kind == 2) x = (rng() % 3 == 0) ? ((rng() & 1) ? 0.0f : -0.0f) : -std::fabs(x);   // +-0 at the top
            if (kind == 3 && rng() % 10 == 0) x = (rng() & 1) ? inf : -inf;
            if (kind == 4) x = -inf;                                         // every sel -inf
            if (kind == 5) x = (rng() % 50 == 0) ? 1.0f : -inf;              // fewer than 8 finite
            sel[(size_t) e] = x;
        }
        int a[kUsed], b[kUsed];
        select_warp(sel, a);
        select_rank(sel, b);
        check(std::equal(a, a + kUsed, b), "router order", cas);
    }
}

// ---- argmax_p: engine.cu argmax_p_kernel vs argmax_p_split (kernels.cu) --------------------------------------
struct Pick { float m; int i; };
bool better(float a, int ai, float m, int mi) { return a > m || (a == m && ai < mi); }
float fexp(float x) { return std::exp(x); }   // any fixed function: both sides call it on the same floats

void argmax_orig(const std::vector<float>& v, int& id, double& p) {
    const int n = (int) v.size(), B = 1024;
    std::vector<float> sm(B); std::vector<int> si(B); std::vector<double> ss(B);
    for (int t = 0; t < B; ++t) {
        float m = -std::numeric_limits<float>::infinity(); int mi = 0x7fffffff;
        for (int i = t; i < n; i += B) if (v[(size_t) i] > m) { m = v[(size_t) i]; mi = i; }
        sm[(size_t) t] = m; si[(size_t) t] = mi;
    }
    for (int h = B / 2; h > 0; h >>= 1)
        for (int t = 0; t < h; ++t)
            if (better(sm[(size_t) (t + h)], si[(size_t) (t + h)], sm[(size_t) t], si[(size_t) t])) {
                sm[(size_t) t] = sm[(size_t) (t + h)]; si[(size_t) t] = si[(size_t) (t + h)];
            }
    const float mx = sm[0];
    for (int t = 0; t < B; ++t) {
        double z = 0;
        for (int i = t; i < n; i += B) z += (double) fexp(v[(size_t) i] - mx);
        ss[(size_t) t] = z;
    }
    for (int h = B / 2; h > 0; h >>= 1) for (int t = 0; t < h; ++t) ss[(size_t) t] += ss[(size_t) (t + h)];
    id = si[0]; p = 1.0 / ss[0];
}

void argmax_split(const std::vector<float>& v, int& id, double& p) {
    const int n = (int) v.size(), MT = 256, B = 1024, U = 8;
    const int blocks = std::max(1, std::min(64, (n + MT - 1) / MT));
    std::vector<Pick> part((size_t) blocks);
    for (int b = 0; b < blocks; ++b) {
        std::vector<float> sm(MT); std::vector<int> si(MT);
        for (int t = 0; t < MT; ++t) {
            float m = -std::numeric_limits<float>::infinity(); int mi = 0x7fffffff;
            for (int i = b * MT + t; i < n; i += blocks * MT) if (v[(size_t) i] > m) { m = v[(size_t) i]; mi = i; }
            sm[(size_t) t] = m; si[(size_t) t] = mi;
        }
        for (int h = MT / 2; h > 0; h >>= 1)
            for (int t = 0; t < h; ++t)
                if (better(sm[(size_t) (t + h)], si[(size_t) (t + h)], sm[(size_t) t], si[(size_t) t])) {
                    sm[(size_t) t] = sm[(size_t) (t + h)]; si[(size_t) t] = si[(size_t) (t + h)];
                }
        part[(size_t) b] = {sm[0], si[0]};
    }
    float mx = part[0].m; int mi = part[0].i;
    for (int b = 1; b < blocks; ++b) if (better(part[(size_t) b].m, part[(size_t) b].i, mx, mi)) { mx = part[(size_t) b].m; mi = part[(size_t) b].i; }
    std::vector<double> ss(B);
    for (int u = 0; u < B; ++u) {
        double z = 0; int i = u;
        for (; i + (U - 1) * B < n; i += U * B) {
            float x[U];
            for (int r = 0; r < U; ++r) x[r] = v[(size_t) (i + r * B)];
            for (int r = 0; r < U; ++r) z += (double) fexp(x[r] - mx);
        }
        for (; i < n; i += B) z += (double) fexp(v[(size_t) i] - mx);
        ss[(size_t) u] = z;
    }
    for (int h = B / 2; h > 0; h >>= 1) for (int t = 0; t < h; ++t) ss[(size_t) t] += ss[(size_t) (t + h)];
    id = mi; p = 1.0 / ss[0];
}

void argmax_tests(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 3.0f);
    const float inf = std::numeric_limits<float>::infinity();
    const int sizes[] = {kVocab, kVocab, kVocab, 1, 255, 1023, 1024, 1025, 8191, 8193, 16384, 65537};
    int cas = 0;
    for (int n : sizes) for (int kind = 0; kind < 6; ++kind, ++cas) {
        std::vector<float> v((size_t) n);
        for (float& x : v) x = nd(rng);
        if (kind == 1) for (int k = 0; k < 4; ++k) v[(size_t) (rng() % n)] = 40.0f;          // ties at the max
        if (kind == 2) { for (float& x : v) x = -std::fabs(x); v[(size_t) (rng() % n)] = 0.0f; v[(size_t) (rng() % n)] = -0.0f; }
        if (kind == 3) for (float& x : v) x = -inf;
        if (kind == 4) { v[(size_t) (rng() % n)] = std::nanf(""); v[(size_t) (rng() % n)] = inf; }
        if (kind == 5) for (float& x : v) x = std::round(x);                                 // many ties
        int a, b; double pa, pb;
        argmax_orig(v, a, pa);
        argmax_split(v, b, pb);
        const float fa = (float) pa, fb = (float) pb;
        // NaN p (an inf / NaN input): the payload is the host compiler's choice (/fp:precise may vectorize one side);
        // the GPU test compares those bits too.  Here: both NaN counts as the same result.
        check(a == b && (same(fa, fb) || (std::isnan(fa) && std::isnan(fb))), "argmax (id, p)", cas);
    }
}

// ---- KDA norms: block_sum over 128 threads (4 warps) vs the split CTA's one warp ---------------------------------
float warp_sum32(const float (&v)[32], int lane) {   // xor tree as seen by `lane`
    float x[32];
    std::copy(v, v + 32, x);
    for (int o = 16; o > 0; o >>= 1) {
        float y[32];
        for (int l = 0; l < 32; ++l) y[l] = x[l] + x[l ^ o];
        std::copy(y, y + 32, x);
    }
    return x[lane];
}
void kda_tests(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int cas = 0; cas < 2000; ++cas) {
        float q[128];
        for (float& x : q) x = nd(rng) * (cas % 3 == 0 ? 1e-3f : 1.0f);
        // block_sum: red[w] = lane 0's warp_sum of warp w; s = 0 + red[0] + ... + red[3]
        float red[4];
        for (int w = 0; w < 4; ++w) { float sq[32]; for (int l = 0; l < 32; ++l) sq[l] = q[32 * w + l] * q[32 * w + l]; red[w] = warp_sum32(sq, 0); }
        float s0 = 0.0f; for (int w = 0; w < 4; ++w) s0 += red[w];
        // split: lane L's warp_sum of segment w, broadcast from lane 0; same sum order
        float s1 = 0.0f;
        for (int w = 0; w < 4; ++w) {
            float sq[32]; for (int l = 0; l < 32; ++l) sq[l] = q[32 * w + l] * q[32 * w + l];
            const float lane0 = warp_sum32(sq, 0);
            for (int l = 1; l < 32; ++l) if (!same(warp_sum32(sq, l), lane0)) { check(false, "xor tree lanes", cas); break; }
            s1 += lane0;
        }
        check(same(s0, s1), "KDA norm sum", cas);
    }
}

}  // namespace

int main() {
    std::mt19937 rng(20261116);
    router_tests(rng);
    argmax_tests(rng);
    kda_tests(rng);
    std::printf("%s: %d of %d cases different\n", g_fail ? "FAIL" : "PASS", g_fail, g_cases);
    return g_fail ? 1 : 0;
}
