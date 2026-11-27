// W14-MISSSKIP: host test of include/strata/glm/miss_skip.hpp (no GPU, no model).
#include "strata/glm/miss_skip.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using strata::glm::missskip::plan;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    const int ku = 8;
    // 1. one row, weights descending by slot: k=8 skips only slot 7 when it misses; k=7 slots 6-7
    {
        int32_t ids[8] = {10, 11, 12, 13, 14, 15, 16, 17};
        float w[8] = {.62f, .45f, .36f, .30f, .25f, .21f, .17f, .14f};
        bool miss[8] = {true, true, true, true, true, true, true, true}, skip[8];
        float sc[8];
        double sw = 0, tw = 0;
        CHECK(plan(8, ku, ids, w, miss, 8, false, skip, sc, &sw, &tw) == 1);
        CHECK(skip[7] && !skip[6] && sc[7] == 0.f && sc[0] == 1.f);
        CHECK(std::fabs(sw - .14) < 1e-6 && std::fabs(tw - 2.5) < 1e-5);
        sw = tw = 0;
        CHECK(plan(8, ku, ids, w, miss, 7, true, skip, sc, &sw, &tw) == 2);
        CHECK(skip[6] && skip[7] && !skip[5]);
        double kept = 0;
        for (int i = 0; i < 8; ++i) kept += w[i] * sc[i];
        CHECK(std::fabs(kept - 2.5) < 1e-5);                       // renorm keeps the row's weight sum
        // a hit / V100 entry is never skipped, whatever its rank
        miss[7] = false;
        sw = tw = 0;
        CHECK(plan(8, ku, ids, w, miss, 8, false, skip, sc, &sw, &tw) == 0 && sc[7] == 1.f);
    }
    // 2. ranks follow the weights, not the slot order; equal weights: the lower slot ranks higher
    {
        int32_t ids[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        float w[8] = {.1f, .5f, .3f, .3f, .2f, .4f, .6f, .05f};
        bool miss[8] = {true, true, true, true, true, true, true, true}, skip[8];
        float sc[8];
        double sw = 0, tw = 0;
        plan(8, ku, ids, w, miss, 7, false, skip, sc, &sw, &tw);    // ranks: .6 .5 .4 .3(s2) .3(s3) .2 .1 .05
        CHECK(skip[0] && skip[7] && !skip[4] && !skip[2] && !skip[3]);
        float w2[8] = {.3f, .3f, .3f, .3f, .3f, .3f, .3f, .3f};
        sw = tw = 0;
        plan(8, ku, ids, w2, miss, 8, false, skip, sc, &sw, &tw);   // all equal: slot 7 ranks 8th
        CHECK(skip[7] && !skip[6] && !skip[0]);
    }
    // 3. two rows sharing an expert: kept when one row ranks it high (it is copied anyway)
    {
        int32_t ids[16] = {1, 2, 3, 4, 5, 6, 7, 99, 99, 9, 10, 11, 12, 13, 14, 15};
        float w[16] = {.6f, .5f, .4f, .3f, .25f, .2f, .15f, .1f, .7f, .5f, .4f, .3f, .25f, .2f, .15f, .1f};
        bool miss[16], skip[16];
        for (bool& m : miss) m = true;
        float sc[16];
        double sw = 0, tw = 0;
        plan(16, ku, ids, w, miss, 8, false, skip, sc, &sw, &tw);
        CHECK(!skip[7] && !skip[8] && skip[15]);                   // 99 is row 1's top: kept in row 0 too
    }
    // 4. random: invariants (skips are misses, rank >= k, renorm sums, counts)
    {
        std::mt19937 g(20261117);
        std::uniform_real_distribution<float> u(0.f, 1.f);
        long n_skip = 0;
        for (int it = 0; it < 20000; ++it) {
            const int T = 1 + int(g() % 4), ne = T * ku, k = 1 + int(g() % 8);
            const bool rn = g() & 1;
            int32_t ids[32];
            float w[32], sc[32];
            bool miss[32], skip[32];
            for (int t = 0; t < T; ++t)
                for (int r = 0; r < ku; ++r) {
                    ids[t * ku + r] = int(g() % 24);
                    for (int q = 0; q < r; ++q) if (ids[t * ku + q] == ids[t * ku + r]) { ids[t * ku + r] = 100 + t * ku + r; break; }
                    w[t * ku + r] = u(g) < .05f ? .25f : u(g);
                    miss[t * ku + r] = u(g) < .5f;
                }
            double sw = 0, tw = 0;
            const int n = plan(ne, ku, ids, w, miss, k, rn, skip, sc, &sw, &tw);
            int cnt = 0;
            double swc = 0;
            for (int i = 0; i < ne; ++i) {
                if (!skip[i]) continue;
                ++cnt;
                swc += w[i];
                CHECK(miss[i] && sc[i] == 0.f);
                int rank = 1;
                const int t0 = i / ku * ku;
                for (int j = t0; j < t0 + ku; ++j) if (w[j] > w[i] || (w[j] == w[i] && j < i)) ++rank;
                CHECK(rank >= k);
                for (int j = 0; j < ne; ++j) if (ids[j] == ids[i]) CHECK(skip[j]);
            }
            CHECK(cnt == n && std::fabs(swc - sw) < 1e-4);
            for (int t = 0; t < T; ++t) {
                double a = 0, b = 0;
                for (int r = 0; r < ku; ++r) { a += w[t * ku + r]; b += w[t * ku + r] * sc[t * ku + r]; }
                if (rn) { bool any = false; for (int r = 0; r < ku; ++r) any |= sc[t * ku + r] > 0; if (any) CHECK(std::fabs(a - b) < 1e-4 * a + 1e-6); }
                else for (int r = 0; r < ku; ++r) CHECK(sc[t * ku + r] == 0.f || sc[t * ku + r] == 1.f);
            }
            n_skip += n;
        }
        CHECK(n_skip > 0);
        std::printf("random cases: 20000, skipped entries %ld\n", n_skip);
    }
    std::printf(fails ? "miss_skip_test: %d FAILED\n" : "miss_skip_test: all ok\n", fails);
    return fails ? 1 : 0;
}
