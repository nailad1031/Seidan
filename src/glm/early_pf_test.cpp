// W8-COPYADV host test: the early router prefetch's env parse and candidate order (no CUDA).
//   cl /nologo /EHsc /std:c++17 /W4 early_pf_test.cpp && early_pf_test.exe
#include "early_pf.hpp"

#include <cstdio>
#include <vector>

namespace ep = strata::glm::early_pf;
static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL %s\n", what); ++failures; }
}

int main() {
    ep::Config c;
    check(ep::parse("1,2", c, 64, 8) && c.kda == 1 && c.mla == 2 && c.rank == 8 && c.spin_us == 250 && c.on(), "1,2");
    check(ep::parse("1,2,4,100", c, 64, 8) && c.rank == 4 && c.spin_us == 100, "1,2,4,100");
    check(ep::parse("0,0", c, 64, 8) && !c.on(), "0,0 is off");
    check(ep::parse("0,3", c, 64, 8) && c.on() && c.kda == 0 && c.mla == 3, "0,3");
    const char* bad[] = {"", "1", "a,b", "-1,0", "1,2,9", "1,2,0", "1,2,4,6000", "1,2,4,100,5", "1,2x", "1,,2", ",1,2",
                         "1,2,", "65,1", "1, 2", "99999999999999999999,1"};
    for (const char* b : bad) {
        ep::Config d;
        d.kda = 7;
        const bool ok = ep::parse(b, d, 64, 8);
        char msg[96];
        std::snprintf(msg, sizeof msg, "rejects \"%s\"", b);
        check(!ok && d.kda == 7, msg);
    }
    check(!ep::parse(nullptr, c, 64, 8), "rejects null");

    int out[64];
    {   // one token: rank order
        const int32_t ids[8] = {5, 9, 1, 3, 7, 2, 8, 4};
        const int n = ep::candidates(ids, 1, 8, 8, 288, out);
        check(n == 8 && out[0] == 5 && out[1] == 9 && out[7] == 4, "T=1 rank order");
        const int m = ep::candidates(ids, 1, 8, 3, 288, out);
        check(m == 3 && out[0] == 5 && out[2] == 1, "rank cut 3");
    }
    {   // two tokens: shared experts first (by best rank), then the rest by rank, first seen on ties
        const int32_t ids[16] = {10, 11, 12, 13, 14, 15, 16, 17,
                                 20, 13, 21, 22, 10, 23, 24, 25};
        const int n = ep::candidates(ids, 2, 8, 8, 288, out);
        check(n == 14, "T=2 unique count");
        check(out[0] == 10 && out[1] == 13, "T=2 shared first (10 best rank 0, 13 best rank 1)");
        check(out[2] == 20 && out[3] == 11, "T=2 then by best rank (20 r0, 11 r1)");
        check(out[4] == 12 && out[5] == 21, "T=2 equal rank: first seen (12 of token 0, then 21)");
    }
    {   // invalid ids skipped, duplicates within a token counted once per occurrence
        const int32_t ids[8] = {-1, 300, 7, 7, 1, 2, 3, 4};
        const int n = ep::candidates(ids, 1, 8, 8, 288, out);
        check(n == 5 && out[0] == 7, "invalid skipped, 7 counted twice goes first");
    }
    {   // W245 build 6a C2: per-kind layer budget, the 4 configurations over GLM-5.3-Flash's 45 trunk layers
        //   L0..L2 dense; L3..L44 MoE, MLA where il % 4 == 3 (11 layers), KDA otherwise (31 layers)
        struct Case { const char* env; int kda_budget, mla_budget, active; };
        const Case cases[] = {{"0,0", 0, 0, 0}, {"0,1", 0, 1, 11}, {"1,0", 1, 0, 31}, {"1,1", 1, 1, 42}};
        for (const Case& k : cases) {
            ep::Config d;
            char msg[128];
            std::snprintf(msg, sizeof msg, "parse %s", k.env);
            check(ep::parse(k.env, d, 64, 8), msg);
            std::snprintf(msg, sizeof msg, "%s: layer_budget KDA %d / MLA %d", k.env, k.kda_budget, k.mla_budget);
            check(ep::layer_budget(d, true) == k.kda_budget && ep::layer_budget(d, false) == k.mla_budget, msg);
            std::snprintf(msg, sizeof msg, "%s: layer_active KDA / MLA", k.env);
            check(ep::layer_active(d, true) == (k.kda_budget > 0) && ep::layer_active(d, false) == (k.mla_budget > 0), msg);
            int active = 0, active_kda = 0, active_mla = 0;
            for (int il = 0; il < 45; ++il) {
                const bool moe = il >= 3, kda = !(moe && il % 4 == 3);
                const bool on = d.on() && moe && ep::layer_active(d, kda);   // the engine's decode_prefix / moe_block rule
                active += on; active_kda += on && kda; active_mla += on && !kda;
            }
            std::snprintf(msg, sizeof msg, "%s: %d active MoE layers (got %d, KDA %d, MLA %d)", k.env, k.active, active,
                          active_kda, active_mla);
            check(active == k.active, msg);
            std::snprintf(msg, sizeof msg, "%s: on() iff any layer active", k.env);
            check(d.on() == (k.active > 0), msg);
        }
        ep::Config d;
        check(ep::parse("0,1,8,1000", d, 64, 8) && d.kda == 0 && d.mla == 1 && d.rank == 8 && d.spin_us == 1000 && d.on() &&
              !ep::layer_active(d, true) && ep::layer_active(d, false), "0,1,8,1000: KDA off, MLA on, spin 1000");
        check(ep::parse("3,2", d, 64, 8) && ep::layer_budget(d, true) == 3 && ep::layer_budget(d, false) == 2, "3,2 budgets");
        static_assert(ep::layer_budget(ep::Config{}, true) == 0 && !ep::layer_active(ep::Config{}, false), "default off");
    }
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}
