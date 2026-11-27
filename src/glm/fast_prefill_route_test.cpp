// GLMNEXT-26 gamma0 C3: every branch of fast_prefill_route() (DESIGN w160 sec.3.5) and the 256K limit rule.
// GLMNEXT-83 WP3: the WP0 defaults, the (current_tps, margin) overload (margin 0 = the R6 rule, monotonic in the margin)
// and restart_keep allowing a restart.  Host only, header only.
#include "fast_prefill_route.hpp"

#include <cstdio>
#include <string>

using namespace strata::glm::serve;

static int g_checks = 0, g_fail = 0;
static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_fail; std::printf("FAIL %s\n", what.c_str()); }
}
static void expect(const FastRouteDecision& d, bool use, bool restart, const char* reason, const std::string& what) {
    check(d.use == use && d.restart == restart && std::string(d.reason) == reason,
          what + ": got use=" + std::to_string(d.use) + " restart=" + std::to_string(d.restart) + " reason=" + d.reason);
}

int main() {
    // the length limit by DLL
    check(fast_route_max_limit(2, 1) == 262144, "v2 + 1 face: 262144");
    check(fast_route_max_limit(2, 2) == 131072, "v2 + 2 faces: 131072");
    check(fast_route_max_limit(1, 2) == 131072, "v1: 131072");
    check(fast_route_max_limit(1, 1) == 131072, "v1 + 1 face (refused at open anyway): 131072");

    FastRouteConfig c;                                     // defaults: min 8192, max 131072, passes 8, base 1000 tok/s
    check(c.min_tokens == 8192 && c.max_tokens == 131072 && c.max_passes == 8 && !c.restart && c.base_tps == 1000.0, "defaults");
    FastRoutePlan ok;
    ok.ok = true; ok.passes = 1; ok.est_s = 20.0;          // 64k: current 65.5 s at 1000 tok/s
    expect(fast_prefill_route(false, c, 65536, 0, false, ok), false, false, "off", "OFF");
    expect(fast_prefill_route(true, c, 65536, 0, true, ok), false, false, "image", "image");
    expect(fast_prefill_route(true, c, 0, 0, false, ok), false, false, "invalid", "n 0");
    expect(fast_prefill_route(true, c, 100, -1, false, ok), false, false, "invalid", "begin < 0");
    expect(fast_prefill_route(true, c, 100, 101, false, ok), false, false, "invalid", "begin > n");
    expect(fast_prefill_route(true, c, 100, 100, false, ok), false, false, "nothing_to_read", "begin == n");
    expect(fast_prefill_route(true, c, 65536, 10, false, ok), false, false, "continued", "begin > 0, restart off");
    expect(fast_prefill_route(true, c, 8191, 0, false, ok), false, false, "below_min", "8191");
    expect(fast_prefill_route(true, c, 8192, 0, false, FastRoutePlan{true, 1, 7.0, ""}), true, false, "fast", "8192 at min (7 s < 8.19 s)");
    expect(fast_prefill_route(true, c, 131072, 0, false, FastRoutePlan{true, 2, 60.0, ""}), true, false, "fast", "131072 at max");
    expect(fast_prefill_route(true, c, 131073, 0, false, ok), false, false, "above_max", "131073");
    {
        FastRoutePlan bad; bad.ok = false; bad.reason = "need_exceeds_lend_cap";
        expect(fast_prefill_route(true, c, 65536, 0, false, bad), false, false, "plan_refused", "plan not ok");
        FastRoutePlan zero; zero.ok = true; zero.passes = 0;
        expect(fast_prefill_route(true, c, 65536, 0, false, zero), false, false, "plan_refused", "plan with 0 passes");
    }
    expect(fast_prefill_route(true, c, 65536, 0, false, FastRoutePlan{true, 8, 20.0, ""}), true, false, "fast", "8 passes");
    expect(fast_prefill_route(true, c, 65536, 0, false, FastRoutePlan{true, 9, 20.0, ""}), false, false, "too_many_passes", "9 passes");
    expect(fast_prefill_route(true, c, 65536, 0, false, FastRoutePlan{true, 1, 65.536, ""}), false, false, "slower_than_current", "equal time");
    expect(fast_prefill_route(true, c, 65536, 0, false, FastRoutePlan{true, 1, 70.0, ""}), false, false, "slower_than_current", "slower");
    {
        FastRouteConfig nb = c; nb.base_tps = 0;           // no comparison
        expect(fast_prefill_route(true, nb, 65536, 0, false, FastRoutePlan{true, 1, 1e9, ""}), true, false, "fast", "base_tps 0");
    }
    {
        FastRouteConfig r = c; r.restart = true;           // R2: whole prompt from 0 when it beats the remainder
        expect(fast_prefill_route(true, r, 65536, 1000, false, FastRoutePlan{true, 1, 20.0, ""}), true, true, "restart", "restart wins");
        // 65536 - 50000 = 15536 tokens at 1000 tok/s = 15.5 s < 20 s fast
        expect(fast_prefill_route(true, r, 65536, 50000, false, FastRoutePlan{true, 1, 20.0, ""}), false, false, "restart_slower", "restart slower");
        expect(fast_prefill_route(true, r, 65536, 0, false, FastRoutePlan{true, 1, 20.0, ""}), true, false, "fast", "restart cfg, begin 0");
        expect(fast_prefill_route(true, r, 65536, 1000, true, FastRoutePlan{true, 1, 20.0, ""}), false, false, "image", "restart, image");
    }
    {
        FastRouteConfig big = c; big.max_tokens = fast_route_max_limit(2, 1);
        expect(fast_prefill_route(true, big, 262144, 0, false, FastRoutePlan{true, 4, 110.0, ""}), true, false, "fast", "256K v2 4 passes");
        expect(fast_prefill_route(true, big, 262145, 0, false, ok), false, false, "above_max", "256K + 1");
    }
    check(fast_route_current_s(1000, 0) == 0 && fast_route_current_s(2000, 1000) == 2.0, "current_s");
    // GLMNEXT-83 WP3
    {
        FastRouteConfig d;
        check(!d.restart_keep && !d.calib && d.calib_margin == 0.10 && d.est_scale == 1.0 && d.fail_limit == 0,
              "WP0 defaults: restart_keep 0, calib 0, margin 0.10, est_scale 1.0, fail_limit 0");
        // margin 0 at base_tps: the R6 rule on every case above that compares
        const FastRoutePlan plans[] = {FastRoutePlan{true, 1, 7.0, ""}, FastRoutePlan{true, 1, 65.536, ""},
                                       FastRoutePlan{true, 1, 70.0, ""}, FastRoutePlan{true, 2, 60.0, ""}};
        const int64_t ns[] = {8192, 65536, 131072};
        bool same = true;
        for (const FastRoutePlan& p : plans)
            for (int64_t n : ns) {
                const FastRouteDecision a = fast_prefill_route(true, c, n, 0, false, p);
                const FastRouteDecision b = fast_prefill_route(true, c, n, 0, false, p, c.base_tps, 0.0);
                same = same && a.use == b.use && a.restart == b.restart && std::string(a.reason) == b.reason;
            }
        check(same, "overload with base_tps and margin 0 = the R6 rule");
        // the margin: 7 s vs 8.192 s at 1000 tok/s; 7 * 1.10 = 7.7 < 8.192 fast, 7 * 1.20 = 8.4 slower
        expect(fast_prefill_route(true, c, 8192, 0, false, FastRoutePlan{true, 1, 7.0, ""}, 1000.0, 0.10), true, false,
               "fast", "margin 0.10: 7.7 < 8.192");
        expect(fast_prefill_route(true, c, 8192, 0, false, FastRoutePlan{true, 1, 7.0, ""}, 1000.0, 0.20), false, false,
               "slower_than_current", "margin 0.20: 8.4 > 8.192");
        // current_tps replaces base_tps in the comparison (base_tps > 0 still gates it)
        expect(fast_prefill_route(true, c, 8192, 0, false, FastRoutePlan{true, 1, 7.0, ""}, 1300.0, 0.0), false, false,
               "slower_than_current", "tps_cur 1300: 6.3 s current < 7 s");
        FastRouteConfig nb = c; nb.base_tps = 0;
        expect(fast_prefill_route(true, nb, 8192, 0, false, FastRoutePlan{true, 1, 1e9, ""}, 1300.0, 0.5), true, false,
               "fast", "base_tps 0: no comparison whatever tps / margin");
        // monotonic: a larger margin never turns a slower decision into a fast one
        bool mono = true;
        for (int i = 0; i < 400 && mono; ++i) {
            const double est = 1.0 + 0.25 * i;
            bool was_fast = true;
            for (int m = 0; m <= 50; ++m) {
                const bool f = fast_prefill_route(true, c, 65536, 0, false, FastRoutePlan{true, 1, est, ""}, 1000.0,
                                                  0.01 * m).use;
                if (f && !was_fast) mono = false;
                was_fast = f;
            }
        }
        check(mono, "margin 0..0.5: monotonic (fast at a margin -> fast at every smaller margin)");
        // restart_keep (--fast-prefill-restart 2) allows a restart like restart (1)
        FastRouteConfig k = c; k.restart_keep = true;
        expect(fast_prefill_route(true, k, 65536, 1000, false, FastRoutePlan{true, 1, 20.0, ""}), true, true, "restart",
               "restart_keep: restart wins");
        expect(fast_prefill_route(true, k, 65536, 50000, false, FastRoutePlan{true, 1, 20.0, ""}), false, false,
               "restart_slower", "restart_keep: restart slower");
        FastRouteConfig both = c; both.restart = true; both.restart_keep = true;
        expect(fast_prefill_route(true, both, 65536, 1000, false, FastRoutePlan{true, 1, 20.0, ""}), true, true,
               "restart", "restart 1 + keep: restart");
        expect(fast_prefill_route(true, c, 65536, 1000, false, FastRoutePlan{true, 1, 20.0, ""}), false, false,
               "continued", "neither: continued (unchanged)");
    }
    std::printf("fast_prefill_route_test: %d checks, %d failed\n", g_checks, g_fail);
    if (g_fail) return 1;
    std::printf("fast_prefill_route_test: %d checks OK\n", g_checks);
    return 0;
}
