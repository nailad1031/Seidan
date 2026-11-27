// GLMNEXT-83 WP3 (PMO_DESIGN_PLAN w278 sec.3.3, sec.5.2 WP3 #1 / #3): FastPrefillCalib alone - the bucket, the fast EMA
// (clamp, outliers, the cold first call), the current-path EMA and its conditions, est_fast / est_tick, the stderr line,
// the margin's monotonic decision, and a synthetic replay: the coefficients move to the true ratios and the progress
// ticker stalls at 99% less often than with the raw estimate.  Host only, header only, deterministic (no clock).
#include "fast_prefill_calib.hpp"
#include "fast_prefill_route.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

using namespace strata::glm::serve;

static int g_checks = 0, g_fail = 0;
static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_fail; std::printf("FAIL %s\n", what.c_str()); }
}
static bool near(double a, double b, double eps = 1e-12) { return std::fabs(a - b) <= eps; }
// the engine's raw formula (fast_lend_plan.hpp fast_prefill_estimate_s), repeated here for the synthetic replay
static double est_raw(int n, int p) { return 7.4 * p + 0.342e-3 * n + 1.5; }

int main() {
    // 1. the bucket
    check(fast_calib_bucket(-3) == 1 && fast_calib_bucket(0) == 1 && fast_calib_bucket(1) == 1 &&
              fast_calib_bucket(2) == 2 && fast_calib_bucket(3) == 3 && fast_calib_bucket(4) == 4 &&
              fast_calib_bucket(5) == 4 && fast_calib_bucket(1000) == 4,
          "bucket: clamp(passes, 1, 4)");
    check(std::string(fast_calib_update_name(FastCalibUpdate::Upd)) == "upd" &&
              std::string(fast_calib_update_name(FastCalibUpdate::Cold)) == "cold" &&
              std::string(fast_calib_update_name(FastCalibUpdate::Outlier)) == "outlier" &&
              std::string(fast_calib_update_name(FastCalibUpdate::Skip)) == "skip",
          "update names: upd / cold / outlier / skip");
    // 2. the start: every k = est_scale, tps_cur = base_tps, cold, nothing counted
    {
        FastPrefillCalib c(1.25, 600.0);
        bool all = true;
        for (int p = 1; p <= 6; ++p) all = all && c.k(p) == 1.25 && c.updates(p) == 0;
        check(all && c.tps_cur() == 600.0 && c.tps_updates() == 0 && c.outliers() == 0 && c.cold(), "start values");
        check(near(c.est_fast(10.0, 2), 12.5), "est_fast = k * est_raw");
        check(near(c.est_tick(10.0, 2), 12.5 * 1.10 + 6.5), "est_tick cold: est_fast * 1.10 + 6.5");
        FastPrefillCalib d;
        check(d.k(1) == 1.0 && d.tps_cur() == 1000.0 && d.est_fast(11.7, 1) == 11.7, "defaults: k 1.0, base 1000, est_fast = raw");
    }
    // 3. the fast EMA
    {
        FastPrefillCalib c(1.0, 600.0);
        check(c.observe_fast(false, 9000.0, 10.0, 1) == FastCalibUpdate::Skip && c.cold() && c.k(1) == 1.0,
              "not fast: skip, still cold, no change");
        check(c.observe_fast(true, 16000.0, 10.0, 1) == FastCalibUpdate::Cold && !c.cold() && c.k(1) == 1.0 &&
                  c.updates(1) == 0 && c.outliers() == 0,
              "first fast call: cold, skipped, now warm");
        check(near(c.est_tick(10.0, 1), 11.0), "est_tick warm: est_fast * 1.10, no cold extra");
        check(c.observe_fast(true, 9000.0, 10.0, 1) == FastCalibUpdate::Upd && near(c.k(1), 0.8 * 1.0 + 0.2 * 0.9) &&
                  c.updates(1) == 1,
              "r 0.9: k1 = 0.8 + 0.18 = 0.98");
        const double k1 = c.k(1);
        check(c.observe_fast(true, 4990.0, 10.0, 1) == FastCalibUpdate::Outlier && c.k(1) == k1 && c.outliers() == 1,
              "r 0.499: outlier, counted, no change");
        check(c.observe_fast(true, 20010.0, 10.0, 1) == FastCalibUpdate::Outlier && c.k(1) == k1 && c.outliers() == 2,
              "r 2.001: outlier");
        check(c.observe_fast(true, 5000.0, 10.0, 1) == FastCalibUpdate::Upd && near(c.k(1), 0.8 * k1 + 0.2 * 0.5),
              "r 0.5 exactly: kept");
        const double k1b = c.k(1);
        check(c.observe_fast(true, 20000.0, 10.0, 1) == FastCalibUpdate::Upd && near(c.k(1), 0.8 * k1b + 0.2 * 2.0),
              "r 2.0 exactly: kept");
        check(c.k(2) == 1.0 && c.k(3) == 1.0 && c.k(4) == 1.0 && c.updates(2) == 0, "other buckets untouched");
        check(c.observe_fast(true, 30000.0, 20.0, 7) == FastCalibUpdate::Upd && near(c.k(4), 0.8 + 0.2 * 1.5) &&
                  c.updates(4) == 1 && c.k(3) == 1.0,
              "7 passes update bucket 4");
        check(c.observe_fast(true, 1000.0, 0.0, 1) == FastCalibUpdate::Skip && c.observe_fast(true, -1.0, 10.0, 1) == FastCalibUpdate::Skip,
              "est_raw 0 / negative ms: skip");
        // the clamp: r 2.0 for ever stays at 1.8; r 0.5 for ever stays at 0.6
        FastPrefillCalib hi(1.0, 600.0), lo(1.0, 600.0);
        hi.observe_fast(true, 1.0, 10.0, 2); lo.observe_fast(true, 1.0, 10.0, 2);     // the cold calls
        for (int i = 0; i < 100; ++i) { hi.observe_fast(true, 20000.0, 10.0, 2); lo.observe_fast(true, 5000.0, 10.0, 2); }
        check(hi.k(2) == 1.8 && lo.k(2) == 0.6, "clamp [0.6, 1.8]");
        // a start outside the clamp (est_scale 0.5) is kept until the first update, which clamps
        FastPrefillCalib s(0.5, 600.0);
        s.observe_fast(true, 1.0, 10.0, 1);
        check(s.k(1) == 0.5 && s.observe_fast(true, 5000.0, 10.0, 1) == FastCalibUpdate::Upd && s.k(1) == 0.6,
              "est_scale 0.5: start 0.5, the first update clamps to 0.6");
    }
    // 4. the current-path EMA and its conditions
    {
        FastPrefillCalib c(1.0, 600.0);
        check(c.observe_current(4095, 1000.0, false, false, false) == FastCalibUpdate::Skip, "todo 4095: skip");
        check(c.observe_current(8192, 10000.0, true, false, false) == FastCalibUpdate::Skip, "image: skip");
        check(c.observe_current(8192, 10000.0, false, true, false) == FastCalibUpdate::Skip, "tried fast: skip");
        check(c.observe_current(8192, 10000.0, false, false, true) == FastCalibUpdate::Skip, "cancelled: skip");
        check(c.observe_current(8192, 0.0, false, false, false) == FastCalibUpdate::Skip, "0 ms: skip");
        check(c.tps_cur() == 600.0 && c.tps_updates() == 0 && c.outliers() == 0, "skips change nothing");
        check(c.observe_current(4096, 4096.0 / 800.0 * 1000.0, false, false, false) == FastCalibUpdate::Upd &&
                  near(c.tps_cur(), 0.8 * 600.0 + 0.2 * 800.0, 1e-9) && c.tps_updates() == 1,
              "todo 4096 at 800 tok/s: tps_cur 640");
        const double t = c.tps_cur();
        check(c.observe_current(8192, 8192.0 / (t / 4.0 - 1.0) * 1000.0, false, false, false) == FastCalibUpdate::Outlier &&
                  c.tps_cur() == t && c.outliers() == 1,
              "below tps_cur / 4: outlier");
        check(c.observe_current(8192, 8192.0 / (t * 4.0 + 1.0) * 1000.0, false, false, false) == FastCalibUpdate::Outlier &&
                  c.outliers() == 2,
              "above tps_cur * 4: outlier");
        FastPrefillCalib none(1.0, 0.0);
        check(none.observe_current(65536, 60000.0, false, false, false) == FastCalibUpdate::Skip && none.tps_cur() == 0.0,
              "base_tps 0: the current side never updates");
        FastPrefillCalib hi(1.0, 4900.0), lo(1.0, 110.0);
        for (int i = 0; i < 50; ++i) {
            hi.observe_current(65536, 65536.0 / (hi.tps_cur() * 3.9) * 1000.0, false, false, false);
            lo.observe_current(65536, 65536.0 / (lo.tps_cur() / 3.9) * 1000.0, false, false, false);
        }
        check(hi.tps_cur() == 5000.0 && lo.tps_cur() == 100.0, "tps clamp [100, 5000]");
    }
    // 5. the stderr line
    {
        FastPrefillCalib c(1.0, 600.0);
        check(c.line() == "INFO fast_prefill_calib k1=1.000 k2=1.000 k3=1.000 k4=1.000 n1=0 n2=0 n3=0 n4=0 tps_cur=600.0 "
                          "tps_n=0 outliers=0",
              "line at start: " + c.line());
        c.observe_fast(true, 1.0, 10.0, 2);
        c.observe_fast(true, 9000.0, 10.0, 2);
        c.observe_current(8192, 8192.0 / 800.0 * 1000.0, false, false, false);
        c.observe_fast(true, 1.0, 10.0, 3);
        check(c.line() == "INFO fast_prefill_calib k1=1.000 k2=0.980 k3=1.000 k4=1.000 n1=0 n2=1 n3=0 n4=0 tps_cur=640.0 "
                          "tps_n=1 outliers=1",
              "line after updates: " + c.line());
    }
    // 6. the margin's decision through fast_prefill_route: est_fast * (1 + margin) < est_cur, monotonic
    {
        FastRouteConfig rc; rc.base_tps = 600.0;
        FastPrefillCalib c(1.0, 600.0);
        c.observe_fast(true, 1.0, 11.7, 1);
        for (int i = 0; i < 30; ++i) c.observe_fast(true, 0.85 * 11.7 * 1000.0, 11.7, 1);   // k1 -> 0.85
        check(std::fabs(c.k(1) - 0.85) < 0.002, "k1 converges to 0.85");
        // 8192 tokens: raw 7.4 + 2.80 + 1.5 = 11.70 s; current 8192 / 600 = 13.65 s
        const double raw = est_raw(8192, 1);
        FastRoutePlan p{true, 1, c.est_fast(raw, 1), ""};
        check(fast_prefill_route(true, rc, 8192, 0, false, p, c.tps_cur(), 0.10).use, "8192: k 0.85, margin 0.10 -> fast (DESIGN 3.3.4)");
        bool mono = true;
        for (int n = 4096; n <= 65536 && mono; n += 512) {
            FastRoutePlan q{true, n > 32768 ? 2 : 1, c.est_fast(est_raw(n, n > 32768 ? 2 : 1), n > 32768 ? 2 : 1), ""};
            bool prev = true;
            for (int m = 0; m <= 50; ++m) {
                const bool f = fast_prefill_route(true, rc, n, 0, false, q, c.tps_cur(), 0.01 * m).use;
                if (f && !prev) mono = false;
                prev = f;
            }
        }
        check(mono, "margin monotonic over n 4k..64k");
    }
    // 7. synthetic replay (DESIGN 3.3.4's form, no production log): 129 calls over the 1..4-pass bands with true ratios
    //    0.92 / 1.12 / 0.95 / 0.90 and +-8% noise, the first call +6 s.  The ticker stalls at 99% when
    //    ms > 0.99 * its estimate: raw (R6) vs est_tick (calib 1).
    {
        uint64_t s = 0x83a3c3e1u;
        auto rnd = [&s] { s = s * 6364136223846793005ull + 1442695040888963407ull; return double(s >> 11) / 9007199254740992.0; };
        const double truth[4] = {0.92, 1.12, 0.95, 0.90};
        FastPrefillCalib c(1.0, 600.0);
        int stall_raw = 0, stall_cal = 0, stall_raw2 = 0, stall_cal2 = 0, calls = 0, calls2 = 0;
        for (int i = 0; i < 129; ++i) {
            const double u = rnd();
            int n, p;
            if (u < 0.45) { n = 8192 + int(rnd() * 57344); p = 1; }            // 8k..64k, 1 pass
            else if (u < 0.97) { n = 65536 + int(rnd() * 65536); p = 2; }      // 64k..128k, 2 passes
            else if (u < 0.985) { n = 131072 + int(rnd() * 65536); p = 3; }
            else { n = 196608 + int(rnd() * 65536); p = 4; }
            const double raw = est_raw(n, p);
            const double tick = c.est_tick(raw, p);
            const double sec = truth[p - 1] * raw * (1.0 + 0.16 * (rnd() - 0.5)) + (i == 0 ? 6.0 : 0.0);
            stall_raw += sec > 0.99 * raw;
            stall_cal += sec > 0.99 * tick;
            if (p == 2) { ++calls2; stall_raw2 += sec > 0.99 * raw; stall_cal2 += sec > 0.99 * tick; }
            ++calls;
            c.observe_fast(true, sec * 1000.0, raw, p);
        }
        std::printf("replay: %d calls, stalls raw %d calib %d; 2-pass %d calls, stalls raw %d calib %d; "
                    "k1 %.3f k2 %.3f k3 %.3f k4 %.3f n %d/%d/%d/%d outliers %d\n",
                    calls, stall_raw, stall_cal, calls2, stall_raw2, stall_cal2, c.k(1), c.k(2), c.k(3), c.k(4),
                    c.updates(1), c.updates(2), c.updates(3), c.updates(4), c.outliers());
        check(std::fabs(c.k(1) - truth[0]) < 0.05 && std::fabs(c.k(2) - truth[1]) < 0.05,
              "replay: k1 / k2 move to the true ratios (+-0.05)");
        check(c.updates(1) + c.updates(2) + c.updates(3) + c.updates(4) == calls - 1 && c.outliers() == 0,
              "replay: every call but the cold one updated");
        check(stall_cal * 3 <= stall_raw && stall_cal2 * 3 <= stall_raw2,
              "replay: 99% stalls at most a third of the raw estimate's (all and 2-pass)");
        // calib 0 (est_scale 1): est_fast is the raw estimate, so the R6 count is what the driver sees
        FastPrefillCalib off;
        check(off.est_fast(est_raw(100000, 2), 2) == est_raw(100000, 2), "calib 0 default: est_fast == raw");
    }
    // 8. non-finite (NaN / +-Inf) & subnormal underflow guards (WP3 R1 Must-1)
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        FastPrefillCalib bad_ctor(nan, inf);
        check(bad_ctor.k(1) == 1.0 && bad_ctor.tps_cur() == 0.0, "ctor non-finite est_scale/base_tps normalized");
        FastPrefillCalib bad_ctor2(-2.0, -5.0);
        check(bad_ctor2.k(1) == 1.0 && bad_ctor2.tps_cur() == 0.0, "ctor non-positive est_scale/base_tps normalized");

        FastPrefillCalib c(1.0, 600.0);
        c.observe_fast(true, 10000.0, 10.0, 1);   // consume cold
        check(c.observe_fast(true, inf, inf, 1) == FastCalibUpdate::Skip, "fast (+Inf, +Inf): skip, not NaN poison");
        check(c.observe_fast(true, inf, 10.0, 1) == FastCalibUpdate::Skip, "fast (+Inf, 10): skip, not outlier");
        check(c.observe_fast(true, 10000.0, inf, 1) == FastCalibUpdate::Skip, "fast (10000, +Inf): skip, not outlier");
        check(c.observe_fast(true, nan, 10.0, 1) == FastCalibUpdate::Skip, "fast (NaN, 10): skip");
        check(c.observe_fast(true, 10000.0, nan, 1) == FastCalibUpdate::Skip, "fast (10000, NaN): skip");
        check(c.observe_fast(true, -inf, 10.0, 1) == FastCalibUpdate::Skip, "fast (-Inf, 10): skip");
        check(c.observe_fast(true, 10000.0, -inf, 1) == FastCalibUpdate::Skip, "fast (10000, -Inf): skip");
        check(c.observe_fast(true, 1e308, 1e-308, 1) == FastCalibUpdate::Skip, "fast overflow ratio: skip");
        check(std::isfinite(c.k(1)) && c.k(1) == 1.0 && c.updates(1) == 0 && c.outliers() == 0,
              "fast non-finite inputs leave k/updates/outliers intact");

        check(c.observe_current(8192, inf, false, false, false) == FastCalibUpdate::Skip, "current +Inf ms: skip");
        check(c.observe_current(8192, -inf, false, false, false) == FastCalibUpdate::Skip, "current -Inf ms: skip");
        check(c.observe_current(8192, nan, false, false, false) == FastCalibUpdate::Skip, "current NaN ms: skip");
        check(c.observe_current(8192, 1e-310, false, false, false) == FastCalibUpdate::Skip,
              "current subnormal ms underflowing sec to 0: skip");
        check(c.observe_current(8192, std::numeric_limits<double>::denorm_min(), false, false, false) == FastCalibUpdate::Skip,
              "current denorm_min ms: skip");
        check(std::isfinite(c.tps_cur()) && c.tps_cur() == 600.0 && c.tps_updates() == 0 && c.outliers() == 0,
              "current non-finite/subnormal inputs leave tps/updates/outliers intact");
    }
    std::printf("fast_prefill_calib_test: %d checks, %d failed\n", g_checks, g_fail);
    if (g_fail) return 1;
    std::printf("fast_prefill_calib_test: %d checks OK\n", g_checks);
    return 0;
}
