// src/glm/fast_prefill_route.hpp - GLMNEXT-26 gamma0 C3: the serve's rule for taking the fast prefill DLL (DESIGN w160
// sec.3.5).  A pure function over plain values so a host test can walk every branch; serve_fast_prefill.hpp calls it with
// Engine::fast_prefill_plan's answer.  Header only, no CUDA, no Windows headers.
#pragma once

#include <cstdint>
#include <string>

namespace strata::glm::serve {

/// The serve flags the rule reads (--fast-prefill-*).
struct FastRouteConfig {
    int min_tokens = 8192;          ///< --fast-prefill-min: below it the current path (switch-over 5.6k-6.3k, DESIGN 3.5 #4)
    int max_tokens = 131072;        ///< --fast-prefill-max: at most fast_route_max_limit(api, faces)
    int max_passes = 8;             ///< --fast-prefill-max-passes: more passes than this -> the current path
    bool restart = false;           ///< --fast-prefill-restart 1 (R2): a continued prompt may be read again from 0
    double base_tps = 1000.0;       ///< --fast-prefill-base-tps: the current path's prefill speed for the comparison
                                    ///< (0 = no comparison: the fast path whenever the plan is ok)
    bool restart_keep = false;      ///< GLMNEXT-83 WP3 (N5): --fast-prefill-restart 2 keeps reused prefix on refusal
    bool calib = false;             ///< GLMNEXT-83 WP3: --fast-prefill-calib 1 enables EMA speed calibration
    double calib_margin = 0.10;     ///< GLMNEXT-83 WP3: --fast-prefill-calib-margin (0..0.5)
    double est_scale = 1.0;         ///< GLMNEXT-83 WP3: --fast-prefill-est-scale (0.5..2.0)
    int fail_limit = 0;             ///< GLMNEXT-83 WP3: --fast-prefill-fail-limit (0 = off; consecutive failed breaker)
    bool vision_prefix = false;     ///< GLMNEXT-85 Option A: --fast-prefill-vision-prefix 1 - an image request's text
                                    ///< prefix [0, first image) through the DLL (needs --image-prefix-reuse 1)
    bool vision_full = false;       ///< GLMNEXT-85 Option B1: --fast-prefill-vision-full 1 - a whole image prompt through
                                    ///< the DLL's _img_v1 entry (refused -> Option A when on, else the current path)
};

/// The length limit by DLL: 262,144 only for DLL v2 with one IQ face (the 256K plan, 4 x 65,536); otherwise 131,072
/// (DLL v1's 2-face plan at 256K needs 820 passes - C2 README sec.0-3).
inline int fast_route_max_limit(int api, int faces) { return api == 2 && faces == 1 ? 262144 : 131072; }

/// What the engine's planner said for the whole prompt (Engine::fast_prefill_plan(n)).
struct FastRoutePlan {
    bool ok = false;
    int passes = 0;
    double est_s = 0;
    std::string reason;
    int iq_chunk = 0;
    bool kv_in_place = false;
    std::string tier;
};

struct FastRouteDecision {
    bool use = false;               ///< call Engine::fast_prefill for the whole prompt
    bool restart = false;           ///< use from position 0 although `begin` > 0 (the sequence is reset first;
                                    ///< restart_keep: only once the engine took the call - N5)
    const char* reason = "off";     ///< the branch taken (INFO fast_prefill_route reason=...)
};

inline double fast_route_current_s(int64_t tokens, double base_tps) {
    return base_tps > 0 ? double(tokens) / base_tps : 0.0;
}

/// n: the request's prompt tokens (all of them); begin: the tokens already in the engine (reused prefix);
/// has_image: an image request; on: the fast prefill DLL is open; plan: the planner's answer for n tokens from 0.
/// GLMNEXT-83 WP3: current_tps is the current path's speed the comparison uses (c.base_tps, or the calibrated tps_cur)
/// and margin the head room the fast path needs (plan.est_s * (1 + margin) < current; 0 = the plain plan.est_s < current).
/// The comparison is on only while c.base_tps > 0.  restart_keep (--fast-prefill-restart 2) allows a restart as restart.
inline FastRouteDecision fast_prefill_route(bool on, const FastRouteConfig& c, int64_t n, int64_t begin, bool has_image,
                                            const FastRoutePlan& plan, double current_tps, double margin) {
    FastRouteDecision d;
    if (!on) { d.reason = "off"; return d; }
    if (has_image) { d.reason = "image"; return d; }
    if (n < 1 || begin < 0 || begin > n) { d.reason = "invalid"; return d; }
    if (begin >= n) { d.reason = "nothing_to_read"; return d; }
    if (begin > 0 && !(c.restart || c.restart_keep)) { d.reason = "continued"; return d; }
    if (n < int64_t(c.min_tokens)) { d.reason = "below_min"; return d; }
    if (n > int64_t(c.max_tokens)) { d.reason = "above_max"; return d; }
    if (!plan.ok) { d.reason = "plan_refused"; return d; }
    if (plan.passes < 1) { d.reason = "plan_refused"; return d; }
    if (plan.passes > c.max_passes) { d.reason = "too_many_passes"; return d; }
    if (c.base_tps > 0) {
        // the current path reads only n - begin tokens; the fast path always reads all n from 0
        const double cur = fast_route_current_s(n - begin, current_tps);
        const double fast = margin > 0 ? plan.est_s * (1.0 + margin) : plan.est_s;
        if (!(fast < cur)) { d.reason = begin > 0 ? "restart_slower" : "slower_than_current"; return d; }
    }
    d.use = true;
    d.restart = begin > 0;
    d.reason = begin > 0 ? "restart" : "fast";
    return d;
}

/// The R6 rule: the comparison at c.base_tps with no margin.
inline FastRouteDecision fast_prefill_route(bool on, const FastRouteConfig& c, int64_t n, int64_t begin, bool has_image,
                                            const FastRoutePlan& plan) {
    return fast_prefill_route(on, c, n, begin, has_image, plan, c.base_tps, 0.0);
}

}  // namespace strata::glm::serve
