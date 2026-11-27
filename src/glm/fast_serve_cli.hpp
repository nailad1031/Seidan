// src/glm/fast_serve_cli.hpp - GLMNEXT-83 WP5a: the serve's --fast-prefill-* command line and its startup decisions, out
// of serve.cpp so a CPU host test (fast_serve_cli_test.cpp) runs exactly what serve.cpp runs.  Header only, no CUDA, no
// Windows headers, no I/O of its own (lines go to the caller's print callbacks).
//
//   FastServeCli               the --fast-prefill-* values (serve.cpp's Options derives from it: o.fp_dll, o.fp_route...)
//   fast_cli_option            one --fast-prefill-* option (R6's parsing unchanged; WP5a adds optional / calib /
//                              calib-margin / est-scale / fail-limit and restart 2)
//   fast_cli_resolve           the consistency checks after the loop (R6's, unchanged) and the FastRouteConfig
//   fast_cli_optional_requested  --fast-prefill-optional 1 on the command line (a pre-scan, the parse loop's pairing):
//                              then a refused --fast-prefill-* configuration prints E2 (stage=cli) before exit 2
//   fast_cli_checked           runs a parse step; on an exception E2 (optional=1 only) and the same exception rethrown
//   fast_cli_planner_open      FastPlannerC2::open: optional=0 -> R6's exception; optional=1 -> E1 and a soft OFF
//   fast_cli_after_open        after Engine::open: Off / On / Skipped, or R6's "not on" exception (optional=0)
//   fast_cli_on_line           R6's "INFO fast_prefill=1 ..." (+ O1 " fast_prefill_optional=1" with optional=1 only)
//   fast_cli_current_obs       the current path's report to FastPromptDriver::observe_current (calib 1 only)
//
// Defaults (no new flag): every message, line and decision is R6's byte for byte.  The lines' formats are WP2's
// (fast_lend_plan.hpp: fast_open_skipped_line = E1, fast_open_failed_line = E2, fast_open_off_info_line = O2,
// fast_open_on_suffix = O1).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>

#include "strata/glm/fast_lend_plan.hpp"
#include "fast_prefill_route.hpp"
#include "serve_fast_prefill.hpp"
#include "serve_protocol.hpp"

namespace strata::glm::serve {

/// The --fast-prefill-* values.  fp_dll empty = OFF (no other --fast-prefill-* accepted).  -1 = not given.
struct FastServeCli {
    // GLMNEXT-26 gamma0 C3 (opt-in): the fast prefill DLL. fp_dll empty = OFF (no other --fast-prefill-* accepted).
    std::string fp_dll, fp_sha256, fp_permit, fp_owner, fp_report_dir;
    int fp_api = 0, fp_faces = 0, fp_workspaces = 0;      // 0: not given (api 1; faces / workspaces follow the api)
    int fp_min = -1, fp_max = -1, fp_max_passes = -1, fp_restart = -1, fp_reserve_mib = -1, fp_deadline_s = -1;
    double fp_base_tps = -1;
    // GLMNEXT-83 WP5a (opt-in, -1 = not given; the valid ranges are all >= 0)
    int fp_optional = -1;                                 // --fast-prefill-optional 0|1 (FastPrefillOptions::optional)
    int fp_calib = -1;                                    // --fast-prefill-calib 0|1
    double fp_calib_margin = -1;                          // --fast-prefill-calib-margin 0..0.5 (0.10)
    double fp_est_scale = -1;                             // --fast-prefill-est-scale 0.5..2.0 (1.0)
    int fp_fail_limit = -1;                               // --fast-prefill-fail-limit 0..100 (0: off)
    // GLMNEXT-85 Option A (opt-in, -1 = not given): --fast-prefill-vision-prefix 0|1, or (CLI not given, DLL given)
    // SPARSION_FAST_PREFILL_VISION_PREFIX / STRATA_GLM_FAST_PREFILL_VISION_PREFIX through fast_cli_vision_env
    int fp_vision_prefix = -1;
    bool fp_vision_prefix_env = false;                    // the value came from the environment (messages only)
    // GLMNEXT-85 Option B1 (opt-in, -1 = not given): --fast-prefill-vision-full 0|1, or (CLI not given, DLL given)
    // SEIDAN_FAST_PREFILL_VISION_FULL (SPARSION_* / STRATA_GLM_* fallbacks) through fast_cli_vision_full_env
    int fp_vision_full = -1;
    bool fp_vision_full_env = false;                      // the value came from the environment (messages only)
    bool fp_any = false;                                // any --fast-prefill-* given
    FastRouteConfig fp_route;                             // resolved in fast_cli_resolve
};

/// The --help text of the --fast-prefill-* options (one stderr line).
inline const char* fast_cli_help() {
    return "--fast-prefill-dll FILE: opt-in, long text prompts from position 0 through prefix_native.dll "
           "(default OFF; a DLL that fails to load refuses startup unless --fast-prefill-optional 1). With it: "
           "--fast-prefill-sha256 HEX (required) --fast-prefill-api 1|2|v1|v2 (1) --fast-prefill-permit GPU-PERMIT-*.txt "
           "(api 1) --fast-prefill-owner NAME (api 2) --fast-prefill-report-dir DIR (required) --fast-prefill-min N (8192) "
           "--fast-prefill-max N (131072; 262144 only with api 2 and faces 1) --fast-prefill-max-passes N (8) "
           "--fast-prefill-faces 1|2 --fast-prefill-workspaces 1|24 (by api) --fast-prefill-restart 0|1|2 (0; 2: a refused "
           "restart keeps the reused prefix) --fast-prefill-base-tps X (1000; 0: no comparison) --fast-prefill-reserve-mib N "
           "(1088) --fast-prefill-deadline-s N (1800) --fast-prefill-optional 0|1 (0; 1: an unsupported GPU / driver / "
           "environment starts without the DLL after one WARN line; a SHA-256 mismatch or a configuration error still "
           "refuses startup) --fast-prefill-calib 0|1 (0; 1: the estimates follow the measured times) "
           "--fast-prefill-calib-margin X (0.10; 0..0.5) --fast-prefill-est-scale X (1.0; 0.5..2.0) "
           "--fast-prefill-fail-limit N (0: off; 0..100 failed calls in a row stop the fast path) "
           "--fast-prefill-vision-prefix 0|1 (0; 1: an image request's text before its first image through the DLL too, "
           "needs --image-prefix-reuse 1; or SEIDAN_FAST_PREFILL_VISION_PREFIX, the command line wins) "
           "--fast-prefill-vision-full 0|1 (0; 1: a whole image prompt through the DLL's _img_v1 entry, the rows injected "
           "inside the DLL; needs --image-mtp 1 and api 2, else the request falls back to the vision prefix / the current "
           "path; or SEIDAN_FAST_PREFILL_VISION_FULL, the command line wins).\n";
}

/// A finite real number in [lo, hi] (the whole string; NaN / Inf / out of range / trailing text refused).
inline double fast_cli_real(const std::string& s, double lo, double hi, const char* what) {
    const char* p = s.c_str();
    char* end = nullptr;
    const double v = s.empty() ? 0.0 : std::strtod(p, &end);
    if (s.empty() || end == p || *end != '\0' || !std::isfinite(v) || v < lo || v > hi)
        throw std::invalid_argument(std::string(what));
    return v;
}

/// One --fast-prefill-* option (a starts with "--fast-prefill-").  R6's options and messages are unchanged.
inline void fast_cli_option(FastServeCli& o, const std::string& a, const std::string& value) {
    o.fp_any = true;
    if (a == "--fast-prefill-dll") o.fp_dll = value;
    else if (a == "--fast-prefill-sha256") o.fp_sha256 = value;
    else if (a == "--fast-prefill-api") {
        if (value == "1" || value == "v1") o.fp_api = 1;
        else if (value == "2" || value == "v2") o.fp_api = 2;
        else throw std::invalid_argument("--fast-prefill-api must be 1, 2, v1 or v2");
    }
    else if (a == "--fast-prefill-permit") o.fp_permit = value;
    else if (a == "--fast-prefill-owner") o.fp_owner = value;
    else if (a == "--fast-prefill-report-dir") o.fp_report_dir = value;
    else if (a == "--fast-prefill-min") o.fp_min = bounded_int(value, 1, 262144);
    else if (a == "--fast-prefill-max") o.fp_max = bounded_int(value, 1, 262144);
    else if (a == "--fast-prefill-max-passes") o.fp_max_passes = bounded_int(value, 1, 1024);
    else if (a == "--fast-prefill-faces") o.fp_faces = bounded_int(value, 1, 2);
    else if (a == "--fast-prefill-workspaces") {
        o.fp_workspaces = bounded_int(value, 1, 24);
        if (o.fp_workspaces != 1 && o.fp_workspaces != 24) throw std::invalid_argument("--fast-prefill-workspaces must be 1 or 24");
    }
    else if (a == "--fast-prefill-restart") o.fp_restart = bounded_int(value, 0, 2);   // GLMNEXT-83: 2 = N5 (restart_keep)
    else if (a == "--fast-prefill-base-tps") {
        o.fp_base_tps = number(value);
        if (!(o.fp_base_tps >= 0) || o.fp_base_tps > 1e7) throw std::invalid_argument("--fast-prefill-base-tps must be in 0..1e7");
    }
    else if (a == "--fast-prefill-reserve-mib") o.fp_reserve_mib = bounded_int(value, 1, 65536);
    else if (a == "--fast-prefill-deadline-s") o.fp_deadline_s = bounded_int(value, 60, 86400);
    // GLMNEXT-83 WP5a (opt-in)
    else if (a == "--fast-prefill-optional") o.fp_optional = bounded_int(value, 0, 1);
    else if (a == "--fast-prefill-calib") o.fp_calib = bounded_int(value, 0, 1);
    else if (a == "--fast-prefill-calib-margin")
        o.fp_calib_margin = fast_cli_real(value, 0.0, 0.5, "--fast-prefill-calib-margin must be a finite number in 0..0.5");
    else if (a == "--fast-prefill-est-scale")
        o.fp_est_scale = fast_cli_real(value, 0.5, 2.0, "--fast-prefill-est-scale must be a finite number in 0.5..2.0");
    else if (a == "--fast-prefill-fail-limit") o.fp_fail_limit = bounded_int(value, 0, 100);
    else if (a == "--fast-prefill-vision-prefix") o.fp_vision_prefix = bounded_int(value, 0, 1);   // GLMNEXT-85
    else if (a == "--fast-prefill-vision-full") o.fp_vision_full = bounded_int(value, 0, 1);       // GLMNEXT-85 B1
    else throw std::invalid_argument("unknown option " + a);
}

/// After the loop: R6's "no silent OFF, no partial ON" checks (any new flag without --fast-prefill-dll is refused by the
/// first one) and the FastRouteConfig.  Nothing given: nothing checked, the defaults stay.
inline void fast_cli_resolve(FastServeCli& o) {
    if (!o.fp_any) return;                                // GLMNEXT-26 gamma0 C3: no silent OFF, no partial ON
    if (o.fp_dll.empty()) throw std::invalid_argument("--fast-prefill-* options given without --fast-prefill-dll");
    if (o.fp_sha256.empty()) throw std::invalid_argument("--fast-prefill-dll requires --fast-prefill-sha256");
    if (o.fp_report_dir.empty()) throw std::invalid_argument("--fast-prefill-dll requires --fast-prefill-report-dir");
    if (!o.fp_api) o.fp_api = 1;
    if (!o.fp_faces) o.fp_faces = o.fp_api == 2 ? 1 : 2;
    if (!o.fp_workspaces) o.fp_workspaces = o.fp_api == 2 ? 1 : 24;
    const int limit = fast_route_max_limit(o.fp_api, o.fp_faces);
    FastRouteConfig& c = o.fp_route;
    c.max_tokens = o.fp_max < 0 ? limit : o.fp_max;
    if (c.max_tokens > limit)
        throw std::invalid_argument("--fast-prefill-max above " + std::to_string(limit) + " (262144 needs api 2 with faces 1)");
    if (o.fp_min >= 0) c.min_tokens = o.fp_min;
    if (c.min_tokens > c.max_tokens) throw std::invalid_argument("--fast-prefill-min above --fast-prefill-max");
    if (o.fp_max_passes > 0) c.max_passes = o.fp_max_passes;
    if (o.fp_restart >= 0) {
        c.restart = o.fp_restart != 0;                    // 1: R6's restart; 2: restart and N5's restart_keep
        c.restart_keep = o.fp_restart == 2;
    }
    if (o.fp_base_tps >= 0) c.base_tps = o.fp_base_tps;
    if (o.fp_calib >= 0) c.calib = o.fp_calib != 0;       // GLMNEXT-83 WP5a (WP3's FastRouteConfig fields)
    if (o.fp_calib_margin >= 0) c.calib_margin = o.fp_calib_margin;
    if (o.fp_est_scale >= 0) c.est_scale = o.fp_est_scale;
    if (o.fp_fail_limit >= 0) c.fail_limit = o.fp_fail_limit;
    if (o.fp_vision_prefix >= 0) c.vision_prefix = o.fp_vision_prefix != 0;   // GLMNEXT-85 (CLI or environment)
    if (o.fp_vision_full >= 0) c.vision_full = o.fp_vision_full != 0;         // GLMNEXT-85 B1 (CLI or environment)
}

/// GLMNEXT-85 B1: the environment's value of the whole-image-prompt switch (sparsion::getenv_prefixed of
/// STRATA_GLM_FAST_PREFILL_VISION_FULL: SEIDAN_* first, then SPARSION_*, then the legacy name).  Called before
/// fast_cli_resolve.  Used only when --fast-prefill-dll was given and --fast-prefill-vision-full was not (the command
/// line wins); unset / empty: nothing.  "0" or "1" only, anything else refuses startup (no silent OFF).  Never sets
/// fp_any.  No startup precondition: a request the engine cannot take this way (no _img_v1 entry, --image-mtp 0, api 1)
/// is refused before anything changes and falls back (Option A when on, else the current path).
inline void fast_cli_vision_full_env(FastServeCli& o, const char* v) {
    if (o.fp_dll.empty() || o.fp_vision_full >= 0 || !v || !*v) return;
    const std::string s(v);
    if (s != "0" && s != "1")
        throw std::invalid_argument("SEIDAN_FAST_PREFILL_VISION_FULL (STRATA_GLM_FAST_PREFILL_VISION_FULL) must be 0 or 1");
    o.fp_vision_full = s == "1" ? 1 : 0;
    o.fp_vision_full_env = true;
}

/// GLMNEXT-85: the environment's value of the vision prefix switch (sparsion::getenv_prefixed of
/// STRATA_GLM_FAST_PREFILL_VISION_PREFIX: SPARSION_* first, then the legacy STRATA_GLM_* name).  Called before
/// fast_cli_resolve.  Used only when --fast-prefill-dll was given and --fast-prefill-vision-prefix was not (the command
/// line wins); unset / empty: nothing.  "0" or "1" only, anything else refuses startup (no silent OFF).  Never sets
/// fp_any: the environment alone never turns on any --fast-prefill-* check.
inline void fast_cli_vision_env(FastServeCli& o, const char* v) {
    if (o.fp_dll.empty() || o.fp_vision_prefix >= 0 || !v || !*v) return;
    const std::string s(v);
    if (s != "0" && s != "1")
        throw std::invalid_argument("SEIDAN_FAST_PREFILL_VISION_PREFIX (STRATA_GLM_FAST_PREFILL_VISION_PREFIX) must be 0 or 1");
    o.fp_vision_prefix = s == "1" ? 1 : 0;
    o.fp_vision_prefix_env = true;
}

/// GLMNEXT-85: after fast_cli_resolve.  The vision prefix continues an image prompt with
/// Engine::prefill_images_from, which only --image-prefix-reuse 1 opens (and whose span hashes give the split):
/// on without it refuses startup rather than running silently OFF.
inline void fast_cli_vision_check(const FastServeCli& o, bool image_prefix_reuse) {
    if (o.fp_route.vision_prefix && !image_prefix_reuse)
        throw std::invalid_argument(std::string(o.fp_vision_prefix_env ? "SEIDAN_FAST_PREFILL_VISION_PREFIX=1"
                                                                       : "--fast-prefill-vision-prefix 1") +
                                    " requires --image-prefix-reuse 1");
}

/// --fast-prefill-optional 1 on the command line, read with the parse loop's pairing (--serve has no value; --version and
/// --help end the loop; every other option takes the next argument).  The last one wins, as in the loop.  A value the
/// loop would refuse is not "1".
inline bool fast_cli_optional_requested(int argc, const char* const* argv) {
    bool on = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i] ? argv[i] : "";
        if (a == "--serve") continue;
        if (a == "--version" || a == "--help" || a == "-h") break;
        if (++i == argc) break;
        if (a != "--fast-prefill-optional") continue;
        try { on = bounded_int(argv[i] ? argv[i] : "", 0, 1) == 1; } catch (const std::exception&) { on = false; }
    }
    return on;
}

using FastCliPrint = std::function<void(const std::string&)>;

/// E2 for a refused --fast-prefill-* command line: ERROR fast_prefill_open_failed class=config stage=cli code=cli os_error=0
inline std::string fast_cli_e2_line() {
    FastOpenFailure f;
    f.stage = "cli";
    f.code = "cli";
    return fast_open_failed_line(f);
}

/// Runs one --fast-prefill-* parse step.  An exception out of it: E2 (stage=cli) through diag when optional_requested,
/// then the same exception again (the message and exit 2 are R6's).  optional not requested: R6's stderr exactly.
template <class Step> void fast_cli_checked(bool optional_requested, const FastCliPrint& diag, Step&& step) {
    try {
        step();
    } catch (...) {
        if (optional_requested && diag) diag(fast_cli_e2_line());
        throw;
    }
}

/// FastPlannerC2::open for the DLL (open(err) -> bool).  true: opened, fill EngineOptions::fast_prefill.  Failed:
///   optional 0  R6's std::runtime_error("fast prefill planner: <err>")
///   optional 1  E1 (WARN fast_prefill_open_skipped ... stage=planner code=planner, through diag), `skipped` holds the
///               soft OFF status (requested, skipped, unsupported / planner / planner) and false: the caller leaves
///               EngineOptions::fast_prefill at its default (OFF) and the engine opens without the DLL.
/// An exception out of open is not soft: optional 1 prints E2 (stage=planner code=threw, internal) and rethrows.
template <class Open>
bool fast_cli_planner_open(const FastServeCli& o, Open&& open, FastPrefillStatus& skipped, const FastCliPrint& diag) {
    std::string err;
    bool ok = false;
    try {
        ok = open(err);
    } catch (...) {
        if (o.fp_optional == 1 && diag) {
            FastOpenFailure f;
            f.stage = "planner";
            f.code = "threw";
            diag(fast_open_failed_line(f));
        }
        throw;
    }
    if (ok) return true;
    const std::string msg = "fast prefill planner: " + err;
    if (o.fp_optional != 1) throw std::runtime_error(msg);
    FastOpenFailure f;
    f.stage = "planner";
    f.code = "planner";
    f.msg = msg;
    f.class_name = fast_open_class(f);
    if (diag) diag(fast_open_skipped_line(f));
    skipped = FastPrefillStatus{};
    skipped.requested = true;
    skipped.skipped = true;
    skipped.fail_class = f.class_name;
    skipped.stage = f.stage;
    skipped.code = f.code;
    return false;
}

enum class FastStartupMode { Off, On, Skipped };

struct FastStartup {
    FastStartupMode mode = FastStartupMode::Off;
    FastPrefillStatus status;                             ///< Skipped: what O2 reports (the planner's or the engine's)
    bool hook() const { return mode == FastStartupMode::On; }   ///< bind Sequence's fast hooks (FastPromptDriver)
};

/// After Engine::open succeeded.  No DLL: Off.  The planner skipped (optional 1): Skipped with its status.  The DLL on:
/// On.  optional 1 and the engine skipped it (Engine::fast_prefill_status().skipped): Skipped with the engine's status.
/// Otherwise R6's std::runtime_error (the DLL was given but is not on: never run without it).
inline FastStartup fast_cli_after_open(const FastServeCli& o, bool planner_skipped, const FastPrefillStatus& planner_status,
                                       bool engine_on, const FastPrefillStatus& engine_status) {
    FastStartup s;
    if (o.fp_dll.empty()) return s;
    if (o.fp_optional == 1 && planner_skipped) {
        s.mode = FastStartupMode::Skipped;
        s.status = planner_status;
        return s;
    }
    if (engine_on && !planner_skipped) {
        s.mode = FastStartupMode::On;
        return s;
    }
    if (o.fp_optional == 1 && engine_status.skipped) {
        s.mode = FastStartupMode::Skipped;
        s.status = engine_status;
        return s;
    }
    throw std::runtime_error("engine: --fast-prefill-dll given but the fast prefill is not on");
}

/// R6's ON line (no newline): INFO fast_prefill=1 api= faces= workspaces= min= max= max_passes= restart= base_tps=
/// dll_sha256= report_dir=, restart = 0 / 1 as R6 (2 with --fast-prefill-restart 2), then O1 with optional 1 only.
inline std::string fast_cli_on_line(const FastServeCli& o) {
    const int restart = o.fp_route.restart_keep ? 2 : int(o.fp_route.restart);
    const std::string report = fast_info_token(o.fp_report_dir);
    const char* fmt = "INFO fast_prefill=1 api=%d faces=%d workspaces=%d min=%d max=%d max_passes=%d restart=%d base_tps=%.1f "
                      "dll_sha256=%s report_dir=%s";
    const int n = std::snprintf(nullptr, 0, fmt, o.fp_api, o.fp_faces, o.fp_workspaces, o.fp_route.min_tokens,
                                o.fp_route.max_tokens, o.fp_route.max_passes, restart, o.fp_route.base_tps,
                                o.fp_sha256.c_str(), report.c_str());
    std::string line(n > 0 ? size_t(n) : 0, '\0');
    if (n > 0)
        std::snprintf(&line[0], size_t(n) + 1, fmt, o.fp_api, o.fp_faces, o.fp_workspaces, o.fp_route.min_tokens,
                      o.fp_route.max_tokens, o.fp_route.max_passes, restart, o.fp_route.base_tps, o.fp_sha256.c_str(),
                      report.c_str());
    // GLMNEXT-85: " vision_prefix=1" only when on (off: R6's line byte for byte)
    // GLMNEXT-85 B1: " vision_full=1" only when on (after vision_prefix; off: the line is unchanged)
    return line + fast_open_on_suffix(o.fp_optional == 1) + (o.fp_route.vision_prefix ? " vision_prefix=1" : "") +
           (o.fp_route.vision_full ? " vision_full=1" : "");
}

/// The startup line before READY (no newline): On -> fast_cli_on_line, Skipped -> O2, Off -> "" (nothing printed).
inline std::string fast_cli_startup_line(const FastServeCli& o, const FastStartup& s) {
    if (s.mode == FastStartupMode::On) return fast_cli_on_line(o);
    if (s.mode == FastStartupMode::Skipped) return fast_open_off_info_line(s.status);
    return std::string();
}

/// The current path's numbers for FastPromptDriver::observe_current: todo = the tokens read after the reused prefix,
/// ms = prompt_ms without the prompt-end snapshot's save / restore (never below 0).
struct FastCurrentObs {
    int64_t todo = 0;
    double prefill_only_ms = 0;
};
inline FastCurrentObs fast_cli_current_obs(size_t ids, size_t reused, double prompt_ms, double save_ms, double restore_ms) {
    FastCurrentObs x;
    x.todo = int64_t(ids) - int64_t(std::min(ids, reused));
    x.prefill_only_ms = std::max(0.0, prompt_ms - save_ms - restore_ms);
    return x;
}

}  // namespace strata::glm::serve
