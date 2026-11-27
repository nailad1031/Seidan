// GLMNEXT-83 WP5a (PMO_DESIGN_PLAN w278 sec.3.2.3-3.2.4, sec.3.3.1, sec.3.4.1, sec.5.2 WP5 #1, appendix A / B): the serve's
// --fast-prefill-* command line and startup decisions (fast_serve_cli.hpp, what serve.cpp runs) on the host: R6's
// parsing and messages unchanged, the six new / widened flags (optional, calib, calib-margin, est-scale, fail-limit,
// restart 0|1|2) with their ranges and NaN / Inf refusals, "no --fast-prefill-* without --fast-prefill-dll", E2 on a
// refused command line with optional 1 only, the planner's soft OFF (E1), the ON line (R6 byte for byte, + O1), O2, the
// current path's report for observe_current and the --help text.  Host only, header only, no CUDA, deterministic.
#include "fast_serve_cli.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::glm;
using namespace strata::glm::serve;

static int g_checks = 0, g_fail = 0;
static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_fail; std::printf("FAIL %s\n", what.c_str()); }
}
static bool has(const std::string& s, const std::string& x) { return s.find(x) != std::string::npos; }

static const std::string kSha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

/// serve.cpp's options() loop for the --fast-prefill-* part, step for step (the other options are skipped with their
/// value; --serve has none): the pre-scan, the missing value E2, fast_cli_checked(fast_cli_option), fast_cli_resolve.
struct Parsed {
    FastServeCli o;
    bool threw = false;
    std::string what;
    std::vector<std::string> diag;   // the stderr lines (E2)
};
static Parsed parse_like_serve(std::vector<std::string> args) {
    Parsed p;
    std::vector<const char*> argv{"strata-glm-serve.exe"};
    for (const auto& a : args) argv.push_back(a.c_str());
    const int argc = int(argv.size());
    const bool req = fast_cli_optional_requested(argc, argv.data());
    const FastCliPrint diag = [&p](const std::string& s) { p.diag.push_back(s); };
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--serve") continue;
            if (++i == argc) {
                if (req && a.rfind("--fast-prefill-", 0) == 0) diag(fast_cli_e2_line());
                throw std::invalid_argument("missing value for " + a);
            }
            const std::string value = argv[i];
            if (a.rfind("--fast-prefill-", 0) == 0) fast_cli_checked(req, diag, [&] { fast_cli_option(p.o, a, value); });
        }
        if (p.o.fp_any) fast_cli_checked(req, diag, [&] { fast_cli_resolve(p.o); });
    } catch (const std::exception& e) {
        p.threw = true;
        p.what = e.what();
    }
    return p;
}
static std::vector<std::string> base_args() {
    return {"--fast-prefill-dll", "C:/x/prefix_native.dll", "--fast-prefill-sha256", kSha, "--fast-prefill-report-dir",
            "C:/x/fastpf"};
}
static std::vector<std::string> with(std::vector<std::string> a, std::initializer_list<std::string> more) {
    for (const auto& m : more) a.push_back(m);
    return a;
}
static const std::string kE2 = "ERROR fast_prefill_open_failed class=config stage=cli code=cli os_error=0";

/// R6's ON line, the literal printf of serve.cpp before WP5a (restart = int(bool)).
static std::string r6_on_line(const FastServeCli& o) {
    char b[2048];
    std::snprintf(b, sizeof b, "INFO fast_prefill=1 api=%d faces=%d workspaces=%d min=%d max=%d max_passes=%d restart=%d base_tps=%.1f "
                  "dll_sha256=%s report_dir=%s", o.fp_api, o.fp_faces, o.fp_workspaces, o.fp_route.min_tokens,
                  o.fp_route.max_tokens, o.fp_route.max_passes, int(o.fp_route.restart), o.fp_route.base_tps,
                  o.fp_sha256.c_str(), fast_info_token(o.fp_report_dir).c_str());
    return b;
}
static bool same_route(const FastRouteConfig& a, const FastRouteConfig& b) {
    return a.min_tokens == b.min_tokens && a.max_tokens == b.max_tokens && a.max_passes == b.max_passes &&
           a.restart == b.restart && a.base_tps == b.base_tps && a.restart_keep == b.restart_keep && a.calib == b.calib &&
           a.calib_margin == b.calib_margin && a.est_scale == b.est_scale && a.fail_limit == b.fail_limit;
}

int main() {
    // 1. nothing given: nothing parsed, nothing checked, R6's defaults, no line, no hook
    {
        const Parsed p = parse_like_serve({"--pack", "D:/pack", "--context", "262144", "--serve"});
        check(!p.threw && !p.o.fp_any && p.diag.empty(), "no --fast-prefill-*: accepted, nothing on stderr");
        check(same_route(p.o.fp_route, FastRouteConfig{}), "no --fast-prefill-*: the route config is the default");
        check(p.o.fp_optional == -1 && p.o.fp_calib == -1 && p.o.fp_calib_margin == -1 && p.o.fp_est_scale == -1 &&
                  p.o.fp_fail_limit == -1 && p.o.fp_restart == -1,
              "no --fast-prefill-*: every new field 'not given'");
        const FastStartup s = fast_cli_after_open(p.o, false, FastPrefillStatus{}, false, FastPrefillStatus{});
        check(s.mode == FastStartupMode::Off && !s.hook() && fast_cli_startup_line(p.o, s).empty(),
              "no DLL: Off, no hook, no startup line");
    }
    // 2. R6's production flags (example 256K config's eleven pairs): the route and the ON line byte for byte
    {
        const Parsed p = parse_like_serve({"--fast-prefill-dll", "C:/path/to/fastpf/prefix_native.dll",
                                           "--fast-prefill-sha256", kSha, "--fast-prefill-api", "2",
                                           "--fast-prefill-report-dir", "C:/path/to/fastpf",
                                           "--fast-prefill-max", "262144", "--fast-prefill-faces", "1",
                                           "--fast-prefill-workspaces", "1", "--fast-prefill-restart", "1",
                                           "--fast-prefill-min", "8192", "--fast-prefill-base-tps", "600",
                                           "--fast-prefill-owner", "strata-glm-serve"});
        check(!p.threw && p.diag.empty(), "R6 production flags: accepted, nothing on stderr");
        const FastRouteConfig& c = p.o.fp_route;
        check(c.min_tokens == 8192 && c.max_tokens == 262144 && c.max_passes == 8 && c.restart && !c.restart_keep &&
                  c.base_tps == 600.0 && !c.calib && c.calib_margin == 0.10 && c.est_scale == 1.0 && c.fail_limit == 0,
              "R6 production flags: restart 1 = R6's restart, every WP3 field at its default");
        const std::string on = fast_cli_on_line(p.o);
        check(on == r6_on_line(p.o), "R6 production flags: the ON line is R6's byte for byte");
        check(on == "INFO fast_prefill=1 api=2 faces=1 workspaces=1 min=8192 max=262144 max_passes=8 restart=1 base_tps=600.0 "
                    "dll_sha256=" + kSha + " report_dir=C:/path/to/fastpf",
              "R6 production flags: the ON line literal");
        const FastStartup s = fast_cli_after_open(p.o, false, FastPrefillStatus{}, true, FastPrefillStatus{});
        check(s.mode == FastStartupMode::On && s.hook() && fast_cli_startup_line(p.o, s) == on,
              "R6 ON: hook bound, the startup line is the ON line (no O1)");
        bool threw = false;
        std::string what;
        try { (void)fast_cli_after_open(p.o, false, FastPrefillStatus{}, false, FastPrefillStatus{}); }
        catch (const std::runtime_error& e) { threw = true; what = e.what(); }
        check(threw && what == "engine: --fast-prefill-dll given but the fast prefill is not on",
              "R6: DLL given but not on -> R6's exception");
        FastPrefillStatus st;
        st.skipped = true;   // the engine cannot report skipped without optional, but even then optional 0 refuses
        threw = false;
        try { (void)fast_cli_after_open(p.o, false, FastPrefillStatus{}, false, st); } catch (const std::runtime_error&) { threw = true; }
        check(threw, "optional not given: a skipped status still refuses (R6)");
    }
    // 2b. R6's messages for R6's refusals are unchanged and no E2 without optional 1
    {
        struct Case { std::vector<std::string> args; std::string what; };
        const std::vector<Case> cases = {
            {{"--fast-prefill-min", "8192"}, "--fast-prefill-* options given without --fast-prefill-dll"},
            {{"--fast-prefill-dll", "x.dll"}, "--fast-prefill-dll requires --fast-prefill-sha256"},
            {{"--fast-prefill-dll", "x.dll", "--fast-prefill-sha256", kSha}, "--fast-prefill-dll requires --fast-prefill-report-dir"},
            {with(base_args(), {"--fast-prefill-max", "262144"}), "--fast-prefill-max above 131072 (262144 needs api 2 with faces 1)"},
            {with(base_args(), {"--fast-prefill-min", "9000", "--fast-prefill-max", "8000"}), "--fast-prefill-min above --fast-prefill-max"},
            {with(base_args(), {"--fast-prefill-api", "3"}), "--fast-prefill-api must be 1, 2, v1 or v2"},
            {with(base_args(), {"--fast-prefill-workspaces", "2"}), "--fast-prefill-workspaces must be 1 or 24"},
            {with(base_args(), {"--fast-prefill-base-tps", "-1"}), "--fast-prefill-base-tps must be in 0..1e7"},
            {with(base_args(), {"--fast-prefill-faces", "3"}), "integer range"},
            {with(base_args(), {"--fast-prefill-bogus", "1"}), "unknown option --fast-prefill-bogus"},
            {with(base_args(), {"--fast-prefill-restart", "3"}), "integer range"},
            {with(base_args(), {"--fast-prefill-min"}), "missing value for --fast-prefill-min"},
        };
        for (const Case& k : cases) {
            const Parsed p = parse_like_serve(k.args);
            check(p.threw && p.what == k.what && p.diag.empty(), "R6 refusal without optional: '" + k.what + "', no E2");
            // the same with --fast-prefill-optional 1 first: the same message, E2 exactly once before it
            std::vector<std::string> a = {"--fast-prefill-optional", "1"};
            a.insert(a.end(), k.args.begin(), k.args.end());
            const Parsed q = parse_like_serve(a);
            check(q.threw && q.what == k.what && q.diag.size() == 1 && q.diag[0] == kE2,
                  "optional 1 + refusal '" + k.what + "': the same message, E2 once");
            // optional 1 given after the faulty option: the pre-scan still sees it
            std::vector<std::string> b = k.args;
            b.push_back("--fast-prefill-optional");
            b.push_back("1");
            const Parsed r = parse_like_serve(b);
            if (k.what.rfind("missing value", 0) != 0)   // "missing value" is the last argument by construction
                check(r.threw && r.what == k.what && r.diag.size() == 1 && r.diag[0] == kE2,
                      "refusal '" + k.what + "' then optional 1: E2 once");
            // optional 0: R6's stderr exactly
            std::vector<std::string> z = {"--fast-prefill-optional", "0"};
            z.insert(z.end(), k.args.begin(), k.args.end());
            const Parsed y = parse_like_serve(z);
            check(y.threw && y.what == k.what && y.diag.empty(), "optional 0 + refusal '" + k.what + "': no E2");
        }
    }
    // 3. --fast-prefill-optional 0|1
    {
        Parsed p = parse_like_serve(with(base_args(), {"--fast-prefill-optional", "1"}));
        check(!p.threw && p.o.fp_optional == 1 && p.diag.empty(), "optional 1: accepted");
        p = parse_like_serve(with(base_args(), {"--fast-prefill-optional", "0"}));
        check(!p.threw && p.o.fp_optional == 0, "optional 0: accepted");
        for (const char* bad : {"2", "-1", "x", "", "1.0", "true"}) {
            p = parse_like_serve(with(base_args(), {"--fast-prefill-optional", bad}));
            check(p.threw && p.diag.empty(), std::string("optional '") + bad + "': refused (not requested: no E2)");
        }
        // optional alone (no DLL): refused, and E2 since optional 1 was requested
        p = parse_like_serve({"--fast-prefill-optional", "1"});
        check(p.threw && p.what == "--fast-prefill-* options given without --fast-prefill-dll" && p.diag.size() == 1 &&
                  p.diag[0] == kE2,
              "optional 1 alone: refused with E2");
        p = parse_like_serve({"--fast-prefill-optional", "0"});
        check(p.threw && p.what == "--fast-prefill-* options given without --fast-prefill-dll" && p.diag.empty(),
              "optional 0 alone: refused, no E2");
    }
    // 4. the WP3 flags: values, ranges, NaN / Inf, and "not without the DLL"
    {
        struct Ok { const char* flag; const char* value; std::function<bool(const FastRouteConfig&)> want; };
        const std::vector<Ok> oks = {
            {"--fast-prefill-calib", "1", [](const FastRouteConfig& c) { return c.calib; }},
            {"--fast-prefill-calib", "0", [](const FastRouteConfig& c) { return !c.calib; }},
            {"--fast-prefill-calib-margin", "0", [](const FastRouteConfig& c) { return c.calib_margin == 0.0; }},
            {"--fast-prefill-calib-margin", "0.25", [](const FastRouteConfig& c) { return c.calib_margin == 0.25; }},
            {"--fast-prefill-calib-margin", "0.5", [](const FastRouteConfig& c) { return c.calib_margin == 0.5; }},
            {"--fast-prefill-calib-margin", "0.10", [](const FastRouteConfig& c) { return c.calib_margin == 0.10; }},
            {"--fast-prefill-est-scale", "0.5", [](const FastRouteConfig& c) { return c.est_scale == 0.5; }},
            {"--fast-prefill-est-scale", "1.25", [](const FastRouteConfig& c) { return c.est_scale == 1.25; }},
            {"--fast-prefill-est-scale", "2", [](const FastRouteConfig& c) { return c.est_scale == 2.0; }},
            {"--fast-prefill-est-scale", "2.0", [](const FastRouteConfig& c) { return c.est_scale == 2.0; }},
            {"--fast-prefill-fail-limit", "0", [](const FastRouteConfig& c) { return c.fail_limit == 0; }},
            {"--fast-prefill-fail-limit", "3", [](const FastRouteConfig& c) { return c.fail_limit == 3; }},
            {"--fast-prefill-fail-limit", "100", [](const FastRouteConfig& c) { return c.fail_limit == 100; }},
        };
        for (const Ok& k : oks) {
            const Parsed p = parse_like_serve(with(base_args(), {k.flag, k.value}));
            check(!p.threw && k.want(p.o.fp_route) && p.diag.empty(), std::string(k.flag) + " " + k.value + ": accepted");
            // only that field moved: the rest is R6's default
            FastRouteConfig d;
            d.max_tokens = 131072;
            FastRouteConfig c = p.o.fp_route;
            c.calib = d.calib; c.calib_margin = d.calib_margin; c.est_scale = d.est_scale; c.fail_limit = d.fail_limit;
            check(same_route(c, d), std::string(k.flag) + " " + k.value + ": nothing else changed");
            // not without the DLL
            const Parsed q = parse_like_serve({k.flag, k.value});
            check(q.threw && q.what == "--fast-prefill-* options given without --fast-prefill-dll" && q.diag.empty(),
                  std::string(k.flag) + " without --fast-prefill-dll: refused");
            const Parsed r = parse_like_serve({k.flag, k.value, "--fast-prefill-optional", "1"});
            check(r.threw && r.diag.size() == 1 && r.diag[0] == kE2,
                  std::string(k.flag) + " + optional 1 without --fast-prefill-dll: refused with E2");
        }
        struct Bad { const char* flag; const char* value; };
        const std::vector<Bad> bads = {
            {"--fast-prefill-calib", "2"}, {"--fast-prefill-calib", "-1"}, {"--fast-prefill-calib", "yes"},
            {"--fast-prefill-calib-margin", "-0.01"}, {"--fast-prefill-calib-margin", "0.51"},
            {"--fast-prefill-calib-margin", "nan"}, {"--fast-prefill-calib-margin", "NaN"},
            {"--fast-prefill-calib-margin", "inf"}, {"--fast-prefill-calib-margin", "-inf"},
            {"--fast-prefill-calib-margin", "infinity"}, {"--fast-prefill-calib-margin", "1e400"},
            {"--fast-prefill-calib-margin", ""}, {"--fast-prefill-calib-margin", "0.1x"},
            {"--fast-prefill-calib-margin", "x"}, {"--fast-prefill-calib-margin", "0.1 "},
            {"--fast-prefill-est-scale", "0.49"}, {"--fast-prefill-est-scale", "2.01"}, {"--fast-prefill-est-scale", "0"},
            {"--fast-prefill-est-scale", "-1"}, {"--fast-prefill-est-scale", "nan"}, {"--fast-prefill-est-scale", "inf"},
            {"--fast-prefill-est-scale", "-inf"}, {"--fast-prefill-est-scale", "1e999"}, {"--fast-prefill-est-scale", ""},
            {"--fast-prefill-est-scale", "1,5"},
            {"--fast-prefill-fail-limit", "-1"}, {"--fast-prefill-fail-limit", "101"}, {"--fast-prefill-fail-limit", "1.5"},
            {"--fast-prefill-fail-limit", "x"}, {"--fast-prefill-fail-limit", ""},
            {"--fast-prefill-restart", "-1"}, {"--fast-prefill-restart", "3"}, {"--fast-prefill-restart", "2.0"},
        };
        for (const Bad& k : bads) {
            const Parsed p = parse_like_serve(with(base_args(), {k.flag, k.value}));
            check(p.threw && p.diag.empty(), std::string(k.flag) + " '" + k.value + "': refused");
            const Parsed q = parse_like_serve(with(base_args(), {"--fast-prefill-optional", "1", k.flag, k.value}));
            check(q.threw && q.what == p.what && q.diag.size() == 1 && q.diag[0] == kE2,
                  std::string(k.flag) + " '" + k.value + "' with optional 1: the same refusal and E2");
        }
        // the messages of the real-number flags name the range
        Parsed p = parse_like_serve(with(base_args(), {"--fast-prefill-calib-margin", "nan"}));
        check(p.what == "--fast-prefill-calib-margin must be a finite number in 0..0.5", "calib-margin message");
        p = parse_like_serve(with(base_args(), {"--fast-prefill-est-scale", "inf"}));
        check(p.what == "--fast-prefill-est-scale must be a finite number in 0.5..2.0", "est-scale message");
        // all of them together
        p = parse_like_serve(with(base_args(), {"--fast-prefill-calib", "1", "--fast-prefill-calib-margin", "0.2",
                                                "--fast-prefill-est-scale", "0.85", "--fast-prefill-fail-limit", "4",
                                                "--fast-prefill-restart", "2", "--fast-prefill-optional", "1"}));
        const FastRouteConfig& c = p.o.fp_route;
        check(!p.threw && c.calib && c.calib_margin == 0.2 && c.est_scale == 0.85 && c.fail_limit == 4 && c.restart &&
                  c.restart_keep && p.o.fp_optional == 1 && p.diag.empty(),
              "every new flag together: resolved");
    }
    // 5. --fast-prefill-restart 0|1|2 and the ON line's restart=
    {
        const char* vals[] = {"0", "1", "2"};
        for (int v = 0; v < 3; ++v) {
            const Parsed p = parse_like_serve(with(base_args(), {"--fast-prefill-restart", vals[v]}));
            const FastRouteConfig& c = p.o.fp_route;
            check(!p.threw && c.restart == (v != 0) && c.restart_keep == (v == 2),
                  std::string("restart ") + vals[v] + ": restart / restart_keep");
            const std::string on = fast_cli_on_line(p.o);
            check(has(on, std::string(" restart=") + vals[v] + " "), std::string("restart ") + vals[v] + ": the ON line says it");
            if (v < 2) check(on == r6_on_line(p.o), std::string("restart ") + vals[v] + ": the ON line is R6's");
        }
        const Parsed p = parse_like_serve(base_args());
        check(!p.threw && !p.o.fp_route.restart && !p.o.fp_route.restart_keep && fast_cli_on_line(p.o) == r6_on_line(p.o) &&
                  has(fast_cli_on_line(p.o), " restart=0 "),
              "restart not given: R6's default 0");
    }
    // 6. the pre-scan follows the loop's pairing
    {
        auto req = [](std::vector<std::string> a) {
            std::vector<const char*> v{"exe"};
            for (const auto& s : a) v.push_back(s.c_str());
            return fast_cli_optional_requested(int(v.size()), v.data());
        };
        check(!req({}), "pre-scan: nothing");
        check(req({"--fast-prefill-optional", "1"}), "pre-scan: optional 1");
        check(!req({"--fast-prefill-optional", "0"}), "pre-scan: optional 0");
        check(req({"--serve", "--pack", "p", "--fast-prefill-optional", "1"}), "pre-scan: --serve takes no value");
        check(!req({"--fast-prefill-optional", "1", "--fast-prefill-optional", "0"}), "pre-scan: the last one wins (0)");
        check(req({"--fast-prefill-optional", "0", "--fast-prefill-optional", "1"}), "pre-scan: the last one wins (1)");
        check(!req({"--fast-prefill-optional", "x"}), "pre-scan: a refused value is not 1");
        check(!req({"--fast-prefill-optional"}), "pre-scan: no value");
        check(!req({"--pack", "--fast-prefill-optional", "1", "x"}), "pre-scan: '--fast-prefill-optional' as --pack's value");
        check(!req({"--help", "--fast-prefill-optional", "1"}), "pre-scan: --help ends the loop");
        check(!req({"--version", "--fast-prefill-optional", "1"}), "pre-scan: --version ends the loop");
    }
    // 7. fast_cli_checked: E2 only when requested, the same exception rethrown
    {
        std::vector<std::string> lines;
        const FastCliPrint d = [&lines](const std::string& s) { lines.push_back(s); };
        bool caught = false;
        try { fast_cli_checked(true, d, [] { throw std::invalid_argument("boom"); }); }
        catch (const std::invalid_argument& e) { caught = std::string(e.what()) == "boom"; }
        check(caught && lines.size() == 1 && lines[0] == kE2, "checked: requested -> E2 once, invalid_argument rethrown");
        lines.clear();
        caught = false;
        try { fast_cli_checked(false, d, [] { throw std::out_of_range("stoll"); }); }
        catch (const std::out_of_range& e) { caught = std::string(e.what()) == "stoll"; }
        check(caught && lines.empty(), "checked: not requested -> nothing, out_of_range rethrown as is");
        fast_cli_checked(true, d, [] {});
        check(lines.empty(), "checked: no exception -> nothing");
        check(kE2 == "ERROR fast_prefill_open_failed class=config stage=cli code=cli os_error=0" && fast_cli_e2_line() == kE2,
              "E2 (cli) literal");
    }
    // 8. the planner: R6 / E1 soft OFF / an exception is hard
    {
        Parsed p = parse_like_serve(base_args());
        std::vector<std::string> lines;
        const FastCliPrint d = [&lines](const std::string& s) { lines.push_back(s); };
        FastPrefillStatus st;
        check(fast_cli_planner_open(p.o, [](std::string&) { return true; }, st, d) && lines.empty() && !st.requested,
              "planner ok: true, nothing printed");
        bool threw = false;
        std::string what;
        try { (void)fast_cli_planner_open(p.o, [](std::string& e) { e = "pack has no IQ faces"; return false; }, st, d); }
        catch (const std::runtime_error& e) { threw = true; what = e.what(); }
        check(threw && what == "fast prefill planner: pack has no IQ faces" && lines.empty(),
              "planner failed, optional not given: R6's exception, nothing printed");
        p = parse_like_serve(with(base_args(), {"--fast-prefill-optional", "0"}));
        threw = false;
        try { (void)fast_cli_planner_open(p.o, [](std::string& e) { e = "x"; return false; }, st, d); }
        catch (const std::runtime_error&) { threw = true; }
        check(threw && lines.empty(), "planner failed, optional 0: R6's exception");

        p = parse_like_serve(with(base_args(), {"--fast-prefill-optional", "1"}));
        st = FastPrefillStatus{};
        const bool ok = fast_cli_planner_open(p.o, [](std::string& e) { e = "pack has\nno IQ faces"; return false; }, st, d);
        check(!ok && lines.size() == 1, "planner failed, optional 1: false, one stderr line");
        check(!lines.empty() && lines[0] == "WARN fast_prefill_open_skipped optional=1 class=unsupported stage=planner code=planner "
                                            "os_error=0 msg=fast prefill planner: pack has no IQ faces",
              "planner failed, optional 1: E1 literal (newline as a space)");
        check(st.requested && st.skipped && !st.on && st.fail_class == "unsupported" && st.stage == "planner" &&
                  st.code == "planner" && st.os_error == 0,
              "planner failed, optional 1: the soft OFF status");
        const FastStartup s = fast_cli_after_open(p.o, true, st, false, FastPrefillStatus{});
        check(s.mode == FastStartupMode::Skipped && !s.hook(), "planner skipped: Skipped, no hook");
        check(fast_cli_startup_line(p.o, s) == "INFO fast_prefill=0 fast_prefill_optional=1 fast_prefill_off_class=unsupported "
                                               "fast_prefill_off_stage=planner fast_prefill_off_code=planner",
              "planner skipped: O2 literal");
        // a long message is cut at 200 bytes
        lines.clear();
        (void)fast_cli_planner_open(p.o, [](std::string& e) { e = std::string(400, 'a'); return false; }, st, d);
        const std::string pre = "msg=";
        check(lines.size() == 1 && lines[0].size() - (lines[0].find(pre) + pre.size()) == 200, "E1: msg cut at 200 bytes");
        // an exception out of open: hard; optional 1 prints E2 (internal / planner / threw), optional 0 nothing
        lines.clear();
        threw = false;
        try { (void)fast_cli_planner_open(p.o, [](std::string&) -> bool { throw std::runtime_error("io"); }, st, d); }
        catch (const std::runtime_error& e) { threw = std::string(e.what()) == "io"; }
        check(threw && lines.size() == 1 &&
                  lines[0] == "ERROR fast_prefill_open_failed class=internal stage=planner code=threw os_error=0",
              "planner threw, optional 1: E2 internal and rethrown");
        p = parse_like_serve(base_args());
        lines.clear();
        threw = false;
        try { (void)fast_cli_planner_open(p.o, [](std::string&) -> bool { throw std::runtime_error("io"); }, st, d); }
        catch (const std::runtime_error&) { threw = true; }
        check(threw && lines.empty(), "planner threw, optional not given: rethrown, nothing printed");
    }
    // 9. after Engine::open with optional 1: ON + O1, the engine's skip -> O2, not on and not skipped -> R6's exception
    {
        const Parsed p = parse_like_serve(with(base_args(), {"--fast-prefill-optional", "1"}));
        FastStartup s = fast_cli_after_open(p.o, false, FastPrefillStatus{}, true, FastPrefillStatus{});
        check(s.mode == FastStartupMode::On && s.hook(), "optional 1, DLL on: On, hook");
        check(fast_cli_startup_line(p.o, s) == r6_on_line(p.o) + " fast_prefill_optional=1",
              "optional 1, DLL on: R6's ON line + O1");
        const Parsed z = parse_like_serve(with(base_args(), {"--fast-prefill-optional", "0"}));
        check(fast_cli_on_line(z.o) == r6_on_line(z.o), "optional 0, DLL on: R6's ON line, no O1");
        FastPrefillStatus es;
        es.requested = true;
        es.skipped = true;
        es.fail_class = "unsupported";
        es.stage = "engine_fits";
        es.code = "gpu_unsupported";
        s = fast_cli_after_open(p.o, false, FastPrefillStatus{}, false, es);
        check(s.mode == FastStartupMode::Skipped && !s.hook(), "optional 1, engine skipped: Skipped, no hook");
        check(fast_cli_startup_line(p.o, s) == "INFO fast_prefill=0 fast_prefill_optional=1 fast_prefill_off_class=unsupported "
                                               "fast_prefill_off_stage=engine_fits fast_prefill_off_code=gpu_unsupported",
              "optional 1, engine skipped: O2 literal");
        es.stage = "load";
        es.code = "dll_missing";
        s = fast_cli_after_open(p.o, false, FastPrefillStatus{}, false, es);
        check(fast_cli_startup_line(p.o, s) == "INFO fast_prefill=0 fast_prefill_optional=1 fast_prefill_off_class=unsupported "
                                               "fast_prefill_off_stage=load fast_prefill_off_code=dll_missing",
              "optional 1, DLL missing: O2 literal");
        es.fail_class = "C:/Users/someone";   // never a path on the line
        s = fast_cli_after_open(p.o, false, FastPrefillStatus{}, false, es);
        check(has(fast_cli_startup_line(p.o, s), "fast_prefill_off_class=other "), "O2: a non-token value is 'other'");
        bool threw = false;
        try { (void)fast_cli_after_open(p.o, false, FastPrefillStatus{}, false, FastPrefillStatus{}); }
        catch (const std::runtime_error& e) { threw = std::string(e.what()) == "engine: --fast-prefill-dll given but the fast prefill is not on"; }
        check(threw, "optional 1, not on and not skipped: R6's exception");
    }
    // 10. the current path's report for observe_current
    {
        FastCurrentObs x = fast_cli_current_obs(20000, 4000, 30000.0, 120.0, 80.0);
        check(x.todo == 16000 && x.prefill_only_ms == 29800.0, "current obs: todo = ids - reused, ms without save / restore");
        x = fast_cli_current_obs(100, 500, 10.0, 0.0, 0.0);
        check(x.todo == 0, "current obs: reused above ids -> todo 0");
        x = fast_cli_current_obs(9000, 0, 5.0, 4.0, 3.0);
        check(x.todo == 9000 && x.prefill_only_ms == 0.0, "current obs: ms never below 0");
        x = fast_cli_current_obs(0, 0, 0.0, 0.0, 0.0);
        check(x.todo == 0 && x.prefill_only_ms == 0.0, "current obs: empty");
    }
    // 11. --help: every R6 option and the GLMNEXT-83 ones
    {
        const std::string h = fast_cli_help();
        for (const char* f : {"--fast-prefill-dll FILE", "--fast-prefill-sha256 HEX", "--fast-prefill-api 1|2|v1|v2",
                              "--fast-prefill-permit", "--fast-prefill-owner", "--fast-prefill-report-dir DIR",
                              "--fast-prefill-min N (8192)", "--fast-prefill-max N (131072", "--fast-prefill-max-passes N (8)",
                              "--fast-prefill-faces 1|2", "--fast-prefill-workspaces 1|24", "--fast-prefill-base-tps X (1000",
                              "--fast-prefill-reserve-mib N", "--fast-prefill-deadline-s N",
                              "--fast-prefill-restart 0|1|2 (0", "--fast-prefill-optional 0|1 (0",
                              "--fast-prefill-calib 0|1 (0", "--fast-prefill-calib-margin X (0.10; 0..0.5)",
                              "--fast-prefill-est-scale X (1.0; 0.5..2.0)", "--fast-prefill-fail-limit N (0: off; 0..100"})
            check(has(h, f), std::string("--help names '") + f + "'");
        check(has(h, "SHA-256 mismatch") && has(h, "still refuses startup"), "--help: optional never skips a SHA-256 mismatch");
        check(!has(h, "--fast-prefill-restart 0|1 (0)"), "--help: restart is 0|1|2 now");
        check(h.size() > 2 && h.back() == '\n' && h[h.size() - 2] == '.' && h.find('\n') == h.size() - 1,
              "--help: one line ending '.\\n'");
        check(has(h, "--fast-prefill-vision-prefix 0|1 (0") && has(h, "--image-prefix-reuse 1") &&
                  has(h, "SEIDAN_FAST_PREFILL_VISION_PREFIX"),
              "--help: GLMNEXT-85 --fast-prefill-vision-prefix");
    }
    // 12. GLMNEXT-85 Option A: --fast-prefill-vision-prefix 0|1, its environment value and its precondition, as serve.cpp
    //     runs them (fast_cli_vision_env before fast_cli_resolve, fast_cli_vision_check after, all inside fast_cli_checked)
    {
        auto parse_v = [](std::vector<std::string> args, const char* env, bool ipr) {
            Parsed p = parse_like_serve(std::move(args));
            if (p.threw || !p.o.fp_any) return p;
            // parse_like_serve resolved already; serve.cpp's order is env -> resolve -> check, so redo it on a fresh copy
            FastServeCli o = p.o;
            o.fp_route = FastRouteConfig{};
            try {
                fast_cli_vision_env(o, env);
                fast_cli_resolve(o);
                fast_cli_vision_check(o, ipr);
            } catch (const std::exception& e) {
                p.threw = true;
                p.what = e.what();
            }
            p.o = o;
            return p;
        };
        // default: off, not given, the ON line R6's
        Parsed p = parse_v(base_args(), nullptr, false);
        check(!p.threw && !p.o.fp_route.vision_prefix && p.o.fp_vision_prefix == -1 && !p.o.fp_vision_prefix_env,
              "vision prefix: off by default");
        check(fast_cli_on_line(p.o) == r6_on_line(p.o), "vision prefix off: the ON line is R6's byte for byte");
        // without the DLL: refused like every --fast-prefill-* option
        p = parse_v({"--fast-prefill-vision-prefix", "1"}, nullptr, true);
        check(p.threw && p.what == "--fast-prefill-* options given without --fast-prefill-dll",
              "vision prefix without --fast-prefill-dll: refused: " + p.what);
        // 1 with image prefix reuse: on, the ON line gets " vision_prefix=1" at its end
        p = parse_v(with(base_args(), {"--fast-prefill-vision-prefix", "1"}), nullptr, true);
        check(!p.threw && p.o.fp_route.vision_prefix && p.o.fp_vision_prefix == 1 && !p.o.fp_vision_prefix_env,
              "vision prefix 1: on");
        check(fast_cli_on_line(p.o) == r6_on_line(p.o) + " vision_prefix=1", "vision prefix 1: the ON line + vision_prefix=1");
        FastServeCli opt = p.o; opt.fp_optional = 1;
        check(fast_cli_on_line(opt) == r6_on_line(opt) + " fast_prefill_optional=1 vision_prefix=1",
              "vision prefix 1 with optional 1: O1 first, then vision_prefix=1");
        // 1 without image prefix reuse: refused (no silent OFF)
        p = parse_v(with(base_args(), {"--fast-prefill-vision-prefix", "1"}), nullptr, false);
        check(p.threw && p.what == "--fast-prefill-vision-prefix 1 requires --image-prefix-reuse 1",
              "vision prefix 1 without --image-prefix-reuse 1: refused: " + p.what);
        // 0: off, accepted without image prefix reuse
        p = parse_v(with(base_args(), {"--fast-prefill-vision-prefix", "0"}), nullptr, false);
        check(!p.threw && !p.o.fp_route.vision_prefix && p.o.fp_vision_prefix == 0 && fast_cli_on_line(p.o) == r6_on_line(p.o),
              "vision prefix 0: off, R6's ON line");
        // bad values
        for (const char* bad : {"2", "-1", "x", "", "1.0", "1x"}) {
            p = parse_v(with(base_args(), {"--fast-prefill-vision-prefix", bad}), nullptr, true);
            check(p.threw, std::string("vision prefix '") + bad + "': refused");
        }
        // E2 with optional 1 on a refused value
        p = parse_like_serve(with(base_args(), {"--fast-prefill-optional", "1", "--fast-prefill-vision-prefix", "3"}));
        check(p.threw && p.diag.size() == 1 && p.diag[0] == kE2, "vision prefix 3 with optional 1: E2");
        // the environment: used only with the DLL and without the flag; the command line wins
        p = parse_v(base_args(), "1", true);
        check(!p.threw && p.o.fp_route.vision_prefix && p.o.fp_vision_prefix_env, "env 1: on");
        p = parse_v(base_args(), "0", true);
        check(!p.threw && !p.o.fp_route.vision_prefix && p.o.fp_vision_prefix == 0, "env 0: off");
        p = parse_v(base_args(), "", true);
        check(!p.threw && !p.o.fp_route.vision_prefix && p.o.fp_vision_prefix == -1, "env empty: nothing");
        p = parse_v(with(base_args(), {"--fast-prefill-vision-prefix", "0"}), "1", true);
        check(!p.threw && !p.o.fp_route.vision_prefix && !p.o.fp_vision_prefix_env, "env 1, CLI 0: the command line wins");
        p = parse_v(with(base_args(), {"--fast-prefill-vision-prefix", "1"}), "0", true);
        check(!p.threw && p.o.fp_route.vision_prefix, "env 0, CLI 1: the command line wins");
        p = parse_v(with(base_args(), {"--fast-prefill-vision-prefix", "1"}), "junk", true);
        check(!p.threw && p.o.fp_route.vision_prefix, "env junk, CLI 1: the environment not read");
        p = parse_v(base_args(), "2", true);
        check(p.threw && has(p.what, "SEIDAN_FAST_PREFILL_VISION_PREFIX") && has(p.what, "must be 0 or 1"),
              "env 2: refused: " + p.what);
        p = parse_v(base_args(), "1", false);
        check(p.threw && p.what == "SEIDAN_FAST_PREFILL_VISION_PREFIX=1 requires --image-prefix-reuse 1",
              "env 1 without --image-prefix-reuse 1: refused: " + p.what);
        {   // no DLL: the environment is never read (no --fast-prefill-* at all: serve does not call it either)
            FastServeCli o;
            fast_cli_vision_env(o, "1");
            check(o.fp_vision_prefix == -1 && !o.fp_any, "env 1 without the DLL: nothing, fp_any stays false");
            fast_cli_vision_env(o, "junk");
            check(o.fp_vision_prefix == -1, "env junk without the DLL: nothing");
        }
        // sparsion::getenv_prefixed: SPARSION_* first, then the legacy STRATA_GLM_* name
        auto put = [](const char* k, const char* v) {
#ifdef _WIN32
            _putenv_s(k, v);
#else
            if (*v) setenv(k, v, 1); else unsetenv(k);
#endif
        };
        const char* kNew = "SEIDAN_FAST_PREFILL_VISION_PREFIX";
        const char* kOld = "STRATA_GLM_FAST_PREFILL_VISION_PREFIX";
        put(kNew, ""); put(kOld, "");
        check(sparsion::getenv_prefixed(kOld) == nullptr, "env: neither set");
        put(kOld, "1");
        const char* v = sparsion::getenv_prefixed(kOld);
        check(v && std::string(v) == "1", "env: the legacy STRATA_GLM_ name alone is read");
        put(kNew, "0");
        v = sparsion::getenv_prefixed(kOld);
        check(v && std::string(v) == "0", "env: SEIDAN_ wins over STRATA_GLM_");
        p = parse_v(base_args(), sparsion::getenv_prefixed(kOld), true);
        check(!p.threw && !p.o.fp_route.vision_prefix && p.o.fp_vision_prefix == 0, "env: SEIDAN_=0 over STRATA_GLM_=1 -> off");
        put(kNew, ""); put(kOld, "");
    }
    // 13. GLMNEXT-85 Option B1: --fast-prefill-vision-full 0|1 and its environment value, as serve.cpp runs them
    //     (fast_cli_vision_env, fast_cli_vision_full_env, fast_cli_resolve, fast_cli_vision_check inside fast_cli_checked)
    {
        auto parse_f = [](std::vector<std::string> args, const char* env, bool ipr) {
            Parsed p = parse_like_serve(std::move(args));
            if (p.threw || !p.o.fp_any) return p;
            FastServeCli o = p.o;
            o.fp_route = FastRouteConfig{};
            try {
                fast_cli_vision_env(o, nullptr);
                fast_cli_vision_full_env(o, env);
                fast_cli_resolve(o);
                fast_cli_vision_check(o, ipr);
            } catch (const std::exception& e) {
                p.threw = true;
                p.what = e.what();
            }
            p.o = o;
            return p;
        };
        const std::string h = fast_cli_help();
        check(has(h, "--fast-prefill-vision-full 0|1 (0") && has(h, "--image-mtp 1") && has(h, "SEIDAN_FAST_PREFILL_VISION_FULL") &&
                  h.find('\n') == h.size() - 1 && h[h.size() - 2] == '.',
              "--help: GLMNEXT-85 B1 --fast-prefill-vision-full (still one line)");
        // default: off, not given, the ON line unchanged (no new key)
        Parsed p = parse_f(base_args(), nullptr, false);
        check(!p.threw && !p.o.fp_route.vision_full && p.o.fp_vision_full == -1 && !p.o.fp_vision_full_env,
              "vision full: off by default");
        check(fast_cli_on_line(p.o) == r6_on_line(p.o) && !has(fast_cli_on_line(p.o), "vision_full"),
              "vision full off: the ON line unchanged");
        // without the DLL: refused like every --fast-prefill-* option
        p = parse_f({"--fast-prefill-vision-full", "1"}, nullptr, false);
        check(p.threw && p.what == "--fast-prefill-* options given without --fast-prefill-dll",
              "vision full without --fast-prefill-dll: refused: " + p.what);
        // 1: on, no startup precondition (no --image-prefix-reuse / --image-mtp needed: per request fallback)
        p = parse_f(with(base_args(), {"--fast-prefill-vision-full", "1"}), nullptr, false);
        check(!p.threw && p.o.fp_route.vision_full && p.o.fp_vision_full == 1 && !p.o.fp_route.vision_prefix,
              "vision full 1: on, without image prefix reuse: " + p.what);
        check(fast_cli_on_line(p.o) == r6_on_line(p.o) + " vision_full=1", "vision full 1: the ON line + vision_full=1");
        // with Option A: both keys, vision_prefix first
        p = parse_f(with(base_args(), {"--fast-prefill-vision-full", "1", "--fast-prefill-vision-prefix", "1"}), nullptr, true);
        check(!p.threw && p.o.fp_route.vision_full && p.o.fp_route.vision_prefix &&
                  fast_cli_on_line(p.o) == r6_on_line(p.o) + " vision_prefix=1 vision_full=1",
              "vision full + vision prefix: both on, both keys");
        p = parse_f(with(base_args(), {"--fast-prefill-vision-full", "0"}), nullptr, false);
        check(!p.threw && !p.o.fp_route.vision_full && p.o.fp_vision_full == 0 && fast_cli_on_line(p.o) == r6_on_line(p.o),
              "vision full 0: off");
        for (const char* bad : {"2", "-1", "yes", "", "1.0"}) {
            p = parse_f(with(base_args(), {"--fast-prefill-vision-full", bad}), nullptr, false);
            check(p.threw, std::string("vision full '") + bad + "': refused");
        }
        // the environment (the command line wins; only with the DLL)
        p = parse_f(base_args(), "1", false);
        check(!p.threw && p.o.fp_route.vision_full && p.o.fp_vision_full_env, "env 1: on");
        p = parse_f(base_args(), "0", false);
        check(!p.threw && !p.o.fp_route.vision_full && p.o.fp_vision_full == 0, "env 0: off");
        p = parse_f(base_args(), "", false);
        check(!p.threw && !p.o.fp_route.vision_full && p.o.fp_vision_full == -1, "env empty: nothing");
        p = parse_f(with(base_args(), {"--fast-prefill-vision-full", "0"}), "1", false);
        check(!p.threw && !p.o.fp_route.vision_full && !p.o.fp_vision_full_env, "env 1, CLI 0: the command line wins");
        p = parse_f(with(base_args(), {"--fast-prefill-vision-full", "1"}), "junk", false);
        check(!p.threw && p.o.fp_route.vision_full, "env junk, CLI 1: the environment not read");
        p = parse_f(base_args(), "2", false);
        check(p.threw && has(p.what, "SEIDAN_FAST_PREFILL_VISION_FULL") && has(p.what, "must be 0 or 1"), "env 2: refused: " + p.what);
        {
            FastServeCli o;
            fast_cli_vision_full_env(o, "1");
            check(o.fp_vision_full == -1 && !o.fp_any, "env 1 without the DLL: nothing, fp_any stays false");
        }
        // sparsion::getenv_prefixed: SEIDAN_ over SPARSION_ over STRATA_GLM_
        auto put = [](const char* k, const char* v) {
#ifdef _WIN32
            _putenv_s(k, v);
#else
            if (*v) setenv(k, v, 1); else unsetenv(k);
#endif
        };
        const char* kOld = "STRATA_GLM_FAST_PREFILL_VISION_FULL";
        put("SEIDAN_FAST_PREFILL_VISION_FULL", ""); put("SPARSION_FAST_PREFILL_VISION_FULL", ""); put(kOld, "");
        check(sparsion::getenv_prefixed(kOld) == nullptr, "env full: none set");
        put(kOld, "1");
        check(std::string(sparsion::getenv_prefixed(kOld)) == "1", "env full: the legacy name alone");
        put("SPARSION_FAST_PREFILL_VISION_FULL", "0");
        check(std::string(sparsion::getenv_prefixed(kOld)) == "0", "env full: SPARSION_ over STRATA_GLM_");
        put("SEIDAN_FAST_PREFILL_VISION_FULL", "1");
        check(std::string(sparsion::getenv_prefixed(kOld)) == "1", "env full: SEIDAN_ over SPARSION_");
        put("SEIDAN_FAST_PREFILL_VISION_FULL", ""); put("SPARSION_FAST_PREFILL_VISION_FULL", ""); put(kOld, "");
        // the Option A sections above are unaffected by the B1 field (default false)
        check(!FastRouteConfig{}.vision_full && !FastRouteConfig{}.vision_prefix, "FastRouteConfig: both off by default");
    }
    std::printf("fast_serve_cli_test: %d checks, %d failed\n", g_checks, g_fail);
    if (g_fail) return 1;
    std::printf("fast_serve_cli_test: %d checks OK\n", g_checks);
    return 0;
}
