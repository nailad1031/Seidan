// Host only: no CUDA headers, libraries, contexts, model weights or DLL.
//
// GLMNEXT-26 gamma0 (W144-GAMMA0C1): Engine::open's last step is Impl::fast_open, which is fast_open_sequence(
// opt.fast_prefill, ops, err) (include/strata/glm/fast_lend_plan.hpp) over ops that load the DLL, build the view,
// allocate the staging cell, start the DLL thread, set the guard and call pi_open; report() prints the one INFO line.
// This test drives the same template with recording ops and checks the OFF promise (DESIGN sec.3.8):
//   (1) default options (dll_path empty): true, no op runs - no engine check, LoadLibraryW, view, staging, thread, guard
//       or pi_open - and nothing reaches stderr (fd 2 is redirected to a pipe around the call and read back empty);
//   (2) any other option set without dll_path: refused before any op (a partial configuration is a mix-up);
//   (3) ON: engine_fits -> load -> view -> staging -> start_thread -> guard -> dll_open -> report, in this order (guard
//       before pi_open: pi::Context's constructor runs guard(), bridge.cuh:20, 32);
//   (4) a failure in any op stops there: no later op, no report, that op's error;
//   (5) an invalid ON configuration (bad sha, api 1 without permit, ...): refused before any op.
// GLMNEXT-83 WP2 (--fast-prefill-optional, fast_open_or_skip; design sec.3.2 / 3.4.2 / 5.2 WP2):
//   (6) optional=0: the 7 op failures and the refused mode end exactly as fast_open_sequence (R6): same error, same ops,
//       no close, no line;
//   (7) optional=1: every row of the hard / soft table; soft -> true with close 1, clear 1, warn 1 (E1), OFF; hard ->
//       false with the op's error; integrity is hard in every stage; meminfo after pi_open runs pi_close once;
//   (8) an exception inside a stage: staging -> soft, engine_fits (and the other stages) -> hard;
//   (9) optional without dll_path: refused (a partial configuration);
//  (10) the E1 / E2 / O2 / O1 lines: tokens only, msg one line of 200 bytes at most (no UTF-8 sequence cut);
//  (11) fast_detail_token: every row of the closed vocabulary and "other"; the INFO fast_prefill_fallback line.
#include "strata/glm/fast_lend_plan.hpp"

#include <algorithm>
#include <tuple>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif

using namespace strata::glm;

namespace {

long g_checks = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) throw std::runtime_error(what);
}

struct Recorder {
    std::vector<std::string> calls;
    std::string fail_at;                                  // the op that fails ("" = none)
    bool step(const char* name, std::string& err) {
        calls.push_back(name);
        if (fail_at == name) { err = std::string("injected failure in ") + name; return false; }
        return true;
    }
    bool engine_fits(std::string& err) { return step("engine_fits", err); }
    bool load(std::string& err) { return step("load", err); }
    bool view(std::string& err) { return step("view", err); }
    bool staging(std::string& err) { return step("staging", err); }
    bool start_thread(std::string& err) { return step("start_thread", err); }
    bool guard(std::string& err) { return step("guard", err); }
    bool dll_open(std::string& err) { return step("dll_open", err); }
    void report() { calls.push_back("report"); }
};

const std::vector<std::string> kOrder = {"engine_fits", "load", "view", "staging", "start_thread", "guard", "dll_open",
                                         "report"};

struct FakePlanner final : FastPrefillPlanner {
    FastPrefillPassPlan plan(int, uint64_t) const override { return {}; }
    bool write_program(const std::string&, const FastPrefillPassPlan&, std::string&) const override { return true; }
};

FastPrefillOptions on_v1() {
    FastPrefillOptions o;
    o.dll_path = "D:/gamma0/prefix_native.dll";
    o.dll_sha256 = std::string(64, 'c');
    o.permit = "C:/sparsion-test/dummy-permit-a.txt";
    o.report_dir = "D:/gamma0/reports";
    o.planner = std::make_shared<FakePlanner>();
    o.make_sink = [](const int32_t*, int) { return std::unique_ptr<FastPrefillSink>(); };
    return o;
}

/// Everything written to fd 2 (stderr) while f runs.
std::string capture_stderr(const std::function<void()>& f) {
    std::fflush(stderr);
#ifdef _WIN32
    int fds[2];
    if (_pipe(fds, 65536, _O_BINARY) != 0) throw std::runtime_error("pipe");
    const int saved = _dup(2);
    _dup2(fds[1], 2);
    f();
    std::fflush(stderr);
    _dup2(saved, 2);
    _close(saved);
    _close(fds[1]);
    std::string out;
    char buf[4096];
    for (int n; (n = _read(fds[0], buf, sizeof buf)) > 0;) out.append(buf, size_t(n));
    _close(fds[0]);
#else
    int fds[2];
    if (pipe(fds) != 0) throw std::runtime_error("pipe");
    const int saved = dup(2);
    dup2(fds[1], 2);
    f();
    std::fflush(stderr);
    dup2(saved, 2);
    close(saved);
    close(fds[1]);
    std::string out;
    char buf[4096];
    for (ssize_t n; (n = read(fds[0], buf, sizeof buf)) > 0;) out.append(buf, size_t(n));
    close(fds[0]);
#endif
    return out;
}

void off() {
    // the capture itself works (a line written inside is read back)
    const std::string probe = capture_stderr([] { std::fprintf(stderr, "probe line\n"); });
    // "\r\n" too: should fd 2 keep the CRT's text mode after _dup2, a written "\n" arrives as "\r\n"
    check(probe == "probe line\n" || probe == "probe line\r\n", "the stderr capture reads what was written");
    Recorder r;
    std::string err;
    bool ok = false;
    const FastPrefillOptions defaults;
    const std::string printed = capture_stderr([&] { ok = fast_open_sequence(defaults, r, err); });
    check(ok && err.empty(), "OFF: open goes on");
    check(r.calls.empty(), "OFF: no op runs (no LoadLibraryW, guard, pi_open, view, staging, thread)");
    check(printed.empty(), "OFF: nothing reaches stderr");
    std::string why;
    check(fast_prefill_mode(defaults, why) == FastPrefillMode::Off, "OFF is the default");
    std::printf("off: default options run no op and print nothing\n");
}

void partial() {
    const std::vector<std::pair<const char*, std::function<void(FastPrefillOptions&)>>> sets = {
        {"dll_sha256", [](FastPrefillOptions& o) { o.dll_sha256 = std::string(64, 'd'); }},
        {"permit", [](FastPrefillOptions& o) { o.permit = "D:/x/PERMIT-Z.txt"; }},
        {"report_dir", [](FastPrefillOptions& o) { o.report_dir = "D:/r"; }},
        {"pack_dir", [](FastPrefillOptions& o) { o.pack_dir = "D:/p"; }},
        {"planner", [](FastPrefillOptions& o) { o.planner = std::make_shared<FakePlanner>(); }},
        {"make_sink", [](FastPrefillOptions& o) { o.make_sink = [](const int32_t*, int) { return std::unique_ptr<FastPrefillSink>(); }; }},
        {"api", [](FastPrefillOptions& o) { o.api = 2; }},
        {"owner", [](FastPrefillOptions& o) { o.owner = "x"; }},
        {"physical_reserve", [](FastPrefillOptions& o) { o.physical_reserve = 1; }},
        {"faces", [](FastPrefillOptions& o) { o.faces = 1; }},
        {"workspaces", [](FastPrefillOptions& o) { o.workspaces = 1; }},
        {"deadline_s", [](FastPrefillOptions& o) { o.deadline_s = 61; }},
    };
    for (const auto& s : sets) {
        FastPrefillOptions o;
        s.second(o);
        Recorder r;
        std::string err;
        bool ok = true;
        const std::string printed = capture_stderr([&] { ok = fast_open_sequence(o, r, err); });
        check(!ok && !err.empty(), std::string("partial configuration refused: ") + s.first);
        check(r.calls.empty() && printed.empty(), std::string("partial: no op, no line: ") + s.first);
    }
    std::printf("partial: %zu single options without dll_path refused before any op\n", sets.size());
}

void on_order_and_failures() {
    {
        Recorder r;
        std::string err;
        check(fast_open_sequence(on_v1(), r, err), "ON: " + err);
        check(r.calls == kOrder, "ON: the order engine_fits, load, view, staging, start_thread, guard, dll_open, report");
    }
    for (size_t k = 0; k + 1 < kOrder.size(); ++k) {     // every op but report can fail
        Recorder r;
        r.fail_at = kOrder[k];
        std::string err;
        check(!fast_open_sequence(on_v1(), r, err), "a failure in " + kOrder[k] + " fails open");
        check(r.calls.size() == k + 1 && r.calls.back() == kOrder[k], "nothing after the failing op " + kOrder[k]);
        check(err == "injected failure in " + kOrder[k], "the failing op's error: " + err);
    }
    // the guard is set before pi_open, and both on the DLL thread (start_thread comes before them)
    {
        Recorder r;
        std::string err;
        check(fast_open_sequence(on_v1(), r, err), "ON again");
        size_t thread = 0, guard = 0, open = 0;
        for (size_t i = 0; i < r.calls.size(); ++i) {
            if (r.calls[i] == "start_thread") thread = i;
            if (r.calls[i] == "guard") guard = i;
            if (r.calls[i] == "dll_open") open = i;
        }
        check(thread < guard && guard < open, "start_thread < guard < pi_open");
    }
    std::printf("on_order_and_failures: the ON order and %zu failure points\n", kOrder.size() - 1);
}

void invalid_on() {
    std::vector<std::pair<const char*, FastPrefillOptions>> cases;
    FastPrefillOptions o = on_v1(); o.dll_sha256 = "abc"; cases.push_back({"short sha", o});
    o = on_v1(); o.permit.clear(); cases.push_back({"api 1 without permit", o});
    o = on_v1(); o.api = 2; cases.push_back({"api 2 with a permit", o});
    o = on_v1(); o.faces = 1; cases.push_back({"api 1 with one face", o});
    o = on_v1(); o.report_dir.clear(); cases.push_back({"no report dir", o});
    o = on_v1(); o.planner.reset(); cases.push_back({"no planner", o});
    o = on_v1(); o.make_sink = nullptr; cases.push_back({"no sink factory", o});
    for (const auto& c : cases) {
        Recorder r;
        std::string err;
        check(!fast_open_sequence(c.second, r, err) && !err.empty(), std::string("refused: ") + c.first);
        check(r.calls.empty(), std::string("refused before any op: ") + c.first);
    }
    std::printf("invalid_on: %zu invalid ON configurations refused before any op\n", cases.size());
}

// ---- GLMNEXT-83 WP2: fast_open_or_skip (--fast-prefill-optional), the classification, the lines, the detail token ----
// Recorder's ops plus close / clear_cuda_error / warn, a code per failing op (as engine.cu's ops set it), an injected
// exception, and a "pi_open handle" so the meminfo case shows close() running pi_close.
struct SkipRecorder : Recorder {
    FastOpenFailure* f = nullptr;
    std::string fail_code;                                // the code the failing op names ("" = the stage's default)
    int fail_os = 0;
    std::string throw_at;                                 // the op that throws std::runtime_error
    bool on = false, handle = false;
    int closes = 0, clears = 0, warns = 0, pi_closes = 0;
    std::vector<std::string> warned;
    bool step2(const char* name, std::string& err) {
        if (throw_at == name) { calls.push_back(name); throw std::runtime_error(std::string("injected throw in ") + name); }
        if (fail_at == name && fail_code == "meminfo") handle = true;   // pi_open ran, meminfo failed after it
        const bool ok = step(name, err);
        if (!ok && f && !fail_code.empty()) { f->code = fail_code; f->os_error = fail_os; }
        return ok;
    }
    bool engine_fits(std::string& err) { return step2("engine_fits", err); }
    bool load(std::string& err) { return step2("load", err); }
    bool view(std::string& err) { return step2("view", err); }
    bool staging(std::string& err) { return step2("staging", err); }
    bool start_thread(std::string& err) { return step2("start_thread", err); }
    bool guard(std::string& err) { return step2("guard", err); }
    bool dll_open(std::string& err) {
        const bool ok = step2("dll_open", err);
        if (ok) { handle = true; on = true; }
        return ok;
    }
    void close() { ++closes; if (handle) { ++pi_closes; handle = false; } on = false; }
    void clear_cuda_error() { ++clears; }
    void warn(const FastOpenFailure& x) { ++warns; warned.push_back(fast_open_skipped_line(x)); }
};

const std::vector<std::string> kOps = {"engine_fits", "load", "view", "staging", "start_thread", "guard", "dll_open"};
std::string stage_of(const std::string& op) { return op == "start_thread" ? "thread" : op; }

// (1) optional=0: the 7 op failures and the refused mode (8 stages) end exactly as fast_open_sequence ends (R6)
void optional0_same() {
    int n = 0;
    for (const std::string& op : kOps) {
        for (const char* code : {"", "gpu_unsupported", "sha_mismatch", "dll_load", "pi_open", "meminfo"}) {
            Recorder a;
            a.fail_at = op;
            std::string ea;
            const bool oka = fast_open_sequence(on_v1(), a, ea);
            SkipRecorder b;
            FastOpenFailure fl;
            b.f = &fl;
            b.fail_at = op;
            b.fail_code = code;
            std::string eb;
            bool okb = true;
            const std::string printed = capture_stderr([&] { okb = fast_open_or_skip(on_v1(), b, eb, fl); });
            check(!oka && !okb, "optional=0: a failure in " + op + " fails open");
            check(ea == eb && a.calls == b.calls, "optional=0: the same error and ops as R6 at " + op);
            check(b.closes == 0 && b.clears == 0 && b.warns == 0 && printed.empty(), "optional=0: no close, no line at " + op);
            check(fl.stage == stage_of(op) && !fl.code.empty() && fl.msg == eb, "optional=0: the failure is still recorded: " + op);
            ++n;
        }
    }
    {   // the mode stage: refused before any op, same error
        FastPrefillOptions o = on_v1();
        o.dll_sha256 = "abc";
        Recorder a;
        std::string ea;
        check(!fast_open_sequence(o, a, ea), "mode refusal (R6)");
        SkipRecorder b;
        FastOpenFailure fl;
        std::string eb;
        check(!fast_open_or_skip(o, b, eb, fl) && ea == eb && b.calls.empty() && b.closes == 0 && b.warns == 0,
              "optional=0: the mode refusal as R6");
        check(fl.stage == "mode" && fl.code == "mode" && fl.class_name == "config", "mode: hard config");
        ++n;
    }
    {   // an exception: R6's "fast prefill open: <what>", no close
        SkipRecorder b;
        FastOpenFailure fl;
        b.throw_at = "staging";
        std::string eb;
        check(!fast_open_or_skip(on_v1(), b, eb, fl) && eb == "fast prefill open: injected throw in staging",
              "optional=0: an exception is R6's error: " + eb);
        check(b.closes == 0 && b.warns == 0 && fl.stage == "staging" && fl.code == "threw", "optional=0: no skip on a throw");
        ++n;
    }
    {   // success: nothing recorded, no close
        SkipRecorder b;
        FastOpenFailure fl;
        fl.code = "stale";
        std::string eb;
        check(fast_open_or_skip(on_v1(), b, eb, fl) && b.calls == kOrder && b.on && b.closes == 0 && fl.code.empty() &&
              fl.stage.empty(), "ON success through fast_open_or_skip");
        FastPrefillOptions op = on_v1();
        op.optional = true;
        SkipRecorder c;
        FastOpenFailure fc;
        check(fast_open_or_skip(op, c, eb, fc) && c.calls == kOrder && c.on && c.closes == 0 && c.warns == 0,
              "optional=1 success: the same order, no close, no line");
        SkipRecorder d;
        FastOpenFailure fd;
        check(fast_open_or_skip(FastPrefillOptions{}, d, eb, fd) && d.calls.empty() && fd.code.empty(), "OFF: no op");
    }
    std::printf("optional0_same: %d optional=0 failures end as R6 (same error, same ops, no close, no line)\n", n);
}

struct Row { const char* stage; const char* code; const char* cls; bool soft; };
// sec.3.2.2 of the GLMNEXT-83 design, every row (optional=1)
const std::vector<Row> kTable = {
    {"cli", "cli", "config", false},
    {"mode", "mode", "config", false},
    {"planner", "planner", "unsupported", true},
    {"engine_fits", "no_byte_cache", "environment", true},
    {"engine_fits", "transfer_diag", "environment", true},
    {"engine_fits", "gpu_unsupported", "unsupported", true},
    {"engine_fits", "report_dir", "environment", true},
    {"engine_fits", "pack_dir", "environment", true},
    {"engine_fits", "cuda", "internal", false},
    {"load", "loader", "config", false},
    {"load", "api", "config", false},
    {"load", "sha_format", "config", false},
    {"load", "dll_missing", "unsupported", true},
    {"load", "dll_unreadable", "integrity", false},
    {"load", "sha_mismatch", "integrity", false},
    {"load", "dll_load", "unsupported", true},
    {"load", "exports_v1", "config", false},
    {"load", "exports_v2", "config", false},
    {"view", "view", "unsupported", true},
    {"staging", "staging_alloc", "environment", true},
    {"thread", "thread", "environment", true},
    {"guard", "guard", "unsupported", true},
    {"dll_open", "dll_device", "environment", true},
    {"dll_open", "pi_open", "unsupported", true},
    {"dll_open", "meminfo", "environment", true},
    {"engine_fits", "threw", "internal", false},
    {"staging", "threw", "environment", true},
    {"load", "threw", "internal", false},
};

std::string op_of(const std::string& stage) { return stage == "thread" ? "start_thread" : stage; }

// (2) optional=1: every row of the table, soft -> true (close 1, warn 1, OFF), hard -> false (no close, no warn)
void optional1_table() {
    for (const Row& r : kTable) {
        FastOpenFailure x;
        x.stage = r.stage;
        x.code = r.code;
        check(std::string(fast_open_class(x)) == r.cls, std::string("class of ") + r.stage + "/" + r.code);
        check(fast_open_is_soft(x) == r.soft, std::string("soft of ") + r.stage + "/" + r.code);
    }
    // integrity is hard whatever the stage claims (P3)
    for (const char* st : {"load", "staging", "dll_open", "view", ""}) {
        for (const char* c : {"sha_mismatch", "dll_unreadable"}) {
            FastOpenFailure x;
            x.stage = st;
            x.code = c;
            check(std::string(fast_open_class(x)) == "integrity" && !fast_open_is_soft(x),
                  std::string("integrity is hard in every stage: ") + st + "/" + c);
        }
    }
    for (const char* c : {"", "other", "LoadLibraryW", "dll", "Sha_Mismatch", "pi_open "}) {
        FastOpenFailure x;
        x.stage = "load";
        x.code = c;
        check(std::string(fast_open_class(x)) == "internal" && !fast_open_is_soft(x), std::string("unknown code is hard: ") + c);
    }
    // through the sequence: rows whose stage is an op of fast_open_sequence
    int soft = 0, hard = 0;
    for (const Row& r : kTable) {
        const std::string stage = r.stage;
        if (stage == "cli" || stage == "mode" || stage == "planner" || std::string(r.code) == "threw") continue;
        FastPrefillOptions o = on_v1();
        o.optional = true;
        SkipRecorder b;
        FastOpenFailure fl;
        b.f = &fl;
        b.fail_at = op_of(stage);
        b.fail_code = r.code;
        b.fail_os = std::string(r.code) == "dll_load" ? 126 : 0;
        std::string err = "stale";
        bool ok = !r.soft;
        const std::string printed = capture_stderr([&] { ok = fast_open_or_skip(o, b, err, fl); });
        check(printed.empty(), std::string("the template prints nothing itself (warn is the op): ") + r.code);
        check(fl.stage == stage && fl.code == r.code && fl.class_name == r.cls, std::string("recorded: ") + r.code);
        check(fl.msg == "injected failure in " + op_of(stage), std::string("msg is the op's error: ") + r.code);
        check(std::find(b.calls.begin(), b.calls.end(), "report") == b.calls.end(), "no report after a failure");
        if (r.soft) {
            check(ok && err.empty(), std::string("soft: open goes on: ") + r.code);
            check(b.closes == 1 && b.clears == 1 && b.warns == 1 && !b.on, std::string("soft: close 1, clear 1, warn 1, OFF: ") + r.code);
            check(b.warned[0] == "WARN fast_prefill_open_skipped optional=1 class=" + std::string(r.cls) + " stage=" + stage +
                  " code=" + r.code + " os_error=" + std::to_string(b.fail_os) + " msg=injected failure in " + op_of(stage),
                  "E1: " + b.warned[0]);
            ++soft;
        } else {
            check(!ok && err == "injected failure in " + op_of(stage), std::string("hard: open fails with the op's error: ") + r.code);
            check(b.closes == 0 && b.clears == 0 && b.warns == 0, std::string("hard: no close, no line: ") + r.code);
            ++hard;
        }
    }
    // the stage defaults (an op that fails without naming a code)
    const std::vector<std::pair<std::string, std::string>> defaults = {
        {"engine_fits", "cuda"}, {"load", "loader"}, {"view", "view"}, {"staging", "staging_alloc"},
        {"start_thread", "thread"}, {"guard", "guard"}, {"dll_open", "pi_open"}};
    for (const auto& d : defaults) {
        FastPrefillOptions o = on_v1();
        o.optional = true;
        SkipRecorder b;
        FastOpenFailure fl;
        b.fail_at = d.first;
        std::string err;
        const bool ok = fast_open_or_skip(o, b, err, fl);
        check(fl.code == d.second, "default code of " + d.first + ": " + fl.code);
        check(ok == fast_open_is_soft(fl), "default code's class decides: " + d.first);
    }
    // meminfo after pi_open: close() runs pi_close exactly once
    {
        FastPrefillOptions o = on_v1();
        o.optional = true;
        SkipRecorder b;
        FastOpenFailure fl;
        b.f = &fl;
        b.fail_at = "dll_open";
        b.fail_code = "meminfo";
        std::string err;
        check(fast_open_or_skip(o, b, err, fl) && b.pi_closes == 1 && b.closes == 1 && !b.handle && !b.on,
              "meminfo after pi_open: skipped, pi_close ran once");
    }
    // dll_load: os_error reaches E1
    {
        FastPrefillOptions o = on_v1();
        o.optional = true;
        SkipRecorder b;
        FastOpenFailure fl;
        b.f = &fl;
        b.fail_at = "load";
        b.fail_code = "dll_load";
        b.fail_os = 126;
        std::string err;
        check(fast_open_or_skip(o, b, err, fl) && fl.os_error == 126 &&
              b.warned[0].find(" os_error=126 ") != std::string::npos, "dll_load: os_error 126 in E1");
    }
    std::printf("optional1_table: %zu rows classified; %d soft skips and %d hard failures through the sequence\n",
                kTable.size(), soft, hard);
}

// (3) an exception inside a stage: staging -> soft (environment), engine_fits -> hard (internal)
void optional1_throw() {
    FastPrefillOptions o = on_v1();
    o.optional = true;
    {
        SkipRecorder b;
        FastOpenFailure fl;
        b.throw_at = "staging";
        std::string err;
        check(fast_open_or_skip(o, b, err, fl) && err.empty(), "a throw in staging: skipped");
        check(fl.stage == "staging" && fl.code == "threw" && fl.class_name == "environment", "staging throw: environment");
        check(fl.msg == "fast prefill open: injected throw in staging" && b.closes == 1 && b.clears == 1 && b.warns == 1,
              "staging throw: msg, close, clear, warn");
        check(b.calls.back() == "staging", "staging throw: nothing after it");
    }
    {
        SkipRecorder b;
        FastOpenFailure fl;
        b.throw_at = "engine_fits";
        std::string err;
        check(!fast_open_or_skip(o, b, err, fl) && err == "fast prefill open: injected throw in engine_fits",
              "a throw in engine_fits: hard, R6's error");
        check(fl.stage == "engine_fits" && fl.code == "threw" && fl.class_name == "internal" && b.closes == 0 && b.warns == 0,
              "engine_fits throw: internal, no close");
    }
    for (const std::string& op : {std::string("load"), std::string("view"), std::string("guard"), std::string("dll_open")}) {
        SkipRecorder b;
        FastOpenFailure fl;
        b.throw_at = op;
        std::string err;
        check(!fast_open_or_skip(o, b, err, fl) && fl.stage == stage_of(op) && fl.class_name == "internal",
              "a throw in " + op + ": hard (internal), the stage named");
    }
    std::printf("optional1_throw: staging throw skipped, engine_fits / load / view / guard / dll_open throws are hard\n");
}

// (5) optional without dll_path: a partial configuration, refused before any op (with optional=1 too)
void optional_without_dll() {
    FastPrefillOptions o;
    o.optional = true;
    std::string why;
    check(fast_prefill_mode(o, why) == FastPrefillMode::Refuse && why.find("without dll_path") != std::string::npos,
          "optional alone is a partial configuration: " + why);
    SkipRecorder b;
    FastOpenFailure fl;
    std::string err;
    check(!fast_open_or_skip(o, b, err, fl) && b.calls.empty() && b.closes == 0 && b.warns == 0 && !err.empty(),
          "optional alone: refused before any op, never skipped");
    check(fl.stage == "mode" && fl.code == "mode" && fl.class_name == "config", "optional alone: hard config");
    Recorder r;
    check(!fast_open_sequence(o, r, err) && r.calls.empty(), "optional alone: fast_open_sequence refuses too");
    FastPrefillOptions on = on_v1();
    on.optional = true;
    check(fast_prefill_mode(on, why) == FastPrefillMode::On, "optional with a complete configuration is ON");
    std::printf("optional_without_dll: refused (partial configuration)\n");
}

// (6) E1 / E2 / O2 / O1: tokens only, msg's line breaks as spaces, 200 bytes at most
void lines() {
    FastOpenFailure f;
    f.stage = "load";
    f.code = "dll_load";
    f.os_error = 126;
    f.msg = "fast prefill dll: cannot load D:/x/prefix_native.dll:\r\nLoadLibraryW error 126\tend";
    check(fast_open_skipped_line(f) == "WARN fast_prefill_open_skipped optional=1 class=unsupported stage=load code=dll_load "
                                       "os_error=126 msg=fast prefill dll: cannot load D:/x/prefix_native.dll:  "
                                       "LoadLibraryW error 126 end",
          "E1: " + fast_open_skipped_line(f));
    FastOpenFailure h;
    h.stage = "load";
    h.code = "sha_mismatch";
    h.msg = "secret path D:/Users/someone/x.dll";
    check(fast_open_failed_line(h) == "ERROR fast_prefill_open_failed class=integrity stage=load code=sha_mismatch os_error=0",
          "E2: " + fast_open_failed_line(h));
    check(fast_open_failed_line(h).find("D:/") == std::string::npos, "E2 carries no msg / path");
    FastOpenFailure g = h;
    g.code = "D:/Users/someone/x.dll";
    g.stage = "load stage";
    check(fast_open_failed_line(g) == "ERROR fast_prefill_open_failed class=internal stage=other code=other os_error=0",
          "a token outside [a-z0-9_] is 'other': " + fast_open_failed_line(g));
    FastPrefillStatus s;
    s.skipped = true;
    s.fail_class = "unsupported";
    s.stage = "engine_fits";
    s.code = "gpu_unsupported";
    check(fast_open_off_info_line(s) == "INFO fast_prefill=0 fast_prefill_optional=1 fast_prefill_off_class=unsupported "
                                        "fast_prefill_off_stage=engine_fits fast_prefill_off_code=gpu_unsupported",
          "O2: " + fast_open_off_info_line(s));
    check(fast_open_off_info_line(s).find(" reason=") == std::string::npos, "O2: no generic key");
    check(std::string(fast_open_on_suffix(true)) == " fast_prefill_optional=1" && std::string(fast_open_on_suffix(false)).empty(),
          "O1 suffix: optional=1 only");
    // msg: 200 bytes at most, one line, a UTF-8 sequence never cut
    FastOpenFailure l = f;
    l.msg = std::string(150, 'a') + "\n" + std::string(150, 'b');
    const std::string e1 = fast_open_skipped_line(l);
    const std::string m = e1.substr(e1.find(" msg=") + 5);
    check(m.size() == 200 && m == std::string(150, 'a') + " " + std::string(49, 'b'), "msg: 200 bytes, the break a space");
    check(e1.find('\n') == std::string::npos && e1.find('\r') == std::string::npos, "E1 is one line");
    const std::string u8 = std::string(199, 'x') + "\xE3\x81\x82" + "tail";        // a 3-byte character at bytes 199..201
    check(fast_line_msg(u8) == std::string(199, 'x'), "msg: a UTF-8 sequence across byte 200 is dropped whole");
    check(fast_line_msg("short") == "short" && fast_line_msg("").empty(), "msg: short text unchanged");
    check(fast_line_msg(std::string(200, 'z')) == std::string(200, 'z'), "msg: exactly 200 bytes kept");
    // the template's warn op is the only printer: E1 from a real skip is one line
    {
        FastPrefillOptions o = on_v1();
        o.optional = true;
        SkipRecorder b;
        FastOpenFailure fl;
        b.fail_at = "view";
        std::string err;
        const std::string printed = capture_stderr([&] {
            if (fast_open_or_skip(o, b, err, fl)) std::fprintf(stderr, "%s\n", b.warned.at(0).c_str());
        });
        check(printed == b.warned[0] + "\n" || printed == b.warned[0] + "\r\n", "E1 printed as one line");
    }
    std::printf("lines: E1 / E2 / O2 / O1 formats, tokens only, msg one line of 200 bytes at most\n");
}

// (7) fast_detail_token: every row of sec.3.4.2's vocabulary and "other"; the fallback line
void detail_tokens() {
    const std::vector<std::tuple<const char*, std::string, const char*>> rows = {
        {"dll_rc_2", "fast prefill DLL: rc 2: PREFIX_LEASE_STOP", "lease_stop"},
        {"dll_rc_1", "fast prefill DLL: rc 1: prefix lease physical reserve 1088 MiB not met", "physical_reserve"},
        {"dll_rc_1", "fast prefill DLL: rc 1: resident VRAM admission refused", "vram_admission"},
        {"dll_rc_1", "fast prefill DLL: rc 1: LtPlan workspace cap", "lt_cap"},
        {"dll_rc_1", "fast prefill DLL: rc 1: CUDA error: out of memory", "oom"},
        {"dll_rc_1", "fast prefill DLL: rc 1: invalid resource handle", "invalid_resource_handle"},
        {"dll_rc_1", "fast prefill DLL: rc 1: short tensor read blk.3", "pack_read"},
        {"dll_rc_1", "fast prefill DLL: rc 1: embedding row read", "pack_read"},
        {"dll_rc_1", "fast prefill DLL: rc 1: short IQ layer read 12", "pack_read"},
        {"dll_rc_1", "fast prefill DLL: rc 1: token ID range", "token_range"},
        {"dll_rc_1", "fast prefill DLL: rc 1: nonfinite router input at layer 7", "nonfinite"},
        {"dll_rc_1", "fast prefill DLL: rc 1: prefix export consumer rejected", "emit_rejected"},
        {"dll_rc_-1", "fast prefill DLL: rc -1: cudaSetDevice on the DLL thread", "dll_device"},
        {"convert", "fast prefill convert: image position is not the prompt's length", "convert_position"},
        {"convert", "fast prefill convert: image tokens_sha256 is not the prompt's", "convert_tokens"},
        {"convert", "fast prefill convert: image logits", "convert_logits"},
        {"import", "fast prefill import: kda state shape", "import"},
        {"convert", "fast prefill convert: something new", "other"},
        {"free_below_reserve", "", "other"},
        {"threw", "glm engine: fast prefill: D:/Users/someone/secret.bin", "other"},
        {"dll_rc_3", "fast prefill DLL: rc 3: C:\\path\\with names", "other"},
    };
    for (const auto& r : rows) {
        const std::string t = fast_detail_token(std::get<0>(r), std::get<1>(r));
        check(t == std::get<2>(r), "detail of '" + std::get<1>(r) + "': " + t);
        check(fast_line_token(t) == t, "every detail token is a line token: " + t);
    }
    check(std::string(fast_detail_token("import", "fast prefill import: cudaMalloc: out of memory")) == "oom",
          "the table's order: oom before import");
    check(fast_fallback_line("failed", "dll_rc_2", "lease_stop", "fast prefill DLL: rc 2:\nPREFIX_LEASE_STOP") ==
              "INFO fast_prefill_fallback route=failed reason=dll_rc_2 detail=lease_stop msg=fast prefill DLL: rc 2: PREFIX_LEASE_STOP",
          "fallback line: " + fast_fallback_line("failed", "dll_rc_2", "lease_stop", "fast prefill DLL: rc 2:\nPREFIX_LEASE_STOP"));
    check(fast_fallback_line("refused", "", "other", "") == "INFO fast_prefill_fallback route=refused reason=- detail=other msg=",
          "fallback line: an empty reason is '-'");
    check(fast_fallback_line("broken", "a b", "other", std::string(300, 'q')).size() ==
              std::string("INFO fast_prefill_fallback route=broken reason=a_b detail=other msg=").size() + 200,
          "fallback line: spaces in the reason as '_', msg 200 bytes");
    check(fast_fallback_line("broken", "threw", "D:/x", "") == "INFO fast_prefill_fallback route=broken reason=threw detail=other msg=",
          "fallback line: the detail is a token");
    std::printf("detail_tokens: %zu raw texts mapped to the closed vocabulary\n", rows.size());
}

}  // namespace

int main() {
    try {
        off();
        partial();
        on_order_and_failures();
        invalid_on();
        optional0_same();          // GLMNEXT-83 WP2
        optional1_table();
        optional1_throw();
        optional_without_dll();
        lines();
        detail_tokens();
    } catch (const std::exception& e) {
        std::printf("FAIL after %ld checks: %s\n", g_checks, e.what());
        return 1;
    }
    std::printf("fast_off_test: %ld checks OK\n", g_checks);
    return 0;
}
