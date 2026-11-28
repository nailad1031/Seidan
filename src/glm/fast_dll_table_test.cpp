// Host only: no CUDA headers, libraries, contexts, model weights or DLL (the loader is a fake).
//
// GLMNEXT-26 gamma0 (W144-GAMMA0C1): engine.cu loads the fast prefill DLL with fast_dll_open and makes every DLL call on
// one FastPrefillWorker thread (src/glm/fast_prefill_dll.hpp).  This test runs both with a fake LoadLibrary /
// GetProcAddress / file hash and checks
//   (1) a v1-only DLL: api 1 loads (the five v1 entries wired to the right functions), api 2 is refused;
//   (2) a DLL with the v2 pair: api 1 and api 2 load, v2 wired; one v2 entry alone: api 2 refused, api 1 loads ("partial");
//   (3) a SHA-256 mismatch never reaches LoadLibrary; upper / lower case hex compare equal; a bad expected value or a
//       failed hash refuses before loading;
//   (4) each missing required export refuses and is named; a failed LoadLibrary refuses with its message;
//   (5) the worker: every job runs on the same thread (not the caller's); the tick runs while a job runs and never after
//       call() returned; a STOP flag reaches a polling "DLL" through the tick within milliseconds; a throwing job does
//       not break the worker; the destructor joins;
//   (6) fast_prefill_emit forwards to the sink (null user: refused).
//   (7) GLMNEXT-83 WP2: the code overload - None / Missing (exists false) / Unreadable (exists true or unset) /
//       ShaMismatch (load never called) / Load (os_error from last_load_error, 126) / ExportsV1 / ExportsV2 / Loader /
//       Api / ShaFormat, the error texts identical to the R6 signature's, and the codes' soft / hard classes.
//   (8) GLMNEXT-85 Option B1: p2_prefix_run_borrowed_img_v1 is optional (absent: loads, nullptr; present: wired; without
//       the v2 pair: not usable), the PrefixImageRows mirror, fast_image_rows_f32 and fast_image_rows_check.
#include "fast_prefill_dll.hpp"
#include "strata/glm/fast_prefill_plan.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace strata::glm;

namespace {

long g_checks = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) throw std::runtime_error(what);
}

// ---- a fake DLL: each entry returns its own code so the wiring is visible
void* f_pi_open() { return reinterpret_cast<void*>(uintptr_t(0x1000)); }
int g_closed = 0;
void f_pi_close(void*) { ++g_closed; }
const char* f_pi_error() { return "fake pi::error"; }
int f_run_v1(void*, const char*, const char*, const int32_t*, int, const int*, int, const char*, FastEmitFn, void*,
             const PrefixBorrow*, PrefixCompletion*) { return 11; }
int f_run_v2(void*, const char*, const char*, const int32_t*, int, const int*, int, const char*, FastEmitFn, void*,
             const PrefixBorrow*, PrefixCompletion*) { return 22; }
int f_guard_v1(const char*, const char*, const char*, int64_t) { return 31; }
int f_guard_v2(const char*, int64_t) { return 32; }

const std::string kSha = "6c1f2b9a8d7e5f4c3b2a1908f7e6d5c4b3a29180f7e6d5c4b3a29180f7e6d5c4";

struct FakeDll {
    std::map<std::string, void*> exports;
    std::string sha = kSha;
    bool hash_ok = true, load_ok = true;
    int hashes = 0, loads = 0;
    FastDllLoader loader() {
        FastDllLoader L;
        L.file_sha256 = [this](const std::string&, std::string& hex, std::string& err) {
            ++hashes;
            if (!hash_ok) { err = "cannot open the file"; return false; }
            hex = sha;
            return true;
        };
        L.load = [this](const std::string&, std::string& err) -> void* {
            ++loads;
            if (!load_ok) { err = "LoadLibraryW error 126"; return nullptr; }
            return reinterpret_cast<void*>(uintptr_t(0xD11));
        };
        L.symbol = [this](void* module, const char* name) -> void* {
            check(module == reinterpret_cast<void*>(uintptr_t(0xD11)), "symbols are looked up in the loaded module");
            const auto it = exports.find(name);
            return it == exports.end() ? nullptr : it->second;
        };
        return L;
    }
};

template <class F> void* sym(F f) { return reinterpret_cast<void*>(f); }

FakeDll v1_dll() {
    FakeDll d;
    d.exports = {{kFastSymPiOpen, sym(&f_pi_open)}, {kFastSymPiClose, sym(&f_pi_close)}, {kFastSymPiError, sym(&f_pi_error)},
                 {kFastSymRunV1, sym(&f_run_v1)}, {kFastSymGuardV1, sym(&f_guard_v1)},
                 {"p2_prefix_run", sym(&f_run_v1)}, {"pi_stats", sym(&f_pi_error)}};   // other exports are ignored
    return d;
}
FakeDll v2_dll() {
    FakeDll d = v1_dll();
    d.exports[kFastSymRunV2] = sym(&f_run_v2);
    d.exports[kFastSymGuardV2] = sym(&f_guard_v2);
    return d;
}

void table() {
    std::string err;
    FastPrefillApi a;
    // (1) v1 only
    {
        FakeDll d = v1_dll();
        check(fast_dll_open(d.loader(), "x.dll", kSha, 1, a, err), "v1 DLL, api 1: " + err);
        check(a.has_v1() && !a.has_v2() && std::string(fast_dll_v2_exports(a)) == "0", "v1 only");
        check(a.module == reinterpret_cast<void*>(uintptr_t(0xD11)), "module kept");
        check(a.pi_open() == reinterpret_cast<void*>(uintptr_t(0x1000)), "pi_open wired");
        g_closed = 0; a.pi_close(nullptr); check(g_closed == 1, "pi_close wired");
        check(std::string(a.pi_error()) == "fake pi::error", "pi_error wired");
        check(a.run_borrowed_v1(nullptr, "", "", nullptr, 0, nullptr, 0, "", nullptr, nullptr, nullptr, nullptr) == 11, "run v1 wired");
        check(a.lease_guard_v1("", "", "", 0) == 31, "guard v1 wired");
        FakeDll e = v1_dll();
        check(!fast_dll_open(e.loader(), "x.dll", kSha, 2, a, err), "v1 DLL, api 2 refused");
        check(err.find("api 2 needs") != std::string::npos && err.find("neither") != std::string::npos, "api 2 reason: " + err);
        check(!a.has_v1() && a.module == nullptr, "a refusal leaves the table empty");
    }
    // (2) with v2
    {
        FakeDll d = v2_dll();
        check(fast_dll_open(d.loader(), "x.dll", kSha, 1, a, err), "v2 DLL, api 1: " + err);
        check(a.has_v1() && a.has_v2() && std::string(fast_dll_v2_exports(a)) == "1", "v2 exports seen with api 1");
        FakeDll e = v2_dll();
        check(fast_dll_open(e.loader(), "x.dll", kSha, 2, a, err), "v2 DLL, api 2: " + err);
        check(a.run_borrowed_v2(nullptr, "", "", nullptr, 0, nullptr, 0, "", nullptr, nullptr, nullptr, nullptr) == 22, "run v2 wired");
        check(a.lease_guard_v2("", 0) == 32, "guard v2 wired");
        check(a.run_borrowed_v1(nullptr, "", "", nullptr, 0, nullptr, 0, "", nullptr, nullptr, nullptr, nullptr) == 11, "run v1 still wired");
        FakeDll p = v1_dll();
        p.exports[kFastSymRunV2] = sym(&f_run_v2);
        check(!fast_dll_open(p.loader(), "x.dll", kSha, 2, a, err) && err.find("only the run") != std::string::npos,
              "partial v2 (run only), api 2 refused: " + err);
        FakeDll q = v1_dll();
        q.exports[kFastSymGuardV2] = sym(&f_guard_v2);
        check(!fast_dll_open(q.loader(), "x.dll", kSha, 2, a, err) && err.find("only the guard") != std::string::npos,
              "partial v2 (guard only), api 2 refused: " + err);
        FakeDll r = v1_dll();
        r.exports[kFastSymGuardV2] = sym(&f_guard_v2);
        check(fast_dll_open(r.loader(), "x.dll", kSha, 1, a, err) && std::string(fast_dll_v2_exports(a)) == "partial",
              "partial v2 with api 1 loads and is reported");
    }
    // (3) the hash
    {
        FakeDll d = v2_dll();
        d.sha[10] = d.sha[10] == '0' ? '1' : '0';
        check(!fast_dll_open(d.loader(), "x.dll", kSha, 1, a, err), "sha mismatch refused");
        check(d.hashes == 1 && d.loads == 0, "a mismatch never loads");
        check(err.find("not loaded") != std::string::npos, "mismatch reason: " + err);
        FakeDll u = v2_dll();
        std::string upper = kSha;
        for (char& c : upper) if (c >= 'a' && c <= 'f') c = char(c - 'a' + 'A');
        check(fast_dll_open(u.loader(), "x.dll", upper, 1, a, err), "upper-case expected sha: " + err);
        FakeDll w = v2_dll();
        w.sha = upper;
        check(fast_dll_open(w.loader(), "x.dll", kSha, 1, a, err), "upper-case file sha: " + err);
        FakeDll b = v2_dll();
        check(!fast_dll_open(b.loader(), "x.dll", kSha.substr(1), 1, a, err) && b.hashes == 0 && b.loads == 0,
              "a 63-hex expected value refuses before hashing");
        FakeDll h = v2_dll();
        h.hash_ok = false;
        check(!fast_dll_open(h.loader(), "x.dll", kSha, 1, a, err) && h.loads == 0 && err.find("cannot hash") != std::string::npos,
              "a failed hash refuses before loading");
    }
    // (4) missing exports, a failed load, bad arguments
    {
        for (const char* name : {kFastSymPiOpen, kFastSymPiClose, kFastSymPiError, kFastSymRunV1, kFastSymGuardV1}) {
            FakeDll d = v2_dll();
            d.exports.erase(name);
            check(!fast_dll_open(d.loader(), "x.dll", kSha, 1, a, err), std::string("missing ") + name + " refused");
            check(err.find(name) != std::string::npos && err.find("lacks") != std::string::npos, "the missing export is named: " + err);
            check(d.loads == 1, "the hash matched, the module was loaded, its table refused");
        }
        FakeDll two = v2_dll();
        two.exports.erase(kFastSymPiOpen);
        two.exports.erase(kFastSymGuardV1);
        check(!fast_dll_open(two.loader(), "x.dll", kSha, 1, a, err) && err.find(kFastSymPiOpen) != std::string::npos &&
              err.find(kFastSymGuardV1) != std::string::npos, "two missing exports are both named: " + err);
        FakeDll l = v2_dll();
        l.load_ok = false;
        check(!fast_dll_open(l.loader(), "x.dll", kSha, 1, a, err) && err.find("error 126") != std::string::npos,
              "a failed LoadLibrary refuses with its message: " + err);
        FakeDll z = v2_dll();
        check(!fast_dll_open(z.loader(), "x.dll", kSha, 3, a, err) && !fast_dll_open(z.loader(), "x.dll", kSha, 0, a, err) &&
              z.hashes == 0, "api 0 / 3 refused before hashing");
        FakeDll inc = v2_dll();
        FastDllLoader incomplete = inc.loader();
        incomplete.symbol = nullptr;
        check(!fast_dll_open(incomplete, "x.dll", kSha, 1, a, err) && inc.hashes == 0, "an incomplete loader refuses");
    }
    std::printf("table: v1 / v2 / partial v2 / sha / missing exports / load failure all behave\n");
}

// ---- GLMNEXT-83 WP2: the code overload (FastDllOpenCode, os_error), exists / last_load_error on the fake loader ----
struct FakeDll2 : FakeDll {
    bool present = true;                                  // exists(path)
    bool with_exists = true, with_os = true;
    int os = 126;
    int exists_calls = 0, os_calls = 0;
    FastDllLoader loader2() {
        FastDllLoader L = loader();
        if (with_exists) L.exists = [this](const std::string&) { ++exists_calls; return present; };
        if (with_os) L.last_load_error = [this]() { ++os_calls; return os; };
        return L;
    }
};
FakeDll2 v2_dll2() { FakeDll2 d; static_cast<FakeDll&>(d) = v2_dll(); return d; }

void codes() {
    FastPrefillApi a;
    std::string err, err_old;
    FastDllOpenCode c = FastDllOpenCode::Load;
    int os = -1;
    // success: None, os 0, neither optional callback asked
    {
        FakeDll2 d = v2_dll2();
        check(fast_dll_open(d.loader2(), "x.dll", kSha, 2, a, err, c, os) && c == FastDllOpenCode::None && os == 0,
              "loaded: code None, os 0");
        check(d.exists_calls == 0 && d.os_calls == 0 && a.has_v2(), "loaded: exists / last_load_error not asked");
        check(std::string(fast_dll_open_code_name(c)) == "none", "None's name");
    }
    // missing: the hash failed and the file is not there -> dll_missing (soft), load never called, R6's text
    {
        FakeDll2 d = v2_dll2();
        d.hash_ok = false;
        d.present = false;
        check(!fast_dll_open(d.loader2(), "x.dll", kSha, 1, a, err, c, os) && c == FastDllOpenCode::Missing,
              "missing: code Missing");
        check(d.loads == 0 && d.exists_calls == 1 && std::string(fast_dll_open_code_name(c)) == "dll_missing", "missing: no load");
        FakeDll2 e = v2_dll2();
        e.hash_ok = false;
        e.present = false;
        check(!fast_dll_open(e.loader2(), "x.dll", kSha, 1, a, err_old) && err_old == err &&
              err.find("cannot hash") != std::string::npos, "missing: the same text as R6's signature");
    }
    // unreadable: the hash failed and the file is there (or exists is not given) -> dll_unreadable (hard)
    {
        FakeDll2 d = v2_dll2();
        d.hash_ok = false;
        d.present = true;
        check(!fast_dll_open(d.loader2(), "x.dll", kSha, 1, a, err, c, os) && c == FastDllOpenCode::Unreadable &&
              d.loads == 0 && std::string(fast_dll_open_code_name(c)) == "dll_unreadable", "unreadable: code, no load");
        FakeDll2 n = v2_dll2();
        n.hash_ok = false;
        n.present = false;
        n.with_exists = false;
        check(!fast_dll_open(n.loader2(), "x.dll", kSha, 1, a, err, c, os) && c == FastDllOpenCode::Unreadable &&
              n.exists_calls == 0, "no exists(): a failed hash is unreadable (the hard side)");
        FakeDll2 t = v2_dll2();
        t.hash_ok = false;
        FastDllLoader L = t.loader2();
        L.exists = [](const std::string&) -> bool { throw std::runtime_error("exists threw"); };
        check(!fast_dll_open(L, "x.dll", kSha, 1, a, err, c, os) && c == FastDllOpenCode::Unreadable,
              "a throwing exists(): unreadable");
    }
    // mismatch: never load(), in the code overload too, whatever exists says
    {
        FakeDll2 d = v2_dll2();
        d.sha[3] = d.sha[3] == '0' ? '1' : '0';
        check(!fast_dll_open(d.loader2(), "x.dll", kSha, 2, a, err, c, os) && c == FastDllOpenCode::ShaMismatch,
              "mismatch: code ShaMismatch");
        check(d.loads == 0 && d.hashes == 1 && d.exists_calls == 0 && d.os_calls == 0 && a.module == nullptr,
              "mismatch: load() is never called");
        check(err.find("not loaded") != std::string::npos && std::string(fast_dll_open_code_name(c)) == "sha_mismatch",
              "mismatch: R6's text");
    }
    // load failure: os_error from last_load_error (126 = a dependent DLL missing), R6's text
    {
        FakeDll2 d = v2_dll2();
        d.load_ok = false;
        d.os = 126;
        check(!fast_dll_open(d.loader2(), "x.dll", kSha, 1, a, err, c, os) && c == FastDllOpenCode::Load && os == 126,
              "load: code Load, os_error 126");
        check(d.loads == 1 && d.os_calls == 1 && err.find("cannot load x.dll: LoadLibraryW error 126") != std::string::npos,
              "load: R6's text: " + err);
        check(std::string(fast_dll_open_code_name(c)) == "dll_load", "Load's name");
        FakeDll2 e = v2_dll2();
        e.load_ok = false;
        e.with_os = false;
        check(!fast_dll_open(e.loader2(), "x.dll", kSha, 1, a, err, c, os) && c == FastDllOpenCode::Load && os == 0,
              "load without last_load_error: os_error 0");
        FakeDll2 g = v2_dll2();
        g.load_ok = false;
        g.os = 193;
        check(!fast_dll_open(g.loader2(), "x.dll", kSha, 1, a, err, c, os) && os == 193, "load: os_error 193");
    }
    // exports: v1 missing -> ExportsV1, api 2 without the v2 pair -> ExportsV2
    {
        FakeDll2 d = v2_dll2();
        d.exports.erase(kFastSymPiError);
        check(!fast_dll_open(d.loader2(), "x.dll", kSha, 1, a, err, c, os) && c == FastDllOpenCode::ExportsV1 &&
              err.find("lacks") != std::string::npos && std::string(fast_dll_open_code_name(c)) == "exports_v1",
              "a missing v1 export: ExportsV1");
        FakeDll2 e;
        static_cast<FakeDll&>(e) = v1_dll();
        check(!fast_dll_open(e.loader2(), "x.dll", kSha, 2, a, err, c, os) && c == FastDllOpenCode::ExportsV2 &&
              err.find("api 2 needs") != std::string::npos && std::string(fast_dll_open_code_name(c)) == "exports_v2",
              "api 2 on a v1 DLL: ExportsV2");
        check(e.loads == 1, "exports: the module was loaded (the sha matched)");
    }
    // the configuration codes: Loader, Api, ShaFormat (before hashing)
    {
        FakeDll2 d = v2_dll2();
        FastDllLoader L = d.loader2();
        L.load = nullptr;
        check(!fast_dll_open(L, "x.dll", kSha, 1, a, err, c, os) && c == FastDllOpenCode::Loader && d.hashes == 0,
              "an incomplete loader: Loader");
        check(!fast_dll_open(d.loader2(), "x.dll", kSha, 3, a, err, c, os) && c == FastDllOpenCode::Api && d.hashes == 0,
              "api 3: Api");
        check(!fast_dll_open(d.loader2(), "x.dll", "xyz", 1, a, err, c, os) && c == FastDllOpenCode::ShaFormat && d.hashes == 0,
              "a bad expected sha: ShaFormat");
        check(std::string(fast_dll_open_code_name(FastDllOpenCode::Loader)) == "loader" &&
              std::string(fast_dll_open_code_name(FastDllOpenCode::Api)) == "api" &&
              std::string(fast_dll_open_code_name(FastDllOpenCode::ShaFormat)) == "sha_format", "config names");
    }
    // the code names are the open-failure codes and classify as the table says
    {
        const std::vector<std::pair<FastDllOpenCode, bool>> soft = {
            {FastDllOpenCode::Loader, false}, {FastDllOpenCode::Api, false}, {FastDllOpenCode::ShaFormat, false},
            {FastDllOpenCode::Missing, true}, {FastDllOpenCode::Unreadable, false}, {FastDllOpenCode::ShaMismatch, false},
            {FastDllOpenCode::Load, true}, {FastDllOpenCode::ExportsV1, false}, {FastDllOpenCode::ExportsV2, false}};
        for (const auto& s : soft) {
            FastOpenFailure f;
            f.stage = "load";
            f.code = fast_dll_open_code_name(s.first);
            check(fast_open_is_soft(f) == s.second, "load code " + f.code + " soft=" + (s.second ? "1" : "0"));
        }
    }
    std::printf("codes: none / missing / unreadable / mismatch (no load) / load (os_error) / exports v1 / v2 / config\n");
}

void worker() {
    // (5) one thread for every job
    {
        FastPrefillWorker w;
        std::vector<std::thread::id> ids;
        for (int k = 0; k < 100; ++k) w.call([&] { ids.push_back(std::this_thread::get_id()); });
        check(w.calls() == 100 && ids.size() == 100, "100 calls ran");
        for (const auto& id : ids) check(id == ids[0], "every job on the same thread");
        check(ids[0] != std::this_thread::get_id() && ids[0] == w.thread_id(), "the worker's thread, not the caller's");
    }
    // the tick runs while a job runs, and never after call() returned
    {
        FastPrefillWorker w;
        std::atomic<int> ticks{0};
        std::atomic<bool> returned{false}, late{false};
        w.call([] { std::this_thread::sleep_for(std::chrono::milliseconds(60)); },
               [&] { if (returned.load()) late = true; ++ticks; });
        returned = true;
        const int seen = ticks.load();
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        check(seen > 0, "the tick ran while the job ran");
        check(ticks.load() == seen && !late.load(), "no tick after call() returned");
        int none = 0;
        w.call([] {}, {});                                   // no tick given: plain wait
        w.call([] {}, [&] { ++none; });                      // an instant job: a tick may not even run
        check(none >= 0, "an instant job with a tick returns");
    }
    // STOP: the caller's stop flag reaches the "DLL" (polling its cell) through the tick
    {
        FastPrefillWorker w;
        std::atomic<bool> stop{false};
        volatile uint32_t cell = 0;
        bool saw = false;
        double ms = 0;
        std::thread user([&] { std::this_thread::sleep_for(std::chrono::milliseconds(40)); stop = true; });
        const auto t0 = std::chrono::steady_clock::now();
        w.call([&] {                                         // borrow.h borrow_check_stop: *b->stop polled per expert
            for (int k = 0; k < 5000 && !saw; ++k) {
                if (cell) saw = true;
                else std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }, [&] { if (stop.load(std::memory_order_relaxed)) cell = 1u; });
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        user.join();
        check(saw, "the polling job saw the STOP cell");
        check(ms < 2000, "STOP ended the job within ~the tick (" + std::to_string(ms) + " ms)");
        std::printf("worker: STOP reached the job after %.1f ms (the stop flag was set at 40 ms)\n", ms);
    }
    // a throwing job does not break the worker
    {
        FastPrefillWorker w;
        w.call([] { throw std::runtime_error("job failure"); });
        int after = 0;
        w.call([&] { after = 7; });
        check(after == 7 && w.calls() == 2, "the worker survives a throwing job");
    }
    // a worker that never ran a job joins too
    { FastPrefillWorker idle; (void) idle; }
    check(fast_unix_now() > 1700000000, "fast_unix_now is unix seconds");
}

struct CountingSink final : FastPrefillSink {
    int chunks = 0;
    uint64_t elements = 0;
    int emit(int kind, int, int type, uint64_t, const void* data, uint64_t count) noexcept override {
        if (!data || kind == 99 || type == 99) return 1;
        ++chunks;
        elements += count;
        return 0;
    }
    bool finish(PrefixImage&, std::string&) override { return true; }
};

void emit_trampoline() {
    CountingSink s;
    const float x[4] = {1, 2, 3, 4};
    FastEmitFn fn = &fast_prefill_emit;
    check(fn(&s, kFastEmitHead, -1, kFastTypeF32, 0, x, 4) == 0 && s.chunks == 1 && s.elements == 4, "forwarded and accepted");
    check(fn(&s, 99, -1, kFastTypeF32, 4, x, 4) == 1 && s.chunks == 1, "the sink's refusal is returned");
    check(fn(nullptr, kFastEmitHead, -1, kFastTypeF32, 0, x, 4) == 1, "no sink: refused");
}

// (8) GLMNEXT-85 Option B1: the optional _img_v1 entry, the PrefixImageRows mirror and the engine's pre-lend row check
int f_run_img(void*, const char*, const char*, const int32_t*, int, const int*, int, const char*, FastEmitFn, void*,
              const PrefixBorrow*, PrefixCompletion*, const PrefixImageRows* images) {
    return images ? 40 + int(images->count) : 44;
}
void img_v1() {
    std::string err;
    FastPrefillApi a;
    // absent (every DLL before GLMNEXT-85): loads with api 1 and api 2, nullptr, never an error, the same messages
    for (int api : {1, 2}) {
        FakeDll d = v2_dll();
        check(fast_dll_open(d.loader(), "x.dll", kSha, api, a, err), "no _img_v1, api " + std::to_string(api) + ": " + err);
        check(a.run_borrowed_img_v1 == nullptr && !a.has_img_v1() && std::string(fast_dll_img_v1_export(a)) == "0",
              "no _img_v1: absent, export 0");
    }
    // present with the v2 pair: wired, has_img_v1
    {
        FakeDll d = v2_dll();
        d.exports[kFastSymRunImgV1] = sym(&f_run_img);
        check(fast_dll_open(d.loader(), "x.dll", kSha, 2, a, err), "_img_v1 DLL, api 2: " + err);
        check(a.has_img_v1() && std::string(fast_dll_img_v1_export(a)) == "1", "_img_v1 seen");
        const PrefixImageRows m = fast_image_rows_f32(nullptr, 3, nullptr);
        check(a.run_borrowed_img_v1(nullptr, "", "", nullptr, 0, nullptr, 0, "", nullptr, nullptr, nullptr, nullptr, &m) == 43 &&
                  a.run_borrowed_img_v1(nullptr, "", "", nullptr, 0, nullptr, 0, "", nullptr, nullptr, nullptr, nullptr, nullptr) == 44,
              "_img_v1 wired (13th argument passed)");
        check(a.run_borrowed_v2(nullptr, "", "", nullptr, 0, nullptr, 0, "", nullptr, nullptr, nullptr, nullptr) == 22, "v2 unchanged");
    }
    // present without v2 (a v1 DLL): loads with api 1, has_img_v1 false (img_v1 builds on v2)
    {
        FakeDll d = v1_dll();
        d.exports[kFastSymRunImgV1] = sym(&f_run_img);
        check(fast_dll_open(d.loader(), "x.dll", kSha, 1, a, err), "_img_v1 without v2, api 1: " + err);
        check(a.run_borrowed_img_v1 != nullptr && !a.has_img_v1() && std::string(fast_dll_img_v1_export(a)) == "0",
              "_img_v1 without v2: not usable");
    }
    // the ABI mirror (native.h PrefixImageRows)
    check(sizeof(PrefixImageRows) == 56 && offsetof(PrefixImageRows, magic) == 4 && offsetof(PrefixImageRows, dtype) == 12 &&
              offsetof(PrefixImageRows, width) == 16 && offsetof(PrefixImageRows, reserved0) == 24 &&
              offsetof(PrefixImageRows, positions) == 32 && offsetof(PrefixImageRows, rows) == 40 &&
              offsetof(PrefixImageRows, rows_bytes) == 48,
          "PrefixImageRows layout");
    char tag[4];
    std::memcpy(tag, &kFastImageMagic, 4);
    check(std::memcmp(tag, "PIR1", 4) == 0 && std::string(kFastSymRunImgV1) == "p2_prefix_run_borrowed_img_v1", "magic / symbol");
    std::vector<int32_t> pos = {3, 7, 9};
    std::vector<float> rows(3 * 4096, 0.5f);
    const PrefixImageRows m = fast_image_rows_f32(pos.data(), pos.size(), rows.data());
    check(m.struct_size == 56 && m.magic == kFastImageMagic && m.version == 1 && m.dtype == kFastImageF32 && m.width == 4096 &&
              m.count == 3 && m.reserved0 == 0 && m.reserved1 == 0 && m.positions == pos.data() && m.rows == rows.data() &&
              m.rows_bytes == 3ull * 4096 * 4,
          "fast_image_rows_f32 fields");
    // fast_image_rows_check (Engine::fast_prefill_images, before anything changes)
    std::string why;
    auto refused = [&](std::vector<int32_t> p, std::vector<float> r, int n, const char* token) {
        why.clear();
        const bool ok = fast_image_rows_check(p.empty() ? nullptr : p.data(), p.size(), r.empty() ? nullptr : r.data(), r.size(), n, why);
        check(!ok && why == token, std::string("rows check ") + token + " (got " + why + ")");
    };
    check(fast_image_rows_check(pos.data(), pos.size(), rows.data(), rows.size(), 10, why), "rows check ok");
    refused({}, {}, 10, "images_empty");
    refused({1, 2}, std::vector<float>(2 * 4096 - 1, 0.f), 10, "images_shape");
    refused({1, 2}, std::vector<float>(3 * 4096, 0.f), 10, "images_shape");
    refused({1, 2, 3}, std::vector<float>(3 * 4096, 0.f), 2, "images_shape");            // more rows than tokens
    refused({2, 1}, std::vector<float>(2 * 4096, 0.f), 10, "images_order");
    refused({1, 1}, std::vector<float>(2 * 4096, 0.f), 10, "images_order");
    refused({-1, 1}, std::vector<float>(2 * 4096, 0.f), 10, "images_order");
    refused({1, 10}, std::vector<float>(2 * 4096, 0.f), 10, "images_range");
    std::vector<float> nan(2 * 4096, 0.f);
    nan[4097] = std::nanf("");
    refused({1, 2}, nan, 10, "images_nonfinite");
    std::vector<float> inf(2 * 4096, 0.f);
    inf[0] = -std::numeric_limits<float>::infinity();
    refused({1, 2}, inf, 10, "images_nonfinite");
}

// (9) Phase 2A/2B: optional p2_prefix_has_chunk_iq probe (old DLLs lack it -> false, never an error)
int f_has_chunk_iq_1() { return 1; }
int f_has_chunk_iq_0() { return 0; }
void chunk_iq() {
    std::string err;
    FastPrefillApi a;
    // old DLL without p2_prefix_has_chunk_iq
    for (int api : {1, 2}) {
        FakeDll d = v2_dll();
        check(fast_dll_open(d.loader(), "x.dll", kSha, api, a, err), "no chunk_iq, api " + std::to_string(api) + ": " + err);
        check(!a.has_chunk_iq() && std::string(fast_dll_chunk_iq_export(a)) == "0", "old DLL: has_chunk_iq false");
    }
    // new DLL with p2_prefix_has_chunk_iq() == 1 and v2
    {
        FakeDll d = v2_dll();
        d.exports[kFastSymHasChunkIq] = sym(&f_has_chunk_iq_1);
        check(fast_dll_open(d.loader(), "x.dll", kSha, 2, a, err), "chunk_iq=1, api 2: " + err);
        check(a.has_chunk_iq() && std::string(fast_dll_chunk_iq_export(a)) == "1", "chunk_iq=1 with v2: true");
    }
    // returning 0 -> false
    {
        FakeDll d = v2_dll();
        d.exports[kFastSymHasChunkIq] = sym(&f_has_chunk_iq_0);
        check(fast_dll_open(d.loader(), "x.dll", kSha, 2, a, err), "chunk_iq=0, api 2: " + err);
        check(!a.has_chunk_iq() && std::string(fast_dll_chunk_iq_export(a)) == "0", "chunk_iq=0: false");
    }
    // present without v2 (v1 DLL) -> false (chunk_iq requires v2)
    {
        FakeDll d = v1_dll();
        d.exports[kFastSymHasChunkIq] = sym(&f_has_chunk_iq_1);
        check(fast_dll_open(d.loader(), "x.dll", kSha, 1, a, err), "chunk_iq without v2, api 1: " + err);
        check(!a.has_chunk_iq() && std::string(fast_dll_chunk_iq_export(a)) == "0", "chunk_iq without v2: false");
    }
    check(std::string(kFastSymHasChunkIq) == "p2_prefix_has_chunk_iq", "chunk_iq symbol name");
}

// (10) R7.4 Phase 2C: optional p2_prefix_has_kv_in_place / v3 / img_v2 probe (old DLLs lack them -> false)
int f_has_kv_in_place_1() { return 1; }
int f_has_kv_in_place_0() { return 0; }
int f_run_v3(void*, const char*, const char*, const int32_t*, int, const int*, int, const char*, FastEmitFn, void*,
             const PrefixBorrow*, PrefixCompletion*, const PrefixKvInPlace* kv) {
    return kv ? 30 + int(kv->layer_count) : 30;
}
int f_run_img_v2(void*, const char*, const char*, const int32_t*, int, const int*, int, const char*, FastEmitFn, void*,
                 const PrefixBorrow*, PrefixCompletion*, const PrefixImageRows* img, const PrefixKvInPlace* kv) {
    return (img ? 100 : 0) + (kv ? int(kv->layer_count) : 0);
}
void kv_in_place() {
    std::string err;
    FastPrefillApi a;
    // old DLL without kv_in_place exports
    for (int api : {1, 2}) {
        FakeDll d = v2_dll();
        check(fast_dll_open(d.loader(), "x.dll", kSha, api, a, err), "no kv_in_place, api " + std::to_string(api) + ": " + err);
        check(!a.has_kv_in_place() && std::string(fast_dll_kv_in_place_export(a)) == "0", "old DLL: has_kv_in_place false");
    }
    // full R7.4 DLL with v2 + has_kv_in_place + v3 + img_v2
    {
        FakeDll d = v2_dll();
        d.exports[kFastSymHasKvInPlace] = sym(&f_has_kv_in_place_1);
        d.exports[kFastSymRunV3] = sym(&f_run_v3);
        d.exports[kFastSymRunImgV2] = sym(&f_run_img_v2);
        check(fast_dll_open(d.loader(), "x.dll", kSha, 2, a, err), "kv_in_place full, api 2: " + err);
        check(a.has_kv_in_place() && std::string(fast_dll_kv_in_place_export(a)) == "1", "kv_in_place full: true");
        PrefixKvInPlace kv{sizeof(PrefixKvInPlace), kFastKvInPlaceVersion, kFastKvInPlaceLayers, 0, nullptr};
        check(a.run_borrowed_v3(nullptr, "", "", nullptr, 0, nullptr, 0, "", nullptr, nullptr, nullptr, nullptr, &kv) == 42, "v3 wired");
        check(a.run_borrowed_v3(nullptr, "", "", nullptr, 0, nullptr, 0, "", nullptr, nullptr, nullptr, nullptr, nullptr) == 30, "v3 null kv");
        PrefixImageRows img{};
        check(a.run_borrowed_img_v2(nullptr, "", "", nullptr, 0, nullptr, 0, "", nullptr, nullptr, nullptr, nullptr, &img, &kv) == 112, "img_v2 wired");
    }
    // partial: missing img_v2 or missing v3 or probe returning 0 -> has_kv_in_place() == false
    {
        FakeDll d = v2_dll();
        d.exports[kFastSymHasKvInPlace] = sym(&f_has_kv_in_place_1);
        d.exports[kFastSymRunV3] = sym(&f_run_v3);
        check(fast_dll_open(d.loader(), "x.dll", kSha, 2, a, err) && !a.has_kv_in_place(), "missing img_v2 -> has_kv_in_place false");
    }
    {
        FakeDll d = v2_dll();
        d.exports[kFastSymHasKvInPlace] = sym(&f_has_kv_in_place_0);
        d.exports[kFastSymRunV3] = sym(&f_run_v3);
        d.exports[kFastSymRunImgV2] = sym(&f_run_img_v2);
        check(fast_dll_open(d.loader(), "x.dll", kSha, 2, a, err) && !a.has_kv_in_place(), "probe==0 -> has_kv_in_place false");
    }
    check(std::string(kFastSymHasKvInPlace) == "p2_prefix_has_kv_in_place" &&
          std::string(kFastSymRunV3) == "p2_prefix_run_borrowed_v3" &&
          std::string(kFastSymRunImgV2) == "p2_prefix_run_borrowed_img_v2",
          "kv_in_place symbol names");
}

// (11) Quantized kv_in_place ABI v2 pure arg builder, optional caps negotiation, and import quant guard
uint32_t f_kv_caps_0x7() { return 0x7u; }
uint32_t f_kv_caps_0x3() { return 0x3u; }
uint32_t f_kv_caps_0x6() { return 0x6u; }
uint32_t f_kv_caps_0x0() { return 0x0u; }
uint32_t f_kv_caps_0x8() { return 0x8u; }
uint32_t f_kv_caps_all() { return 0xFFFFFFFFu; }

FakeDll kvip_v3_dll() {
    FakeDll d = v2_dll();
    d.exports[kFastSymHasKvInPlace] = sym(&f_has_kv_in_place_1);
    d.exports[kFastSymRunV3] = sym(&f_run_v3);
    d.exports[kFastSymRunImgV2] = sym(&f_run_img_v2);
    return d;
}

void kv_in_place_quant_abi_and_caps() {
    // Pure builder: mode 0 (fp16) must be byte-for-byte identical to v1 (24 B), and v2 must never encode quant=0
    {
        PrefixKvLayer layers[kFastKvInPlaceLayers]{};
        for (uint32_t i = 0; i < kFastKvInPlaceLayers; ++i) {
            layers[i].layer = int32_t(i);
            layers[i].cap = 4096;
        }
        PrefixKvInPlace ref_v1{};
        ref_v1.struct_size = uint32_t(sizeof(PrefixKvInPlace));
        ref_v1.version = kFastKvInPlaceVersion;
        ref_v1.layer_count = kFastKvInPlaceLayers;
        ref_v1.reserved = 0u;
        ref_v1.layers = layers;

        const PrefixKvInPlace got_fp16 = fast_make_kv_in_place_arg(kvq::kFp16, layers);
        static_assert(sizeof(PrefixKvInPlace) == 24, "PrefixKvInPlace size must stay 24 B");
        check(std::memcmp(&got_fp16, &ref_v1, sizeof(PrefixKvInPlace)) == 0,
              "fast_make_kv_in_place_arg(fp16) must be 24-byte identical to v1");
        check(got_fp16.struct_size == 24u && got_fp16.version == 1u && got_fp16.layer_count == 12u &&
                  got_fp16.reserved == 0u && got_fp16.layers == layers,
              "fp16 arg fields");

        const PrefixKvInPlace got_q8 = fast_make_kv_in_place_arg(kvq::kQ8, layers);
        check(got_q8.struct_size == 24u && got_q8.version == 2u && got_q8.layer_count == 12u &&
                  got_q8.reserved == 0x00022001u && got_q8.layers == layers,
              "q8 arg fields (version=2, reserved=0x00022001)");

        const PrefixKvInPlace got_q4 = fast_make_kv_in_place_arg(kvq::kQ4, layers);
        check(got_q4.struct_size == 24u && got_q4.version == 2u && got_q4.layer_count == 12u &&
                  got_q4.reserved == 0x00012002u && got_q4.layers == layers,
              "q4 arg fields (version=2, reserved=0x00012002)");

        int uq = -1;
        uint32_t urb = 0;
        check(fast_kv_in_place_unpack_v2(got_q8.reserved, uq, urb) && uq == kvq::kQ8 &&
                  urb == uint32_t(kvq::row_bytes(kvq::kQ8)),
              "unpack q8 reserved");
        check(fast_kv_in_place_unpack_v2(got_q4.reserved, uq, urb) && uq == kvq::kQ4 &&
                  urb == uint32_t(kvq::row_bytes(kvq::kQ4)),
              "unpack q4 reserved");
        check(fast_kv_in_place_pack_v2(kvq::kFp16) == 0u, "pack_v2 rejects fp16 (quant=0)");
        check(!fast_kv_in_place_unpack_v2(0u | (1024u << 8), uq, urb), "unpack_v2 rejects quant=0");
        check(!fast_kv_in_place_unpack_v2(0x01022001u, uq, urb), "unpack_v2 rejects non-zero top 8 bits");
        check(!fast_kv_in_place_unpack_v2(1u | (1024u << 8), uq, urb), "unpack_v2 rejects mismatched q8 row_bytes");
        check(!fast_kv_in_place_unpack_v2(2u | (544u << 8), uq, urb), "unpack_v2 rejects mismatched q4 row_bytes");
        check(!fast_kv_in_place_unpack_v2(3u | (288u << 8), uq, urb), "unpack_v2 rejects unknown quant");

        const PrefixKvInPlace bad_neg = fast_make_kv_in_place_arg(-1, layers);
        const PrefixKvInPlace bad_hi = fast_make_kv_in_place_arg(3, layers);
        check(bad_neg.struct_size == 0u && bad_neg.version == 0u && bad_neg.layers == nullptr,
              "invalid negative mode returns zeroed struct");
        check(bad_hi.struct_size == 0u && bad_hi.version == 0u && bad_hi.layers == nullptr,
              "invalid high mode returns zeroed struct");
    }

    // Fake loader caps negotiation
    std::string err;
    FastPrefillApi a;
    check(std::string(kFastSymKvInPlaceCaps) == "p2_prefix_kv_in_place_caps", "caps symbol name");
    check(kFastKvCapFp16 == 1u && kFastKvCapQ8 == 2u && kFastKvCapQ4 == 4u && kFastKvCapKnownMask == 7u,
          "caps bitmask constants");

    // (a) No caps export: open succeeds, fp16 allowed, Q8/Q4 denied
    {
        FakeDll d = kvip_v3_dll();
        check(fast_dll_open(d.loader(), "x.dll", kSha, 2, a, err), "no caps export opens cleanly: " + err);
        check(a.has_kv_in_place() && !a.has_kv_in_place_caps_export && a.kv_in_place_caps == 0u &&
                  fast_dll_kv_in_place_caps(a) == 0u,
              "no caps export state");
        check(a.supports_kv_in_place_quant(kvq::kFp16) && !a.supports_kv_in_place_quant(kvq::kQ8) &&
                  !a.supports_kv_in_place_quant(kvq::kQ4) && !a.supports_kv_in_place_quant(3) &&
                  !a.supports_kv_in_place_quant(-1),
              "no caps export: fp16 allowed, q8/q4 denied");
    }
    // (b) caps == 0x7: fp16, q8, q4 all allowed
    {
        FakeDll d = kvip_v3_dll();
        d.exports[kFastSymKvInPlaceCaps] = sym(&f_kv_caps_0x7);
        check(fast_dll_open(d.loader(), "x.dll", kSha, 2, a, err), "caps=0x7 opens: " + err);
        check(a.has_kv_in_place_caps_export && a.kv_in_place_caps == 0x7u && fast_dll_kv_in_place_caps(a) == 0x7u,
              "caps=0x7 recorded");
        check(a.supports_kv_in_place_quant(kvq::kFp16) && a.supports_kv_in_place_quant(kvq::kQ8) &&
                  a.supports_kv_in_place_quant(kvq::kQ4) && !a.supports_kv_in_place_quant(3),
              "caps=0x7 supports fp16/q8/q4 only");
    }
    // (c) caps == 0x3: fp16 + q8 allowed, q4 denied
    {
        FakeDll d = kvip_v3_dll();
        d.exports[kFastSymKvInPlaceCaps] = sym(&f_kv_caps_0x3);
        check(fast_dll_open(d.loader(), "x.dll", kSha, 2, a, err), "caps=0x3 opens: " + err);
        check(a.supports_kv_in_place_quant(kvq::kFp16) && a.supports_kv_in_place_quant(kvq::kQ8) &&
                  !a.supports_kv_in_place_quant(kvq::kQ4),
              "caps=0x3 denies q4");
    }
    // (d) caps == 0x6 (bit 0 absent): fp16 MUST stay allowed (caps never gates fp16)
    {
        FakeDll d = kvip_v3_dll();
        d.exports[kFastSymKvInPlaceCaps] = sym(&f_kv_caps_0x6);
        check(fast_dll_open(d.loader(), "x.dll", kSha, 2, a, err), "caps=0x6 opens: " + err);
        check(a.supports_kv_in_place_quant(kvq::kFp16) && a.supports_kv_in_place_quant(kvq::kQ8) &&
                  a.supports_kv_in_place_quant(kvq::kQ4),
              "caps=0x6 (bit 0 missing) keeps fp16 allowed and enables q8/q4");
    }
    // (e) caps == 0x0: fp16 still allowed, q8/q4 denied
    {
        FakeDll d = kvip_v3_dll();
        d.exports[kFastSymKvInPlaceCaps] = sym(&f_kv_caps_0x0);
        check(fast_dll_open(d.loader(), "x.dll", kSha, 2, a, err), "caps=0x0 opens: " + err);
        check(a.supports_kv_in_place_quant(kvq::kFp16) && !a.supports_kv_in_place_quant(kvq::kQ8) &&
                  !a.supports_kv_in_place_quant(kvq::kQ4),
              "caps=0x0 keeps fp16 allowed, denies q8/q4");
    }
    // (f) caps == 0xFFFFFFFF: fp16/q8/q4 allowed, unknown bits (>= 3) ignored
    {
        FakeDll d = kvip_v3_dll();
        d.exports[kFastSymKvInPlaceCaps] = sym(&f_kv_caps_all);
        check(fast_dll_open(d.loader(), "x.dll", kSha, 2, a, err), "caps=0xFFFFFFFF opens: " + err);
        check(a.supports_kv_in_place_quant(kvq::kFp16) && a.supports_kv_in_place_quant(kvq::kQ8) &&
                  a.supports_kv_in_place_quant(kvq::kQ4) && !a.supports_kv_in_place_quant(3) &&
                  !a.supports_kv_in_place_quant(4) && !a.supports_kv_in_place_quant(31),
              "caps=0xFFFFFFFF allows fp16/q8/q4 and ignores unknown bits");
    }
    // (g) caps == 0x8 (only unknown bit 3): fp16 still allowed, q8/q4/3 denied
    {
        FakeDll d = kvip_v3_dll();
        d.exports[kFastSymKvInPlaceCaps] = sym(&f_kv_caps_0x8);
        check(fast_dll_open(d.loader(), "x.dll", kSha, 2, a, err), "caps=0x8 opens: " + err);
        check(a.supports_kv_in_place_quant(kvq::kFp16) && !a.supports_kv_in_place_quant(kvq::kQ8) &&
                  !a.supports_kv_in_place_quant(kvq::kQ4) && !a.supports_kv_in_place_quant(3),
              "caps=0x8 ignores unknown bit 3");
    }
    // (h) has_kv_in_place() == false with caps == 0x7: ALL modes denied
    {
        FakeDll d = v2_dll();
        d.exports[kFastSymHasKvInPlace] = sym(&f_has_kv_in_place_0);
        d.exports[kFastSymRunV3] = sym(&f_run_v3);
        d.exports[kFastSymRunImgV2] = sym(&f_run_img_v2);
        d.exports[kFastSymKvInPlaceCaps] = sym(&f_kv_caps_0x7);
        check(fast_dll_open(d.loader(), "x.dll", kSha, 2, a, err), "has_kv_in_place==0 with caps=0x7 opens: " + err);
        check(!a.has_kv_in_place() && a.kv_in_place_caps == 0u && fast_dll_kv_in_place_caps(a) == 0u &&
                  !a.supports_kv_in_place_quant(kvq::kFp16) && !a.supports_kv_in_place_quant(kvq::kQ8) &&
                  !a.supports_kv_in_place_quant(kvq::kQ4),
              "has_kv_in_place==0 denies all modes even when caps export returns 0x7");

        // Direct struct guard check even if kv_in_place_caps were populated manually
        a.kv_in_place_caps = 0x7u;
        check(!a.supports_kv_in_place_quant(kvq::kFp16) && !a.supports_kv_in_place_quant(kvq::kQ8) &&
                  !a.supports_kv_in_place_quant(kvq::kQ4),
              "supports_kv_in_place_quant always requires has_kv_in_place()");
    }
    // (i) Import quant guard helper
    {
        check(!fast_kv_in_place_import_quant_matches(-1, kvq::kFp16) &&
                  !fast_kv_in_place_import_quant_matches(-1, kvq::kQ8) &&
                  !fast_kv_in_place_import_quant_matches(-1, kvq::kQ4),
              "disarmed import guard rejects all kv_in_place images");
        check(fast_kv_in_place_import_quant_matches(kvq::kFp16, kvq::kFp16) &&
                  !fast_kv_in_place_import_quant_matches(kvq::kFp16, kvq::kQ8) &&
                  !fast_kv_in_place_import_quant_matches(kvq::kFp16, kvq::kQ4),
              "armed fp16 accepts only fp16");
        check(fast_kv_in_place_import_quant_matches(kvq::kQ8, kvq::kQ8) &&
                  !fast_kv_in_place_import_quant_matches(kvq::kQ8, kvq::kFp16) &&
                  !fast_kv_in_place_import_quant_matches(kvq::kQ8, kvq::kQ4),
              "armed q8 accepts only q8");
        check(fast_kv_in_place_import_quant_matches(kvq::kQ4, kvq::kQ4) &&
                  !fast_kv_in_place_import_quant_matches(kvq::kQ4, kvq::kFp16) &&
                  !fast_kv_in_place_import_quant_matches(kvq::kQ4, kvq::kQ8),
              "armed q4 accepts only q4");
        check(!fast_kv_in_place_import_quant_matches(3, 3), "invalid quant mode rejected by import guard");
    }
    // (j) Kill switch parser (SEIDAN_FASTPF_KV_IN_PLACE_QUANT / STRATA_GLM_FASTPF_KV_IN_PLACE_QUANT)
    {
        using fastpf::KvInPlaceQuantPolicy;
        check(fastpf::parse_kv_in_place_quant_env(nullptr) == KvInPlaceQuantPolicy::Fp16Only, "unset -> Fp16Only");
        check(fastpf::parse_kv_in_place_quant_env("") == KvInPlaceQuantPolicy::Fp16Only, "empty -> Fp16Only");
        check(fastpf::parse_kv_in_place_quant_env("fp16") == KvInPlaceQuantPolicy::Fp16Only, "'fp16' -> Fp16Only");
        check(fastpf::parse_kv_in_place_quant_env("q8") == KvInPlaceQuantPolicy::Fp16AndQ8, "'q8' -> Fp16AndQ8");
        check(fastpf::parse_kv_in_place_quant_env("all") == KvInPlaceQuantPolicy::All, "'all' -> All");
        for (const char* bad : {"Q8", "q4", "invalid", "FP16", "ALL"}) {
            const KvInPlaceQuantPolicy pol = fastpf::parse_kv_in_place_quant_env(bad);
            check(pol == KvInPlaceQuantPolicy::Invalid, std::string("invalid kill switch rejected: ") + bad);
            check(fastpf::kv_in_place_quant_policy_allows(pol, kvq::kFp16) &&
                      !fastpf::kv_in_place_quant_policy_allows(pol, kvq::kQ8) &&
                      !fastpf::kv_in_place_quant_policy_allows(pol, kvq::kQ4),
                  std::string("invalid kill switch fails closed to fp16 only: ") + bad);
        }
        check(fastpf::kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::Fp16Only, kvq::kFp16) &&
                  !fastpf::kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::Fp16Only, kvq::kQ8) &&
                  !fastpf::kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::Fp16Only, kvq::kQ4),
              "Fp16Only allows fp16 only");
        check(fastpf::kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::Fp16AndQ8, kvq::kFp16) &&
                  fastpf::kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::Fp16AndQ8, kvq::kQ8) &&
                  !fastpf::kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::Fp16AndQ8, kvq::kQ4),
              "Fp16AndQ8 allows fp16 + q8");
        check(fastpf::kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::All, kvq::kFp16) &&
                  fastpf::kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::All, kvq::kQ8) &&
                  fastpf::kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::All, kvq::kQ4) &&
                  !fastpf::kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::All, 3),
              "All allows fp16 + q8 + q4 only");
    }
    std::printf("kv_in_place_quant_abi_and_caps: v1/v2 24B builder, caps negotiation, import guard, kill switch OK\n");
}

}  // namespace

int main() {
    try {
        table();
        img_v1();                  // GLMNEXT-85 Option B1
        chunk_iq();                // Phase 2A/2B
        kv_in_place();             // R7.4 Phase 2C
        kv_in_place_quant_abi_and_caps();
        codes();                   // GLMNEXT-83 WP2
        worker();
        emit_trampoline();
    } catch (const std::exception& e) {
        std::printf("FAIL after %ld checks: %s\n", g_checks, e.what());
        return 1;
    }
    std::printf("fast_dll_table_test: %ld checks OK\n", g_checks);
    return 0;
}
