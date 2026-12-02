// GLMNEXT-26 gamma0 C3: Sequence + FastPromptDriver with a fake engine and a fake fast prefill (no CUDA, no model, no
// DLL).  Checks: hooks empty = the OFF trace (PP / T lines, engine calls) is the golden one; every fallback keeps the OFF
// tokens; cancel ends "cancel"; broken throws; a long text prompt from 0 takes the fast path and decodes the same tokens;
// short prompts, images and continued prompts never reach the hook; R2 restart; the progress ticker during the call.
// GLMNEXT-83 WP3 (sec.5.2 WP3 #2 / #4 / #5 / #6): the calib 0 golden lines, calib 1's trailing keys / decision / stderr
// line, the breaker, N5 (--fast-prefill-restart 2: refused / refused_cut / failed / fast, after W206's patch 8b), detail,
// and the request line's buffer.
#include "serve_protocol.hpp"
#include "serve_fast_prefill.hpp"

#include <chrono>
#include <cstdio>
#include <iostream>
#include <mutex>
#include <new>
#include <sstream>
#include <thread>

using namespace strata::glm;
using namespace strata::glm::serve;

static int g_checks = 0, g_fail = 0;
static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_fail; std::printf("FAIL %s\n", what.c_str()); }
}

struct Stats { int expert_hits = 0, expert_v100 = 0, expert_loads = 0, expert_cpu = 0; double ms = 0; };

struct FakeEngine {
    std::vector<int32_t> fed;
    std::vector<int> batches;
    int resets = 0, plans = 0, fast_calls = 0;
    // the fake fast prefill
    bool on = true;
    bool plan_ok = true;
    int plan_passes = 1;
    double plan_est = 1.0;
    std::string plan_tier;
    int plan_iq_chunk = 0;
    bool plan_kv_in_place = false;
    std::string fast_route = "fast";                 // fast / refused / failed / cancelled / broken
    std::string refused_reason = "free_below_reserve";   // W206 / GLMNEXT-83 N5 (cut_*: after the lend)
    std::string fast_detail;                          // GLMNEXT-83: FastPrefillInfo::detail
    std::function<void(FastPrefillInfo&)> tweak;      // GLMNEXT-83: extra info fields (the buffer test)
    int fast_sleep_ms = 0;
    bool quarantined = false;                         // Engine::fast_quarantined (a call without a drain proof)
    bool quarantine_in_call = false;                  // the fake call sets it (as a no-proof return does)
    bool throw_in_call = false;                       // the fake call throws std::bad_alloc (after quarantine_in_call)
    bool fast_quarantined() const noexcept { return quarantined; }
    int64_t position() const { return int64_t(fed.size()); }
    void reset() { fed.clear(); ++resets; }
    static void head(const int32_t* ids, int n, std::vector<float>& logits) {
        logits.assign(16, -10);
        logits[size_t((ids[n - 1] + 1) % 16)] = 10;
    }
    bool forward(const int32_t* ids, int n, std::vector<float>& logits, Stats* st, std::string&) {
        fed.insert(fed.end(), ids, ids + n);
        batches.push_back(n);
        head(ids, n, logits);
        st->expert_hits = 2 * n; st->expert_v100 = st->expert_loads = st->expert_cpu = n;
        return true;
    }
    bool fast_prefill_on() const { return on; }
    FastPrefillPlan fast_prefill_plan(int n) {
        ++plans;
        FastPrefillPlan p;
        p.ok = plan_ok; p.lend_cap = 1000; p.need = 10 * uint64_t(n);
        if (plan_ok) p.passes.assign(size_t(plan_passes), n / plan_passes);
        p.est_s = plan_est;
        p.tier = plan_tier;
        p.iq_chunk = plan_iq_chunk;
        p.kv_in_place = plan_kv_in_place;
        if (!plan_ok) p.reason = "need_exceeds_lend_cap";
        return p;
    }
    bool fast_prefill(const int32_t* ids, int n, std::vector<float>& logits, Stats* st, std::string& err,
                      const std::atomic<bool>* stop, FastPrefillInfo* info) {
        ++fast_calls;
        if (fast_sleep_ms) std::this_thread::sleep_for(std::chrono::milliseconds(fast_sleep_ms));
        if (quarantine_in_call) quarantined = true;
        if (throw_in_call) throw std::bad_alloc();
        FastPrefillInfo i;
        i.route = fast_route;
        i.passes = plan_passes;
        i.tier = plan_tier;
        i.iq_chunk = plan_iq_chunk;
        i.kv_in_place = plan_kv_in_place;
        if (stop && stop->load()) i.route = "cancelled";
        if (i.route == "refused") i.reason = refused_reason;
        i.detail = fast_detail;
        if (tweak) tweak(i);
        if (st) *st = Stats{};
        if (info) *info = i;
        if (i.route == "fast") {
            fed.assign(ids, ids + n);
            head(ids, n, logits);
            return true;
        }
        if (i.route == "failed") fed.assign(ids, ids + n / 2);   // a half-written state the fallback must discard
        err = "fake " + i.route;
        return false;
    }
};

struct Trace {
    std::mutex mu;
    std::ostringstream s;
    void line(const std::string& l) { std::lock_guard<std::mutex> lock(mu); s << l << "\n"; }
    std::string str() { std::lock_guard<std::mutex> lock(mu); return s.str(); }
};

using Seq = Sequence<FakeEngine, Stats>;
using Driver = FastPromptDriver<FakeEngine, Stats>;

static Request text_request(int n, int gen) {
    std::string line = "GEN " + std::to_string(gen) + " ";
    for (int i = 0; i < n; ++i) line += (i ? "," : "") + std::to_string(i % 16);
    return parse(line, 16);
}

struct RunOut { std::string trace, info, finish; std::vector<int32_t> tokens; size_t reused = 0; };

static RunOut run_one(Seq& q, FakeEngine&, const Request& req, Trace& info, const std::atomic<bool>& stop) {
    Trace t;
    RunOut o;
    auto r = q.run(req, stop, [&](size_t a, size_t b) { t.line("PP " + std::to_string(a) + " " + std::to_string(b)); },
                   [&](int32_t tok) { t.line("T " + std::to_string(tok)); o.tokens.push_back(tok); });
    o.trace = t.str();
    o.info = info.str();
    o.finish = r.finish;
    o.reused = r.reused;
    return o;
}

static void install(Seq& q, Driver& d) {
    q.fast_prompt_decide = [&](const Request& req, size_t begin) { return d.decide(req.ids, begin, !req.vision_path.empty()); };
    q.fast_prompt = [&](const Request& req, std::vector<float>& lg, Stats& st, std::string& e, const std::atomic<bool>& stop,
                        const std::function<void(size_t, size_t)>& progress) { return d.run(req.ids, lg, st, e, stop, progress); };
}

int main() {
    const std::atomic<bool> go{false};
    FastRouteConfig cfg;
    cfg.min_tokens = 32; cfg.max_tokens = 131072; cfg.max_passes = 8; cfg.base_tps = 0;   // no speed comparison here
    const Request req40 = text_request(40, 3);                // ids 0..15,0..15,0..7 -> tokens 8, 9, 10

    // 1. OFF golden: hooks empty.  The literal is what R3's Sequence prints for this fake (batch 16, short_max 16).
    std::string off_trace;
    std::vector<int32_t> off_tokens;
    {
        FakeEngine e;
        Seq q(e, 4096, 16, {});
        Trace info;
        const RunOut o = run_one(q, e, req40, info, go);
        off_trace = o.trace; off_tokens = o.tokens;
        check(o.trace == "PP 16 40\nPP 32 40\nPP 40 40\nT 8\nT 9\nT 10\n", "OFF golden trace: " + o.trace);
        check(e.batches == std::vector<int>({16, 16, 8, 1, 1}), "OFF engine calls: 16 16 8 then 1 1");
        check(e.plans == 0 && e.fast_calls == 0 && info.str().empty(), "OFF: no plan, no fast call, no INFO");
        check(e.resets == 1, "OFF: one reset");
    }
    // 1b. hooks installed but the engine reports OFF: same trace as OFF (route reason off), no fast call
    {
        FakeEngine e; e.on = false;
        Seq q(e, 4096, 16, {});
        Trace info;
        Driver d(e, cfg, [&](const std::string& s) { info.line(s); });
        install(q, d);
        const RunOut o = run_one(q, e, req40, info, go);
        check(o.trace == off_trace, "engine OFF: OFF trace");
        check(e.fast_calls == 0 && e.plans == 0, "engine OFF: no plan, no fast call");
        check(o.info.find("reason=off") != std::string::npos, "engine OFF: INFO reason=off");
    }
    // 2. fast taken: same tokens, no prompt forward, INFO lines, final PP n n
    {
        FakeEngine e;
        Seq q(e, 4096, 16, {});
        Trace info;
        Driver d(e, cfg, [&](const std::string& s) { info.line(s); });
        install(q, d);
        const RunOut o = run_one(q, e, req40, info, go);
        check(o.tokens == off_tokens, "fast: OFF tokens");
        check(e.fast_calls == 1 && e.batches == std::vector<int>({1, 1}), "fast: one fast call, decode only");
        check(o.trace == "PP 40 40\nT 8\nT 9\nT 10\n", "fast: trace " + o.trace);
        check(o.info.find("INFO fast_prefill_route use=1 restart=0 reason=fast n=40") != std::string::npos, "fast: route INFO");
        check(o.info.find("INFO fast_prefill_request route=fast fallback=0 n=40") != std::string::npos, "fast: request INFO");
        // the continuation reuses the fast state (prefix) and never calls the hook again for a short suffix
        Request more = text_request(40, 2);
        more.ids.push_back(8); more.ids.push_back(9); more.ids.push_back(10);
        const RunOut o2 = run_one(q, e, more, info, go);
        check(o2.reused == 42 && e.fast_calls == 1, "fast: continuation reuses the fed prefix (40 + 2 decoded)");
    }
    // 3. every fallback route keeps the OFF tokens and resets once more before the current path
    for (const char* route : {"refused", "failed"}) {
        FakeEngine e; e.fast_route = route;
        Seq q(e, 4096, 16, {});
        Trace info;
        Driver d(e, cfg, [&](const std::string& s) { info.line(s); });
        install(q, d);
        const RunOut o = run_one(q, e, req40, info, go);
        check(o.tokens == off_tokens, std::string(route) + ": OFF tokens");
        check(o.trace == off_trace, std::string(route) + ": OFF trace");
        check(e.resets == 2, std::string(route) + ": the failed-prefill reset before the current path");
        check(e.batches == std::vector<int>({16, 16, 8, 1, 1}), std::string(route) + ": the current path's calls");
        check(o.info.find(std::string("route=") + route + " fallback=1") != std::string::npos, std::string(route) + ": INFO fallback=1");
    }
    // 4. plan refused / too many passes / below min: the current path, no fast call
    {
        FakeEngine e; e.plan_ok = false;
        Seq q(e, 4096, 16, {});
        Trace info;
        Driver d(e, cfg, [&](const std::string& s) { info.line(s); });
        install(q, d);
        const RunOut o = run_one(q, e, req40, info, go);
        check(o.trace == off_trace && e.fast_calls == 0, "plan refused: OFF trace, no call");
        check(o.info.find("reason=plan_refused") != std::string::npos && o.info.find("plan_reason=need_exceeds_lend_cap") != std::string::npos,
              "plan refused: INFO reasons");
    }
    {
        FakeEngine e; e.plan_passes = 9;
        Seq q(e, 4096, 16, {});
        Trace info;
        Driver d(e, cfg, [&](const std::string& s) { info.line(s); });
        install(q, d);
        const RunOut o = run_one(q, e, req40, info, go);
        check(o.trace == off_trace && e.fast_calls == 0 && o.info.find("reason=too_many_passes") != std::string::npos, "9 passes: current path");
    }
    {
        FakeEngine e;
        Seq q(e, 4096, 16, {});
        Trace info;
        FastRouteConfig c2 = cfg; c2.base_tps = 1000; e.plan_est = 1.0;   // current: 40 tokens at 1000 tok/s = 0.04 s
        Driver d(e, c2, [&](const std::string& s) { info.line(s); });
        install(q, d);
        const RunOut o = run_one(q, e, req40, info, go);
        check(o.trace == off_trace && e.fast_calls == 0 && o.info.find("reason=slower_than_current") != std::string::npos, "slower: current path");
    }
    // 5. cancel: the hook's cancelled ends the request "cancel" with no tokens; the next request starts clean
    {
        FakeEngine e; e.fast_route = "cancelled";
        Seq q(e, 4096, 16, {});
        Trace info;
        Driver d(e, cfg, [&](const std::string& s) { info.line(s); });
        install(q, d);
        const RunOut o = run_one(q, e, req40, info, go);
        check(o.finish == "cancel" && o.tokens.empty(), "cancelled: finish cancel, no tokens");
        check(e.batches.empty() && e.position() == 0, "cancelled: nothing forwarded, sequence reset");
        check(d.cancels() == 1, "W229: the driver counts the cancelled fast prefill");
        e.fast_route = "fast";
        const RunOut o2 = run_one(q, e, req40, info, go);
        check(o2.tokens == off_tokens && o2.reused == 0, "after cancel: a clean request");
        check(d.cancels() == 1 && d.min_free_call() == 0, "W229: a fast request does not count; no free VRAM reported");
    }
    // 6. broken: the request throws (serve prints ERR), as a failed prefill
    {
        FakeEngine e; e.fast_route = "broken";
        Seq q(e, 4096, 16, {});
        Trace info;
        Driver d(e, cfg, [&](const std::string& s) { info.line(s); });
        install(q, d);
        bool threw = false;
        try { (void) run_one(q, e, req40, info, go); } catch (const std::exception& x) { threw = std::string(x.what()) == "fake broken"; }
        check(threw, "broken: throws the engine's error");
    }
    // 6b. broken with the serve's hook (set_on_broken, the quarantine exit): called once with the same text, before the
    // throw (the request is still alive), and the throw follows as without it
    {
        FakeEngine e; e.fast_route = "broken";
        Seq q(e, 4096, 16, {});
        Trace info;
        Driver d(e, cfg, [&](const std::string& s) { info.line(s); });
        install(q, d);
        int hooked = 0;
        std::string seen;
        d.set_on_broken([&](const std::string& m) { ++hooked; seen = m; });
        bool threw = false;
        try { (void) run_one(q, e, req40, info, go); } catch (const std::exception& x) { threw = std::string(x.what()) == "fake broken"; }
        check(threw && hooked == 1 && seen == "fake broken", "broken + hook: the hook sees the error first, then the throw");
    }
    // 6c. quarantine with an exception in flight (the serve's set_on_quarantine): a std::bad_alloc from the fast call,
    // from the INFO print after it, or a quarantine the route does not say - each reaches the fixed-text exit hook
    // before anything else; not quarantined, the hook is never called and the exception goes on as before
    {
        static int exits = 0;
        struct Hook { static void exit_now() noexcept { ++exits; } };
        auto one = [&](bool in_call, bool throw_call, bool throw_print, const char* route, int& broken_hooks,
                       std::string& what) {
            exits = 0;
            broken_hooks = 0;
            what.clear();
            FakeEngine e;
            e.fast_route = route;
            e.quarantine_in_call = in_call;
            e.throw_in_call = throw_call;
            Seq q(e, 4096, 16, {});
            bool print_throws = false;
            Driver d(e, cfg, [&](const std::string& s) {
                if (print_throws && s.rfind("INFO fast_prefill_request", 0) == 0) throw std::bad_alloc();
            });
            install(q, d);
            d.set_on_broken([&](const std::string&) { ++broken_hooks; });
            d.set_on_quarantine(&Hook::exit_now);
            print_throws = throw_print;
            Trace info;
            try { (void) run_one(q, e, req40, info, go); }
            catch (const std::bad_alloc&) { what = "bad_alloc"; }
            catch (const std::exception& x) { what = x.what(); }
        };
        int broken = 0;
        std::string what;
        one(true, true, false, "fast", broken, what);
        check(exits >= 1 && what == "bad_alloc" && broken == 0,
              "quarantined + bad_alloc from the call: the fixed-text exit hook first (" + what + ")");
        one(true, false, true, "broken", broken, what);
        check(exits >= 1 && what == "bad_alloc" && broken == 0,
              "quarantined + bad_alloc from the INFO print (before the ERR text): the exit hook (" + what + ")");
        one(true, false, false, "failed", broken, what);
        check(broken == 1 && what == "fake failed",
              "quarantined though the route says failed: reported as broken (on_broken, then the throw): " + what);
        one(false, true, false, "fast", broken, what);
        check(exits == 0 && what == "bad_alloc", "not quarantined + bad_alloc from the call: no exit hook, the throw goes on");
        one(false, false, true, "fast", broken, what);
        check(exits == 0 && what == "bad_alloc", "not quarantined + bad_alloc from the print: no exit hook");
        one(false, false, false, "fast", broken, what);
        check(exits == 0 && broken == 0 && what.empty(), "not quarantined, nothing thrown: the fast route as before");
    }
    // 7. short prompt, image, continued prompt: the hook is never asked
    {
        FakeEngine e;
        Seq q(e, 4096, 16, {});
        Trace info;
        int asked = 0;
        Driver d(e, cfg, [&](const std::string& s) { info.line(s); });
        q.fast_prompt_decide = [&](const Request& r, size_t b) { ++asked; return d.decide(r.ids, b, !r.vision_path.empty()); };
        q.fast_prompt = [&](const Request& r, std::vector<float>& lg, Stats& st, std::string& x, const std::atomic<bool>& s,
                            const std::function<void(size_t, size_t)>& p) { return d.run(r.ids, lg, st, x, s, p); };
        const RunOut a = run_one(q, e, text_request(12, 1), info, go);
        check(asked == 0, "short prompt (<= short_max): the hook is not asked");
        // continued: 40 tokens after a reused 12 (the emitted token is not fed) -> todo 28 > 16 asks, the route says
        // continued (restart off)
        Request c = text_request(12, 1); c.ids.push_back(a.tokens[0]);
        for (int i = 0; i < 27; ++i) c.ids.push_back(i % 16);
        const RunOut b = run_one(q, e, c, info, go);
        check(asked == 1 && e.fast_calls == 0 && b.info.find("reason=continued") != std::string::npos && b.reused == 12,
              "continued: asked once, current path");
    }
    // 8. R2 restart: a continued prompt is read again from 0 when the route says so
    {
        FakeEngine e;
        Seq q(e, 4096, 16, {});
        Trace info;
        FastRouteConfig c2 = cfg; c2.restart = true;
        Driver d(e, c2, [&](const std::string& s) { info.line(s); });
        install(q, d);
        const RunOut a = run_one(q, e, text_request(12, 1), info, go);   // short: current path, 13 fed after decode
        Request c = text_request(12, 1); c.ids.push_back(a.tokens[0]);
        for (int i = 0; i < 27; ++i) c.ids.push_back(i % 16);
        const int resets0 = e.resets;
        const RunOut b = run_one(q, e, c, info, go);
        check(e.fast_calls == 1 && b.reused == 0 && e.resets == resets0 + 1, "restart: reset, then the fast path from 0");
        check(b.info.find("reason=restart") != std::string::npos, "restart: INFO reason=restart");
    }
    // 9. the progress ticker: PP lines while the fake DLL runs (1.3 s), below n, then PP n n
    {
        FakeEngine e; e.fast_sleep_ms = 1300; e.plan_est = 2.0;
        Seq q(e, 4096, 16, {});
        Trace info;
        Driver d(e, cfg, [&](const std::string& s) { info.line(s); });
        install(q, d);
        const RunOut o = run_one(q, e, req40, info, go);
        check(o.tokens == off_tokens, "ticker: OFF tokens");
        check(o.trace.find("PP ") == 0 && o.trace.find("PP 40 40\n") != std::string::npos && o.trace.find("PP 40 40\n") > 0,
              "ticker: a PP line before PP 40 40: " + o.trace);
    }
    // 10. FastProgressTicker alone: no thread when n <= 1 or no callback; values stay below n
    {
        size_t last = 0, count = 0;
        bool below = true;
        {
            FastProgressTicker t([&](size_t a, size_t b) { ++count; below = below && a < b && a > last; last = a; }, 100, 0.25, 20);
            std::this_thread::sleep_for(std::chrono::milliseconds(400));
        }
        check(count >= 2 && below && last <= 99, "ticker: increasing, below n");
        FastProgressTicker none(std::function<void(size_t, size_t)>(), 100, 1.0, 10);
        FastProgressTicker one([&](size_t, size_t) { ++count; }, 1, 1.0, 10);
        none.stop(); one.stop();
        check(none.ticks() == 0 && one.ticks() == 0, "ticker: none for no callback / n 1");
    }
    // ---- GLMNEXT-83 WP3 ----
    // 11. calib 0 (the defaults): the two INFO lines are R6's strings (the literals below are R6's formats for this fake)
    auto ms_of = [](const std::string& s) {            // the request line's wall time, the one value not fixed
        const size_t a = s.find(" ms="), b = s.find(" dll_ms=");
        return a == std::string::npos || b == std::string::npos ? std::string("?") : s.substr(a + 4, b - a - 4);
    };
    auto ends_with = [](const std::string& s, const std::string& t) {
        return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0;
    };
    auto fresh = [&](int i) { Request r = req40; r.ids[0] = int32_t(1 + i % 15); return r; };   // no prefix reuse
    auto line_of = [](const std::string& all, const char* head) {
        const size_t a = all.find(head);
        return a == std::string::npos ? std::string() : all.substr(a, all.find('\n', a) - a);
    };
    {
        FakeEngine e;
        Seq q(e, 4096, 16, {});
        Trace info;
        Driver d(e, cfg, [&](const std::string& s) { info.line(s); });
        install(q, d);
        const RunOut o = run_one(q, e, req40, info, go);
        const std::string route = line_of(o.info, "INFO fast_prefill_route"), req = line_of(o.info, "INFO fast_prefill_request");
        check(route == "INFO fast_prefill_route use=1 restart=0 reason=fast n=40 begin=0 passes=1 est_s=1.0 current_est_s=0.0 "
                       "need_bytes=400 lend_cap=1000 plan_reason=-",
              "calib 0 golden route line: " + route);
        check(req == "INFO fast_prefill_request route=fast fallback=0 n=40 passes=1 est_s=1.0 ms=" + ms_of(req) +
                         " dll_ms=0.0 convert_ms=0.0 import_ms=0.0 warm_ms=0.0 lend_bytes=0 free_before_call=0 "
                         "free_after_call=0 free_before_open=0 free_after_open=0 reason=- warm_fix=0 warm_evicted=0 mtp_stale=0",
              "calib 0 golden request line: " + req);
        check(o.info.find("est_raw_s=") == std::string::npos && o.info.find("calib=") == std::string::npos &&
                  o.info.find("detail=") == std::string::npos && o.info.find("fast_prefill_calib") == std::string::npos,
              "calib 0: no new key, no calib line");
    }
    {
        FakeEngine e; e.fast_route = "refused";
        Seq q(e, 4096, 16, {});
        Trace info;
        FastRouteConfig c2 = cfg; c2.base_tps = 1000; e.plan_est = 0.03;     // 0.03 s < 40 / 1000 = 0.04 s
        Driver d(e, c2, [&](const std::string& s) { info.line(s); });
        install(q, d);
        const RunOut o = run_one(q, e, req40, info, go);
        const std::string route = line_of(o.info, "INFO fast_prefill_route"), req = line_of(o.info, "INFO fast_prefill_request");
        check(route == "INFO fast_prefill_route use=1 restart=0 reason=fast n=40 begin=0 passes=1 est_s=0.0 current_est_s=0.0 "
                       "need_bytes=400 lend_cap=1000 plan_reason=-",
              "calib 0 golden route line at base_tps 1000: " + route);
        check(req == "INFO fast_prefill_request route=refused fallback=1 n=40 passes=1 est_s=0.0 ms=" + ms_of(req) +
                         " dll_ms=0.0 convert_ms=0.0 import_ms=0.0 warm_ms=0.0 lend_bytes=0 free_before_call=0 "
                         "free_after_call=0 free_before_open=0 free_after_open=0 reason=free_below_reserve warm_fix=0 "
                         "warm_evicted=0 mtp_stale=0",
              "calib 0 golden refused request line: " + req);
        check(o.tokens == off_tokens && e.resets == 2, "calib 0 refused: the R6 reset and the OFF tokens");
    }
    // 12. calib 1: trailing keys, est_s = k * raw, the stderr line through diag, the margin in the decision
    {
        FakeEngine e; e.plan_est = 0.06; e.fast_sleep_ms = 60;
        Seq q(e, 4096, 16, {});
        Trace info, diag;
        FastRouteConfig c2 = cfg; c2.calib = true;                           // base_tps 0: no comparison
        Driver d(e, c2, [&](const std::string& s) { info.line(s); }, [&](const std::string& s) { diag.line(s); });
        install(q, d);
        const RunOut o = run_one(q, e, req40, info, go);
        const std::string route = line_of(o.info, "INFO fast_prefill_route"), req = line_of(o.info, "INFO fast_prefill_request");
        check(o.tokens == off_tokens, "calib 1: OFF tokens");
        check(ends_with(route, " est_s=0.1 current_est_s=0.0 need_bytes=400 lend_cap=1000 plan_reason=- est_raw_s=0.1 "
                               "k_fast=1.000 tps_cur=0.0 margin=0.10"),
              "calib 1 route tail: " + route);
        check(ends_with(req, " mtp_stale=0 est_raw_s=0.1 cold=1 calib=cold"), "calib 1 first request: " + req);
        check(diag.str().empty() && d.calib().k(1) == 1.0 && !d.calib().cold(), "cold call: no change, no calib line, warm now");
        (void) run_one(q, e, fresh(0), info, go);                            // the fast path from 0 again, warm
        const std::string all = info.str();
        const std::string req2 = all.substr(all.rfind("INFO fast_prefill_request"));
        const bool upd = req2.find(" cold=0 calib=upd") != std::string::npos;
        check(upd || req2.find(" cold=0 calib=outlier") != std::string::npos, "calib 1 second request: warm: " + req2);
        if (upd) {
            check(d.calib().k(1) != 1.0 && d.calib().updates(1) == 1, "calib 1: k1 updated once");
            check(diag.str().find("INFO fast_prefill_calib k1=") == 0 && diag.str().find("n1=1 ") != std::string::npos,
                  "calib 1: one INFO fast_prefill_calib line on diag: " + diag.str());
        }
        check(info.str().find("INFO fast_prefill_calib") == std::string::npos, "calib line not on stdout");
        // observe_current: calib 0 driver ignores, calib 1 updates tps (base_tps 1000 here)
        FastRouteConfig c3 = cfg; c3.calib = true; c3.base_tps = 1000;
        Trace d3;
        Driver dc(e, c3, [](const std::string&) {}, [&](const std::string& s) { d3.line(s); });
        check(dc.observe_current(8192, 8192.0, false, false, false) == FastCalibUpdate::Upd && dc.calib().tps_cur() == 1000.0 &&
                  dc.calib().tps_updates() == 1 && d3.str().find("tps_n=1") != std::string::npos,
              "calib 1 observe_current: updated, line printed");
        check(dc.observe_current(8192, 8192.0, false, true, false) == FastCalibUpdate::Skip, "observe_current tried fast: skip");
        Driver d0(e, cfg, [](const std::string&) {}, [&](const std::string& s) { d3.line("X " + s); });
        check(d0.observe_current(8192, 4096.0, false, false, false) == FastCalibUpdate::Skip && d3.str().find("X ") == std::string::npos,
              "calib 0 observe_current: nothing");
    }
    {
        // the decision: plan 0.03 s vs 40 / 1000 = 0.04 s current.  calib 0: fast.  calib 1 margin 0.5: 0.045 > 0.04
        FakeEngine e; e.plan_est = 0.03;
        Seq q(e, 4096, 16, {});
        Trace info;
        FastRouteConfig c2 = cfg; c2.base_tps = 1000; c2.calib = true; c2.calib_margin = 0.5;
        Driver d(e, c2, [&](const std::string& s) { info.line(s); }, [](const std::string&) {});
        install(q, d);
        const RunOut o = run_one(q, e, req40, info, go);
        check(e.fast_calls == 0 && o.info.find("reason=slower_than_current") != std::string::npos &&
                  o.info.find(" k_fast=1.000 tps_cur=1000.0 margin=0.50") != std::string::npos && o.tokens == off_tokens,
              "calib 1 margin 0.5: the current path: " + o.info);
    }
    {
        // est_scale with calib 0: a fixed scale on est_s, no new key
        FakeEngine e; e.plan_est = 2.0;
        Seq q(e, 4096, 16, {});
        Trace info;
        FastRouteConfig c2 = cfg; c2.est_scale = 1.5;
        Driver d(e, c2, [&](const std::string& s) { info.line(s); });
        install(q, d);
        const RunOut o = run_one(q, e, req40, info, go);
        check(o.info.find(" est_s=3.0 current_est_s=0.0") != std::string::npos && o.info.find("est_raw_s") == std::string::npos &&
                  o.info.find("route=fast fallback=0 n=40 passes=1 est_s=3.0 ") != std::string::npos,
              "est_scale 1.5, calib 0: est_s 3.0 in both lines: " + o.info);
    }
    // 13. the breaker (fail_limit): N failed in a row open it; fast resets; cancelled / refused do not count; 0 = off
    {
        FakeEngine e; e.fast_route = "failed";
        Seq q(e, 4096, 16, {});
        Trace info;
        FastRouteConfig c2 = cfg; c2.fail_limit = 2;
        Driver d(e, c2, [&](const std::string& s) { info.line(s); });
        install(q, d);
        (void) run_one(q, e, fresh(0), info, go);
        check(!d.breaker_open() && d.consecutive_failures() == 1, "breaker: 1 failed, closed");
        (void) run_one(q, e, fresh(1), info, go);
        check(d.breaker_open() && e.fast_calls == 2, "breaker: 2 failed, open");
        const RunOut o = run_one(q, e, fresh(2), info, go);
        check(e.fast_calls == 2 && o.tokens == off_tokens && o.trace == off_trace, "breaker open: no fast call, the OFF trace");
        check(o.info.find("INFO fast_prefill_route use=0 restart=0 reason=breaker_open n=40") != std::string::npos,
              "breaker open: INFO reason=breaker_open");
    }
    {
        FakeEngine e;
        Seq q(e, 4096, 16, {});
        Trace info;
        FastRouteConfig c2 = cfg; c2.fail_limit = 2;
        Driver d(e, c2, [&](const std::string& s) { info.line(s); });
        install(q, d);
        e.fast_route = "failed"; (void) run_one(q, e, fresh(0), info, go);
        e.fast_route = "fast"; (void) run_one(q, e, fresh(1), info, go);
        check(d.consecutive_failures() == 0 && e.fast_calls == 2, "breaker: a fast call resets the count");
        e.fast_route = "failed"; (void) run_one(q, e, fresh(2), info, go);
        e.fast_route = "refused"; (void) run_one(q, e, fresh(3), info, go);
        e.fast_route = "cancelled"; (void) run_one(q, e, fresh(4), info, go);
        check(d.consecutive_failures() == 1 && !d.breaker_open() && e.fast_calls == 5,
              "breaker: refused / cancelled neither count nor reset");
        e.fast_route = "failed"; (void) run_one(q, e, fresh(5), info, go);
        check(d.breaker_open() && e.fast_calls == 6, "breaker: failed, refused, cancelled, failed -> open");
    }
    {
        FakeEngine e; e.fast_route = "failed";
        Seq q(e, 4096, 16, {});
        Trace info;
        Driver d(e, cfg, [&](const std::string& s) { info.line(s); });      // fail_limit 0
        install(q, d);
        for (int i = 0; i < 5; ++i) (void) run_one(q, e, fresh(i), info, go);
        check(e.fast_calls == 5 && !d.breaker_open() && info.str().find("breaker_open") == std::string::npos,
              "fail_limit 0: never opens");
    }
    // 14. N5 (--fast-prefill-restart 2 = restart_keep): W206 patch 8b's 3 cases + the successful restart
    for (const char* route : {"refused", "refused_cut", "failed", "fast"}) {
        FakeEngine e;
        const std::string rt = route;
        e.fast_route = rt == "failed" ? "failed" : rt == "fast" ? "fast" : "refused";
        if (rt == "refused_cut") e.refused_reason = "cut_busy";
        Seq q(e, 4096, 16, {});
        Trace info;
        FastRouteConfig c2 = cfg; c2.restart = true; c2.restart_keep = true;
        Driver d(e, c2, [&](const std::string& s) { info.line(s); });
        int how = -1;
        q.fast_prompt_decide = [&](const Request& req, size_t begin) { return how = d.decide(req.ids, begin, !req.vision_path.empty()); };
        q.fast_prompt = [&](const Request& req, std::vector<float>& lg, Stats& st, std::string& x, const std::atomic<bool>& stop,
                            const std::function<void(size_t, size_t)>& progress) { return d.run(req.ids, lg, st, x, stop, progress); };
        const RunOut a = run_one(q, e, text_request(12, 1), info, go);
        Request c = text_request(12, 1); c.ids.push_back(a.tokens[0]);
        for (int i = 0; i < 27; ++i) c.ids.push_back(i % 16);
        FakeEngine off; Seq qo(off, 4096, 16, {});          // the same two requests without the fast path
        Trace none;
        (void) run_one(qo, off, text_request(12, 1), none, go);
        const RunOut want = run_one(qo, off, c, none, go);
        const int resets0 = e.resets;
        const size_t nb0 = e.batches.size();
        const RunOut b = run_one(q, e, c, info, go);
        const std::vector<int> nb(e.batches.begin() + long(nb0), e.batches.end());
        check(how == 3, rt + " keep restart: decide 3");
        check(e.fast_calls == 1, rt + " keep restart: one fast call");
        check(b.tokens == want.tokens, rt + " keep restart: the OFF tokens");
        check(b.info.find("reason=restart") != std::string::npos, rt + " keep restart: INFO reason=restart");
        if (rt == "refused") {
            // W206's patch said 13 / {16, 11} on its older base; here the emitted token is not fed (case 7): 12 reused,
            // the 28-token suffix in 16 + 12
            check(b.reused == 12 && e.resets == resets0, "refused keep restart: the reused prefix kept (12), no reset");
            check(nb == std::vector<int>({16, 12}) && e.fed.size() == c.ids.size(),
                  "refused keep restart: only the 28-token suffix read on the current path");
            check(b.info.find("route=refused fallback=1") != std::string::npos, "refused keep restart: INFO fallback=1");
        } else if (rt == "fast") {
            check(b.reused == 0 && e.resets == resets0 && nb.empty(),
                  "fast keep restart: no reset before the call, the import from 0, decode only");
            check(b.info.find("route=fast fallback=0") != std::string::npos, "fast keep restart: INFO fallback=0");
        } else {
            check(b.reused == 0 && e.resets == resets0 + 1 && nb == std::vector<int>({16, 16, 8}),
                  rt + " keep restart: reset, then the current path from 0");
            check(b.info.find("fallback=1") != std::string::npos, rt + " keep restart: INFO fallback=1");
        }
    }
    {
        // restart 1 (R6) with a refusal: unchanged - reset before the call, the current path from 0
        FakeEngine e; e.fast_route = "refused";
        Seq q(e, 4096, 16, {});
        Trace info;
        FastRouteConfig c2 = cfg; c2.restart = true;
        Driver d(e, c2, [&](const std::string& s) { info.line(s); });
        int how = -1;
        q.fast_prompt_decide = [&](const Request& req, size_t begin) { return how = d.decide(req.ids, begin, !req.vision_path.empty()); };
        q.fast_prompt = [&](const Request& req, std::vector<float>& lg, Stats& st, std::string& x, const std::atomic<bool>& stop,
                            const std::function<void(size_t, size_t)>& progress) { return d.run(req.ids, lg, st, x, stop, progress); };
        const RunOut a = run_one(q, e, text_request(12, 1), info, go);
        Request c = text_request(12, 1); c.ids.push_back(a.tokens[0]);
        for (int i = 0; i < 27; ++i) c.ids.push_back(i % 16);
        const int resets0 = e.resets;
        const size_t nb0 = e.batches.size();
        const RunOut b = run_one(q, e, c, info, go);
        const std::vector<int> nb(e.batches.begin() + long(nb0), e.batches.end());
        check(how == 2 && b.reused == 0 && e.resets == resets0 + 2 && nb == std::vector<int>({16, 16, 8}),
              "restart 1 refused: decide 2, reset before + the failed-prefill reset, the current path from 0");
    }
    {
        // N5 cancel keeps W229's kv_len / snap_prompt_x and resets
        FakeEngine e; e.fast_route = "cancelled";
        Seq q(e, 4096, 16, {});
        Trace info;
        FastRouteConfig c2 = cfg; c2.restart = true; c2.restart_keep = true;
        Driver d(e, c2, [&](const std::string& s) { info.line(s); });
        install(q, d);
        const RunOut a = run_one(q, e, text_request(12, 1), info, go);
        Request c = text_request(12, 1); c.ids.push_back(a.tokens[0]);
        for (int i = 0; i < 27; ++i) c.ids.push_back(i % 16);
        const RunOut b = run_one(q, e, c, info, go);
        check(b.finish == "cancel" && b.tokens.empty() && e.position() == 0 && d.cancels() == 1,
              "keep restart cancelled: finish cancel, reset, counted");
    }
    // 15. detail: empty -> the R6 line; a token -> one trailing key (sanitized like every token)
    {
        FakeEngine e; e.fast_route = "failed"; e.fast_detail = "lease_stop";
        Seq q(e, 4096, 16, {});
        Trace info;
        Driver d(e, cfg, [&](const std::string& s) { info.line(s); });
        install(q, d);
        const RunOut o = run_one(q, e, req40, info, go);
        const std::string req = line_of(o.info, "INFO fast_prefill_request");
        check(ends_with(req, " reason=- warm_fix=0 warm_evicted=0 mtp_stale=0 detail=lease_stop"), "detail: trailing key: " + req);
        e.fast_detail = "a b=c";
        Trace i2;
        Driver d2(e, cfg, [&](const std::string& s) { i2.line(s); });
        Seq q2(e, 4096, 16, {});
        install(q2, d2);
        (void) run_one(q2, e, req40, i2, go);
        check(line_of(i2.str(), "INFO fast_prefill_request").find(" mtp_stale=0 detail=a_b_c") != std::string::npos,
              "detail sanitized: a_b_c");
    }
    // 16. the request line's buffer: the widest values, a 64-char reason and detail, calib 1 - nothing cut
    {
        FakeEngine e; e.fast_route = "failed";
        const std::string tok64(64, 'x');
        e.tweak = [&](FastPrefillInfo& i) {
            i.passes = 99; i.reason = tok64; i.detail = tok64; i.warm_fix = -2147483647;
            i.lend_bytes = i.free_before = i.free_after_open = i.free_before_call = i.free_after_call = ~0ull;
            i.warm_evicted = i.mtp_stale = ~0ull;
            i.dll_ms = i.convert_ms = i.import_ms = i.warm_ms = 1e15;
        };
        e.plan_est = 1e12;
        Seq q(e, 4096, 16, {});
        Trace info;
        FastRouteConfig c2 = cfg; c2.calib = true;
        Driver d(e, c2, [&](const std::string& s) { info.line(s); }, [](const std::string&) {});
        install(q, d);
        (void) run_one(q, e, req40, info, go);
        const std::string req = line_of(info.str(), "INFO fast_prefill_request");
        const std::string want_tail = " detail=" + tok64 + " est_raw_s=1000000000000.0 cold=1 calib=skip";
        check(req.size() < Driver::kRequestLineCap && ends_with(req, want_tail),
              "buffer: the widest line (" + std::to_string(req.size()) + " bytes) fits 1536 with both tails");
        std::printf("buffer: widest request line %zu bytes (cap %zu)\n", req.size(), Driver::kRequestLineCap);
    }
    // 17. Opus 5.5 P2-2: default Tier 0 (v2_default, iq_chunk=0, kv_in_place=0) omits trailing tier/iq_chunk/kv_in_place;
    //     non-default tier or kv_in_place=1 appends them cleanly.
    {
        FakeEngine e; e.plan_tier = "v2_default"; e.plan_iq_chunk = 0; e.plan_kv_in_place = false;
        Seq q(e, 4096, 16, {});
        Trace info;
        Driver d(e, cfg, [&](const std::string& s) { info.line(s); });
        install(q, d);
        (void) run_one(q, e, req40, info, go);
        const std::string rt = line_of(info.str(), "INFO fast_prefill_route");
        const std::string rq = line_of(info.str(), "INFO fast_prefill_request");
        check(rt.find("tier=") == std::string::npos && rt.find("kv_in_place=") == std::string::npos,
              "P2-2 Tier 0 default route omits tier/kv_in_place: " + rt);
        check(rq.find("tier=") == std::string::npos && rq.find("kv_in_place=") == std::string::npos,
              "P2-2 Tier 0 default request omits tier/kv_in_place: " + rq);
    }
    {
        FakeEngine e; e.plan_tier = "v2_default"; e.plan_iq_chunk = 0; e.plan_kv_in_place = true;
        Seq q(e, 4096, 16, {});
        Trace info;
        Driver d(e, cfg, [&](const std::string& s) { info.line(s); });
        install(q, d);
        (void) run_one(q, e, req40, info, go);
        const std::string rt = line_of(info.str(), "INFO fast_prefill_route");
        const std::string rq = line_of(info.str(), "INFO fast_prefill_request");
        check(ends_with(rt, " tier=v2_default iq_chunk=0 kv_in_place=1"), "P2-2 kv_in_place=1 route suffix: " + rt);
        check(ends_with(rq, " tier=v2_default iq_chunk=0 kv_in_place=1"), "P2-2 kv_in_place=1 request suffix: " + rq);
    }
    {
        FakeEngine e; e.plan_tier = "chunk_iq_c16"; e.plan_iq_chunk = 16; e.plan_kv_in_place = true;
        Seq q(e, 4096, 16, {});
        Trace info;
        Driver d(e, cfg, [&](const std::string& s) { info.line(s); });
        install(q, d);
        (void) run_one(q, e, req40, info, go);
        const std::string rt = line_of(info.str(), "INFO fast_prefill_route");
        const std::string rq = line_of(info.str(), "INFO fast_prefill_request");
        check(ends_with(rt, " tier=chunk_iq_c16 iq_chunk=16 kv_in_place=1"), "P2-2 chunk_iq_c16+kvip route suffix: " + rt);
        check(ends_with(rq, " tier=chunk_iq_c16 iq_chunk=16 kv_in_place=1"), "P2-2 chunk_iq_c16+kvip request suffix: " + rq);
    }
    std::printf("fast_serve_seq_test: %d checks, %d failed\n", g_checks, g_fail);
    if (g_fail) return 1;
    std::printf("fast_serve_seq_test: %d checks OK\n", g_checks);
    return 0;
}
