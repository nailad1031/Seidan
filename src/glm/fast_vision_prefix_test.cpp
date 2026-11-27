// GLMNEXT-85 Option A (--fast-prefill-vision-prefix 1): Sequence + FastPromptDriver with a fake engine, a fake fast
// prefill and a fake image prompt step (serve.cpp's prompt lambda with --image-prefix-reuse 1: begin 0 ->
// prefill_images, begin > 0 -> prefill_images_from, which needs the engine at `begin`).  Host only: no CUDA, no model,
// no DLL.  Checks:
//   OFF (vision hooks empty): an image prompt never reaches the fast prefill; the golden trace.
//   ON: first image below --fast-prefill-min -> below_min, the current path; at / above it -> fast_prefill(ids, split)
//       then the prompt step from split; r.reused stays 0; PP monotonic 0 -> split -> N of N; the engine holds the
//       whole prompt; the next turn reuses the full image conversation (fed / fed_spans / snapshot); the INFO lines'
//       trailing vision_split / total keys; the cost rule over [0, split) only (the common tail cancels).
//   fallback (refused / failed), cancel, broken, the defensive decide-3 branch (refused untouched, nothing reused);
//   image at position 0, unreadable rows: never asked.
//   decide_vision's restart / restart_keep / continued / nothing_to_read answers and run_vision's 4.
#include "serve_protocol.hpp"
#include "serve_fast_prefill.hpp"

#include <chrono>
#include <cstdio>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>

using namespace strata::glm;
using namespace strata::glm::serve;

static int g_checks = 0, g_fail = 0;
static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_fail; std::printf("FAIL %s\n", what.c_str()); }
}
static bool has(const std::string& s, const std::string& x) { return s.find(x) != std::string::npos; }

struct Stats { int expert_hits = 0, expert_v100 = 0, expert_loads = 0, expert_cpu = 0; double ms = 0; };

struct FakeEngine {
    std::vector<int32_t> fed;
    std::vector<int> batches;                          // forward() calls (decode)
    struct ImgCall { size_t begin, n; };
    std::vector<ImgCall> img_calls;                    // the prompt step's calls
    std::vector<int> fast_ns;                          // fast_prefill's n per call
    int resets = 0, plans = 0, fast_calls = 0;
    bool vision = false;                               // the engine's vision_sequence
    bool on = true, plan_ok = true;
    int plan_passes = 1;
    double plan_est = 1.0;
    std::string fast_route = "fast";
    std::string refused_reason = "free_below_reserve";
    int fast_sleep_ms = 0;
    // prompt-end snapshot (fake)
    std::vector<int32_t> snap;
    bool snap_vision = false;
    int64_t position() const { return int64_t(fed.size()); }
    void reset() { fed.clear(); vision = false; ++resets; }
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
        if (!plan_ok) p.reason = "need_exceeds_lend_cap";
        return p;
    }
    bool fast_prefill(const int32_t* ids, int n, std::vector<float>& logits, Stats* st, std::string& err,
                      const std::atomic<bool>* stop, FastPrefillInfo* info) {
        ++fast_calls;
        fast_ns.push_back(n);
        if (fast_sleep_ms) std::this_thread::sleep_for(std::chrono::milliseconds(fast_sleep_ms));
        FastPrefillInfo i;
        i.route = fast_route;
        i.passes = plan_passes;
        if (stop && stop->load()) i.route = "cancelled";
        if (i.route == "refused") i.reason = refused_reason;
        if (st) *st = Stats{};
        if (info) *info = i;
        if (i.route == "fast") {                       // import_prefix: reset_sequence(false), a text state at n
            fed.assign(ids, ids + n);
            vision = false;
            head(ids, n, logits);
            return true;
        }
        if (i.route == "refused") { err = "fake refused"; return false; }   // nothing changed
        fed.assign(ids, ids + n / 2);                  // failed / cancelled / broken: a state the caller must reset
        err = "fake " + i.route;
        return false;
    }
    /// serve.cpp's prompt lambda for an image request with --image-prefix-reuse 1 (prefill_images / _from's checks)
    bool prompt(const Request& req, size_t begin, std::vector<float>& logits, std::string& err, const std::atomic<bool>& stop,
                const std::function<void(size_t, size_t)>& progress) {
        const size_t N = req.ids.size();
        if (begin == 0 && position() != 0) { err = "image prefill requires reset() and a complete prompt"; return false; }
        if (begin > 0 && int64_t(begin) != position()) { err = "image suffix prefill must start at the sequence position"; return false; }
        img_calls.push_back({begin, N - begin});
        vision = true;
        const size_t n = N - begin;
        for (size_t i = 0; i < n; i += 16) {
            if (stop.load()) { err = "prompt canceled"; return false; }
            const size_t T = std::min<size_t>(16, n - i);
            fed.insert(fed.end(), req.ids.begin() + std::ptrdiff_t(begin + i), req.ids.begin() + std::ptrdiff_t(begin + i + T));
            progress(i + T, n);
        }
        head(req.ids.data(), int(N), logits);
        return true;
    }
};

using Seq = Sequence<FakeEngine, Stats>;
using Driver = FastPromptDriver<FakeEngine, Stats>;

struct Trace {
    std::mutex mu;
    std::ostringstream s;
    void line(const std::string& l) { std::lock_guard<std::mutex> lock(mu); s << l << "\n"; }
    std::string str() { std::lock_guard<std::mutex> lock(mu); return s.str(); }
};

/// An image request: N tokens (i % 16), one image of 4 positions at `split` (0 = no image span), vision_path "img".
static Request vision_request(int N, int gen, int split) {
    Request r;
    r.max_new = gen;
    for (int i = 0; i < N; ++i) r.ids.push_back(i % 16);
    r.vision_path = "696d67";
    (void) split;
    return r;
}

struct Rig {
    FakeEngine e;
    Seq q;
    Trace info;
    std::unique_ptr<Driver> d;
    int split = 0;                                     // the image span of every request (begin)
    bool spans_throw = false;
    int vision_asked = 0, text_asked = 0;
    explicit Rig(FastRouteConfig cfg, bool hooks = true, bool snapshots = false)
        : q(e, 4096, 16, {}, {},
            [this](const Request& req, size_t begin, std::vector<float>& lg, Stats&, std::string& err,
                   const std::atomic<bool>& stop, const std::function<void(size_t, size_t)>& progress) {
                return e.prompt(req, begin, lg, err, stop, progress);
            }) {
        d = std::make_unique<Driver>(e, cfg, [this](const std::string& s) { info.line(s); });
        q.image_prefix_reuse = true;
        q.image_spans_of = [this](const Request&) {
            if (spans_throw) throw std::runtime_error("unreadable rows");
            ImageSpan s;
            s.begin = split; s.count = 4; s.digest.fill(0x5a);
            return std::vector<ImageSpan>{s};
        };
        // the text hooks as serve.cpp binds them (an image request must never reach them)
        q.fast_prompt_decide = [this](const Request& r, size_t b) { ++text_asked; return d->decide(r.ids, b, !r.vision_path.empty()); };
        q.fast_prompt = [this](const Request& r, std::vector<float>& lg, Stats& st, std::string& x, const std::atomic<bool>& s,
                               const std::function<void(size_t, size_t)>& p) { return d->run(r.ids, lg, st, x, s, p); };
        if (hooks) {
            q.fast_vision_decide = [this](const Request& r, size_t b, size_t sp) { ++vision_asked; return d->decide_vision(r.ids, b, sp); };
            q.fast_vision_prompt = [this](const Request& r, size_t sp, std::vector<float>& lg, Stats& st, std::string& x,
                                          const std::atomic<bool>& s, const std::function<void(size_t, size_t)>& p) {
                return d->run_vision(r.ids, sp, lg, st, x, s, p);
            };
        }
        if (snapshots) {
            q.prompt_snapshot_save = [this](std::string&) { e.snap = e.fed; e.snap_vision = e.vision; return true; };
            q.prompt_snapshot_restore = [this](std::string&) { e.fed = e.snap; e.vision = e.snap_vision; return true; };
            q.prompt_snapshot_clear = [this] { e.snap.clear(); };
            q.prompt_snapshot_size = [this] { return uint64_t(e.snap.size()); };
        }
    }
};

struct RunOut {
    std::string trace, info, finish;
    std::vector<int32_t> tokens;
    std::vector<std::pair<size_t, size_t>> pp;
    Result r;
};
static RunOut run_one(Rig& g, const Request& req, const std::atomic<bool>& stop) {
    Trace t;
    RunOut o;
    std::mutex mu;
    o.r = g.q.run(req, stop,
                  [&](size_t a, size_t b) {
                      std::lock_guard<std::mutex> lock(mu);
                      o.pp.push_back({a, b});
                      t.line("PP " + std::to_string(a) + " " + std::to_string(b));
                  },
                  [&](int32_t tok) { t.line("T " + std::to_string(tok)); o.tokens.push_back(tok); });
    o.trace = t.str();
    o.info = g.info.str();
    o.finish = o.r.finish;
    return o;
}
static bool monotonic_of(const std::vector<std::pair<size_t, size_t>>& pp, size_t total) {
    size_t last = 0;
    for (const auto& p : pp) {
        if (p.second != total || p.first < last || p.first > total) return false;
        last = p.first;
    }
    return !pp.empty() && pp.back().first == total;
}

int main() {
    const std::atomic<bool> go{false};
    FastRouteConfig cfg;
    cfg.min_tokens = 32; cfg.max_tokens = 131072; cfg.max_passes = 8; cfg.base_tps = 0; cfg.vision_prefix = true;
    const int N = 80, SPLIT = 40;
    const Request req = vision_request(N, 3, SPLIT);   // tokens 0..15 x5 -> the head says 0, then 1, 2

    // 1. OFF: the vision hooks empty (serve without --fast-prefill-vision-prefix 1) - the golden image trace
    std::string off_trace;
    std::vector<int32_t> off_tokens;
    {
        Rig g(cfg, false);
        g.split = SPLIT;
        const RunOut o = run_one(g, req, go);
        off_trace = o.trace; off_tokens = o.tokens;
        check(o.trace == "PP 16 80\nPP 32 80\nPP 48 80\nPP 64 80\nPP 80 80\nT 0\nT 1\nT 2\n", "OFF golden trace: " + o.trace);
        check(g.e.fast_calls == 0 && g.e.plans == 0 && o.info.empty(), "OFF: no plan, no fast call, no INFO");
        check(g.text_asked == 0 && g.vision_asked == 0, "OFF: an image request never asks the text hook");
        check(g.e.img_calls.size() == 1 && g.e.img_calls[0].begin == 0 && g.e.img_calls[0].n == size_t(N),
              "OFF: one prefill_images from 0");
        check(o.r.reused == 0 && o.r.image_spans == 1, "OFF: reused 0, one span");
    }
    // 2. ON, the first image below --fast-prefill-min: below_min, the current path (the OFF trace)
    {
        FastRouteConfig c = cfg; c.min_tokens = 64;
        Rig g(c);
        g.split = SPLIT;
        const RunOut o = run_one(g, req, go);
        check(o.trace == off_trace && o.tokens == off_tokens, "below_min: the OFF trace and tokens");
        check(g.vision_asked == 1 && g.e.fast_calls == 0 && g.text_asked == 0, "below_min: asked once, no fast call");
        check(has(o.info, "INFO fast_prefill_route use=0 restart=0 reason=below_min n=40 begin=0 ") &&
                  has(o.info, " vision_split=40 total=80\n"),
              "below_min: route line over n = split with the trailing keys: " + o.info);
    }
    // 3. ON, eligible: fast_prefill(ids, split), then prefill_images_from(split); reused 0; PP monotonic; next turn reuse
    {
        Rig g(cfg, true, true);
        g.split = SPLIT;
        const RunOut o = run_one(g, req, go);
        check(o.tokens == off_tokens, "hybrid: the OFF tokens");
        check(g.e.fast_calls == 1 && g.e.fast_ns == std::vector<int>({SPLIT}), "hybrid: one fast call over [0, split)");
        check(g.e.img_calls.size() == 1 && g.e.img_calls[0].begin == size_t(SPLIT) && g.e.img_calls[0].n == size_t(N - SPLIT),
              "hybrid: the prompt step from split (prefill_images_from)");
        check(o.r.reused == 0, "hybrid: r.reused is the true reuse (0), not the split");
        check(o.trace == "PP 40 80\nPP 56 80\nPP 72 80\nPP 80 80\nT 0\nT 1\nT 2\n", "hybrid trace: " + o.trace);
        check(monotonic_of(o.pp, size_t(N)), "hybrid: PP monotonic, total N throughout");
        check(g.e.vision && g.e.position() == int64_t(N + 2), "hybrid: a vision state holding the prompt + 2 fed decode tokens");
        check(o.r.prompt_snapshot_saved, "hybrid: the prompt-end snapshot was saved (fed == ids, position N)");
        check(g.e.snap.size() == size_t(N) && std::equal(g.e.snap.begin(), g.e.snap.end(), req.ids.begin()),
              "hybrid: the snapshot holds the whole prompt");
        check(has(o.info, "INFO fast_prefill_route use=1 restart=0 reason=fast n=40 begin=0 ") &&
                  has(o.info, " vision_split=40 total=80\n"),
              "hybrid: route INFO");
        check(has(o.info, "INFO fast_prefill_request route=fast fallback=0 n=40 ") && has(o.info, " mtp_stale=0 vision_split=40 total=80\n"),
              "hybrid: request INFO with the trailing keys: " + o.info);
        check(g.text_asked == 0, "hybrid: the text hook is not asked");
        // the next turn: the same conversation + the answer + more text -> full prefix reuse, no fast call
        Request next = req;
        next.ids.push_back(o.tokens[0]); next.ids.push_back(o.tokens[1]);
        for (int i = 0; i < 30; ++i) next.ids.push_back(i % 16);
        const size_t asked0 = size_t(g.vision_asked);
        const RunOut o2 = run_one(g, next, go);
        check(o2.r.reused == size_t(N + 2) && o2.r.prompt_reuse_reason == "full_prefix",
              "next turn: reuses the whole image conversation (fed + fed_spans): " + o2.r.prompt_reuse_reason);
        check(o2.r.image_reused_spans == 1, "next turn: the image span counts as reused");
        check(g.e.fast_calls == 1 && size_t(g.vision_asked) == asked0, "next turn: split <= reused, the vision hook not asked");
        check(g.e.img_calls.size() == 2 && g.e.img_calls[1].begin == size_t(N + 2), "next turn: prefill_images_from(reused)");
        check(monotonic_of(o2.pp, next.ids.size()) && o2.pp.front().first > size_t(N + 2), "next turn: PP from the reused length");
        // a regenerated answer (the prompt-end snapshot of `next` matches, the fed answer does not): restored
        Request regen = next;
        regen.ids.push_back(int32_t((o2.tokens[0] + 7) % 16));
        for (int i = 0; i < 20; ++i) regen.ids.push_back(i % 16);
        const RunOut o3 = run_one(g, regen, go);
        check(o3.r.prompt_snapshot_used && o3.r.reused == next.ids.size() && o3.r.prompt_reuse_reason == "restored",
              "regenerate: the snapshot restored: " + o3.r.prompt_reuse_reason);
        check(g.e.fast_calls == 1, "regenerate: no fast call");
        // another conversation with the same first image position: no reuse, a hybrid from 0 on top of a vision state
        Request other = req;
        other.ids[0] = 7;
        const RunOut o4 = run_one(g, other, go);
        check(o4.r.reused == 0 && g.e.fast_calls == 2 && g.e.img_calls.back().begin == size_t(SPLIT) && o4.tokens == off_tokens,
              "another conversation: reset, the hybrid again from 0");
    }
    // 4. the cost rule: fast(split) * (1 + margin) against (split - begin) / tps - the tail [split, N) cancels
    {
        FastRouteConfig c = cfg; c.base_tps = 100;     // [0, 40) at 100 tok/s = 0.40 s; the whole 400 would be 4.0 s
        {
            Rig g(c);
            g.split = SPLIT;
            g.e.plan_est = 1.0;                         // slower than 0.40 s although faster than 4.0 s
            const RunOut o = run_one(g, vision_request(400, 3, SPLIT), go);
            check(g.e.fast_calls == 0 && has(o.info, "reason=slower_than_current n=40 ") && has(o.info, " current_est_s=0.4 "),
                  "cost: compared over [0, split) only: " + o.info);
        }
        {
            Rig g(c);
            g.split = SPLIT;
            g.e.plan_est = 0.1;
            const RunOut o = run_one(g, vision_request(400, 3, SPLIT), go);
            check(g.e.fast_calls == 1 && has(o.info, "reason=fast n=40 ") && o.r.reused == 0, "cost: faster -> fast");
        }
        {
            FastRouteConfig cm = c; cm.calib = true; cm.calib_margin = 0.5;
            Rig g(cm);
            g.split = SPLIT;
            g.e.plan_est = 0.3;                         // 0.3 * 1.5 = 0.45 > 0.40 at tps_cur = base 100
            const RunOut o = run_one(g, vision_request(400, 3, SPLIT), go);
            check(g.e.fast_calls == 0 && has(o.info, "reason=slower_than_current"), "cost: the margin counts");
        }
    }
    // 5. fallback: refused / failed -> reset, the whole image prompt from 0 (prefill_images), the OFF tokens
    for (const char* route : {"refused", "failed"}) {
        Rig g(cfg);
        g.split = SPLIT;
        g.e.fast_route = route;
        const RunOut o = run_one(g, req, go);
        check(o.tokens == off_tokens && o.trace == off_trace, std::string(route) + ": the OFF trace and tokens");
        check(g.e.img_calls.size() == 1 && g.e.img_calls[0].begin == 0 && g.e.img_calls[0].n == size_t(N),
              std::string(route) + ": the whole prompt from 0 (still an image request)");
        check(g.e.resets == 2 && o.r.reused == 0, std::string(route) + ": the failed-prefill reset");
        check(has(o.info, std::string("route=") + route + " fallback=1 n=40"), std::string(route) + ": INFO fallback=1");
        check(g.e.batches == std::vector<int>({1, 1}), std::string(route) + ": decode only on forward()");
    }
    // 6. cancel: the fast call cancelled -> finish cancel, no prompt step, a reset sequence; the next request is clean
    {
        Rig g(cfg);
        g.split = SPLIT;
        g.e.fast_route = "cancelled";
        const RunOut o = run_one(g, req, go);
        check(o.finish == "cancel" && o.tokens.empty() && g.e.img_calls.empty() && g.e.position() == 0,
              "cancel: finish cancel, no prompt step, reset");
        check(g.d->cancels() == 1, "cancel: counted");
        g.e.fast_route = "fast";
        const RunOut o2 = run_one(g, req, go);
        check(o2.tokens == off_tokens && o2.r.reused == 0 && g.e.fast_calls == 2, "after cancel: a clean hybrid request");
    }
    // 7. broken: throws the engine's error (serve prints ERR)
    {
        Rig g(cfg);
        g.split = SPLIT;
        g.e.fast_route = "broken";
        bool threw = false;
        try { (void) run_one(g, req, go); } catch (const std::exception& x) { threw = std::string(x.what()) == "fake broken"; }
        check(threw && g.e.position() == 0, "broken: throws, the sequence reset");
    }
    // 8. the ticker: PP below split of N while the fake DLL runs (1.3 s), then split N, then the suffix
    {
        Rig g(cfg);
        g.split = SPLIT;
        g.e.fast_sleep_ms = 1300; g.e.plan_est = 2.0;
        const RunOut o = run_one(g, req, go);
        check(o.tokens == off_tokens, "ticker: the OFF tokens");
        check(o.pp.size() >= 2 && o.pp.front().first < size_t(SPLIT) && o.pp.front().second == size_t(N),
              "ticker: a PP line below split of the total N first: " + o.trace);
        check(has(o.trace, "PP 40 80\n") && monotonic_of(o.pp, size_t(N)), "ticker: monotonic to N of N");
    }
    // 9. never asked: the image at position 0, unreadable rows, the engine's DLL off still asks (reason off)
    {
        Rig g(cfg);
        g.split = 0;
        const RunOut o = run_one(g, req, go);
        check(g.vision_asked == 0 && g.e.fast_calls == 0 && o.info.empty() && o.tokens == off_tokens,
              "image at 0: no text prefix, not asked");
    }
    {
        Rig g(cfg);
        g.split = SPLIT;
        g.spans_throw = true;
        const RunOut o = run_one(g, req, go);
        check(g.vision_asked == 0 && g.e.fast_calls == 0 && o.tokens == off_tokens && o.r.image_id == "none",
              "unreadable rows: not asked, the current path");
    }
    {
        Rig g(cfg);
        g.split = SPLIT;
        g.e.on = false;
        const RunOut o = run_one(g, req, go);
        check(g.vision_asked == 1 && g.e.fast_calls == 0 && has(o.info, "reason=off n=40") && o.trace == off_trace,
              "engine OFF: reason off, the OFF trace");
    }
    {   // a text request with the vision hooks bound: the text path as before (the vision hook not asked)
        Rig g(cfg);
        g.split = SPLIT;
        Request t = req; t.vision_path.clear();
        const RunOut o = run_one(g, t, go);
        check(g.vision_asked == 0 && g.text_asked == 1 && g.e.fast_ns == std::vector<int>({N}) && o.r.reused == 0,
              "text request: the text hook, the whole prompt");
    }
    // 10. the defensive decide-3 branch with nothing reused (decide_vision cannot answer 3 with begin 0 through
    //     Sequence: r.reused is 0 or past the first span): refused untouched -> the whole prompt from 0
    {
        FastRouteConfig c = cfg; c.restart = true; c.restart_keep = true;
        Rig g(c);
        g.split = SPLIT;
        g.e.fast_route = "refused";
        g.q.fast_vision_decide = [&](const Request& r, size_t, size_t sp) { return g.d->decide_vision(r.ids, 5, sp); };
        const RunOut o = run_one(g, req, go);
        check(o.tokens == off_tokens && g.e.img_calls.size() == 1 && g.e.img_calls[0].begin == 0 && o.r.reused == 0,
              "decide 3 / refused with nothing reused: the whole image prompt from 0");
        check(has(o.info, "reason=restart n=40 begin=5") && has(o.info, "route=refused fallback=1"), "decide 3: INFO");
    }
    // 11. decide_vision's answers (the driver alone)
    {
        FakeEngine e;
        Trace info;
        std::vector<int32_t> ids(80, 1);
        auto ask = [&](FastRouteConfig c, size_t begin, size_t split) {
            Driver d(e, c, [&](const std::string& s) { info.line(s); });
            return d.decide_vision(ids, begin, split);
        };
        FastRouteConfig c = cfg;
        check(ask(c, 0, 40) == 1, "decide_vision: from 0 -> 1");
        check(ask(c, 10, 40) == 0 && has(info.str(), "reason=continued n=40 begin=10"), "decide_vision: begin > 0, restart off -> continued");
        FastRouteConfig r1 = c; r1.restart = true;
        check(ask(r1, 10, 40) == 2, "decide_vision: restart 1 -> 2");
        FastRouteConfig r2 = r1; r2.restart_keep = true;
        check(ask(r2, 10, 40) == 3, "decide_vision: restart 2 -> 3");
        check(ask(r2, 40, 40) == 0 && has(info.str(), "reason=nothing_to_read n=40 begin=40"), "decide_vision: begin >= split -> nothing_to_read");
        check(ask(c, 0, 0) == 0 && has(info.str(), "reason=invalid n=0"), "decide_vision: split 0 -> invalid");
        check(ask(c, 0, 80) == 0, "decide_vision: split == N (no image inside) -> invalid");
        // run_vision after decide 3: a refused (not cut) call answers 4; a refused cut answers 1
        e.fast_route = "refused";
        {
            Driver d(e, r2, [&](const std::string& s) { info.line(s); });
            std::vector<float> lg; Stats st; std::string err;
            check(d.decide_vision(ids, 10, 40) == 3 && d.run_vision(ids, 40, lg, st, err, go, {}) == 4,
                  "run_vision: refused after decide 3 -> 4 (untouched)");
            e.refused_reason = "cut_short";
            check(d.decide_vision(ids, 10, 40) == 3 && d.run_vision(ids, 40, lg, st, err, go, {}) == 1,
                  "run_vision: refused cut after decide 3 -> 1");
            bool threw = false;
            try { (void) d.run_vision(ids, 80, lg, st, err, go, {}); } catch (const std::invalid_argument&) { threw = true; }
            check(threw, "run_vision: split == N refused (std::invalid_argument)");
        }
        // the text decide's line is unchanged: no trailing vision keys
        Trace t2;
        Driver d(e, c, [&](const std::string& s) { t2.line(s); });
        (void) d.decide(ids, 0, false);
        check(!has(t2.str(), "vision_split"), "decide (text): no vision keys");
    }
    std::printf("fast_vision_prefix_test: %d checks, %d failed\n", g_checks, g_fail);
    if (g_fail) return 1;
    std::printf("fast_vision_prefix_test: %d checks OK\n", g_checks);
    return 0;
}
