// GLMNEXT-85 Option B1 (--fast-prefill-vision-full 1): Sequence + FastPromptDriver with a fake engine whose
// fast_prefill_images makes the real engine's pre-lend checks (Engine::fast_prefill_images_ready's tokens and
// fast_image_rows_check from fast_prefill_types.hpp), a fake text fast prefill (Option A) and a fake image prompt step
// (serve.cpp's prompt lambda with --image-prefix-reuse 1).  Host only: no CUDA, no model, no DLL.  Checks:
//   OFF (B1 hooks empty): the golden image trace, no fast call, no INFO; the text and Option A lines carry no B1 key.
//   ON success: one fast_prefill_images(ids, N, rows) and no prompt step; an image state at N (vision, fed = ids);
//       logits from the DLL (the OFF tokens); PP N of N; r.reused 0; route / request INFO with vision_full keys; the
//       snapshot saved; the next turn reuses the whole image conversation (fed_spans) and continues with
//       prefill_images_from; a regenerated answer restores the snapshot; another conversation resets and takes B1 again.
//   refused before anything changed -> Option A (when on) else the current path: no _img_v1 entry, --image-mtp 0,
//       api 1, unreadable rows (decide's veto, nothing called); non-finite / unsorted / out-of-range / mis-shaped rows
//       (the engine's refusal, run 4); below_min / continued (the rule).
//   failed after the lend -> reset, the current path (not Option A), the breaker counts it; cancelled; broken throws.
//   restart_keep-style answers: a refused call with a reused prefix keeps it; a taken call drops it (fast_restart).
#include "serve_protocol.hpp"
#include "serve_fast_prefill.hpp"
#include "strata/glm/fast_lend_plan.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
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
struct Images { std::vector<int32_t> positions; std::vector<float> rows; };   // engine.hpp ImageEmbeddings' shape

struct FakeEngine {
    std::vector<int32_t> fed;
    std::vector<int> batches;
    struct ImgCall { size_t begin, n; };
    std::vector<ImgCall> img_calls;                    // the prompt step's calls
    std::vector<int> fast_ns;                          // text fast_prefill's n (Option A)
    std::vector<int> full_ns;                          // fast_prefill_images' n (B1)
    std::vector<size_t> full_rows;
    int resets = 0, plans = 0, fast_calls = 0, full_calls = 0, full_dll_calls = 0;
    bool vision = false;
    bool on = true, plan_ok = true;
    bool has_img = true, image_mtp = true;             // Engine::fast_prefill_images_ready's inputs
    int api = 2;
    int plan_passes = 1;
    double plan_est = 1.0;
    std::string fast_route = "fast", full_route = "fast";
    std::string refused_reason = "free_below_reserve";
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
        FastPrefillInfo i;
        i.route = fast_route;
        i.passes = plan_passes;
        if (stop && stop->load()) i.route = "cancelled";
        if (i.route == "refused") i.reason = refused_reason;
        if (st) *st = Stats{};
        if (info) *info = i;
        if (i.route == "fast") { fed.assign(ids, ids + n); vision = false; head(ids, n, logits); return true; }
        if (i.route == "refused") { err = "fake refused"; return false; }
        fed.assign(ids, ids + n / 2);
        err = "fake " + i.route;
        return false;
    }
    bool fast_prefill_images_ready(std::string* why) const {   // engine.cu Engine::fast_prefill_images_ready
        const char* r = !on ? "off" : !has_img ? "no_img_v1" : api != 2 ? "img_v1_api" : !image_mtp ? "image_mtp_off" : "";
        if (why) *why = r;
        return !*r;
    }
    bool fast_prefill_images(const int32_t* ids, int n, const Images& images, std::vector<float>& logits, Stats* st,
                             std::string& err, const std::atomic<bool>* stop, FastPrefillInfo* info) {
        ++full_calls;
        full_ns.push_back(n);
        full_rows.push_back(images.positions.size());
        FastPrefillInfo i;
        i.vision_full = 1;
        i.image_rows = images.positions.size();
        i.passes = plan_passes;
        if (st) *st = Stats{};
        std::string why;
        // the engine's refusals before anything changes (engine.cu fast_prefill_run, B1)
        if (!fast_prefill_images_ready(&why) ||
            !fast_image_rows_check(images.positions.data(), images.positions.size(), images.rows.data(), images.rows.size(),
                                   n, why)) {
            i.route = "refused"; i.reason = why; i.detail = fast_detail_token(why, "");
            if (info) *info = i;
            err = "fast prefill: " + why;
            return false;
        }
        ++full_dll_calls;
        i.route = full_route;
        if (stop && stop->load()) i.route = "cancelled";
        if (i.route == "refused") i.reason = refused_reason;
        if (info) *info = i;
        if (i.route == "fast") { fed.assign(ids, ids + n); vision = true; head(ids, n, logits); return true; }
        if (i.route == "refused") { err = "fake refused"; return false; }
        fed.assign(ids, ids + n / 2);
        err = "fake " + i.route;
        return false;
    }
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

static Request vision_request(int N, int gen) {
    Request r;
    r.max_new = gen;
    for (int i = 0; i < N; ++i) r.ids.push_back(i % 16);
    r.vision_path = "696d67";
    return r;
}

struct Rig {
    FakeEngine e;
    Seq q;
    Trace info;
    std::unique_ptr<Driver> d;
    int split = 40;                                    // the image span (4 rows at split..split+3)
    Images images;
    bool rows_ok = true;
    int full_asked = 0, vision_asked = 0, text_asked = 0;
    Rig(FastRouteConfig cfg, bool full_hooks, bool prefix_hooks, bool snapshots = false)
        : q(e, 4096, 16, {}, {},
            [this](const Request& req, size_t begin, std::vector<float>& lg, Stats&, std::string& err,
                   const std::atomic<bool>& stop, const std::function<void(size_t, size_t)>& progress) {
                return e.prompt(req, begin, lg, err, stop, progress);
            }) {
        d = std::make_unique<Driver>(e, cfg, [this](const std::string& s) { info.line(s); });
        set_rows(split);
        q.image_prefix_reuse = true;
        q.image_spans_of = [this](const Request&) {
            ImageSpan s;
            s.begin = split; s.count = 4; s.digest.fill(0x5a);
            return std::vector<ImageSpan>{s};
        };
        q.fast_prompt_decide = [this](const Request& r, size_t b) { ++text_asked; return d->decide(r.ids, b, !r.vision_path.empty()); };
        q.fast_prompt = [this](const Request& r, std::vector<float>& lg, Stats& st, std::string& x, const std::atomic<bool>& s,
                               const std::function<void(size_t, size_t)>& p) { return d->run(r.ids, lg, st, x, s, p); };
        if (prefix_hooks) {
            q.fast_vision_decide = [this](const Request& r, size_t b, size_t sp) { ++vision_asked; return d->decide_vision(r.ids, b, sp); };
            q.fast_vision_prompt = [this](const Request& r, size_t sp, std::vector<float>& lg, Stats& st, std::string& x,
                                          const std::atomic<bool>& s, const std::function<void(size_t, size_t)>& p) {
                return d->run_vision(r.ids, sp, lg, st, x, s, p);
            };
        }
        if (full_hooks) {                              // serve.cpp's binding (rows read in decide)
            q.fast_vision_full_decide = [this](const Request& r, size_t b) { ++full_asked; return d->decide_vision_full(r.ids, b, rows_ok); };
            q.fast_vision_full_prompt = [this](const Request& r, std::vector<float>& lg, Stats& st, std::string& x,
                                               const std::atomic<bool>& s, const std::function<void(size_t, size_t)>& p) {
                return d->run_vision_full(r.ids, images, lg, st, x, s, p);
            };
        }
        if (snapshots) {
            q.prompt_snapshot_save = [this](std::string&) { e.snap = e.fed; e.snap_vision = e.vision; return true; };
            q.prompt_snapshot_restore = [this](std::string&) { e.fed = e.snap; e.vision = e.snap_vision; return true; };
            q.prompt_snapshot_clear = [this] { e.snap.clear(); };
            q.prompt_snapshot_size = [this] { return uint64_t(e.snap.size()); };
        }
    }
    void set_rows(int at) {
        images.positions = {at, at + 1, at + 2, at + 3};
        images.rows.assign(4 * 4096, 0.25f);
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

int main() {
    const std::atomic<bool> go{false};
    FastRouteConfig cfg;
    cfg.min_tokens = 32; cfg.max_tokens = 131072; cfg.max_passes = 8; cfg.base_tps = 0;
    cfg.vision_prefix = true; cfg.vision_full = true;
    const int N = 80, SPLIT = 40;
    const Request req = vision_request(N, 3);
    const std::string golden = "PP 16 80\nPP 32 80\nPP 48 80\nPP 64 80\nPP 80 80\nT 0\nT 1\nT 2\n";

    // 1. OFF: the B1 hooks empty (and Option A empty): the golden image trace, nothing asked, no INFO
    std::vector<int32_t> off_tokens;
    {
        FastRouteConfig c = cfg; c.vision_full = false; c.vision_prefix = false;
        Rig g(c, false, false);
        const RunOut o = run_one(g, req, go);
        off_tokens = o.tokens;
        check(o.trace == golden, "OFF golden trace: " + o.trace);
        check(g.e.fast_calls == 0 && g.e.full_calls == 0 && g.e.plans == 0 && o.info.empty(), "OFF: no plan, no call, no INFO");
        check(g.full_asked == 0 && g.vision_asked == 0 && g.text_asked == 0, "OFF: no hook asked");
        check(g.e.img_calls.size() == 1 && g.e.img_calls[0].begin == 0, "OFF: one prefill_images from 0");
    }
    // 1b. OFF with Option A only (B1 hooks empty): Option A's behaviour and lines carry no B1 key
    {
        FastRouteConfig c = cfg; c.vision_full = false;
        Rig g(c, false, true);
        g.split = SPLIT;
        const RunOut o = run_one(g, req, go);
        check(g.e.fast_calls == 1 && g.e.fast_ns == std::vector<int>({SPLIT}) && g.e.full_calls == 0, "Option A only: unchanged");
        check(!has(o.info, "vision_full"), "Option A only: no vision_full key: " + o.info);
        check(o.tokens == off_tokens, "Option A only: the OFF tokens");
    }
    // 2. ON success: the whole prompt through _img_v1, no prompt step; the next turns
    {
        Rig g(cfg, true, true, true);
        const RunOut o = run_one(g, req, go);
        check(g.full_asked == 1 && g.e.full_calls == 1 && g.e.full_ns == std::vector<int>({N}) && g.e.full_rows[0] == 4,
              "B1: one fast_prefill_images(ids, N, 4 rows)");
        check(g.e.fast_calls == 0 && g.vision_asked == 0 && g.text_asked == 0, "B1: Option A and the text hook not asked");
        check(g.e.img_calls.empty(), "B1: no prompt step");
        check(o.tokens == off_tokens, "B1: the DLL's logits give the OFF tokens");
        check(o.trace == "PP 80 80\nT 0\nT 1\nT 2\n", "B1 trace: " + o.trace);
        check(o.r.reused == 0 && o.r.image_spans == 1, "B1: reused 0, one span");
        check(g.e.vision && g.e.position() == int64_t(N + 2), "B1: a vision state holding the prompt + 2 decode tokens");
        check(o.r.prompt_snapshot_saved && g.e.snap.size() == size_t(N) && g.e.snap_vision, "B1: the image snapshot saved");
        check(has(o.info, "INFO fast_prefill_route use=1 restart=0 reason=fast n=80 begin=0 ") &&
                  has(o.info, " vision_full=1 total=80\n"),
              "B1: route INFO: " + o.info);
        check(has(o.info, "INFO fast_prefill_request route=fast fallback=0 n=80 ") &&
                  has(o.info, " mtp_stale=0 vision_full=1 image_rows=4\n"),
              "B1: request INFO: " + o.info);
        check(!has(o.info, "vision_split"), "B1: no Option A key");
        // next turn: the same conversation + answer + more text -> full prefix reuse (fed_spans), prefill_images_from
        Request next = req;
        next.ids.push_back(o.tokens[0]); next.ids.push_back(o.tokens[1]);
        for (int i = 0; i < 30; ++i) next.ids.push_back(i % 16);
        const RunOut o2 = run_one(g, next, go);
        check(o2.r.reused == size_t(N + 2) && o2.r.prompt_reuse_reason == "full_prefix",
              "B1 next turn: reuses the image conversation: " + o2.r.prompt_reuse_reason);
        check(o2.r.image_reused_spans == 1, "B1 next turn: the span counts as reused");
        check(g.e.full_calls == 1 && g.full_asked == 2, "B1 next turn: asked (30 > short_max) but continued -> no call");
        check(has(g.info.str(), "reason=continued n=112 begin=82 "), "B1 next turn: continued: " + g.info.str());
        check(g.e.img_calls.size() == 1 && g.e.img_calls[0].begin == size_t(N + 2), "B1 next turn: prefill_images_from(reused)");
        // a regenerated answer: the snapshot of `next` restored
        Request regen = next;
        regen.ids.push_back(int32_t((o2.tokens[0] + 7) % 16));
        for (int i = 0; i < 20; ++i) regen.ids.push_back(i % 16);
        const RunOut o3 = run_one(g, regen, go);
        check(o3.r.prompt_snapshot_used && o3.r.prompt_reuse_reason == "restored", "B1 regenerate: restored");
        check(g.e.full_calls == 1, "B1 regenerate: no fast call");
        // another conversation: reset, B1 again from 0
        Request other = req;
        other.ids[0] = 7;
        const RunOut o4 = run_one(g, other, go);
        check(o4.r.reused == 0 && g.e.full_calls == 2 && o4.tokens == off_tokens, "B1 another conversation: B1 again");
    }
    // 3. refused before anything changed -> Option A (on) / the current path (off)
    struct Veto { const char* what; std::function<void(Rig&)> set; const char* reason; bool called; };
    const std::vector<Veto> vetoes = {
        {"no _img_v1 entry", [](Rig& g) { g.e.has_img = false; }, "no_img_v1", false},
        {"--image-mtp 0", [](Rig& g) { g.e.image_mtp = false; }, "image_mtp_off", false},
        {"api 1", [](Rig& g) { g.e.api = 1; }, "img_v1_api", false},
        {"unreadable rows", [](Rig& g) { g.rows_ok = false; }, "images_unreadable", false},
        {"NaN row", [](Rig& g) { g.images.rows[5] = std::numeric_limits<float>::quiet_NaN(); }, "images_nonfinite", true},
        {"Inf row", [](Rig& g) { g.images.rows[4096 * 3 + 7] = std::numeric_limits<float>::infinity(); }, "images_nonfinite", true},
        {"unsorted", [](Rig& g) { std::swap(g.images.positions[1], g.images.positions[2]); }, "images_order", true},
        {"duplicate", [](Rig& g) { g.images.positions[2] = g.images.positions[1]; }, "images_order", true},
        {"out of range", [](Rig& g) { g.images.positions[3] = 80; }, "images_range", true},
        {"mis-shaped", [](Rig& g) { g.images.rows.resize(4 * 4096 - 1); }, "images_shape", true},
        {"no rows", [](Rig& g) { g.images.positions.clear(); g.images.rows.clear(); }, "images_empty", true},
    };
    for (const Veto& v : vetoes) {
        {   // Option A on: the text prefix through the DLL, then prefill_images_from(split)
            Rig g(cfg, true, true);
            v.set(g);
            const RunOut o = run_one(g, req, go);
            check(g.full_asked == 1 && g.e.full_calls == (v.called ? 1 : 0) && g.e.full_dll_calls == 0,
                  std::string(v.what) + ": refused before the DLL");
            check(g.vision_asked == 1 && g.e.fast_calls == 1 && g.e.fast_ns == std::vector<int>({SPLIT}),
                  std::string(v.what) + ": Option A takes the text prefix");
            check(g.e.img_calls.size() == 1 && g.e.img_calls[0].begin == size_t(SPLIT), std::string(v.what) + ": then from split");
            check(o.tokens == off_tokens && g.e.resets == 1, std::string(v.what) + ": OFF tokens, only the new-prompt reset");
            check(has(o.info, std::string("reason=") + v.reason), std::string(v.what) + ": reason " + v.reason + ": " + o.info);
            if (v.called)
                check(has(o.info, "INFO fast_prefill_request route=refused fallback=1 n=80 ") &&
                          has(o.info, " detail=image_rows vision_full=1 image_rows="),
                      std::string(v.what) + ": the refused request line: " + o.info);
            else
                check(has(o.info, "INFO fast_prefill_route use=0 restart=0 reason=") && !has(o.info, "fast_prefill_request route=refused"),
                      std::string(v.what) + ": vetoed in decide, nothing called");
        }
        {   // Option A off: the current path (the golden trace)
            FastRouteConfig c = cfg; c.vision_prefix = false;
            Rig g(c, true, false);
            v.set(g);
            const RunOut o = run_one(g, req, go);
            check(o.trace.size() > 0 && o.tokens == off_tokens && g.e.img_calls.size() == 1 && g.e.img_calls[0].begin == 0 &&
                      g.e.fast_calls == 0 && g.e.full_dll_calls == 0,
                  std::string(v.what) + " (no Option A): the current path from 0");
            check(has(o.trace, "PP 16 80\n") && has(o.trace, "PP 80 80\n"), std::string(v.what) + " (no Option A): PP: " + o.trace);
        }
    }
    // 4. the rule: below_min -> Option A over its own min (40 >= 32) ; both below -> the current path
    {
        FastRouteConfig c = cfg; c.min_tokens = 64;    // B1 n = 80 >= 64 but Option A n = 40 < 64
        c.min_tokens = 100;                            // both below
        Rig g(c, true, true);
        const RunOut o = run_one(g, req, go);
        check(g.e.full_calls == 0 && g.e.fast_calls == 0 && o.trace == golden, "below_min (both): the current path");
        check(has(o.info, "reason=below_min n=80 begin=0 ") && has(o.info, " vision_full=1 total=80"), "below_min: B1 line");
        check(has(o.info, "reason=below_min n=40 begin=0 ") && has(o.info, " vision_split=40 total=80"), "below_min: Option A line");
    }
    // 5. failed after the lend -> reset, the current path from 0 (not Option A), the breaker counts it
    {
        FastRouteConfig c = cfg; c.fail_limit = 1;
        Rig g(c, true, true);
        g.e.full_route = "failed";
        const RunOut o = run_one(g, req, go);
        check(g.e.full_dll_calls == 1 && g.e.fast_calls == 0 && g.vision_asked == 0, "failed: Option A not tried");
        check(g.e.img_calls.size() == 1 && g.e.img_calls[0].begin == 0 && o.tokens == off_tokens, "failed: prefill_images from 0");
        check(g.e.resets >= 1, "failed: the sequence was reset");
        check(has(o.info, "INFO fast_prefill_request route=failed fallback=1 n=80 "), "failed: request line: " + o.info);
        check(g.d->consecutive_failures() == 1 && g.d->breaker_open(), "failed: the breaker counts it (limit 1: open)");
        // the next new conversation: breaker open -> B1 refused in decide -> Option A
        Request other = req;
        other.ids[0] = 9;
        const RunOut o2 = run_one(g, other, go);
        // the breaker is the driver's (shared with Option A): both answer breaker_open, the current path
        check(g.e.full_dll_calls == 1 && g.e.fast_calls == 0 && has(o2.info, "reason=breaker_open n=80") &&
                  has(o2.info, "reason=breaker_open n=40") && g.e.img_calls.back().begin == 0,
              "breaker open: B1 and Option A not called: " + o2.info);
    }
    // 6. cancelled -> cancel
    {
        Rig g(cfg, true, true);
        std::atomic<bool> stop{false};
        g.e.full_route = "cancelled";
        const RunOut o = run_one(g, req, stop);
        check(o.finish == "cancel" && o.tokens.empty() && g.e.img_calls.empty(), "cancelled: cancel, no prompt step");
    }
    // 7. broken -> the request throws (ERR), the sequence reset
    {
        Rig g(cfg, true, true);
        g.e.full_route = "broken";
        bool threw = false;
        try { (void) run_one(g, req, go); } catch (const std::runtime_error&) { threw = true; }
        check(threw, "broken: the request throws");
    }
    // 8. DLL refusal (route refused, nothing changed) -> 4 -> Option A; a refused cut -> 1 -> the current path
    {
        Rig g(cfg, true, true);
        g.e.full_route = "refused";
        const RunOut o = run_one(g, req, go);
        check(g.e.full_dll_calls == 1 && g.e.fast_calls == 1 && g.e.img_calls[0].begin == size_t(SPLIT), "DLL refused: Option A");
        Rig h(cfg, true, true);
        h.e.full_route = "refused"; h.e.refused_reason = "cut_short";
        const RunOut o2 = run_one(h, req, go);
        check(h.e.fast_calls == 0 && h.e.img_calls.size() == 1 && h.e.img_calls[0].begin == 0, "refused cut: the current path");
        (void) o; (void) o2;
    }
    // 9. a reused prefix: restart (keep until taken) - refused keeps it, taken drops it
    {
        FastRouteConfig c = cfg; c.restart = true; c.restart_keep = true; c.vision_prefix = false;
        Rig g(c, true, false, true);
        g.e.has_img = false;                           // the first request takes the current path
        const RunOut o = run_one(g, req, go);
        Request next = req;
        next.ids.push_back(o.tokens[0]); next.ids.push_back(o.tokens[1]);
        for (int i = 0; i < 30; ++i) next.ids.push_back(i % 16);
        g.e.has_img = true; g.e.full_route = "refused";
        const RunOut o2 = run_one(g, next, go);
        check(o2.r.reused == size_t(N + 2) && g.e.full_dll_calls == 1 && g.e.img_calls.back().begin == size_t(N + 2),
              "restart refused: the reused prefix kept, prefill_images_from(reused)");
        g.e.full_route = "fast";
        Request third = next;
        third.ids.push_back(o2.tokens[0]); third.ids.push_back(o2.tokens[1]);
        for (int i = 0; i < 20; ++i) third.ids.push_back(i % 16);
        const size_t calls = g.e.img_calls.size();
        const RunOut o3 = run_one(g, third, go);
        check(o3.r.reused == 0 && o3.r.image_reused_spans == 0 && o3.r.prompt_reuse_reason == "fast_restart" &&
                  g.e.full_dll_calls == 2 && g.e.img_calls.size() == calls && g.e.position() == int64_t(third.ids.size() + 2),
              "restart taken: the prefix dropped, the whole prompt imported: " + o3.r.prompt_reuse_reason);
    }
    // 10. the driver alone: text decide unchanged; decide_vision_full answers; run_vision_full mapping
    {
        FakeEngine e;
        Trace t;
        Driver d(e, cfg, [&](const std::string& s) { t.line(s); });
        std::vector<int32_t> ids(80, 3);
        (void) d.decide(ids, 0, false);
        check(!has(t.str(), "vision_full") && !has(t.str(), "vision_split"), "text decide: no vision keys");
        check(d.decide_vision_full(ids, 0) == 1, "decide_vision_full: fast from 0");
        check(d.decide_vision_full(ids, 10) == 0 && has(t.str(), "reason=continued n=80 begin=10 "), "decide_vision_full: continued");
        check(d.decide_vision_full(ids, 80) == 0 && has(t.str(), "reason=nothing_to_read"), "decide_vision_full: nothing_to_read");
        e.on = false;
        check(d.decide_vision_full(ids, 0) == 0 && has(t.str(), "use=0 restart=0 reason=off n=80"), "decide_vision_full: off");
        e.on = true;
        Images im;
        im.positions = {1, 2};
        im.rows.assign(2 * 4096, 1.0f);
        std::vector<float> lg; Stats st; std::string err;
        check(d.run_vision_full(ids, im, lg, st, err, go, {}) == 0 && e.vision, "run_vision_full: 0, an image state");
        e.full_route = "refused";
        check(d.run_vision_full(ids, im, lg, st, err, go, {}) == 4, "run_vision_full: refused -> 4 (no decide 3 needed)");
        e.refused_reason = "cut_short";
        check(d.run_vision_full(ids, im, lg, st, err, go, {}) == 1, "run_vision_full: refused cut -> 1");
        e.full_route = "failed";
        check(d.run_vision_full(ids, im, lg, st, err, go, {}) == 1 && d.consecutive_failures() == 1, "run_vision_full: failed -> 1");
        e.full_route = "cancelled";
        check(d.run_vision_full(ids, im, lg, st, err, go, {}) == 2 && d.cancels() == 1, "run_vision_full: cancelled -> 2");
        // fast_detail_token's B1 rows (fast_lend_plan.hpp)
        check(std::string(fast_detail_token("dll_rc_2", "PREFIX_IMAGE_ORDER: positions")) == "image_rows" &&
                  std::string(fast_detail_token("images_nonfinite", "")) == "image_rows" &&
                  std::string(fast_detail_token("no_img_v1", "")) == "img_v1" &&
                  std::string(fast_detail_token("image_mtp_off", "")) == "img_v1" &&
                  std::string(fast_detail_token("dll_rc_2", "token ID range")) == "token_range",
              "fast_detail_token: image_rows / img_v1, the text tokens unchanged");
    }
    std::printf("fast_vision_full_test: %d checks, %d failed\n", g_checks, g_fail);
    if (g_fail) return 1;
    std::printf("fast_vision_full_test: %d checks OK\n", g_checks);
    return 0;
}
