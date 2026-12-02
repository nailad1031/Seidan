// src/glm/serve_fast_prefill.hpp - GLMNEXT-26 gamma0 C3: the serve side of the fast prefill DLL (opt-in,
// --fast-prefill-dll).  Sequence's two hooks (serve_protocol.hpp fast_prompt_decide / fast_prompt) are bound to a
// FastPromptDriver only when the DLL was given; without it nothing here is constructed, called or printed.
// Templated on the engine so the host test drives it with a fake engine (no CUDA, no model, no DLL).
//
// Per text request (Sequence decides it is a long prompt, todo > short_max):
//   decide(req, begin)  fast_prefill_route() over Engine::fast_prefill_plan(n) -> 0 current path / 1 fast from 0 /
//                       2 restart from 0 (opt-in R2, --fast-prefill-restart 1) / 3 restart from 0 keeping the reused
//                       prefix until the engine takes the call (GLMNEXT-83 N5, --fast-prefill-restart 2: restart_keep).
//                       One INFO fast_prefill_route line.
//   run(...)            Engine::fast_prefill for the whole prompt, with a progress ticker (PP lines once a second from
//                       the time estimate, never reaching n) while the DLL runs; one INFO fast_prefill_request line.
//                       0 imported / 1 fall back (Sequence resets and takes the current path) / 2 cancelled /
//                       4 refused before anything changed (only after decide 3, N5: Sequence keeps the reused prefix and
//                       goes on from it; a refused cut - reason cut_* - comes after the lend changed things: 1).
//                       A "broken" engine (no drain proof, an exception) throws: the request ends with ERR, as a failed
//                       prefill does today.
// GLMNEXT-83 WP3 (all opt-in, FastRouteConfig; the defaults print and decide byte for byte as R6):
//   calib 1        FastPrefillCalib (fast_prefill_calib.hpp): the decision uses k[b] * est_raw * (1 + margin) against
//                  the calibrated tps_cur, the ticker est_tick; INFO lines get trailing keys; an INFO fast_prefill_calib
//                  line (the diag callback, default stderr) whenever a value changed.  observe_current() is the serve's
//                  report of a current-path prompt.  est_scale != 1 scales the estimate with calib 0 too (fixed).
//   fail_limit N   after N route=failed calls in a row (cancelled / refused / broken not counted) decide answers
//                  use=0 reason=breaker_open until the process ends; one route=fast call resets the count.
//   detail         FastPrefillInfo::detail (the engine's closed-vocabulary token, WP2): " detail=<token>" at the end of
//                  INFO fast_prefill_request only when not empty.
// GLMNEXT-85 Option A (opt-in, --fast-prefill-vision-prefix 1; decide / run above unchanged):
//   decide_vision / run_vision  the same rule and call over an image request's text prefix [0, split), split = its
//                  first image position; Sequence then reads [split, N) with the images on the current path
//                  (Engine::prefill_images_from).  Both INFO lines end with " vision_split=<split> total=<N>".
// GLMNEXT-85 Option B1 (opt-in, --fast-prefill-vision-full 1; every call above unchanged):
//   decide_vision_full / run_vision_full  the text rule over the whole image prompt [0, N), vetoed by
//                  Engine::fast_prefill_images_ready; Engine::fast_prefill_images with the rows.  run_vision_full answers 4
//                  for any refusal before anything changed (Sequence then tries Option A, else the current path).  The
//                  INFO lines end with " vision_full=1 total=<N>" / " vision_full=1 image_rows=<K>".
// GLMNEXT-32 Phase 2 (opt-in, --prefix-cache-auto-pin 1; every call above unchanged):
//   run_prefix(ids, B)  Engine::fast_prefill over the text prefix [0, B) after decide answered over [0, N): no second
//                  decide and no route INFO line; the plan for B is read with Engine::fast_prefill_plan (no side
//                  effects) and 5 is answered - nothing changed - when it cannot be used (Sequence then makes the
//                  ordinary run() call).  PP lines are of N; the request INFO line ends with " pin_split=<B> total=<N>".
//   decide_vision / run_vision with pin = true: Option A over [0, B) (split_eff = B); both lines end with " pin_split=1".
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "strata/glm/fast_prefill_types.hpp"
#include "fast_prefill_calib.hpp"
#include "fast_prefill_route.hpp"

namespace strata::glm::serve {

inline std::string fast_info_token(std::string s) {
    if (s.empty()) return "-";
    for (char& c : s) if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '=') c = '_';
    return s;
}

/// FastPromptDriver::set_on_quarantine's hook: a plain noexcept function (no capture, nothing allocated to hold it).
using QuarantineExit = void (*)() noexcept;
/// Engine::fast_quarantined() when the engine type has it (the serve's Engine), else false (test doubles without it).
template <class E>
auto fast_driver_quarantined_impl(const E& e, int) noexcept -> decltype(bool(e.fast_quarantined())) {
    return e.fast_quarantined();
}
template <class E>
bool fast_driver_quarantined_impl(const E&, long) noexcept { return false; }
template <class E>
bool fast_driver_quarantined(const E& e) noexcept { return fast_driver_quarantined_impl(e, 0); }

/// Calls progress(read, n) about once a second while alive; read follows elapsed / est_s and stops below n.
class FastProgressTicker {
public:
    FastProgressTicker(const std::function<void(size_t, size_t)>& progress, size_t n, double est_s, int period_ms = 1000)
        : progress_(progress), n_(n), est_s_(est_s > 0 ? est_s : 1.0), period_ms_(period_ms) {
        if (progress_ && n_ > 1) thread_ = std::thread([this] { loop(); });
    }
    ~FastProgressTicker() { stop(); }
    void stop() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            done_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }
    size_t ticks() const { return ticks_.load(); }
    FastProgressTicker(const FastProgressTicker&) = delete;
    FastProgressTicker& operator=(const FastProgressTicker&) = delete;

private:
    void loop() {
        const auto t0 = std::chrono::steady_clock::now();
        size_t last = 0;
        std::unique_lock<std::mutex> lock(mu_);
        while (!cv_.wait_for(lock, std::chrono::milliseconds(period_ms_), [this] { return done_; })) {
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double f = std::min(0.99, s / est_s_);
            size_t read = std::min(n_ - 1, size_t(double(n_) * f));
            if (read <= last) continue;
            last = read;
            lock.unlock();
            progress_(read, n_);
            ticks_.fetch_add(1);
            lock.lock();
        }
    }
    std::function<void(size_t, size_t)> progress_;
    size_t n_;
    double est_s_;
    int period_ms_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool done_ = false;
    std::atomic<size_t> ticks_{0};
    std::thread thread_;
};

template <class Engine, class Stats> class FastPromptDriver {
public:
    using Print = std::function<void(const std::string&)>;
    static constexpr size_t kRouteLineCap = 512, kRequestLineCap = 1536;   ///< the INFO lines' snprintf buffers
    /// print: the stdout INFO lines; diag: the INFO fast_prefill_calib line (calib 1 only; empty = stderr)
    FastPromptDriver(Engine& e, FastRouteConfig c, Print print, Print diag = {})
        : engine_(e), cfg_(c), print_(std::move(print)), diag_(std::move(diag)), calib_(c.est_scale, c.base_tps),
          calib_line_(calib_.line()) {}

    int decide(const std::vector<int32_t>& ids, size_t begin, bool has_image) {
        return decide_impl(ids, ids.size(), begin, has_image, false);
    }

    /// GLMNEXT-85 Option A (--fast-prefill-vision-prefix 1): the same rule for an image request's text prefix
    /// [0, split) (split = the first image position).  Both paths read [split, N) on the current path afterwards, so the
    /// comparison is fast(split) * (1 + margin) against (split - begin) / tps: fast_prefill_route over n = split.  The
    /// INFO line is the text one over n = split plus " vision_split=<split> total=<N>" at its end.
    int decide_vision(const std::vector<int32_t>& ids, size_t begin, size_t split, bool pin = false) {
        return decide_impl(ids, split > 0 && split < ids.size() ? split : 0, begin, false, kVisionPrefix, {}, pin);
    }

    /// GLMNEXT-85 Option B1 (--fast-prefill-vision-full 1): the text rule over the whole image prompt [0, N) (the DLL
    /// reads it with the rows injected), vetoed first by Engine::fast_prefill_images_ready (no _img_v1 entry, api != 2,
    /// --image-mtp 0: use=0 reason=<that token>, nothing is called).  rows_ok false (the rows could not be read):
    /// use=0 reason=images_unreadable.  The INFO line is the text one over n = N plus " vision_full=1 total=<N>".
    int decide_vision_full(const std::vector<int32_t>& ids, size_t begin, bool rows_ok = true) {
        std::string why;
        if (!rows_ok) why = "images_unreadable";
        else if (!engine_.fast_prefill_images_ready(&why) && why.empty()) why = "not_ready";
        return decide_impl(ids, ids.size(), begin, false, kVisionFull, why);
    }

private:
    enum Mode { kText = 0, kVisionPrefix = 1, kVisionFull = 2, kPinPrefix = 3 };
    int decide_impl(const std::vector<int32_t>& ids, size_t prefix, size_t begin, bool has_image, int mode,
                    const std::string& veto = {}, bool pin = false) {
        const bool vision = mode == kVisionPrefix;
        const int64_t n = int64_t(prefix);
        FastRoutePlan rp;
        const bool on = engine_.fast_prefill_on();
        if (on && !has_image && veto.empty() && n >= 1 && n <= int64_t(kFastMaxTotal)) {
            const FastPrefillPlan p = engine_.fast_prefill_plan(int(n));
            rp.ok = p.ok; rp.passes = int(p.passes.size()); rp.est_s = p.est_s; rp.reason = p.reason;
            rp.iq_chunk = p.iq_chunk; rp.kv_in_place = p.kv_in_place; rp.tier = p.tier;
            last_need_ = p.need;
            last_cap_ = p.lend_cap;
        } else {
            last_need_ = last_cap_ = 0;
        }
        // GLMNEXT-83 WP3: the estimate the decision uses.  calib 0 with est_scale 1 (the default): the plan's est_s
        // itself, the R6 comparison at base_tps with no margin.
        const double raw = rp.est_s;
        const double est = cfg_.calib || cfg_.est_scale != 1.0 ? calib_.est_fast(raw, rp.passes) : raw;
        const double tps = cfg_.calib ? calib_.tps_cur() : cfg_.base_tps;
        const double margin = cfg_.calib ? cfg_.calib_margin : 0.0;
        FastRoutePlan dp = rp;
        dp.est_s = est;
        FastRouteDecision d = fast_prefill_route(on, cfg_, n, int64_t(begin), has_image, dp, tps, margin);
        if (on && !veto.empty()) { d.use = false; d.restart = false; d.reason = veto.c_str(); }   // GLMNEXT-85 B1
        if (d.use && breaker_open()) { d.use = false; d.restart = false; d.reason = "breaker_open"; }
        last_raw_s_ = raw;
        last_est_s_ = est;
        last_passes_ = rp.passes;
        last_keep_ = d.use && d.restart && cfg_.restart_keep;
        char line[kRouteLineCap];
        std::snprintf(line, sizeof line,
                      "INFO fast_prefill_route use=%d restart=%d reason=%s n=%lld begin=%zu passes=%d est_s=%.1f "
                      "current_est_s=%.1f need_bytes=%llu lend_cap=%llu plan_reason=%s",
                      int(d.use), int(d.restart), d.reason, (long long) n, begin, rp.passes, est,
                      fast_route_current_s(n - int64_t(std::min<size_t>(begin, size_t(n))), tps),
                      (unsigned long long) last_need_, (unsigned long long) last_cap_,
                      fast_info_token(rp.ok ? std::string() : rp.reason).c_str());
        std::string out(line);
        if (cfg_.calib) {
            char x[160];
            std::snprintf(x, sizeof x, " est_raw_s=%.1f k_fast=%.3f tps_cur=%.1f margin=%.2f", raw,
                          calib_.k(rp.passes), tps, margin);
            out += x;
        }
        if (vision) {                                     // GLMNEXT-85: trailing keys (server.py keeps only its own)
            char x[96];
            std::snprintf(x, sizeof x, " vision_split=%lld total=%zu", (long long) n, ids.size());
            out += x;
            if (pin) out += " pin_split=1";               // GLMNEXT-32 Phase 2: split_eff = B (server.py ignores it)
        }
        if (mode == kVisionFull) {                        // GLMNEXT-85 B1: trailing keys (server.py keeps only its own)
            char x[64];
            std::snprintf(x, sizeof x, " vision_full=1 total=%zu", ids.size());
            out += x;
        }
        // Keep default Tier 0 (v2_default, iq_chunk=0, kv_in_place=0) INFO lines backward-compatible.
        const bool non_default_tier = (!rp.tier.empty() && rp.tier != "v2_default") || rp.iq_chunk != 0 || rp.kv_in_place;
        if (non_default_tier) {
            char x[128];
            std::snprintf(x, sizeof x, " tier=%s iq_chunk=%d kv_in_place=%d",
                          fast_info_token(rp.tier).c_str(), rp.iq_chunk, int(rp.kv_in_place));
            out += x;
        }
        if (print_) print_(out);
        return !d.use ? 0 : !d.restart ? 1 : last_keep_ ? 3 : 2;
    }

public:
    int run(const std::vector<int32_t>& ids, std::vector<float>& logits, Stats& st, std::string& err,
            const std::atomic<bool>& stop, const std::function<void(size_t, size_t)>& progress) {
        return run_impl(ids, ids.size(), kText, 0, text_call(ids, stop), logits, st, err, stop, progress);
    }

    /// GLMNEXT-85 Option A: Engine::fast_prefill over the text prefix [0, split) only (the caller reads [split, N) on
    /// the current path).  Progress: PP read < split of N while the DLL runs, then PP split N once imported - the same
    /// monotonic line the client sees for a whole prompt.  Return values as run(); the request INFO line is run()'s over
    /// n = split plus " vision_split=<split> total=<N>".
    int run_vision(const std::vector<int32_t>& ids, size_t split, std::vector<float>& logits, Stats& st, std::string& err,
                   const std::atomic<bool>& stop, const std::function<void(size_t, size_t)>& progress, bool pin = false) {
        if (split < 1 || split >= ids.size()) throw std::invalid_argument("fast prefill: invalid vision split");
        return run_impl(ids, split, kVisionPrefix, 0, text_call(ids, stop), logits, st, err, stop, progress, pin);
    }

    /// GLMNEXT-32 Phase 2 (auto-pin): Engine::fast_prefill over the text prefix [0, B) of a text request after decide
    /// took the fast route for [0, N).  decide is not called again (no second route line); the plan for n = B comes from
    /// Engine::fast_prefill_plan (a query without side effects).  5: the plan cannot be used (not ok, no pass, more passes
    /// than --fast-prefill-max-passes, above --fast-prefill-max), nothing changed - the caller makes the ordinary run().
    /// Otherwise the answers of run() (4 only after decide 3); the ticker and the calibration use the plan for B.
    int run_prefix(const std::vector<int32_t>& ids, size_t B, std::vector<float>& logits, Stats& st, std::string& err,
                   const std::atomic<bool>& stop, const std::function<void(size_t, size_t)>& progress) {
        if (B < 1 || B >= ids.size()) throw std::invalid_argument("fast prefill: invalid pin split");
        if (!engine_.fast_prefill_on() || B > size_t(kFastMaxTotal) || B > size_t(std::max(cfg_.max_tokens, 0))) return 5;
        const FastPrefillPlan p = engine_.fast_prefill_plan(int(B));
        const int passes = int(p.passes.size());
        if (!p.ok || passes < 1 || passes > cfg_.max_passes) return 5;
        last_raw_s_ = p.est_s;
        last_est_s_ = cfg_.calib || cfg_.est_scale != 1.0 ? calib_.est_fast(p.est_s, passes) : p.est_s;
        last_passes_ = passes;
        last_need_ = p.need;
        last_cap_ = p.lend_cap;
        return run_impl(ids, B, kPinPrefix, 0, text_call(ids, stop), logits, st, err, stop, progress);
    }

    /// GLMNEXT-85 Option B1: Engine::fast_prefill_images over the whole image prompt [0, N) with `images` (absolute
    /// positions, F32 rows).  0 imported (an image sequence at N) / 1 fall back after the engine changed things (failed,
    /// or a refused cut: Sequence resets and takes the current path) / 2 cancelled / 4 refused before anything changed
    /// (Sequence keeps its state and tries Option A, else the current path).  A broken engine throws (as run()).
    /// Progress as run(); the request INFO line is run()'s plus " vision_full=1 image_rows=<K>".
    /// Images: ImageEmbeddings (engine.hpp; a template so this header stays free of the engine's headers).
    template <class Images>
    int run_vision_full(const std::vector<int32_t>& ids, const Images& images, std::vector<float>& logits,
                        Stats& st, std::string& err, const std::atomic<bool>& stop,
                        const std::function<void(size_t, size_t)>& progress) {
        auto call = [this, &ids, &images, &stop](int n, std::vector<float>& lg, Stats& s, std::string& e, FastPrefillInfo& i) {
            return engine_.fast_prefill_images(ids.data(), n, images, lg, &s, e, &stop, &i);
        };
        return run_impl(ids, ids.size(), kVisionFull, images.positions.size(), call, logits, st, err, stop, progress);
    }

private:
    /// Engine::fast_prefill over [0, n) (the text and the Option A calls)
    struct TextCall {
        FastPromptDriver* d;
        const std::vector<int32_t>* ids;
        const std::atomic<bool>* stop;
        bool operator()(int n, std::vector<float>& lg, Stats& s, std::string& e, FastPrefillInfo& i) const {
            return d->engine_.fast_prefill(ids->data(), n, lg, &s, e, stop, &i);
        }
    };
    TextCall text_call(const std::vector<int32_t>& ids, const std::atomic<bool>& stop) { return TextCall{this, &ids, &stop}; }
    template <class Call>
    int run_impl(const std::vector<int32_t>& ids, size_t prefix, int mode, size_t image_rows, Call call,
                 std::vector<float>& logits, Stats& st, std::string& err, const std::atomic<bool>& /*stop: in call*/,
                 const std::function<void(size_t, size_t)>& progress, bool pin = false) {
        const bool vision = mode == kVisionPrefix;
        const bool full = mode == kVisionFull;
        const bool pin_prefix = mode == kPinPrefix;
        const bool partial = vision || pin_prefix;        // GLMNEXT-32 (B1-4): PP is read (< prefix) of the whole N
        const int n = int(prefix);
        const size_t total = ids.size();
        FastPrefillInfo info;
        const bool calib = cfg_.calib;
        const bool cold = calib && calib_.cold();
        const double tick_s = calib ? calib_.est_tick(last_raw_s_, last_passes_) : last_est_s_;
        const auto t0 = std::chrono::steady_clock::now();
        bool ok = false;
        {
            // GLMNEXT-85: the vision prefix reports read (< split) of the whole prompt's total (GLMNEXT-32: the pin prefix too)
            std::function<void(size_t, size_t)> of_total;
            if (partial && progress) of_total = [&progress, total](size_t read, size_t) { progress(read, total); };
            FastProgressTicker ticker(partial ? of_total : progress, size_t(n), tick_s);
            try {
                ok = call(n, logits, st, err, info);      // fast_prefill, or (B1) fast_prefill_images
            } catch (...) {
                quarantine_exit_if();                     // no drain proof: ends here, no allocation
                throw;
            }
            ticker.stop();
        }
        // From here to the return every step may allocate (the route, the INFO line, print_, the ERR text): with the
        // engine quarantined, an exception from any of them ends the process through the fixed-text exit instead of
        // unwinding into the request loop.  A quarantine is always reported as route broken (out 3).
        try {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const std::string& route = info.route.empty() ? std::string(ok ? "fast" : "refused") : info.route;
            int out = 1;
            if (ok && route == "fast") out = 0;
            else if (route == "cancelled") out = 2;
            else if (route == "broken") out = 3;
            // GLMNEXT-83 N5 (after decide 3 only): "refused" returns before the lend changed anything (engine.cu 7029-7075,
            // fast_lend_sequence's check) - except a refused cut (reason cut_*), which comes after el_update / drain / pf_clear
            // GLMNEXT-85 B1: the same for every refused image call (the caller then tries Option A / the current path)
            else if ((last_keep_ || full) && route == "refused" && info.reason.rfind("cut_", 0) != 0) out = 4;
            if (fast_driver_quarantined(engine_)) out = 3;    // whatever the route says
            if (out == 2) ++cancels_;                         // W229 (W215 Part B): counters only, no output here
            for (uint64_t f : {uint64_t(info.free_before_call), uint64_t(info.free_after_call)})
                if (f && (!min_free_call_ || f < min_free_call_)) min_free_call_ = f;
            if (route == "failed") ++fails_in_row_;           // GLMNEXT-83 breaker: cancelled / refused / broken not counted
            else if (out == 0) fails_in_row_ = 0;
            const FastCalibUpdate cu =
                calib ? calib_.observe_fast(out == 0, ms, last_raw_s_, last_passes_) : FastCalibUpdate::Skip;
            char line[kRequestLineCap];                       // W157: +3 keys; GLMNEXT-83: 1024 -> 1536 for the tail keys
            int len = std::snprintf(line, sizeof line,
                          "INFO fast_prefill_request route=%s fallback=%d n=%d passes=%d est_s=%.1f ms=%.1f dll_ms=%.1f "
                          "convert_ms=%.1f import_ms=%.1f warm_ms=%.1f lend_bytes=%llu free_before_call=%llu "
                          "free_after_call=%llu free_before_open=%llu free_after_open=%llu reason=%s "
                          "warm_fix=%d warm_evicted=%llu mtp_stale=%llu",
                          fast_info_token(route).c_str(), int(out == 1 || out == 4), n, info.passes, last_est_s_, ms,
                          info.dll_ms, info.convert_ms, info.import_ms, info.warm_ms, (unsigned long long) info.lend_bytes,
                          (unsigned long long) info.free_before_call, (unsigned long long) info.free_after_call,
                          (unsigned long long) info.free_before, (unsigned long long) info.free_after_open,
                          fast_info_token(info.reason).c_str(), info.warm_fix,
                          (unsigned long long) info.warm_evicted, (unsigned long long) info.mtp_stale);
            auto tail = [&](const char* fmt, auto... a) {     // append inside the buffer (a cut line stays a cut line)
                if (len < 0 || size_t(len) >= sizeof line) return;
                const int m = std::snprintf(line + len, sizeof line - size_t(len), fmt, a...);
                len = m < 0 ? -1 : len + m;
            };
            if (!info.detail.empty()) tail(" detail=%s", fast_info_token(info.detail).c_str());
            if (calib) tail(" est_raw_s=%.1f cold=%d calib=%s", last_raw_s_, int(cold), fast_calib_update_name(cu));
            if (vision) tail(" vision_split=%d total=%zu", n, total);   // GLMNEXT-85 (vision prefix only)
            if (vision && pin) tail("%s", " pin_split=1");          // GLMNEXT-32 Phase 2: Option A at split_eff = B
            if (pin_prefix) tail(" pin_split=%d total=%zu", n, total);   // GLMNEXT-32 Phase 2 (text prefix [0, B))
            if (full) tail(" vision_full=1 image_rows=%zu", image_rows);   // GLMNEXT-85 B1 (whole image prompt only)
            // Keep default Tier 0 (v2_default, iq_chunk=0, kv_in_place=0) INFO lines backward-compatible.
            const bool non_default_tier = (!info.tier.empty() && info.tier != "v2_default") || info.iq_chunk != 0 || info.kv_in_place;
            if (non_default_tier)
                tail(" tier=%s iq_chunk=%d kv_in_place=%d",
                     fast_info_token(info.tier).c_str(), info.iq_chunk, int(info.kv_in_place));
            if (print_) print_(line);
            if (calib) print_calib_if_changed();
            if (out == 3) {
                const std::string msg = err.empty() ? std::string("fast prefill: engine broken") : err;
                if (on_broken_) on_broken_(msg);              // the request is still alive up the stack (the serve's exit)
                throw std::runtime_error(msg);
            }
            if (out == 0 && progress) progress(size_t(n), partial ? total : size_t(n));
            return out;
        } catch (...) {
            quarantine_exit_if();
            throw;
        }
    }

public:

    /// GLMNEXT-83 WP3: the serve's report of a request whose prompt was read on the current path (calib 1 only;
    /// calib 0: nothing).  See FastPrefillCalib::observe_current.
    FastCalibUpdate observe_current(int64_t todo_tokens, double prefill_only_ms, bool has_image, bool tried_fast,
                                    bool cancelled) {
        if (!cfg_.calib) return FastCalibUpdate::Skip;
        const FastCalibUpdate u = calib_.observe_current(todo_tokens, prefill_only_ms, has_image, tried_fast, cancelled);
        print_calib_if_changed();
        return u;
    }
    const FastPrefillCalib& calib() const { return calib_; }
    /// GLMNEXT-83 breaker (fail_limit > 0): route=failed calls in a row; open = decide never takes the fast path
    int consecutive_failures() const noexcept { return fails_in_row_; }
    bool breaker_open() const noexcept { return cfg_.fail_limit > 0 && fails_in_row_ >= cfg_.fail_limit; }
    const FastRouteConfig& config() const { return cfg_; }
    /// W229 (W215 Part B, serve's opt-in INFO proc_health): fast prefills that ended cancelled; the smallest nonzero
    /// free VRAM (bytes) a call reported before / after the DLL (0: none yet)
    uint64_t cancels() const noexcept { return cancels_; }
    uint64_t min_free_call() const noexcept { return min_free_call_; }
    /// Called with the error text right before a "broken" call throws, while the request (its ids, its images) is
    /// still alive up the stack: the serve's fast_quarantine_exit_code.  Empty (the default): nothing, the throw as before.
    void set_on_broken(Print f) { on_broken_ = std::move(f); }
    /// Called (noexcept, no argument, stored as a plain pointer) when the engine is quarantined and an exception left
    /// the fast call or the steps after it (a std::bad_alloc while copying the route, formatting INFO, printing or
    /// building the ERR text): the serve's fast_quarantine_exit_fixed_err, which writes a fixed ERR line and calls
    /// std::_Exit without allocating.  nullptr (the default): the exception goes on as before.
    void set_on_quarantine(QuarantineExit f) noexcept { on_quarantine_ = f; }

private:
    /// The engine is quarantined (no drain proof) and an exit is set: it runs (and does not come back in the serve).
    void quarantine_exit_if() noexcept {
        if (on_quarantine_ && fast_driver_quarantined(engine_)) on_quarantine_();
    }
    void print_calib_if_changed() {
        std::string l = calib_.line();
        if (l == calib_line_) return;
        calib_line_ = l;
        if (diag_) diag_(l);
        else std::fprintf(stderr, "%s\n", l.c_str());
    }
    Engine& engine_;
    FastRouteConfig cfg_;
    Print print_;
    Print diag_;                                          // GLMNEXT-83 WP3
    FastPrefillCalib calib_;
    std::string calib_line_;
    double last_est_s_ = 0;                               // the decision's estimate (R6: the plan's est_s)
    double last_raw_s_ = 0;                               // GLMNEXT-83: the plan's est_s (est_raw)
    int last_passes_ = 0;
    bool last_keep_ = false;                              // GLMNEXT-83 N5: the last decide answered 3
    int fails_in_row_ = 0;                                // GLMNEXT-83 breaker
    uint64_t last_need_ = 0, last_cap_ = 0;
    uint64_t cancels_ = 0, min_free_call_ = 0;            // W229
    Print on_broken_;                                     // set_on_broken (the serve: the quarantine exit)
    QuarantineExit on_quarantine_ = nullptr;              // set_on_quarantine (the serve: the fixed-text exit)
};

/// The serve's end after a fast prefill call without a drain proof (Engine::fast_quarantined).  The DLL's workers or
/// streams may still use the engine's memory, the expert arena's blobs and the request's buffers, so the process
/// must not run its usual teardown: message (the request's error, nullptr: none) becomes the ERR line the request loop
/// would print (CR / LF as spaces), stdout and stderr are flushed, and the exit code is returned - the serve then calls
/// std::_Exit with it at once: no destructor runs (neither ~Engine nor ~ExpertArena, no request buffer freed) and the
/// OS takes everything back; the launcher sees the ERR and the exit as it sees an engine that died in a fast prefill.
/// Not quarantined: 0, nothing written (the caller goes on: a broken call throws as before).  No allocation.
inline constexpr int kServeQuarantineExitCode = 3;
inline int fast_quarantine_exit_code(bool quarantined, const std::string* message, std::FILE* out, std::FILE* err) {
    if (!quarantined) return 0;
    if (message && out) {
        std::fputs("ERR ", out);
        for (char c : *message) std::fputc(c == '\n' || c == '\r' ? ' ' : c, out);
        std::fputc('\n', out);
    }
    if (out) std::fflush(out);
    if (err) {
        std::fputs("seidan-serve: fast prefill ended without a drain proof; exiting without the engine teardown\n", err);
        std::fflush(err);
    }
    return kServeQuarantineExitCode;
}

/// The fixed-text form, for the paths where even the message may not exist (an exception in flight, std::bad_alloc
/// included): with_err writes "ERR fast prefill: quarantined (no drain proof)" (the request's answer), then the same
/// stderr line and flushes.  Only fputs / fflush on fixed strings: no allocation, no exception.  Not quarantined: 0,
/// nothing written.  The text starts with "fast prefill", as the launcher's two ERR checks expect (an engine that can
/// no longer serve, and one the fast prefill made so): the same answer as the usual quarantine ERR.
inline constexpr const char* kServeQuarantineErrLine = "ERR fast prefill: quarantined (no drain proof)\n";
inline int fast_quarantine_exit_fixed(bool quarantined, bool with_err, std::FILE* out, std::FILE* err) noexcept {
    if (!quarantined) return 0;
    if (with_err && out) std::fputs(kServeQuarantineErrLine, out);
    if (out) std::fflush(out);
    if (err) {
        std::fputs("seidan-serve: fast prefill ended without a drain proof; exiting without the engine teardown\n", err);
        std::fflush(err);
    }
    return kServeQuarantineExitCode;
}
/// The serve's end on those paths: the fixed text on stdout / stderr, then std::_Exit (no destructor, no allocation).
[[noreturn]] inline void fast_quarantine_exit_now(bool with_err) noexcept {
    std::_Exit(fast_quarantine_exit_fixed(true, with_err, stdout, stderr));
}
/// FastPromptDriver::set_on_quarantine's argument in the serve (a request is being answered: the ERR line).
[[noreturn]] inline void fast_quarantine_exit_fixed_err() noexcept { fast_quarantine_exit_now(true); }

}  // namespace strata::glm::serve
