// src/glm/fast_prefill_calib.hpp - GLMNEXT-83 WP3 (PMO_DESIGN_PLAN w278 sec.3.3): the serve's opt-in self-calibration of
// the fast prefill time estimate (--fast-prefill-calib 1) and of the current path's prefill speed.  A plain value class
// over numbers so a host test can walk every rule; serve_fast_prefill.hpp's FastPromptDriver owns one.  Header only, no
// CUDA, no Windows headers, no I/O (line() only formats).
//
//   est_raw(n, p)  the engine's formula, unchanged (fast_lend_plan.hpp fast_prefill_estimate_s: 7.4 p + 0.342e-3 n + 1.5)
//   bucket b       clamp(p, 1, 4): one coefficient k[b] per pass count (the 2nd pass on is heavier than the formula)
//   est_fast       k[b] * est_raw                       - the route decision (with the margin) and the INFO est_s
//   est_tick       est_fast * 1.10 + (cold ? 6.5 s : 0) - the progress ticker only; cold never enters the decision
//   fast update    route fast only; skipped: the process's first fast call (cold), r = (ms / 1000) / est_raw outside
//                  [0.5, 2.0] (counted as an outlier).  k[b] <- clamp((1 - a) k[b] + a r, 0.6, 1.8), a = 0.2
//   current update text, no fast attempt, not cancelled, todo >= 4096, base_tps > 0; tps_obs outside
//                  [tps_cur / 4, tps_cur * 4] is an outlier.  tps_cur <- clamp((1 - a) tps_cur + a tps_obs, 100, 5000)
//
// Nothing is stored across processes: every process starts from est_scale / base_tps.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::glm::serve {

inline constexpr double kFastCalibAlpha = 0.2;                 ///< EMA weight (about the last 5 calls)
inline constexpr double kFastCalibKMin = 0.6, kFastCalibKMax = 1.8;
inline constexpr double kFastCalibRatioMin = 0.5, kFastCalibRatioMax = 2.0;   ///< fast r outside: an outlier
inline constexpr double kFastCalibTickScale = 1.10;            ///< the ticker's head room over est_fast
inline constexpr double kFastCalibColdS = 6.5;                 ///< the first fast call's extra (DLL prepare_layer + head)
inline constexpr double kFastCalibTpsMin = 100.0, kFastCalibTpsMax = 5000.0;
inline constexpr int64_t kFastCalibTpsMinTodo = 4096;          ///< current-path samples shorter than this are skipped
inline constexpr double kFastCalibTpsOutlierFactor = 4.0;
inline constexpr int kFastCalibBuckets = 4;

/// 1..4: the pass-count bucket (0 or negative passes count as 1, 4 and more as 4).
inline int fast_calib_bucket(int passes) { return std::clamp(passes, 1, kFastCalibBuckets); }

/// What one observation did (INFO fast_prefill_request calib=<name>).
enum class FastCalibUpdate { Upd, Cold, Outlier, Skip };
inline const char* fast_calib_update_name(FastCalibUpdate u) {
    switch (u) {
    case FastCalibUpdate::Upd: return "upd";
    case FastCalibUpdate::Cold: return "cold";
    case FastCalibUpdate::Outlier: return "outlier";
    case FastCalibUpdate::Skip: return "skip";
    }
    return "skip";
}

class FastPrefillCalib {
public:
    /// est_scale: every k[b]'s start (--fast-prefill-est-scale); base_tps: tps_cur's start (--fast-prefill-base-tps,
    /// 0 = no comparison: the current-path side never updates).  Non-finite or non-positive values fall back safely.
    explicit FastPrefillCalib(double est_scale = 1.0, double base_tps = 1000.0)
        : base_tps_(std::isfinite(base_tps) && base_tps > 0.0 ? base_tps : 0.0), tps_(base_tps_) {
        const double init_k = std::isfinite(est_scale) && est_scale > 0.0 ? est_scale : 1.0;
        for (double& k : k_) k = init_k;
    }

    double k(int passes) const { return k_[fast_calib_bucket(passes) - 1]; }
    int updates(int passes) const { return n_[fast_calib_bucket(passes) - 1]; }
    double tps_cur() const { return tps_; }
    int tps_updates() const { return tps_n_; }
    int outliers() const { return outliers_; }
    /// true until the first fast call that ended route fast (that call itself is the cold one)
    bool cold() const { return !warm_; }

    double est_fast(double est_raw, int passes) const { return k(passes) * est_raw; }
    /// the progress ticker's time: est_fast with head room, plus the cold extra on the process's first fast call
    double est_tick(double est_raw, int passes) const {
        return est_fast(est_raw, passes) * kFastCalibTickScale + (cold() ? kFastCalibColdS : 0.0);
    }

    /// One Engine::fast_prefill call ended.  fast_ok: route fast (imported); ms: the call's wall time (the INFO ms);
    /// est_raw: the engine's raw estimate for the call (the plan's est_s); passes: the plan's pass count.
    FastCalibUpdate observe_fast(bool fast_ok, double ms, double est_raw, int passes) {
        if (!fast_ok) return FastCalibUpdate::Skip;
        if (!warm_) { warm_ = true; return FastCalibUpdate::Cold; }
        if (!std::isfinite(est_raw) || !(est_raw > 0) || !std::isfinite(ms) || !(ms >= 0)) return FastCalibUpdate::Skip;
        const double r = (ms / 1000.0) / est_raw;
        if (!std::isfinite(r)) return FastCalibUpdate::Skip;
        if (!(r >= kFastCalibRatioMin && r <= kFastCalibRatioMax)) { ++outliers_; return FastCalibUpdate::Outlier; }
        const int b = fast_calib_bucket(passes) - 1;
        k_[b] = std::clamp((1.0 - kFastCalibAlpha) * k_[b] + kFastCalibAlpha * r, kFastCalibKMin, kFastCalibKMax);
        ++n_[b];
        return FastCalibUpdate::Upd;
    }

    /// One request's prompt was read on the current path.  todo: tokens newly read; prefill_only_ms: the prompt time
    /// without the prompt-end snapshot's save / restore; tried_fast: the request called Engine::fast_prefill.
    FastCalibUpdate observe_current(int64_t todo_tokens, double prefill_only_ms, bool has_image, bool tried_fast,
                                    bool cancelled) {
        if (!std::isfinite(base_tps_) || !(base_tps_ > 0) || !std::isfinite(tps_) || !(tps_ > 0) ||
            has_image || tried_fast || cancelled || todo_tokens < kFastCalibTpsMinTodo ||
            !std::isfinite(prefill_only_ms) || !(prefill_only_ms > 0))
            return FastCalibUpdate::Skip;
        const double sec = prefill_only_ms / 1000.0;
        if (!std::isfinite(sec) || !(sec > 0)) return FastCalibUpdate::Skip;
        const double obs = double(todo_tokens) / sec;
        if (!std::isfinite(obs)) return FastCalibUpdate::Skip;
        if (!(obs >= tps_ / kFastCalibTpsOutlierFactor && obs <= tps_ * kFastCalibTpsOutlierFactor)) {
            ++outliers_;
            return FastCalibUpdate::Outlier;
        }
        tps_ = std::clamp((1.0 - kFastCalibAlpha) * tps_ + kFastCalibAlpha * obs, kFastCalibTpsMin, kFastCalibTpsMax);
        ++tps_n_;
        return FastCalibUpdate::Upd;
    }

    /// The stderr line printed when a value changed (the serve prints it, this class does no I/O).
    std::string line() const {
        char s[320];
        std::snprintf(s, sizeof s,
                      "INFO fast_prefill_calib k1=%.3f k2=%.3f k3=%.3f k4=%.3f n1=%d n2=%d n3=%d n4=%d tps_cur=%.1f "
                      "tps_n=%d outliers=%d",
                      k_[0], k_[1], k_[2], k_[3], n_[0], n_[1], n_[2], n_[3], tps_, tps_n_, outliers_);
        return s;
    }

private:
    double k_[kFastCalibBuckets] = {1.0, 1.0, 1.0, 1.0};
    int n_[kFastCalibBuckets] = {0, 0, 0, 0};
    double base_tps_;
    double tps_;
    int tps_n_ = 0, outliers_ = 0;
    bool warm_ = false;
};

}  // namespace strata::glm::serve
