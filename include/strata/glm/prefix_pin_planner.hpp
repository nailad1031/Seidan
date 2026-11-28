// include/strata/glm/prefix_pin_planner.hpp - GLMNEXT-32 Phase 2: the shared-prefix boundary planner (auto-pin).
//
// Host-only, header-only (no CUDA, no Windows headers).  Keeps a short history of prompt sketches (64-token chained
// block hashes, prefix_cache.hpp) and, for a new request, proposes a boundary B to split its prefill at so that the
// state at B can be pinned in the RAM prefix cache:
//   - B_raw: the longest common prefix with a recent prompt of ANOTHER conversation (binary search over the chains);
//     a sketch the request contains as a whole (the same conversation's previous turn) is not evidence (own_history).
//   - snap: the position just after the last boundary token (<|im_end|> etc.) at or below B_raw, when it lies within
//     snap_window of B_raw and is >= min_tokens; else B_raw rounded down to `align`.  B <= B_raw <= N always.
//   - pin_first: with no evidence, the end of the first boundary-terminated block (the system block), when the prompt
//     has at least two boundary tokens and at least first_min_suffix tokens after it.
//   - an image request is clamped to its first image (only a text state can be exported).
// Hash collisions never produce a wrong answer: the pinned state is always computed from the request's own tokens.
// The sketches stay in process memory only (never logged, never exported); clear() drops them.
#pragma once

#include "strata/glm/prefix_cache.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::glm {

struct PrefixPinPlannerConfig {
    size_t min_tokens = 2048;             // --prefix-cache-pin-min-tokens (also the gain over the reused prefix)
    size_t min_gain = 2048;
    size_t align = 64;                    // --prefix-cache-pin-align (multiple of 64)
    size_t snap_window = 8192;            // --prefix-cache-pin-snap-window (0: no snap)
    size_t history = 16;                  // --prefix-cache-pin-history
    bool pin_first = true;                // --prefix-cache-pin-first
    size_t first_min_suffix = 32;         // --prefix-cache-pin-first-min-suffix
    std::vector<int32_t> boundary_ids;    // eog ids or --prefix-cache-pin-boundary-ids
};

/// The planner's answer for one request.  B == 0: no split (reason says why); promote_end: B would be N (no split,
/// promote the prompt-end entry instead).  reason is one word of the closed vocabulary (design sec. 4.2).
struct PinPlan {
    size_t B = 0;
    bool promote_end = false;
    PrefixPinOrigin origin = PrefixPinOrigin::None;
    const char* reason = "off";
    size_t lcp = 0;                       // B_raw (diagnostics)
};

class PrefixPinPlanner {
public:
    explicit PrefixPinPlanner(PrefixPinPlannerConfig c = PrefixPinPlannerConfig{}) : cfg_(std::move(c)) {
        if (cfg_.align < kPrefixBlockTokens) cfg_.align = kPrefixBlockTokens;
        cfg_.align -= cfg_.align % kPrefixBlockTokens;
    }

    const PrefixPinPlannerConfig& config() const noexcept { return cfg_; }
    size_t history_size() const noexcept { return hist_.size(); }
    void clear() noexcept { hist_.clear(); }

    bool is_boundary(int32_t t) const noexcept {
        return std::find(cfg_.boundary_ids.begin(), cfg_.boundary_ids.end(), t) != cfg_.boundary_ids.end();
    }

    /// Blocks two chains share from the start (monotone chains: binary search).
    static size_t common_blocks(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) noexcept {
        size_t lo = 0, hi = (std::min)(a.size(), b.size());  // the first lo blocks match; the answer lies in [lo, hi]
        while (lo < hi) {
            const size_t mid = lo + (hi - lo + 1) / 2;
            if (a[mid - 1] == b[mid - 1]) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    }

    /// ids: the request; first_image_begin: its first image position (ids.size() for a text request); image_ok: false
    /// for an image request that cannot be pinned (--image-prefix-reuse 0, rows unreadable); reused: the prefix the
    /// engine already holds; covered_pin_len: PrefixCache::longest_pinned_prefix for this request.  Pure (const).
    /// Order of the checks: evidence (lcp | first) -> image clamp -> min_tokens -> gain -> covered -> B == N (promote).
    PinPlan plan(const std::vector<int32_t>& ids, size_t first_image_begin, bool image_ok, size_t reused,
                 size_t covered_pin_len) const {
        PinPlan p;
        const size_t n = ids.size();
        if (n == 0) { p.reason = "short"; return p; }
        if (!image_ok) { p.reason = "image_no_reuse"; return p; }
        const size_t limit = (std::min)(first_image_begin, n);
        std::vector<uint64_t> cur;
        prefix_block_chain(ids.data(), n, cur);
        size_t b_raw = 0;
        bool saw_own = false;
        for (const auto& s : hist_) {
            const size_t lcp = common_blocks(cur, s.h) * kPrefixBlockTokens;
            const size_t full = (s.len / kPrefixBlockTokens) * kPrefixBlockTokens;
            if (lcp > 0 && lcp + kPrefixBlockTokens >= full) {   // X2: s lies inside this request (its own earlier turn)
                saw_own = true;
                continue;
            }
            b_raw = (std::max)(b_raw, lcp);
        }
        p.lcp = b_raw;
        size_t B = 0;
        bool clamped = false;
        if (b_raw > 0) {
            p.origin = PrefixPinOrigin::Lcp;
            size_t braw = b_raw;
            if (braw > limit) { braw = limit; clamped = true; }
            B = snap(ids, braw);
        } else if (cfg_.pin_first && !cfg_.boundary_ids.empty()) {
            // M2: the end of the first boundary-terminated block, only with a second boundary after it (a single-turn
            // prompt without a system block has one) and enough tokens after it.
            size_t first = 0, count = 0;
            for (size_t i = 0; i < n && count < 2; ++i) {
                if (is_boundary(ids[i])) {
                    if (count == 0) first = i + 1;
                    ++count;
                }
            }
            if (count < 2 || n - first < cfg_.first_min_suffix) {
                p.reason = saw_own ? "own_history" : "no_lcp";
                return p;
            }
            if (first > limit) { p.reason = "image_clamp"; return p; }
            p.origin = PrefixPinOrigin::First;
            B = first;
        } else {
            p.reason = saw_own ? "own_history" : "no_lcp";
            return p;
        }
        if (B < cfg_.min_tokens) { p.reason = clamped ? "image_clamp" : "short"; return p; }
        if (B < reused + cfg_.min_gain) { p.reason = "no_gain"; return p; }
        if (covered_pin_len > 0 && covered_pin_len + cfg_.min_gain >= B) { p.reason = "covered"; return p; }
        if (B > n) { p.reason = "invalid"; return p; }
        if (B == n) { p.promote_end = true; p.reason = "promote"; return p; }
        p.B = B;
        p.reason = p.origin == PrefixPinOrigin::First ? "first" : "lcp";
        return p;
    }

    /// Registers a finished request (cancelled ones too, not ERR): sketch_len = N for text, the first image position for
    /// an image request whose rows were verified, 0 = do not register.  A sketch equal to a stored one (same length and
    /// last block hash) only moves to the front.
    void observe(const std::vector<int32_t>& ids, size_t sketch_len) {
        if (sketch_len == 0 || cfg_.history == 0) return;
        Sketch s;
        s.len = (std::min)(sketch_len, ids.size());
        prefix_block_chain(ids.data(), s.len, s.h);
        if (s.h.empty()) return;
        s.h.shrink_to_fit();
        for (auto it = hist_.begin(); it != hist_.end(); ++it) {
            if (it->len == s.len && it->h.back() == s.h.back()) {
                hist_.erase(it);
                break;
            }
        }
        hist_.push_front(std::move(s));
        while (hist_.size() > cfg_.history) hist_.pop_back();
    }

private:
    struct Sketch {
        std::vector<uint64_t> h;
        size_t len = 0;
    };
    size_t snap(const std::vector<int32_t>& ids, size_t braw) const {
        const size_t aligned = (braw / cfg_.align) * cfg_.align;
        if (cfg_.snap_window == 0 || cfg_.boundary_ids.empty() || braw == 0) return aligned;
        const size_t lo = (std::max<size_t>)(braw > cfg_.snap_window ? braw - cfg_.snap_window : 0, 1);
        for (size_t i = braw; i >= lo; --i) {            // B_snap = i: ids[i - 1] is a boundary token
            if (is_boundary(ids[i - 1])) return i >= cfg_.min_tokens ? i : aligned;
            if (i == lo) break;
        }
        return aligned;
    }

    PrefixPinPlannerConfig cfg_;
    std::deque<Sketch> hist_;             // newest first, at most cfg_.history
};

// ---- the command line / environment values (serve.cpp; checked before any CUDA call) --------------------------------

/// A decimal integer in [lo, hi] (no sign for lo >= 0, no trailing characters); throws std::invalid_argument(what).
inline long long parse_prefix_pin_int(const std::string& s, long long lo, long long hi, const std::string& what) {
    if (s.empty() || !(std::isdigit(static_cast<unsigned char>(s[0])) || s[0] == '-')) throw std::invalid_argument(what);
    const char* p = s.c_str();
    char* end = nullptr;
    errno = 0;
    const long long v = std::strtoll(p, &end, 10);
    if (end == p || *end != '\0' || errno == ERANGE || v < lo || v > hi) throw std::invalid_argument(what);
    return v;
}

/// --prefix-cache-pin-boundary-ids a,b,...: 1..16 non-negative token ids (duplicates dropped).  The range against the
/// vocabulary is checked after the model is open (prefix_pin_boundary_ids_in_vocab).
inline std::vector<int32_t> parse_prefix_pin_boundary_ids(const std::string& s) {
    const std::string what = "--prefix-cache-pin-boundary-ids must be 1..16 comma-separated token ids";
    std::vector<int32_t> out;
    if (s.empty() || s.front() == ',' || s.back() == ',') throw std::invalid_argument(what);
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t comma = s.find(',', pos);
        const std::string item = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (item.empty() || item[0] == '-' || item[0] == '+') throw std::invalid_argument(what);
        const int32_t id = static_cast<int32_t>(parse_prefix_pin_int(item, 0, INT32_MAX, what));
        if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    if (out.empty() || out.size() > 16) throw std::invalid_argument(what);
    return out;
}

inline bool prefix_pin_boundary_ids_in_vocab(const std::vector<int32_t>& ids, int64_t vocab) noexcept {
    for (int32_t id : ids)
        if (id < 0 || int64_t(id) >= vocab) return false;
    return true;
}

/// --prefix-cache-pin-gib X|auto: "auto" (is_auto = true, returns 0) or a finite number in (0, 128].  The bound against
/// --prefix-cache-ram-gib is checked by the caller (prefix_pin_budget_bytes).
inline double parse_prefix_cache_pin_gib(const std::string& s, bool& is_auto) {
    is_auto = false;
    if (s == "auto") { is_auto = true; return 0.0; }
    const std::string what = "--prefix-cache-pin-gib must be auto or a finite number in (0, --prefix-cache-ram-gib]";
    if (s.empty()) throw std::invalid_argument(what);
    const char* p = s.c_str();
    char* end = nullptr;
    const double v = std::strtod(p, &end);
    if (end == p || *end != '\0' || !std::isfinite(v) || v <= 0.0 || v > 128.0) throw std::invalid_argument(what);
    return v;
}

/// The pinned budget P in bytes: auto = min(0.25 T, 8 GiB); otherwise X GiB, which must satisfy 0 < X <= T.
inline uint64_t prefix_pin_budget_bytes(double ram_gib, bool is_auto, double pin_gib) {
    const double gib = 1073741824.0;
    const uint64_t T = ram_gib > 0.0 ? static_cast<uint64_t>(ram_gib * gib) : 0ull;
    if (is_auto) return (std::min<uint64_t>)(T / 4, 8ull << 30);
    if (!(pin_gib > 0.0) || pin_gib > ram_gib)
        throw std::invalid_argument("--prefix-cache-pin-gib must be auto or a finite number in (0, --prefix-cache-ram-gib]");
    return (std::min<uint64_t>)(static_cast<uint64_t>(pin_gib * gib), T);
}

/// The values bounded by --context (min-tokens, max-suffix, snap-window), resolved once every option is known.  An
/// explicit value (CLI or env, >= 0) above `context` is refused; an omitted one (< 0) takes its default clamped to
/// `context`, so a small --context (the default 4096, 2048, ...) never refuses a startup it did not ask for.
/// min-tokens never goes below 256 (with context < 256 no prompt is long enough to pin, which is harmless).
inline void resolve_prefix_pin_context_bounds(int context, int& min_tokens, int& max_suffix, int& snap_window) {
    if (min_tokens > context) throw std::invalid_argument("--prefix-cache-pin-min-tokens must be in 256..context");
    if (max_suffix > context) throw std::invalid_argument("--prefix-cache-pin-max-suffix must be in 0..context");
    if (snap_window > context) throw std::invalid_argument("--prefix-cache-pin-snap-window must be in 0..context");
    const int ctx = (std::max)(context, 0);
    if (min_tokens < 0) min_tokens = (std::max)(256, (std::min)(2048, ctx));
    if (max_suffix < 0) max_suffix = (std::min)(4096, ctx);
    if (snap_window < 0) snap_window = (std::min)(8192, ctx);
}

}  // namespace strata::glm
