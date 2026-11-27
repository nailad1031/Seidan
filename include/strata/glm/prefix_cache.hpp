// include/strata/glm/prefix_cache.hpp - GLMNEXT-32 Phase 1: Multi-Slot Host RAM Prefix State Store.
//
// Host-only, header-only (no CUDA, no Windows headers).  Stores completed prompt-boundary PrefixImage v1 states
// in bounded host RAM with exact byte accounting, strict LRU eviction, precision provenance tracking
// (Exact vs FastPrefillApprox), and scoped image-span prefix matching ([0, L) only).
//
// Default budget is 0 (OFF): when disabled, no memory is allocated and every lookup/put is a fast no-op.
#pragma once

#include "strata/glm/prefix_image.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::glm {

/// Precision / provenance tag of a cached prefix state.
/// States produced by Fast Prefill (or approximate prefill routes) are tracked distinctly from exact normal prefill.
enum class PrefixPrecision : uint8_t {
    Exact = 0,
    FastPrefillApprox = 1,
};

inline const char* prefix_precision_name(PrefixPrecision p) noexcept {
    return p == PrefixPrecision::Exact ? "exact" : "fast_prefill_approx";
}

/// Lightweight image span descriptor matching serve::ImageSpan (absolute positions [begin, begin + count) + SHA-256).
struct PrefixImageSpan {
    int64_t begin = 0;
    int64_t count = 0;
    std::array<uint8_t, 32> digest{};
    bool operator==(const PrefixImageSpan& o) const noexcept {
        return begin == o.begin && count == o.count && digest == o.digest;
    }
    bool operator!=(const PrefixImageSpan& o) const noexcept { return !(*this == o); }
};

/// Validates that every span has begin >= 0, count > 0, strictly sorted non-overlapping order, and lies within [0, limit).
inline bool prefix_image_spans_valid(const std::vector<PrefixImageSpan>& spans, size_t limit) noexcept {
    uint64_t prev_end = 0;
    const uint64_t lim = static_cast<uint64_t>(limit);
    for (const auto& s : spans) {
        if (s.begin < 0 || s.count <= 0) return false;
        const uint64_t b = static_cast<uint64_t>(s.begin);
        const uint64_t c = static_cast<uint64_t>(s.count);
        if (b < prev_end) return false;
        if (b > lim || c > lim - b) return false;
        prev_end = b + c;
    }
    return true;
}

/// Scoped image-span prefix matching for a candidate cached state of length `length`:
///   - Compares ONLY image spans strictly inside [0, length).
///   - Rejects unsorted, duplicate, overlapping, negative, empty, or overflow spans in either vector.
///   - If `cached` has no images in [0, length) (text state) and every span in `current` starts at pos >= length,
///     [0, length) is a valid text-only prefix reuse (returns true).
///   - Any span in `current` that starts before `length` and straddles `length` is rejected.
///   - Any cached span extending past `length` is rejected.
///   - Every span strictly inside [0, length) must match identically in position, length, and SHA-256 digest.
inline bool prefix_image_spans_match_scoped(const std::vector<PrefixImageSpan>& cached,
                                            const std::vector<PrefixImageSpan>& current,
                                            size_t length) noexcept {
    const uint64_t L = static_cast<uint64_t>(length);
    uint64_t prev_cached_end = 0;
    for (const auto& s : cached) {
        if (s.begin < 0 || s.count <= 0) return false;
        const uint64_t b = static_cast<uint64_t>(s.begin);
        const uint64_t c = static_cast<uint64_t>(s.count);
        if (b < prev_cached_end) return false;
        if (b >= L || c > L - b) return false;
        prev_cached_end = b + c;
    }
    size_t k = 0;
    uint64_t prev_cur_end = 0;
    for (const auto& s : current) {
        if (s.begin < 0 || s.count <= 0) return false;
        const uint64_t b = static_cast<uint64_t>(s.begin);
        const uint64_t c = static_cast<uint64_t>(s.count);
        if (b < prev_cur_end || c > static_cast<uint64_t>(INT64_MAX) - b) return false;
        prev_cur_end = b + c;
        if (b >= L) continue;                     // strictly in suffix [L, ...): allowed
        if (c > L - b) return false;              // straddles boundary L: reject
        if (k >= cached.size() || cached[k] != s) return false;
        ++k;
    }
    return k == cached.size();
}

/// Parses --prefix-cache-ram-gib / SEIDAN_PREFIX_CACHE_RAM_GIB: finite number in [0.0, 128.0].
inline double parse_prefix_cache_ram_gib(const std::string& s) {
    if (s.empty()) throw std::invalid_argument("--prefix-cache-ram-gib must be a finite number in 0..128");
    const char* p = s.c_str();
    char* end = nullptr;
    const double v = std::strtod(p, &end);
    if (end == p || *end != '\0' || !std::isfinite(v) || v < 0.0 || v > 128.0)
        throw std::invalid_argument("--prefix-cache-ram-gib must be a finite number in 0..128");
    return v;
}

struct PrefixCacheEntry {
    uint64_t id = 0;
    std::vector<int32_t> ids;
    std::vector<PrefixImageSpan> image_spans;
    std::vector<float> logits;
    PrefixImage image;
    PrefixPrecision precision = PrefixPrecision::Exact;
    uint64_t bytes = 0;
    uint64_t last_use_seq = 0;
};

/// Capacity-inclusive byte footprint of a stored PrefixCacheEntry (containers, capacities, metadata strings, list node).
inline uint64_t prefix_cache_entry_bytes(const std::vector<int32_t>& ids,
                                         const std::vector<PrefixImageSpan>& spans,
                                         const std::vector<float>& logits,
                                         const PrefixImage& image) noexcept {
    uint64_t total = sizeof(PrefixCacheEntry) + 2 * sizeof(void*);
    total += static_cast<uint64_t>(ids.capacity()) * sizeof(int32_t);
    total += static_cast<uint64_t>(spans.capacity()) * sizeof(PrefixImageSpan);
    total += static_cast<uint64_t>(logits.capacity()) * sizeof(float);
    total += static_cast<uint64_t>(image.arrays.capacity()) * sizeof(PrefixArray);
    for (const auto& a : image.arrays) {
        total += static_cast<uint64_t>(a.data.capacity());
        total += static_cast<uint64_t>(a.shape.capacity()) * sizeof(int64_t);
        total += static_cast<uint64_t>(a.name.capacity()) + static_cast<uint64_t>(a.dtype.capacity());
    }
    total += static_cast<uint64_t>(image.meta.capacity()) * sizeof(std::pair<std::string, std::string>);
    for (const auto& kv : image.meta) {
        total += static_cast<uint64_t>(kv.first.capacity()) + static_cast<uint64_t>(kv.second.capacity());
    }
    return total;
}

struct PrefixCacheEviction {
    uint64_t id = 0;
    size_t len = 0;
    uint64_t bytes = 0;
    PrefixPrecision precision = PrefixPrecision::Exact;
};

enum class PrefixCachePutStatus : uint8_t {
    Stored = 0,
    AlreadyPresent = 1,
    UpgradedExact = 2,
    Disabled = 3,
    SkippedOversized = 4,
    Invalid = 5,
};

struct PrefixCachePutResult {
    PrefixCachePutStatus status = PrefixCachePutStatus::Disabled;
    uint64_t id = 0;
    uint64_t entry_bytes = 0;
    std::vector<PrefixCacheEviction> evicted;
};

struct PrefixCacheMatch {
    bool hit = false;
    uint64_t id = 0;
    size_t matched_len = 0;
    PrefixPrecision precision = PrefixPrecision::Exact;
    const PrefixCacheEntry* entry = nullptr;
};

struct PrefixCacheStats {
    uint64_t budget_bytes = 0;
    uint64_t used_bytes = 0;
    size_t slots = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t saves = 0;
    uint64_t evictions = 0;
    uint64_t skipped_oversized = 0;
};

/// Multi-slot host-RAM LRU cache of PrefixImage boundary states.
class PrefixCache {
public:
    explicit PrefixCache(uint64_t budget_bytes = 0) noexcept : budget_bytes_(budget_bytes) {}

    bool enabled() const noexcept { return budget_bytes_ > 0; }
    uint64_t budget_bytes() const noexcept { return budget_bytes_; }
    uint64_t used_bytes() const noexcept { return used_bytes_; }
    size_t slots() const noexcept { return entries_.size(); }

    PrefixCacheStats stats() const noexcept {
        PrefixCacheStats s;
        s.budget_bytes = budget_bytes_;
        s.used_bytes = used_bytes_;
        s.slots = entries_.size();
        s.hits = hits_;
        s.misses = misses_;
        s.saves = saves_;
        s.evictions = evictions_;
        s.skipped_oversized = skipped_oversized_;
        return s;
    }

    void clear() noexcept {
        entries_.clear();
        used_bytes_ = 0;
    }

    /// Returns true if an entry with identical (ids, image_spans) is already stored at equal or better precision
    /// (Exact satisfies both Exact and FastPrefillApprox; FastPrefillApprox satisfies FastPrefillApprox).
    /// When touch_if_found is true, promotes the matching entry to MRU.
    bool contains_equivalent(const std::vector<int32_t>& ids,
                             const std::vector<PrefixImageSpan>& image_spans,
                             PrefixPrecision precision,
                             bool touch_if_found = false) {
        if (!enabled() || ids.empty()) return false;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->ids.size() == ids.size() &&
                it->ids.front() == ids.front() &&
                it->ids.back() == ids.back() &&
                it->ids == ids &&
                it->image_spans == image_spans) {
                const bool sufficient = (it->precision == PrefixPrecision::Exact) ||
                                        (precision == PrefixPrecision::FastPrefillApprox);
                if (sufficient) {
                    if (touch_if_found) promote(it);
                    return true;
                }
            }
        }
        return false;
    }

    /// Finds the longest valid checkpoint L <= ids.size() (and strictly > min_reusable_len) whose token sequence
    /// [0, L) and scoped image spans [0, L) match identically.  Respects allow_approx.
    /// Tie-breaks equal lengths by preferring Exact over FastPrefillApprox, then MRU.
    /// Updates LRU order and hit/miss counters.
    PrefixCacheMatch best_match(const std::vector<int32_t>& ids,
                                const std::vector<PrefixImageSpan>& current_spans,
                                bool allow_approx = true,
                                size_t min_reusable_len = 0) {
        PrefixCacheMatch out;
        if (!enabled() || ids.empty()) {
            if (enabled()) ++misses_;
            return out;
        }
        // Validate current spans once up front (sorted, non-overlapping, non-negative, overflow-safe).
        uint64_t prev_end = 0;
        for (const auto& s : current_spans) {
            if (s.begin < 0 || s.count <= 0) {
                ++misses_;
                return out;
            }
            const uint64_t b = static_cast<uint64_t>(s.begin);
            const uint64_t c = static_cast<uint64_t>(s.count);
            if (b < prev_end || c > static_cast<uint64_t>(INT64_MAX) - b) {
                ++misses_;
                return out;
            }
            prev_end = b + c;
        }
        auto best_it = entries_.end();
        size_t best_len = min_reusable_len;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (!allow_approx && it->precision != PrefixPrecision::Exact) continue;
            const size_t L = it->ids.size();
            if (L == 0 || L > ids.size() || L < best_len) continue;
            if (L == best_len) {
                if (best_it == entries_.end()) continue; // require strictly greater than min_reusable_len
                const bool better_prec = (it->precision == PrefixPrecision::Exact &&
                                          best_it->precision != PrefixPrecision::Exact);
                const bool same_prec_newer = (it->precision == best_it->precision &&
                                              it->last_use_seq > best_it->last_use_seq);
                if (!better_prec && !same_prec_newer) continue;
            }
            if (it->ids.front() != ids.front() || it->ids.back() != ids[L - 1]) continue;
            if (!std::equal(it->ids.begin(), it->ids.end(), ids.begin())) continue;
            if (!prefix_image_spans_match_scoped(it->image_spans, current_spans, L)) continue;
            best_it = it;
            best_len = L;
        }
        if (best_it == entries_.end()) {
            ++misses_;
            return out;
        }
        promote(best_it);
        ++hits_;
        out.hit = true;
        out.id = best_it->id;
        out.matched_len = best_it->ids.size();
        out.precision = best_it->precision;
        out.entry = &(*best_it);
        return out;
    }

    /// Look up a stored entry by its monotonic id (returns nullptr if evicted/absent).
    const PrefixCacheEntry* find_by_id(uint64_t id) const noexcept {
        for (const auto& e : entries_) {
            if (e.id == id) return &e;
        }
        return nullptr;
    }

    /// Stores a new checkpoint (or upgrades an existing FastPrefillApprox entry to Exact).
    /// Evicts LRU entries strictly before exceeding budget_bytes_.
    /// Skips entries larger than budget_bytes_ without evicting existing entries or crashing.
    PrefixCachePutResult put(std::vector<int32_t> ids,
                             std::vector<PrefixImageSpan> image_spans,
                             std::vector<float> logits,
                             PrefixImage image,
                             PrefixPrecision precision) {
        PrefixCachePutResult res;
        if (!enabled()) {
            res.status = PrefixCachePutStatus::Disabled;
            return res;
        }
        if (ids.empty() || !prefix_image_spans_valid(image_spans, ids.size())) {
            res.status = PrefixCachePutStatus::Invalid;
            return res;
        }
        // Trim spare vector capacity before accounting so heap footprint stays strictly bounded by budget_bytes_.
        ids.shrink_to_fit();
        image_spans.shrink_to_fit();
        logits.shrink_to_fit();
        image.arrays.shrink_to_fit();
        for (auto& a : image.arrays) {
            a.data.shrink_to_fit();
            a.shape.shrink_to_fit();
        }
        image.meta.shrink_to_fit();
        const uint64_t entry_bytes = prefix_cache_entry_bytes(ids, image_spans, logits, image);
        res.entry_bytes = entry_bytes;
        if (entry_bytes > budget_bytes_) {
            ++skipped_oversized_;
            res.status = PrefixCachePutStatus::SkippedOversized;
            return res;
        }
        // Check for an existing entry with identical (ids, image_spans).
        auto existing = entries_.end();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->ids.size() == ids.size() &&
                it->ids.front() == ids.front() &&
                it->ids.back() == ids.back() &&
                it->ids == ids &&
                it->image_spans == image_spans) {
                existing = it;
                break;
            }
        }
        if (existing != entries_.end()) {
            const bool keep_existing = (existing->precision == PrefixPrecision::Exact) ||
                                       (precision == PrefixPrecision::FastPrefillApprox);
            if (keep_existing) {
                promote(existing);
                res.status = PrefixCachePutStatus::AlreadyPresent;
                res.id = existing->id;
                res.entry_bytes = existing->bytes;
                return res;
            }
            // Upgrade FastPrefillApprox -> Exact: remove old entry first so budget calculation is exact.
            used_bytes_ -= existing->bytes;
            entries_.erase(existing);
            res.status = PrefixCachePutStatus::UpgradedExact;
        } else {
            res.status = PrefixCachePutStatus::Stored;
        }

        // Evict LRU entries (at back of list) until the new entry fits within budget_bytes_.
        while (!entries_.empty() && used_bytes_ + entry_bytes > budget_bytes_) {
            const PrefixCacheEntry& victim = entries_.back();
            res.evicted.push_back(PrefixCacheEviction{victim.id, victim.ids.size(), victim.bytes, victim.precision});
            used_bytes_ -= victim.bytes;
            entries_.pop_back();
            ++evictions_;
        }

        PrefixCacheEntry entry;
        entry.id = ++next_id_;
        entry.ids = std::move(ids);
        entry.image_spans = std::move(image_spans);
        entry.logits = std::move(logits);
        entry.image = std::move(image);
        entry.precision = precision;
        entry.bytes = entry_bytes;
        entry.last_use_seq = ++clock_;
        entries_.push_front(std::move(entry));
        used_bytes_ += entry_bytes;
        ++saves_;
        res.id = entries_.front().id;
        return res;
    }

    /// Formats a structured diagnostic line:
    ///   INFO prefix_cache event=<ev> ... used_mib=... slots=... len=... ms=...
    static std::string format_event_line(const char* event,
                                         const std::string& extra,
                                         uint64_t used_bytes,
                                         size_t slots,
                                         size_t len,
                                         double ms) {
        char buf[512];
        const double used_mib = static_cast<double>(used_bytes) / 1048576.0;
        if (extra.empty()) {
            std::snprintf(buf, sizeof buf,
                          "INFO prefix_cache event=%s used_mib=%.1f slots=%zu len=%zu ms=%.2f",
                          event, used_mib, slots, len, ms);
        } else {
            std::snprintf(buf, sizeof buf,
                          "INFO prefix_cache event=%s %s used_mib=%.1f slots=%zu len=%zu ms=%.2f",
                          event, extra.c_str(), used_mib, slots, len, ms);
        }
        return std::string(buf);
    }

private:
    void promote(std::list<PrefixCacheEntry>::iterator it) noexcept {
        it->last_use_seq = ++clock_;
        if (it != entries_.begin()) entries_.splice(entries_.begin(), entries_, it);
    }

    uint64_t budget_bytes_ = 0;
    uint64_t used_bytes_ = 0;
    uint64_t next_id_ = 0;
    uint64_t clock_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t saves_ = 0;
    uint64_t evictions_ = 0;
    uint64_t skipped_oversized_ = 0;
    std::list<PrefixCacheEntry> entries_; // front = MRU, back = LRU
};

}  // namespace strata::glm
