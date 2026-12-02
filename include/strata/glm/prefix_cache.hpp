// include/strata/glm/prefix_cache.hpp - GLMNEXT-32 Phase 1: Multi-Slot Host RAM Prefix State Store.
//
// Host-only, header-only (no CUDA, no Windows headers).  Stores completed prompt-boundary PrefixImage v1 states
// in bounded host RAM with exact byte accounting, strict LRU eviction, precision provenance tracking
// (Exact vs FastPrefillApprox), and scoped image-span prefix matching ([0, L) only).
//
// Default budget is 0 (OFF): when disabled, no memory is allocated and every lookup/put is a fast no-op.
//
// GLMNEXT-32 Phase 2 (auto-pin, opt-in; PrefixCacheConfig::pin_budget_bytes > 0 only): entries carry a class
// (Turn / Pinned).  The total budget T is split softly: Pinned entries live inside P (<= T, at most pin_max of them)
// and are never evicted or demoted by a turn save (I3); Turn entries may borrow the unused part of P.  Accounting is
// kept in four parts (used_turn, used_pin, reserved_turn, reserved_pin) with the invariants
//   I1 used_turn + used_pin + reserved_turn + reserved_pin <= T     I2 used_pin + reserved_pin <= P
//   I3 a turn save never evicts or demotes a pin                    I4 pins <= pin_max
// Pins are scored by a decayed hit count (half-life in requests); a cold pin or a pin still on probation (no hit) can
// be demoted to Turn to admit a new one.  With P == 0 (auto-pin OFF) every method behaves exactly as Phase 1.
//
// PrefixCacheConfig::kv_quant fixes the one latent format every entry has: 0 the F16
// payload, 1 native q8, 2 native q4 (prefix_image_classify + prefix_image_storage_ok).  put / commit refuse any other
// image as Invalid before any eviction, promotion or accounting.
#pragma once

#include "strata/glm/prefix_image.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <cstring>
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

/// --prefix-cache-kv-native 0|1 / SEIDAN_PREFIX_CACHE_KV_NATIVE (exactly "0" or "1"; `shown` names the source).
inline int parse_prefix_cache_kv_native(const std::string& s, const std::string& shown) {
    if (s == "0") return 0;
    if (s == "1") return 1;
    throw std::invalid_argument(shown + " must be 0 or 1");
}
/// the CLI value (-1 omitted), else a set, non-empty env value, else the default 1.  An invalid env value
/// refuses (as the other prefix-cache env switches do).
inline bool resolve_prefix_cache_kv_native(int cli, const char* env) {
    if (cli == 0 || cli == 1) return cli == 1;
    if (cli != -1) throw std::invalid_argument("--prefix-cache-kv-native must be 0 or 1");
    if (env && *env) return parse_prefix_cache_kv_native(env, "SEIDAN_PREFIX_CACHE_KV_NATIVE") == 1;
    return true;
}
/// The same for the effective KV cache mode: with fp16 (or any mode other than q8 / q4) the option has no effect,
/// so the env value is not read at all (an inherited invalid SEIDAN_PREFIX_CACHE_KV_NATIVE never stops an fp16
/// startup) and the result is false; with q8 / q4 exactly resolve_prefix_cache_kv_native(cli, env).
inline bool resolve_prefix_cache_kv_native(int cli, const char* env, int effective_kv_quant) {
    if (effective_kv_quant != kvq::kQ8 && effective_kv_quant != kvq::kQ4) return false;
    return resolve_prefix_cache_kv_native(cli, env);
}
/// the cache's latent format (PrefixCacheConfig::kv_quant): the engine's q8 / q4 mode with kv_native, else
/// 0 (F16 payload; always 0 for an fp16 engine, so kv_native is a no-op there).
inline uint8_t prefix_cache_kv_quant(bool kv_native, int engine_kv_quant) noexcept {
    return kv_native && (engine_kv_quant == kvq::kQ8 || engine_kv_quant == kvq::kQ4) ? uint8_t(engine_kv_quant) : uint8_t(0);
}
/// the stored bytes of one latent row for a cache format (1024 / 544 / 288).
inline int64_t prefix_cache_latent_row_bytes(uint8_t cache_kv_quant) noexcept { return kvq::row_bytes(cache_kv_quant); }

// ---- GLMNEXT-32 Phase 2: classes, origins, block hashes --------------------------------------------------------------

/// Turn: a prompt-end (turn boundary) checkpoint, strict LRU.  Pinned: a shared-prefix checkpoint (auto-pin), kept in
/// the pinned budget P and never evicted or demoted by a turn save.
enum class PrefixEntryClass : uint8_t { Turn = 0, Pinned = 1 };
/// Why a pin exists: the LCP of two prompts, the first-request guess (end of the system block), a client hint, or a
/// Turn entry promoted after distinct-suffix restores.
enum class PrefixPinOrigin : uint8_t { None = 0, Lcp = 1, First = 2, Hint = 3, Promoted = 4 };
enum class PrefixClearScope : uint8_t { All = 0, Pins = 1, Turns = 2 };

inline const char* prefix_entry_class_name(PrefixEntryClass c) noexcept {
    return c == PrefixEntryClass::Pinned ? "pin" : "turn";
}
inline const char* prefix_clear_scope_name(PrefixClearScope s) noexcept {
    return s == PrefixClearScope::Pins ? "pins" : s == PrefixClearScope::Turns ? "turns" : "all";
}
/// PCACHE CLEAR all|pins|turns
inline bool parse_prefix_clear_scope(const std::string& s, PrefixClearScope& out) noexcept {
    if (s == "all") { out = PrefixClearScope::All; return true; }
    if (s == "pins") { out = PrefixClearScope::Pins; return true; }
    if (s == "turns") { out = PrefixClearScope::Turns; return true; }
    return false;
}

/// 64-token blocks: chained FNV-1a 64 hashes, h[i] = H(h[i-1], ids[64 i .. 64 i + 63]).  h[i] stands for the whole of
/// ids[0, 64 (i + 1)), so two chains agree at i only if they agree at every index below i (monotone: a binary search
/// finds the common block count).  Hash collisions never change an answer: every user re-checks with std::equal or
/// recomputes the state from the request's own tokens.
constexpr size_t kPrefixBlockTokens = 64;
constexpr uint64_t kPrefixHashSeed = 14695981039346656037ull;
inline uint64_t prefix_block_mix(uint64_t h, const int32_t* ids, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, ids + i, sizeof bits);
        for (int b = 0; b < 4; ++b) { h ^= (bits >> (8 * b)) & 0xffu; h *= 1099511628211ull; }
    }
    return h;
}
/// The chain over the full blocks of ids[0, n) (a partial last block is not hashed).
inline void prefix_block_chain(const int32_t* ids, size_t n, std::vector<uint64_t>& out) {
    out.clear();
    out.reserve(n / kPrefixBlockTokens);
    uint64_t h = kPrefixHashSeed;
    for (size_t b = 0; b + kPrefixBlockTokens <= n; b += kPrefixBlockTokens) {
        h = prefix_block_mix(h, ids + b, kPrefixBlockTokens);
        out.push_back(h);
    }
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
    // GLMNEXT-32 Phase 2 (auto-pin only; Turn / zero / empty with P == 0)
    PrefixEntryClass cls = PrefixEntryClass::Turn;
    PrefixPinOrigin origin = PrefixPinOrigin::None;
    uint64_t hits = 0;                    // Pinned: restores; Turn: distinct-suffix restores
    double decayed_hits = 0.0;            // Pinned score state: decayed_hits * 0.5^((now - score_seq) / half_life)
    uint64_t score_seq = 0, created_req = 0, no_repromote_until = 0;   // request numbers
    uint64_t last_suffix_hash = 0;        // Turn: H(ids[L, L + 64)) of the last counted restore
    std::vector<uint64_t> block_hash;     // auto-pin only: prefix_block_chain(ids); counted in the bytes (N3)
};

/// Capacity-inclusive byte footprint of a stored PrefixCacheEntry (containers, capacities, metadata strings, list node,
/// and the optional block hash chain).
inline uint64_t prefix_cache_entry_bytes(const std::vector<int32_t>& ids,
                                         const std::vector<PrefixImageSpan>& spans,
                                         const std::vector<float>& logits,
                                         const PrefixImage& image,
                                         const std::vector<uint64_t>* block_hash = nullptr) noexcept {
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
    if (block_hash) total += static_cast<uint64_t>(block_hash->capacity()) * sizeof(uint64_t);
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
    SkippedNoRoom = 6,    // Phase 2: does not fit T - used_pin - reserved_pin (nothing evicted); never with P == 0
    SkippedPinFull = 7,   // Phase 2: a pin that no admissible demotion makes room for (nothing demoted)
};

inline const char* prefix_cache_put_status_name(PrefixCachePutStatus s) noexcept {
    switch (s) {
        case PrefixCachePutStatus::Stored: return "stored";
        case PrefixCachePutStatus::AlreadyPresent: return "already_present";
        case PrefixCachePutStatus::UpgradedExact: return "upgraded_exact";
        case PrefixCachePutStatus::Disabled: return "disabled";
        case PrefixCachePutStatus::SkippedOversized: return "oversized";
        case PrefixCachePutStatus::Invalid: return "invalid";
        case PrefixCachePutStatus::SkippedNoRoom: return "no_room";
        case PrefixCachePutStatus::SkippedPinFull: return "pin_full";
    }
    return "invalid";
}

struct PrefixCachePutResult {
    PrefixCachePutStatus status = PrefixCachePutStatus::Disabled;
    uint64_t id = 0;
    uint64_t entry_bytes = 0;
    std::vector<PrefixCacheEviction> evicted;
    std::vector<uint64_t> demoted;        // Phase 2: pins moved to Turn to admit this one
    uint64_t overrun_bytes = 0;           // Phase 2 commit: actual - reserved (0 when the reservation was enough)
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
    // GLMNEXT-32 Phase 2 (zero with P == 0)
    uint64_t pin_budget_bytes = 0;
    uint64_t used_turn = 0, used_pin = 0, reserved_turn = 0, reserved_pin = 0;
    size_t pins = 0;
    uint64_t pin_hits = 0, pin_saves = 0, pin_demotions = 0, pin_promotions = 0;
    uint64_t no_room = 0, pin_full = 0, reserve_overrun = 0, reserve_wasted = 0;
};

/// GLMNEXT-32 Phase 2 knobs.  pin_budget_bytes == 0: auto-pin OFF (Phase 1 behaviour, no Pinned entry can exist).
struct PrefixCacheConfig {
    uint64_t budget_bytes = 0;            // T
    uint64_t pin_budget_bytes = 0;        // P (clamped to T)
    size_t pin_max = 4;                   // M
    uint32_t probation = 8;               // requests without a hit before a pin is demoted
    uint32_t promote_hits = 2;            // distinct-suffix restores before a Turn entry becomes a pin
    uint32_t half_life = 32;              // score half-life in requests
    uint32_t grace = 2;                   // a pin younger than this many requests is never a victim
    uint64_t reserve_margin_min = 2ull << 20;   // reserve_bytes = expected + max(min, expected / div)
    uint32_t reserve_margin_div = 64;
    bool lineage_evict = false;           // --prefix-cache-evict lineage (turn victims: ancestors with 2+ generations)
    bool block_hash = false;              // keep a block hash chain per entry (auto-pin ON)
    uint8_t kv_quant = 0;                 // single-format: every entry's latent format: 0 F16 payload, 1 native q8, 2 native q4
};

/// single-format: `image` has exactly the cache's latent format (kv_quant 0: F16 payload; 1 / 2: native q8 / q4), by
/// the shared classifier and the storage shape.  A kv_in_place image never matches (it holds no latent).
inline bool prefix_cache_format_ok(const PrefixImage& image, uint8_t kv_quant, std::string* why = nullptr) {
    std::string err;
    PrefixImageFormatInfo fmt;
    const PrefixImageFormat want = kv_quant == kvq::kQ8 ? PrefixImageFormat::NativeQ8
                                 : kv_quant == kvq::kQ4 ? PrefixImageFormat::NativeQ4 : PrefixImageFormat::F16;
    bool ok = kvq::valid_mode(kv_quant) && prefix_image_classify(image, fmt, err) && prefix_image_storage_ok(image, fmt, err);
    if (ok && fmt.format != want) {
        err = std::string("prefix cache: image format ") + prefix_image_format_name(fmt.format) + " is not the cache's " +
              prefix_image_format_name(want);
        ok = false;
    }
    if (!ok && why) *why = err.empty() ? std::string("prefix cache: invalid kv_quant") : err;
    return ok;
}

/// The bytes reserved before an export of `expected` bytes: a margin above the estimate's error.
inline uint64_t prefix_reserve_bytes(uint64_t expected, const PrefixCacheConfig& c) noexcept {
    const uint64_t div = c.reserve_margin_div ? c.reserve_margin_div : 64;
    return expected + (std::max<uint64_t>)(c.reserve_margin_min, expected / div);
}

/// The expected bytes of one exported entry: fixed + per_token * n.  GLM-5.3 Flash: 34 KDA layers of f32 state
/// [64][128][128] + hist [3][3][8192], two vocab-sized logits rows, hprev, 12 MLA caches (11 + NextN) of a latent row
/// (latent_row_bytes: 1024 F16, native 544 q8 / 288 q4) + pooled 64 B per token and an 8-row raw tail, plus
/// the ids (4 B per token).  The caller passes the row bytes of the format it really exports (serve: the same value as
/// PrefixCacheConfig::kv_quant and export_prefix's native option), so the reservation covers the commit.
struct PrefixExportShape {
    uint64_t fixed_bytes = 0;
    uint64_t per_token_bytes = 0;
};
inline PrefixExportShape prefix_export_shape(int64_t kda_layers, int64_t mla_caches, int64_t vocab, int64_t hidden,
                                             int64_t latent_row_bytes = 1024) noexcept {
    const uint64_t kda = kda_layers > 0 ? uint64_t(kda_layers) : 0, mla = mla_caches > 0 ? uint64_t(mla_caches) : 0;
    const uint64_t v = vocab > 0 ? uint64_t(vocab) : 0, h = hidden > 0 ? uint64_t(hidden) : 0;
    const uint64_t row = latent_row_bytes > 0 ? uint64_t(latent_row_bytes) : 1024ull;
    PrefixExportShape s;
    s.fixed_bytes = kda * (4194304ull + 294912ull) + 2 * v * sizeof(float) + h * sizeof(float) + mla * 8ull * 2ull * 256ull +
                    sizeof(PrefixCacheEntry) + 4096;
    s.per_token_bytes = mla * (row + 64ull) + sizeof(int32_t) + 1;   // + 1: the block hash (8 B per 64 tokens), rounded up
    return s;
}
inline uint64_t prefix_expected_bytes(int64_t n, const PrefixExportShape& s) noexcept {
    return s.fixed_bytes + s.per_token_bytes * uint64_t(n > 0 ? n : 0);
}

/// can_admit_pin's answer: ok (with the pins to demote first, oldest/coldest first) or the reason it cannot.
struct PrefixPinAdmission {
    bool ok = false;
    const char* reason = "off";           // ok | off | oversized | pin_full
    std::vector<uint64_t> victims;
};

/// One outstanding reservation (reserve -> export -> commit | cancel).
struct PrefixReservation {
    uint64_t token = 0;
    PrefixEntryClass cls = PrefixEntryClass::Turn;
    PrefixPinOrigin origin = PrefixPinOrigin::None;
    uint64_t bytes = 0;                   // prefix_reserve_bytes(expected)
    PrefixCachePutStatus status = PrefixCachePutStatus::Disabled;   // Stored = reserved; 3/4/6/7 = refused
    std::vector<PrefixCacheEviction> evicted;
    std::vector<uint64_t> demoted;
};

/// Multi-slot host-RAM LRU cache of PrefixImage boundary states.
class PrefixCache {
public:
    using List = std::list<PrefixCacheEntry>;

    /// Phase 1 constructor (P = 0): Phase 1 behaviour.
    explicit PrefixCache(uint64_t budget_bytes = 0) noexcept { cfg_.budget_bytes = budget_bytes; }
    explicit PrefixCache(const PrefixCacheConfig& c) noexcept : cfg_(c) {
        if (cfg_.pin_budget_bytes > cfg_.budget_bytes) cfg_.pin_budget_bytes = cfg_.budget_bytes;
        if (cfg_.pin_max == 0) cfg_.pin_budget_bytes = 0;
        if (cfg_.half_life == 0) cfg_.half_life = 1;
    }

    bool enabled() const noexcept { return cfg_.budget_bytes > 0; }
    bool pins_enabled() const noexcept { return enabled() && cfg_.pin_budget_bytes > 0; }
    const PrefixCacheConfig& config() const noexcept { return cfg_; }
    uint64_t budget_bytes() const noexcept { return cfg_.budget_bytes; }
    uint64_t pin_budget_bytes() const noexcept { return cfg_.pin_budget_bytes; }
    uint64_t used_bytes() const noexcept { return used_turn_ + used_pin_; }
    size_t slots() const noexcept { return entries_.size(); }
    size_t pins() const noexcept { return pin_count(); }
    bool reservation_outstanding() const noexcept { return outstanding_ != 0; }

    PrefixCacheStats stats() const noexcept {
        PrefixCacheStats s;
        s.budget_bytes = cfg_.budget_bytes;
        s.used_bytes = used_bytes();
        s.slots = entries_.size();
        s.hits = hits_;
        s.misses = misses_;
        s.saves = saves_;
        s.evictions = evictions_;
        s.skipped_oversized = skipped_oversized_;
        s.pin_budget_bytes = cfg_.pin_budget_bytes;
        s.used_turn = used_turn_;
        s.used_pin = used_pin_;
        s.reserved_turn = reserved_turn_;
        s.reserved_pin = reserved_pin_;
        s.pins = pin_count();
        s.pin_hits = pin_hits_;
        s.pin_saves = pin_saves_;
        s.pin_demotions = pin_demotions_;
        s.pin_promotions = pin_promotions_;
        s.no_room = no_room_;
        s.pin_full = pin_full_;
        s.reserve_overrun = reserve_overrun_;
        s.reserve_wasted = reserve_wasted_;
        return s;
    }

    /// Phase 1: drops every entry (the same as clear(PrefixClearScope::All)).
    void clear() noexcept { clear(PrefixClearScope::All); }

    /// Phase 2: All drops every entry, Pins only the Pinned ones (deleted, not demoted), Turns only the Turn ones.
    /// Never called with a reservation outstanding (requests are serial; PCACHE runs between them).
    void clear(PrefixClearScope scope) noexcept {
        if (scope == PrefixClearScope::All) {
            entries_.clear();
            used_turn_ = used_pin_ = 0;
            return;
        }
        const PrefixEntryClass drop = scope == PrefixClearScope::Pins ? PrefixEntryClass::Pinned : PrefixEntryClass::Turn;
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->cls == drop) {
                sub_used(*it);
                it = entries_.erase(it);
            } else {
                ++it;
            }
        }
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
            if (same_key(*it, ids, image_spans)) {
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
    /// Tie-breaks equal lengths by preferring Exact over FastPrefillApprox, then Pinned over Turn (Phase 2), then MRU.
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
        // Phase 2 (block hashes are kept only with auto-pin): a cheap reject before the full comparison.
        std::vector<uint64_t> chain;
        bool chain_ready = false;
        auto best_it = entries_.end();
        size_t best_len = min_reusable_len;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (!allow_approx && it->precision != PrefixPrecision::Exact) continue;
            const size_t L = it->ids.size();
            if (L == 0 || L > ids.size() || L < best_len) continue;
            if (L == best_len) {
                if (best_it == entries_.end()) continue; // require strictly greater than min_reusable_len
                if (!better_tie(*it, *best_it)) continue;
            }
            if (it->ids.front() != ids.front() || it->ids.back() != ids[L - 1]) continue;
            if (!block_hash_may_match(*it, ids, chain, chain_ready)) continue;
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

    // ---- Phase 2 queries: no mutation, no statistics, no LRU change ----

    /// The longest Pinned entry whose ids are a prefix of `ids` and whose scoped spans match (0: none).
    size_t longest_pinned_prefix(const std::vector<int32_t>& ids, const std::vector<PrefixImageSpan>& spans) const {
        size_t best = 0;
        for (const auto& e : entries_) {
            if (e.cls != PrefixEntryClass::Pinned) continue;
            const size_t L = e.ids.size();
            if (L == 0 || L <= best || L > ids.size()) continue;
            if (e.ids.front() != ids.front() || e.ids.back() != ids[L - 1]) continue;
            if (!std::equal(e.ids.begin(), e.ids.end(), ids.begin())) continue;
            if (!prefix_image_spans_match_scoped(e.image_spans, spans, L)) continue;
            best = L;
        }
        return best;
    }

    /// The text entry (no image spans) with exactly these ids, any class and precision (nullptr: none).
    const PrefixCacheEntry* find_equivalent(const std::vector<int32_t>& ids) const {
        if (ids.empty()) return nullptr;
        const std::vector<PrefixImageSpan> no_spans;
        for (const auto& e : entries_)
            if (same_key(e, ids, no_spans)) return &e;
        return nullptr;
    }

    /// The decayed hit count of a pin at request `now` (0 for an entry without hits).
    double decayed_score(const PrefixCacheEntry& e, uint64_t now) const noexcept {
        if (e.decayed_hits <= 0.0) return 0.0;
        const double dt = now > e.score_seq ? double(now - e.score_seq) : 0.0;
        return e.decayed_hits * std::pow(0.5, dt / double(cfg_.half_life));
    }
    /// hot: a pin with at least one hit whose decayed count is still >= 0.5 (a hit inside the last half-life or so)
    bool hot(const PrefixCacheEntry& e, uint64_t now) const noexcept { return e.hits > 0 && decayed_score(e, now) >= 0.5; }

    /// Could a pin of `bytes` be admitted at request `now`?  ok when it fits P (and pin_max) as is, or after demoting
    /// victims: V0 = pins without a hit past their grace (oldest first), then V1 = cold pins (lowest decayed score x
    /// length first; never for an origin First candidate).  A pin restored in this request is hot, so never a victim.
    /// Nothing is changed (reserve / promote_to_pin apply the same list).
    PrefixPinAdmission can_admit_pin(uint64_t bytes, PrefixPinOrigin origin, uint64_t now) const {
        PrefixPinAdmission a;
        if (!pins_enabled()) { a.reason = "off"; return a; }
        const uint64_t P = cfg_.pin_budget_bytes;
        if (bytes > P) { a.reason = "oversized"; return a; }
        const uint64_t taken = used_pin_ + reserved_pin_;
        const uint64_t free_now = P > taken ? P - taken : 0;
        const size_t npins = pin_count();
        if (npins < cfg_.pin_max && bytes <= free_now) { a.ok = true; a.reason = "ok"; return a; }
        std::vector<const PrefixCacheEntry*> v0, v1;
        for (const auto& e : entries_) {
            if (e.cls != PrefixEntryClass::Pinned) continue;
            if (now < e.created_req + cfg_.grace) continue;
            if (e.hits == 0) v0.push_back(&e);
            else if (origin != PrefixPinOrigin::First && !hot(e, now)) v1.push_back(&e);
        }
        std::sort(v0.begin(), v0.end(), [](const PrefixCacheEntry* x, const PrefixCacheEntry* y) {
            return x->created_req != y->created_req ? x->created_req < y->created_req : x->id < y->id;
        });
        std::sort(v1.begin(), v1.end(), [this, now](const PrefixCacheEntry* x, const PrefixCacheEntry* y) {
            const double sx = decayed_score(*x, now) * double(x->ids.size());
            const double sy = decayed_score(*y, now) * double(y->ids.size());
            if (sx != sy) return sx < sy;
            return x->last_use_seq < y->last_use_seq;
        });
        uint64_t freed = 0;
        size_t k = 0;
        auto fits = [&] { return npins - k < cfg_.pin_max && bytes <= free_now + freed; };
        const std::vector<const PrefixCacheEntry*>* lists[2] = {&v0, &v1};
        for (const auto* list : lists) {
            for (const PrefixCacheEntry* e : *list) {
                if (fits()) break;
                a.victims.push_back(e->id);
                freed += e->bytes;
                ++k;
            }
        }
        if (fits()) {
            a.ok = true;
            a.reason = "ok";
        } else {
            a.victims.clear();
            a.reason = "pin_full";
        }
        return a;
    }

    /// I1-I4 recomputed from the entries (host tests; why = the first broken one).
    bool check_invariants(std::string* why = nullptr) const {
        uint64_t ut = 0, up = 0;
        size_t npins = 0;
        for (const auto& e : entries_) {
            if (e.cls == PrefixEntryClass::Pinned) { up += e.bytes; ++npins; }
            else ut += e.bytes;
        }
        auto fail = [&](const char* w) { if (why) *why = w; return false; };
        if (ut != used_turn_ || up != used_pin_) return fail("accounting");
        if (used_turn_ + used_pin_ + reserved_turn_ + reserved_pin_ > cfg_.budget_bytes) return fail("I1");
        if (used_pin_ + reserved_pin_ > cfg_.pin_budget_bytes) return fail("I2");
        if (npins > (pins_enabled() ? cfg_.pin_max : 0)) return fail("I4");
        return true;
    }

    // ---- mutations (the engine's main thread only; at most one outstanding reservation) ----

    /// Stores a new checkpoint (or upgrades an existing FastPrefillApprox entry to Exact) as a Turn entry.
    /// Evicts LRU Turn entries strictly before exceeding the budget (Pinned entries are never evicted here).
    /// Skips entries larger than the budget, or (Phase 2) larger than T - used_pin - reserved_pin, without evicting
    /// existing entries or crashing.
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
        if (!prefix_cache_format_ok(image, cfg_.kv_quant)) {   // single-format: before any eviction / promotion
            res.status = PrefixCachePutStatus::Invalid;
            return res;
        }
        // Trim spare vector capacity before accounting so heap footprint stays strictly bounded by the budget.
        std::vector<uint64_t> bh;
        shrink_all(ids, image_spans, logits, image, bh);
        const uint64_t entry_bytes = prefix_cache_entry_bytes(ids, image_spans, logits, image, &bh);
        res.entry_bytes = entry_bytes;
        if (entry_bytes > cfg_.budget_bytes) {
            ++skipped_oversized_;
            res.status = PrefixCachePutStatus::SkippedOversized;
            return res;
        }
        // Check for an existing entry with identical (ids, image_spans).
        auto existing = find_key(ids, image_spans);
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
            if (existing->cls == PrefixEntryClass::Pinned)   // E10: stays Pinned, settled on the pin side
                return upgrade_pinned(existing, std::move(ids), std::move(image_spans), std::move(logits),
                                      std::move(image), std::move(bh), entry_bytes, res);
            if (entry_bytes > room_for_turns()) {             // Phase 2 (never with P == 0): nothing removed
                ++no_room_;
                res.status = PrefixCachePutStatus::SkippedNoRoom;
                return res;
            }
            // Upgrade FastPrefillApprox -> Exact: remove old entry first so budget calculation is exact.
            sub_used(*existing);
            entries_.erase(existing);
            res.status = PrefixCachePutStatus::UpgradedExact;
        } else {
            if (entry_bytes > room_for_turns()) {             // Phase 2 (never with P == 0): nothing evicted
                ++no_room_;
                res.status = PrefixCachePutStatus::SkippedNoRoom;
                return res;
            }
            res.status = PrefixCachePutStatus::Stored;
        }
        // Evict LRU Turn entries (at back of list) until the new entry fits within the budget.
        evict_turns_for(entry_bytes, res.evicted);
        insert_front(std::move(ids), std::move(image_spans), std::move(logits), std::move(image), std::move(bh),
                     precision, entry_bytes, PrefixEntryClass::Turn, PrefixPinOrigin::None, 0);
        res.id = entries_.front().id;
        return res;
    }

    /// Phase 2: reserves room before an export of about `expected` bytes (the peak stays inside the budget).
    /// Turn: refused (SkippedNoRoom, nothing evicted) when it cannot fit T - used_pin - reserved_pin; else Turn entries
    /// are evicted (LRU) first.  Pinned: refused (SkippedOversized / SkippedPinFull, nothing changed) unless
    /// can_admit_pin; else its victims are demoted, then Turn entries are evicted for I1.  A second outstanding
    /// reservation is a logic error (throws std::logic_error).
    PrefixReservation reserve(uint64_t expected, PrefixEntryClass cls, PrefixPinOrigin origin, uint64_t now) {
        PrefixReservation r;
        r.cls = cls;
        r.origin = origin;
        if (!enabled() || (cls == PrefixEntryClass::Pinned && !pins_enabled())) {
            r.status = PrefixCachePutStatus::Disabled;
            return r;
        }
        if (outstanding_ != 0) throw std::logic_error("prefix cache: a reservation is already outstanding");
        const uint64_t need = prefix_reserve_bytes(expected, cfg_);
        r.bytes = need;
        if (need > cfg_.budget_bytes) {
            ++skipped_oversized_;
            r.status = PrefixCachePutStatus::SkippedOversized;
            return r;
        }
        if (cls == PrefixEntryClass::Turn) {
            if (need > room_for_turns()) {
                ++no_room_;
                r.status = PrefixCachePutStatus::SkippedNoRoom;
                return r;
            }
            evict_turns_for(need, r.evicted);
            reserved_turn_ += need;
        } else {
            const PrefixPinAdmission adm = can_admit_pin(need, origin, now);
            if (!adm.ok) {
                if (std::strcmp(adm.reason, "oversized") == 0) {
                    ++skipped_oversized_;
                    r.status = PrefixCachePutStatus::SkippedOversized;
                } else {
                    ++pin_full_;
                    r.status = PrefixCachePutStatus::SkippedPinFull;
                }
                return r;
            }
            for (uint64_t v : adm.victims)
                if (demote_id(v, now)) r.demoted.push_back(v);
            reserved_pin_ += need;
            evict_turns_for(0, r.evicted);                   // I2 => evicting Turn entries always restores I1
        }
        r.token = ++next_token_;
        outstanding_ = r.token;
        r.status = PrefixCachePutStatus::Stored;
        return r;
    }

    /// Phase 2: stores the exported entry of an outstanding reservation (the reservation is released first).  An
    /// equivalent entry already present: AlreadyPresent (a pin reservation promotes an existing Turn entry) or
    /// UpgradedExact.  Actual bytes above the reservation are settled: a pin demotes more (else SkippedPinFull), a turn
    /// that no longer fits T - used_pin - reserved_pin is SkippedNoRoom, and Turn entries are evicted for I1.
    PrefixCachePutResult commit(PrefixReservation& rv, std::vector<int32_t> ids, std::vector<PrefixImageSpan> spans,
                                std::vector<float> logits, PrefixImage image, PrefixPrecision precision, uint64_t now) {
        PrefixCachePutResult res;
        if (rv.status != PrefixCachePutStatus::Stored || rv.token == 0 || rv.token != outstanding_) {
            res.status = PrefixCachePutStatus::Invalid;
            return res;
        }
        const PrefixEntryClass cls = rv.cls;
        const PrefixPinOrigin origin = rv.origin;
        const uint64_t reserved = rv.bytes;
        release(rv);
        if (ids.empty() || !prefix_image_spans_valid(spans, ids.size()) ||
            (cls == PrefixEntryClass::Pinned && !spans.empty())) {
            res.status = PrefixCachePutStatus::Invalid;
            return res;
        }
        // single-format: the reservation is already released (once, above); refused before the accounting, the
        // promotion of an equivalent entry and any further eviction / demotion
        if (!prefix_cache_format_ok(image, cfg_.kv_quant)) {
            res.status = PrefixCachePutStatus::Invalid;
            return res;
        }
        std::vector<uint64_t> bh;
        shrink_all(ids, spans, logits, image, bh);
        const uint64_t actual = prefix_cache_entry_bytes(ids, spans, logits, image, &bh);
        res.entry_bytes = actual;
        if (actual > reserved) {
            ++reserve_overrun_;
            res.overrun_bytes = actual - reserved;
        }
        if (actual > cfg_.budget_bytes) {
            ++skipped_oversized_;
            res.status = PrefixCachePutStatus::SkippedOversized;
            return res;
        }
        auto existing = find_key(ids, spans);
        if (existing != entries_.end()) {
            const bool keep_existing = (existing->precision == PrefixPrecision::Exact) ||
                                       (precision == PrefixPrecision::FastPrefillApprox);
            if (keep_existing) {
                promote(existing);
                res.status = PrefixCachePutStatus::AlreadyPresent;
                res.id = existing->id;
                res.entry_bytes = existing->bytes;
                if (cls == PrefixEntryClass::Pinned && existing->cls == PrefixEntryClass::Turn)
                    promote_to_pin(existing->id, origin, now, &res.demoted);
                return res;
            }
            if (existing->cls == PrefixEntryClass::Pinned)   // E10
                return upgrade_pinned(existing, std::move(ids), std::move(spans), std::move(logits), std::move(image),
                                      std::move(bh), actual, res);
            if (cls == PrefixEntryClass::Turn && actual > room_for_turns()) {
                ++no_room_;
                res.status = PrefixCachePutStatus::SkippedNoRoom;
                return res;
            }
            sub_used(*existing);                             // an Approx Turn entry replaced by this Exact one
            entries_.erase(existing);
            res.status = PrefixCachePutStatus::UpgradedExact;
        } else {
            res.status = PrefixCachePutStatus::Stored;
        }
        if (cls == PrefixEntryClass::Turn) {
            if (actual > room_for_turns()) {
                ++no_room_;
                res.status = PrefixCachePutStatus::SkippedNoRoom;
                return res;
            }
        } else {
            const uint64_t taken = used_pin_ + reserved_pin_;
            const uint64_t pin_free = cfg_.pin_budget_bytes > taken ? cfg_.pin_budget_bytes - taken : 0;
            if (pin_count() >= cfg_.pin_max || actual > pin_free) {
                const PrefixPinAdmission adm = can_admit_pin(actual, origin, now);
                if (!adm.ok) {
                    ++pin_full_;
                    res.status = PrefixCachePutStatus::SkippedPinFull;
                    return res;
                }
                for (uint64_t v : adm.victims)
                    if (demote_id(v, now)) res.demoted.push_back(v);
            }
        }
        evict_turns_for(actual, res.evicted);
        insert_front(std::move(ids), std::move(spans), std::move(logits), std::move(image), std::move(bh), precision,
                     actual, cls, cls == PrefixEntryClass::Pinned ? origin : PrefixPinOrigin::None, now);
        res.id = entries_.front().id;
        return res;
    }

    /// Phase 2: releases an outstanding reservation whose export failed / was cancelled.  Evictions and demotions done
    /// by reserve() are not undone (reserve_wasted counts them).
    void cancel(PrefixReservation& rv) noexcept {
        if (rv.status == PrefixCachePutStatus::Stored && rv.token != 0 && rv.token == outstanding_) {
            release(rv);
            ++reserve_wasted_;
        }
    }

    /// Phase 2: moves a Turn entry to Pinned (bytes from used_turn to used_pin; nothing allocated) when can_admit_pin
    /// allows it (its victims are demoted first).  false: absent, already Pinned, an image state, inside its
    /// no-repromote window, or no room (pin_full).  A Turn entry with distinct-suffix hits starts hot
    /// (decayed_hits = max(1, hits), R2-N4); one without starts on probation (hits 0).
    bool promote_to_pin(uint64_t id, PrefixPinOrigin origin, uint64_t now, std::vector<uint64_t>* demoted = nullptr) {
        if (!pins_enabled()) return false;
        auto it = find_it(id);
        if (it == entries_.end() || it->cls == PrefixEntryClass::Pinned || !it->image_spans.empty()) return false;
        if (now < it->no_repromote_until) return false;
        const PrefixPinAdmission adm = can_admit_pin(it->bytes, origin, now);
        if (!adm.ok) {
            ++pin_full_;
            return false;
        }
        for (uint64_t v : adm.victims)
            if (demote_id(v, now) && demoted) demoted->push_back(v);
        used_turn_ -= it->bytes;
        used_pin_ += it->bytes;
        it->cls = PrefixEntryClass::Pinned;
        it->origin = origin;
        it->decayed_hits = it->hits > 0 ? (std::max)(1.0, double(it->hits)) : 0.0;
        it->score_seq = it->created_req = now;
        ++pin_promotions_;
        return true;
    }

    /// Phase 2 (X3): a successful restore of entry `id` for a request of `req_ids` at request `now`.  A pin: its score
    /// (decayed + 1) and hit count.  A Turn entry: a restore followed by a different next block than the last counted
    /// one (a hit of the same length - a re-send - is not counted); promote_hits of them promote it (origin Promoted).
    /// Returns 0 (nothing), 1 (pin hit) or 2 (promoted to a pin).
    int note_restored(uint64_t id, const std::vector<int32_t>& req_ids, uint64_t now,
                      std::vector<uint64_t>* demoted = nullptr) {
        auto it = find_it(id);
        if (it == entries_.end()) return 0;
        if (it->cls == PrefixEntryClass::Pinned) {
            it->decayed_hits = decayed_score(*it, now) + 1.0;
            it->score_seq = now;
            ++it->hits;
            ++pin_hits_;
            return 1;
        }
        if (!pins_enabled()) return 0;
        const size_t L = it->ids.size();
        if (req_ids.size() <= L) return 0;
        const size_t end = (std::min)(req_ids.size(), L + kPrefixBlockTokens);
        const uint64_t h = prefix_block_mix(kPrefixHashSeed, req_ids.data() + L, end - L);
        if (it->hits > 0 && h == it->last_suffix_hash) return 0;
        ++it->hits;
        it->last_suffix_hash = h;
        if (it->hits >= cfg_.promote_hits && promote_to_pin(id, PrefixPinOrigin::Promoted, now, demoted)) return 2;
        return 0;
    }

    /// Phase 2: after every request - pins still without a hit `probation` requests after their creation go back to
    /// Turn (not re-promoted for `probation` requests).  Returns the demoted ids.
    std::vector<uint64_t> tick_request(uint64_t now) {
        std::vector<uint64_t> out;
        if (!pins_enabled()) return out;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->cls == PrefixEntryClass::Pinned && it->hits == 0 && now >= it->created_req + cfg_.probation) {
                demote(it, now);
                out.push_back(it->id);
            }
        }
        return out;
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
    static bool same_key(const PrefixCacheEntry& e, const std::vector<int32_t>& ids,
                         const std::vector<PrefixImageSpan>& spans) {
        return !ids.empty() && e.ids.size() == ids.size() && e.ids.front() == ids.front() && e.ids.back() == ids.back() &&
               e.ids == ids && e.image_spans == spans;
    }
    List::iterator find_key(const std::vector<int32_t>& ids, const std::vector<PrefixImageSpan>& spans) {
        for (auto it = entries_.begin(); it != entries_.end(); ++it)
            if (same_key(*it, ids, spans)) return it;
        return entries_.end();
    }
    List::iterator find_it(uint64_t id) {
        for (auto it = entries_.begin(); it != entries_.end(); ++it)
            if (it->id == id) return it;
        return entries_.end();
    }
    size_t pin_count() const noexcept {
        size_t n = 0;
        for (const auto& e : entries_)
            if (e.cls == PrefixEntryClass::Pinned) ++n;
        return n;
    }
    uint64_t total_bytes() const noexcept { return used_turn_ + used_pin_ + reserved_turn_ + reserved_pin_; }
    /// What a Turn entry may take at most: T - used_pin - reserved_pin - reserved_turn (every Turn entry evicted).
    uint64_t room_for_turns() const noexcept {
        const uint64_t taken = used_pin_ + reserved_pin_ + reserved_turn_;
        return cfg_.budget_bytes > taken ? cfg_.budget_bytes - taken : 0;
    }
    /// Equal-length tie-break of best_match: Exact, then Pinned, then MRU (no Pinned entry with P == 0: Phase 1's order).
    static bool better_tie(const PrefixCacheEntry& c, const PrefixCacheEntry& b) noexcept {
        const bool ce = c.precision == PrefixPrecision::Exact, be = b.precision == PrefixPrecision::Exact;
        if (ce != be) return ce;
        const bool cp = c.cls == PrefixEntryClass::Pinned, bp = b.cls == PrefixEntryClass::Pinned;
        if (cp != bp) return cp;
        return c.last_use_seq > b.last_use_seq;
    }
    /// false only when the entry's block hash proves a mismatch (entries without a chain always pass).
    static bool block_hash_may_match(const PrefixCacheEntry& e, const std::vector<int32_t>& ids,
                                     std::vector<uint64_t>& chain, bool& ready) {
        const size_t blocks = e.ids.size() / kPrefixBlockTokens;
        if (e.block_hash.empty() || blocks == 0 || e.block_hash.size() < blocks) return true;
        if (!ready) {
            prefix_block_chain(ids.data(), ids.size(), chain);
            ready = true;
        }
        if (chain.size() < blocks) return true;
        return chain[blocks - 1] == e.block_hash[blocks - 1];
    }
    void shrink_all(std::vector<int32_t>& ids, std::vector<PrefixImageSpan>& spans, std::vector<float>& logits,
                    PrefixImage& image, std::vector<uint64_t>& bh) const {
        ids.shrink_to_fit();
        spans.shrink_to_fit();
        logits.shrink_to_fit();
        image.arrays.shrink_to_fit();
        for (auto& a : image.arrays) {
            a.data.shrink_to_fit();
            a.shape.shrink_to_fit();
        }
        image.meta.shrink_to_fit();
        bh.clear();
        if (cfg_.block_hash) {
            prefix_block_chain(ids.data(), ids.size(), bh);
            bh.shrink_to_fit();
        }
    }
    void sub_used(const PrefixCacheEntry& e) noexcept {
        if (e.cls == PrefixEntryClass::Pinned) used_pin_ -= e.bytes;
        else used_turn_ -= e.bytes;
    }
    void release(PrefixReservation& rv) noexcept {
        if (rv.cls == PrefixEntryClass::Pinned) reserved_pin_ -= (std::min)(reserved_pin_, rv.bytes);
        else reserved_turn_ -= (std::min)(reserved_turn_, rv.bytes);
        outstanding_ = 0;
        rv.token = 0;
        rv.status = PrefixCachePutStatus::Invalid;          // consumed
    }
    void insert_front(std::vector<int32_t> ids, std::vector<PrefixImageSpan> spans, std::vector<float> logits,
                      PrefixImage image, std::vector<uint64_t> bh, PrefixPrecision precision, uint64_t bytes,
                      PrefixEntryClass cls, PrefixPinOrigin origin, uint64_t now) {
        PrefixCacheEntry entry;
        entry.id = ++next_id_;
        entry.ids = std::move(ids);
        entry.image_spans = std::move(spans);
        entry.logits = std::move(logits);
        entry.image = std::move(image);
        entry.block_hash = std::move(bh);
        entry.precision = precision;
        entry.bytes = bytes;
        entry.last_use_seq = ++clock_;
        entry.cls = cls;
        entry.origin = origin;
        entry.score_seq = entry.created_req = now;
        entries_.push_front(std::move(entry));
        if (cls == PrefixEntryClass::Pinned) {
            used_pin_ += bytes;
            ++pin_saves_;
        } else {
            used_turn_ += bytes;
        }
        ++saves_;
    }
    /// E10: an Approx pin upgraded to Exact in place (the class and the score stay); refused (AlreadyPresent) when the
    /// difference does not fit P.
    PrefixCachePutResult upgrade_pinned(List::iterator it, std::vector<int32_t> ids, std::vector<PrefixImageSpan> spans,
                                        std::vector<float> logits, PrefixImage image, std::vector<uint64_t> bh,
                                        uint64_t bytes, PrefixCachePutResult& res) {
        const uint64_t up_after = used_pin_ - it->bytes + bytes;
        if (up_after + reserved_pin_ > cfg_.pin_budget_bytes) {
            promote(it);
            res.status = PrefixCachePutStatus::AlreadyPresent;
            res.id = it->id;
            res.entry_bytes = it->bytes;
            return res;
        }
        used_pin_ = up_after;
        it->ids = std::move(ids);
        it->image_spans = std::move(spans);
        it->logits = std::move(logits);
        it->image = std::move(image);
        it->block_hash = std::move(bh);
        it->precision = PrefixPrecision::Exact;
        it->bytes = bytes;
        promote(it);
        evict_turns_for(0, res.evicted);
        res.status = PrefixCachePutStatus::UpgradedExact;
        res.id = it->id;
        res.entry_bytes = bytes;
        return res;
    }
    /// The next Turn entry to evict: the LRU one, or with lineage_evict an ancestor (not among the two most recent Turn
    /// entries) that has descendants over two generations; end(): no Turn entry left.
    List::iterator turn_victim() {
        auto lru = entries_.end();
        for (auto it = entries_.end(); it != entries_.begin();) {
            --it;
            if (it->cls == PrefixEntryClass::Turn) { lru = it; break; }
        }
        if (!cfg_.lineage_evict || lru == entries_.end()) return lru;
        std::vector<List::iterator> turns;                // MRU -> LRU
        for (auto it = entries_.begin(); it != entries_.end(); ++it)
            if (it->cls == PrefixEntryClass::Turn) turns.push_back(it);
        auto extends = [](const PrefixCacheEntry& a, const PrefixCacheEntry& d) {   // d strictly extends a
            return a.ids.size() < d.ids.size() && std::equal(a.ids.begin(), a.ids.end(), d.ids.begin());
        };
        for (size_t i = turns.size(); i > 2; --i) {      // LRU first; the two most recent are kept for a rollback
            const PrefixCacheEntry& x = *turns[i - 1];
            for (const auto& y : turns) {
                if (&(*y) == &x || !extends(x, *y)) continue;
                for (const auto& z : turns)
                    if (&(*z) != &(*y) && &(*z) != &x && extends(*y, *z)) return turns[i - 1];
            }
        }
        return lru;
    }
    /// Evicts Turn entries until total + extra <= T (false: no Turn entry left and still too big).
    bool evict_turns_for(uint64_t extra, std::vector<PrefixCacheEviction>& out) {
        while (total_bytes() + extra > cfg_.budget_bytes) {
            auto v = turn_victim();
            if (v == entries_.end()) return false;
            out.push_back(PrefixCacheEviction{v->id, v->ids.size(), v->bytes, v->precision});
            used_turn_ -= v->bytes;
            entries_.erase(v);
            ++evictions_;
        }
        return true;
    }
    void demote(List::iterator it, uint64_t now) noexcept {
        if (it->cls != PrefixEntryClass::Pinned) return;
        used_pin_ -= it->bytes;
        used_turn_ += it->bytes;
        it->cls = PrefixEntryClass::Turn;
        it->hits = 0;
        it->decayed_hits = 0.0;
        it->last_suffix_hash = 0;
        it->no_repromote_until = now + cfg_.probation;   // E11: no immediate re-promotion
        ++pin_demotions_;
    }
    bool demote_id(uint64_t id, uint64_t now) {
        auto it = find_it(id);
        if (it == entries_.end() || it->cls != PrefixEntryClass::Pinned) return false;
        demote(it, now);
        return true;
    }
    void promote(List::iterator it) noexcept {
        it->last_use_seq = ++clock_;
        if (it != entries_.begin()) entries_.splice(entries_.begin(), entries_, it);
    }

    PrefixCacheConfig cfg_;
    uint64_t used_turn_ = 0, used_pin_ = 0, reserved_turn_ = 0, reserved_pin_ = 0;
    uint64_t next_id_ = 0;
    uint64_t clock_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t saves_ = 0;
    uint64_t evictions_ = 0;
    uint64_t skipped_oversized_ = 0;
    uint64_t pin_hits_ = 0, pin_saves_ = 0, pin_demotions_ = 0, pin_promotions_ = 0;
    uint64_t no_room_ = 0, pin_full_ = 0, reserve_overrun_ = 0, reserve_wasted_ = 0;
    uint64_t next_token_ = 0, outstanding_ = 0;
    List entries_; // front = MRU, back = LRU
};

}  // namespace strata::glm
