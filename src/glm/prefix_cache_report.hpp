// src/glm/prefix_cache_report.hpp - GLMNEXT-32 Phase 2: the prefix cache's stdout lines (header only, no CUDA).
//   - the startup line printed before READY (--prefix-cache-auto-pin 1, or --prefix-cache-report 1 alone);
//   - the DONE line's trailing keys (--prefix-cache-report 1 only; nothing is appended otherwise);
//   - the PCACHE CLEAR answer (INFO prefix_cache_cleared ...).
// Every value is a decimal integer except the enum words (kind, reason, route, scope, evict).
#pragma once

#include "strata/glm/prefix_cache.hpp"
#include "serve_protocol.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::glm::serve {

inline const char* prefix_cache_kind_name(uint8_t k) noexcept { return k == 2 ? "pin" : k == 1 ? "turn" : "none"; }
inline const char* prefix_pin_route_name(uint8_t r) noexcept {
    switch (r) {
        case 1: return "current";
        case 2: return "text_fast";
        case 3: return "vision_prefix";
        default: return "none";
    }
}
inline unsigned long long prefix_cache_us(double ms) noexcept {
    return ms > 0 ? static_cast<unsigned long long>(ms * 1000.0) : 0ull;
}
inline unsigned long long prefix_cache_mib(uint64_t bytes) noexcept { return static_cast<unsigned long long>(bytes >> 20); }

/// The startup line (before READY).  auto_pin: the pin settings; report alone: the budget only; neither: empty.
struct PrefixCacheStartup {
    bool auto_pin = false, report = false, lineage = false;
    uint64_t budget_bytes = 0, pin_budget_bytes = 0;
    int pin_max = 0, pin_min_tokens = 0, pin_first = 0, pin_align = 0;
};
inline std::string prefix_cache_startup_line(const PrefixCacheStartup& s) {
    char buf[512];
    const char* evict = s.lineage ? "lineage" : "lru";
    if (s.auto_pin) {
        std::snprintf(buf, sizeof buf,
                      "INFO prefix_cache_pin=1 prefix_cache_budget_mib=%llu prefix_cache_pin_budget_mib=%llu "
                      "prefix_cache_pin_max=%d prefix_cache_pin_min_tokens=%d prefix_cache_pin_first=%d "
                      "prefix_cache_pin_align=%d prefix_cache_evict=%s prefix_cache_report=%d",
                      prefix_cache_mib(s.budget_bytes), prefix_cache_mib(s.pin_budget_bytes), s.pin_max, s.pin_min_tokens,
                      s.pin_first, s.pin_align, evict, int(s.report));
        return buf;
    }
    if (s.report) {
        std::snprintf(buf, sizeof buf, "INFO prefix_cache_pin=0 prefix_cache_budget_mib=%llu prefix_cache_evict=%s prefix_cache_report=1",
                      prefix_cache_mib(s.budget_bytes), evict);
        return buf;
    }
    return std::string();
}

/// The DONE line's trailing keys (each begins with a space).  The request's fields, then the cache's current values
/// and cumulative counters.
inline std::string prefix_cache_done_keys(const Result& r, const PrefixCacheStats& s) {
    char buf[1536];
    std::snprintf(buf, sizeof buf,
                  " prefix_cache_kind=%s prefix_cache_reused=%zu prefix_cache_restore_us=%llu prefix_cache_save_us=%llu"
                  " prefix_pin_len=%zu prefix_pin_saved=%d prefix_pin_promoted=%d prefix_pin_save_us=%llu"
                  " prefix_pin_reason=%s prefix_pin_route=%s prefix_cache_slots=%zu prefix_cache_pins=%zu"
                  " prefix_cache_used_mib=%llu prefix_cache_pin_used_mib=%llu prefix_cache_hits=%llu prefix_cache_misses=%llu"
                  " prefix_cache_evictions=%llu prefix_cache_pin_hits=%llu prefix_cache_pin_saves=%llu"
                  " prefix_cache_pin_demotions=%llu prefix_cache_no_room=%llu prefix_cache_reserve_overrun=%llu",
                  prefix_cache_kind_name(r.prefix_cache_kind), r.prefix_cache_used ? r.prefix_cache_reused : size_t(0),
                  prefix_cache_us(r.prefix_cache_restore_ms), prefix_cache_us(r.prefix_cache_save_ms), r.prefix_pin_len,
                  int(r.prefix_pin_saved), int(r.prefix_pin_promoted), prefix_cache_us(r.prefix_pin_save_ms),
                  r.prefix_pin_reason ? r.prefix_pin_reason : "off", prefix_pin_route_name(r.prefix_pin_route), s.slots,
                  s.pins, prefix_cache_mib(s.used_bytes), prefix_cache_mib(s.used_pin),
                  (unsigned long long) s.hits, (unsigned long long) s.misses, (unsigned long long) s.evictions,
                  (unsigned long long) s.pin_hits, (unsigned long long) s.pin_saves, (unsigned long long) s.pin_demotions,
                  (unsigned long long) s.no_room, (unsigned long long) s.reserve_overrun);
    return buf;
}

/// PCACHE CLEAR's answer: the values after the clear.
inline std::string prefix_cache_cleared_line(PrefixClearScope scope, const PrefixCacheStats& s) {
    char buf[256];
    std::snprintf(buf, sizeof buf, "INFO prefix_cache_cleared scope=%s slots=%zu pins=%zu used_mib=%llu pin_used_mib=%llu",
                  prefix_clear_scope_name(scope), s.slots, s.pins, prefix_cache_mib(s.used_bytes), prefix_cache_mib(s.used_pin));
    return buf;
}

}  // namespace strata::glm::serve
