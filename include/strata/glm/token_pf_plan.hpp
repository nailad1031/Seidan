// Build 7c B7-3 (GLMNEXT-26 Track E, opt-in, default OFF): host-side token -> expert prefetch plan,
// table, strict env parser, and ExpertAllocator hold/settle/drain lifecycle. Pure C++17, zero CUDA.
//   STRATA_GLM_TOKEN_PF = "" | "0" (OFF) | "1" (defaults 3,6 = L3..L5, budget 6) | "<layers 1..6>,<budget 1..16>"
#pragma once

#include "strata/glm/expert_alloc.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace strata::glm::token_pf {

constexpr int kFirstLayer = 3;         // GLM-5.3-Flash: L0..L2 dense, L3..L44 MoE
constexpr int kMinLayers = 1;
constexpr int kMaxLayers = 6;          // L3..L8
constexpr int kDefaultLayers = 3;      // L3..L5 (E-1b optimal)
constexpr int kMinBudget = 1;
constexpr int kMaxBudget = 16;
constexpr int kDefaultBudget = 6;      // 6 copies/round (E-1b optimal; fits in 1.08 ms L0..L2 dense window)
constexpr int kExpertsPerToken = 8;
constexpr uint16_t kEmptyExpert = 0xFFFFu;

struct Config {
    bool enabled = false;
    int layers = kDefaultLayers;
    int budget = kDefaultBudget;

    constexpr bool layer_active(int il) const noexcept {
        return enabled && il >= kFirstLayer && il < kFirstLayer + layers;
    }
    constexpr int layer_index(int il) const noexcept {
        return layer_active(il) ? (il - kFirstLayer) : -1;
    }
    constexpr int last_layer() const noexcept {
        return kFirstLayer + layers - 1;
    }
};

inline const char* usage_error() noexcept {
    return "STRATA_GLM_TOKEN_PF must be 0, 1, or <layers>,<budget> with layers in 1..6 and budget in 1..16";
}

inline bool validate_config(const Config& cfg, std::string& err) {
    if (!cfg.enabled) return true;
    if (cfg.layers < kMinLayers || cfg.layers > kMaxLayers ||
        cfg.budget < kMinBudget || cfg.budget > kMaxBudget) {
        err = usage_error();
        return false;
    }
    return true;
}

/// Strict parser for STRATA_GLM_TOKEN_PF. Leaves `out` unchanged on failure.
///   nullptr / "" / "0" -> OFF (returns true, out.enabled = false)
///   "1"                -> ON with defaults (layers=3, budget=6)
///   "<layers>,<budget>"-> ON with layers in [1,6], budget in [1,16] (ASCII digits only, no spaces/signs/leading zeros)
inline bool parse_env(const char* v, Config& out, std::string& err) {
    if (!v || !*v || std::strcmp(v, "0") == 0) {
        out = Config{};
        return true;
    }
    if (std::strcmp(v, "1") == 0) {
        Config c;
        c.enabled = true;
        c.layers = kDefaultLayers;
        c.budget = kDefaultBudget;
        out = c;
        return true;
    }
    int fields[2] = {0, 0};
    int n = 0;
    int digits = 0;
    bool leading_zero = false;
    for (const char* p = v;; ++p) {
        if (*p == ',' || *p == '\0') {
            if (digits == 0 || n >= 2) {
                err = usage_error();
                return false;
            }
            if (leading_zero && digits > 1) {
                err = usage_error();
                return false;
            }
            ++n;
            digits = 0;
            leading_zero = false;
            if (*p == '\0') break;
            if (n >= 2) {
                err = usage_error();
                return false;
            }
        } else if (*p >= '0' && *p <= '9' && digits < 3) {
            if (digits == 0 && *p == '0') leading_zero = true;
            fields[n] = fields[n] * 10 + (*p - '0');
            ++digits;
        } else {
            err = usage_error();
            return false;
        }
    }
    if (n != 2) {
        err = usage_error();
        return false;
    }
    Config cand;
    cand.enabled = true;
    cand.layers = fields[0];
    cand.budget = fields[1];
    if (!validate_config(cand, err)) return false;
    out = cand;
    return true;
}

struct Candidate {
    int32_t layer = -1;
    int32_t expert = -1;
};

/// Host-side per-layer token -> 8 experts table. Uninitialized (OFF) allocates 0 bytes.
class Table {
public:
    Table() = default;

    void init(int layers, int vocab_size, int n_experts) {
        if (layers < kMinLayers || layers > kMaxLayers || vocab_size <= 0 || n_experts <= 0 ||
            n_experts >= static_cast<int>(kEmptyExpert)) {
            reset();
            return;
        }
        layers_ = layers;
        vocab_size_ = vocab_size;
        n_experts_ = n_experts;
        const size_t total = static_cast<size_t>(layers_) * static_cast<size_t>(vocab_size_) *
                             static_cast<size_t>(kExpertsPerToken);
        data_.assign(total, kEmptyExpert);
    }

    void clear_entries() noexcept {
        std::fill(data_.begin(), data_.end(), kEmptyExpert);
    }

    void reset() noexcept {
        layers_ = 0;
        vocab_size_ = 0;
        n_experts_ = 0;
        std::vector<uint16_t>().swap(data_);
    }

    bool empty() const noexcept { return data_.empty(); }
    size_t bytes() const noexcept { return data_.size() * sizeof(uint16_t); }
    int layers() const noexcept { return layers_; }
    int vocab_size() const noexcept { return vocab_size_; }
    int n_experts() const noexcept { return n_experts_; }

    /// Record the router's selected experts for decode pass tokens[0..T-1] on MoE layer `il`.
    /// Out-of-range layers, token IDs, or expert IDs are safely ignored / masked to kEmptyExpert.
    void update(int il, const int32_t* pass_tokens, int T, const int32_t* router_ids) noexcept {
        if (data_.empty() || !pass_tokens || !router_ids || T <= 0) return;
        const int li = il - kFirstLayer;
        if (li < 0 || li >= layers_) return;
        for (int t = 0; t < T; ++t) {
            const int32_t tok = pass_tokens[t];
            if (tok < 0 || tok >= vocab_size_) continue;
            uint16_t* row = row_ptr(li, tok);
            const int32_t* src = router_ids + static_cast<size_t>(t) * kExpertsPerToken;
            for (int r = 0; r < kExpertsPerToken; ++r) {
                const int32_t e = src[r];
                row[r] = (e >= 0 && e < n_experts_) ? static_cast<uint16_t>(e) : kEmptyExpert;
            }
        }
    }

    /// Select up to `budget` unique (layer, expert) candidates in layer-priority order (L3 -> L4 -> ...),
    /// then row order (0..T-1), then expert rank order (0..7).
    /// `should_skip(int layer, int expert)` returns true to exclude V100 / 5090-resident / unpinned / ea_cur entries.
    template <class SkipFn>
    int select(const int32_t* tokens, int T, int budget, Candidate* out, SkipFn&& should_skip) const {
        if (data_.empty() || !tokens || !out || T <= 0 || budget <= 0) return 0;
        int nc = 0;
        for (int li = 0; li < layers_ && nc < budget; ++li) {
            const int il = kFirstLayer + li;
            const int layer_start = nc;
            for (int t = 0; t < T && nc < budget; ++t) {
                const int32_t tok = tokens[t];
                if (tok < 0 || tok >= vocab_size_) continue;
                const uint16_t* row = row_ptr(li, tok);
                for (int r = 0; r < kExpertsPerToken && nc < budget; ++r) {
                    const uint16_t ev = row[r];
                    if (ev == kEmptyExpert || static_cast<int>(ev) >= n_experts_) continue;
                    const int e = static_cast<int>(ev);
                    bool dup = false;
                    for (int k = layer_start; k < nc; ++k) {
                        if (out[k].expert == e) { dup = true; break; }
                    }
                    if (dup) continue;
                    if (should_skip(il, e)) continue;
                    out[nc++] = Candidate{il, e};
                }
            }
        }
        return nc;
    }

private:
    uint16_t* row_ptr(int li, int32_t tok) noexcept {
        const size_t idx = (static_cast<size_t>(li) * static_cast<size_t>(vocab_size_) +
                            static_cast<size_t>(tok)) * static_cast<size_t>(kExpertsPerToken);
        return data_.data() + idx;
    }
    const uint16_t* row_ptr(int li, int32_t tok) const noexcept {
        const size_t idx = (static_cast<size_t>(li) * static_cast<size_t>(vocab_size_) +
                            static_cast<size_t>(tok)) * static_cast<size_t>(kExpertsPerToken);
        return data_.data() + idx;
    }

    int layers_ = 0;
    int vocab_size_ = 0;
    int n_experts_ = 0;
    std::vector<uint16_t> data_;
};

/// Reserve one cache range for a token-pf copy, commit it READY, and KEEP 1 explicit hold on the entry
/// so neither subsequent token-pf copies nor intervening layers (demand / early-pf / prefetch) can evict
/// the slot while its async H2D copy on `xs` is in flight or before its target layer settles it.
/// Returns an invalid handle (index == ExpertAllocator::no_index) if allocation failed or the key already existed.
template <class OnEvict, class OnAdmit>
inline ExpertAllocator::Handle reserve_held(
    ExpertAllocator& ea,
    int32_t layer,
    int32_t expert,
    uint64_t bytes,
    const ExpertAllocator::Policy& policy,
    OnEvict&& on_evict,
    OnAdmit&& on_admit) {
    const auto r = ea.reserve({{layer, expert}, bytes}, policy);
    if (!r) return ExpertAllocator::Handle{};
    for (const auto& a : r.evicted) on_evict(a);
    const auto& v = r.reservations[0];
    const auto h = v.allocation.handle;
    if (!v.created) {
        ea.drop(h);
        return ExpertAllocator::Handle{};
    }
    ea.commit_ready(h);
    on_admit(v.allocation);
    return h;
}

/// Per-layer ownership tracker for in-flight token-pf entries (disjoint from early-pf's `ea_cur`).
/// Every recorded entry owns exactly 1 ExpertAllocator hold until either `settle_layer(li)` (normal path)
/// or `drain_all()` (abnormal pass exit / pf_clear / el_drain / reset_sequence / rebuild_cache).
struct InflightTracker {
    struct Entry {
        ExpertAllocator::Handle handle;
        int32_t layer = -1;
        int32_t expert = -1;
        bool used = false;
    };

    std::array<std::vector<Entry>, kMaxLayers> layers{};
    uint64_t rounds = 0;
    uint64_t issued = 0;
    uint64_t used = 0;
    uint64_t wasted = 0;
    uint64_t demoted = 0;

    void reserve(int per_layer_cap) {
        if (per_layer_cap <= 0) return;
        for (auto& v : layers) v.reserve(static_cast<size_t>(per_layer_cap));
    }

    bool has_inflight() const noexcept {
        for (const auto& v : layers) {
            if (!v.empty()) return true;
        }
        return false;
    }

    size_t inflight_count() const noexcept {
        size_t n = 0;
        for (const auto& v : layers) n += v.size();
        return n;
    }

    size_t layer_inflight_count(int li) const noexcept {
        if (li < 0 || li >= kMaxLayers) return 0;
        return layers[static_cast<size_t>(li)].size();
    }

    bool contains_slot(int li, uint32_t sl) const noexcept {
        if (li < 0 || li >= kMaxLayers) return false;
        for (const Entry& e : layers[static_cast<size_t>(li)]) {
            if (e.handle.index == sl) return true;
        }
        return false;
    }

    void record_issued(int li, ExpertAllocator::Handle h, int32_t layer, int32_t expert) {
        if (li < 0 || li >= kMaxLayers) return;
        layers[static_cast<size_t>(li)].push_back(Entry{h, layer, expert, false});
        ++issued;
    }

    /// Mark `sl` as used by target layer index `li`. Returns true iff `sl` belongs to `layers[li]`.
    bool mark_used(int li, uint32_t sl) noexcept {
        if (li < 0 || li >= kMaxLayers) return false;
        for (Entry& e : layers[static_cast<size_t>(li)]) {
            if (e.handle.index == sl) {
                if (!e.used) {
                    e.used = true;
                    ++used;
                }
                return true;
            }
        }
        return false;
    }

    /// Normal settle at target layer `li` after placement: unused entries are demoted to the cold end
    /// (aged_lfu S9: heat 0, history preserved), and every entry's hold is dropped.
    void settle_layer(int li, ExpertAllocator& ea, bool alloc_ok) noexcept {
        if (li < 0 || li >= kMaxLayers) return;
        auto& v = layers[static_cast<size_t>(li)];
        for (const Entry& e : v) {
            if (!e.used) {
                ++wasted;
                if (alloc_ok && ea.demote(e.handle)) ++demoted;
            }
            if (alloc_ok) ea.drop(e.handle);
        }
        v.clear();
    }

    /// Abnormal / drain cleanup (called only after `xs` has been synchronized):
    /// drops every remaining hold across all layers and clears all slots.
    void drain_all(ExpertAllocator& ea, bool alloc_ok) noexcept {
        for (auto& v : layers) {
            for (const Entry& e : v) {
                if (alloc_ok) ea.drop(e.handle);
            }
            v.clear();
        }
    }
};

}  // namespace strata::glm::token_pf
