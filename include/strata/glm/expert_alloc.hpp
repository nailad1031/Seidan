#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::glm {

// Build 7b (GLMNEXT-26 Track E, opt-in, default OFF): 2-speed decaying heat configuration and strict env parser,
// shared by serve.cpp, engine.cu, ExpertAllocator, and CPU host tests.
//   STRATA_GLM_CACHE_TWO_SPEED = "" | "0" (OFF) | "1" (defaults 0.75,0.98,0.30) | "<d_fast>,<d_slow>,<alpha>"
struct TwoSpeedConfig {
    bool enabled = false;
    double decay_fast = 0.75;
    double decay_slow = 0.98;
    double alpha = 0.30;
};

inline bool validate_two_speed_config(const TwoSpeedConfig& cfg, std::string& err) {
    if (!cfg.enabled) return true;
    if (!std::isfinite(cfg.decay_fast) || !std::isfinite(cfg.decay_slow) || !std::isfinite(cfg.alpha) ||
        cfg.decay_fast < 1e-6 || cfg.decay_fast >= 1.0 ||
        cfg.decay_slow < 1e-6 || cfg.decay_slow > 1.0 - 1e-9 ||
        cfg.decay_fast > cfg.decay_slow ||
        cfg.alpha <= 0.0 || cfg.alpha >= 1.0) {
        err = "STRATA_GLM_CACHE_TWO_SPEED must be 0, 1, or d_fast,d_slow,alpha with 0 < d_fast <= d_slow < 1 and 0 < alpha < 1";
        return false;
    }
    return true;
}

inline bool parse_two_speed_env(const char* v, TwoSpeedConfig& out, std::string& err) {
    out = TwoSpeedConfig{};
    if (!v || !*v || std::strcmp(v, "0") == 0) return true;
    if (std::strcmp(v, "1") == 0) {
        out.enabled = true;
        return true;
    }
    double vals[3] = {0.0, 0.0, 0.0};
    const char* p = v;
    for (int i = 0; i < 3; ++i) {
        const char* start = p;
        while (*p && *p != ',') {
            const char c = *p;
            const bool ok = (c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-';
            if (!ok) {
                err = "STRATA_GLM_CACHE_TWO_SPEED must be 0, 1, or d_fast,d_slow,alpha with 0 < d_fast <= d_slow < 1 and 0 < alpha < 1";
                return false;
            }
            ++p;
        }
        if (p == start || (i < 2 && *p != ',') || (i == 2 && *p != '\0')) {
            err = "STRATA_GLM_CACHE_TWO_SPEED must be 0, 1, or d_fast,d_slow,alpha with 0 < d_fast <= d_slow < 1 and 0 < alpha < 1";
            return false;
        }
        std::string tok(start, p);
        char* end = nullptr;
        vals[i] = std::strtod(tok.c_str(), &end);
        if (!end || *end != '\0' || !std::isfinite(vals[i])) {
            err = "STRATA_GLM_CACHE_TWO_SPEED must be 0, 1, or d_fast,d_slow,alpha with 0 < d_fast <= d_slow < 1 and 0 < alpha < 1";
            return false;
        }
        if (i < 2) ++p;
    }
    TwoSpeedConfig cand;
    cand.enabled = true;
    cand.decay_fast = vals[0];
    cand.decay_slow = vals[1];
    cand.alpha = vals[2];
    if (!validate_two_speed_config(cand, err)) return false;
    out = cand;
    return true;
}

// Host metadata only. Segment bases, copies, stream/event ordering and synchronization
// belong to the engine. Serialize ALL calls (including lookup/drop) on the host.
class ExpertAllocator {
public:
    static constexpr uint64_t alignment = 256;
    static constexpr uint32_t no_index = std::numeric_limits<uint32_t>::max();
    struct Key {
        int32_t layer = -1;
        int32_t expert = -1;
        bool operator==(const Key& b) const { return layer == b.layer && expert == b.expert; }
    };
    struct Handle {
        uint32_t index = no_index;
        uint64_t generation = 0;
        bool operator==(const Handle& b) const { return index == b.index && generation == b.generation; }
    };
    enum class State { FREE, RESERVED, READY };
    enum class Status { ok, invalid_request, size_mismatch, too_large, no_space, fragmented, busy };
    // GLMNEXT-26 W226 (decode 60 build 2, candidate D): aged_lfu picks the victim of least decayed use count (an
    // indexed min-heap); it acts only after configure_aged_lfu({enabled = true}), else it is the lru branch.
    enum class Mode { lru, prompt_sweep, aged_lfu };
    struct Policy {
        Mode mode = Mode::lru;
        int32_t current_layer = -1;
        // In sweep mode current_layer and current_layer+1 are always protected;
        // requested keys, protect_layers and explicit holds are protected in either mode.
        std::vector<int32_t> protect_layers;
        // W226 M1/M2: true only for a genuine decode use (a decode hit or a demand miss): the reservation adds to the
        // key's heat. The 4th member, so the aggregate initializers {mode, layer, {}} stay valid.
        bool count_use = false;
    };
    // W226: aged_lfu's configuration. enabled == false: no heap, no heat table, nothing changes.
    // Build 7b (opt-in): two_speed == false leaves single-speed aged_lfu bit-exact unchanged.
    struct AgedLfuConfig {
        bool enabled = false;
        double decay = 0.90;       // per decode pass, [0.50, 0.999] (single-speed only)
        int32_t max_layers = 0;    // S5: the engine's slot_of.size() (keys outside get no heat)
        int32_t max_experts = 288;
        bool two_speed = false;    // Build 7b: opt-in 2-speed heat (fast burst + slow frequency)
        double decay_fast = 0.75;  // per decode pass, (0, 1), decay_fast <= decay_slow
        double decay_slow = 0.98;  // per decode pass, (0, 1)
        double alpha = 0.30;       // EMA-normalized fast weight in (0, 1)
    };
    struct Range {
        uint32_t segment = no_index;
        uint64_t offset = 0;
        uint64_t bytes = 0; // rounded allocation length, NOT payload length
    };
    struct Allocation {
        Handle handle;
        Key key;
        Range range;
        uint64_t payload_bytes = 0;
        State state = State::FREE;
        uint32_t holds = 0;
        bool retired = false; // lookup removed, range still held until last drop
    };
    struct Request { Key key; uint64_t bytes = 0; };
    struct Reservation { Allocation allocation; bool created = false; };
    struct Result {
        Status status = Status::ok;
        std::vector<Reservation> reservations; // input order; each owns ONE hold
        std::vector<Allocation> evicted; // old generations, for engine-side inventories
        bool fallback = false; // batch retry after evicting every eligible READY entry
        explicit operator bool() const { return status == Status::ok; }
    };
    struct Stats {
        uint64_t capacity_bytes = 0, allocated_bytes = 0, payload_bytes = 0;
        uint64_t free_bytes = 0, largest_free = 0, retired_bytes = 0;
        size_t live = 0, reserved = 0, ready = 0, held = 0, free_ranges = 0;
    };

    ExpertAllocator() = default;
    explicit ExpertAllocator(const std::vector<uint64_t>& segment_bytes);
    ExpertAllocator(const ExpertAllocator&) = delete;
    ExpertAllocator& operator=(const ExpertAllocator&) = delete;
    ExpertAllocator(ExpertAllocator&&) noexcept = default;
    ExpertAllocator& operator=(ExpertAllocator&&) noexcept = default;

    // Append only: existing handles/ranges never move. Base must be 256 B aligned;
    // tail <256 B is unusable. Caller keeps backing memory alive through all holds.
    uint32_t add_segment(uint64_t bytes);
    size_t segment_count() const { return segments_.size(); }
    uint64_t segment_bytes(uint32_t segment) const;
    uint64_t segment_usable(uint32_t segment) const;
    uint64_t segment_floor(uint32_t segment) const;
    // A byte equivalent of set_usable; failure is atomic. Shrink refuses to cut a
    // RESERVED or held range. Expand exposes empty space, never restores contents.
    Result set_segment_usable(uint32_t segment, uint64_t bytes);
    // Symmetric lower bound [floor, usable): raising floor evicts any entry
    // overlapping [0, new_floor) (refusing RESERVED or held entries atomically);
    // lowering floor exposes [new_floor, old_floor) as empty space. Alignment
    // rounds UP to `alignment` (conservative lower bound); floor == usable takes
    // back the whole segment.
    Result set_segment_floor(uint32_t segment, uint64_t bytes);

    // lookup acquires one hold, and can return RESERVED: it is NOT a cache hit
    // until READY. peek/inspect are borrowed metadata, never reader protection.
    std::optional<Allocation> lookup(Key key);
    std::optional<Allocation> peek(Key key) const;
    std::optional<Allocation> inspect(Handle handle) const;
    // Unchecked, by metadata index (the engine's slot id): only for an index it knows is live.
    const Allocation& entry(uint32_t index) const { return entries_[index].a; }
    bool retain(Handle handle);
    bool drop(Handle handle); // after engine has ordered/completed its last access
    Result reserve(Request request, const Policy& policy);
    Result reserve(Request request) { return reserve(request, Policy{}); }
    // Atomic metadata transaction, no copies issued inside. Reject duplicate keys.
    // Existing requested entries are protected before allocating ANY missing entry.
    Result reserve_all(const std::vector<Request>& requests, const Policy& policy);
    Result reserve_all(const std::vector<Request>& requests) { return reserve_all(requests, Policy{}); }
    // W226 M1: count_use adds the use to the key's heat (aged_lfu only); false moves it in the LRU list only.
    bool touch(Handle handle, bool count_use = true);
    bool demote(Handle handle);   // aged_lfu: heat 0 (S9), the latest demoted first; the key's history is kept

    // ---- W226 aged_lfu (opt-in). configure_aged_lfu throws std::invalid_argument on a bad enabled config; enabling
    // builds the heap from the live entries (MRU..LRU keep their order), disabling clears every aged_lfu state.
    void configure_aged_lfu(const AgedLfuConfig& cfg);
    const AgedLfuConfig& aged_lfu_config() const noexcept { return aged_cfg_; }
    bool aged_lfu_enabled() const noexcept { return aged_cfg_.enabled; }
    void begin_pass();             // one decode pass: older uses weigh decay times less
    void reset_heat();             // forgets every key's history (keeps the entries)
    // S2 (DESIGN_v2 1.3, T7b over 5 us/miss): within one batch (one NextN call's misses under one protect list), an
    // entry an aged_lfu reservation skipped because its layer is protected stays out of the heap until the batch ends,
    // instead of being popped and pushed again by every miss.  Any other reservation, policy, release of such an entry
    // or heap rebuild restores them first.  No effect unless aged_lfu is enabled.
    void begin_deferred_skips();
    void end_deferred_skips();
    size_t aged_lfu_deferred() const noexcept { return deferred_.size(); }
    uint64_t aged_lfu_evictions() const noexcept { return aged_evictions_; }
    uint64_t aged_lfu_evict_misses() const noexcept { return aged_evict_misses_; }
    uint64_t aged_lfu_restored_victims() const noexcept { return aged_restored_; }
    // Diagnostics/tests: the key's history heat in units of the current pass (0 when disabled or out of range), the
    // live entry's heap heat (same unit) and the internal scale.
    double aged_lfu_key_heat(Key key) const noexcept;
    double aged_lfu_entry_heat(Handle handle) const noexcept;
    double aged_lfu_scale() const noexcept { return scale_; }
    bool aged_lfu_two_speed() const noexcept { return aged_cfg_.enabled && aged_cfg_.two_speed; }
    double aged_lfu_scale_slow() const noexcept { return scale_slow_; }
    double aged_lfu_key_heat_fast(Key key) const noexcept;
    double aged_lfu_key_heat_slow(Key key) const noexcept;
    size_t aged_lfu_heap_size() const noexcept { return heap_.size(); }
    // Only the creator submits the copy and commits. READY means engine has
    // established a valid producer -> reader dependency, not a CUDA query here.
    bool commit_ready(Handle handle);
    // Invalidate immediately, reclaim only after holds reach zero. A failed or
    // never-issued copy: release, then drop its producer hold when safe.
    bool release(Handle handle);
    void invalidate_all(); // reset inventory; outstanding holds still protect ranges

    Stats stats() const;
    std::vector<Allocation> allocations() const;
    bool check_invariants(std::string& error) const;
    static std::optional<uint64_t> aligned_bytes(uint64_t bytes);
    static const char* status_name(Status status);

private:
    struct KeyHash {
        size_t operator()(Key k) const {
            const uint64_t u = (uint64_t(uint32_t(k.layer)) << 32) | uint32_t(k.expert);
            return std::hash<uint64_t>{}(u);
        }
    };
    struct Segment { uint64_t bytes = 0, usable = 0, floor = 0; std::map<uint64_t, uint64_t> free; };
    struct Entry {
        Allocation a;
        uint32_t prev = no_index, next = no_index;
        // W226 aged_lfu only (enabled == false: 0.0 / 0 / no_index / false)
        double heat = 0.0;              // S9: 0.0 after demote
        uint64_t last_clk = 0;          // tie-break: the smaller goes first
        uint32_t heap_pos = no_index;   // M4-5: != no_index exactly for live, non-retired entries
        bool demoted = false;           // Build 7b S9: keeps heat == 0.0 across 2-speed begin_pass() until count_use
    };
    struct HeapNode { double heat; uint64_t clk; uint32_t index; };
    std::vector<Segment> segments_;
    std::vector<Entry> entries_;
    std::vector<uint32_t> recycled_;
    std::unordered_map<Key, uint32_t, KeyHash> keys_;
    uint32_t head_ = no_index, tail_ = no_index;
    const std::vector<uint32_t>* sweep_order_ = nullptr;   // set only inside reserve_all's transaction
    size_t sweep_pos_ = 0;
    // W226 aged_lfu + Build 7b two_speed
    AgedLfuConfig aged_cfg_;
    std::vector<double> heat_table_;    // [max_layers * max_experts], in units of scale_ (fast table when two_speed)
    std::vector<double> heat_slow_;     // Build 7b (two_speed only): slow table, in units of scale_slow_
    double scale_ = 1.0;
    double scale_slow_ = 1.0;
    double wf_ = 0.0, ws_ = 0.0;        // Build 7b: cached alpha*(1-d_f)/scale_, (1-alpha)*(1-d_s)/scale_slow_
    uint64_t access_clk_ = 1ull << 32;
    uint64_t warm_clk_ = 1ull << 32;
    std::vector<HeapNode> heap_;
    std::vector<uint32_t> skipped_;     // M4-3: reserve_impl's work lists (capacity reserved before any pop)
    std::vector<uint32_t> chosen_;
    uint64_t aged_evictions_ = 0, aged_evict_misses_ = 0, aged_restored_ = 0;   // S3
    static constexpr uint32_t deferred_pos = no_index - 1;   // S2: heap_pos of an entry held back in deferred_
    static constexpr size_t no_slot = std::numeric_limits<size_t>::max();
    bool defer_on_ = false;
    std::vector<uint32_t> deferred_;
    std::vector<int32_t> defer_protect_;   // the protect list deferred_'s entries were skipped under
    bool in_heap(uint32_t i) const noexcept { return entries_[i].heap_pos != no_index && entries_[i].heap_pos != deferred_pos; }
    void flush_deferred() noexcept;
    size_t heat_index(Key k) const noexcept;
    double* heat_slot(Key k) noexcept;
    const double* heat_slot(Key k) const noexcept;
    void update_two_speed_weights() noexcept;
    double two_speed_score_at(size_t slot) const noexcept { return wf_ * heat_table_[slot] + ws_ * heat_slow_[slot]; }
    double two_speed_score(Key k) const noexcept;
    static bool heap_less(const HeapNode& a, const HeapNode& b) noexcept {
        if (a.heat != b.heat) return a.heat < b.heat;
        if (a.clk != b.clk) return a.clk < b.clk;
        return a.index < b.index;
    }
    HeapNode node_of(uint32_t index) const noexcept { return {entries_[index].heat, entries_[index].last_clk, index}; }
    void heap_set(size_t pos, HeapNode n) noexcept;
    void heap_sift_up(size_t pos) noexcept;
    void heap_sift_down(size_t pos) noexcept;
    void heap_push_noalloc(uint32_t index) noexcept;   // capacity must already be there
    uint32_t heap_pop_min() noexcept;
    void heap_update(uint32_t index) noexcept;
    void heap_remove(uint32_t index) noexcept;
    void rebuild_heap();
    void heap_reserve(size_t extra);
    bool valid(Handle h) const;
    bool eligible(uint32_t index, const Policy& policy) const;
    Allocation snapshot(uint32_t index) const;
    void unlink(uint32_t index);
    void link(uint32_t index, bool front);
    void reclaim(uint32_t index);
    static void free_range(Segment& segment, Range range);
    static std::optional<Range> best_fit(const std::vector<Segment>& segments, uint64_t bytes);
    std::vector<uint32_t> victims(const Policy& policy) const;
    Result reserve_impl(Request request, const Policy& policy);
    ExpertAllocator clone() const;
};

} // namespace strata::glm
