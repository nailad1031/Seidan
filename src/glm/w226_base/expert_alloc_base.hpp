#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::glm::w226_base {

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
    enum class Mode { lru, prompt_sweep };
    struct Policy {
        Mode mode = Mode::lru;
        int32_t current_layer = -1;
        // In sweep mode current_layer and current_layer+1 are always protected;
        // requested keys, protect_layers and explicit holds are protected in either mode.
        std::vector<int32_t> protect_layers;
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
    // A byte equivalent of set_usable; failure is atomic. Shrink refuses to cut a
    // RESERVED or held range. Expand exposes empty space, never restores contents.
    Result set_segment_usable(uint32_t segment, uint64_t bytes);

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
    bool touch(Handle handle);
    bool demote(Handle handle);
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
    struct Segment { uint64_t bytes = 0, usable = 0; std::map<uint64_t, uint64_t> free; };
    struct Entry {
        Allocation a;
        uint32_t prev = no_index, next = no_index;
    };
    std::vector<Segment> segments_;
    std::vector<Entry> entries_;
    std::vector<uint32_t> recycled_;
    std::unordered_map<Key, uint32_t, KeyHash> keys_;
    uint32_t head_ = no_index, tail_ = no_index;
    const std::vector<uint32_t>* sweep_order_ = nullptr;   // set only inside reserve_all's transaction
    size_t sweep_pos_ = 0;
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

} // namespace strata::glm::w226_base
