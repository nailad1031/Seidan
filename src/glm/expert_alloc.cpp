#include "strata/glm/expert_alloc.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>

namespace strata::glm {

std::optional<uint64_t> ExpertAllocator::aligned_bytes(uint64_t bytes) {
    if (!bytes || bytes > std::numeric_limits<uint64_t>::max() - (alignment - 1)) return {};
    return (bytes + alignment - 1) & ~(alignment - 1);
}

ExpertAllocator::ExpertAllocator(const std::vector<uint64_t>& sizes) {
    for (uint64_t bytes : sizes) add_segment(bytes);
}

uint32_t ExpertAllocator::add_segment(uint64_t bytes) {
    if (segments_.size() >= no_index) throw std::length_error("too many expert segments");
    const uint64_t usable = bytes & ~(alignment - 1);
    uint64_t total = usable;
    for (const auto& s : segments_) {
        if (s.bytes > std::numeric_limits<uint64_t>::max() - total)
            throw std::overflow_error("expert segment capacity overflow");
        total += s.bytes;
    }
    Segment s{usable, usable, 0, {}};
    if (usable) s.free.emplace(0, usable);
    segments_.push_back(std::move(s));
    return static_cast<uint32_t>(segments_.size() - 1);
}

uint64_t ExpertAllocator::segment_bytes(uint32_t s) const { return segments_.at(s).bytes; }
uint64_t ExpertAllocator::segment_usable(uint32_t s) const { return segments_.at(s).usable; }
uint64_t ExpertAllocator::segment_floor(uint32_t s) const { return segments_.at(s).floor; }

bool ExpertAllocator::valid(Handle h) const {
    return h.index < entries_.size() && entries_[h.index].a.state != State::FREE &&
           entries_[h.index].a.handle == h;
}
ExpertAllocator::Allocation ExpertAllocator::snapshot(uint32_t i) const { return entries_[i].a; }
std::optional<ExpertAllocator::Allocation> ExpertAllocator::inspect(Handle h) const {
    if (!valid(h)) return {};
    return snapshot(h.index);
}
std::optional<ExpertAllocator::Allocation> ExpertAllocator::peek(Key k) const {
    const auto it = keys_.find(k);
    if (it == keys_.end()) return {};
    return snapshot(it->second);
}
std::optional<ExpertAllocator::Allocation> ExpertAllocator::lookup(Key k) {
    auto a = peek(k);
    if (!a || !retain(a->handle)) return {};
    return snapshot(a->handle.index);
}
bool ExpertAllocator::retain(Handle h) {
    if (!valid(h)) return false;
    auto& a = entries_[h.index].a;
    if (a.retired || a.holds == std::numeric_limits<uint32_t>::max()) return false;
    ++a.holds;
    return true;
}
bool ExpertAllocator::drop(Handle h) {
    if (!valid(h) || entries_[h.index].a.holds == 0) return false;
    auto& a = entries_[h.index].a;
    --a.holds;
    if (a.retired && a.holds == 0) reclaim(h.index);
    return true;
}

void ExpertAllocator::unlink(uint32_t i) {
    auto& e = entries_[i];
    if (e.prev != no_index) entries_[e.prev].next = e.next; else head_ = e.next;
    if (e.next != no_index) entries_[e.next].prev = e.prev; else tail_ = e.prev;
    e.prev = e.next = no_index;
}
void ExpertAllocator::link(uint32_t i, bool front) {
    auto& e = entries_[i];
    if (front) {
        e.next = head_; e.prev = no_index;
        if (head_ != no_index) entries_[head_].prev = i; else tail_ = i;
        head_ = i;
    } else {
        e.prev = tail_; e.next = no_index;
        if (tail_ != no_index) entries_[tail_].next = i; else head_ = i;
        tail_ = i;
    }
}
bool ExpertAllocator::touch(Handle h, bool count_use) {
    if (!valid(h) || entries_[h.index].a.retired) return false;
    unlink(h.index); link(h.index, true);
    if (aged_cfg_.enabled && count_use) {             // W226 M1: a genuine decode use only
        auto& e = entries_[h.index];
        if (!aged_cfg_.two_speed) {
            if (double* ht = heat_slot(e.a.key)) {
                *ht += scale_;
                e.heat = *ht;
            }
        } else {
            if (const size_t slot = heat_index(e.a.key); slot != no_slot) {
                heat_table_[slot] += scale_;
                heat_slow_[slot] += scale_slow_;
                e.heat = two_speed_score_at(slot);
            } else {
                e.heat = 0.0;
            }
            e.demoted = false;
        }
        e.last_clk = ++access_clk_;
        if (in_heap(h.index)) heap_update(h.index);
    }
    return true;
}
bool ExpertAllocator::demote(Handle h) {
    if (!valid(h) || entries_[h.index].a.retired) return false;
    unlink(h.index); link(h.index, false);
    if (aged_cfg_.enabled) {                          // W226 S9: heat 0, the latest demoted goes first; history kept
        auto& e = entries_[h.index];
        e.heat = 0.0;
        e.demoted = true;
        e.last_clk = --warm_clk_;
        if (in_heap(h.index)) heap_update(h.index);
    }
    return true;
}

// ---- W226 aged_lfu + Build 7b two_speed: an indexed binary min-heap over the live, non-retired entries ordered by (heat, last_clk, index).
size_t ExpertAllocator::heat_index(Key k) const noexcept {
    if (!aged_cfg_.enabled) return no_slot;
    if (k.layer < 0 || k.layer >= aged_cfg_.max_layers || k.expert < 0 || k.expert >= aged_cfg_.max_experts) return no_slot;
    return size_t(k.layer) * size_t(aged_cfg_.max_experts) + size_t(k.expert);
}
double* ExpertAllocator::heat_slot(Key k) noexcept {
    const size_t idx = heat_index(k);
    return idx == no_slot ? nullptr : &heat_table_[idx];
}
const double* ExpertAllocator::heat_slot(Key k) const noexcept {
    const size_t idx = heat_index(k);
    return idx == no_slot ? nullptr : &heat_table_[idx];
}
void ExpertAllocator::update_two_speed_weights() noexcept {
    wf_ = aged_cfg_.alpha * (1.0 - aged_cfg_.decay_fast) / scale_;
    ws_ = (1.0 - aged_cfg_.alpha) * (1.0 - aged_cfg_.decay_slow) / scale_slow_;
}
double ExpertAllocator::two_speed_score(Key k) const noexcept {
    const size_t slot = heat_index(k);
    return slot == no_slot ? 0.0 : two_speed_score_at(slot);
}
void ExpertAllocator::heap_set(size_t pos, HeapNode n) noexcept {
    heap_[pos] = n;
    entries_[n.index].heap_pos = static_cast<uint32_t>(pos);
}
void ExpertAllocator::heap_sift_up(size_t pos) noexcept {
    const HeapNode n = heap_[pos];
    while (pos > 0) {
        const size_t parent = (pos - 1) / 2;
        if (!heap_less(n, heap_[parent])) break;
        heap_set(pos, heap_[parent]);
        pos = parent;
    }
    heap_set(pos, n);
}
void ExpertAllocator::heap_sift_down(size_t pos) noexcept {
    const size_t n_heap = heap_.size();
    const HeapNode n = heap_[pos];
    for (;;) {
        size_t child = 2 * pos + 1;
        if (child >= n_heap) break;
        if (child + 1 < n_heap && heap_less(heap_[child + 1], heap_[child])) ++child;
        if (!heap_less(heap_[child], n)) break;
        heap_set(pos, heap_[child]);
        pos = child;
    }
    heap_set(pos, n);
}
void ExpertAllocator::heap_push_noalloc(uint32_t i) noexcept {
    // The capacity was reserved before (heap_reserve): push_back does not reallocate, so it cannot throw.
    heap_.push_back(node_of(i));
    heap_sift_up(heap_.size() - 1);
}
uint32_t ExpertAllocator::heap_pop_min() noexcept {
    const uint32_t top = heap_.front().index;
    const HeapNode last = heap_.back();
    heap_.pop_back();
    entries_[top].heap_pos = no_index;
    if (!heap_.empty()) {
        heap_set(0, last);
        heap_sift_down(0);
    }
    return top;
}
void ExpertAllocator::heap_update(uint32_t i) noexcept {
    const size_t pos = entries_[i].heap_pos;
    heap_[pos] = node_of(i);
    heap_sift_up(pos);
    heap_sift_down(entries_[i].heap_pos);
}
void ExpertAllocator::heap_remove(uint32_t i) noexcept {
    const size_t pos = entries_[i].heap_pos;
    const HeapNode last = heap_.back();
    heap_.pop_back();
    entries_[i].heap_pos = no_index;
    if (pos < heap_.size()) {
        heap_set(pos, last);
        heap_sift_up(pos);
        heap_sift_down(entries_[last.index].heap_pos);
    }
}
void ExpertAllocator::heap_reserve(size_t extra) {
    const size_t need = entries_.size() + extra;
    if (heap_.capacity() < need) heap_.reserve(std::max(heap_.capacity() * 2, need));
    if (skipped_.capacity() < need) skipped_.reserve(need);
    if (chosen_.capacity() < need) chosen_.reserve(need);
}
void ExpertAllocator::flush_deferred() noexcept {
    for (uint32_t i : deferred_) { entries_[i].heap_pos = no_index; heap_push_noalloc(i); }
    deferred_.clear();
}
void ExpertAllocator::begin_deferred_skips() {
    flush_deferred();
    defer_on_ = aged_cfg_.enabled;
    if (defer_on_ && deferred_.capacity() < entries_.size() + 1) deferred_.reserve(entries_.size() + 1);
}
void ExpertAllocator::end_deferred_skips() {
    flush_deferred();
    defer_on_ = false;
}
void ExpertAllocator::rebuild_heap() {
    heap_reserve(1);
    deferred_.clear();                                // every live entry is pushed below
    heap_.clear();
    for (auto& e : entries_) e.heap_pos = no_index;
    for (uint32_t i = 0; i < entries_.size(); ++i)
        if (entries_[i].a.state != State::FREE && !entries_[i].a.retired) heap_push_noalloc(i);
}
void ExpertAllocator::configure_aged_lfu(const AgedLfuConfig& cfg) {
    if (cfg.enabled) {
        if (cfg.max_layers <= 0 || cfg.max_experts <= 0)
            throw std::invalid_argument("aged_lfu: decay must be in [0.50, 0.999], max_layers and max_experts > 0");
        if (!cfg.two_speed) {
            if (!std::isfinite(cfg.decay) || cfg.decay < 0.50 || cfg.decay > 0.999)
                throw std::invalid_argument("aged_lfu: decay must be in [0.50, 0.999], max_layers and max_experts > 0");
        } else {
            TwoSpeedConfig ts{true, cfg.decay_fast, cfg.decay_slow, cfg.alpha};
            std::string ts_err;
            if (!validate_two_speed_config(ts, ts_err)) throw std::invalid_argument(ts_err);
        }
    }
    if (cfg.enabled) {                                // allocate first: a bad_alloc leaves the old state
        const size_t n_slots = size_t(cfg.max_layers) * size_t(cfg.max_experts);
        std::vector<double> table(n_slots, 0.0);
        std::vector<double> table_slow;
        if (cfg.two_speed) table_slow.assign(n_slots, 0.0);
        const size_t cap = std::max<size_t>(entries_.size() + 1, 256);
        heap_.reserve(cap); skipped_.reserve(cap); chosen_.reserve(cap);
        heat_table_.swap(table);
        heat_slow_.swap(table_slow);
    }
    aged_evictions_ = aged_evict_misses_ = aged_restored_ = 0;
    deferred_.clear(); defer_on_ = false;
    for (auto& e : entries_) { e.heat = 0.0; e.last_clk = 0; e.heap_pos = no_index; e.demoted = false; }
    scale_ = 1.0; scale_slow_ = 1.0; wf_ = 0.0; ws_ = 0.0;
    access_clk_ = 1ull << 32; warm_clk_ = 1ull << 32;
    heap_.clear(); skipped_.clear(); chosen_.clear();
    if (!cfg.enabled) {
        aged_cfg_ = AgedLfuConfig{};
        std::vector<double>().swap(heat_table_);
        std::vector<double>().swap(heat_slow_);
        std::vector<HeapNode>().swap(heap_);
        std::vector<uint32_t>().swap(skipped_);
        return;
    }
    aged_cfg_ = cfg;
    if (aged_cfg_.two_speed) update_two_speed_weights();
    // S1: from the live entries, MRU (head) .. LRU (tail): heat 0 and a decreasing clock, so right after the switch the
    // victim order is the LRU order (no cache rebuild, the W14 elastic segments stay).
    for (uint32_t i = head_; i != no_index; i = entries_[i].next) {
        entries_[i].last_clk = --warm_clk_;
        heap_push_noalloc(i);
    }
}
void ExpertAllocator::begin_pass() {
    if (!aged_cfg_.enabled) return;
    if (!aged_cfg_.two_speed) {
        scale_ /= aged_cfg_.decay;
        if (scale_ > 1e30) {                              // N1: renormalize (both stores scaled alike, order kept)
            const double inv = 1.0 / scale_;
            for (double& h : heat_table_) { h *= inv; if (h < 1e-18) h = 0.0; }
            for (auto& e : entries_) if (e.heat > 0.0) { e.heat *= inv; if (e.heat < 1e-18) e.heat = 0.0; }
            scale_ = 1.0;
            rebuild_heap();
        }
        return;
    }
    // Build 7b: 2-speed heat (fast + slow decay). Each scale renormalizes independently at > 1e30 (clipped at 1e-18).
    // Because decay_fast != decay_slow, resident scores can invert across a pass boundary; refresh live scores in-place
    // (preserving demoted entries at 0.0) and Floyd-heapify in O(N) with zero allocations.
    scale_ /= aged_cfg_.decay_fast;
    if (scale_ > 1e30) {
        const double inv = 1.0 / scale_;
        for (double& h : heat_table_) { h *= inv; if (h < 1e-18) h = 0.0; }
        scale_ = 1.0;
    }
    scale_slow_ /= aged_cfg_.decay_slow;
    if (scale_slow_ > 1e30) {
        const double inv = 1.0 / scale_slow_;
        for (double& h : heat_slow_) { h *= inv; if (h < 1e-18) h = 0.0; }
        scale_slow_ = 1.0;
    }
    update_two_speed_weights();
    if (!deferred_.empty()) flush_deferred();
    const size_t n = heap_.size();
    for (size_t q = 0; q < n; ++q) {
        const uint32_t i = heap_[q].index;
        auto& e = entries_[i];
        e.heat = e.demoted ? 0.0 : two_speed_score(e.a.key);
        heap_[q].heat = e.heat;
    }
    for (size_t q = n / 2; q > 0; --q) heap_sift_down(q - 1);
}
void ExpertAllocator::reset_heat() {
    if (!aged_cfg_.enabled) return;
    std::fill(heat_table_.begin(), heat_table_.end(), 0.0);
    scale_ = 1.0;
    if (aged_cfg_.two_speed) {
        std::fill(heat_slow_.begin(), heat_slow_.end(), 0.0);
        scale_slow_ = 1.0;
        update_two_speed_weights();
    }
    for (auto& e : entries_) { e.heat = 0.0; e.demoted = false; }
    rebuild_heap();
}
double ExpertAllocator::aged_lfu_key_heat(Key k) const noexcept {
    if (!aged_cfg_.enabled) return 0.0;
    if (aged_cfg_.two_speed) return two_speed_score(k);
    const double* ht = heat_slot(k);
    return ht ? *ht / scale_ : 0.0;
}
double ExpertAllocator::aged_lfu_entry_heat(Handle h) const noexcept {
    if (!aged_cfg_.enabled || !valid(h)) return 0.0;
    return aged_cfg_.two_speed ? entries_[h.index].heat : entries_[h.index].heat / scale_;
}
double ExpertAllocator::aged_lfu_key_heat_fast(Key k) const noexcept {
    const size_t slot = heat_index(k);
    return slot == no_slot ? 0.0 : heat_table_[slot] / scale_;
}
double ExpertAllocator::aged_lfu_key_heat_slow(Key k) const noexcept {
    if (!aged_cfg_.enabled || !aged_cfg_.two_speed) return 0.0;
    const size_t slot = heat_index(k);
    return slot == no_slot ? 0.0 : heat_slow_[slot] / scale_slow_;
}
bool ExpertAllocator::commit_ready(Handle h) {
    if (!valid(h)) return false;
    auto& a = entries_[h.index].a;
    if (a.retired || a.state != State::RESERVED || a.holds == 0) return false;
    a.state = State::READY;
    return true;
}

void ExpertAllocator::free_range(Segment& s, Range r) {
    auto next = s.free.lower_bound(r.offset);
    if (next != s.free.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == r.offset) {
            r.offset = prev->first; r.bytes += prev->second; s.free.erase(prev);
        }
    }
    if (next != s.free.end() && r.offset + r.bytes == next->first) {
        r.bytes += next->second; s.free.erase(next);
    }
    s.free.emplace(r.offset, r.bytes);
}
void ExpertAllocator::reclaim(uint32_t i) {
    auto& a = entries_[i].a;
    free_range(segments_[a.range.segment], a.range);
    const auto h = a.handle;
    a = Allocation{}; a.handle = h;
    entries_[i].heat = 0.0; entries_[i].last_clk = 0; entries_[i].heap_pos = no_index; entries_[i].demoted = false;   // W226 M4-4
    // Never wrap a generation: the exhausted metadata index stays FREE forever.
    if (h.generation != std::numeric_limits<uint64_t>::max()) recycled_.push_back(i);
}
bool ExpertAllocator::release(Handle h) {
    if (!valid(h)) return false;
    auto& a = entries_[h.index].a;
    if (a.retired) return false;
    keys_.erase(a.key); unlink(h.index);
    if (entries_[h.index].heap_pos == deferred_pos) {   // W226 S2: held back by a batch: just leave the list
        deferred_.erase(std::find(deferred_.begin(), deferred_.end(), h.index));
        entries_[h.index].heap_pos = no_index;
    } else if (entries_[h.index].heap_pos != no_index) heap_remove(h.index);   // W226: a retired entry leaves the heap
    a.retired = true;
    if (a.holds == 0) reclaim(h.index);
    return true;
}
void ExpertAllocator::invalidate_all() {
    while (head_ != no_index) release(entries_[head_].a.handle);
}

bool ExpertAllocator::eligible(uint32_t i, const Policy& p) const {
    const auto& a = entries_[i].a;
    if (a.state != State::READY || a.retired || a.holds) return false;
    if (std::find(p.protect_layers.begin(), p.protect_layers.end(), a.key.layer) != p.protect_layers.end()) return false;
    if (p.mode == Mode::prompt_sweep && p.current_layer >= 0 &&
        (a.key.layer == p.current_layer || int64_t(a.key.layer) == int64_t(p.current_layer) + 1)) return false;
    return true;
}
std::vector<uint32_t> ExpertAllocator::victims(const Policy& p) const {
    std::vector<uint32_t> out;
    for (uint32_t i = tail_; i != no_index; i = entries_[i].prev)
        if (eligible(i, p)) out.push_back(i);
    if (p.mode == Mode::prompt_sweep) {
        // LRU breaks ties within a finished layer / same future layer.
        std::stable_sort(out.begin(), out.end(), [&](uint32_t a, uint32_t b) {
            const int32_t la = entries_[a].a.key.layer, lb = entries_[b].a.key.layer;
            const bool fa = la < p.current_layer, fb = lb < p.current_layer;
            if (fa != fb) return fa;
            return !fa && la > lb;
        });
    }
    return out;
}

std::optional<ExpertAllocator::Range> ExpertAllocator::best_fit(const std::vector<Segment>& ss, uint64_t bytes) {
    std::optional<Range> best;
    uint64_t waste = std::numeric_limits<uint64_t>::max();
    for (uint32_t i = 0; i < ss.size(); ++i) {
        for (const auto& f : ss[i].free) {
            if (f.second >= bytes && f.second - bytes < waste) {
                best = Range{i, f.first, bytes}; waste = f.second - bytes;
                if (waste == 0) return best;
            }
        }
    }
    return best;
}

ExpertAllocator::Result ExpertAllocator::reserve_impl(Request r, const Policy& p) {
    Result out;
    const auto bytes = aligned_bytes(r.bytes);
    if (r.key.layer < 0 || r.key.expert < 0 || !bytes) { out.status = Status::invalid_request; return out; }
    if (const auto old = peek(r.key)) {
        if (old->payload_bytes != r.bytes) { out.status = Status::size_mismatch; return out; }
        if (!retain(old->handle)) { out.status = Status::busy; return out; }
        touch(old->handle, p.count_use);              // W226 M1: no heat unless a genuine decode use
        out.reservations.push_back({snapshot(old->handle.index), false}); return out;
    }
    if (std::none_of(segments_.begin(), segments_.end(), [&](const Segment& s) { return s.usable - s.floor >= *bytes; })) {
        out.status = Status::too_large; return out;
    }
    // W226 M4-3: every push below (victim lists, heap restores, the new entry) fits in capacity reserved here, before
    // anything is popped, so the restores cannot throw.
    if (aged_cfg_.enabled) heap_reserve(1);
    auto range = best_fit(segments_, *bytes);
    std::vector<uint32_t>& chosen = chosen_;
    chosen.clear();
    const bool use_aged = p.mode == Mode::aged_lfu && aged_cfg_.enabled;
    // S2: a batch keeps its skipped protected entries out only for reservations under the same protect list
    const bool defer = use_aged && defer_on_ && (deferred_.empty() || defer_protect_ == p.protect_layers);
    if (!defer && !deferred_.empty()) flush_deferred();
    if (defer && deferred_.empty()) defer_protect_ = p.protect_layers;   // before any pop (these may allocate)
    if (defer && deferred_.capacity() < entries_.size() + 1) deferred_.reserve(std::max(deferred_.capacity() * 2, entries_.size() + 1));
    // M4-2: aged_lfu pops its candidates from the heap; on both failure exits (no range / busy) they go back.
    struct HeapRestoreGuard {
        ExpertAllocator* self = nullptr;
        bool active = false;
        ~HeapRestoreGuard() {
            if (!active) return;
            for (uint32_t s : self->skipped_) self->heap_push_noalloc(s);
            self->skipped_.clear();
            for (uint32_t c : self->chosen_) self->heap_push_noalloc(c);
        }
    } guard{this, false};
    if (!range) {
        // Plan without touching the free lists: no eligible eviction is published on failure. No free range fits, so
        // the only block that can fit after a new victim is the one around it: its range coalesced with the free
        // ranges and the earlier victims next to it (the free lists hold no two adjacent ranges). That block is what
        // best_fit over a free-list copy with every chosen victim freed would return.
        auto try_victim = [&](uint32_t i) {
            chosen.push_back(i);
            const Range v = entries_[i].a.range;
            const auto& free = segments_[v.segment].free;
            uint64_t lo = v.offset, hi = v.offset + v.bytes;
            for (bool grew = true; grew;) {
                grew = false;
                if (auto it = free.lower_bound(lo); it != free.begin() && std::prev(it)->first + std::prev(it)->second == lo) {
                    lo = std::prev(it)->first; grew = true;
                }
                if (auto it = free.find(hi); it != free.end()) { hi += it->second; grew = true; }
                for (uint32_t c : chosen) {
                    const Range& o = entries_[c].a.range;
                    if (o.segment != v.segment) continue;
                    if (o.offset + o.bytes == lo) { lo = o.offset; grew = true; }
                    if (o.offset == hi) { hi += o.bytes; grew = true; }
                }
            }
            if (hi - lo >= *bytes) range = Range{v.segment, lo, *bytes};
        };
        if (p.mode == Mode::lru || (p.mode == Mode::aged_lfu && !aged_cfg_.enabled)) {
            // Decode usually needs only one or two victims. Do not collect the
            // entire cache's LRU on every miss on the host's critical path.
            // (W226 M4-1: aged_lfu while not configured is this branch, byte for byte.)
            for (uint32_t i = tail_; i != no_index; i = entries_[i].prev) {
                if (eligible(i, p)) try_victim(i);
                if (range) break;
            }
        } else if (use_aged) {
            // W226: the least decayed use first; ineligible ones (holds, RESERVED, protected layers) are set aside and
            // pushed back whatever happens.
            skipped_.clear();
            guard.active = true;
            while (!heap_.empty() && !range) {
                const uint32_t i = heap_pop_min();
                if (!eligible(i, p)) {
                    const int32_t layer = entries_[i].a.key.layer;
                    if (defer && std::find(p.protect_layers.begin(), p.protect_layers.end(), layer) != p.protect_layers.end()) {
                        deferred_.push_back(i);       // capacity reserved above (no reallocation)
                        entries_[i].heap_pos = deferred_pos;
                    } else skipped_.push_back(i);
                    continue;
                }
                try_victim(i);
            }
            for (uint32_t s : skipped_) heap_push_noalloc(s);
            skipped_.clear();
            // S3-opt: a chosen victim outside the range finally made stays (back into the heap). The range starts at lo,
            // the left end of the maximal block of free ranges and chosen victims around it, so the kept victims and the
            // free ranges still cover [lo, lo + need) and free.find(lo) below finds a range of at least need.
            if (range && chosen.size() > 1) {
                const uint32_t seg = range->segment;
                const uint64_t lo = range->offset, hi = lo + range->bytes;
                size_t keep_n = 0;
                for (uint32_t c : chosen) {
                    const Range& o = entries_[c].a.range;
                    if (o.segment == seg && o.offset < hi && o.offset + o.bytes > lo) chosen[keep_n++] = c;
                    else { heap_push_noalloc(c); ++aged_restored_; }
                }
                chosen.resize(keep_n);
            }
        } else if (sweep_order_) {
            // reserve_all's order, computed once: entries leave it (evicted, reserved, held) and never come back
            // within one transaction, and the rest keep their relative order.
            for (; sweep_pos_ < sweep_order_->size() && !range; ++sweep_pos_) {
                const uint32_t i = (*sweep_order_)[sweep_pos_];
                if (eligible(i, p)) try_victim(i);
            }
        } else {
            for (uint32_t i : victims(p)) { try_victim(i); if (range) break; }
        }
        if (!range) {
            uint64_t free = 0;
            for (const auto& s : segments_) for (const auto& f : s.free) free += f.second;
            for (uint32_t c : chosen) free += entries_[c].a.range.bytes;
            out.status = free >= *bytes ? Status::fragmented : Status::no_space;
            return out;
        }
    }
    const bool can_recycle_victim = std::any_of(chosen.begin(), chosen.end(), [&](uint32_t i) {
        return entries_[i].a.handle.generation != std::numeric_limits<uint64_t>::max();
    });
    if (recycled_.empty() && entries_.size() >= no_index && !can_recycle_victim) {
        out.status = Status::busy; return out;
    }
    guard.active = false;                             // M4-2: from here the chosen victims are released for good
    if (use_aged && !chosen.empty()) { ++aged_evict_misses_; aged_evictions_ += chosen.size(); }
    for (uint32_t i : chosen) {
        out.evicted.push_back(snapshot(i)); release(entries_[i].a.handle);
    }
    auto& free = segments_[range->segment].free;
    auto f = free.find(range->offset);
    const uint64_t remainder = f->second - range->bytes;
    free.erase(f);
    if (remainder) free.emplace(range->offset + range->bytes, remainder);
    uint32_t i;
    if (recycled_.empty()) {
        if (entries_.size() >= no_index) throw std::length_error("expert handle indices exhausted");
        i = static_cast<uint32_t>(entries_.size()); entries_.emplace_back();
        entries_[i].a.handle = Handle{i, 0};
    } else { i = recycled_.back(); recycled_.pop_back(); }
    const Handle h{i, entries_[i].a.handle.generation + 1};
    entries_[i].a = Allocation{h, r.key, *range, r.bytes, State::RESERVED, 1, false};
    entries_[i].heat = 0.0; entries_[i].last_clk = 0; entries_[i].heap_pos = no_index; entries_[i].demoted = false;
    keys_.emplace(r.key, i); link(i, true);
    if (aged_cfg_.enabled) {                          // W226 M2: only a demand miss (count_use) adds its use
        double hval = 0.0;
        if (!aged_cfg_.two_speed) {
            if (double* ht = heat_slot(r.key)) {
                if (p.count_use) *ht += scale_;
                hval = *ht;
            }
        } else {
            if (const size_t slot = heat_index(r.key); slot != no_slot) {
                if (p.count_use) {
                    heat_table_[slot] += scale_;
                    heat_slow_[slot] += scale_slow_;
                }
                hval = two_speed_score_at(slot);
            }
        }
        entries_[i].heat = hval;
        entries_[i].last_clk = ++access_clk_;
        heap_push_noalloc(i);
    }
    out.reservations.push_back({snapshot(i), true}); return out;
}

ExpertAllocator::Result ExpertAllocator::reserve(Request r, const Policy& p) { return reserve_impl(r, p); }
ExpertAllocator ExpertAllocator::clone() const {
    ExpertAllocator c;
    c.segments_ = segments_; c.entries_ = entries_; c.recycled_ = recycled_; c.keys_ = keys_;
    c.head_ = head_; c.tail_ = tail_;
    c.aged_cfg_ = aged_cfg_; c.heat_table_ = heat_table_; c.scale_ = scale_;
    c.heat_slow_ = heat_slow_; c.scale_slow_ = scale_slow_; c.wf_ = wf_; c.ws_ = ws_;
    c.access_clk_ = access_clk_; c.warm_clk_ = warm_clk_; c.heap_ = heap_;
    c.aged_evictions_ = aged_evictions_; c.aged_evict_misses_ = aged_evict_misses_; c.aged_restored_ = aged_restored_;
    return c;
}
ExpertAllocator::Result ExpertAllocator::reserve_all(const std::vector<Request>& rr, const Policy& p) {
    flush_deferred();                                 // W226 S2: the transaction's copy starts from a whole heap
    Result out;
    std::set<std::pair<int32_t, int32_t>> seen;
    for (const auto& r : rr) {
        if (r.key.layer < 0 || r.key.expert < 0 || !aligned_bytes(r.bytes) ||
            !seen.emplace(r.key.layer, r.key.expert).second) {
            out.status = Status::invalid_request; return out;
        }
        if (const auto a = peek(r.key); a && a->payload_bytes != r.bytes) {
            out.status = Status::size_mismatch; return out;
        }
    }
    // Pre-hold existing requested keys, even ones later in the input vector.
    auto run = [&](ExpertAllocator& c, bool fallback) {
        Result result;
        result.fallback = fallback;
        std::vector<Handle> guards;
        for (const auto& r : rr) {
            if (const auto a = c.lookup(r.key)) guards.push_back(a->handle);
            else if (c.peek(r.key)) { result.status = Status::busy; return result; }
        }
        if (fallback) {
            for (uint32_t i : c.victims(p)) {
                result.evicted.push_back(c.snapshot(i)); c.release(c.entries_[i].a.handle);
            }
        }
        // One sweep order for the whole transaction instead of collecting and sorting the cache per miss.
        std::vector<uint32_t> order;
        if (p.mode == Mode::prompt_sweep) { order = c.victims(p); c.sweep_order_ = &order; c.sweep_pos_ = 0; }
        struct Clear { ExpertAllocator& c; ~Clear() { c.sweep_order_ = nullptr; } } clear{c};
        for (const auto& r : rr) {
            auto one = c.reserve_impl(r, p);
            if (!one) { result.status = one.status; return result; }
            result.reservations.push_back(one.reservations.front());
            result.evicted.insert(result.evicted.end(), one.evicted.begin(), one.evicted.end());
        }
        for (Handle h : guards) c.drop(h);
        for (auto& r : result.reservations) r.allocation = *c.inspect(r.allocation.handle);
        return result;
    };
    auto candidate = clone();
    out = run(candidate, false);
    if (!out && out.status == Status::fragmented) {
        candidate = clone(); out = run(candidate, true);
    }
    if (!out) { out.reservations.clear(); out.evicted.clear(); return out; }
    *this = std::move(candidate);
    return out;
}

ExpertAllocator::Result ExpertAllocator::set_segment_usable(uint32_t id, uint64_t bytes) {
    Result out;
    if (id >= segments_.size() || bytes > segments_[id].bytes) {
        out.status = Status::invalid_request; return out;
    }
    bytes &= ~(alignment - 1);
    if (bytes < segments_[id].floor) {
        out.status = Status::invalid_request; return out;
    }
    std::vector<uint32_t> cut;
    for (uint32_t i = 0; i < entries_.size(); ++i) {
        const auto& a = entries_[i].a;
        if (a.state == State::FREE || a.range.segment != id || a.range.offset + a.range.bytes <= bytes) continue;
        if (a.holds || a.state == State::RESERVED) { out.status = Status::busy; return out; }
        cut.push_back(i);
    }
    for (uint32_t i : cut) { out.evicted.push_back(snapshot(i)); release(entries_[i].a.handle); }
    auto& s = segments_[id];
    const uint64_t old = s.usable;
    if (bytes > old) free_range(s, Range{id, old, bytes - old});
    else {
        for (auto it = s.free.begin(); it != s.free.end();) {
            if (it->first >= bytes) it = s.free.erase(it);
            else { it->second = std::min(it->second, bytes - it->first); ++it; }
        }
    }
    s.usable = bytes;
    return out;
}

ExpertAllocator::Result ExpertAllocator::set_segment_floor(uint32_t id, uint64_t bytes) {
    Result out;
    if (id >= segments_.size() || bytes > segments_[id].usable) {
        out.status = Status::invalid_request; return out;
    }
    // Round up to alignment (conservative lower bound); since s.usable is already aligned, bytes <= s.usable still holds.
    bytes = (bytes + alignment - 1) & ~(alignment - 1);
    if (bytes == segments_[id].floor) return out;
    if (bytes > segments_[id].floor) {
        std::vector<uint32_t> cut;
        for (uint32_t i = 0; i < entries_.size(); ++i) {
            const auto& a = entries_[i].a;
            if (a.state == State::FREE || a.range.segment != id || a.range.offset >= bytes) continue;
            if (a.holds || a.state == State::RESERVED) { out.status = Status::busy; return out; }
            cut.push_back(i);
        }
        for (uint32_t i : cut) { out.evicted.push_back(snapshot(i)); release(entries_[i].a.handle); }
        auto& s = segments_[id];
        for (auto it = s.free.begin(); it != s.free.end();) {
            const uint64_t end = it->first + it->second;
            if (end <= bytes) {
                it = s.free.erase(it);
            } else if (it->first < bytes) {
                const uint64_t rem = end - bytes;
                s.free.erase(it);
                s.free.emplace(bytes, rem);
                break;
            } else {
                break;
            }
        }
        s.floor = bytes;
    } else {
        auto& s = segments_[id];
        const uint64_t old = s.floor;
        s.floor = bytes;
        free_range(s, Range{id, bytes, old - bytes});
    }
    return out;
}

ExpertAllocator::Stats ExpertAllocator::stats() const {
    Stats st;
    for (const auto& s : segments_) {
        st.capacity_bytes += s.usable - s.floor;
        st.free_ranges += s.free.size();
        for (const auto& f : s.free) { st.free_bytes += f.second; st.largest_free = std::max(st.largest_free, f.second); }
    }
    for (const auto& e : entries_) {
        const auto& a = e.a;
        if (a.state == State::FREE) continue;
        ++st.live; st.allocated_bytes += a.range.bytes; st.payload_bytes += a.payload_bytes;
        if (a.state == State::RESERVED) ++st.reserved; else ++st.ready;
        if (a.holds) ++st.held;
        if (a.retired) st.retired_bytes += a.range.bytes;
    }
    return st;
}
std::vector<ExpertAllocator::Allocation> ExpertAllocator::allocations() const {
    std::vector<Allocation> out;
    for (const auto& e : entries_) if (e.a.state != State::FREE) out.push_back(e.a);
    return out;
}

bool ExpertAllocator::check_invariants(std::string& error) const {
    auto fail = [&](const char* why) { error = why; return false; };
    std::set<uint32_t> linked, recycled;
    uint32_t previous = no_index;
    for (uint32_t i = head_; i != no_index; i = entries_[i].next) {
        if (i >= entries_.size() || !linked.insert(i).second) return fail("LRU cycle/index");
        const auto& e = entries_[i];
        if (e.prev != previous || e.a.state == State::FREE || e.a.retired) return fail("LRU membership/link");
        previous = i;
    }
    if (previous != tail_) return fail("LRU tail");
    for (uint32_t i : recycled_)
        if (i >= entries_.size() || entries_[i].a.state != State::FREE || !recycled.insert(i).second)
            return fail("recycled index");
    size_t mapped = 0;
    std::vector<std::vector<std::pair<uint64_t, uint64_t>>> intervals(segments_.size());
    for (uint32_t i = 0; i < entries_.size(); ++i) {
        const auto& a = entries_[i].a;
        if (a.state == State::FREE) {
            if (a.holds || a.retired || linked.count(i)) return fail("FREE hold/link");
            if (a.handle.generation != std::numeric_limits<uint64_t>::max() && !recycled.count(i))
                return fail("FREE not recyclable");
            continue;
        }
        if (a.handle.index != i || !a.handle.generation || a.range.segment >= segments_.size() ||
            !a.range.bytes || a.range.offset % alignment || a.range.bytes % alignment ||
            !a.payload_bytes || a.payload_bytes > a.range.bytes) return fail("allocation shape");
        const auto aligned = aligned_bytes(a.payload_bytes);
        if (!aligned || *aligned != a.range.bytes) return fail("payload rounding");
        if (a.retired) {
            if (!a.holds || linked.count(i)) return fail("retired lifetime");
        } else {
            const auto it = keys_.find(a.key);
            if (it == keys_.end() || it->second != i || !linked.count(i)) return fail("key/LRU mapping");
            ++mapped;
        }
        intervals[a.range.segment].emplace_back(a.range.offset, a.range.bytes);
    }
    if (mapped != keys_.size()) return fail("extra key mapping");
    // W226 M4-5: the aged_lfu heap holds exactly the live, non-retired entries, each once, in heap order
    if (!aged_cfg_.enabled) {
        if (!heap_.empty() || !heat_table_.empty() || !heat_slow_.empty()) return fail("aged_lfu state while disabled");
        for (const auto& e : entries_) if (e.heap_pos != no_index) return fail("heap_pos while disabled");
    } else {
        if (heat_table_.size() != size_t(aged_cfg_.max_layers) * size_t(aged_cfg_.max_experts)) return fail("heat table size");
        if (!aged_cfg_.two_speed) {
            if (!heat_slow_.empty()) return fail("two_speed table while single-speed");
        } else {
            if (heat_slow_.size() != heat_table_.size()) return fail("two_speed heat table size");
            if (!std::isfinite(scale_) || scale_ < 1.0 || !std::isfinite(scale_slow_) || scale_slow_ < 1.0)
                return fail("two_speed scale");
            if (!std::isfinite(wf_) || wf_ <= 0.0 || !std::isfinite(ws_) || ws_ <= 0.0)
                return fail("two_speed weights");
        }
        for (uint32_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if ((e.heap_pos != no_index) != (e.a.state != State::FREE && !e.a.retired)) return fail("heap membership");
        }
        std::set<uint32_t> held_back;
        for (uint32_t i : deferred_)
            if (i >= entries_.size() || entries_[i].heap_pos != deferred_pos || !held_back.insert(i).second)
                return fail("deferred list");
        for (uint32_t i = 0; i < entries_.size(); ++i)
            if (entries_[i].heap_pos == deferred_pos && !held_back.count(i)) return fail("deferred mark");
        if (heap_.size() + deferred_.size() != mapped) return fail("heap size");
        for (size_t q = 0; q < heap_.size(); ++q) {
            const auto& n = heap_[q];
            if (n.index >= entries_.size() || entries_[n.index].heap_pos != q) return fail("heap index");
            if (n.heat != entries_[n.index].heat || n.clk != entries_[n.index].last_clk) return fail("heap key");
            if (!std::isfinite(n.heat) || n.heat < 0.0) return fail("heap heat value");
            if (aged_cfg_.two_speed) {
                const double want = entries_[n.index].demoted ? 0.0 : two_speed_score(entries_[n.index].a.key);
                if (n.heat != want) return fail("two_speed heap score");
            }
            if (q > 0 && heap_less(n, heap_[(q - 1) / 2])) return fail("heap order");
        }
    }
    for (size_t i = 0; i < segments_.size(); ++i) {
        const auto& s = segments_[i];
        if (s.floor > s.usable || s.usable > s.bytes || s.floor % alignment || s.usable % alignment) return fail("segment limit");
        bool first = true;
        uint64_t end = s.floor;
        for (const auto& f : s.free) {
            if (!f.second || f.first % alignment || f.second % alignment || f.first < s.floor || (!first && f.first <= end))
                return fail("free shape/coalescing");
            first = false; end = f.first + f.second;
            intervals[i].push_back(f);
        }
        std::sort(intervals[i].begin(), intervals[i].end());
        end = s.floor;
        for (const auto& r : intervals[i]) {
            if (r.first != end || r.first < s.floor || r.first > s.usable || r.second > s.usable - r.first) return fail("overlap/gap/bounds");
            end += r.second;
        }
        if (end != s.usable) return fail("segment accounting");
    }
    error.clear(); return true;
}

const char* ExpertAllocator::status_name(Status s) {
    switch (s) {
    case Status::ok: return "ok";
    case Status::invalid_request: return "invalid_request";
    case Status::size_mismatch: return "size_mismatch";
    case Status::too_large: return "too_large";
    case Status::no_space: return "no_space";
    case Status::fragmented: return "fragmented";
    case Status::busy: return "busy";
    }
    return "unknown";
}

} // namespace strata::glm
