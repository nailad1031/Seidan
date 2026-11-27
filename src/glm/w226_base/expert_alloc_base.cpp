#include "expert_alloc_base.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <utility>

namespace strata::glm::w226_base {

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
    Segment s{usable, usable, {}};
    if (usable) s.free.emplace(0, usable);
    segments_.push_back(std::move(s));
    return static_cast<uint32_t>(segments_.size() - 1);
}

uint64_t ExpertAllocator::segment_bytes(uint32_t s) const { return segments_.at(s).bytes; }
uint64_t ExpertAllocator::segment_usable(uint32_t s) const { return segments_.at(s).usable; }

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
bool ExpertAllocator::touch(Handle h) {
    if (!valid(h) || entries_[h.index].a.retired) return false;
    unlink(h.index); link(h.index, true); return true;
}
bool ExpertAllocator::demote(Handle h) {
    if (!valid(h) || entries_[h.index].a.retired) return false;
    unlink(h.index); link(h.index, false); return true;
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
    // Never wrap a generation: the exhausted metadata index stays FREE forever.
    if (h.generation != std::numeric_limits<uint64_t>::max()) recycled_.push_back(i);
}
bool ExpertAllocator::release(Handle h) {
    if (!valid(h)) return false;
    auto& a = entries_[h.index].a;
    if (a.retired) return false;
    keys_.erase(a.key); unlink(h.index); a.retired = true;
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
        touch(old->handle);
        out.reservations.push_back({snapshot(old->handle.index), false}); return out;
    }
    if (std::none_of(segments_.begin(), segments_.end(), [&](const Segment& s) { return s.usable >= *bytes; })) {
        out.status = Status::too_large; return out;
    }
    auto range = best_fit(segments_, *bytes);
    std::vector<uint32_t> chosen;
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
        if (p.mode == Mode::lru) {
            // Decode usually needs only one or two victims. Do not collect the
            // entire cache's LRU on every miss on the host's critical path.
            for (uint32_t i = tail_; i != no_index; i = entries_[i].prev) {
                if (eligible(i, p)) try_victim(i);
                if (range) break;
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
    keys_.emplace(r.key, i); link(i, true);
    out.reservations.push_back({snapshot(i), true}); return out;
}

ExpertAllocator::Result ExpertAllocator::reserve(Request r, const Policy& p) { return reserve_impl(r, p); }
ExpertAllocator ExpertAllocator::clone() const {
    ExpertAllocator c;
    c.segments_ = segments_; c.entries_ = entries_; c.recycled_ = recycled_; c.keys_ = keys_;
    c.head_ = head_; c.tail_ = tail_;
    return c;
}
ExpertAllocator::Result ExpertAllocator::reserve_all(const std::vector<Request>& rr, const Policy& p) {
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

ExpertAllocator::Stats ExpertAllocator::stats() const {
    Stats st;
    for (const auto& s : segments_) {
        st.capacity_bytes += s.usable;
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
    for (size_t i = 0; i < segments_.size(); ++i) {
        const auto& s = segments_[i];
        if (s.usable > s.bytes || s.usable % alignment) return fail("segment limit");
        bool first = true;
        uint64_t end = 0;
        for (const auto& f : s.free) {
            if (!f.second || f.first % alignment || f.second % alignment || (!first && f.first <= end))
                return fail("free shape/coalescing");
            first = false; end = f.first + f.second;
            intervals[i].push_back(f);
        }
        std::sort(intervals[i].begin(), intervals[i].end());
        end = 0;
        for (const auto& r : intervals[i]) {
            if (r.first != end || r.first > s.usable || r.second > s.usable - r.first) return fail("overlap/gap/bounds");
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

} // namespace strata::glm::w226_base
