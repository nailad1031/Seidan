#include "strata/glm/expert_alloc.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <list>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

using Alloc = strata::glm::ExpertAllocator;
namespace fs = std::filesystem;
namespace {
void require(bool ok, const std::string& why) { if (!ok) throw std::runtime_error(why); }
void invariant(const Alloc& a) {
    std::string err;
    const bool ok = a.check_invariants(err);
    require(ok, "invariant: " + err);
    const auto st = a.stats();
    require(st.allocated_bytes + st.free_bytes == st.capacity_bytes, "byte accounting");
    require(st.free_ranges <= st.live + a.segment_count(), "free-range bound");
}
Alloc::Allocation take(Alloc& a, int layer, int expert, uint64_t bytes, bool ready = true) {
    auto r = a.reserve({{layer, expert}, bytes});
    require(bool(r), std::string("reserve: ") + Alloc::status_name(r.status));
    auto p = r.reservations.front().allocation;
    if (ready && r.reservations.front().created) require(a.commit_ready(p.handle), "commit");
    return *a.inspect(p.handle);
}
void cache(Alloc& a, int layer, int expert, uint64_t bytes) {
    auto p = take(a, layer, expert, bytes);
    require(a.drop(p.handle), "cache drop");
}
std::string fingerprint(const Alloc& a) {
    std::ostringstream out;
    const auto st = a.stats();
    out << st.capacity_bytes << '/' << st.free_bytes << '/' << st.free_ranges;
    for (auto p : a.allocations()) out << '|' << p.handle.index << ':' << p.handle.generation << ':' << p.key.layer
        << ':' << p.key.expert << ':' << p.range.segment << ':' << p.range.offset << ':' << p.range.bytes
        << ':' << int(p.state) << ':' << p.holds << ':' << p.retired;
    return out.str();
}

void unit_tests() {
    {
        Alloc a({1025, 767});
        require(a.stats().capacity_bytes == 1536, "aligned segment tails");
        auto x = take(a, 3, 0, 257, false);
        require(x.range.bytes == 512 && x.state == Alloc::State::RESERVED, "explicit reserved state");
        auto h = a.lookup({3, 0});
        require(h && h->state == Alloc::State::RESERVED && h->holds == 2, "lookup reservation hold");
        require(a.release(x.handle) && !a.peek({3, 0}), "immediate metadata invalidation");
        require(!a.commit_ready(x.handle) && !a.retain(x.handle), "retired cannot become ready/acquired");
        auto y = take(a, 3, 0, 512);
        require(y.range.segment != x.range.segment || y.range.offset != x.range.offset, "held range not reused");
        require(a.drop(x.handle) && a.inspect(x.handle), "reader keeps retired range alive");
        require(a.drop(x.handle) && !a.inspect(x.handle), "last drop reclaims");
        auto z = take(a, 4, 0, 512);
        require(z.handle.index == x.handle.index && z.handle.generation > x.handle.generation, "generation reuse");
        require(!a.drop(x.handle) && !a.release(x.handle) && !a.touch(x.handle), "stale generation rejection");
        a.invalidate_all();
        require(a.inspect(y.handle)->retired && a.inspect(z.handle)->retired, "reset retains live readers");
        a.drop(y.handle); a.drop(z.handle); invariant(a);
        require(a.stats().free_ranges == 2, "fully coalesced segments");
    }
    {
        Alloc a({3 * 256});
        cache(a, 0, 0, 256); cache(a, 0, 1, 256); cache(a, 0, 2, 256);
        const auto first = a.peek({0, 0})->handle;
        a.touch(first); a.demote(a.peek({0, 1})->handle);
        auto r = a.reserve({{1, 0}, 256});
        require(r && r.evicted[0].key == Alloc::Key{0, 1}, "LRU touch/demote victim");
        invariant(a);
    }
    {
        Alloc a({1024});
        cache(a, 0, 0, 256); cache(a, 0, 1, 256); cache(a, 0, 2, 256); cache(a, 0, 3, 256);
        auto r = a.reserve({{1, 0}, 768});
        require(r && r.evicted.size() == 3, "multiple adjacent victims");
        const auto h = r.reservations.front().allocation.handle;
        require(!a.set_segment_usable(0, 512) && a.segment_usable(0) == 1024, "shrink refuses held reservation");
        a.release(h); a.drop(h);
        auto shrunk = a.set_segment_usable(0, 512);
        require(bool(shrunk), "quiescent shrink");
        require(bool(a.set_segment_usable(0, 1024)), "expand"); invariant(a);
    }
    {
        Alloc a({1024});
        auto x = take(a, 3, 0, 256, false); a.drop(x.handle);
        auto r = a.reserve({{4, 0}, 1024});
        require(!r && a.peek({3, 0})->state == Alloc::State::RESERVED, "unfilled reservations never evicted");
        a.release(x.handle); invariant(a);
        const auto before = fingerprint(a);
        require(a.reserve({{-1, 0}, 1}).status == Alloc::Status::invalid_request, "bad key");
        require(a.reserve({{1, 0}, 0}).status == Alloc::Status::invalid_request, "zero bytes");
        require(a.reserve({{1, 0}, UINT64_MAX}).status == Alloc::Status::invalid_request, "overflow");
        require(a.reserve({{1, 0}, 1025}).status == Alloc::Status::too_large, "oversize");
        require(!a.reserve_all({{{1, 0}, 256}, {{1, 0}, 256}}), "duplicate batch keys");
        require(before == fingerprint(a), "failed mutations atomic");
        cache(a, 1, 0, 256);
        require(a.reserve({{1, 0}, 255}).status == Alloc::Status::size_mismatch, "payload size mismatch");
    }
    {
        Alloc a({1536});
        cache(a, 2, 0, 256); cache(a, 7, 0, 256); cache(a, 3, 0, 256);
        cache(a, 4, 0, 256); cache(a, 9, 0, 256); cache(a, 6, 0, 256);
        Alloc::Policy p{Alloc::Mode::prompt_sweep, 3, {6}};
        auto r = a.reserve({{4, 1}, 256}, p);
        require(r && r.evicted.front().key.layer == 2, "finished layer first");
        a.commit_ready(r.reservations[0].allocation.handle); a.drop(r.reservations[0].allocation.handle);
        r = a.reserve({{4, 2}, 256}, p);
        require(r && r.evicted.front().key.layer == 9, "farthest ahead next");
        require(a.peek({3, 0}) && a.peek({4, 0}) && a.peek({6, 0}), "sweep protect layers"); invariant(a);
    }
    {
        // Total free bytes suffice but live anchors prevent a contiguous request.
        Alloc a({2048});
        auto x = take(a, 0, 0, 512); auto y = take(a, 0, 1, 512); auto z = take(a, 0, 2, 512);
        a.release(y.handle); a.drop(y.handle);
        const auto before = fingerprint(a);
        require(a.reserve({{1, 0}, 768}).status == Alloc::Status::fragmented, "fragmented with anchors");
        require(fingerprint(a) == before, "fragment failure atomic");
        a.release(x.handle); a.drop(x.handle); a.release(z.handle); a.drop(z.handle);
        require(a.stats().largest_free == 2048, "three-way coalescing"); invariant(a);
    }
    {
        // Early small reservation blocks the big one; all-eligible fallback makes
        // an exact small hole elsewhere before retrying the transaction.
        Alloc a({12 * 256});
        auto f = take(a, 0, 0, 4 * 256); cache(a, 0, 1, 4 * 256);
        auto anchor = take(a, 1, 0, 256); auto g = take(a, 0, 2, 256); cache(a, 0, 3, 2 * 256);
        a.release(f.handle); a.drop(f.handle); a.release(g.handle); a.drop(g.handle);
        auto r = a.reserve_all({{{2, 0}, 3 * 256}, {{2, 1}, 8 * 256}});
        require(r && r.fallback && r.evicted.size() == 2, "batch fragmentation fallback");
        require(a.inspect(anchor.handle)->range.offset == 8 * 256, "anchor stable through fallback"); invariant(a);
    }
    {
        Alloc a({1024}); cache(a, 1, 0, 512); cache(a, 1, 1, 512);
        // Requested hit is LRU and appears after the first missing key.
        auto r = a.reserve_all({{{2, 0}, 512}, {{1, 0}, 512}});
        require(r && !r.reservations[1].created && a.peek({1, 0}), "batch preprotects later hit");
        auto old = fingerprint(a);
        require(!a.reserve_all({{{3, 0}, 512}, {{3, 1}, 512}}), "held batch cannot be evicted");
        require(old == fingerprint(a), "batch rollback"); invariant(a);
    }
    {
        // Worst-case two complete layers, even if every expert has max size.
        constexpr uint64_t blob = 11665408;
        Alloc a({576 * blob});
        std::vector<Alloc::Request> req;
        for (int l : {11, 12}) for (int e = 0; e < 288; ++e) req.push_back({{l, e}, blob});
        auto r = a.reserve_all(req, {Alloc::Mode::prompt_sweep, 11, {}});
        require(r && r.reservations.size() == 576 && a.stats().free_bytes == 0, "current+next 288 each");
        for (auto x : r.reservations) a.commit_ready(x.allocation.handle);
        require(!a.reserve({{13, 0}, blob}), "fully held capacity"); invariant(a);
        Alloc too_small({575 * blob});
        require(!too_small.reserve_all(req) && too_small.stats().live == 0, "insufficient prompt transaction");
        const auto h = r.reservations.front().allocation.handle;
        const auto range = a.inspect(h)->range;
        a.add_segment(32 * blob);
        require(a.inspect(h)->range.offset == range.offset && a.inspect(h)->range.segment == range.segment,
                "growth preserves ranges"); invariant(a);
    }
    std::cout << "invariants: PASS (states, holds, generations, victims, coalescing, rollback, fallback, 576 experts, growth)\n";
}

void floor_unit_tests() {
    // 1. Invalid requests, alignment (floor rounds UP conservatively), and usable/floor mutual bounds.
    {
        Alloc a({2048});
        require(a.segment_floor(0) == 0, "initial floor is 0");
        const auto fp0 = fingerprint(a);
        require(a.set_segment_floor(1, 0).status == Alloc::Status::invalid_request, "floor bad segment id");
        require(a.set_segment_floor(0, 2049).status == Alloc::Status::invalid_request, "floor > usable");
        require(fingerprint(a) == fp0, "invalid floor request atomic");
        require(bool(a.set_segment_floor(0, 1)) && a.segment_floor(0) == 256, "floor 1 rounds up to 256");
        require(bool(a.set_segment_floor(0, 255)) && a.segment_floor(0) == 256, "floor 255 stays 256");
        require(bool(a.set_segment_floor(0, 256)) && a.segment_floor(0) == 256, "floor 256 no-op");
        require(bool(a.set_segment_floor(0, 257)) && a.segment_floor(0) == 512, "floor 257 rounds up to 512");
        require(a.stats().capacity_bytes == 1536 && a.stats().free_bytes == 1536, "capacity = usable - floor");
        const auto fp512 = fingerprint(a);
        require(a.set_segment_usable(0, 256).status == Alloc::Status::invalid_request, "usable < floor rejected");
        require(a.set_segment_usable(0, 511).status == Alloc::Status::invalid_request, "usable rounded < floor rejected");
        require(fingerprint(a) == fp512, "usable < floor atomic");
        require(bool(a.set_segment_usable(0, 1024)) && a.segment_usable(0) == 1024 && a.segment_floor(0) == 512,
                "usable shrinks to >= floor");
        require(a.stats().capacity_bytes == 512 && a.stats().free_bytes == 512, "capacity after usable+floor");
        require(bool(a.set_segment_floor(0, 1024)) && a.stats().capacity_bytes == 0, "floor == usable");
        require(a.set_segment_floor(0, 1025).status == Alloc::Status::invalid_request, "floor > shrunk usable");
        require(bool(a.set_segment_usable(0, 2048)) && a.stats().capacity_bytes == 1024, "expand usable above floor");
        require(bool(a.set_segment_floor(0, 0)) && a.stats().capacity_bytes == 2048 && a.stats().free_ranges == 1,
                "lower floor back to 0");
        invariant(a);
    }
    // 2. Exact boundary & 1-byte straddle eviction, free-list trimming.
    {
        Alloc a({2048});
        cache(a, 0, 0, 256);   // [0, 256)
        cache(a, 0, 1, 512);   // [256, 768)
        cache(a, 0, 2, 512);   // [768, 1280)
        cache(a, 0, 3, 512);   // [1280, 1792)  free: [1792, 2048)
        require(a.peek({0, 0})->range.offset == 0 && a.peek({0, 1})->range.offset == 256 &&
                a.peek({0, 2})->range.offset == 768 && a.peek({0, 3})->range.offset == 1280, "known layout");
        // Exact boundary 256: [0, 256) evicted, [256, 768) kept.
        auto r1 = a.set_segment_floor(0, 256);
        require(bool(r1) && r1.evicted.size() == 1 && r1.evicted[0].key == Alloc::Key{0, 0}, "exact boundary eviction");
        require(!a.peek({0, 0}) && a.peek({0, 1}) && a.peek({0, 2}) && a.peek({0, 3}), "exact boundary survivors");
        invariant(a);
        // 1-byte into [256, 768) (257 -> aligned 512): straddles [256, 768), evicts it, leaves [512, 768) free.
        auto r2 = a.set_segment_floor(0, 257);
        require(bool(r2) && r2.evicted.size() == 1 && r2.evicted[0].key == Alloc::Key{0, 1}, "1B straddle eviction");
        require(a.segment_floor(0) == 512 && !a.peek({0, 1}) && a.peek({0, 2}) && a.peek({0, 3}), "straddle survivors");
        require(a.stats().free_bytes == 512 && a.stats().free_ranges == 2, "trimmed free [512,768) + [1792,2048)");
        invariant(a);
        // Raise to 768: consumes free [512, 768), evicts nothing, [768, 1280) starts right at floor and stays.
        auto r3 = a.set_segment_floor(0, 768);
        require(bool(r3) && r3.evicted.empty() && a.peek({0, 2}) && a.peek({0, 3}), "consume free below floor");
        require(a.stats().free_bytes == 256 && a.stats().free_ranges == 1, "only tail free left");
        invariant(a);
        // Raise to 1024: straddles [768, 1280), evicts it, keeps [1280, 1792).
        auto r4 = a.set_segment_floor(0, 1024);
        require(bool(r4) && r4.evicted.size() == 1 && r4.evicted[0].key == Alloc::Key{0, 2} && a.peek({0, 3}),
                "mid-entry straddle eviction");
        invariant(a);
    }
    // 3. holds > 0, RESERVED (holds == 0 and holds > 0), and retired-held busy rejection + atomic rollback.
    {
        Alloc a({1024});
        cache(a, 0, 0, 256);   // [0, 256) READY, holds=0
        auto held = take(a, 0, 1, 256, true);   // [256, 512) READY, holds=1
        const auto fp1 = fingerprint(a);
        auto b1 = a.set_segment_floor(0, 512);
        require(!b1 && b1.status == Alloc::Status::busy && b1.evicted.empty() && fingerprint(a) == fp1,
                "busy on held entry must not evict earlier entry");
        // Retire held entry (still holds=1): must still refuse floor raise atomically.
        require(a.release(held.handle), "retire held");
        const auto fp2 = fingerprint(a);
        auto b2 = a.set_segment_floor(0, 512);
        require(!b2 && b2.status == Alloc::Status::busy && b2.evicted.empty() && fingerprint(a) == fp2,
                "busy on retired-but-held entry");
        require(a.drop(held.handle), "drop retired");
        // RESERVED with holds == 0 (producer dropped without commit): must refuse floor raise.
        auto res = take(a, 0, 2, 256, false);   // [256, 512) RESERVED, holds=1
        require(a.drop(res.handle), "drop reserved producer hold");
        require(a.peek({0, 2})->state == Alloc::State::RESERVED && a.peek({0, 2})->holds == 0, "reserved holds==0");
        const auto fp3 = fingerprint(a);
        auto b3 = a.set_segment_floor(0, 512);
        require(!b3 && b3.status == Alloc::Status::busy && b3.evicted.empty() && fingerprint(a) == fp3,
                "busy on RESERVED holds==0");
        // Floor raise that does NOT reach [256, 512) still succeeds!
        auto ok1 = a.set_segment_floor(0, 256);
        require(bool(ok1) && ok1.evicted.size() == 1 && ok1.evicted[0].key == Alloc::Key{0, 0},
                "floor raise below RESERVED succeeds");
        require(a.release(res.handle), "release RESERVED");
        auto ok2 = a.set_segment_floor(0, 512);
        require(bool(ok2) && a.segment_floor(0) == 512, "floor raise after release succeeds");
        invariant(a);
    }
    // 4. Coalescing NEVER crosses floor boundary; full take-back (floor == usable) -> re-open.
    {
        Alloc a({2048});
        require(bool(a.set_segment_floor(0, 512)), "set floor 512");
        auto x = take(a, 1, 0, 512);   // [512, 1024)
        auto y = take(a, 1, 1, 512);   // [1024, 1536)
        require(x.range.offset == 512 && y.range.offset == 1024, "allocations start at floor");
        a.release(x.handle); a.drop(x.handle);
        require(a.stats().free_bytes == 1024 && a.stats().free_ranges == 2, "free [512,1024) and [1536,2048)");
        a.release(y.handle); a.drop(y.handle);
        require(a.stats().free_bytes == 1536 && a.stats().largest_free == 1536 && a.stats().free_ranges == 1,
                "coalesced [512,2048) never crosses floor");
        require(a.reserve({{2, 0}, 1792}).status == Alloc::Status::too_large, "request > usable - floor is too_large");
        auto full = take(a, 2, 0, 1536);
        require(full.range.offset == 512 && full.range.bytes == 1536, "exact [floor, usable) fill");
        a.drop(full.handle);
        // Full take-back: floor == usable
        auto tb = a.set_segment_floor(0, 2048);
        require(bool(tb) && tb.evicted.size() == 1 && a.stats().capacity_bytes == 0 && a.stats().free_bytes == 0 &&
                a.stats().free_ranges == 0 && a.stats().live == 0, "full take-back floor == usable");
        require(a.reserve({{2, 1}, 256}).status == Alloc::Status::too_large, "no alloc while floor == usable");
        invariant(a);
        // Re-open to 512, allocate at 512, then lower to 256 -> free [256, 512) without merging into occupied [512, 1024).
        require(bool(a.set_segment_floor(0, 512)), "re-open to 512");
        cache(a, 3, 0, 512);   // [512, 1024)
        require(bool(a.set_segment_floor(0, 256)), "lower to 256 beside occupied");
        require(a.stats().free_ranges == 2 && a.stats().free_bytes == 1280, "free [256,512) and [1024,2048)");
        // Lower to 0 while [256, 512) is free -> coalesces to [0, 512)!
        require(bool(a.set_segment_floor(0, 0)), "lower to 0 coalesces with free");
        require(a.stats().free_ranges == 2 && a.stats().free_bytes == 1536, "coalesced [0,512) + [1024,2048)");
        auto z = take(a, 3, 1, 512);
        require(z.range.offset == 0, "exact best-fit in [0, 512)");
        a.drop(z.handle);
        invariant(a);
    }
    // 5. aged_lfu + S3-opt + deferred_ consistency with set_segment_floor.
    {
        Alloc a({2048, 2048});
        Alloc::AgedLfuConfig cfg; cfg.enabled = true; cfg.decay = 0.90; cfg.max_layers = 8; cfg.max_experts = 32;
        a.configure_aged_lfu(cfg);
        require(bool(a.set_segment_floor(1, 2048)), "seg 1 starts closed so layer 0 fills seg 0");
        Alloc::Policy dec{Alloc::Mode::aged_lfu, -1, {}, true};
        // Fill seg 0 (4x512, layer 0): {0,0} has heat 1 (will be popped & deferred), {0,1..3} heat 6.
        for (int e = 0; e < 4; ++e) {
            auto r = a.reserve({{0, e}, 512}, dec);
            require(bool(r), "aged fill seg 0");
            auto h = r.reservations[0].allocation.handle;
            a.commit_ready(h);
            for (int t = 0; t < (e == 0 ? 0 : 5); ++t) a.touch(h, true);
            a.drop(h);
        }
        // Open seg 1 [512, 2048) and fill (3x512, layer 1): heats 2, 3, 4 (all > {0,0}'s heat 1).
        require(bool(a.set_segment_floor(1, 512)), "seg 1 open [512, 2048)");
        for (int e = 0; e < 3; ++e) {
            auto r = a.reserve({{1, e}, 512}, dec);
            require(bool(r) && r.reservations[0].allocation.range.segment == 1, "aged fill seg 1");
            auto h = r.reservations[0].allocation.handle;
            a.commit_ready(h);
            for (int t = 0; t < e + 1; ++t) a.touch(h, true);
            a.drop(h);
        }
        a.begin_pass();
        invariant(a);
        // Reserve 1024 with layer 0 protected: pops {0,0} -> deferred_, then evicts {1,0}+{1,1} on seg 1.
        a.begin_deferred_skips();
        Alloc::Policy dec_p0{Alloc::Mode::aged_lfu, -1, {0}, true};
        auto big = a.reserve({{2, 0}, 1024}, dec_p0);
        require(bool(big), "aged reserve with floor + deferred");
        const auto big_a = big.reservations[0].allocation;
        require(big_a.range.segment == 1 && big_a.range.offset >= 512, "aged alloc respects floor");
        a.commit_ready(big_a.handle);
        a.drop(big_a.handle);
        // {0,0} at seg 0 [0, 512) is currently in deferred_; raising seg 0 floor to 1024 evicts both deferred {0,0} and in-heap {0,1}!
        require(a.aged_lfu_deferred() == 1, "deferred_ holds protected {0,0}");
        auto ev_def = a.set_segment_floor(0, 1024);
        require(bool(ev_def) && ev_def.evicted.size() == 2 && a.aged_lfu_deferred() == 0,
                "floor raise evicts deferred + in-heap entries cleanly");
        invariant(a);
        // Busy check under aged_lfu preserves heap & deferred state atomically.
        auto hold_s1 = a.lookup({2, 0});
        require(bool(hold_s1), "lookup on seg 1");
        const auto fp_aged = fingerprint(a);
        const size_t hsz = a.aged_lfu_heap_size(), dsz = a.aged_lfu_deferred();
        auto busy_aged = a.set_segment_floor(1, 2048);
        require(!busy_aged && busy_aged.status == Alloc::Status::busy && fingerprint(a) == fp_aged &&
                a.aged_lfu_heap_size() == hsz && a.aged_lfu_deferred() == dsz, "aged busy floor rollback");
        a.drop(hold_s1->handle);
        a.end_deferred_skips();
        // Verify S3-opt victim restoration across two floored segments:
        // seg 0 [1024, 2048) has {0,2} (512B), {0,3} (512B); seg 1 [512, 2048) has {2,0} (1024B), {1,2} (512B).
        // Set heats: {0,2} lowest (seg 0), then {1,2} (seg 1), then {2,0} (seg 1) -> requesting 1536 pops {0,2} (seg 0),
        // {1,2} (seg 1), {2,0} (seg 1) -> coalesces seg 1 [512, 2048), restoring {0,2} on seg 0 via S3-opt!
        a.demote(a.peek({0, 2})->handle);   // heat 0, goes first (seg 0)
        a.demote(a.peek({1, 2})->handle);   // heat 0, goes even earlier (seg 1)
        // Re-demote {0,2} so it is popped BEFORE {1,2}, then {2,0} (heat 1) completes [512, 2048) on seg 1.
        a.demote(a.peek({0, 2})->handle);
        const uint64_t restored0 = a.aged_lfu_restored_victims();
        auto s3 = a.reserve({{3, 0}, 1536}, dec);
        require(bool(s3) && s3.reservations[0].allocation.range.segment == 1 &&
                s3.reservations[0].allocation.range.offset == 512, "S3-opt allocates within floored seg 1");
        require(a.aged_lfu_restored_victims() > restored0 && a.peek({0, 2}).has_value(),
                "S3-opt restores non-overlapping victim on seg 0");
        a.commit_ready(s3.reservations[0].allocation.handle);
        a.drop(s3.reservations[0].allocation.handle);
        invariant(a);
        // Verify evicted key's heat history is preserved on re-insertion.
        const auto evicted_key = ev_def.evicted[0].key;
        require(a.aged_lfu_key_heat(evicted_key) > 0.0, "heat history kept after floor eviction");
        // Full take-back of seg 1, then re-open.
        require(bool(a.set_segment_floor(1, 2048)) && a.segment_floor(1) == 2048, "aged full take-back seg 1");
        invariant(a);
        require(bool(a.set_segment_floor(1, 512)) && a.segment_floor(1) == 512, "aged re-open seg 1");
        invariant(a);
    }
    // 6. floor == 0 compatibility: identical fingerprints vs untouched allocator.
    {
        Alloc a({4096, 2048}), b({4096, 2048});
        require(bool(b.set_segment_floor(0, 0)) && bool(b.set_segment_floor(1, 0)), "floor 0 no-op");
        for (int e = 0; e < 12; ++e) {
            const uint64_t sz = (e % 3 == 0) ? 512 : 256;
            auto ra = a.reserve({{e % 4, e}, sz}); auto rb = b.reserve({{e % 4, e}, sz});
            require(bool(ra) && bool(rb), "floor 0 reserve");
            a.commit_ready(ra.reservations[0].allocation.handle); a.drop(ra.reservations[0].allocation.handle);
            b.commit_ready(rb.reservations[0].allocation.handle); b.drop(rb.reservations[0].allocation.handle);
            require(fingerprint(a) == fingerprint(b), "floor 0 identical");
        }
        invariant(a); invariant(b);
    }
    // 7. Multi-segment simultaneous operations & 256K GLM-5.3-Flash exact boundary values.
    {
        constexpr uint64_t MiB = 1ull << 20;
        constexpr uint64_t kLatBytesPerPos = 512 * 2;   // kLatent * sizeof(uint16_t) = 1024 B
        constexpr int64_t kCtx = 262144, kStep = 4096, kTm = 2048, kMargin = 64;
        constexpr uint64_t kMinBlob = 8978432;          // trunk expert ~8.5625 MiB (256-aligned)
        const uint64_t seg_bytes = uint64_t(kCtx - kStep) * kLatBytesPerPos;   // 252 MiB
        Alloc a;
        a.add_segment(64 * MiB);   // base seg 0 (untouched by floor)
        for (int i = 0; i < 12; ++i) {
            const uint32_t id = a.add_segment(seg_bytes);
            require(bool(a.set_segment_floor(id, seg_bytes)), "256K start taken back");
        }
        cache(a, 3, 0, kMinBlob);   // resident in seg 0
        require(a.peek({3, 0})->range.segment == 0, "base entry in seg 0");
        auto calc_floor = [&](int64_t pos) -> uint64_t {
            const int64_t need = pos + kTm + kMargin;
            const int64_t fp = ((need + kStep - 1) / kStep) * kStep;
            if (fp <= kStep) return 0;
            const uint64_t off = uint64_t(fp - kStep) * kLatBytesPerPos;
            return (off >= seg_bytes || seg_bytes - off < kMinBlob) ? seg_bytes : off;
        };
        struct Case { int64_t pos; uint64_t exp_floor_mib; uint64_t exp_experts_12; };
        const std::array<Case, 7> cases = {{
            {1500,    0,   348},   // short_1k: floor_pos 4096 -> 252 MiB/seg -> 29*12 = 348
            {13700,   12,  336},   // 13.7k:    floor_pos 16384 -> 240 MiB/seg -> 28*12 = 336
            {32500,   32,  300},   // code_32k: floor_pos 36864 -> 220 MiB/seg -> 25*12 = 300
            {131500,  128, 168},   // ctx_131k: floor_pos 135168 -> 124 MiB/seg -> 14*12 = 168
            {250000,  252, 0},     // remainder 8 MiB < min_blob -> full take-back
            {260500,  252, 0},     // ctx_256k -> full take-back
            {262144,  252, 0},     // exact 256K -> full take-back
        }};
        for (const auto& c : cases) {
            const uint64_t fl = calc_floor(c.pos);
            require(fl == c.exp_floor_mib * MiB, "256K floor MiB mismatch");
            for (uint32_t id = 1; id <= 12; ++id) require(bool(a.set_segment_floor(id, fl)), "256K set floor");
            const uint64_t ctx_cap = a.stats().capacity_bytes - 64 * MiB;
            require(ctx_cap == 12 * (seg_bytes - fl), "256K capacity accounting");
            require(12 * ((seg_bytes - fl) / kMinBlob) == c.exp_experts_12, "256K expert count");
            require(a.peek({3, 0}) && a.peek({3, 0})->range.segment == 0, "base seg 0 undisturbed");
            invariant(a);
        }
        // Re-open from 256K back to short_1k and verify all 12 segments admit allocations >= floor.
        for (uint32_t id = 1; id <= 12; ++id) require(bool(a.set_segment_floor(id, 32 * MiB)), "re-open to 32 MiB");
        for (int e = 1; e <= 30; ++e) {
            auto r = a.reserve({{4, e}, kMinBlob});
            require(bool(r), "reserve in reopened 256K ctx");
            const auto& al = r.reservations[0].allocation;
            require(al.range.offset >= a.segment_floor(al.range.segment), "allocation >= floor");
            a.commit_ready(al.handle); a.drop(al.handle);
        }
        invariant(a);
    }
    std::cout << "floor_unit_tests: PASS (bounds, alignment, 1B straddle, busy/RESERVED rollback, coalescing, aged_lfu/S3-opt/deferred, floor=0 compat, 12-seg 256K)\n";
}

void floor_random_stress(uint64_t seed, size_t steps, bool aged) {
    Alloc a({24 * 256, 20 * 256, 16 * 256});
    if (aged) {
        Alloc::AgedLfuConfig cfg; cfg.enabled = true; cfg.decay = 0.90; cfg.max_layers = 8; cfg.max_experts = 32;
        a.configure_aged_lfu(cfg);
    }
    struct Held { Alloc::Allocation a; uint32_t count; };
    std::map<std::pair<uint32_t, uint64_t>, Held> ledger;
    std::vector<Alloc::Handle> stale;
    std::mt19937_64 rng(seed);
    auto record = [&](Alloc::Allocation p) {
        const auto k = std::make_pair(p.handle.index, p.handle.generation);
        auto it = ledger.find(k);
        if (it == ledger.end()) ledger.emplace(k, Held{p, 1}); else ++it->second.count;
    };
    auto check = [&] {
        invariant(a);
        for (const auto& p : a.allocations()) {
            require(p.range.offset >= a.segment_floor(p.range.segment) &&
                    p.range.offset + p.range.bytes <= a.segment_usable(p.range.segment), "allocation within [floor, usable)");
        }
        for (auto& pair : ledger) {
            auto p = a.inspect(pair.second.a.handle);
            const auto& old = pair.second.a;
            require(p && p->holds == pair.second.count && p->range.segment == old.range.segment &&
                p->range.offset == old.range.offset && p->range.bytes == old.range.bytes, "floor stress ledger");
        }
        for (auto h : stale) require(!a.inspect(h) && !a.drop(h) && !a.commit_ready(h), "floor stress stale");
    };
    for (size_t step = 0; step < steps; ++step) {
        const unsigned op = static_cast<unsigned>(rng() % 14);
        const Alloc::Key key{int32_t(rng() % 8), int32_t(rng() % 16)};
        if (op < 4) {
            const auto before = fingerprint(a);
            Alloc::Policy p;
            if (aged && (rng() % 3 != 0)) { p.mode = Alloc::Mode::aged_lfu; p.count_use = (rng() % 2) != 0; }
            else if (rng() % 2) { p.mode = Alloc::Mode::prompt_sweep; p.current_layer = int32_t(rng() % 8); }
            if (rng() % 3 == 0) p.protect_layers.push_back(int32_t(rng() % 8));
            std::vector<Alloc::Request> rr{{key, 1 + rng() % (6 * 256)}};
            if (op == 3) rr.push_back({{key.layer, key.expert + 16}, 1 + rng() % (4 * 256)});
            auto result = op == 3 ? a.reserve_all(rr, p) : a.reserve(rr[0], p);
            if (result) {
                for (auto v : result.evicted) {
                    require(!ledger.count({v.handle.index, v.handle.generation}), "held victim");
                    stale.push_back(v.handle);
                }
                for (auto r : result.reservations) record(r.allocation);
            } else require(before == fingerprint(a), "floor stress reserve rollback");
        } else if (op == 4) {
            if (auto p = a.lookup(key)) record(*p);
        } else if (op == 5) {
            const uint32_t s = static_cast<uint32_t>(rng() % a.segment_count());
            const auto before = fingerprint(a);
            const uint64_t u = a.segment_usable(s);
            const uint64_t req = (rng() % 5 == 0) ? (rng() % (u + 512)) : ((rng() % (u / 256 + 1)) * 256);
            auto result = a.set_segment_floor(s, req);
            if (!result) require(before == fingerprint(a), "floor rollback");
            else for (auto v : result.evicted) {
                require(!ledger.count({v.handle.index, v.handle.generation}), "floor evicted held");
                stale.push_back(v.handle);
            }
        } else if (op == 6) {
            const uint32_t s = static_cast<uint32_t>(rng() % a.segment_count());
            const auto before = fingerprint(a);
            const uint64_t req = (rng() % (a.segment_bytes(s) / 256 + 1)) * 256;
            auto result = a.set_segment_usable(s, req);
            if (!result) require(before == fingerprint(a), "usable rollback");
            else for (auto v : result.evicted) stale.push_back(v.handle);
        } else if (op == 7) {
            if (aged) a.begin_pass(); else a.invalidate_all();
        } else if (!ledger.empty()) {
            auto it = ledger.begin(); std::advance(it, static_cast<ptrdiff_t>(rng() % ledger.size()));
            const auto h = it->second.a.handle;
            if (op == 8) a.release(h);
            else if (op == 9) a.commit_ready(h);
            else if (op == 10) a.touch(h, true);
            else if (op == 11) a.demote(h);
            else {
                const bool retired = a.inspect(h)->retired;
                require(a.drop(h), "floor stress drop");
                if (--it->second.count == 0) { if (retired) stale.push_back(h); ledger.erase(it); }
            }
        }
        if (stale.size() > 64) stale.erase(stale.begin(), stale.end() - 64);
        check();
    }
    a.invalidate_all();
    for (auto& pair : ledger) for (uint32_t n = 0; n < pair.second.count; ++n) a.drop(pair.second.a.handle);
    invariant(a); require(a.stats().live == 0, "floor stress drain");
    std::cout << "floor_stress: PASS aged=" << int(aged) << " seed=" << seed << " steps=" << steps << '\n';
}

void random_stress(uint64_t seed, size_t steps) {
    Alloc a({32 * 256, 23 * 256, 17 * 256});
    // Independent ownership ledger: held and retired ranges may never disappear,
    // change generation/location, or be reported among reservation victims.
    struct Held { Alloc::Allocation a; uint32_t count; };
    std::map<std::pair<uint32_t, uint64_t>, Held> ledger;
    std::vector<Alloc::Handle> stale;
    std::mt19937_64 rng(seed);
    auto record = [&](Alloc::Allocation p) {
        const auto k = std::make_pair(p.handle.index, p.handle.generation);
        auto it = ledger.find(k);
        if (it == ledger.end()) ledger.emplace(k, Held{p, 1}); else ++it->second.count;
    };
    auto check = [&] {
        invariant(a);
        for (auto& pair : ledger) {
            auto p = a.inspect(pair.second.a.handle);
            const auto& old = pair.second.a;
            require(p && p->holds == pair.second.count && p->range.segment == old.range.segment &&
                p->range.offset == old.range.offset && p->range.bytes == old.range.bytes, "held range ledger");
        }
        for (auto h : stale) require(!a.inspect(h) && !a.drop(h) && !a.commit_ready(h), "random stale handle");
    };
    for (size_t step = 0; step < steps; ++step) {
        const unsigned op = static_cast<unsigned>(rng() % 12);
        const Alloc::Key key{int32_t(rng() % 8), int32_t(rng() % 16)};
        if (op < 4) {
            const auto before = fingerprint(a);
            Alloc::Policy p;
            if (rng() % 2) { p.mode = Alloc::Mode::prompt_sweep; p.current_layer = int32_t(rng() % 8); }
            if (rng() % 3 == 0) p.protect_layers.push_back(int32_t(rng() % 8));
            std::vector<Alloc::Request> rr{{key, 1 + rng() % (7 * 256)}};
            if (op == 3) rr.push_back({{key.layer, key.expert + 16}, 1 + rng() % (5 * 256)});
            auto result = op == 3 ? a.reserve_all(rr, p) : a.reserve(rr[0], p);
            if (result) {
                for (auto v : result.evicted) {
                    require(!ledger.count({v.handle.index, v.handle.generation}), "held victim");
                    require(v.state == Alloc::State::READY, "reserved victim");
                    require(std::find(p.protect_layers.begin(), p.protect_layers.end(), v.key.layer) == p.protect_layers.end(),
                            "explicit protected victim");
                    if (p.mode == Alloc::Mode::prompt_sweep)
                        require(v.key.layer != p.current_layer && v.key.layer != p.current_layer + 1, "sweep victim");
                    stale.push_back(v.handle);
                }
                for (auto r : result.reservations) record(r.allocation);
            } else require(before == fingerprint(a), "random failure rollback");
        } else if (op == 4) {
            if (auto p = a.lookup(key)) record(*p);
        } else if (op == 5) a.invalidate_all();
        else if (op == 6) {
            const uint32_t s = static_cast<uint32_t>(rng() % a.segment_count());
            const auto before = fingerprint(a);
            auto result = a.set_segment_usable(s, (rng() % (a.segment_bytes(s) / 256 + 1)) * 256);
            if (!result) require(before == fingerprint(a), "shrink rollback");
            else for (auto v : result.evicted) stale.push_back(v.handle);
        } else if (op == 7 && step < steps / 2 && a.segment_count() < 7) a.add_segment(9 * 256 + 37);
        else if (!ledger.empty()) {
            auto it = ledger.begin(); std::advance(it, static_cast<ptrdiff_t>(rng() % ledger.size()));
            const auto h = it->second.a.handle;
            if (op == 8) a.release(h);
            else if (op == 9) a.commit_ready(h);
            else if (op == 10) { a.touch(h); a.demote(h); }
            else {
                const bool retired = a.inspect(h)->retired;
                require(a.drop(h), "random drop");
                if (--it->second.count == 0) { if (retired) stale.push_back(h); ledger.erase(it); }
            }
        }
        if (stale.size() > 64) stale.erase(stale.begin(), stale.end() - 64);
        check();
    }
    a.invalidate_all();
    for (auto& pair : ledger) for (uint32_t n = 0; n < pair.second.count; ++n) a.drop(pair.second.a.handle);
    invariant(a); require(a.stats().live == 0, "stress drain");
    std::cout << "stress: PASS seed=" << seed << " steps=" << steps << '\n';
}

int code(Alloc::Key k) { return k.layer * 288 + k.expert; }
Alloc::Key key_of(int k) { return {k / 288, k % 288}; }
std::vector<std::string> split(const std::string& s, char delimiter) {
    std::vector<std::string> out; std::istringstream in(s); std::string part;
    while (std::getline(in, part, delimiter)) out.push_back(part);
    return out;
}
uint32_t read_u32(std::istream& in) {
    unsigned char b[4]{}; in.read(reinterpret_cast<char*>(b), 4);
    require(bool(in), "truncated binary input");
    return uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
}
struct Inputs {
    std::array<uint64_t, 45> blob{};
    std::array<std::vector<int>, 45> ids;
    std::vector<int> rank;
    std::set<int> remote;
    size_t tokens = 0;
    uint64_t max_blob = 0, budget = 0;
};
Inputs load_inputs(const fs::path& profile, const fs::path& dump, const fs::path& index, size_t v100) {
    Inputs d;
    std::ifstream ix(index); require(bool(ix), "open blob index: " + index.string());
    std::string line;
    while (std::getline(ix, line)) {
        const auto c = split(line, '\t');
        if (c.empty() || c[0].find("_exps.weight") == std::string::npos) continue;
        require(c.size() == 9, "ffn_index.tsv columns");
        const auto name = split(c[0], '.'); require(name.size() == 4, "expert tensor name");
        const int layer = std::stoi(name[1]);
        if (layer >= 3 && layer < 45) d.blob[size_t(layer)] += std::stoull(c[8]);
    }
    for (int layer = 3; layer < 45; ++layer) {
        require(d.blob[size_t(layer)] != 0, "missing blob layer");
        d.max_blob = std::max(d.max_blob, *Alloc::aligned_bytes(d.blob[size_t(layer)]));
    }
    d.budget = 1360 * d.max_blob; // exact backing size behind the rounded 14.78 GiB
    std::ifstream pf(profile, std::ios::binary); require(bool(pf), "open MEH4 profile: " + profile.string());
    require(read_u32(pf) == 0x3448454Du && read_u32(pf) == 42, "MEH4 header");
    std::vector<std::pair<double, int>> rank;
    for (int layer = 3; layer < 45; ++layer) {
        require(read_u32(pf) == 288, "MEH4 expert count");
        std::array<uint32_t, 288> counts{}; double total = 0;
        for (auto& c : counts) { c = read_u32(pf); total += c; }
        for (int e = 0; e < 288; ++e) rank.emplace_back(total ? counts[size_t(e)] / total : 0, layer * 288 + e);
    }
    require(pf.peek() == std::char_traits<char>::eof(), "MEH4 trailing bytes");
    std::stable_sort(rank.begin(), rank.end(), [](auto a, auto b) { return a.first > b.first; });
    for (auto r : rank) d.rank.push_back(r.second);
    require(v100 <= d.rank.size(), "V100 count");
    d.remote.insert(d.rank.begin(), d.rank.begin() + static_cast<ptrdiff_t>(v100));
    std::ifstream di(dump / "index.tsv"); require(bool(di), "open dump/index.tsv: " + dump.string());
    while (std::getline(di, line)) {
        const auto c = split(line, '\t');
        if (c.size() != 8 || c[0] != "0" || c[1].find("ffn_moe_topk-") != 0) continue;
        const int layer = std::stoi(c[1].substr(13));
        if (layer < 3 || layer >= 45) continue;
        require(c[2] == "i32" && c[3] == "8" && c[5] == "1" && c[6] == "1", "dump topk dimensions");
        const size_t n = size_t(std::stoull(c[4]));
        if (d.tokens == 0) d.tokens = n;
        require(d.tokens == n && d.ids[size_t(layer)].empty(), "dump token count/duplicate");
        auto file = c[7]; if (!file.empty() && file.back() == '\r') file.pop_back();
        std::ifstream f(dump / file, std::ios::binary); require(bool(f), "open routing binary");
        auto& ids = d.ids[size_t(layer)]; ids.reserve(n * 8);
        for (size_t i = 0; i < n * 8; ++i) {
            const auto e = read_u32(f); require(e < 288, "routing expert id"); ids.push_back(int(e));
        }
        require(f.peek() == std::char_traits<char>::eof(), "routing trailing bytes");
    }
    for (int l = 3; l < 45; ++l) require(d.ids[size_t(l)].size() == d.tokens * 8 && d.tokens > 1, "missing routing layer");
    return d;
}

// Literal engine fixed-slot baseline including fill's reverse ranking, growth's
// cold append and prompt sweep_cursor tie order. Never allocates backing bytes.
class Fixed {
    std::vector<int> slots;
    std::list<int> lru;
    std::vector<std::list<int>::iterator> where;
    std::unordered_map<int, int> tab;
    int cursor = 0;
public:
    explicit Fixed(const Inputs& d) : slots(1360, -1), where(1360) {
        for (int i = 0; i < 1104; ++i) { lru.push_back(i); where[size_t(i)] = std::prev(lru.end()); }
        const size_t skip = d.remote.size();
        for (int i = 1103; i >= 0; --i) take(d.rank[skip + size_t(i)], -1);
        for (int i = 1104; i < 1360; ++i) {
            const int k = d.rank[skip + size_t(i)]; slots[size_t(i)] = k; tab[k] = i;
            lru.push_back(i); where[size_t(i)] = std::prev(lru.end());
        }
    }
    bool has(int k) const { return tab.count(k) != 0; }
    void touch(int k) {
        const int sl = tab.at(k); lru.splice(lru.begin(), lru, where[size_t(sl)]);
    }
    void take(int k, int cur) {
        int sl = lru.back();
        if (cur >= 0) {
            int selected = -1;
            for (int i = 0; i < 1360; ++i) {
                const int s = (cursor + i) % 1360;
                if (slots[size_t(s)] < 0 || slots[size_t(s)] / 288 < cur) { selected = s; cursor = s; break; }
            }
            if (selected < 0) {
                int ahead = std::max(k / 288, cur);
                for (int s = 0; s < 1360; ++s)
                    if (slots[size_t(s)] / 288 > ahead) { ahead = slots[size_t(s)] / 288; selected = s; }
            }
            if (selected >= 0) sl = selected;
        }
        if (slots[size_t(sl)] >= 0) tab.erase(slots[size_t(sl)]);
        slots[size_t(sl)] = k; tab[k] = sl; touch(k);
    }
    void release(int k) {
        const auto it = tab.find(k); if (it == tab.end()) return;
        const int sl = it->second; tab.erase(it); slots[size_t(sl)] = -1;
        lru.splice(lru.end(), lru, where[size_t(sl)]);
    }
};
class Ideal {
    uint64_t used = 0;
    const Inputs& d;
    std::list<int> lru;
    std::unordered_map<int, std::list<int>::iterator> tab;
public:
    explicit Ideal(const Inputs& data) : d(data) {
        for (size_t i = d.remote.size(); i < d.rank.size(); ++i) {
            const int k = d.rank[i]; const uint64_t bytes = *Alloc::aligned_bytes(d.blob[size_t(k / 288)]);
            if (used + bytes > d.budget) break;
            used += bytes; lru.push_back(k); tab[k] = std::prev(lru.end());
        }
    }
    bool has(int k) const { return tab.count(k) != 0; }
    void touch(int k) { lru.splice(lru.begin(), lru, tab.at(k)); }
    void take(int k) {
        const uint64_t bytes = *Alloc::aligned_bytes(d.blob[size_t(k / 288)]);
        while (used + bytes > d.budget) {
            const int old = lru.back(); lru.pop_back(); tab.erase(old);
            used -= *Alloc::aligned_bytes(d.blob[size_t(old / 288)]);
        }
        used += bytes; lru.push_front(k); tab[k] = lru.begin();
    }
    size_t size() const { return tab.size(); }
};
Alloc warmed(const Inputs& d, bool chunks) {
    Alloc a;
    Alloc::Policy warm;
    for (int l = 3; l < 45; ++l) warm.protect_layers.push_back(l);
    size_t i = d.remote.size();
    // Fill the base before appending growth segments. Warming may stop at a
    // fragmented boundary: it must never evict an earlier, higher-ranked key.
    for (int region = 0; region < (chunks ? 9 : 1); ++region) {
        a.add_segment(chunks ? (region == 0 ? 1104 : 32) * d.max_blob : d.budget);
        for (; i < d.rank.size(); ++i) {
            const int k = d.rank[i]; const uint64_t bytes = d.blob[size_t(k / 288)];
            auto r = a.reserve({key_of(k), bytes}, warm);
            if (!r) {
                require(r.status == Alloc::Status::no_space || r.status == Alloc::Status::fragmented,
                        "rank warm fill failure");
                break;
            }
            require(r.evicted.empty(), "rank warm fill unexpectedly evicted");
            const auto h = r.reservations[0].allocation.handle;
            a.commit_ready(h); a.demote(h); a.drop(h);
        }
    }
    invariant(a); return a;
}
std::vector<int> union_keys(const Inputs& d, int layer, size_t start, size_t end) {
    std::array<bool, 288> seen{}; std::vector<int> keys;
    for (size_t t = start; t < end; ++t) for (size_t r = 0; r < 8; ++r) {
        const int e = d.ids[size_t(layer)][t * 8 + r], k = layer * 288 + e;
        if (!seen[size_t(e)] && !d.remote.count(k)) { seen[size_t(e)] = true; keys.push_back(k); }
    }
    return keys;
}
struct DecodeResult {
    uint64_t fixed = 0, ideal = 0, one = 0, chunks = 0, evictions = 0;
    size_t outputs = 0, rounds = 0, ideal_keys = 0;
    Alloc::Stats one_stats, chunks_stats;
};
uint64_t demand(Alloc& a, const Inputs& d, const std::vector<int>& keys, uint64_t& evictions) {
    std::vector<Alloc::Handle> holds;
    // Same first-use union order and hit pre-touch as moe_block.
    for (int k : keys) if (auto p = a.lookup(key_of(k))) { a.touch(p->handle); holds.push_back(p->handle); }
    uint64_t bytes = 0;
    for (int k : keys) {
        if (a.peek(key_of(k))) continue;
        auto r = a.reserve({key_of(k), d.blob[size_t(k / 288)]}); require(bool(r), "decode allocation failed");
        const auto h = r.reservations[0].allocation.handle;
        require(a.commit_ready(h), "decode commit"); holds.push_back(h);
        bytes += d.blob[size_t(k / 288)]; evictions += r.evicted.size();
    }
    for (auto h : holds) require(a.drop(h), "decode reader still owns its generation");
    return bytes;
}
DecodeResult decode_replay(const Inputs& d, size_t width) {
    Fixed fixed(d); Ideal ideal(d); auto one = warmed(d, false); auto chunks = warmed(d, true);
    DecodeResult result;
    const size_t half = d.tokens / 2;
    // Task S grouped from token zero; a union that starts before half remains
    // warm-up in its entirety. T3 therefore evaluates 2193, not 2195, outputs.
    const size_t evaluation_begin = ((half + width - 1) / width) * width;
    for (int phase = 0; phase < 2; ++phase) {
        const size_t start = phase == 0 ? 0 : evaluation_begin, limit = phase == 0 ? evaluation_begin : d.tokens;
        for (size_t t = start; t < limit; t += width) {
            const size_t end = std::min(t + width, limit);
            if (phase) { result.outputs += end - t; ++result.rounds; }
            for (int layer = 3; layer < 45; ++layer) {
                const auto keys = union_keys(d, layer, t, end);
                for (int k : keys) { if (fixed.has(k)) fixed.touch(k); if (ideal.has(k)) ideal.touch(k); }
                for (int k : keys) {
                    if (!fixed.has(k)) { fixed.take(k, -1); if (phase) result.fixed += d.blob[size_t(layer)]; }
                    if (!ideal.has(k)) { ideal.take(k); if (phase) result.ideal += d.blob[size_t(layer)]; }
                }
                uint64_t ignored = 0;
                const auto b1 = demand(one, d, keys, ignored), b2 = demand(chunks, d, keys, result.evictions);
                if (phase) { result.one += b1; result.chunks += b2; }
            }
        }
        invariant(one); invariant(chunks);
    }
    result.ideal_keys = ideal.size(); result.one_stats = one.stats(); result.chunks_stats = chunks.stats();
    return result;
}

struct PromptLayer { int layer = 0, tokens = 0; std::array<int, 288> rows{}; std::set<int> remote; };
std::vector<PromptLayer> load_prompt(const fs::path& path) {
    std::ifstream f(path); require(bool(f), "open prompt routes: " + path.string());
    std::vector<PromptLayer> out; std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::istringstream in(line); PromptLayer p;
        require(bool(in >> p.layer >> p.tokens) && p.layer >= 3 && p.layer < 45 && p.tokens >= 64, "prompt header");
        int total = 0;
        for (int e = 0; e < 288; ++e) {
            std::string part; require(bool(in >> part), "prompt expert record"); const auto c = split(part, ':');
            require(c.size() == 4 && std::stoi(c[0]) == e, "prompt expert order");
            const int remote = std::stoi(c[2]), pinned = std::stoi(c[3]); p.rows[size_t(e)] = std::stoi(c[1]);
            require(p.rows[size_t(e)] >= 0 && (remote == 0 || remote == 1) && (pinned == 0 || pinned == 1), "prompt flags");
            total += p.rows[size_t(e)]; if (remote) p.remote.insert(p.layer * 288 + e);
        }
        std::string extra; require(!(in >> extra) && total == p.tokens * 8, "prompt row totals"); out.push_back(p);
    }
    require(!out.empty() && out.size() % 42 == 0, "complete prompt passes");
    for (size_t i = 0; i < out.size(); ++i)
        require(out[i].layer == 3 + int(i % 42) && out[i].tokens == out[i - i % 42].tokens, "prompt sweep sequence");
    return out;
}
struct PromptResult { uint64_t fixed = 0, bytes = 0; size_t fallback = 0; Alloc::Stats st; };
PromptResult prompt_replay(const Inputs& d, const std::vector<PromptLayer>& route, bool chunks) {
    Fixed fixed(d); auto a = warmed(d, chunks); PromptResult result;
    auto prefetch = [&](const PromptLayer& p, int current) {
        for (int e = 0; e < 288; ++e) if (fixed.has(p.layer * 288 + e)) fixed.touch(p.layer * 288 + e);
        for (int e = 0; e < 288; ++e) if (!fixed.has(p.layer * 288 + e)) {
            fixed.take(p.layer * 288 + e, current); result.fixed += d.blob[size_t(p.layer)];
        }
        std::vector<Alloc::Request> req;
        for (int e = 0; e < 288; ++e) req.push_back({{p.layer, e}, d.blob[size_t(p.layer)]});
        auto r = a.reserve_all(req, {Alloc::Mode::prompt_sweep, current, {p.layer}});
        require(bool(r), std::string("prompt full-layer reservation: ") + Alloc::status_name(r.status));
        result.fallback += r.fallback ? 1 : 0;
        for (auto x : r.reservations) if (x.created) {
            result.bytes += x.allocation.payload_bytes; require(a.commit_ready(x.allocation.handle), "prompt commit");
        }
        return r.reservations;
    };
    for (size_t pass = 0; pass < route.size(); pass += 42) {
        auto mine = prefetch(route[pass], 0);
        for (size_t j = pass; j < pass + 42; ++j) {
            const auto& p = route[j];
            for (int e = 0; e < 288; ++e) if (p.rows[size_t(e)] > 0) {
                fixed.touch(p.layer * 288 + e); a.touch(mine[size_t(e)].allocation.handle);
            }
            std::vector<Alloc::Reservation> next;
            if (j + 1 < pass + 42) next = prefetch(route[j + 1], p.layer);
            // Engine releases V100 prompt temporaries AFTER reserving the next
            // layer; holds model the stream-ordered access that metadata cannot.
            for (auto x : mine) {
                if (p.remote.count(code(x.allocation.key))) {
                    fixed.release(code(x.allocation.key)); a.release(x.allocation.handle);
                }
                require(a.drop(x.allocation.handle), "prompt reader drop");
            }
            mine = std::move(next); invariant(a);
        }
    }
    result.st = a.stats(); return result;
}

struct Options {
    fs::path profile = "/path/to/glm53-ud-profile.bin";
    fs::path dump = "/path/to/dumps/profile1";
    fs::path index = "/path/to/testw/ffn_index.tsv";
    fs::path routes = "design/analysis/s_capture_20261002/routes.txt";
    size_t v100 = 3687, steps = 30000;
    uint64_t seed = 53021002;
    bool replay = true;
};
Options options(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--selftest") { o.replay = false; continue; }
        if (arg == "--help") {
            std::cout << "strata-glm-expert-alloc-test [--selftest] [--steps N] [--seed N]\n"
                "  [--profile MEH4] [--dump DIR] [--blob-index TSV] [--routes TXT] [--v100 N]\n"
                "Default: invariants + randomized stress + Task S decode/prompt CPU replay.\n";
            std::exit(0);
        }
        require(i + 1 < argc, "missing argument value: " + arg); const std::string value = argv[++i];
        if (arg == "--profile") o.profile = value;
        else if (arg == "--dump") o.dump = value;
        else if (arg == "--blob-index") o.index = value;
        else if (arg == "--routes") o.routes = value;
        else if (arg == "--v100") o.v100 = size_t(std::stoull(value));
        else if (arg == "--steps") o.steps = size_t(std::stoull(value));
        else if (arg == "--seed") o.seed = std::stoull(value);
        else throw std::runtime_error("unknown argument: " + arg);
    }
    return o;
}
} // namespace

int main(int argc, char** argv) {
    try {
        const auto o = options(argc, argv); unit_tests(); floor_unit_tests(); random_stress(o.seed, o.steps);
        floor_random_stress(o.seed ^ 0xB71ULL, std::min<size_t>(o.steps, 10000), false);
        floor_random_stress(o.seed ^ 0xB71AULL, std::min<size_t>(o.steps, 10000), true);
        if (o.replay) {
            const auto d = load_inputs(o.profile, o.dump, o.index, o.v100);
            std::cout << std::fixed << std::setprecision(3);
            std::cout << "inputs: tokens=" << d.tokens << " warm=" << d.tokens / 2 << " evaluation=" << d.tokens - d.tokens / 2
                << " V100=" << d.remote.size() << " profile=" << o.profile.generic_string() << '\n';
            std::cout << "budget: " << d.budget << " bytes = " << double(d.budget) / 1073741824.0
                << " GiB; fixed=1360; chunks=1104+8*32; alignment=256\n";
            std::cout << "decode MB/output (decimal MB; adjacent actual-token unions; no rejected drafts/NextN):\n"
                "width outputs rounds fixed ideal-byte segment-1 segments-9 gain-9% ideal-keys keys-1 keys-9 free-9-MB largest-9-MB\n";
            for (size_t w : {1u, 2u, 3u}) {
                const auto r = decode_replay(d, w); const double unit = double(r.outputs) * 1e6;
                std::cout << 'T' << w << ' ' << r.outputs << ' ' << r.rounds << ' ' << r.fixed / unit << ' ' << r.ideal / unit
                    << ' ' << r.one / unit << ' ' << r.chunks / unit << ' ' << 100.0 * (1.0 - double(r.chunks) / double(r.fixed))
                    << ' ' << r.ideal_keys << ' ' << r.one_stats.live << ' ' << r.chunks_stats.live
                    << ' ' << r.chunks_stats.free_bytes / 1e6 << ' ' << r.chunks_stats.largest_free / 1e6 << '\n';
            }
            const auto routes = load_prompt(o.routes);
            // Prompt capture's actual V100 fit can differ from the fixed 3687
            // owner count of Task S's decode sensitivity experiment.
            Inputs prompt_data = d;
            prompt_data.remote.clear();
            for (size_t i = 0; i < 42; ++i) prompt_data.remote.insert(routes[i].remote.begin(), routes[i].remote.end());
            std::set<int> prefix(d.rank.begin(), d.rank.begin() + static_cast<ptrdiff_t>(prompt_data.remote.size()));
            require(prefix == prompt_data.remote, "prompt owners are not this profile's top set");
            for (const auto& p : routes) for (int e = 0; e < 288; ++e)
                require(bool(p.remote.count(p.layer * 288 + e)) == bool(prompt_data.remote.count(p.layer * 288 + e)),
                        "prompt ownership changed between passes");
            const auto one = prompt_replay(prompt_data, routes, false), chunks = prompt_replay(prompt_data, routes, true);
            require(one.fixed == chunks.fixed, "deterministic fixed prompt baseline");
            std::cout << std::setprecision(6);
            std::cout << "prompt: passes=" << routes.size() / 42 << " route_records=" << routes.size()
                << " V100=" << prompt_data.remote.size()
                << " fixed_GB=" << chunks.fixed / 1e9 << " segment1_GB=" << one.bytes / 1e9
                << " segments9_GB=" << chunks.bytes / 1e9 << " fallback=" << chunks.fallback << '\n';
            std::cout << "prompt caveat: routes has row counts, not first-use ordering; expert-id tie order.\n";
        }
        std::cout << "PASS (CPU only; no backing allocation, CUDA or engine process)\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; }
}
