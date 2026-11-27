// GLMNEXT-26 W226 (decode 60 build 2, candidate D): ExpertAllocator's opt-in aged_lfu, host only (no CUDA, no model).
//   T1  invariants: the heap holds exactly the live non-retired entries (a retired entry with holds is out), enable /
//       disable, S1 (enabling over live entries keeps the LRU victim order)
//   T2  decay arithmetic and count_use (M1/M2), the least heat goes first, M3 (`also` protected in aged_lfu), holds /
//       RESERVED protected, failure atomicity (exit 1), S3-opt (non-overlapping victims back into the heap)
//   T3  2000 passes: the scale's renormalization (N1), clipped and demoted ties
//   T4  demote (S9): byte_warm's rank order, an unused prefetch first, its history kept, a re-hit restores it
//   T5  W14 elastic (lend / take back, busy atomic) + fast_prefill warm (warm_evicted == 0) + S1 switches
//   T6  Mode::lru zero regression: lockstep against the base f5d3f744 allocator (w226_base), fingerprint every step
//   T7  micro benchmark: T7a hits / misses, T7b (S2) 100 protected entries at the heap's root
//   T8  W234 Part 3a: reset_heat() (the new-prompt reset) keeps every entry (fingerprint), zeroes every heat, and the
//       next misses evict in the LRU order of the counted uses (an lru twin); without the reset the heat decides (control)
// Plus a random aged_lfu stress (invariants every step, rollback, protected / held victims never evicted).

#include "strata/glm/expert_alloc.hpp"
#include "w226_base/expert_alloc_base.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using A = strata::glm::ExpertAllocator;
using B = strata::glm::w226_base::ExpertAllocator;

namespace {
int g_checks = 0;
void require(bool ok, const std::string& why) {
    ++g_checks;
    if (!ok) throw std::runtime_error(why);
}
template <class X> void inv(const X& a, const std::string& where = "") {
    std::string err;
    require(a.check_invariants(err), "invariant " + where + ": " + err);
}
template <class X> std::string fingerprint(const X& a) {
    std::ostringstream out;
    const auto st = a.stats();
    out << st.capacity_bytes << '/' << st.free_bytes << '/' << st.free_ranges;
    for (auto p : a.allocations()) out << '|' << p.handle.index << ':' << p.handle.generation << ':' << p.key.layer
        << ':' << p.key.expert << ':' << p.range.segment << ':' << p.range.offset << ':' << p.range.bytes
        << ':' << int(p.state) << ':' << p.holds << ':' << p.retired;
    return out.str();
}
// the aged_lfu state visible from outside: per live entry its heap heat, the scale, the heap size, the counters
std::string heap_fp(const A& a) {
    std::ostringstream out;
    // (heap + S2's held-back entries: a failed reservation inside a batch may move protected skips between the two)
    out << a.aged_lfu_heap_size() + a.aged_lfu_deferred() << '/' << a.aged_lfu_scale() << '/' << a.aged_lfu_evictions() << '/'
        << a.aged_lfu_evict_misses() << '/' << a.aged_lfu_restored_victims();
    char buf[64];
    for (auto p : a.allocations()) {
        std::snprintf(buf, sizeof buf, "|%u:%a", p.handle.index, a.aged_lfu_entry_heat(p.handle));
        out << buf;
    }
    return out.str();
}
A::AgedLfuConfig cfg(double decay = 0.90, int layers = 48) {
    A::AgedLfuConfig c;
    c.enabled = true; c.decay = decay; c.max_layers = layers; c.max_experts = 288;
    return c;
}
A::Policy pol(A::Mode m, bool count, std::vector<int32_t> protect = {}, int32_t cur = -1) {
    A::Policy p;
    p.mode = m; p.current_layer = cur; p.protect_layers = std::move(protect); p.count_use = count;
    return p;
}
const A::Policy kAgedUse = pol(A::Mode::aged_lfu, true);
// reserve + commit + drop (the engine's byte_admit): a cached READY entry without holds
A::Result put(A& a, int layer, int expert, uint64_t bytes, const A::Policy& p) {
    auto r = a.reserve({{layer, expert}, bytes}, p);
    if (!r) return r;
    const auto h = r.reservations[0].allocation.handle;
    if (r.reservations[0].created) require(a.commit_ready(h), "commit");
    require(a.drop(h), "drop");
    return r;
}
A::Handle handle_of(const A& a, int layer, int expert) {
    const auto p = a.peek({layer, expert});
    require(bool(p), "peek " + std::to_string(layer) + "/" + std::to_string(expert));
    return p->handle;
}
bool near(double x, double y) { return std::fabs(x - y) <= 1e-9 * std::max(1.0, std::fabs(y)); }

// ---------------------------------------------------------------------------------------------------------------- T1
void t1() {
    A a({64 * 1024});
    a.configure_aged_lfu(cfg());
    inv(a, "T1 empty");
    for (int e = 0; e < 40; ++e) require(bool(put(a, e % 4, e, 1000 + e, kAgedUse)), "T1 put");
    inv(a, "T1 filled");
    require(a.aged_lfu_heap_size() == a.stats().live, "T1 heap = live");
    // a retired entry with a hold stays out of the heap until its last drop
    auto held = a.lookup({2, 6});
    require(bool(held), "T1 lookup");
    require(a.release(held->handle), "T1 release held");
    inv(a, "T1 retired+held");
    require(a.aged_lfu_heap_size() == a.stats().live - 1, "T1 retired held entry not in heap");
    require(a.drop(held->handle), "T1 last drop");
    inv(a, "T1 reclaimed");
    // RESERVED (no commit yet) is in the heap (live) and never a victim
    auto r = a.reserve({{3, 100}, 900}, kAgedUse);
    require(bool(r), "T1 reserved");
    inv(a, "T1 reserved");
    require(a.release(r.reservations[0].allocation.handle) && a.drop(r.reservations[0].allocation.handle), "T1 drop reserved");
    inv(a, "T1 dropped");
    // disable: nothing left
    a.configure_aged_lfu(A::AgedLfuConfig{});
    inv(a, "T1 disabled");
    require(a.aged_lfu_heap_size() == 0 && !a.aged_lfu_enabled(), "T1 disabled empty");
    // S1: two equal allocators, one kept lru, one switched to aged_lfu over its live entries; misses without counted
    // uses then evict in the same (LRU) order
    A l({8 * 512}), g({8 * 512});
    for (int e = 0; e < 8; ++e) { put(l, 0, e, 512, pol(A::Mode::lru, false)); put(g, 0, e, 512, pol(A::Mode::lru, false)); }
    for (int e : {3, 1, 6}) { l.touch(handle_of(l, 0, e)); g.touch(handle_of(g, 0, e)); }
    g.configure_aged_lfu(cfg());
    inv(g, "T1 S1 switched");
    require(g.aged_lfu_heap_size() == 8, "T1 S1 heap built from live");
    for (int k = 0; k < 20; ++k) {
        const auto rl = put(l, 1, k, 512, pol(A::Mode::lru, false));
        const auto rg = put(g, 1, k, 512, pol(A::Mode::aged_lfu, false));
        require(rl && rg && rl.evicted.size() == 1 && rg.evicted.size() == 1, "T1 S1 one victim");
        require(rl.evicted[0].key == rg.evicted[0].key, "T1 S1 same victim as LRU at k=" + std::to_string(k));
        inv(g, "T1 S1 step");
    }
    std::printf("T1 invariants / retired-held / RESERVED / disable / S1 LRU order: PASS\n");
}

// ---------------------------------------------------------------------------------------------------------------- T2
void t2_decay() {
    A a({512 * 256});
    const double d = 0.90;
    a.configure_aged_lfu(cfg(d, 4));
    std::mt19937_64 rng(226001);
    // expected heat per key: sum over counted uses of d^(now - t)
    std::map<std::pair<int, int>, std::vector<int>> uses;
    int now = 0;
    for (int e = 0; e < 32; ++e) {
        const bool count = e % 3 != 0;
        require(bool(put(a, e % 4, e, 256 * (1 + e % 3), pol(A::Mode::aged_lfu, count))), "T2 put");
        if (count) uses[{e % 4, e}].push_back(now);
    }
    auto expect = [&](std::pair<int, int> k) {
        double s = 0;
        for (int t : uses[k]) s += std::pow(d, now - t);
        return s;
    };
    for (int pass = 0; pass < 600; ++pass) {
        a.begin_pass(); ++now;
        for (int j = 0; j < 6; ++j) {
            const int e = int(rng() % 32);
            const std::pair<int, int> k{e % 4, e};
            const auto h = handle_of(a, k.first, k.second);
            switch (rng() % 5) {
            case 0: case 1: require(a.touch(h, true), "T2 touch"); uses[k].push_back(now); break;
            case 2: require(a.touch(h, false), "T2 touch false"); break;                     // a predicted use
            case 3: {                                                                       // reserve of a cached key
                const bool count = rng() % 2;
                auto r = a.reserve({A::Key{k.first, k.second}, 256u * (1 + e % 3)}, pol(A::Mode::aged_lfu, count));
                require(r && !r.reservations[0].created, "T2 reserve hit");
                require(a.drop(r.reservations[0].allocation.handle), "T2 drop");
                if (count) uses[k].push_back(now);
                break;
            }
            default: {                                                                      // reserve_all (batch pf)
                std::vector<A::Request> rq{{A::Key{k.first, k.second}, 256u * (1 + e % 3)}};
                auto r = a.reserve_all(rq, pol(A::Mode::prompt_sweep, false, {}, 0));
                require(bool(r), "T2 reserve_all");
                for (auto& v : r.reservations) require(a.drop(v.allocation.handle), "T2 drop all");
            }
            }
        }
        if (pass % 37 == 0) {
            inv(a, "T2 decay");
            for (int e = 0; e < 32; ++e) {
                const std::pair<int, int> k{e % 4, e};
                require(near(a.aged_lfu_key_heat({k.first, k.second}), expect(k)), "T2 key heat vs sum d^(now-t)");
                require(near(a.aged_lfu_entry_heat(handle_of(a, k.first, k.second)), expect(k)), "T2 entry heat");
            }
        }
    }
    std::printf("T2a decay arithmetic (600 passes, %d keys; count_use false / reserve_all add nothing): PASS\n", 32);
}
void t2_order() {
    // least heat first, not least recent: B is the most recent but the coldest
    A a({4 * 1024});
    a.configure_aged_lfu(cfg());
    put(a, 0, 0, 1024, kAgedUse);                         // A: 3 uses
    a.touch(handle_of(a, 0, 0), true); a.touch(handle_of(a, 0, 0), true);
    put(a, 0, 1, 1024, kAgedUse); a.touch(handle_of(a, 0, 1), true);   // 2 uses
    put(a, 0, 2, 1024, kAgedUse); a.touch(handle_of(a, 0, 2), true);   // 2 uses (more recent)
    put(a, 0, 3, 1024, kAgedUse);                                      // B: 1 use, most recent
    a.touch(handle_of(a, 0, 3), false);                                // LRU front without heat
    auto r = put(a, 1, 0, 1024, pol(A::Mode::aged_lfu, true, {1}));
    require(r && r.evicted.size() == 1 && r.evicted[0].key == A::Key{0, 3}, "T2 the coldest goes, not the LRU");
    r = put(a, 1, 1, 1024, pol(A::Mode::aged_lfu, true, {1}));
    require(r && r.evicted.size() == 1 && r.evicted[0].key == A::Key{0, 1}, "T2 equal heat: the older clock goes");
    inv(a, "T2 order");
    // the same in lru mode: the LRU tail
    A l({4 * 1024});
    for (int e = 0; e < 4; ++e) put(l, 0, e, 1024, pol(A::Mode::lru, false));
    l.touch(handle_of(l, 0, 0));
    auto rl = put(l, 1, 0, 1024, pol(A::Mode::lru, false, {1}));
    require(rl && rl.evicted[0].key == A::Key{0, 1}, "T2 lru reference");
    std::printf("T2b least heat first (not least recent), clock tie-break: PASS\n");
}
void t2_m3_protect() {
    // M3: the layer being computed (`also` = il) is protected in aged_lfu too, even with the least heat
    for (bool protect_il : {true, false}) {
        A a({6 * 1024});
        a.configure_aged_lfu(cfg());
        put(a, 1, 0, 1024, pol(A::Mode::aged_lfu, false));               // il = 1: heat 0 (coldest)
        put(a, 1, 1, 1024, pol(A::Mode::aged_lfu, false));
        put(a, 2, 0, 1024, kAgedUse);                                    // nl = 2
        for (int e = 0; e < 3; ++e) {                                    // layer 3: hot
            put(a, 3, e, 1024, kAgedUse);
            a.touch(handle_of(a, 3, e), true);
        }
        std::vector<int32_t> pr{2};
        if (protect_il) pr.push_back(1);
        auto r = put(a, 2, 9, 1024, pol(A::Mode::aged_lfu, false, pr));
        require(r && r.evicted.size() == 1, "T2 M3 one victim");
        if (protect_il) require(r.evicted[0].key.layer == 3, "T2 M3 also-layer protected in aged_lfu");
        else require(r.evicted[0].key.layer == 1, "T2 M3 control: unprotected coldest goes");
        inv(a, "T2 M3");
    }
    // holds and RESERVED are protected
    A a({3 * 1024});
    a.configure_aged_lfu(cfg());
    put(a, 0, 0, 1024, pol(A::Mode::aged_lfu, false));                   // coldest, held below
    auto hold = a.lookup({0, 0});
    auto res = a.reserve({{0, 1}, 1024}, pol(A::Mode::aged_lfu, false)); // RESERVED, not committed, holds 1
    put(a, 0, 2, 1024, kAgedUse);
    a.touch(handle_of(a, 0, 2), true);
    auto r = put(a, 1, 0, 1024, kAgedUse);
    require(r && r.evicted.size() == 1 && r.evicted[0].key == A::Key{0, 2}, "T2 held / RESERVED never victims");
    inv(a, "T2 holds");
    require(a.drop(hold->handle), "T2 drop hold");
    require(a.commit_ready(res.reservations[0].allocation.handle) && a.drop(res.reservations[0].allocation.handle), "T2 commit");
    inv(a, "T2 holds end");
    std::printf("T2c M3 also-layer protection (aged_lfu) + control, holds / RESERVED protection: PASS\n");
}
void t2_rollback() {
    // exit 1 (no range): every eligible popped victim goes back; the allocator and its heap are unchanged
    A a({8 * 1024, 4 * 1024});
    a.configure_aged_lfu(cfg());
    for (int e = 0; e < 8; ++e) { put(a, 5, e, 1024, kAgedUse); if (e % 2) a.touch(handle_of(a, 5, e), true); }
    for (int e = 0; e < 4; ++e) put(a, 6, e, 1024, kAgedUse);
    a.begin_pass();
    auto hold = a.lookup({6, 1}), hold5 = a.lookup({5, 3});
    const std::string f0 = fingerprint(a), h0 = heap_fp(a);
    // too big for any segment once everything but layer 6 is protected, or fragmented by the hold
    for (const auto& [bytes, protect] : std::vector<std::pair<uint64_t, std::vector<int32_t>>>{
             {4096, {5}}, {3072, {5}}, {2048, {5, 6}}, {8192, {6}}}) {
        auto r = a.reserve({{7, 0}, bytes}, pol(A::Mode::aged_lfu, true, protect));
        require(!r && (r.status == A::Status::no_space || r.status == A::Status::fragmented),
                std::string("T2 rollback expected failure, got ") + A::status_name(r.status));
        require(fingerprint(a) == f0 && heap_fp(a) == h0, "T2 exit 1 atomic (allocator and heap unchanged)");
        inv(a, "T2 rollback");
    }
    // reserve_all with an aged policy that fails late: the transaction and the heap are unchanged
    std::vector<A::Request> rq{{{7, 0}, 1024}, {{7, 1}, 1024}, {{7, 2}, 9000}};
    auto ra = a.reserve_all(rq, pol(A::Mode::aged_lfu, true));
    require(!ra && fingerprint(a) == f0 && heap_fp(a) == h0, "T2 reserve_all rollback");
    a.drop(hold->handle); a.drop(hold5->handle);
    inv(a, "T2 rollback end");
    std::printf("T2d failure exit 1 (no_space / fragmented) and reserve_all rollback: allocator + heap unchanged: PASS"
                " (exit 2 'busy' needs 2^32 metadata indices: same guard, not reachable here)\n");
}
void t2_s3() {
    // S3-opt: ten 33-unit entries, a 43-unit request.  The coldest are s1, s5, s8, then s2: s1+s2 make the range; s5
    // and s8 (outside it) go back into the heap instead of being evicted.
    const uint64_t small = 33 * 256, big = 43 * 256;
    for (bool aged : {true, false}) {
        A a({10 * small});
        if (aged) a.configure_aged_lfu(cfg());
        for (int e = 0; e < 10; ++e) put(a, 0, e, small, aged ? kAgedUse : pol(A::Mode::lru, false));
        if (aged) {
            const int heat[10] = {9, 1, 4, 9, 9, 2, 9, 9, 3, 9};   // uses: s1 < s5 < s8 < s2 < the rest
            for (int e = 0; e < 10; ++e)
                for (int k = 1; k < heat[e]; ++k) a.touch(handle_of(a, 0, e), true);
        } else {                                   // lru: the same victim order through recency
            for (int e : {1, 5, 8, 2, 0, 3, 4, 6, 7, 9}) a.touch(handle_of(a, 0, e));   // tail: 1, 5, 8, 2
        }
        auto r = put(a, 1, 0, big, pol(aged ? A::Mode::aged_lfu : A::Mode::lru, true, {1}));
        require(bool(r), "T2 S3 reserve");
        std::set<int> ev;
        for (auto& v : r.evicted) ev.insert(v.key.expert);
        inv(a, "T2 S3");
        if (aged) {
            require(ev == std::set<int>{1, 2}, "T2 S3-opt: only the victims under the range are evicted");
            require(a.aged_lfu_restored_victims() == 2 && a.peek({0, 5}) && a.peek({0, 8}), "T2 S3-opt: s5, s8 restored");
            require(a.aged_lfu_evict_misses() == 1 && a.aged_lfu_evictions() == 2, "T2 S3 counters");
            require(a.peek({1, 0})->range.offset == small, "T2 S3 range at s1");
        } else {
            require(ev == std::set<int>{1, 5, 8, 2}, "T2 S3 lru path unchanged (evicts every chosen victim)");
        }
    }
    // a victim in another segment is restored too
    A a({4 * small, 3 * small});
    a.configure_aged_lfu(cfg());
    for (int e = 0; e < 4; ++e) put(a, 0, e, small, kAgedUse);
    for (int e = 0; e < 3; ++e) put(a, 2, e, small, kAgedUse);
    for (int e = 0; e < 4; ++e) for (int k = 0; k < 5; ++k) a.touch(handle_of(a, 0, e), true);
    a.touch(handle_of(a, 2, 1), true);             // segment 1: s0 and s2 the coldest, not adjacent; then segment 0
    a.touch(handle_of(a, 0, 1), false);
    for (int k = 0; k < 3; ++k) a.touch(handle_of(a, 0, 0), true), a.touch(handle_of(a, 0, 3), true);
    auto r = put(a, 1, 0, big, pol(A::Mode::aged_lfu, true, {1}));
    require(bool(r), "T2 S3 two segments");
    inv(a, "T2 S3 two segments");
    for (auto& v : r.evicted) require(v.range.segment == r.reservations[0].allocation.range.segment, "T2 S3 victims only under the range");
    require(a.aged_lfu_restored_victims() >= 1, "T2 S3 other-segment victim restored");
    std::printf("T2e S3-opt non-overlapping victims restored (restored=2, evicted {s1,s2}; lru path unchanged; "
                "other segment): PASS\n");
}

// ---------------------------------------------------------------------------------------------------------------- T3
void t3() {
    A a({3 * 1024});
    a.configure_aged_lfu(cfg(0.90, 4));
    put(a, 0, 0, 1024, kAgedUse);                  // X: one use at pass 0
    put(a, 0, 1, 1024, kAgedUse);                  // Y: a use every pass
    int renorms = 0;
    double prev = a.aged_lfu_scale();
    for (int pass = 1; pass <= 2000; ++pass) {
        a.begin_pass();
        const double sc = a.aged_lfu_scale();
        require(std::isfinite(sc) && sc >= 1.0 && sc <= 1e30, "T3 scale range");
        if (sc < prev) ++renorms;
        prev = sc;
        a.touch(handle_of(a, 0, 1), true);
        if (pass % 50 == 0) {
            inv(a, "T3");
            const double hx = a.aged_lfu_key_heat({0, 0}), hy = a.aged_lfu_key_heat({0, 1});
            require(std::isfinite(hx) && std::isfinite(hy) && hx >= 0 && hy > hx, "T3 heats finite and ordered");
            require(hy > 9.0 && hy <= 10.0 + 1e-9, "T3 Y's heat tends to 1/(1-d) = 10");
        }
    }
    require(renorms >= 3, "T3 at least three renormalizations in 2000 passes");
    require(a.aged_lfu_key_heat({0, 0}) == 0.0, "T3 X clipped to 0");
    put(a, 0, 2, 1024, pol(A::Mode::aged_lfu, false));   // Z: no use, then demoted (heat 0, a warm clock)
    a.demote(handle_of(a, 0, 2));
    inv(a, "T3 Z");
    auto r = put(a, 1, 0, 1024, pol(A::Mode::aged_lfu, true, {1}));
    require(r && r.evicted.size() == 1 && r.evicted[0].key == A::Key{0, 2}, "T3 demoted 0 before clipped 0 (warm clock)");
    r = put(a, 1, 1, 1024, pol(A::Mode::aged_lfu, true, {1}));
    require(r && r.evicted.size() == 1 && r.evicted[0].key == A::Key{0, 0}, "T3 clipped 0 before the hot one");
    inv(a, "T3 end");
    std::printf("T3 2000 passes: %d renormalizations, scale in [1, 1e30], no NaN / Inf, demoted < clipped < hot: PASS\n",
                renorms);
}

// ---------------------------------------------------------------------------------------------------------------- T4
void t4() {
    const int W = 7;
    A a({uint64_t(W + 1) * 1024});
    a.configure_aged_lfu(cfg());
    // the unused prefetch P: a key with history (3 uses), cached again by a prefetch and not used
    put(a, 3, 7, 1024, kAgedUse);
    a.touch(handle_of(a, 3, 7), true); a.touch(handle_of(a, 3, 7), true);
    const double hist = a.aged_lfu_key_heat({3, 7});
    // Q: history 2 uses, demoted, then a hit again
    put(a, 3, 8, 1024, kAgedUse); a.touch(handle_of(a, 3, 8), true);
    a.demote(handle_of(a, 3, 8));
    require(a.aged_lfu_entry_heat(handle_of(a, 3, 8)) == 0.0, "T4 S9: demote gives heat 0");
    require(near(a.aged_lfu_key_heat({3, 8}), 2.0), "T4 S9: history kept");
    a.touch(handle_of(a, 3, 8), true);
    require(near(a.aged_lfu_entry_heat(handle_of(a, 3, 8)), 3.0), "T4 re-hit: history + 1");
    a.release(handle_of(a, 3, 8));
    // byte_warm: rank 0..W-1 into free space, each one less recent (lru policy, no use counted), demoted
    A::Policy keep = pol(A::Mode::lru, false, {0, 1, 2, 3});
    for (int k = 0; k < W; ++k) {
        auto r = a.reserve({{1, k}, 1024}, keep);
        require(r && r.evicted.empty(), "T4 warm into free space only");
        const auto h = r.reservations[0].allocation.handle;
        a.commit_ready(h); a.demote(h); a.drop(h);
    }
    a.demote(handle_of(a, 3, 7));                  // the unused prefetch goes first
    require(near(a.aged_lfu_key_heat({3, 7}), hist), "T4 demote keeps the history");
    inv(a, "T4 warm");
    std::vector<A::Key> order;
    for (int k = 0; k <= W; ++k) {
        auto r = put(a, 2, k, 1024, pol(A::Mode::aged_lfu, true, {2}));
        require(r && r.evicted.size() == 1, "T4 one victim");
        order.push_back(r.evicted[0].key);
        inv(a, "T4 evict");
    }
    require(order[0] == A::Key{3, 7}, "T4 the unused prefetch first");
    for (int k = 0; k < W; ++k) require(order[size_t(k) + 1] == A::Key{1, W - 1 - k}, "T4 warm ranks W-1 .. 0");
    std::printf("T4 demote (S9): unused prefetch first, warm ranks %d..0, history kept, re-hit = history + 1: PASS\n", W - 1);
}

// ---------------------------------------------------------------------------------------------------------------- T5
void t5() {
    // the byte cache's base segment + two elastic segments (lent at decode, taken back at a prompt); layers 0..3 trunk,
    // 4 = the NextN key row.  r64 -> decode -> r131 -> decode -> r262 (prompts as batch-prefetch sweeps), each followed
    // by fast_prefill's warm (W157: every layer protected: warm_evicted must stay 0); S1 switches in between.
    const uint64_t unit = 1024;
    A a({40 * unit, 12 * unit, 12 * unit});
    a.set_segment_usable(1, 0); a.set_segment_usable(2, 0);
    std::mt19937_64 rng(226005);
    a.configure_aged_lfu(cfg(0.90, 5));
    uint64_t warm_evicted = 0, busy_checked = 0, switches = 0;
    auto bytes_of = [&](int layer) { return layer == 4 ? unit + 256 : unit; };
    auto warm = [&] {
        A::Policy keep = pol(A::Mode::lru, false, {0, 1, 2, 3, 4});
        for (int k = 0; k < 64; ++k) {
            const int l = k % 4, e = 200 + k;
            if (a.peek({l, e})) continue;
            auto r = a.reserve({{l, e}, bytes_of(l)}, keep);
            if (!r) break;
            warm_evicted += r.evicted.size();
            const auto h = r.reservations[0].allocation.handle;
            a.commit_ready(h); a.demote(h); a.drop(h);
        }
        inv(a, "T5 warm");
    };
    auto prompt = [&](int rows) {
        // take the lent segments back (their experts evicted); a held entry there makes it busy and atomic
        for (uint32_t s : {1u, 2u}) {
            if (rng() % 3 == 0) {
                for (auto p : a.allocations())
                    if (p.range.segment == s && !p.retired && p.state == A::State::READY) {
                        auto h = a.lookup(p.key);
                        const std::string f0 = fingerprint(a), h0 = heap_fp(a);
                        auto r = a.set_segment_usable(s, 0);
                        require(!r && r.status == A::Status::busy && fingerprint(a) == f0 && heap_fp(a) == h0,
                                "T5 busy take-back atomic");
                        ++busy_checked;
                        a.drop(h->handle);
                        break;
                    }
            }
            require(bool(a.set_segment_usable(s, 0)), "T5 take back");
            inv(a, "T5 take back");
        }
        for (int l = 0; l < 4; ++l) {              // the sweep: a layer's experts, reserve_all, no use counted
            std::vector<A::Request> rq;
            for (int e = 0; e < std::min(rows / 8, 24); ++e) rq.push_back({{l, int(rng() % 40)}, bytes_of(l)});
            std::sort(rq.begin(), rq.end(), [](auto& x, auto& y) { return x.key.expert < y.key.expert; });
            rq.erase(std::unique(rq.begin(), rq.end(), [](auto& x, auto& y) { return x.key == y.key; }), rq.end());
            auto r = a.reserve_all(rq, pol(A::Mode::prompt_sweep, false, {}, l));
            if (r) for (auto& v : r.reservations) { if (v.created) a.commit_ready(v.allocation.handle); a.drop(v.allocation.handle); }
            inv(a, "T5 sweep");
        }
        warm();
    };
    auto decode = [&](int passes) {
        require(bool(a.set_segment_usable(1, 12 * unit)) && bool(a.set_segment_usable(2, 12 * unit)), "T5 lend");
        for (int p = 0; p < passes; ++p) {
            a.begin_pass();
            for (int l = 0; l < 5; ++l) {
                for (int j = 0; j < 3; ++j) {
                    const int e = int(rng() % 48);
                    if (auto c = a.peek({l, e})) { a.touch(c->handle, true); continue; }
                    auto r = put(a, l, e, bytes_of(l), pol(A::Mode::aged_lfu, true, {l}));
                    require(bool(r), "T5 decode miss");
                }
            }
            if (rng() % 97 == 0) {                 // S1: lru <-> aged_lfu without rebuilding (segments stay)
                const bool on = !a.aged_lfu_enabled();
                a.configure_aged_lfu(on ? cfg(0.90, 5) : A::AgedLfuConfig{});
                ++switches;
                require(a.segment_usable(1) == 12 * unit && a.segment_usable(2) == 12 * unit, "T5 S1 keeps the lent segments");
            }
            inv(a, "T5 decode");
        }
    };
    prompt(64); decode(300); prompt(131); decode(300); prompt(262); decode(100);
    require(warm_evicted == 0, "T5 warm_evicted == 0");
    require(busy_checked > 0 && switches > 0, "T5 exercised busy and S1");
    std::printf("T5 W14 elastic lend/take-back + warm (warm_evicted=0) + r64/r131/r262 + %llu S1 switches, %llu busy "
                "take-backs atomic: PASS\n", (unsigned long long) switches, (unsigned long long) busy_checked);
}

// ---------------------------------------------------------------------------------------------------------------- T6
B::Handle bh(A::Handle h) { return B::Handle{h.index, h.generation}; }
B::Policy bp(const A::Policy& p) {
    B::Policy q;
    q.mode = p.mode == A::Mode::prompt_sweep ? B::Mode::prompt_sweep : B::Mode::lru;
    q.current_layer = p.current_layer;
    q.protect_layers = p.protect_layers;
    return q;
}
// expert_alloc_test.cpp's random_stress operation mix, on the new allocator and the base one in lockstep.
// variant 0: aged_lfu off, the base's modes; 1: off, aged_lfu wherever the base uses lru (M4-1: the lru branch);
// 2: aged_lfu configured but only lru / prompt_sweep policies (the heap never decides), touches count or not.
std::string t6_variant(int variant, uint64_t seed, size_t steps) {
    A a({32 * 256, 23 * 256, 17 * 256});
    B b({32 * 256, 23 * 256, 17 * 256});
    if (variant == 2) a.configure_aged_lfu(cfg(0.90, 8));
    std::vector<A::Handle> held;
    std::mt19937_64 rng(seed);
    auto same = [&](const char* what, size_t step) {
        if (fingerprint(a) != fingerprint(b))
            throw std::runtime_error(std::string("T6 fingerprint differs from base f5d3f744 after ") + what +
                                     " at step " + std::to_string(step) + " variant " + std::to_string(variant));
    };
    for (size_t step = 0; step < steps; ++step) {
        const unsigned op = static_cast<unsigned>(rng() % 12);
        const A::Key key{int32_t(rng() % 8), int32_t(rng() % 16)};
        if (op < 4) {
            A::Policy p;
            if (rng() % 2) { p.mode = A::Mode::prompt_sweep; p.current_layer = int32_t(rng() % 8); }
            if (rng() % 3 == 0) p.protect_layers.push_back(int32_t(rng() % 8));
            const B::Policy q = bp(p);
            if (variant == 1 && p.mode == A::Mode::lru) p.mode = A::Mode::aged_lfu;
            if (variant == 2) p.count_use = rng() % 2;
            std::vector<A::Request> rr{{key, 1 + rng() % (7 * 256)}};
            if (op == 3) rr.push_back({{key.layer, key.expert + 16}, 1 + rng() % (5 * 256)});
            std::vector<B::Request> rb;
            for (auto& r : rr) rb.push_back({{r.key.layer, r.key.expert}, r.bytes});
            auto ra = op == 3 ? a.reserve_all(rr, p) : a.reserve(rr[0], p);
            auto rbb = op == 3 ? b.reserve_all(rb, q) : b.reserve(rb[0], q);
            if (ra.status != A::Status(int(rbb.status)) || ra.evicted.size() != rbb.evicted.size() ||
                ra.fallback != rbb.fallback)
                throw std::runtime_error("T6 result differs at step " + std::to_string(step));
            for (size_t k = 0; k < ra.evicted.size(); ++k)
                if (!(ra.evicted[k].handle.index == rbb.evicted[k].handle.index && ra.evicted[k].key.layer == rbb.evicted[k].key.layer &&
                      ra.evicted[k].key.expert == rbb.evicted[k].key.expert))
                    throw std::runtime_error("T6 victim differs at step " + std::to_string(step));
            if (ra) for (auto& r : ra.reservations) held.push_back(r.allocation.handle);
        } else if (op == 4) {
            auto x = a.lookup(key); auto y = b.lookup({key.layer, key.expert});
            if (bool(x) != bool(y)) throw std::runtime_error("T6 lookup differs");
            if (x) held.push_back(x->handle);
        } else if (op == 5) { a.invalidate_all(); b.invalidate_all(); }
        else if (op == 6) {
            const uint32_t s = static_cast<uint32_t>(rng() % a.segment_count());
            const uint64_t v = (rng() % (a.segment_bytes(s) / 256 + 1)) * 256;
            auto x = a.set_segment_usable(s, v); auto y = b.set_segment_usable(s, v);
            if (bool(x) != bool(y) || x.evicted.size() != y.evicted.size()) throw std::runtime_error("T6 shrink differs");
        } else if (op == 7 && step < steps / 2 && a.segment_count() < 7) { a.add_segment(9 * 256 + 37); b.add_segment(9 * 256 + 37); }
        else if (!held.empty()) {
            const size_t k = size_t(rng() % held.size());
            const auto h = held[k];
            if (op == 8) { require(a.release(h) == b.release(bh(h)), "T6 release"); }
            else if (op == 9) { require(a.commit_ready(h) == b.commit_ready(bh(h)), "T6 commit"); }
            else if (op == 10) {
                const bool count = variant == 2 && rng() % 2;
                require(a.touch(h, count) == b.touch(bh(h)), "T6 touch");
                require(a.demote(h) == b.demote(bh(h)), "T6 demote");
            } else {
                require(a.drop(h) == b.drop(bh(h)), "T6 drop");
                held[k] = held.back(); held.pop_back();
            }
        }
        if (variant == 2 && step % 7 == 0) a.begin_pass();
        same("op", step);
        if (step % 97 == 0) { inv(a, "T6"); inv(b, "T6 base"); }
    }
    inv(a, "T6 end");
    return fingerprint(a);
}
void t6() {
    const uint64_t seed = 53021002;
    const size_t steps = 30000;
    std::string f[3];
    for (int v = 0; v < 3; ++v) f[v] = t6_variant(v, seed, steps);
    require(f[0] == f[1], "T6 variants 0 and 1 (same random stream) end alike");   // variant 2 draws extra numbers
    std::printf("T6 Mode::lru zero regression vs base f5d3f744 (seed %llu, %zu steps x 3 variants, every step's "
                "fingerprint and victims equal to the base; off / aged_lfu-unconfigured / aged-configured+lru-policies): "
                "PASS (final fingerprint hashes %016llx %016llx %016llx)\n",
                (unsigned long long) seed, steps, (unsigned long long) std::hash<std::string>{}(f[0]),
                (unsigned long long) std::hash<std::string>{}(f[1]), (unsigned long long) std::hash<std::string>{}(f[2]));
    // the base file's own random_stress seed run is in strata-glm-expert-alloc-test (unchanged, run separately)
}

// ------------------------------------------------------------------------------------------------- random aged stress
void aged_stress(uint64_t seed, size_t steps) {
    A a({48 * 256, 31 * 256, 19 * 256});
    a.configure_aged_lfu(cfg(0.90, 8));
    std::mt19937_64 rng(seed);
    std::map<std::pair<uint32_t, uint64_t>, uint32_t> holds;   // our holds (index, generation) -> count
    std::vector<A::Handle> hs;
    uint64_t ok = 0, failed = 0;
    for (size_t step = 0; step < steps; ++step) {
        const unsigned op = static_cast<unsigned>(rng() % 14);
        const A::Key key{int32_t(rng() % 8), int32_t(rng() % 16)};
        if (op < 5) {
            A::Policy p = pol(rng() % 4 ? A::Mode::aged_lfu : (rng() % 2 ? A::Mode::lru : A::Mode::prompt_sweep), rng() % 2);
            if (p.mode == A::Mode::prompt_sweep) p.current_layer = int32_t(rng() % 8);
            if (rng() % 2) p.protect_layers.push_back(int32_t(rng() % 8));
            const std::string f0 = fingerprint(a), h0 = heap_fp(a);
            std::vector<A::Request> rr{{key, 1 + rng() % (9 * 256)}};
            if (op == 4) rr.push_back({{key.layer, key.expert + 16}, 1 + rng() % (5 * 256)});
            auto r = op == 4 ? a.reserve_all(rr, p) : a.reserve(rr[0], p);
            if (r) {
                ++ok;
                for (auto& v : r.evicted) {
                    require(!holds.count({v.handle.index, v.handle.generation}), "stress held victim");
                    require(v.state == A::State::READY, "stress RESERVED victim");
                    require(std::find(p.protect_layers.begin(), p.protect_layers.end(), v.key.layer) == p.protect_layers.end(),
                            "stress protected victim");
                }
                for (auto& v : r.reservations) { ++holds[{v.allocation.handle.index, v.allocation.handle.generation}]; hs.push_back(v.allocation.handle); }
            } else {
                ++failed;
                require(fingerprint(a) == f0 && heap_fp(a) == h0, std::string("stress rollback ") + A::status_name(r.status));
            }
        } else if (op == 5) { if (auto x = a.lookup(key)) { ++holds[{x->handle.index, x->handle.generation}]; hs.push_back(x->handle); } }
        else if (op == 6) a.begin_pass();
        else if (op == 7 && rng() % 8 == 0) a.invalidate_all();
        else if (op == 8 && rng() % 4 == 0) {
            const uint32_t s = static_cast<uint32_t>(rng() % a.segment_count());
            const std::string f0 = fingerprint(a), h0 = heap_fp(a);
            auto r = a.set_segment_usable(s, (rng() % (a.segment_bytes(s) / 256 + 1)) * 256);
            if (!r) require(fingerprint(a) == f0 && heap_fp(a) == h0, "stress shrink rollback");
        } else if (op == 9 && rng() % 64 == 0) a.reset_heat();
        else if (op == 9 && rng() % 2) { if (rng() % 2) a.begin_deferred_skips(); else a.end_deferred_skips(); }   // S2
        else if (!hs.empty()) {
            const size_t k = size_t(rng() % hs.size());
            const auto h = hs[k];
            if (op == 10) a.release(h);
            else if (op == 11) a.commit_ready(h);
            else if (op == 12) { a.touch(h, rng() % 2); if (rng() % 3 == 0) a.demote(h); }
            else {
                require(a.drop(h), "stress drop");
                auto it = holds.find({h.index, h.generation});
                if (--it->second == 0) holds.erase(it);
                hs[k] = hs.back(); hs.pop_back();
            }
        }
        inv(a, "stress step " + std::to_string(step));
    }
    std::printf("aged_lfu random stress (seed %llu, %zu steps, invariants every step): %llu ok / %llu failed reserves "
                "(all rolled back), evictions=%llu restored=%llu: PASS\n", (unsigned long long) seed, steps,
                (unsigned long long) ok, (unsigned long long) failed, (unsigned long long) a.aged_lfu_evictions(),
                (unsigned long long) a.aged_lfu_restored_victims());
}

// ---------------------------------------------------------------------------------------------------------------- T7
using Clock = std::chrono::steady_clock;
double ns(Clock::duration d) { return double(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count()); }
struct Bench { double hit_ns = 0, miss_ns = 0, all_ns = 0; };
Bench t7a_run(bool aged) {
    const uint64_t small = 35 * 256;
    const int N = 2000;
    A a({uint64_t(N) * small});
    if (aged) a.configure_aged_lfu(cfg(0.90, 48));
    std::mt19937_64 rng(226007);
    std::vector<A::Key> live;
    for (int k = 0; k < N; ++k) {
        const A::Key key{k % 42, k / 42};
        put(a, key.layer, key.expert, small, aged ? kAgedUse : pol(A::Mode::lru, false));
        live.push_back(key);
    }
    int next = N;
    Clock::duration th{}, tm{};
    const A::Policy mp = aged ? pol(A::Mode::aged_lfu, true, {41}) : pol(A::Mode::lru, false, {41});
    int n_miss = 0;
    for (int round = 0; round < 20000; ++round) {
        if (round % 4 == 0) a.begin_pass();
        A::Handle hh[5];
        for (auto& h : hh) h = a.peek(live[size_t(rng() % live.size())])->handle;
        const auto t0 = Clock::now();
        for (auto& h : hh) a.touch(h, true);
        th += Clock::now() - t0;
        A::Key key{next % 41, (next / 41) % 288};
        while (a.peek(key)) { ++next; key = A::Key{next % 41, (next / 41) % 288}; }
        ++next;
        const auto t2 = Clock::now();
        auto r = a.reserve({key, small}, mp);
        a.commit_ready(r.reservations[0].allocation.handle);
        a.drop(r.reservations[0].allocation.handle);
        tm += Clock::now() - t2;
        ++n_miss;
        require(r.evicted.size() == 1, "T7a one victim");
        for (auto& v : r.evicted) for (auto& l : live) if (l == v.key) { l = key; break; }
    }
    inv(a, "T7a");
    Bench b;
    b.hit_ns = ns(th) / 100000.0; b.miss_ns = ns(tm) / n_miss; b.all_ns = (ns(th) + ns(tm)) / (100000.0 + n_miss);
    return b;
}
double t7b_run(uint64_t trunk_bytes, uint64_t nextn_bytes, double* restored_per_miss, int batch = 1, bool aged = true) {
    // 100 NextN (layer 45) entries with heat 0 sit at the heap's root, protected on every NextN miss (S2)
    const int N = 2000, P = 100;
    A a({uint64_t(N - P) * trunk_bytes + uint64_t(P) * nextn_bytes});
    if (aged) a.configure_aged_lfu(cfg(0.90, 46));
    std::mt19937_64 rng(226008);
    for (int k = 0; k < P; ++k) put(a, 45, k, nextn_bytes, pol(A::Mode::aged_lfu, false));
    int next = 0;
    for (int k = 0; k < N - P; ++k, ++next) {
        put(a, next % 42, next / 42, trunk_bytes, kAgedUse);
        if (rng() % 2) a.touch(handle_of(a, next % 42, next / 42), true);
    }
    Clock::duration t{};
    const A::Policy keep = pol(aged ? A::Mode::aged_lfu : A::Mode::lru, true, {45});
    std::vector<int32_t> all;
    for (int l = 0; l < 42; ++l) all.push_back(l);
    all.push_back(45);
    const A::Policy refill = pol(A::Mode::aged_lfu, true, all);   // into free space only
    const uint64_t r0 = a.aged_lfu_restored_victims();
    std::vector<A::Handle> pending;
    size_t evn = 0;
    for (int m = 0; m < 20000; ++m) {
        if (m % 4 == 0) a.begin_pass();
        const A::Key key{45, P + m % (288 - P)};
        const bool last = m % batch == batch - 1 || m == 19999;
        const auto t0 = Clock::now();
        if (batch > 1 && m % batch == 0) a.begin_deferred_skips();   // one NextN call: `batch` misses
        auto r = a.reserve({key, nextn_bytes}, keep);
        if (batch > 1 && last) a.end_deferred_skips();
        const auto t1 = Clock::now();
        require(bool(r), "T7b NextN miss");
        t += t1 - t0;
        a.commit_ready(r.reservations[0].allocation.handle);
        a.drop(r.reservations[0].allocation.handle);
        // untimed, after the call's last miss: its NextN entries go again and trunk entries take the space back
        // (layer 45 stays 100 entries; a release or refill inside the batch would end its deferral early)
        pending.push_back(r.reservations[0].allocation.handle);
        evn += r.evicted.size();
        if (!last) continue;
        for (auto ph : pending) a.release(ph);
        pending.clear();
        const size_t n_ev = evn;
        evn = 0;
        for (size_t v = 0; v < n_ev; ++v) {
            A::Key tk{next % 42, (next / 42) % 288};
            while (a.peek(tk)) { ++next; tk = A::Key{next % 42, (next / 42) % 288}; }
            ++next;
            put(a, tk.layer, tk.expert, trunk_bytes, refill);   // may not fit (a fragment): the cache keeps the gap
        }
    }
    inv(a, "T7b");
    *restored_per_miss = double(a.aged_lfu_restored_victims() - r0) / 20000.0;
    return ns(t) / 20000.0;
}
void t7(bool gate) {
    const Bench lru = t7a_run(false), aged = t7a_run(true);
    std::printf("T7a N=2000 live, 100,000 hits + 20,000 misses: lru hit %.1f ns, miss %.1f ns, all %.1f ns/op; "
                "aged_lfu hit %.1f ns, miss %.1f ns, all %.1f ns/op\n", lru.hit_ns, lru.miss_ns, lru.all_ns,
                aged.hit_ns, aged.miss_ns, aged.all_ns);
    double rest = 0, dummy = 0;
    const double eq1 = t7b_run(35 * 256, 35 * 256, &dummy, 1);
    const double eq4 = t7b_run(35 * 256, 35 * 256, &dummy, 4);
    const double eq4_lru = t7b_run(35 * 256, 35 * 256, &dummy, 4, false);
    const double real1 = t7b_run(35 * 256, 36 * 256, &dummy, 1);
    const double real4 = t7b_run(35 * 256, 36 * 256, &rest, 4);
    const double real4_lru = t7b_run(35 * 256, 36 * 256, &dummy, 4, false);
    std::printf("T7b (S2) 100 protected NextN entries at the root, 20,000 NextN misses (us/miss):\n"
                "  equal sizes:            aged_lfu single %.2f | aged_lfu batch of 4 (deferred skips) %.2f | lru %.2f\n"
                "  NextN 36 / trunk 35 u:  aged_lfu single %.2f | aged_lfu batch of 4 %.2f (restored %.2f victims/miss)"
                " | lru %.2f\n",
                eq1 / 1000.0, eq4 / 1000.0, eq4_lru / 1000.0, real1 / 1000.0, real4 / 1000.0, rest, real4_lru / 1000.0);
    if (gate) {
        require(aged.all_ns < 200.0, "T7a aged_lfu < 200 ns/op (all ops)");
        require(eq4 < 5000.0 && real4 < 5000.0, "T7b < 5 us per NextN miss (S2 gate, the engine's batched form)");
        std::printf("T7 gates (T7a aged_lfu < 200 ns/op over all ops; T7b batched < 5 us/miss, both size mixes): PASS\n");
    } else std::printf("T7 gates not applied (--no-bench-gate)\n");
}
} // namespace

// ---------------------------------------------------------------------------------------------------------------- T8
void t8_reset_heat() {
    // three equal histories: g (aged_lfu, reset), h (aged_lfu, no reset), l (lru); 8 entries, uneven counted uses
    A g({8 * 512}), h({8 * 512}), l({8 * 512});
    g.configure_aged_lfu(cfg()); h.configure_aged_lfu(cfg());
    for (int e = 0; e < 8; ++e) {
        put(g, 0, e, 512, kAgedUse); put(h, 0, e, 512, kAgedUse); put(l, 0, e, 512, pol(A::Mode::lru, false));
    }
    for (int pass = 0; pass < 5; ++pass) {
        g.begin_pass(); h.begin_pass();
        for (int e : {0, 0, 1, 5, 0, 2}) {                // expert 0 hot, the most recent ones (6, 7) cold
            g.touch(handle_of(g, 0, e), true); h.touch(handle_of(h, 0, e), true); l.touch(handle_of(l, 0, e));
        }
    }
    // counted uses (an uncounted touch keeps last_clk in aged_lfu: the tie-break after a reset is the last counted use)
    for (int e : {7, 6}) { g.touch(handle_of(g, 0, e), true); h.touch(handle_of(h, 0, e), true); l.touch(handle_of(l, 0, e)); }
    require(g.aged_lfu_entry_heat(handle_of(g, 0, 0)) > 1.0, "T8 heat built");
    const std::string before = fingerprint(g);
    g.reset_heat();
    inv(g, "T8 after reset_heat");
    require(fingerprint(g) == before, "T8 reset_heat keeps every entry (fingerprint)");
    for (auto p : g.allocations()) require(g.aged_lfu_entry_heat(p.handle) == 0.0, "T8 every heat 0");
    require(g.aged_lfu_heap_size() == g.stats().live, "T8 heap = live");
    int differ = 0;
    for (int k = 0; k < 8; ++k) {                         // misses without a counted use: g follows l, h does not
        const auto rg = put(g, 1, k, 512, pol(A::Mode::aged_lfu, false));
        const auto rh = put(h, 1, k, 512, pol(A::Mode::aged_lfu, false));
        const auto rl = put(l, 1, k, 512, pol(A::Mode::lru, false));
        require(rg && rh && rl && rg.evicted.size() == 1 && rh.evicted.size() == 1 && rl.evicted.size() == 1, "T8 one victim");
        require(rg.evicted[0].key == rl.evicted[0].key, "T8 after the reset: the LRU victim at k=" + std::to_string(k));
        differ += !(rh.evicted[0].key == rl.evicted[0].key);
        inv(g, "T8 step");
    }
    require(differ > 0, "T8 without the reset the heat decides (control)");
    // and a counted use after the reset builds heat again from zero
    g.begin_pass();
    g.touch(handle_of(g, 1, 3), true);
    require(g.aged_lfu_entry_heat(handle_of(g, 1, 3)) > 0.0, "T8 heat restarts");
    std::printf("T8 reset_heat: entries kept, heats 0, LRU victims for 8 misses (control differs in %d): PASS\n", differ);
}

// ---------------------------------------------------------------------------------------------------------------- T9
// Build 7b (GLMNEXT-26 Track E): 2-speed decaying heat tests (T9a..T9g)
namespace {
A::AgedLfuConfig cfg_two(double df = 0.75, double ds = 0.98, double alpha = 0.30, int layers = 48) {
    A::AgedLfuConfig c;
    c.enabled = true; c.two_speed = true;
    c.decay_fast = df; c.decay_slow = ds; c.alpha = alpha;
    c.max_layers = layers; c.max_experts = 288;
    return c;
}
std::string heap_fp_two(const A& a) {
    std::ostringstream out;
    out << heap_fp(a) << "/ss=" << a.aged_lfu_scale_slow();
    return out.str();
}

void t9a_degenerate_equivalence() {
    // d_f == d_s == 0.95 must produce 100% identical hit/miss/eviction series and allocator fingerprint to single-speed
    // aged_lfu(0.95) across 12,000 steps per alpha (36,000 total steps), including set_segment_floor, reset_heat,
    // demote, deferred skips, and reserve_all.
    const double alphas[] = {0.30, 0.50, 0.70};
    uint64_t total_steps = 0, total_evicts = 0, total_hits = 0, total_misses = 0;
    for (int ai = 0; ai < 3; ++ai) {
        const double alpha = alphas[ai];
        A s({48 * 256, 31 * 256, 19 * 256});
        A t({48 * 256, 31 * 256, 19 * 256});
        s.configure_aged_lfu(cfg(0.95, 8));
        t.configure_aged_lfu(cfg_two(0.95, 0.95, alpha, 8));
        std::mt19937_64 rng(7026001ull + uint64_t(ai) * 997ull);
        std::vector<A::Handle> held;
        constexpr size_t kSteps = 12000;
        for (size_t step = 0; step < kSteps; ++step) {
            const unsigned op = static_cast<unsigned>(rng() % 15);
            const A::Key key{int32_t(rng() % 8), int32_t(rng() % 24)};
            if (op < 5) {
                A::Policy p = pol(rng() % 5 ? A::Mode::aged_lfu : (rng() % 2 ? A::Mode::lru : A::Mode::prompt_sweep), rng() % 2);
                if (p.mode == A::Mode::prompt_sweep) p.current_layer = int32_t(rng() % 8);
                if (rng() % 3 == 0) p.protect_layers.push_back(int32_t(rng() % 8));
                std::vector<A::Request> rr{{key, 256u * (1 + rng() % 6)}};
                if (op == 4) rr.push_back({{key.layer, key.expert + 24}, 256u * (1 + rng() % 4)});
                auto rs = op == 4 ? s.reserve_all(rr, p) : s.reserve(rr[0], p);
                auto rt = op == 4 ? t.reserve_all(rr, p) : t.reserve(rr[0], p);
                require(rs.status == rt.status && rs.fallback == rt.fallback &&
                        rs.reservations.size() == rt.reservations.size() && rs.evicted.size() == rt.evicted.size(),
                        "T9a reserve result mismatch at step " + std::to_string(step));
                for (size_t k = 0; k < rs.reservations.size(); ++k) {
                    require(rs.reservations[k].created == rt.reservations[k].created &&
                            rs.reservations[k].allocation.handle == rt.reservations[k].allocation.handle,
                            "T9a reservation mismatch at step " + std::to_string(step));
                    if (rs.reservations[k].created) ++total_misses; else ++total_hits;
                }
                for (size_t k = 0; k < rs.evicted.size(); ++k) {
                    require(rs.evicted[k].handle == rt.evicted[k].handle && rs.evicted[k].key == rt.evicted[k].key,
                            "T9a victim mismatch at step " + std::to_string(step));
                }
                total_evicts += rs.evicted.size();
                if (rs) for (auto& r : rs.reservations) held.push_back(r.allocation.handle);
            } else if (op == 5) {
                auto xs = s.lookup(key), xt = t.lookup(key);
                require(bool(xs) == bool(xt), "T9a lookup mismatch");
                if (xs) { require(xs->handle == xt->handle, "T9a lookup handle"); held.push_back(xs->handle); }
            } else if (op == 6) {
                s.begin_pass(); t.begin_pass();
            } else if (op == 7 && rng() % 12 == 0) {
                s.invalidate_all(); t.invalidate_all();
            } else if (op == 8 && rng() % 4 == 0) {
                const uint32_t seg = static_cast<uint32_t>(rng() % s.segment_count());
                if (rng() % 2) {
                    const uint64_t lo = s.segment_floor(seg) / 256, hi = s.segment_bytes(seg) / 256;
                    const uint64_t v = (lo + rng() % (hi - lo + 1)) * 256;
                    auto xs = s.set_segment_usable(seg, v), xt = t.set_segment_usable(seg, v);
                    require(xs.status == xt.status && xs.evicted.size() == xt.evicted.size(), "T9a usable mismatch");
                } else {
                    const uint64_t hi = s.segment_usable(seg) / 256;
                    const uint64_t v = (rng() % (hi + 1)) * 256;
                    auto xs = s.set_segment_floor(seg, v), xt = t.set_segment_floor(seg, v);
                    require(xs.status == xt.status && xs.evicted.size() == xt.evicted.size(), "T9a floor mismatch");
                }
            } else if (op == 9 && rng() % 128 == 0) {
                s.reset_heat(); t.reset_heat();
            } else if (op == 9 && rng() % 2) {
                if (rng() % 2) { s.begin_deferred_skips(); t.begin_deferred_skips(); }
                else { s.end_deferred_skips(); t.end_deferred_skips(); }
            } else if (!held.empty()) {
                const size_t k = size_t(rng() % held.size());
                const auto h = held[k];
                if (op == 10) require(s.release(h) == t.release(h), "T9a release");
                else if (op == 11) require(s.commit_ready(h) == t.commit_ready(h), "T9a commit");
                else if (op == 12) {
                    const bool cnt = rng() % 2;
                    require(s.touch(h, cnt) == t.touch(h, cnt), "T9a touch");
                    if (rng() % 4 == 0) require(s.demote(h) == t.demote(h), "T9a demote");
                } else {
                    require(s.drop(h) == t.drop(h), "T9a drop");
                    held[k] = held.back(); held.pop_back();
                }
            }
            require(fingerprint(s) == fingerprint(t), "T9a fingerprint diverged at step " + std::to_string(step));
            if (step % 97 == 0) { inv(s, "T9a single"); inv(t, "T9a two"); }
            ++total_steps;
        }
        inv(s, "T9a single end"); inv(t, "T9a two end");
        require(s.aged_lfu_evictions() == t.aged_lfu_evictions() &&
                s.aged_lfu_evict_misses() == t.aged_lfu_evict_misses() &&
                s.aged_lfu_restored_victims() == t.aged_lfu_restored_victims(),
                "T9a aged counters mismatch");
    }
    // Also verify degenerate equivalence across multiple scale renormalizations (2,000 passes at d=0.95 -> renorm at ~1347)
    {
        A s({6 * 1024}), t({6 * 1024});
        s.configure_aged_lfu(cfg(0.95, 4));
        t.configure_aged_lfu(cfg_two(0.95, 0.95, 0.30, 4));
        std::mt19937_64 rng(7026099ull);
        int renorms = 0;
        double prev = t.aged_lfu_scale();
        for (int pass = 0; pass < 3000; ++pass) {
            s.begin_pass(); t.begin_pass();
            if (t.aged_lfu_scale() < prev) ++renorms;
            prev = t.aged_lfu_scale();
            for (int j = 0; j < 2; ++j) {
                const int e = int(rng() % 12);
                auto rs = put(s, 0, e, 1024, kAgedUse), rt = put(t, 0, e, 1024, kAgedUse);
                require(rs.status == rt.status && rs.evicted.size() == rt.evicted.size(), "T9a renorm result");
                for (size_t k = 0; k < rs.evicted.size(); ++k)
                    require(rs.evicted[k].key == rt.evicted[k].key, "T9a renorm victim");
            }
            require(fingerprint(s) == fingerprint(t), "T9a renorm fp at pass " + std::to_string(pass));
        }
        require(renorms >= 2, "T9a renorm triggered >= 2 times");
        inv(t, "T9a renorm end");
    }
    std::printf("T9a degenerate equivalence (d_f==d_s==0.95 vs aged_lfu(0.95), 3 alphas x 12,000=%llu steps, "
                "hits=%llu misses=%llu evictions=%llu + 3,000-pass renorm): 100%% IDENTICAL: PASS\n",
                (unsigned long long) total_steps, (unsigned long long) total_hits,
                (unsigned long long) total_misses, (unsigned long long) total_evicts);
}

void t9b_arithmetic_and_inversion() {
    // Part 1: exact EMA-normalized 2-speed formula over 600 passes
    const double df = 0.75, ds = 0.98, alpha = 0.30;
    A a({512 * 256});
    a.configure_aged_lfu(cfg_two(df, ds, alpha, 4));
    std::mt19937_64 rng(7026002ull);
    std::map<std::pair<int, int>, std::vector<int>> uses;
    int now = 0;
    for (int e = 0; e < 32; ++e) {
        const bool count = e % 3 != 0;
        require(bool(put(a, e % 4, e, 256 * (1 + e % 3), pol(A::Mode::aged_lfu, count))), "T9b put");
        if (count) uses[{e % 4, e}].push_back(now);
    }
    auto expect_pair = [&](std::pair<int, int> k) {
        double hf = 0.0, hs = 0.0;
        for (int t : uses[k]) {
            hf += std::pow(df, now - t);
            hs += std::pow(ds, now - t);
        }
        return std::pair<double, double>{hf, hs};
    };
    for (int pass = 0; pass < 600; ++pass) {
        a.begin_pass(); ++now;
        for (int j = 0; j < 6; ++j) {
            const int e = int(rng() % 32);
            const std::pair<int, int> k{e % 4, e};
            const auto h = handle_of(a, k.first, k.second);
            if (rng() % 3 != 0) { require(a.touch(h, true), "T9b touch"); uses[k].push_back(now); }
            else require(a.touch(h, false), "T9b touch false");
        }
        if (pass % 37 == 0) {
            inv(a, "T9b arith");
            for (int e = 0; e < 32; ++e) {
                const std::pair<int, int> k{e % 4, e};
                const auto [ef, es] = expect_pair(k);
                const double escore = alpha * (1.0 - df) * ef + (1.0 - alpha) * (1.0 - ds) * es;
                // Note: fast terms older than ~240 passes clip at 1e-18 during fast renorm (~1e-18 tol)
                require(std::fabs(a.aged_lfu_key_heat_fast({k.first, k.second}) - ef) <= 1e-9 * std::max(1.0, ef), "T9b hf");
                require(std::fabs(a.aged_lfu_key_heat_slow({k.first, k.second}) - es) <= 1e-9 * std::max(1.0, es), "T9b hs");
                require(near(a.aged_lfu_key_heat({k.first, k.second}), escore), "T9b score");
                require(near(a.aged_lfu_entry_heat(handle_of(a, k.first, k.second)), escore), "T9b entry score");
            }
        }
    }
    // Part 2: explicit heap-order inversion across pass boundaries
    // Entry B (slow structural veteran) vs Entry A (short burst). At pass 19, S_A > S_B (so B would be evicted).
    // After 6 idle passes (passes 20..25), A's fast term decays 0.75^6 while B's slow term stays strong -> S_A < S_B!
    auto build_inversion_state = [&]() {
        A x({3 * 1024});
        x.configure_aged_lfu(cfg_two(df, ds, alpha, 4));
        put(x, 0, 0, 1024, kAgedUse);   // C: hot sentinel
        put(x, 0, 1, 1024, kAgedUse);   // B: slow structural veteran
        for (int pass = 1; pass <= 19; ++pass) {
            x.begin_pass();
            for (int r = 0; r < 5; ++r) x.touch(handle_of(x, 0, 0), true);   // C stays hot
            if (pass <= 7) x.touch(handle_of(x, 0, 1), true);                // B gets 8 early uses (passes 0..7)
        }
        // At pass 19: admit A (burst: 2 uses)
        put(x, 0, 2, 1024, kAgedUse);
        x.touch(handle_of(x, 0, 2), true);
        inv(x, "T9b inv t19");
        return x;
    };
    {
        A before = build_inversion_state();
        const double sa0 = before.aged_lfu_entry_heat(handle_of(before, 0, 2));
        const double sb0 = before.aged_lfu_entry_heat(handle_of(before, 0, 1));
        require(sa0 > sb0, "T9b before inversion: S_A > S_B");
        auto r0 = put(before, 1, 0, 1024, pol(A::Mode::aged_lfu, true, {1}));
        require(r0 && r0.evicted.size() == 1 && r0.evicted[0].key == A::Key{0, 1}, "T9b before inversion: B evicted first");
        inv(before, "T9b before evict");
    }
    {
        A after = build_inversion_state();
        for (int p = 0; p < 6; ++p) {
            after.begin_pass();
            for (int r = 0; r < 5; ++r) after.touch(handle_of(after, 0, 0), true);
            inv(after, "T9b inv decay step " + std::to_string(p));
        }
        const double sa1 = after.aged_lfu_entry_heat(handle_of(after, 0, 2));
        const double sb1 = after.aged_lfu_entry_heat(handle_of(after, 0, 1));
        require(sa1 < sb1, "T9b after 6 passes: S_A < S_B (heap priority inverted)");
        auto r1 = put(after, 1, 0, 1024, pol(A::Mode::aged_lfu, true, {1}));
        require(r1 && r1.evicted.size() == 1 && r1.evicted[0].key == A::Key{0, 2}, "T9b after inversion: A evicted first");
        inv(after, "T9b after evict");
    }
    std::printf("T9b 2-speed exact arithmetic (600 passes) + pass-boundary heap-order inversion (B->A flip): PASS\n");
}

void t9c_long_decay_stability() {
    // Extreme long-duration stability: fast=0.50 (renorm every ~100 passes) + slow=0.995 (renorm every ~13,780 passes)
    // and recommended 0.75/0.98 over 5,000 passes: verify no underflow/subnormal/NaN/Inf, steady state -> 1.0,
    // idle key clips to 0.0, demoted < clipped < active.
    const std::pair<double, double> pairs[] = {{0.50, 0.995}, {0.75, 0.98}};
    for (auto [df, ds] : pairs) {
        A a({3 * 1024});
        const double alpha = 0.30;
        a.configure_aged_lfu(cfg_two(df, ds, alpha, 4));
        put(a, 0, 0, 1024, kAgedUse);   // X: single use at pass 0
        put(a, 0, 1, 1024, kAgedUse);   // Y: used every pass
        int rf = 0, rs = 0;
        double pf = a.aged_lfu_scale(), ps = a.aged_lfu_scale_slow();
        const int n_passes = (ds > 0.99) ? 16000 : 5000;
        for (int pass = 1; pass <= n_passes; ++pass) {
            a.begin_pass();
            const double sf = a.aged_lfu_scale(), ss = a.aged_lfu_scale_slow();
            require(std::isfinite(sf) && sf >= 1.0 && sf <= 1e30, "T9c fast scale bounds");
            require(std::isfinite(ss) && ss >= 1.0 && ss <= 1e30, "T9c slow scale bounds");
            if (sf < pf) ++rf;
            if (ss < ps) ++rs;
            pf = sf; ps = ss;
            a.touch(handle_of(a, 0, 1), true);
            if (pass % 250 == 0) {
                inv(a, "T9c stability");
                const double hx = a.aged_lfu_key_heat({0, 0}), hy = a.aged_lfu_key_heat({0, 1});
                require(std::isfinite(hx) && std::isfinite(hy) && hx >= 0.0 && hy > hx, "T9c finite & ordered");
                require(hy <= 1.0 + 1e-6, "T9c steady state <= 1.0");
            }
        }
        require(rf >= 15 && rs >= 1, "T9c both fast and slow renormalized");
        require(a.aged_lfu_key_heat({0, 0}) == 0.0, "T9c X clipped cleanly to 0");
        require(std::fabs(a.aged_lfu_key_heat({0, 1}) - 1.0) < 1e-4, "T9c Y converged to EMA steady state 1.0");
        put(a, 0, 2, 1024, pol(A::Mode::aged_lfu, false));
        a.demote(handle_of(a, 0, 2));
        inv(a, "T9c demote");
        auto r = put(a, 1, 0, 1024, pol(A::Mode::aged_lfu, true, {1}));
        require(r && r.evicted.size() == 1 && r.evicted[0].key == A::Key{0, 2}, "T9c demoted 0 before clipped 0");
        r = put(a, 1, 1, 1024, pol(A::Mode::aged_lfu, true, {1}));
        require(r && r.evicted.size() == 1 && r.evicted[0].key == A::Key{0, 0}, "T9c clipped 0 before hot");
        inv(a, "T9c end");
    }
    std::printf("T9c extreme decay stability (0.50/0.995 x 16,000 passes + 0.75/0.98 x 5,000 passes; "
                "fast+slow renorms, no NaN/Inf/underflow, steady->1.0): PASS\n");
}

void t9d_demote_reset_s3_rollback() {
    // 1. S9 demote stays 0.0 across begin_pass() while preserving fast & slow history; re-hit restores history + 1
    A a({4 * 1024});
    a.configure_aged_lfu(cfg_two(0.75, 0.98, 0.30, 4));
    put(a, 0, 0, 1024, kAgedUse);
    a.touch(handle_of(a, 0, 0), true);
    a.touch(handle_of(a, 0, 0), true);
    a.demote(handle_of(a, 0, 0));
    require(a.aged_lfu_entry_heat(handle_of(a, 0, 0)) == 0.0, "T9d demote entry heat 0");
    require(a.aged_lfu_key_heat({0, 0}) > 0.0, "T9d demote keeps key history");
    for (int p = 0; p < 5; ++p) {
        a.begin_pass();
        inv(a, "T9d demote begin_pass");
        require(a.aged_lfu_entry_heat(handle_of(a, 0, 0)) == 0.0, "T9d demote stays 0 across begin_pass");
        require(a.aged_lfu_key_heat({0, 0}) > 0.0, "T9d key history decays smoothly");
    }
    a.touch(handle_of(a, 0, 0), false);
    require(a.aged_lfu_entry_heat(handle_of(a, 0, 0)) == 0.0, "T9d uncounted touch keeps demoted 0");
    const double before_rehit = a.aged_lfu_key_heat({0, 0});
    a.touch(handle_of(a, 0, 0), true);
    const double add_one = 0.30 * (1.0 - 0.75) + 0.70 * (1.0 - 0.98);
    require(near(a.aged_lfu_entry_heat(handle_of(a, 0, 0)), before_rehit + add_one), "T9d re-hit restores history + 1");
    inv(a, "T9d re-hit");

    // 2. reset_heat() zeroes BOTH fast and slow tables + scales, preserves entries, reverts to LRU tie-break
    A g({6 * 512}), l({6 * 512});
    g.configure_aged_lfu(cfg_two(0.75, 0.98, 0.30, 4));
    for (int e = 0; e < 6; ++e) { put(g, 0, e, 512, kAgedUse); put(l, 0, e, 512, pol(A::Mode::lru, false)); }
    for (int p = 0; p < 8; ++p) {
        g.begin_pass();
        for (int e : {0, 0, 2, 0}) { g.touch(handle_of(g, 0, e), true); l.touch(handle_of(l, 0, e)); }
    }
    for (int e : {5, 4}) { g.touch(handle_of(g, 0, e), true); l.touch(handle_of(l, 0, e)); }
    const std::string fp_before = fingerprint(g);
    g.reset_heat();
    inv(g, "T9d after reset_heat");
    require(fingerprint(g) == fp_before, "T9d reset_heat keeps entries");
    require(g.aged_lfu_scale() == 1.0 && g.aged_lfu_scale_slow() == 1.0, "T9d reset_heat resets both scales");
    for (int e = 0; e < 6; ++e) {
        require(g.aged_lfu_key_heat({0, e}) == 0.0 && g.aged_lfu_key_heat_fast({0, e}) == 0.0 &&
                g.aged_lfu_key_heat_slow({0, e}) == 0.0, "T9d reset_heat zeroes fast+slow");
    }
    for (int k = 0; k < 6; ++k) {
        auto rg = put(g, 1, k, 512, pol(A::Mode::aged_lfu, false));
        auto rl = put(l, 1, k, 512, pol(A::Mode::lru, false));
        require(rg && rl && rg.evicted.size() == 1 && rg.evicted[0].key == rl.evicted[0].key, "T9d reset -> LRU order");
    }

    // 3. S3-opt + reserve_all rollback in 2-speed mode
    const uint64_t small = 33 * 256, big = 43 * 256;
    A s3({10 * small});
    s3.configure_aged_lfu(cfg_two(0.75, 0.98, 0.30, 4));
    for (int e = 0; e < 10; ++e) put(s3, 0, e, small, kAgedUse);
    const int heat[10] = {9, 1, 4, 9, 9, 2, 9, 9, 3, 9};
    for (int e = 0; e < 10; ++e) for (int k = 1; k < heat[e]; ++k) s3.touch(handle_of(s3, 0, e), true);
    s3.begin_pass();
    auto rs3 = put(s3, 1, 0, big, pol(A::Mode::aged_lfu, true, {1}));
    std::set<int> ev;
    for (auto& v : rs3.evicted) ev.insert(v.key.expert);
    require(ev == std::set<int>{1, 2} && s3.aged_lfu_restored_victims() == 2 && s3.peek({0, 5}) && s3.peek({0, 8}),
            "T9d 2-speed S3-opt restores non-overlapping victims");
    inv(s3, "T9d S3");
    // reserve_all failure rollback leaves fingerprint + both scales intact
    const std::string f0 = fingerprint(s3), h0 = heap_fp_two(s3);
    auto rfail = s3.reserve_all({{{2, 0}, small}, {{2, 1}, 11 * small}}, kAgedUse);
    require(!rfail && fingerprint(s3) == f0 && heap_fp_two(s3) == h0, "T9d reserve_all rollback");
    inv(s3, "T9d rollback");
    std::printf("T9d 2-speed S9 demote across begin_pass + reset_heat + S3-opt + reserve_all rollback: PASS\n");
}

void t9e_floor_stress() {
    // 15,000-step random stress combining 2-speed heat (0.75/0.98/0.30), set_segment_floor (B7-1),
    // set_segment_usable, deferred skips, reset_heat, demote, reserve_all; check_invariants() every step!
    A a({48 * 256, 32 * 256, 24 * 256});
    a.configure_aged_lfu(cfg_two(0.75, 0.98, 0.30, 8));
    std::mt19937_64 rng(7026005ull);
    std::map<std::pair<uint32_t, uint64_t>, uint32_t> holds;
    std::vector<A::Handle> hs;
    uint64_t ok = 0, failed = 0, floor_ops = 0;
    constexpr size_t kSteps = 15000;
    for (size_t step = 0; step < kSteps; ++step) {
        const unsigned op = static_cast<unsigned>(rng() % 16);
        const A::Key key{int32_t(rng() % 8), int32_t(rng() % 20)};
        if (op < 5) {
            A::Policy p = pol(rng() % 5 ? A::Mode::aged_lfu : (rng() % 2 ? A::Mode::lru : A::Mode::prompt_sweep), rng() % 2);
            if (p.mode == A::Mode::prompt_sweep) p.current_layer = int32_t(rng() % 8);
            if (rng() % 2) p.protect_layers.push_back(int32_t(rng() % 8));
            const std::string f0 = fingerprint(a), h0 = heap_fp_two(a);
            std::vector<A::Request> rr{{key, 1 + rng() % (8 * 256)}};
            if (op == 4) rr.push_back({{key.layer, key.expert + 20}, 1 + rng() % (5 * 256)});
            auto r = op == 4 ? a.reserve_all(rr, p) : a.reserve(rr[0], p);
            if (r) {
                ++ok;
                for (auto& v : r.evicted) {
                    require(!holds.count({v.handle.index, v.handle.generation}), "T9e held victim");
                    require(v.state == A::State::READY, "T9e RESERVED victim");
                    require(std::find(p.protect_layers.begin(), p.protect_layers.end(), v.key.layer) == p.protect_layers.end(),
                            "T9e protected victim");
                }
                for (auto& v : r.reservations) { ++holds[{v.allocation.handle.index, v.allocation.handle.generation}]; hs.push_back(v.allocation.handle); }
            } else {
                ++failed;
                require(fingerprint(a) == f0 && heap_fp_two(a) == h0, "T9e reserve rollback");
            }
        } else if (op == 5) {
            if (auto x = a.lookup(key)) { ++holds[{x->handle.index, x->handle.generation}]; hs.push_back(x->handle); }
        } else if (op == 6) {
            a.begin_pass();
        } else if (op == 7 && rng() % 10 == 0) {
            a.invalidate_all();
        } else if (op == 8 && rng() % 3 == 0) {
            const uint32_t seg = static_cast<uint32_t>(rng() % a.segment_count());
            const std::string f0 = fingerprint(a), h0 = heap_fp_two(a);
            if (rng() % 2) {
                const uint64_t v = (rng() % (a.segment_bytes(seg) / 256 + 1)) * 256;
                auto r = a.set_segment_usable(seg, v);
                if (!r) require(fingerprint(a) == f0 && heap_fp_two(a) == h0, "T9e usable rollback");
            } else {
                const uint64_t v = (rng() % (a.segment_usable(seg) / 256 + 1)) * 256;
                auto r = a.set_segment_floor(seg, v);
                if (r) ++floor_ops;
                else require(fingerprint(a) == f0 && heap_fp_two(a) == h0, "T9e floor rollback");
            }
        } else if (op == 9 && rng() % 64 == 0) {
            a.reset_heat();
        } else if (op == 10) {
            if (rng() % 2) a.begin_deferred_skips(); else a.end_deferred_skips();
        } else if (!hs.empty()) {
            const size_t k = size_t(rng() % hs.size());
            const auto h = hs[k];
            if (op == 11) a.release(h);
            else if (op == 12) a.commit_ready(h);
            else if (op == 13) { a.touch(h, rng() % 2); if (rng() % 3 == 0) a.demote(h); }
            else {
                require(a.drop(h), "T9e drop");
                auto it = holds.find({h.index, h.generation});
                if (--it->second == 0) holds.erase(it);
                hs[k] = hs.back(); hs.pop_back();
            }
        }
        inv(a, "T9e step " + std::to_string(step));
    }
    std::printf("T9e 2-speed + set_segment_floor random stress (%zu steps, invariants every step): "
                "ok=%llu failed=%llu floor_ops=%llu evictions=%llu restored=%llu: PASS\n",
                kSteps, (unsigned long long) ok, (unsigned long long) failed, (unsigned long long) floor_ops,
                (unsigned long long) a.aged_lfu_evictions(), (unsigned long long) a.aged_lfu_restored_victims());
}

void t9f_env_and_config_validation() {
    using strata::glm::TwoSpeedConfig;
    using strata::glm::parse_two_speed_env;
    TwoSpeedConfig c;
    std::string err;
    // Valid OFF values
    for (const char* v : {static_cast<const char*>(nullptr), "", "0"}) {
        require(parse_two_speed_env(v, c, err) && !c.enabled, "T9f valid OFF");
    }
    // Valid ON "=1" default
    require(parse_two_speed_env("1", c, err) && c.enabled && near(c.decay_fast, 0.75) &&
            near(c.decay_slow, 0.98) && near(c.alpha, 0.30), "T9f valid =1 default");
    // Valid explicit triples
    require(parse_two_speed_env("0.85,0.99,0.30", c, err) && c.enabled &&
            near(c.decay_fast, 0.85) && near(c.decay_slow, 0.99) && near(c.alpha, 0.30), "T9f valid 0.85,0.99,0.30");
    require(parse_two_speed_env("0.95,0.95,0.50", c, err) && c.enabled &&
            near(c.decay_fast, 0.95) && near(c.decay_slow, 0.95) && near(c.alpha, 0.50), "T9f valid degenerate 0.95,0.95,0.50");
    require(parse_two_speed_env("0.01,0.999,0.001", c, err) && c.enabled, "T9f valid boundary");

    // Invalid values: syntax, out-of-range <=0 / >=1, d_f > d_s, NaN/Inf, spaces, hex floats
    const char* bad[] = {
        "2", "-1", "true", "on", "yes", " 1", "1 ", "0 ",
        "0.75", "0.75,0.98", "0.75,0.98,0.30,0.5", "0.75,,0.30", ",0.98,0.30", "0.75,0.98,",
        "0,0.98,0.30", "-0.1,0.98,0.30", "1,0.98,0.30", "1.0,0.98,0.30",
        "0.75,0,0.30", "0.75,1,0.30", "0.75,1.0,0.30", "0.75,1.01,0.30",
        "0.75,0.98,0", "0.75,0.98,0.0", "0.75,0.98,1", "0.75,0.98,1.0", "0.75,0.98,-0.2", "0.75,0.98,1.5",
        "0.98,0.75,0.30",                                   // d_fast > d_slow
        "nan,0.98,0.30", "0.75,NaN,0.30", "0.75,0.98,inf", "-inf,0.98,0.30",
        "0.75, 0.98, 0.30", "0x0.cp0,0.98,0.30", "abc,0.98,0.30",
        "1e-9,0.98,0.30", "0.75,0.9999999999,0.30",
    };
    for (const char* v : bad) {
        err.clear();
        require(!parse_two_speed_env(v, c, err) && !err.empty(), std::string("T9f must reject: ") + v);
    }

    // configure_aged_lfu throws std::invalid_argument on bad two_speed config and leaves prior state untouched
    A a({4 * 1024});
    a.configure_aged_lfu(cfg_two(0.75, 0.98, 0.30, 4));
    put(a, 0, 0, 1024, kAgedUse);
    const std::string f0 = fingerprint(a), h0 = heap_fp_two(a);
    const std::vector<A::AgedLfuConfig> bad_cfgs = {
        cfg_two(0.0, 0.98, 0.30, 4),
        cfg_two(0.75, 1.0, 0.30, 4),
        cfg_two(0.98, 0.75, 0.30, 4),
        cfg_two(0.75, 0.98, 0.0, 4),
        cfg_two(0.75, 0.98, 1.0, 4),
        cfg_two(std::numeric_limits<double>::quiet_NaN(), 0.98, 0.30, 4),
        cfg_two(0.75, std::numeric_limits<double>::infinity(), 0.30, 4),
    };
    for (const auto& bc : bad_cfgs) {
        bool threw = false;
        try { a.configure_aged_lfu(bc); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "T9f configure_aged_lfu must throw on bad two_speed config");
        require(fingerprint(a) == f0 && heap_fp_two(a) == h0, "T9f failed configure keeps prior state");
        inv(a, "T9f after failed configure");
    }
    std::printf("T9f env parser (%zu invalid cases rejected) + configure_aged_lfu throw safety: PASS\n",
                sizeof(bad) / sizeof(bad[0]));
}

void t9g_perf(bool gate) {
    const uint64_t small = 35 * 256;
    const int N = 2000;
    A a({uint64_t(N) * small});
    a.configure_aged_lfu(cfg_two(0.75, 0.98, 0.30, 48));
    std::mt19937_64 rng(7026007ull);
    std::vector<A::Key> live;
    for (int k = 0; k < N; ++k) {
        const A::Key key{k % 42, k / 42};
        put(a, key.layer, key.expert, small, kAgedUse);
        live.push_back(key);
    }
    int next = N;
    Clock::duration tb{}, th{}, tm{};
    const A::Policy mp = pol(A::Mode::aged_lfu, true, {41});
    constexpr int kPasses = 2000;
    for (int pass = 0; pass < kPasses; ++pass) {
        const auto t0 = Clock::now();
        a.begin_pass();
        tb += Clock::now() - t0;
        A::Handle hh[5];
        for (auto& h : hh) h = a.peek(live[size_t(rng() % live.size())])->handle;
        const auto t1 = Clock::now();
        for (auto& h : hh) a.touch(h, true);
        th += Clock::now() - t1;
        A::Key key{next % 41, (next / 41) % 288};
        while (a.peek(key)) { ++next; key = A::Key{next % 41, (next / 41) % 288}; }
        ++next;
        const auto t2 = Clock::now();
        auto r = a.reserve({key, small}, mp);
        a.commit_ready(r.reservations[0].allocation.handle);
        a.drop(r.reservations[0].allocation.handle);
        tm += Clock::now() - t2;
        for (auto& v : r.evicted) for (auto& l : live) if (l == v.key) { l = key; break; }
    }
    inv(a, "T9g");
    const double bp_us = ns(tb) / double(kPasses) / 1000.0;
    const double hit_ns = ns(th) / double(kPasses * 5);
    const double miss_ns = ns(tm) / double(kPasses);
    std::printf("T9g 2-speed perf (N=2000, %d passes): begin_pass %.2f us, hit %.1f ns, miss %.1f ns: PASS\n",
                kPasses, bp_us, hit_ns, miss_ns);
    if (gate) require(bp_us < 100.0, "T9g begin_pass < 100 us");
}
} // namespace

int main(int argc, char** argv) {
    bool gate = true;
    size_t stress_steps = 40000;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-bench-gate") gate = false;
        else if (a == "--stress-steps" && i + 1 < argc) stress_steps = size_t(std::stoull(argv[++i]));
        else { std::fprintf(stderr, "usage: strata-glm-aged-lfu-alloc-test [--no-bench-gate] [--stress-steps N]\n"); return 2; }
    }
    try {
        const auto t0 = Clock::now();
        t1();
        t2_decay(); t2_order(); t2_m3_protect(); t2_rollback(); t2_s3();
        t3(); t4(); t5(); t6(); t8_reset_heat();
        aged_stress(226010, stress_steps);
        t7(gate);
        t9a_degenerate_equivalence();
        t9b_arithmetic_and_inversion();
        t9c_long_decay_stability();
        t9d_demote_reset_s3_rollback();
        t9e_floor_stress();
        t9f_env_and_config_validation();
        t9g_perf(gate);
        std::printf("PASS: %d checks, %.1f s (CPU only; no CUDA, no model)\n", g_checks, ns(Clock::now() - t0) / 1e9);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
