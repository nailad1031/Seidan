// GLMNEXT-26 W226 C1-a (opt-in --mtp-async-h2d): the host side of the async NextN MoE, CPU only (no CUDA, no model).
//   P1  M5: the one condition (want && FT == 1 && mtp_cached && mtp_async_h2d), full truth table
//   P2  mtp_async::plan over every hit mask x id patterns (distinct / duplicates): an exact partition of the 8 routes,
//       ascending lists, n_hits == 0 / n_miss == 0 boundaries, duplicate misses share one copy (the first miss of
//       their expert), copies numbered in first-miss order, every miss launch waits for a copy of its own expert
//       recorded before it
//   P3  the byte cache under the old route order (mtp_moe_cached: touch / reserve per route) and the plan's order
//       (hits first, then misses) on equal allocators (lru and aged_lfu): every route's address, the victims and the
//       allocation fingerprint are equal (the hits are NextN entries, protected on every NextN miss: touching them
//       first cannot change a trunk victim).  The LRU order among NextN entries may differ (N4): placement only.
//   P4  W234 C1-b: mtp_async::split_applies over every combination of its 11 flags x T 0..4 against an independent
//       expression (FT == 1 rule of mtp_forward), and the graph indices of every accepted case are in range
//   P5  W234 environment parsers: parse_01 (STRATA_GLM_MTP_DRAFT_GRAPH and the S2 diagnostics) and parse_pick_us
//       (STRATA_GLM_MTP_PICK_US, W233 M4: 0..50000 digits only) accept / reject tables

#include "strata/glm/expert_alloc.hpp"
#include "mtp_async_plan.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using A = strata::glm::ExpertAllocator;
namespace ma = strata::glm::mtp_async;

namespace {
long g_checks = 0;
void require(bool ok, const std::string& why) {
    ++g_checks;
    if (!ok) throw std::runtime_error(why);
}

void p1() {
    int n_true = 0;
    for (int want = 0; want < 2; ++want)
        for (int ft = 0; ft <= 4; ++ft)
            for (int cached = 0; cached < 2; ++cached)
                for (int on = 0; on < 2; ++on) {
                    const bool v = ma::applies(want, ft, cached, on);
                    require(v == (want && ft == 1 && cached && on), "P1 truth table");
                    n_true += v;
                }
    require(n_true == 1, "P1 exactly one true case");
    static_assert(ma::applies(true, 1, true, true) && !ma::applies(false, 1, true, true) &&
                  !ma::applies(true, 2, true, true) && !ma::applies(true, 1, false, true) && !ma::applies(true, 1, true, false),
                  "M5");
    std::printf("P1 M5 condition truth table (2 x 5 x 2 x 2 = 40 cases, 1 true): PASS\n");
}

void check_plan(const int32_t ids[8], const bool hit[8], const ma::Plan& p) {
    std::vector<int> seen(8, 0);
    int popcount = 0;
    for (int i = 0; i < 8; ++i) popcount += hit[i];
    require(p.n_hits == popcount && p.n_miss == 8 - popcount, "P2 sizes");
    for (int k = 0; k < p.n_hits; ++k) {
        const int r = p.hit_r[k];
        require(r >= 0 && r < 8 && hit[r] && !seen[r]++, "P2 hit route");
        if (k) require(p.hit_r[k - 1] < r, "P2 hits ascending");
    }
    std::map<int32_t, int> first_copy;
    int copies = 0;
    for (int m = 0; m < p.n_miss; ++m) {
        const int r = p.miss_r[m];
        require(r >= 0 && r < 8 && !hit[r] && !seen[r]++, "P2 miss route");
        if (m) require(p.miss_r[m - 1] < r, "P2 misses ascending");
        const auto it = first_copy.find(ids[r]);
        if (it == first_copy.end()) {
            require(p.miss_dup[m] == -1, "P2 first miss of an expert copies");
            require(p.miss_copy[m] == copies, "P2 copies numbered in first-miss order");
            first_copy.emplace(ids[r], copies++);
        } else {
            require(p.miss_dup[m] >= 0 && p.miss_dup[m] < m && ids[p.miss_r[p.miss_dup[m]]] == ids[r] &&
                    p.miss_dup[p.miss_dup[m]] == -1, "P2 a duplicate miss shares the first miss's copy");
            require(p.miss_copy[m] == it->second, "P2 duplicate waits for the same copy");
        }
        // the launch of miss m (after every copy is issued) waits for a copy of its own expert, issued before it
        require(p.miss_copy[m] >= 0 && p.miss_copy[m] < copies, "P2 copy index range");
    }
    require(p.n_copies == copies, "P2 n_copies");
    for (int i = 0; i < 8; ++i) require(seen[i] == 1, "P2 every route exactly once");
}

void p2() {
    std::mt19937_64 rng(226101);
    long plans = 0;
    int zero_hits = 0, zero_miss = 0;
    for (int mask = 0; mask < 256; ++mask) {
        for (int pattern = 0; pattern < 64; ++pattern) {
            int32_t ids[8];
            bool hit[8];
            for (int i = 0; i < 8; ++i) {
                ids[i] = pattern == 0 ? i * 31 : int32_t(rng() % (pattern < 32 ? 288 : 1 + pattern % 4));   // dups often
                hit[i] = (mask >> i) & 1;
            }
            // a hit's expert is cached, so the same expert is a hit everywhere in the row (slot_of is per expert);
            // except after insurance 1 turned the first occurrence into a miss: then every later one misses too
            for (int i = 0; i < 8; ++i)
                for (int j = 0; j < i; ++j)
                    if (ids[j] == ids[i]) hit[i] = hit[j];
            const ma::Plan p = ma::plan(ids, hit);
            check_plan(ids, hit, p);
            zero_hits += p.n_hits == 0;
            zero_miss += p.n_miss == 0;
            ++plans;
        }
    }
    require(zero_hits > 0 && zero_miss > 0, "P2 both boundaries met");
    std::printf("P2 plan: %ld plans (256 masks x 64 id patterns), n_hits==0 in %d, n_miss==0 in %d: PASS\n", plans,
                zero_hits, zero_miss);
}

std::string fingerprint(const A& a) {
    std::ostringstream out;
    for (auto p : a.allocations()) out << '|' << p.handle.index << ':' << p.handle.generation << ':' << p.key.layer
        << ':' << p.key.expert << ':' << p.range.segment << ':' << p.range.offset << ':' << int(p.state) << ':' << p.holds;
    return out.str();
}

// the engine's byte cache in miniature: slot_of[layer][expert] -> entry index, byte_admit
struct Cache {
    A ea;
    std::vector<std::vector<int32_t>> slot_of;
    explicit Cache(std::vector<uint64_t> seg) : ea(seg), slot_of(47, std::vector<int32_t>(288, -1)) {}
    void admit(const A::Result& r) {
        for (const auto& a : r.evicted) {
            int32_t& so = slot_of[size_t(a.key.layer)][size_t(a.key.expert)];
            if (so == int32_t(a.handle.index)) so = -1;
        }
        for (const auto& v : r.reservations) {
            if (v.created) {
                ea.commit_ready(v.allocation.handle);
                slot_of[size_t(v.allocation.key.layer)][size_t(v.allocation.key.expert)] = int32_t(v.allocation.handle.index);
            }
            ea.drop(v.allocation.handle);
        }
    }
    uint64_t addr(int32_t sl) const {
        const auto& a = ea.entry(uint32_t(sl));
        return (uint64_t(a.range.segment) << 40) | a.range.offset;
    }
};
constexpr int kKey = 46;                                  // the NextN key row (= trunk layer count) in this model

// old mtp_moe_cached: per route, a hit is touched, a miss reserved (protect the NextN row)
void old_order(Cache& c, const int32_t ids[8], A::Mode mode, uint64_t out[8], std::vector<A::Key>& ev) {
    A::Policy keep;
    keep.mode = mode; keep.protect_layers.push_back(kKey); keep.count_use = true;
    for (int i = 0; i < 8; ++i) {
        int32_t sl = c.slot_of[kKey][size_t(ids[i])];
        if (sl >= 0) c.ea.touch(c.ea.entry(uint32_t(sl)).handle, true);
        else {
            auto r = c.ea.reserve({{kKey, ids[i]}, 36 * 256}, keep);
            require(bool(r), "P3 old reserve");
            for (auto& v : r.evicted) ev.push_back(v.key);
            c.admit(r);
            sl = int32_t(r.reservations[0].allocation.handle.index);
        }
        out[i] = c.addr(sl);
    }
}
// the async path's host order (engine.cu mtp_moe_cached_async steps B / C)
void plan_order(Cache& c, const int32_t ids[8], A::Mode mode, uint64_t out[8], std::vector<A::Key>& ev) {
    bool hit[8];
    int32_t rs[8];
    for (int i = 0; i < 8; ++i) { rs[i] = c.slot_of[kKey][size_t(ids[i])]; hit[i] = rs[i] >= 0; }
    const ma::Plan p = ma::plan(ids, hit);
    for (int k = 0; k < p.n_hits; ++k) {
        c.ea.touch(c.ea.entry(uint32_t(rs[p.hit_r[k]])).handle, true);
        out[p.hit_r[k]] = c.addr(rs[p.hit_r[k]]);
    }
    A::Policy keep;
    keep.mode = mode; keep.protect_layers.push_back(kKey); keep.count_use = true;
    for (int m = 0; m < p.n_miss; ++m) {
        const int r = p.miss_r[m];
        if (p.miss_dup[m] >= 0) {
            c.ea.touch(c.ea.entry(uint32_t(c.slot_of[kKey][size_t(ids[r])])).handle, true);
            out[r] = out[p.miss_r[p.miss_dup[m]]];
            continue;
        }
        auto rr = c.ea.reserve({{kKey, ids[r]}, 36 * 256}, keep);
        require(bool(rr), "P3 plan reserve");
        for (auto& v : rr.evicted) ev.push_back(v.key);
        c.admit(rr);
        out[r] = c.addr(int32_t(rr.reservations[0].allocation.handle.index));
    }
}

void p3() {
    long rows = 0, misses = 0;
    for (const bool aged : {false, true}) {
        std::mt19937_64 rng(aged ? 226103 : 226102);
        Cache c1({uint64_t(600) * 35 * 256 + 37 * 256, uint64_t(200) * 35 * 256}), c2({uint64_t(600) * 35 * 256 + 37 * 256, uint64_t(200) * 35 * 256});
        if (aged) {
            A::AgedLfuConfig cf; cf.enabled = true; cf.decay = 0.9; cf.max_layers = kKey + 1; cf.max_experts = 288;
            c1.ea.configure_aged_lfu(cf); c2.ea.configure_aged_lfu(cf);
        }
        const A::Mode mode = aged ? A::Mode::aged_lfu : A::Mode::lru;
        // fill both with the same trunk entries, then the same decode traffic between NextN rows
        auto trunk = [&](Cache& c, int l, int e) {
            if (c.slot_of[size_t(l)][size_t(e)] >= 0) { c.ea.touch(c.ea.entry(uint32_t(c.slot_of[size_t(l)][size_t(e)])).handle, true); return; }
            // the trunk traffic keeps the NextN row (as a NextN miss does): the two caches then differ only in the NextN
            // entries' LRU / clock order, which no victim choice here reads; each row compares one call from equal states
            A::Policy p; p.mode = mode; p.protect_layers.push_back(l); p.protect_layers.push_back(kKey); p.count_use = true;
            auto r = c.ea.reserve({{l, e}, 35 * 256}, p);
            require(bool(r), "P3 trunk reserve");
            c.admit(r);
        };
        for (int row = 0; row < 3000; ++row) {
            if (aged && row % 2 == 0) { c1.ea.begin_pass(); c2.ea.begin_pass(); }
            for (int j = 0; j < 8; ++j) {
                const int l = int(rng() % 46), e = int(rng() % 96);
                trunk(c1, l, e); trunk(c2, l, e);
            }
            // the same NextN entries leave both caches (as trunk misses evicting them would), so NextN misses recur
            for (int j = 0; j < 3; ++j) {
                const int e = int(rng() % 64);
                const int32_t s1 = c1.slot_of[kKey][size_t(e)], s2 = c2.slot_of[kKey][size_t(e)];
                require((s1 >= 0) == (s2 >= 0), "P3 same NextN residency");
                if (s1 >= 0) {
                    c1.ea.release(c1.ea.entry(uint32_t(s1)).handle); c1.slot_of[kKey][size_t(e)] = -1;
                    c2.ea.release(c2.ea.entry(uint32_t(s2)).handle); c2.slot_of[kKey][size_t(e)] = -1;
                }
            }
            int32_t ids[8];
            for (int i = 0; i < 8; ++i) {                 // a router's top 8: distinct experts
                for (;;) {
                    ids[i] = int32_t(rng() % 64);
                    if (std::find(ids, ids + i, ids[i]) == ids + i) break;
                }
            }
            uint64_t a1[8], a2[8];
            std::vector<A::Key> e1, e2;
            old_order(c1, ids, mode, a1, e1);
            plan_order(c2, ids, mode, a2, e2);
            for (int i = 0; i < 8; ++i) require(a1[i] == a2[i], "P3 route address equal");
            auto key_lt = [](const A::Key& x, const A::Key& y) { return x.layer != y.layer ? x.layer < y.layer : x.expert < y.expert; };
            std::sort(e1.begin(), e1.end(), key_lt); std::sort(e2.begin(), e2.end(), key_lt);
            require(e1 == e2, "P3 same victims");
            for (auto& k : e1) require(k.layer != kKey, "P3 a NextN entry is never a NextN miss's victim");
            require(fingerprint(c1.ea) == fingerprint(c2.ea), "P3 allocation fingerprint equal");
            misses += long(e1.size());
            ++rows;
            if (row % 211 == 0) {
                std::string err;
                require(c1.ea.check_invariants(err) && c2.ea.check_invariants(err), "P3 invariants: " + err);
            }
        }
        // the NextN rows' LRU order may differ: a trunk miss that evicts a NextN entry may then pick another one (N4)
    }
    require(misses > 1000, "P3 the NextN misses evicted trunk entries");
    std::printf("P3 old route order vs plan order on equal caches (lru and aged_lfu, %ld rows, %ld victims): every "
                "route address, victim set and allocation fingerprint equal: PASS\n", rows, misses);
}
} // namespace

void p4() {
    long cases = 0, accepted = 0;
    for (int bits = 0; bits < (1 << 11); ++bits)
        for (int T = 0; T <= 4; ++T) {
            auto b = [&](int i) { return ((bits >> i) & 1) != 0; };
            const bool on = b(0), want = b(1), all_ffn = b(2), vision_last = b(3), cached = b(4), async_on = b(5),
                       draft_cpu = b(6), pick = b(7), h_ok = b(8), images = b(9), dump = b(10);
            const bool v = ma::split_applies(on, want, T, all_ffn, vision_last, cached, async_on, draft_cpu, pick, h_ok,
                                             images, dump);
            // mtp_forward: FT = 1 when want and (the last row only, or the vision_last rule), or T == 1
            const bool one_row = want && (T == 1 || !all_ffn || vision_last);
            const bool expect = on && want && one_row && cached && async_on && !draft_cpu && pick && T >= 1 && T <= 3 &&
                                h_ok && !images && !dump;
            require(v == expect, "P4 split_applies bits=" + std::to_string(bits) + " T=" + std::to_string(T));
            if (v) {
                ++accepted;
                require(ma::split_t_index(T) >= 0 && ma::split_t_index(T) < 3, "P4 T index");
            }
            ++cases;
        }
    require(ma::split_prefix_row(false) == 0 && ma::split_prefix_row(true) == 1, "P4 prefix row");
    static_assert(ma::split_applies(true, true, 1, false, false, true, true, false, true, true, false, false), "P4 T=1");
    static_assert(ma::split_applies(true, true, 3, false, false, true, true, false, true, true, false, false), "P4 T=3");
    static_assert(!ma::split_applies(true, true, 3, true, false, true, true, false, true, true, false, false),
                  "P4 all_ffn T=3 -> FT 3: the old path");
    static_assert(ma::split_applies(true, true, 2, true, true, true, true, false, true, true, false, false),
                  "P4 vision_last T=2 -> FT 1");
    static_assert(!ma::split_applies(true, true, 4, false, false, true, true, false, true, true, false, false), "P4 T=4");
    static_assert(!ma::split_applies(false, true, 1, false, false, true, true, false, true, true, false, false), "P4 OFF");
    std::printf("P4 split_applies: %ld cases (2^11 flags x T 0..4), %ld accepted, indices in range: PASS\n", cases,
                accepted);
}

void p5() {
    struct C01 { const char* v; int want; };
    const C01 c01[] = {{"0", 0}, {"1", 1}, {"", -1}, {"2", -1}, {"01", -1}, {"10", -1}, {"1 ", -1}, {" 1", -1},
                       {"-1", -1}, {"on", -1}, {"yes", -1}, {"true", -1}, {"abc", -1}, {nullptr, -1}};
    for (const auto& c : c01)
        require(ma::parse_01(c.v) == c.want, std::string("P5 parse_01 ") + (c.v ? c.v : "(null)"));
    struct Cus { const char* v; int want; };
    const Cus cus[] = {{"0", 0}, {"1", 1}, {"200", 200}, {"5000", 5000}, {"49999", 49999}, {"50000", 50000},
                       {"007", 7}, {"50001", -1}, {"99999999999999999999", -1}, {"-1", -1}, {"+5", -1}, {"5e3", -1},
                       {"5000us", -1}, {" 5", -1}, {"5 ", -1}, {"", -1}, {"abc", -1}, {"0x10", -1}, {nullptr, -1}};
    for (const auto& c : cus)
        require(ma::parse_pick_us(c.v) == c.want, std::string("P5 parse_pick_us ") + (c.v ? c.v : "(null)"));
    std::printf("P5 env parsers: parse_01 %zu cases, parse_pick_us %zu cases: PASS\n", sizeof c01 / sizeof c01[0],
                sizeof cus / sizeof cus[0]);
}

int main() {
    try {
        p1(); p2(); p3(); p4(); p5();
        std::printf("PASS: %ld checks (CPU only; no CUDA, no model)\n", g_checks);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
