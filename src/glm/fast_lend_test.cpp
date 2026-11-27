// Host only: no CUDA headers, libraries, contexts, model weights, arena or DLL.
//
// GLMNEXT-26 gamma0 (W144-GAMMA0C1): engine.cu's fast prefill lends the tail of the byte cache's segment 0 to the DLL and
// takes it back with fast_lend_sequence / fast_return_sequence (include/strata/glm/fast_lend_plan.hpp).  This test runs
// the same functions over the real ExpertAllocator (expert_alloc.cpp) with the engine's bookkeeping replayed on the host
// (engine.cu byte_admit, byte_warm's rule, slot_of) and checks
//   (1) keep: segment 0 keeps [0, keep), the span [keep, usable0) holds align(need, 256) bytes (< 256 B more), 256 B aligned;
//   (2) every refusal (no byte cache, the W8 ring lent, inside a prompt, need > usable at open, usable changed since open,
//       free VRAM below the physical reserve) runs no op and leaves the allocator and slot_of as they were;
//   (3) the order: el_update(n, 0) first, then the drain, pf_clear and the cut; a cut refused by a held entry changes nothing;
//   (4) the cut evicts exactly the entries reaching past keep (slot_of follows); reservations while lent stay below keep;
//   (5) the return: with the drain proof segment 0 is usable0 again, warm_next = 0 and the warm refills the lent range in
//       the profile order without evicting; without the proof nothing is given back (quarantine only);
//   (6) the drain proof, request.h's pass contract (check_request copied verbatim vs fast_check_passes on a grid),
//       fast_check_plan, fast_prefill_mode (OFF / ON / refuse) and the estimate.
#include "strata/glm/expert_alloc.hpp"
#include "strata/glm/fast_lend_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace strata::glm;
using Alloc = ExpertAllocator;

namespace {

long g_checks = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) throw std::runtime_error(what);
}

constexpr int kExperts = 288, kRows = 46;
constexpr uint64_t GiB = 1ull << 30;
const uint64_t kPoolBlob = 11665408;   // 11.125 MiB: the production pool_blob (largest trunk expert, 256-aligned)
const uint64_t kTrunk = 8978432;       // 8.56 MiB: 39 of the 42 MoE layers
uint64_t blob_of(int il) { return il < 6 ? kPoolBlob : kTrunk; }

/// engine.cu's host bookkeeping around the allocator.
struct Host {
    Alloc ea;
    std::vector<std::vector<int32_t>> slot_of = std::vector<std::vector<int32_t>>(kRows, std::vector<int32_t>(kExperts, -1));
    std::vector<std::pair<int, int>> warm_rank;   // the profile order (engine.cu warm_rank)
    size_t warm_next = 0;
    std::vector<std::string> calls;               // the ops in the order the sequences ran them
    bool el_ok = true, drain_ok = true;
    void admit(const Alloc::Result& r) {           // engine.cu byte_admit
        for (const auto& a : r.evicted) {
            int32_t& so = slot_of[size_t(a.key.layer)][size_t(a.key.expert)];
            if (so == int32_t(a.handle.index)) so = -1;
        }
        for (const auto& v : r.reservations) {
            const auto h = v.allocation.handle;
            if (v.created) {
                check(ea.commit_ready(h), "commit");
                slot_of[size_t(v.allocation.key.layer)][size_t(v.allocation.key.expert)] = int32_t(h.index);
            }
            check(ea.drop(h), "drop");
        }
    }
    int warm() {                                   // engine.cu byte_warm: free space only, stops at the first misfit
        Alloc::Policy keep;
        for (int il = 3; il < 45; ++il) keep.protect_layers.push_back(il);
        int warmed = 0;
        for (; warm_next < warm_rank.size(); ++warm_next) {
            const auto [il, e] = warm_rank[warm_next];
            if (slot_of[size_t(il)][size_t(e)] >= 0) continue;
            const auto r = ea.reserve({{il, e}, blob_of(il)}, keep);
            if (!r) break;
            check(r.evicted.empty(), "the warm never evicts");
            const auto h = r.reservations[0].allocation.handle;
            ea.commit_ready(h);
            ea.demote(h);
            ea.drop(h);
            slot_of[size_t(il)][size_t(e)] = int32_t(h.index);
            ++warmed;
        }
        return warmed;
    }
    bool miss(int il, int e) {                     // a decode miss (LRU, protect the current layer); false: a hit
        int32_t& so = slot_of[size_t(il)][size_t(e)];
        if (so >= 0) { check(ea.touch(ea.entry(uint32_t(so)).handle), "touch"); return false; }
        Alloc::Policy p;
        p.mode = Alloc::Mode::lru;
        p.protect_layers = {il};
        const auto r = ea.reserve({{il, e}, blob_of(il)}, p);
        check(bool(r), std::string("reserve ") + Alloc::status_name(r.status));
        admit(r);
        so = int32_t(r.reservations[0].allocation.handle.index);
        return true;
    }
    void invariants() {
        std::string err;
        check(ea.check_invariants(err), "invariants: " + err);
        size_t mapped = 0;
        for (int l = 0; l < kRows; ++l)
            for (int e = 0; e < kExperts; ++e) {
                const int32_t so = slot_of[size_t(l)][size_t(e)];
                if (so < 0) continue;
                ++mapped;
                const auto& a = ea.entry(uint32_t(so));
                check(a.state == Alloc::State::READY && !a.retired && a.key.layer == l && a.key.expert == e,
                      "slot_of row " + std::to_string(l) + " disagrees with the allocator");
            }
        check(mapped == ea.stats().live, "every live entry is in slot_of");
    }
    size_t past(uint32_t seg, uint64_t keep) const {
        size_t n = 0;
        for (const auto& a : ea.allocations()) n += a.range.segment == seg && a.range.offset + a.range.bytes > keep;
        return n;
    }
};

struct LendOps {
    Host& h;
    int n;
    bool el_update0(std::string& w) {
        h.calls.push_back("el_update(" + std::to_string(n) + ",0)");
        if (!h.el_ok) { w = "glm engine: elastic cache: stream drain failed"; return false; }
        return true;
    }
    bool drain(std::string& w) {
        h.calls.push_back("drain");
        if (!h.drain_ok) { w = "stream_drain"; return false; }
        return true;
    }
    void pf_clear() { h.calls.push_back("pf_clear"); }
    bool cut(uint64_t keep, std::string& w) {
        h.calls.push_back("cut");
        const auto r = h.ea.set_segment_usable(0, keep);
        if (!r) { w = std::string("cut_") + Alloc::status_name(r.status); return false; }
        h.admit(r);
        return true;
    }
};

struct ReturnOps {
    Host& h;
    int warmed = 0;
    void quarantine(std::string& w) { h.calls.push_back("quarantine"); w = "no_drain_proof"; }
    bool restore(uint64_t usable, std::string& w) {
        h.calls.push_back("restore");
        const auto r = h.ea.set_segment_usable(0, usable);
        if (!r) { w = std::string("restore_") + Alloc::status_name(r.status); return false; }
        check(r.evicted.empty(), "an expand evicts nothing");
        h.admit(r);
        return true;
    }
    void rewind_warm() { h.calls.push_back("rewind_warm"); h.warm_next = 0; }
    bool warm(std::string&) { h.calls.push_back("warm"); warmed = h.warm(); return true; }
};

/// The 256K release's cache: segment 0 = 1150 slots (12.494 GiB, cache-gib 12.5) + one fill chunk of 32, warmed.
std::unique_ptr<Host> warmed_host() {
    auto h = std::make_unique<Host>();
    h->ea.add_segment(1150 * kPoolBlob);
    h->ea.add_segment(32 * kPoolBlob);
    for (int il = 3; il < 45; ++il) for (int e = 0; e < kExperts; ++e) h->warm_rank.push_back({il, e});
    std::mt19937 rng(20261122);
    std::shuffle(h->warm_rank.begin(), h->warm_rank.end(), rng);
    h->warm();
    h->invariants();
    return h;
}

FastLendInputs good_inputs(const Host& h, uint64_t need) {
    FastLendInputs in;
    in.byte_cache = true;
    in.ring_lent = false;
    in.el_prompt = 0;
    in.usable_open = h.ea.segment_usable(0);
    in.usable_now = in.usable_open;
    in.need = need;
    in.free_bytes = 2232651776ull;                   // the 256K release's ready free (needler3 engine_stderr:36)
    in.physical_reserve = (1ull << 30) + (64ull << 20);
    return in;
}

void keep_arithmetic() {
    const uint64_t u = 1000 * 256;
    check(fast_lend_keep(u, 1) == 999 * 256, "need 1 -> one 256 B block");
    check(fast_lend_keep(u, 256) == 999 * 256, "need 256");
    check(fast_lend_keep(u, 257) == 998 * 256, "need 257 -> two blocks");
    check(fast_lend_keep(u, u) == 0, "need == usable -> keep 0");
    check(fast_lend_keep(u, u + 1) == 0, "need > usable -> 0 (refused before)");
    check(fast_lend_keep(u + 100, 256) == 999 * 256, "an unaligned usable: keep aligned, lent >= align(need)");
    const uint64_t usable0 = 1150 * kPoolBlob;
    for (uint64_t need : {uint64_t(1), uint64_t(255), uint64_t(256), uint64_t(8104543283ull), uint64_t(10691278643ull),
                          uint64_t(13256859999ull), usable0 - 256, usable0}) {
        const uint64_t keep = fast_lend_keep(usable0, need);
        check(keep % 256 == 0, "keep is 256 B aligned");
        check(usable0 - keep >= fast_align_up(need, 256), "the span holds align(need, 256)");
        check(usable0 - keep - fast_align_up(need, 256) < 256, "the span is no larger than it must be");
    }
}

void refusals() {
    auto hp = warmed_host();
    Host& h = *hp;
    const uint64_t need = 8104543283ull;             // ~7.548 GiB: 32,768 tokens with the v2 layout (plan2_calc_out.txt)
    struct Case { const char* name; FastLendRefusal want; FastLendInputs in; };
    std::vector<Case> cases;
    FastLendInputs in = good_inputs(h, need);
    in.byte_cache = false; cases.push_back({"no_byte_cache", FastLendRefusal::NoByteCache, in});
    in = good_inputs(h, need); in.ring_lent = true; cases.push_back({"ring_lent", FastLendRefusal::RingLent, in});
    in = good_inputs(h, need); in.el_prompt = 1; cases.push_back({"inside_prompt", FastLendRefusal::InsidePrompt, in});
    in = good_inputs(h, in.usable_open + 1); cases.push_back({"need_exceeds_usable", FastLendRefusal::NeedExceedsUsable, in});
    in = good_inputs(h, 0); cases.push_back({"need_exceeds_usable", FastLendRefusal::NeedExceedsUsable, in});
    in = good_inputs(h, need); in.usable_now = in.usable_open - 256;
    cases.push_back({"usable_changed", FastLendRefusal::UsableChanged, in});
    in = good_inputs(h, need); in.free_bytes = in.physical_reserve - 1;
    cases.push_back({"free_below_reserve", FastLendRefusal::BelowReserve, in});
    for (const Case& c : cases) {
        check(fast_lend_check(c.in) == c.want, std::string("fast_lend_check ") + c.name);
        const auto before = h.ea.stats();
        const uint64_t usable_before = h.ea.segment_usable(0);
        const auto slots_before = h.slot_of;
        h.calls.clear();
        LendOps ops{h, 32768};
        uint64_t keep = 1;
        std::string why;
        const FastLendStep step = fast_lend_sequence(ops, c.in, keep, why);
        check(step == FastLendStep::Refused, std::string("refused: ") + c.name);
        check(why == c.name, std::string("reason token ") + c.name + " got " + why);
        check(h.calls.empty(), std::string("no op runs on a refusal: ") + c.name);
        check(keep == c.in.usable_open, "keep untouched on a refusal");
        const auto after = h.ea.stats();
        check(after.live == before.live && after.capacity_bytes == before.capacity_bytes &&
              after.free_bytes == before.free_bytes && h.ea.segment_usable(0) == usable_before,
              std::string("the allocator is untouched: ") + c.name);
        check(h.slot_of == slots_before, std::string("slot_of is untouched: ") + c.name);
    }
    // the boundaries: free == reserve lends, need == usable0 lends everything
    in = good_inputs(h, need);
    in.free_bytes = in.physical_reserve;
    check(fast_lend_check(in) == FastLendRefusal::None, "free == reserve is enough");
    in = good_inputs(h, in.usable_open);
    check(fast_lend_check(in) == FastLendRefusal::None, "need == usable0 lends the whole segment");
    in = good_inputs(h, in.usable_open - 100);
    check(fast_lend_check(in) == FastLendRefusal::None && fast_lend_keep(in.usable_open, in.need) == 0,
          "align(need) == usable0: keep 0");
    std::printf("refusals: %zu cases, no op ran and nothing changed in any\n", cases.size());
}

void lend_and_return() {
    auto hp = warmed_host();
    Host& h = *hp;
    const uint64_t usable0 = h.ea.segment_usable(0);
    const uint64_t seg1_usable = h.ea.segment_usable(1);
    check(usable0 == 1150 * kPoolBlob, "segment 0 is the base pool");
    for (uint64_t need : {uint64_t(8104543283ull), uint64_t(10691278643ull), uint64_t(13256859999ull)}) {
        // 7.548 / 9.957 / 12.347 GiB: 32k / 64k / 256K with the v2 layout (plan2_calc_out.txt)
        h.calls.clear();
        const uint64_t want_keep = fast_lend_keep(usable0, need);
        const size_t tail = h.past(0, want_keep);
        const size_t live_before = h.ea.stats().live;
        check(tail > 0, "entries in the tail before the cut");
        LendOps ops{h, 65536};
        uint64_t keep = 0;
        std::string why;
        const FastLendStep step = fast_lend_sequence(ops, good_inputs(h, need), keep, why);
        check(step == FastLendStep::Lent, "lent: " + why);
        check(keep == want_keep, "keep as fast_lend_keep");
        const std::vector<std::string> order = {"el_update(65536,0)", "drain", "pf_clear", "cut"};
        check(h.calls == order, "the order el_update(n, 0) -> drain -> pf_clear -> cut");
        check(h.ea.segment_usable(0) == keep, "segment 0 usable = keep while lent");
        check(h.ea.segment_usable(1) == seg1_usable, "the fill segment is not touched");
        check(h.ea.stats().live == live_before - tail, "exactly the tail entries are evicted");
        check(h.past(0, keep) == 0, "nothing left in the span");
        h.invariants();
        // while lent the cache keeps working below keep (a decode would; here only to check the bound)
        std::mt19937 rng(static_cast<uint32_t>(need));
        int misses = 0;
        for (int k = 0; k < 400; ++k) misses += h.miss(3 + int(rng() % 42), int(rng() % kExperts)) ? 1 : 0;
        check(h.past(0, keep) == 0, "no reservation reaches into the span while lent");
        h.invariants();
        // the return with the drain proof
        h.calls.clear();
        ReturnOps rops{h};
        check(fast_return_sequence(rops, true, usable0, why), "returned: " + why);
        const std::vector<std::string> back = {"restore", "rewind_warm", "warm"};
        check(h.calls == back, "the order restore -> warm_next = 0 -> warm");
        check(h.ea.segment_usable(0) == usable0, "segment 0 usable0 again");
        check(rops.warmed > 0, "the warm refilled the given-back range");
        check(h.past(0, keep) > 0, "the given-back range holds experts again");
        h.invariants();                                // (the warm's order: warm_order below)
        std::printf("lend_and_return: need %.3f GiB keep %.3f GiB, %zu evicted, %d misses while lent, %d warmed back\n",
                    double(need) / double(GiB), double(keep) / double(GiB), tail, misses, rops.warmed);
    }
}

void warm_order() {
    // byte_warm from warm_next = 0 skips the cached and places the first missing ones of the profile order first
    auto hp = warmed_host();
    Host& h = *hp;
    const uint64_t usable0 = h.ea.segment_usable(0);
    LendOps ops{h, 4096};
    uint64_t keep = 0;
    std::string why;
    check(fast_lend_sequence(ops, good_inputs(h, 2 * GiB), keep, why) == FastLendStep::Lent, "lent 2 GiB");
    std::vector<std::pair<int, int>> missing;
    for (const auto& p : h.warm_rank) if (h.slot_of[size_t(p.first)][size_t(p.second)] < 0) missing.push_back(p);
    ReturnOps rops{h};
    check(fast_return_sequence(rops, true, usable0, why), "returned");
    check(rops.warmed > 0 && size_t(rops.warmed) <= missing.size(), "warmed some");
    for (int k = 0; k < rops.warmed; ++k)
        check(h.slot_of[size_t(missing[size_t(k)].first)][size_t(missing[size_t(k)].second)] >= 0,
              "the warm follows the profile order from its start");
    std::printf("warm_order: %d experts warmed back in the profile order\n", rops.warmed);
}

void no_proof_and_failures() {
    auto hp = warmed_host();
    Host& h = *hp;
    const uint64_t usable0 = h.ea.segment_usable(0);
    const uint64_t need = 3 * GiB;
    std::string why;
    uint64_t keep = 0;
    // no drain proof: quarantine only, the span stays out of the cache
    {
        LendOps ops{h, 8192};
        check(fast_lend_sequence(ops, good_inputs(h, need), keep, why) == FastLendStep::Lent, "lent");
        h.calls.clear();
        ReturnOps rops{h};
        check(!fast_return_sequence(rops, false, usable0, why), "no proof: not returned");
        check(why == "no_drain_proof", "the no-proof reason");
        check(h.calls == std::vector<std::string>{"quarantine"}, "no proof: quarantine and nothing else");
        check(h.ea.segment_usable(0) == keep, "no proof: segment 0 stays cut");
        // a later lend is refused: usable changed since open
        FastLendInputs in = good_inputs(h, need);
        in.usable_open = usable0;
        check(fast_lend_check(in) == FastLendRefusal::UsableChanged, "after a quarantine the next lend is refused");
        // give it back by hand for the cases below
        ReturnOps fix{h};
        check(fast_return_sequence(fix, true, usable0, why), "restored for the next cases");
    }
    // el_update fails: Failed after one op
    {
        h.calls.clear();
        h.el_ok = false;
        LendOps ops{h, 8192};
        check(fast_lend_sequence(ops, good_inputs(h, need), keep, why) == FastLendStep::Failed, "el_update failure");
        check(h.calls == std::vector<std::string>{"el_update(8192,0)"}, "nothing after a failed el_update");
        check(h.ea.segment_usable(0) == usable0, "no cut after a failed el_update");
        h.el_ok = true;
    }
    // the drain fails: Failed after two ops
    {
        h.calls.clear();
        h.drain_ok = false;
        LendOps ops{h, 8192};
        check(fast_lend_sequence(ops, good_inputs(h, need), keep, why) == FastLendStep::Failed, "drain failure");
        check(h.calls == std::vector<std::string>{"el_update(8192,0)", "drain"}, "nothing after a failed drain");
        check(h.ea.segment_usable(0) == usable0, "no cut after a failed drain");
        h.drain_ok = true;
    }
    // a held entry in the tail: the allocator refuses the cut atomically (Refused, nothing cut)
    {
        const uint64_t k = fast_lend_keep(usable0, need);
        uint32_t tail_index = Alloc::no_index;
        for (const auto& a : h.ea.allocations())
            if (a.range.segment == 0 && a.range.offset + a.range.bytes > k) { tail_index = a.handle.index; break; }
        check(tail_index != Alloc::no_index, "an entry in the tail");
        const auto held = h.ea.entry(tail_index).handle;
        check(h.ea.retain(held), "retain");
        const auto before = h.ea.stats();
        h.calls.clear();
        LendOps ops{h, 8192};
        check(fast_lend_sequence(ops, good_inputs(h, need), keep, why) == FastLendStep::Refused, "busy cut refused");
        check(why == "cut_busy", "the busy reason: " + why);
        check(h.calls == std::vector<std::string>{"el_update(8192,0)", "drain", "pf_clear", "cut"}, "busy: all four ran");
        check(h.ea.segment_usable(0) == usable0 && h.ea.stats().live == before.live, "busy: nothing cut, nothing evicted");
        check(h.ea.drop(held), "drop the hold");
        h.invariants();
    }
    std::printf("no_proof_and_failures: quarantine, el_update / drain failures and a busy cut behave\n");
}

void proof() {
    PrefixCompletion c{};
    c.epoch = 7; c.join_recorded = 7; c.join_complete = 1;
    check(fast_completion_proof(c, 7), "the proof");
    check(!fast_completion_proof(c, 0), "epoch 0 is never a proof");
    check(!fast_completion_proof(c, 8), "another epoch");
    PrefixCompletion d = c; d.join_complete = 0;
    check(!fast_completion_proof(d, 7), "not joined");
    d = c; d.join_recorded = 0;
    check(!fast_completion_proof(d, 7), "join not recorded (the DLL's drained = false)");
    d = c; d.join_complete = 2;
    check(!fast_completion_proof(d, 7), "join_complete is exactly 1");
    d = c; d.stopped = 1; d.cuda_error = 0;
    check(fast_completion_proof(d, 7), "a STOP with a drain is still a proof");
}

/// Fast-prefill DLL pass request validation check (mirrors prefix_native.dll request validation).
int request_h_check_request(int total, const int* passes, int count) {
    const int kMaxTotal = 262144, kMaxPass = 65536;
    if(!passes||total<1||total>kMaxTotal||count<1||count>total)throw std::runtime_error("invalid prefix request");
    int maximum=0,sum=0;for(int i=0;i<count;++i){
        if(passes[i]<1||passes[i]>total-sum)throw std::runtime_error("prefix pass coverage");
        if(passes[i]>kMaxPass)throw std::runtime_error("prefix pass limit");
        maximum=std::max(maximum,passes[i]);sum+=passes[i];}
    if(sum!=total)throw std::runtime_error("prefix pass total");
    return maximum;
}

void request_contract() {
    const int totals[] = {-1, 0, 1, 2, 3, 63, 64, 4096, 32768, 65535, 65536, 65537, 131072, 262143, 262144, 262145};
    long rows = 0, accepted = 0;
    auto run = [&](int total, const std::vector<int>& passes) {
        bool want = true;
        try { request_h_check_request(total, passes.empty() ? nullptr : passes.data(), int(passes.size())); }
        catch (const std::exception&) { want = false; }
        std::string why;
        const bool got = fast_check_passes(total, passes, why);
        ++rows;
        accepted += got;
        if (got != want)
            throw std::runtime_error("fast_check_passes differs from request.h at total=" + std::to_string(total) +
                                     " count=" + std::to_string(passes.size()) + " (" + why + ")");
    };
    for (int total : totals) {
        run(total, {});
        run(total, {total});
        for (int k : {2, 3, 4, 5, 6, 7, 820}) {
            if (total < 1) { run(total, std::vector<int>(size_t(k), 1)); continue; }
            std::vector<int> p(size_t(k), total / k);
            if (!p.empty()) p.back() += total - (total / k) * k;
            run(total, p);
            std::vector<int> q = p; q[0] += 1; run(total, q);                       // one too many
            q = p; if (q[0] > 0) q[0] -= 1; run(total, q);                          // one short
            q = p; q[0] = 0; run(total, q);                                          // a zero pass
            q = p; q[0] = -5; run(total, q);                                         // a negative pass
        }
        if (total > 65536) run(total, {65537, total - 65537});                         // a pass over the limit
        if (total >= 2) run(total, std::vector<int>(size_t(total) + 1, 1));          // count > total
    }
    check(rows > 300 && accepted > 20, "the grid reaches both answers");
    std::printf("request_contract: %ld rows, %ld accepted, all as request.h check_request\n", rows, accepted);
}

struct FakePlanner final : FastPrefillPlanner {
    FastPrefillPassPlan plan(int, uint64_t) const override { return {}; }
    bool write_program(const std::string&, const FastPrefillPassPlan&, std::string&) const override { return true; }
};

FastPrefillOptions on_v1() {
    FastPrefillOptions o;
    o.dll_path = "C:/example/fastpf/prefix_native.dll";
    o.dll_sha256 = std::string(64, 'a');
    o.api = 1;
    o.permit = "C:/example/permit.txt";
    o.report_dir = "D:/somewhere";
    o.planner = std::make_shared<FakePlanner>();
    o.make_sink = [](const int32_t*, int) { return std::unique_ptr<FastPrefillSink>(); };
    return o;
}
FastPrefillOptions on_v2() {
    FastPrefillOptions o = on_v1();
    o.api = 2;
    o.permit.clear();
    o.faces = 1;
    o.workspaces = 1;
    return o;
}

void plan_and_mode() {
    // fast_check_plan
    FastPrefillOptions o = on_v1();
    FastPrefillPassPlan p;
    p.ok = true; p.total = 65536; p.passes = {32768, 32768}; p.arena_bytes = 9000000000ull & ~255ull;
    p.plan_bytes = 24 * kFastWorkspaceBytes; p.faces = 2;
    const uint64_t cap = 1150 * kPoolBlob;
    std::string why;
    check(fast_check_plan(p, 65536, o, cap, why), "a good v1 plan: " + why);
    check(fast_plan_need(p) == fast_align_up(p.arena_bytes + p.plan_bytes, 256), "need = align(arena + workspaces)");
    FastPrefillPassPlan q = p; q.ok = false; q.reason = "too_long";
    check(!fast_check_plan(q, 65536, o, cap, why) && why == "too_long", "the planner's reason");
    q = p; q.ok = false; q.reason.clear();
    check(!fast_check_plan(q, 65536, o, cap, why) && why == "planner_refused", "the default refusal");
    q = p; q.total = 65535;
    check(!fast_check_plan(q, 65536, o, cap, why) && why == "plan_total", "total");
    q = p; q.passes = {65536, 1}; q.total = 65537;
    check(fast_check_plan(q, 65537, o, cap, why), "65,536 + 1 covers 65,537: " + why);
    q = p; q.passes = {65536, 2}; q.total = 65537;
    check(!fast_check_plan(q, 65537, o, cap, why) && why == "pass_coverage", "coverage (a pass past the total)");
    q = p; q.passes = {65537}; q.total = 65537;
    check(!fast_check_plan(q, 65537, o, cap, why) && why == "pass_limit", "a pass over 65,536");
    q = p; q.faces = 1;
    check(!fast_check_plan(q, 65536, o, cap, why) && why == "plan_faces", "faces against the options");
    q = p; q.arena_bytes += 1;
    check(!fast_check_plan(q, 65536, o, cap, why) && why == "plan_arena", "arena not 256 B aligned (check_borrow)");
    q = p; q.arena_bytes = 0;
    check(!fast_check_plan(q, 65536, o, cap, why) && why == "plan_arena", "arena 0");
    q = p; q.plan_bytes = kFastWorkspaceBytes;
    check(!fast_check_plan(q, 65536, o, cap, why) && why == "plan_workspaces", "v1 wants 24 workspaces");
    q = p; q.arena_bytes = cap - q.plan_bytes;
    check(fast_check_plan(q, 65536, o, cap, why), "need == cap fits");
    q.arena_bytes += 256;
    check(!fast_check_plan(q, 65536, o, cap, why) && why == "need_exceeds_lend_cap", "need > cap");
    FastPrefillOptions o2 = on_v2();
    q = p; q.faces = 1; q.plan_bytes = kFastWorkspaceBytes;
    check(fast_check_plan(q, 65536, o2, cap, why), "a v2 plan (1 face, one shared workspace): " + why);
    q.plan_bytes = 24 * kFastWorkspaceBytes;
    check(!fast_check_plan(q, 65536, o2, cap, why) && why == "plan_workspaces", "v2 options want one workspace");

    // fast_prefill_mode
    FastPrefillOptions d;
    check(fast_prefill_mode(d, why) == FastPrefillMode::Off && why.empty(), "default options: OFF");
    auto refused_without_dll = [&](const char* name, const std::function<void(FastPrefillOptions&)>& set) {
        FastPrefillOptions x;
        set(x);
        check(fast_prefill_mode(x, why) == FastPrefillMode::Refuse, std::string("partial (no dll_path): ") + name);
    };
    refused_without_dll("dll_sha256", [](FastPrefillOptions& x) { x.dll_sha256 = std::string(64, 'b'); });
    refused_without_dll("permit", [](FastPrefillOptions& x) { x.permit = "GPU-PERMIT-X.txt"; });
    refused_without_dll("report_dir", [](FastPrefillOptions& x) { x.report_dir = "D:/r"; });
    refused_without_dll("pack_dir", [](FastPrefillOptions& x) { x.pack_dir = "D:/p"; });
    refused_without_dll("planner", [](FastPrefillOptions& x) { x.planner = std::make_shared<FakePlanner>(); });
    refused_without_dll("make_sink", [](FastPrefillOptions& x) { x.make_sink = [](const int32_t*, int) { return std::unique_ptr<FastPrefillSink>(); }; });
    refused_without_dll("api", [](FastPrefillOptions& x) { x.api = 2; });
    refused_without_dll("owner", [](FastPrefillOptions& x) { x.owner = "someone"; });
    refused_without_dll("physical_reserve", [](FastPrefillOptions& x) { x.physical_reserve = 512ull << 20; });
    refused_without_dll("faces", [](FastPrefillOptions& x) { x.faces = 1; });
    refused_without_dll("workspaces", [](FastPrefillOptions& x) { x.workspaces = 1; });
    refused_without_dll("deadline_s", [](FastPrefillOptions& x) { x.deadline_s = 600; });
    check(fast_prefill_mode(on_v1(), why) == FastPrefillMode::On, "complete v1: ON " + why);
    check(fast_prefill_mode(on_v2(), why) == FastPrefillMode::On, "complete v2: ON " + why);
    FastPrefillOptions v2two = on_v2(); v2two.faces = 2; v2two.workspaces = 24;
    check(fast_prefill_mode(v2two, why) == FastPrefillMode::On, "v2 may run the v1 layout (2 faces, 24 workspaces)");
    auto refused = [&](const char* name, FastPrefillOptions x) {
        check(fast_prefill_mode(x, why) == FastPrefillMode::Refuse && !why.empty(), std::string("refused: ") + name);
    };
    FastPrefillOptions x = on_v1(); x.dll_sha256 = std::string(63, 'a'); refused("sha 63", x);
    x = on_v1(); x.dll_sha256 = std::string(63, 'a') + "g"; refused("sha not hex", x);
    x = on_v1(); x.dll_sha256 = std::string(64, 'A');
    check(fast_prefill_mode(x, why) == FastPrefillMode::On, "upper-case hex is accepted");
    x = on_v1(); x.api = 3; refused("api 3", x);
    x = on_v1(); x.api = 0; refused("api 0", x);
    x = on_v1(); x.permit.clear(); refused("v1 without permit", x);
    x = on_v1(); x.permit = "D:/x/permit.txt"; refused("v1 permit name", x);
    x = on_v1(); x.permit = "D:/x/GPU-PERMIT-.txt"; refused("v1 permit name too short (borrow.h size < 16)", x);
    x = on_v1(); x.permit = "D:\\x\\GPU-PERMIT-W.txt";
    check(fast_prefill_mode(x, why) == FastPrefillMode::On, "a backslash permit path");
    x = on_v1(); x.permit = "D:/x/GPU-PERMIT-W.json"; refused("v1 permit extension", x);
    x = on_v1(); x.faces = 1; refused("v1 with 1 face", x);
    x = on_v1(); x.workspaces = 1; refused("v1 with 1 workspace", x);
    x = on_v2(); x.owner.clear(); refused("v2 without owner", x);
    x = on_v2(); x.permit = "D:/x/GPU-PERMIT-W.txt"; refused("v2 with a permit", x);
    x = on_v2(); x.faces = 3; refused("faces 3", x);
    x = on_v2(); x.workspaces = 2; refused("workspaces 2", x);
    x = on_v1(); x.physical_reserve = 0; refused("reserve 0", x);
    x = on_v1(); x.deadline_s = 59; refused("deadline 59", x);
    x = on_v1(); x.deadline_s = 86401; refused("deadline 86401", x);
    x = on_v1(); x.report_dir.clear(); refused("no report_dir", x);
    x = on_v1(); x.planner.reset(); refused("no planner", x);
    x = on_v1(); x.make_sink = nullptr; refused("no sink factory", x);
    check(FastPrefillOptions{}.physical_reserve == (1ull << 30) + (64ull << 20), "physical_reserve default 1 GiB + 64 MiB");

    // the estimate (W133 / W134 model: 7.4 s a pass, 0.342 ms a token, 1.5 s of lend / return / convert / import)
    check(std::fabs(fast_prefill_estimate_s(32768, 1) - (7.4 + 32768 * 0.342e-3 + 1.5)) < 1e-9, "estimate 32k 1 pass");
    check(fast_prefill_estimate_s(131072, 2) < fast_prefill_estimate_s(131072, 5), "fewer passes, less time");
    // Phase 2A/2B + Opus 5.5 P2-1: chunk-IQ estimate (iq_chunk == 0 matches legacy; iq_chunk > 0 uses kFastChunkPassFixedS = 3.2 s)
    check(std::fabs(fast_prefill_estimate_s(32768, 1, 0) - fast_prefill_estimate_s(32768, 1)) < 1e-12, "estimate iq_chunk=0 == legacy");
    const double est_128k_c8 = fast_prefill_estimate_s(131072, 8, 8);
    check(std::fabs(est_128k_c8 - (8.0 * 3.2 + 131072 * 0.342e-3 + 1.5)) < 1e-9, "estimate 128k 8 passes C=8 (kFastChunkPassFixedS=3.2)");
    check(est_128k_c8 < 131072.0 / 1000.0 && est_128k_c8 < 131072.0 / 200.0,
          "16GB 128K 8-pass chunk-IQ est_s not spuriously rejected at base_tps=1000 or 200");
    // R7.4 Phase 2C: fast_check_plan kv_in_place & fast_detail_token
    {
        FastPrefillPassPlan kvp = p;
        kvp.faces = 1; kvp.plan_bytes = kFastWorkspaceBytes; kvp.kv_in_place = true;
        check(fast_check_plan(kvp, 65536, o2, cap, why), "fast_check_plan accepts kv_in_place under v2 options: " + why);
        check(!fast_check_plan(kvp, 65536, o, cap, why), "fast_check_plan refuses kv_in_place under v1 options");
        check(std::string(fast_detail_token("dll_rc_2", "PREFIX_KV_IN_PLACE_NONFINITE: bad")) == "nonfinite", "kv_in_place nonfinite detail token");
        check(std::string(fast_detail_token("dll_rc_2", "PREFIX_KV_IN_PLACE_CAP: cap")) == "kv_in_place", "kv_in_place abi detail token");
    }
}

}  // namespace

int main() {
    try {
        keep_arithmetic();
        refusals();
        lend_and_return();
        warm_order();
        no_proof_and_failures();
        proof();
        request_contract();
        plan_and_mode();
    } catch (const std::exception& e) {
        std::printf("FAIL after %ld checks: %s\n", g_checks, e.what());
        return 1;
    }
    std::printf("fast_lend_test: %ld checks OK\n", g_checks);
    return 0;
}
