// W8-VRAM host test (no GPU): the ExpertAllocator behaviour the two opt-ins rely on, with the engine's bookkeeping
// (slot_of with one extra row for the NextN experts, byte_admit's rules) replayed on the host.
//  1. NextN experts (key layer 45, 8.69 MiB) live in the same segments as the trunk's (8.98 / 11.12 MiB entries):
//     a NextN miss reserved with protect {45} never evicts a NextN expert placed in the same call; trunk misses
//     (protect the current layer) can evict NextN entries; slot_of stays consistent with the allocator.
//  2. Ring lending: set_segment_usable(0, keep) cuts the base segment's tail (evicting exactly the entries there), a
//     held entry in the tail refuses the cut (busy, atomic), and expanding back restores the capacity, empty.
#include "strata/glm/expert_alloc.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using Alloc = strata::glm::ExpertAllocator;
namespace {
void require(bool ok, const std::string& why) { if (!ok) throw std::runtime_error(why); }
constexpr int kExperts = 288, kNextN = 45, kRows = 46;
constexpr uint64_t MiB = 1ull << 20;
const uint64_t kPoolBlob = 11665408;   // 11.125 MiB, the production pool_blob (largest trunk expert, 256-aligned)
const uint64_t kTrunk = 8978432;       // 8.56 MiB (8.98 MB): 39 of the 42 MoE layers
const uint64_t kNextNBlob = 9109504;   // 8.6875 MiB: 288 x this = 2.443 GiB (vram_ledger.py)

struct Engine {                        // the engine's host bookkeeping around the allocator
    Alloc ea;
    std::vector<std::vector<int32_t>> slot_of = std::vector<std::vector<int32_t>>(kRows, std::vector<int32_t>(kExperts, -1));
    void admit(const Alloc::Result& r) {                    // engine.cu byte_admit
        for (const auto& a : r.evicted) {
            int32_t& so = slot_of[size_t(a.key.layer)][size_t(a.key.expert)];
            if (so == int32_t(a.handle.index)) so = -1;
        }
        for (const auto& v : r.reservations) {
            const auto h = v.allocation.handle;
            if (v.created) {
                require(ea.commit_ready(h), "commit");
                slot_of[size_t(v.allocation.key.layer)][size_t(v.allocation.key.expert)] = int32_t(h.index);
            }
            require(ea.drop(h), "drop");
        }
    }
    bool take(int layer, int e, uint64_t bytes, const Alloc::Policy& p) {   // a miss; false: already cached (a hit)
        int32_t& so = slot_of[size_t(layer)][size_t(e)];
        if (so >= 0) { require(ea.touch(ea.entry(uint32_t(so)).handle), "touch"); return false; }
        const auto r = ea.reserve({{layer, e}, bytes}, p);
        require(bool(r), std::string("reserve ") + Alloc::status_name(r.status));
        admit(r);
        so = int32_t(r.reservations[0].allocation.handle.index);
        return true;
    }
    void check() {
        std::string err;
        require(ea.check_invariants(err), "invariants: " + err);
        size_t mapped = 0;
        for (int l = 0; l < kRows; ++l)
            for (int e = 0; e < kExperts; ++e) {
                const int32_t so = slot_of[size_t(l)][size_t(e)];
                if (so < 0) continue;
                ++mapped;
                const auto& a = ea.entry(uint32_t(so));
                require(a.state == Alloc::State::READY && !a.retired && a.key.layer == l && a.key.expert == e,
                        "slot_of row " + std::to_string(l) + " disagrees with the allocator");
            }
        require(mapped == ea.stats().live, "every live entry is in slot_of");
    }
};

void nextn_in_shared_cache() {
    Engine E;
    E.ea.add_segment(1012 * kPoolBlob);                     // --cache-gib 11 base pool
    for (int c = 0; c < 4; ++c) E.ea.add_segment(32 * kPoolBlob);   // fill chunks
    std::mt19937 rng(20261116);
    std::uniform_int_distribution<int> layer(3, 44), hot(0, 63), any(0, kExperts - 1), coin(0, 3);
    uint64_t nextn_lookups = 0, nextn_misses = 0, nextn_evicted_by_trunk = 0;
    for (int round = 0; round < 4000; ++round) {
        // trunk: one pass over the MoE layers, 8 experts each (skewed: 3 of 4 from a hot set), protect current layer
        for (int il = 3; il < 45; ++il) {
            Alloc::Policy p; p.mode = Alloc::Mode::lru; p.protect_layers = {il};
            std::set<int> picked;
            while (picked.size() < 8) picked.insert(coin(rng) ? hot(rng) : any(rng));
            const size_t before = E.ea.stats().live;
            for (int e : picked) {
                const auto nextn_before = std::count_if(E.slot_of[kNextN].begin(), E.slot_of[kNextN].end(),
                                                        [](int32_t s) { return s >= 0; });
                E.take(il, e, il < 6 ? kPoolBlob : kTrunk, p);
                const auto nextn_after = std::count_if(E.slot_of[kNextN].begin(), E.slot_of[kNextN].end(),
                                                       [](int32_t s) { return s >= 0; });
                nextn_evicted_by_trunk += uint64_t(nextn_before - nextn_after);
            }
            (void) before;
        }
        // a draft: the NextN router's 8 experts (1 row), protect {45}: none placed in this call is evicted
        Alloc::Policy keep; keep.mode = Alloc::Mode::lru; keep.protect_layers = {kNextN};
        std::set<int> picked;
        while (picked.size() < 8) picked.insert(coin(rng) ? hot(rng) : any(rng));
        std::vector<int32_t> placed;
        for (int e : picked) {
            ++nextn_lookups;
            nextn_misses += E.take(kNextN, e, kNextNBlob, keep) ? 1 : 0;
            placed.push_back(E.slot_of[kNextN][size_t(e)]);
        }
        size_t k = 0;
        for (int e : picked) require(E.slot_of[kNextN][size_t(e)] == placed[k++], "a NextN expert of this draft was evicted");
        if (round % 97 == 0) E.check();
    }
    E.check();
    require(nextn_evicted_by_trunk > 0, "trunk misses must be able to evict NextN entries (shared LRU)");
    std::printf("nextn_in_shared_cache: ok  NextN lookups %llu misses %llu (%.1f%%), evicted by trunk %llu, live %zu\n",
                (unsigned long long) nextn_lookups, (unsigned long long) nextn_misses,
                100.0 * double(nextn_misses) / double(nextn_lookups), (unsigned long long) nextn_evicted_by_trunk,
                E.ea.stats().live);
}

void ring_lend() {
    Engine E;
    const uint64_t seg = 1012 * kPoolBlob, ring = 4ull * 2048 * 4 * 4096 * 4;   // G4 x Tm 2048: 512 MiB
    E.ea.add_segment(seg);
    Alloc::Policy p; p.mode = Alloc::Mode::lru;
    for (int il = 3; il < 45 && E.ea.stats().free_bytes >= kPoolBlob; ++il)   // fill the segment completely
        for (int e = 0; e < kExperts && E.ea.stats().free_bytes >= kPoolBlob; ++e) E.take(il, e, kTrunk, p);
    for (int e = 0; e < 40 && E.ea.stats().free_bytes >= kNextNBlob; ++e) E.take(kNextN, e, kNextNBlob, p);
    E.check();
    const uint64_t keep = (seg - ring) & ~uint64_t(255);
    // a held entry in the tail refuses the cut, atomically
    uint32_t tail_index = Alloc::no_index;
    for (const auto& a : E.ea.allocations())
        if (a.range.offset + a.range.bytes > keep) { tail_index = a.handle.index; break; }
    require(tail_index != Alloc::no_index, "an entry in the tail");
    const auto held = E.ea.entry(tail_index).handle;
    require(E.ea.retain(held), "retain");
    const auto before = E.ea.stats();
    const auto busy = E.ea.set_segment_usable(0, keep);
    require(!busy && busy.status == Alloc::Status::busy && busy.evicted.empty(), "a held tail entry refuses the cut");
    require(E.ea.stats().live == before.live && E.ea.segment_usable(0) == seg, "a refused cut changes nothing");
    require(E.ea.drop(held), "drop the hold");
    // the cut: exactly the entries reaching past keep are evicted; slot_of follows
    size_t past = 0;
    for (const auto& a : E.ea.allocations()) past += a.range.offset + a.range.bytes > keep;
    const auto cut = E.ea.set_segment_usable(0, keep);
    require(bool(cut) && cut.evicted.size() == past, "the cut evicts exactly the tail entries");
    E.admit(cut);
    E.check();
    for (const auto& a : E.ea.allocations()) require(a.range.offset + a.range.bytes <= keep, "nothing left in the ring");
    // while lent: reservations stay below keep (the prompt's sweep keeps working)
    for (int e = 100; e < 160; ++e) E.take(44, e, kTrunk, p);
    for (const auto& a : E.ea.allocations()) require(a.range.offset + a.range.bytes <= keep, "a reservation in the ring");
    E.check();
    // given back: capacity restored, the tail empty
    const auto back = E.ea.set_segment_usable(0, seg);
    require(bool(back) && back.evicted.empty(), "expand evicts nothing");
    E.admit(back);
    require(E.ea.stats().capacity_bytes == (seg & ~uint64_t(255)), "capacity restored");
    E.check();
    std::printf("ring_lend: ok  cut %llu MiB (%zu entries evicted), refused while held, restored\n",
                (unsigned long long) ((seg - keep) / MiB), past);
}
}  // namespace

int main() {
    try {
        nextn_in_shared_cache();
        ring_lend();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("w8_vram_alloc_test: all ok\n");
    return 0;
}
