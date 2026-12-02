// src/glm/fast_arena_quarantine_test.cpp - no GPU call is made (a synthetic arena, pin off): the expert arena after a
// fast prefill call without a drain proof.
//
//  1. the same expert backing read late: the lease's host view is built from a real ExpertArena, the arena is told to
//     keep its memory (abandon_for_quarantine, as ~Engine does) and destroyed, then a "DLL worker" thread copies an
//     expert through the copy callback (token quarantined = FastPF's) from the view's host pointer - the bytes are the
//     arena's and the region is still committed;
//  2. without the abandon the same destruction releases the region (the teardown as before);
//  3. close() after the abandon joins nothing new and frees nothing; abandoned() stays true.
#include "strata/glm/arena.hpp"
#include "strata/glm/fast_lend_plan.hpp"
#include "strata/glm/fast_stage_owner.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace strata::glm;

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_fail; std::printf("FAIL %s\n", what.c_str()); }
}

uint8_t pattern(int il, int e, uint64_t i) { return uint8_t(il * 31 + e * 7 + int(i % 251)); }

std::vector<ArenaLayerSpec> spec() {
    std::vector<ArenaLayerSpec> s(5);
    for (int il = 3; il < 5; ++il) {
        s[size_t(il)].moe = true;
        s[size_t(il)].gate_bytes = 96;
        s[size_t(il)].up_bytes = 96;
        s[size_t(il)].down_bytes = 160;
        s[size_t(il)].gu_type = 21;
        s[size_t(il)].d_type = 23;
    }
    return s;
}

/// A reserved arena with every blob written (pin off: no CUDA call).
std::unique_ptr<ExpertArena> make_arena() {
    std::unique_ptr<ExpertArena> a(new ExpertArena);
    std::string err;
    if (!a->reserve_layout(spec(), kFastRouted, err)) { std::printf("reserve_layout: %s\n", err.c_str()); return nullptr; }
    for (int il = 3; il < 5; ++il) {
        const ArenaLayer& l = a->layer(il);
        for (int e = 0; e < kFastRouted; ++e) {
            uint8_t* b = l.base + uint64_t(l.index[size_t(e)]) * l.blob;
            for (uint64_t i = 0; i < l.blob; ++i) b[i] = pattern(il, e, i);
        }
    }
    return a;
}

bool committed(const void* p) {
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION m{};
    if (VirtualQuery(p, &m, sizeof m) != sizeof m) return false;
    return m.State == MEM_COMMIT;
#else
    (void) p;
    return true;
#endif
}

void late_read_after_abandon() {
    std::printf("-- 1. a late read of the same expert backing after the arena is gone (abandoned)\n");
    std::unique_ptr<ExpertArena> a = make_arena();
    check(a != nullptr, "synthetic arena");
    if (!a) return;
    std::vector<LeaseExpert> view;
    std::string err;
    check(fast_view_build(*a, {3, 4}, view, err), "the lease's host view from the arena: " + err);
    const int il = 4, e = 123;
    const LeaseExpert& x = view[size_t(il) * size_t(kFastRouted) + size_t(e)];
    check(x.host == a->blob(il, e) && x.mapped == nullptr && x.bytes == 352, "the view points at the arena's blob (pageable)");
    FastStageOwner owner;                                 // the IQ call's token: lent, then no proof
    check(owner.try_lend(), "token lent to the call");
    owner.quarantine();
    FastStageCopyCtx ctx;
    ctx.owner = &owner;                                   // copy == nullptr: memcpy (the CopyPool's place)
    std::atomic<bool> gone{false}, done{false};
    std::vector<uint8_t> slot(512, 0);
    int rc = -1;
    std::thread worker([&] {                              // a DLL worker the call left running
        while (!gone.load(std::memory_order_acquire)) std::this_thread::yield();
        rc = fast_stage_copy_cb(&ctx, slot.data(), x.host, x.bytes);
        done.store(true, std::memory_order_release);
    });
    const uint8_t* const region = a->layer(il).base;
    a->abandon_for_quarantine();                          // ~Engine's step for a call without a drain proof
    check(a->abandoned(), "abandoned");
    a.reset();                                            // ~ExpertArena: close() keeps every layer
    gone.store(true, std::memory_order_release);
    worker.join();
    bool same = rc == 0;
    for (uint64_t i = 0; i < 352 && same; ++i) same = slot[size_t(i)] == pattern(il, e, i);
    check(done.load() && same, "the late callback copied the expert's own bytes after ~ExpertArena");
    check(committed(region), "the arena's region is still committed (kept until the process ends)");
}

void normal_teardown_releases() {
    std::printf("-- 2. without the abandon the arena's teardown is as before\n");
    std::unique_ptr<ExpertArena> a = make_arena();
    check(a != nullptr, "synthetic arena");
    if (!a) return;
    const uint8_t* const region = a->layer(3).base;
    check(committed(region) && !a->abandoned(), "committed while open, not abandoned");
    a.reset();
#ifdef _WIN32
    check(!committed(region), "destroyed without the abandon: the region is released");
#endif
}

void close_after_abandon() {
    std::printf("-- 3. close() after the abandon\n");
    std::unique_ptr<ExpertArena> a = make_arena();
    check(a != nullptr, "synthetic arena");
    if (!a) return;
    const uint8_t* const region = a->layer(3).base;
    const uint8_t first = region[0];
    a->abandon_for_quarantine();
    a->close();
    check(a->abandoned() && a->bytes() == 0 && !a->has(3), "closed: the bookkeeping is gone, the abandon stays");
    check(committed(region) && region[0] == first, "closed after the abandon: the memory is kept and unchanged");
    a.reset();
    check(committed(region), "... and after the destructor too");
}

}  // namespace

int main() {
    late_read_after_abandon();
    normal_teardown_releases();
    close_after_abandon();
    std::printf("fast_arena_quarantine_test: %d checks, %d failed\n", g_checks, g_fail);
    if (g_fail) return 1;
    std::printf("fast_arena_quarantine_test: %d checks OK\n", g_checks);
    return 0;
}
