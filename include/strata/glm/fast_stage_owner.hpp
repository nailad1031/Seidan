// include/strata/glm/fast_stage_owner.hpp (opt-in, default OFF): who may use the engine's expert staging trio - the
// CopyPool (copier), the pinned stage_buf cells and stage_next - while a fast prefill DLL call may also use it.
// Host only: no CUDA headers, no Windows headers.
//
// CopyPool::copy is not reentrant: a second call that starts while the first waits in done_.wait overwrites
// dst_ / src_ / n_ / left_ and the first slice is DMA'd half copied, without any error.  The DLL's IQ staging (prefix
// DLL v3.3 IQ_RING) calls back into the engine's CopyPool from a DLL-owned thread whose identity is not fixed (a full
// face may run its producer from std::async), so ownership is a token, never a thread id:
//
//   * FastStageOwner holds one atomic word: 0 = Engine, 1 = FastPF, 2 = quarantined (FastPF's for good).  The engine
//     makes one only when IQ_RING stays on at open; without it (FastPF off, a v3.2 DLL, IQ_RING not requested) the
//     trio is the engine's and nothing is allocated or checked beyond a null test (fast_stage_ring_owned).
//   * Every engine-side staging section starts with fast_stage_ring_owned(), before it reads or moves stage_next,
//     waits on a stage event or on ss, or copies; a check that fails touches nothing and reports it (fail closed).
//     The DLL's copy callback (fast_stage_copy_cb) checks fastpf_owned() first.
//   * FastStageLease is the RAII guard of one DLL call.  It takes the token (CAS Engine -> FastPF) only when the call
//     uses the trio, after the lend drained the engine's streams and its stager and before segment 0 is cut
//     (fast_cut_with_token).  It gives the token back on every exit (not lent, DLL never called, refused, failed, an
//     exception), and keeps it - quarantined - only when the DLL was called and no drain proof came back.
//   * While the token is not the engine's, set_knob("stage_bufs") is refused (knob_locked): the ring outside the lent
//     cells must not grow over them, and a quarantine keeps the lock until the process ends.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>

#include "strata/glm/fast_prefill_types.hpp"

namespace strata::glm {

class FastStageOwner {
public:
    static constexpr uint32_t kEngine = 0, kFastPF = 1, kQuarantined = 2;
    bool engine_owned() const noexcept { return word_.load(std::memory_order_acquire) == kEngine; }
    /// FastPF holds the token, lent or quarantined (a DLL thread still alive after no_drain_proof may go on copying
    /// through the kept CopyPool).
    bool fastpf_owned() const noexcept { return word_.load(std::memory_order_acquire) != kEngine; }
    bool quarantined() const noexcept { return word_.load(std::memory_order_acquire) == kQuarantined; }
    /// true while set_knob("stage_bufs") (and the defaults knob's ring size) must not change the ring.
    bool knob_locked() const noexcept { return !engine_owned() || quarantined(); }
    /// Engine -> FastPF.  false (nothing changed) when the token is not the engine's or a quarantine holds it.
    bool try_lend() noexcept {
        uint32_t want = kEngine;
        return word_.compare_exchange_strong(want, kFastPF, std::memory_order_acq_rel, std::memory_order_acquire);
    }
    /// FastPF -> Engine.  false when the token was not lent or a quarantine holds it (it then stays as it is).
    bool give_back() noexcept {
        uint32_t want = kFastPF;
        return word_.compare_exchange_strong(want, kEngine, std::memory_order_acq_rel, std::memory_order_acquire);
    }
    /// no_drain_proof: the token stays FastPF's until the process ends (give_back and try_lend refuse from now on).
    void quarantine() noexcept { word_.store(kQuarantined, std::memory_order_release); }
    /// The violations every check refused (engine side and callback side), for the report / the tests.
    uint64_t violations() const noexcept { return violations_.load(std::memory_order_relaxed); }
    void note_violation() noexcept { violations_.fetch_add(1, std::memory_order_relaxed); }

private:
    std::atomic<uint32_t> word_{kEngine};
    std::atomic<uint64_t> violations_{0};
};

/// The engine-side check before a copier->copy (or any stage_buf / stage_next use): true = the engine may go on.
/// false counts a violation; the caller fails its pass instead of copying.
inline bool fast_stage_engine_check(FastStageOwner& o) noexcept {
    if (o.engine_owned()) return true;
    o.note_violation();
    return false;
}

/// The first statement of every engine-side staging section (decode miss, demand staging, the stager's job, the prompt
/// overlap, the staged import): true = the trio is the engine's.  No token (o == nullptr: IQ_RING never enabled) is the
/// engine's.  false: the section must not read or move the cursor, wait on a stage event or on ss, or copy.
inline bool fast_stage_ring_owned(FastStageOwner* o) noexcept { return !o || fast_stage_engine_check(*o); }

/// The guard of one DLL call that uses the staging trio.  A null owner (no IQ_RING) never acquires.
class FastStageLease {
public:
    explicit FastStageLease(FastStageOwner* o) noexcept : o_(o) {}
    explicit FastStageLease(FastStageOwner& o) noexcept : o_(&o) {}
    ~FastStageLease() { finish(); }
    FastStageLease(const FastStageLease&) = delete;
    FastStageLease& operator=(const FastStageLease&) = delete;

    /// Takes the token.  false: no owner, another holder or a quarantine (the call must not use the trio).
    bool acquire() noexcept {
        if (held_) return true;
        held_ = o_ != nullptr && o_->try_lend();
        return held_;
    }
    bool held() const noexcept { return held_; }
    /// Right before the DLL call: from here an exit without note_proof is treated as no drain proof.
    void enter_call() noexcept { in_call_ = true; }
    /// Right after the DLL call returned: the same proof fast_return gets.
    void note_proof(bool proof) noexcept { proof_known_ = true; proof_ = proof; }
    /// Ends the lease now (before import_prefix uses the ring): back to the engine unless the DLL was called and no
    /// proof came back, in which case the token is quarantined.  Returns true when the engine owns the trio again.
    bool settle() noexcept {
        finish();
        return !o_ || o_->engine_owned();
    }
    bool kept() const noexcept { return kept_; }

private:
    void finish() noexcept {
        if (!held_) return;
        held_ = false;
        const bool no_proof = in_call_ && !(proof_known_ && proof_);
        if (no_proof) {
            o_->quarantine();
            kept_ = true;
            return;
        }
        (void) o_->give_back();
    }
    FastStageOwner* o_;
    bool held_ = false, in_call_ = false, proof_known_ = false, proof_ = false, kept_ = false;
};

/// The lend's cut with the staging token (an IQ_RING call): the token after the drain (the stager and every stream
/// idle), before segment 0 is cut, so nothing on the engine side can be inside a staging section when the DLL gets it.
/// A failed CAS cuts nothing and refuses the lend (reason cut_stage_owner_busy: like a refused cut, it comes after
/// el_update / the drain); a refused cut leaves the token to the lease, which gives it back (no call was entered).
/// lease == nullptr (no IQ_RING): the cut alone.  Cut: bool(uint64_t keep, std::string& why).
template <class Cut>
bool fast_cut_with_token(FastStageLease* lease, Cut&& cut, uint64_t keep, std::string& why) {
    if (lease && !lease->acquire()) { why = "cut_stage_owner_busy"; return false; }
    return cut(keep, why);
}

/// The user pointer of the DLL's FastCopyFn33: the owner token and the engine's copy (CopyPool::copy behind a plain
/// function pointer, so this header needs no CopyPool).  copy == nullptr: a plain memcpy.
struct FastStageCopyCtx {
    FastStageOwner* owner = nullptr;
    void* pool = nullptr;
    void (*copy)(void* pool, void* dst, const void* src, uint64_t bytes) = nullptr;
    uint64_t calls = 0, refused = 0, failed = 0, bytes = 0;   // written only on the callback's (serialized) thread
};

/// FastCopyFn33: 0 copied; 1 the token is not FastPF's (nothing copied); 2 bad arguments; 3 the copy threw.
/// Never lets an exception out of the ABI boundary.
inline int fast_stage_copy_cb(void* user, void* dst, const void* src, uint64_t bytes) noexcept {
    FastStageCopyCtx* c = static_cast<FastStageCopyCtx*>(user);
    if (!c || !c->owner) return 2;
    ++c->calls;
    if (!c->owner->fastpf_owned()) { c->owner->note_violation(); ++c->refused; return 1; }
    if (bytes == 0) return 0;
    if (!dst || !src) { ++c->failed; return 2; }
    try {
        if (c->copy) c->copy(c->pool, dst, src, bytes);
        else std::memcpy(dst, src, size_t(bytes));
    } catch (...) {
        ++c->failed;
        return 3;
    }
    c->bytes += bytes;
    return 0;
}
static_assert(std::is_convertible<decltype(&fast_stage_copy_cb), FastCopyFn33>::value, "fast_stage_copy_cb is a FastCopyFn33");

/// What an IQ_RING call hands the DLL by pointer: the FastIqStage33, its slot array and the copy callback's user.  The
/// DLL cannot deep-copy the opaque user and may keep the slot pointer, so the three live in the engine's call frame
/// (FastCallFrame, fast_call_guard.hpp), never on the calling stack: without a drain proof the frame is kept with
/// everything else the DLL may still reference.
struct FastIqCallState {
    FastIqStage33 stage{};
    std::array<FastStageSlot33, kFastIqStageMaxSlots> slots{};
    FastStageCopyCtx ctx;
};

/// The unused stage cells a multi-slot IQ ring may borrow: indices [stage_bufs, stage_alloc), at most want (1..3),
/// each cell at least need bytes.  n == 0: no extra cell (the call uses its dedicated cell only).  No allocation.
struct FastUnusedCells {
    int n = 0;
    std::array<int, kFastIqStageMaxSlots - 1> idx{};
};
inline FastUnusedCells fast_stage_pick_unused_cells(int stage_bufs, int stage_alloc, int want, uint64_t cell_bytes,
                                                     uint64_t need) noexcept {
    FastUnusedCells out;
    if (want < 1 || stage_bufs < 0 || stage_alloc <= stage_bufs || need == 0 || cell_bytes < need) return out;
    out.n = std::min(std::min(want, int(kFastIqStageMaxSlots) - 1), stage_alloc - stage_bufs);
    for (int k = 0; k < out.n; ++k) out.idx[size_t(k)] = stage_bufs + k;
    return out;
}

/// The engine's own check of the FastIqStage33 it hands out (the DLL repeats it): size / version / reserved, 1..4 slots,
/// every slot non-null and at least need bytes, the slots pairwise disjoint.  The dedicated cell may be slot 0 and is
/// also PrefixBorrow.staging: with IQ_RING on the DLL's legacy staging path does not run, so that is not a double use.
inline bool fast_iq_stage_check(const FastIqStage33& s, uint64_t need, const char*& why) noexcept {
    why = "";
    if (s.size != sizeof(FastIqStage33) || s.version != kFastIqStageVersion || s.reserved != 0) { why = "stage_header"; return false; }
    if (s.slot_count < 1 || s.slot_count > kFastIqStageMaxSlots || !s.slots) { why = "stage_slots"; return false; }
    for (uint32_t i = 0; i < s.slot_count; ++i) {
        const FastStageSlot33& a = s.slots[i];
        if (!a.host || a.bytes < need) { why = "stage_slot_small"; return false; }
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(a.host);
        if (a.bytes > UINTPTR_MAX - a0) { why = "stage_slot_range"; return false; }
        for (uint32_t j = 0; j < i; ++j) {
            const FastStageSlot33& b = s.slots[j];
            const uintptr_t b0 = reinterpret_cast<uintptr_t>(b.host);
            if (a0 < b0 + b.bytes && b0 < a0 + a.bytes) { why = "stage_slot_overlap"; return false; }
        }
    }
    return true;
}

/// ~Engine after fast prefill calls.  abandon: a call ended without a drain proof (fast_return's quarantine, the call
/// guard's, or the staging trio's alone).  Then the DLL's workers or its streams may still read or write anything it
/// was given - the lent span and every device allocation, the expert arena's blobs through the host view, the staging
/// and stage cells, the CopyPool and its token, the bound weights and the host embedding, the STOP cell, the call
/// frame, the pi context - so ~Engine synchronizes nothing and frees nothing: the whole engine state is released
/// (std::unique_ptr::release, no allocation) and the expert arena is told to keep its memory (abandon_for_quarantine)
/// until the process ends.  weights / stage_trio: what the WARN line names.  Without abandon: the teardown as before.
struct FastTeardownKeep {
    bool abandon = false, weights = false, stage_trio = false;
    bool any() const noexcept { return abandon; }
};
inline FastTeardownKeep fast_teardown_keep(bool quarantined, bool weights_bound, bool stage_quarantined) noexcept {
    FastTeardownKeep k;
    if (!(quarantined || stage_quarantined)) return k;
    k.abandon = true;
    k.weights = weights_bound;
    k.stage_trio = stage_quarantined;
    return k;
}

}  // namespace strata::glm
