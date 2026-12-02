// include/strata/glm/fast_call_guard.hpp (fast prefill, host only: no CUDA headers, no Windows headers): the records
// one DLL call receives by pointer, the v3.3 preflight that runs before the lend, and the guard that decides on every
// exit of Engine::fast_prefill_run whether the lent span goes back to the expert cache or the engine keeps everything
// the DLL may still reference.
//
//   * FastCallFrame: every engine-owned record the DLL gets a pointer to (borrow, completion, image rows header and
//     the rows' positions / values, kv_in_place layers, v3.3 options and IQ stage, the token ids, the passes, the
//     program / report paths, the sink that is emit's user).  It lives in the engine state, never on the calling stack, so a call without a drain proof
//     leaves it alive with everything else (~Engine then releases the engine state whole: nothing freed, no allocation).
//   * fast_v33_preflight: the v3.3 options of one call, built and checked before the lend - the IQ_RING state (its one
//     allocation, kept for later calls), the slots, the stage and option checks.  A stage that cannot be set up drops
//     IQ_RING for this call (the other bits, or the v3.2 entries, run as they would without it); options that do not
//     pass refuse the call before anything changed.
//   * FastCallGuard: from a successful lend to fast_return.  An exit before the DLL was dispatched, or after a proven
//     call, gives the span back (fast_return with a proof, as a call that never reached the DLL does).  A dispatched
//     call without a proof - whatever the features, IQ_RING or not, and an exception between the dispatch and the
//     proof included - quarantines the engine (it keeps everything until the process ends).
//   * fast_entry_refused: the first check of every public Engine entry that could touch the GPU, the expert cache, the
//     staging trio or what the DLL was given - after a call without a drain proof it refuses before any side effect.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "strata/glm/fast_prefill_types.hpp"
#include "strata/glm/fast_stage_owner.hpp"

namespace strata::glm {

/// The engine-owned records of one DLL call (Engine::Impl keeps one and reuses it: calls are serialized, and a
/// quarantined engine makes no further call).  An image call's positions and rows are copied in here too (the header
/// points at the copies), so a DLL transfer still in flight after a call without a drain proof never reads the caller's
/// freed vectors.  The pack path is Impl::fast_pack (engine state as well).
struct FastCallFrame {
    PrefixBorrow borrow{};
    PrefixCompletion done{};
    PrefixImageRows image_rows{};
    std::vector<int32_t> image_positions;         ///< an image call: the caller's positions, copied
    std::vector<float> image_values;              ///< an image call: the caller's rows (positions x 4096 F32), copied
    std::array<PrefixKvLayer, kFastKvInPlaceLayers> kv_layers{};
    PrefixKvInPlace kv{};
    FastRunOptions33 v33{};
    std::vector<int32_t> ids;                     ///< the prompt the DLL reads (a copy of the caller's)
    std::vector<int> passes;                      ///< the plan's passes
    std::string program, report;                  ///< the per-request program (model.tsv) and the DLL's report path
    std::unique_ptr<FastPrefillSink> sink;        ///< emit's user
    std::unique_ptr<FastIqCallState> iq;          ///< IQ_RING only: allocated by the first such call, kept after
    /// The start of a call: nothing of the previous call stays visible (the vectors and strings keep their capacity).
    void begin() noexcept {
        borrow = PrefixBorrow{};
        done = PrefixCompletion{};
        image_rows = PrefixImageRows{};
        kv_layers = std::array<PrefixKvLayer, kFastKvInPlaceLayers>{};
        kv = PrefixKvInPlace{};
        v33 = FastRunOptions33{};
        ids.clear();
        passes.clear();
        image_positions.clear();
        image_values.clear();
        program.clear();
        report.clear();
        sink.reset();
    }
    /// An image call's positions / rows into the frame and the header over the copies.  false (std::bad_alloc caught):
    /// the frame holds no rows and the header is empty - the caller refuses the call (nothing was lent yet).
    bool hold_image(const int32_t* positions, size_t count, const float* rows, size_t values) noexcept {
        try {
            image_positions.assign(positions, positions + count);
            image_values.assign(rows, rows + values);
        } catch (...) {
            image_positions.clear();
            image_values.clear();
            image_rows = PrefixImageRows{};
            return false;
        }
        image_rows = fast_image_rows_f32(image_positions.data(), image_positions.size(), image_values.data());
        return true;
    }
    /// After a proven call (or one that never reached the DLL): the image copies' memory back (an engine that serves
    /// text afterwards does not keep the last image's rows).  Never after a call without a drain proof.
    void release_image() noexcept {
        image_rows = PrefixImageRows{};
        std::vector<int32_t>().swap(image_positions);
        std::vector<float>().swap(image_values);
    }
};

/// The refusal text of a public Engine entry after a call without a drain proof.  The same form as the engine's other
/// "unusable after an earlier engine failure (fast prefill: ...)" texts, which the launcher's ERR checks recognize.
inline constexpr const char* kFastQuarantinedError =
    "glm engine: unusable after an earlier engine failure (fast prefill: no drain proof; the process must end without "
    "the usual teardown)";
/// The first statement of every public Engine entry that could touch the GPU, the expert cache, the staging trio or
/// what the DLL was given (open, the passes, reset, set_knob, set_switch, the prompt end, prefix import / export,
/// trunk pick, fetch_last_logits, the heat reset): true when the engine is quarantined (Impl::fast_no_proof) - the
/// entry then returns at once, before any stager wait, stream synchronize, graph teardown or cache update.  err, when
/// given, gets kFastQuarantinedError (an allocation failure leaves it as it was).  Impl: anything with
/// bool fast_no_proof() const noexcept.  Never throws.
template <class Impl>
bool fast_entry_refused(const Impl* p, std::string* err = nullptr) noexcept {
    if (!p || !p->fast_no_proof()) return false;
    if (err) {
        try { *err = kFastQuarantinedError; } catch (...) {}
    }
    return true;
}

/// What one call's v3.3 options need, read before the lend (nothing has changed yet).
struct FastV33CallIn {
    uint32_t flags = 0;                           ///< the open's effective feature bits (Impl::fast_v33_flags)
    uint64_t weight_generation = 0;
    const PrefixImageRows* images = nullptr;      ///< the frame's rows header (null: a text call)
    const PrefixKvInPlace* kv = nullptr;          ///< the frame's kv_in_place argument (null: the arena path)
    // IQ_RING only
    FastStageOwner* owner = nullptr;              ///< the staging trio's token (made at open with IQ_RING)
    void* staging = nullptr;                      ///< the dedicated cell: slot 0
    uint64_t staging_bytes = 0;
    int stage_bufs = 0, stage_alloc = 0;          ///< the engine's ring and its allocated cells
    int slots = 1;                                ///< the slots asked (SEIDAN_FASTPF_V33_SLOTS, 1..4)
    uint64_t cell_bytes = 0;                      ///< each engine cell's bytes (pool_blob)
    uint64_t need = 0;                            ///< the largest expert blob a slot must hold
    void* pool = nullptr;                         ///< the CopyPool behind the callback
    void (*pool_copy)(void* pool, void* dst, const void* src, uint64_t bytes) = nullptr;
};
struct FastV33CallOut {
    uint32_t flags = 0;                           ///< the bits this call sends (0: the v3.2 entries)
    const char* dropped = "";                     ///< why IQ_RING was dropped for this call ("" kept / not asked)
    const char* refused = "";                     ///< not "": the options do not pass, the call is refused (no lend)
};

/// Builds and checks the call's v3.3 options into opt (and the IQ state into iq).  Cells: void*(int k) noexcept, the
/// engine's stage cell k (nullptr: not allocated).  Alloc: FastIqCallState*() noexcept, nullptr when out of memory.
/// Allocates nothing but the IQ state, once; never throws.
template <class Cells, class Alloc>
FastV33CallOut fast_v33_preflight(const FastV33CallIn& in, Cells&& cells, std::unique_ptr<FastIqCallState>& iq,
                                  FastRunOptions33& opt, Alloc&& alloc) noexcept {
    FastV33CallOut out;
    out.flags = in.flags & kFastFeatKnownMask;
    opt = FastRunOptions33{};
    if (!out.flags) return out;
    if (out.flags & kFastFeatIqRing) {
        const char* why = "";
        if (!in.owner || !in.staging || !in.pool_copy || in.need == 0) why = "stage_unavailable";
        if (!*why && !iq) iq.reset(alloc());
        if (!*why && !iq) why = "iq_alloc";
        if (!*why) {
            FastIqCallState& cs = *iq;
            cs = FastIqCallState{};
            uint32_t count = 0;
            cs.slots[count++] = FastStageSlot33{in.staging, in.staging_bytes};
            const FastUnusedCells extra = fast_stage_pick_unused_cells(in.stage_bufs, in.stage_alloc, in.slots - 1,
                                                                       in.cell_bytes, in.need);
            for (int i = 0; i < extra.n; ++i) {
                void* const c = cells(extra.idx[size_t(i)]);
                if (c) cs.slots[count++] = FastStageSlot33{c, in.cell_bytes};
            }
            cs.ctx.owner = in.owner;
            cs.ctx.pool = in.pool;
            cs.ctx.copy = in.pool_copy;
            cs.stage.size = uint32_t(sizeof(FastIqStage33));
            cs.stage.version = kFastIqStageVersion;
            cs.stage.slot_count = count;
            cs.stage.slots = cs.slots.data();
            cs.stage.user = &cs.ctx;
            cs.stage.copy = &fast_stage_copy_cb;
            (void) fast_iq_stage_check(cs.stage, in.need, why);
        }
        if (*why) {
            out.flags &= ~kFastFeatIqRing;
            out.dropped = why;
        }
    }
    if (!out.flags) return out;
    opt = fast_make_run_options33(out.flags, in.weight_generation, in.images, in.kv,
                                  (out.flags & kFastFeatIqRing) ? &iq->stage : nullptr);
    const char* w = "";
    if (!fast_run_options33_check(opt, w)) out.refused = w;
    return out;
}

/// The span from a successful lend to fast_return.  Ops (both noexcept):
///   bool give_back()   the span back to the cache with a proof (Impl::fast_return(true)): nothing dispatched, or the
///                      dispatched call proven.  false: it could not (fast_return marked the engine broken).
///   void quarantine()  no drain proof: the engine keeps everything the DLL was given (Impl::fast_quarantined).
/// lent() after the lend; dispatched() right before the DLL call; proof(p) right after it (false quarantines at once,
/// so a throw before fast_return still finds it); returned() once fast_return ran (it gave the span back or
/// quarantined it itself).  At scope end: dispatched without a proof -> quarantine; lent and not returned -> give_back.
template <class Ops>
class FastCallGuard {
public:
    explicit FastCallGuard(Ops& ops) noexcept : ops_(ops) {}
    ~FastCallGuard() {
        if (no_proof()) { quarantine_once(); return; }
        if (lent_ && !returned_) (void) give_back_now();
    }
    FastCallGuard(const FastCallGuard&) = delete;
    FastCallGuard& operator=(const FastCallGuard&) = delete;

    void lent() noexcept { lent_ = true; }
    void dispatched() noexcept { dispatched_ = true; }
    void proof(bool p) noexcept {
        proof_known_ = true;
        proof_ = p;
        if (!p) quarantine_once();
    }
    void returned() noexcept { returned_ = true; }
    /// Not dispatched (or proven): the span back now (before the caller resets the sequence and reports).
    bool give_back_now() noexcept {
        if (!lent_ || returned_ || no_proof()) return false;
        returned_ = true;
        return ops_.give_back();
    }
    bool no_proof() const noexcept { return dispatched_ && !(proof_known_ && proof_); }
    bool quarantined() const noexcept { return quarantined_; }

private:
    void quarantine_once() noexcept {
        if (quarantined_) return;
        quarantined_ = true;
        ops_.quarantine();
    }
    Ops& ops_;
    bool lent_ = false, dispatched_ = false, proof_known_ = false, proof_ = false, returned_ = false, quarantined_ = false;
};

}  // namespace strata::glm
