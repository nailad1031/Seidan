// include/strata/glm/prefill_gate.hpp - the entry test of the layer-major group prompt (--prefill-group / auto G4).
//
// W46-G4CROSS (GLMNEXT-26): engine.cu's prefill_impl decides with group_prefill_gate() whether a text prompt takes
// prefill_layer_major_group or the chunk-major loop, and src/glm/prefill_gate_test.cpp runs the same function on
// the host (no CUDA, no model).  The group path accepts prompts ending up to absolute position 262144
// (kLayerMajorPositionLimit; prefill_layer_major_group keeps that refusal as a guard), while the legacy
// host-residual path (prefill_layer_major) keeps its own 131072 limit (kLegacyLayerMajorPositionLimit).  Prompts
// beyond the limit fall through to the chunk-major loop instead of failing.  Pure on purpose: no side effects, no CUDA headers.
#pragma once

#include <cstdint>

namespace strata::glm {

/// The last absolute position (exclusive end) the layer-major group prompt path accepts (engine.cu's
/// prefill_layer_major_group refuses past it).
constexpr int64_t kLayerMajorPositionLimit = 262144;

/// The last absolute position (exclusive end) the legacy host-residual layer-major path accepts (engine.cu's
/// prefill_layer_major); kept at 131072 so the unverified 128K-256K range stays on chunk-major when legacy is on.
constexpr int64_t kLegacyLayerMajorPositionLimit = 131072;

/// True when a prompt of `n` tokens that starts at absolute position `pos` ends at or before
/// kLayerMajorPositionLimit, i.e. pos + n <= 262144, written without the addition so no value of pos or n overflows.
inline bool layer_major_position_fits(int64_t pos, int64_t n) noexcept {
    return pos >= 0 && n >= 0 && pos <= kLayerMajorPositionLimit && n <= kLayerMajorPositionLimit - pos;
}

/// True when a prompt of `n` tokens that starts at absolute position `pos` ends at or before
/// kLegacyLayerMajorPositionLimit, i.e. pos + n <= 131072, without overflow.
inline bool legacy_layer_major_position_fits(int64_t pos, int64_t n) noexcept {
    return pos >= 0 && n >= 0 && pos <= kLegacyLayerMajorPositionLimit && n <= kLegacyLayerMajorPositionLimit - pos;
}

/// The values prefill_impl's group admission reads (engine state at the start of the prompt).
struct GroupPrefillGateInputs {
    bool requested = false;          // opt.prefill_group != 0 || (opt.prefill_auto > 0 && auto decision enabled)
    int layer_group = 0;             // P.layer_group
    bool ring_or_lend = false;       // P.ring || P.ring_lend
    int n = 0;                       // prompt tokens
    int Tm = 0;                      // P.Tm (chunk size, > 0 in the engine)
    bool batch_prefetch_fits = false;
    bool lru_cache = false;
    int cpu_threads = 0;
    int bpf_t = 0;
    int dec_t = 4;                   // Impl::kDecT
    bool vision_sequence = false;
    bool prompt_images = false;
    int64_t pos = 0;                 // P.pos, the absolute position of the prompt's first token
};

enum class GroupPrefillGate {
    NotAdmitted,        // the group path was not chosen for a reason the engine already had (chunk-major, silent)
    PastPositionLimit,  // every other condition admits the group path, but pos + n > kLayerMajorPositionLimit: chunk-major, one stderr line
    Group,              // prefill_layer_major_group
};

/// prefill_impl's group admission.  Apart from the position test it is the pre-W46 expression term by term.
inline GroupPrefillGate group_prefill_gate(const GroupPrefillGateInputs& g) noexcept {
    const int tail = g.Tm > 0 ? g.n % g.Tm : 0;
    const bool admitted = g.requested && g.layer_group > 0 && g.ring_or_lend && g.n > g.Tm && g.batch_prefetch_fits &&
        g.lru_cache && g.cpu_threads == 0 && g.Tm >= 64 && g.Tm >= g.bpf_t && g.Tm <= 2048 &&
        (tail == 0 || tail > g.dec_t) && !g.vision_sequence && !g.prompt_images;
    if (!admitted) return GroupPrefillGate::NotAdmitted;
    if (!layer_major_position_fits(g.pos, g.n)) return GroupPrefillGate::PastPositionLimit;
    return GroupPrefillGate::Group;
}

}  // namespace strata::glm
