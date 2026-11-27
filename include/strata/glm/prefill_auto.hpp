#pragma once
#include <cstddef>

namespace strata::glm {
// Host-only admission shared by the resident protocol and the actual engine dispatch.
// It never changes cache ownership or probes CUDA. G4 and S7b are one indivisible choice.
struct PrefillAutoResources {
    int group = 0, max_batch = 0, batch_prefetch_t = 0;
    bool group_ready = false, mmq_ready = false;
    int decode_tokens = 4;
};
struct PrefillAutoDecision {
    bool enabled = false;
    const char* reason = "disabled";
};
inline PrefillAutoDecision select_prefill_auto(int threshold, size_t new_tokens, bool image,
                                              const PrefillAutoResources& r) noexcept {
    if (threshold <= 0) return {false, "disabled"};
    if (image) return {false, "image"};
    if (!new_tokens) return {false, "no_new_tokens"};
    if (new_tokens < size_t(threshold)) return {false, "below_threshold"};
    if (r.max_batch < 64 || r.max_batch > 2048 || r.max_batch < r.batch_prefetch_t)
        return {false, "batch_configuration"};
    if (new_tokens <= size_t(r.max_batch)) return {false, "single_chunk"};
    const size_t tail = new_tokens % size_t(r.max_batch);
    if (tail && tail <= size_t(r.decode_tokens)) return {false, "decode_sized_tail"};
    if (!r.mmq_ready) return {false, "mmq_unavailable"};
    if (r.group != 4 || !r.group_ready) return {false, "g4_unavailable"};
    return {true, "threshold"};
}
} // namespace strata::glm
