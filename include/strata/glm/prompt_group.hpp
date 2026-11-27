// include/strata/glm/prompt_group.hpp - the arithmetic of the B-1 stage 1 layer-major group prompt (GLM53FLASH-82).
//
// Spec of record: design/analysis/b1_grouped_20261010/stage1.md (engine.cu's prefill_layer_major_group and the
// ring allocation in Engine::open use these functions, and src/glm/prompt_group_test.cpp checks them on the host,
// without CUDA).  They are pure on purpose: the group boundaries, the per-chunk token counts and the ring's sizes
// decide which expert lease a layer needs and which rows of which face a kernel reads, so they are the part of the
// stage that can be verified without a GPU.
#pragma once

#include "strata/glm/kernels.hpp"        // kEmbd, kHc

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::glm {

/// One group of the layer-major group prompt: the prompt index of its first chunk and how many chunks it holds.
struct PromptGroup {
    int g0;
    int gc;
};

/// The groups of a prompt of `n` tokens in chunks of Tm with `G` chunks per group: the groups start at
/// g0 = 0, G, 2G, ... and hold gc = min(G, ceil((n - g0) / Tm)) chunks, so only the last group can be short and
/// every chunk keeps the chunk-major prompt's index and size (chunk c of a group starts at g0 + c * Tm, and the
/// chunk-major loop visits the same offsets in the same order).
inline std::vector<PromptGroup> prompt_groups(int n, int Tm, int G) {
    std::vector<PromptGroup> groups;
    if (G < 1 || Tm < 1 || n < 1) return groups;
    for (int g0 = 0; g0 < n; g0 += G * Tm) groups.push_back(PromptGroup{g0, std::min(G, (n - g0 + Tm - 1) / Tm)});
    return groups;
}

/// The tokens of the chunk that starts at prompt index `i`: min(Tm, n - i), the chunk-major expression
/// (engine.cu's prefill_impl uses the same one for its conventional loop, so both paths see the same boundaries).
inline int prompt_chunk_tokens(int n, int Tm, int i) { return std::min(Tm, n - i); }

/// Bytes of one residual ring face: Tm rows of the kHc hyper-connection streams, F32 (64 KiB a row).
inline uint64_t prompt_ring_face_bytes(int Tm) {
    return uint64_t(Tm > 0 ? Tm : 0) * kHc * kEmbd * sizeof(float);
}

/// Bytes of a ring of `groups` faces.
inline uint64_t prompt_ring_bytes(int groups, int Tm) {
    return uint64_t(groups > 0 ? groups : 0) * prompt_ring_face_bytes(Tm);
}

/// The G to ask for out of `requested` chunks per group: the largest of requested, requested/2, requested/4, ...
/// whose ring still fits in `free_bytes` (0: not even one face).  Engine::open reaches the same G by halving after
/// a cudaMalloc the driver refused; this is that decision with the size test made explicit, and it is what the auto
/// mode of a later stage would call with cudaMemGetInfo's free bytes.
inline int prompt_ring_faces(int requested, uint64_t free_bytes, uint64_t face_bytes) {
    int g = requested < 0 ? 0 : requested;
    while (g > 0 && uint64_t(g) * face_bytes > free_bytes) g /= 2;
    return g;
}

}  // namespace strata::glm
