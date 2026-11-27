// GLMNEXT-26 W247 build 6b C3 (opt-in, default OFF): STRATA_GLM_BRIDGE_GRAPH=0|1 runs decode_finish(il) and
// decode_prefix(il + 1) of two consecutive MoE layers as one CUDA graph ("bridge").  Pure host, no CUDA.
#pragma once

namespace strata::glm::bridge_graph {

/// True iff the transition il -> il + 1 of a graph decode pass of T tokens runs as one bridge graph: both layers MoE,
/// il + 1 inside the trunk, 1 <= T <= k_dec_t (the decode graphs' T range) and no batch-prefetch sweep.  GLM-5.3-Flash
/// (45 trunk layers, L0..L2 dense): the 41 transitions L3->L4 .. L43->L44.
constexpr bool pair_eligible(bool bridge_on, int il, int n_layers, bool cur_is_moe, bool next_is_moe, int T, int k_dec_t,
                             bool sweep) noexcept {
    return bridge_on && cur_is_moe && next_is_moe && il >= 0 && il + 1 < n_layers && T >= 1 && T <= k_dec_t && !sweep;
}

}  // namespace strata::glm::bridge_graph
