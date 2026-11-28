// Pure host/CUDA17 planner for pointer-state-keyed KDA decode CUDA graphs.
// Canonicalizes inactive snapshot buffers into 3 active-slot states so decode
// graphs can be keyed by (kda_slot, snap_bit) without runtime SetParams updates.
#pragma once

#include <array>
#include <cstddef>

namespace strata::glm::kda_graph {

constexpr int kSlots = 3;      // Canonical active buffer slot: 0, 1, 2
constexpr int kSnapModes = 2;  // 0: snapshot disabled, 1: snapshot enabled
constexpr int kKeyCount = kSlots * kSnapModes;  // Max 6 slots per (layer, T)

// Canonical buffer permutation per active slot:
//   kPerm[slot] = {active_buf, side_buf, side2_buf}
// Invariants:
//   - kPerm[slot][0] == slot
//   - kPerm[slot][1] < kPerm[slot][2]
//   - With 2 buffers (depth-1) or kept==1 only from slot 0, transitions close
//     within {0, 1}.
//   - With 1 buffer (no MTP), slot stays fixed at 0.
constexpr std::array<std::array<int, 3>, kSlots> kPerm = {{
    {{0, 1, 2}},
    {{1, 0, 2}},
    {{2, 0, 1}},
}};

constexpr int buffer_count(bool has_side, bool has_side2) noexcept {
    return has_side ? (has_side2 ? 3 : 2) : 1;
}

constexpr bool valid_slot(int slot, int n_bufs) noexcept {
    return n_bufs >= 1 && n_bufs <= kSlots && slot >= 0 && slot < n_bufs;
}

// Next canonical slot after rollback_to(kept, T) for n_bufs in {1, 2, 3}.
// kept == 1 promotes side_buf (kPerm[slot][1]);
// kept == 2 promotes side2_buf (kPerm[slot][2]).
// Out-of-range inputs leave slot unchanged.
constexpr int kda_next_slot_n(int slot, int kept, int n_bufs) noexcept {
    return (valid_slot(slot, n_bufs) && kept >= 1 && kept < n_bufs)
               ? kPerm[static_cast<std::size_t>(slot)][static_cast<std::size_t>(kept)]
               : slot;
}

// Convenience overload when MTP side buffer exists (2 buffers if !has_side2,
// 3 buffers if has_side2).
constexpr int kda_next_slot(int slot, int kept, bool has_side2) noexcept {
    return kda_next_slot_n(slot, kept, has_side2 ? 3 : 2);
}

// Whether a KDA decode segment writes any snapshot buffer at (snap, T, has_side).
// For a fixed Engine, has_side and has_side2 are immutable after open(), so for
// a fixed (layer, T) this single bit uniquely determines (sn, sn2).
constexpr bool snap_active(bool snap, int T, bool has_side) noexcept {
    return snap && T >= 2 && has_side;
}

// Key in [0, kKeyCount) for a KDA segment from (slot, snap_bit).
constexpr int kda_graph_key(int slot, bool snap_bit) noexcept {
    return (slot >= 0 && slot < kSlots) ? ((snap_bit ? kSlots : 0) + slot) : 0;
}

// Full segment cache key in [0, kKeyCount).
// Non-KDA segments (MLA prefix or bridge into MLA) always use key 0.
constexpr int segment_key(bool is_kda, int slot, bool snap, int T, bool has_side) noexcept {
    if (!is_kda) return 0;
    return kda_graph_key(slot, snap_active(snap, T, has_side));
}

// Strict 0/1 parser matching mtp_async::parse_01:
//   "0" -> 0, "1" -> 1, nullptr / "" / anything else -> -1.
inline int parse_01(const char* v) noexcept {
    if (!v || v[0] == '\0' || v[1] != '\0') return -1;
    return v[0] == '0' ? 0 : (v[0] == '1' ? 1 : -1);
}

enum class EnvParseStatus : int {
    UnsetOrEmpty = 0,  // nullptr or "" -> default OFF (false)
    ExplicitOff  = 1,  // "0" -> OFF (false)
    ExplicitOn   = 2,  // "1" -> ON (true)
    Invalid      = -1, // non-empty invalid value -> reject startup
};

// Classifies the raw value returned by sparsion::getenv_prefixed("STRATA_GLM_KDA_GRAPH_KEYED").
// Note: on POSIX, if a higher-precedence alias (SEIDAN_ or SPARSION_) is set to "",
// getenv_prefixed returns "" without falling through, which resolves here to OFF.
inline EnvParseStatus classify_kda_graph_keyed_env(const char* v) noexcept {
    if (!v || v[0] == '\0') return EnvParseStatus::UnsetOrEmpty;
    const int b = parse_01(v);
    if (b == 0) return EnvParseStatus::ExplicitOff;
    if (b == 1) return EnvParseStatus::ExplicitOn;
    return EnvParseStatus::Invalid;
}

// Parses STRATA_GLM_KDA_GRAPH_KEYED.
// Unset (nullptr) or empty ("") -> enabled=false, returns true.
// "0" -> enabled=false, returns true.
// "1" -> enabled=true, returns true.
// Any other non-empty string -> enabled=false, returns false (reject).
inline bool parse_kda_graph_keyed_env(const char* v, bool& enabled) noexcept {
    const EnvParseStatus st = classify_kda_graph_keyed_env(v);
    if (st == EnvParseStatus::Invalid) {
        enabled = false;
        return false;
    }
    enabled = (st == EnvParseStatus::ExplicitOn);
    return true;
}

// Final effective flag settled once at Engine::open: disabled when graphs are OFF.
constexpr bool effective_kda_graph_keyed(bool requested, bool graphs_on) noexcept {
    return requested && graphs_on;
}

}  // namespace strata::glm::kda_graph
