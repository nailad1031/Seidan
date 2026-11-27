#pragma once
// GLM53FLASH-125: decode "hit-first" expert phases (host only, no CUDA).
//
// The decode experts graph used to make one grouped call after one wait on x_ev (the last miss copy), so the cached
// experts (hits) waited for the copies of the misses.  With hit_first the 5090 groups are split into self-contained
// phase tables (each a DevTab with entry indices from 0):
//   H (phase 0): the hits (incl. used prefetches), no wait;
//   A (phase 1): hf 1 = every miss after one wait on x_ev; hf 2 = every miss but the last, after a wait on x_ev_a
//                (recorded on xs just before the last miss copy);
//   B (phase 2, hf 2 only): the last miss, one group of at most T entries, after the wait on x_ev.
// Each group goes to exactly one phase with its entries in today's order, the miss copies (and lru_take) keep the gexp
// order, so every parts[t*8+r] is written once by the same per-entry computation and the combine (rank order or slot
// order, in the finish graph after all phases) is unchanged: bitwise equal outputs.
#include <cstdint>

namespace strata::glm {

constexpr int kHitFirstPhases = 3;                        // H, A, B

/// "0" / "1" / "2" -> the mode; anything else is refused (-1).
inline int parse_hit_first(const char* v) {
    if (!v || !v[0] || v[1]) return -1;
    return v[0] >= '0' && v[0] <= '2' ? v[0] - '0' : -1;
}

/// The phase of a 5090 group: hit -> H; miss k of n (k in the gexp order) -> A, or B for the last one in mode 2.
inline int hit_first_phase(int hf, bool hit, int miss_rank, int n_miss) {
    if (hit) return 0;
    return hf == 2 && miss_rank == n_miss - 1 ? 2 : 1;
}

/// The capacity a phase's grouped call is launched with (fixed in the captured graph): B holds one expert, and one
/// expert is chosen at most once per token, so at most T entries.
inline void hit_first_caps(int phase, int T, int experts_used, int& cap_groups, int& cap_entries) {
    if (phase == 2) { cap_groups = 1; cap_entries = T; }
    else cap_groups = cap_entries = T * experts_used;
}

/// Fills the per-phase tables (Tab has grp_ptr[], grp_start[], ent_dst[], ent_tok[], n_groups: engine.cu's DevTab).
template <class Tab>
struct HitFirstTables {
    Tab* tab;                                             // [kHitFirstPhases]
    int n_ent[kHitFirstPhases] = {};
    int experts_used;
    HitFirstTables(Tab* t, int eu) : tab(t), experts_used(eu) {
        for (int p = 0; p < kHitFirstPhases; ++p) { tab[p].n_groups = 0; tab[p].grp_start[0] = 0; }
    }
    /// one group (its entries i = t * experts_used + r in today's order) into phase p
    void add(int p, unsigned long long ptr, const int* ent, int cnt) {
        Tab& t = tab[p];
        t.grp_ptr[t.n_groups] = ptr;
        t.grp_start[t.n_groups] = n_ent[p];
        for (int k = 0; k < cnt; ++k) {
            t.ent_dst[n_ent[p]] = ent[k];
            t.ent_tok[n_ent[p]++] = ent[k] / experts_used;
        }
        t.grp_start[++t.n_groups] = n_ent[p];
    }
    /// the B phase's capacity (1 group, <= T entries) holds: the grouped call would drop anything beyond it
    bool caps_ok(int T) const {
        int cg, ce;
        for (int p = 0; p < kHitFirstPhases; ++p) {
            hit_first_caps(p, T, experts_used, cg, ce);
            if (tab[p].n_groups > cg || n_ent[p] > ce) return false;
        }
        return true;
    }
};

}  // namespace strata::glm
