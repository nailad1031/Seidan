// W8-COPYADV (GLMNEXT-26): the early router prefetch's host-side pieces, kept free of CUDA so a host test covers them.
//   STRATA_GLM_EARLY_PF="<kda copies>,<mla copies>[,<max rank 1..8>[,<spin us 0..5000>]]"   unset / "0,0": OFF
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::glm::early_pf {

struct Config {
    int kda = 0, mla = 0, rank = 8, spin_us = 250;
    bool on() const { return kda > 0 || mla > 0; }
};

/// GLMNEXT-26 W245 build 6a C2: a MoE layer's early-copy budget (its kind's: KDA or MLA).  A layer whose budget is 0
/// runs no early router at all (no es branch in its prefix graph, no early_issue wait): before build 6a every MoE layer
/// ran it while early-pf was on and early_issue threw a 0-budget layer's packet away after the spin.
constexpr int layer_budget(const Config& c, bool is_kda) noexcept { return is_kda ? c.kda : c.mla; }
constexpr bool layer_active(const Config& c, bool is_kda) noexcept { return layer_budget(c, is_kda) > 0; }

/// false: malformed (the engine refuses to open).  max_copies bounds kda / mla, experts_used bounds rank.
inline bool parse(const char* v, Config& c, int max_copies, int experts_used) {
    if (!v || !*v) return false;
    int f[4] = {0, 0, experts_used, 250}, n = 0, digits = 0;
    for (const char* p = v;; ++p) {               // digits and commas only, no empty field, at most 6 digits a field
        if (*p == ',' || !*p) {
            if (digits == 0 || n == 4) return false;
            ++n;
            digits = 0;
            if (!*p) break;
            if (n == 4) return false;
            f[n] = 0;
        } else if (*p >= '0' && *p <= '9' && digits < 6) {
            f[n] = f[n] * 10 + (*p - '0');
            ++digits;
        } else {
            return false;
        }
    }
    if (n < 2) return false;
    Config r;
    r.kda = f[0]; r.mla = f[1]; r.rank = f[2]; r.spin_us = f[3];
    if (r.kda > max_copies || r.mla > max_copies) return false;
    if (r.rank < 1 || r.rank > experts_used || r.spin_us > 5000) return false;
    c = r;
    return true;
}

/// The predicted experts of a pass (ids [T][used], each token's row in the router's rank order), unique, ordered:
/// predicted for more tokens first, then the better (smaller) rank, then first seen.  Ranks >= rank are ignored, ids
/// outside [0, n_experts) too.  Returns the count written to out (capacity T * used).
inline int candidates(const int32_t* ids, int T, int used, int rank, int n_experts, int* out) {
    constexpr int kCap = 64;
    int cand[kCap], cnt[kCap], best[kCap], nc = 0;
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < rank && r < used; ++r) {
            const int e = ids[t * used + r];
            if (e < 0 || e >= n_experts) continue;
            int k = 0;
            while (k < nc && cand[k] != e) ++k;
            if (k == nc) {
                if (nc == kCap) continue;
                cand[nc] = e; cnt[nc] = 0; best[nc++] = r;
            }
            ++cnt[k];
            best[k] = std::min(best[k], r);
        }
    int ord[kCap];
    for (int k = 0; k < nc; ++k) ord[k] = k;
    std::stable_sort(ord, ord + nc, [&](int a, int b) { return cnt[a] != cnt[b] ? cnt[a] > cnt[b] : best[a] < best[b]; });
    for (int k = 0; k < nc; ++k) out[k] = cand[ord[k]];
    return nc;
}

}  // namespace strata::glm::early_pf
