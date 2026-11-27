// W14-MISSSKIP (opt-in STRATA_GLM_MISS_SKIP_RANK, output changes): the host rule that picks which decode misses leave
// the computation, and every entry's weight scale. Header-only, no CUDA (host test: src/glm/miss_skip_test.cpp).
#pragma once
#include <cstdint>

namespace strata::glm::missskip {

/// Entries i = t * ku + r (row t, slot r) of one decode MoE call. miss[i]: the expert is in neither the 5090 cache nor
/// the V100 (it would be copied). An entry is eligible when it is a miss and its row ranks it k-th or lower by weight
/// (1 = the largest; equal weights: the lower slot ranks higher). An expert is skipped only when every entry that
/// selected it in this call is eligible (else it is copied anyway and kept everywhere). scale[i]: 0 for a skipped entry;
/// for the rest 1, or with renorm the row's (sum of all weights) / (sum of kept weights). Returns the skipped entries;
/// adds the skipped and the total weight to *skipped_w / *total_w.
inline int plan(int ne, int ku, const int32_t* ids, const float* w, const bool* miss, int k, bool renorm, bool* skip,
                float* scale, double* skipped_w, double* total_w) {
    bool elig[64] = {};
    int n = 0;
    for (int i = 0; i < ne; ++i) {
        skip[i] = false;
        if (!miss[i]) continue;
        const int t0 = i / ku * ku;
        int rank = 1;
        for (int j = t0; j < t0 + ku; ++j)
            if (w[j] > w[i] || (w[j] == w[i] && j < i)) ++rank;
        elig[i] = rank >= k;
    }
    for (int i = 0; i < ne; ++i) {
        if (!elig[i]) continue;
        bool all = true;
        for (int j = 0; j < ne; ++j)
            if (ids[j] == ids[i] && !elig[j]) all = false;
        skip[i] = all;
    }
    for (int t = 0; t * ku < ne; ++t) {
        double tot = 0, kept = 0;
        for (int r = 0; r < ku; ++r) {
            const int i = t * ku + r;
            tot += w[i];
            if (!skip[i]) kept += w[i];
            else { ++n; *skipped_w += w[i]; }
        }
        *total_w += tot;
        const float f = renorm && kept > 0 ? (float) (tot / kept) : 1.0f;
        for (int r = 0; r < ku; ++r) {
            const int i = t * ku + r;
            scale[i] = skip[i] ? 0.0f : f;
        }
    }
    return n;
}

}  // namespace strata::glm::missskip
