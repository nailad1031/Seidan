#pragma once
// GLMNEXT-26 W226 C1-a (opt-in --mtp-async-h2d): the host-side plan of one NextN draft row's MoE (8 routes), shared by
// engine.cu (mtp_moe_cached_async) and its CPU test (mtp_async_plan_test.cpp).  Header only, no CUDA.
//
// The routes are split into the hits (launched first, without a wait) and the misses (each launched after the copy of
// its expert).  A miss whose expert already missed earlier in the same row shares that copy (the old path found it as
// a hit of this call's copy).  Every route is in exactly one of the two lists, each list in ascending route order.

#include <cstdint>

namespace strata::glm::mtp_async {

constexpr int kRoutes = 8;

// W226 M5: the only condition for the async path (FT == 1 means one chunk of one row).  Every other case keeps
// mtp_moe_cached and the shared FFN at its old place.
constexpr bool applies(bool want, int ft, bool mtp_cached, bool async_on) noexcept {
    return want && ft == 1 && mtp_cached && async_on;
}

// GLMNEXT-26 W234 build 4 C1-b (opt-in --mtp-draft-graph): the split draft graphs' entry condition in mtp_forward.
// The FFN row count is mtp_forward's (f0 = T - 1 unless mtp_all_ffn without vision_last), and it must be the async
// path's one row; T = 1..3 from m_hin (Draft-1) or m_d2 (Draft-2); never the host pick, image rows or a route dump.
constexpr bool split_applies(bool split_on, bool want, int T, bool all_ffn, bool vision_last, bool mtp_cached,
                             bool async_on, bool draft_cpu, bool have_pick, bool h_is_draft_row, bool image_rows,
                             bool route_dump) noexcept {
    const int f0 = want && (!all_ffn || vision_last) ? T - 1 : 0;
    return split_on && applies(want, T - f0, mtp_cached, async_on) && !draft_cpu && have_pick && T >= 1 && T <= 3 &&
           h_is_draft_row && !image_rows && !route_dump;
}
// mtp_prefix_graph[split_prefix_row(h == m_d2)][split_t_index(T)], mtp_tail_graph[split_t_index(T)]
constexpr int split_prefix_row(bool h_is_d2) noexcept { return h_is_d2 ? 1 : 0; }
constexpr int split_t_index(int T) noexcept { return T - 1; }

// W234 environment values: "0" / "1" -> 0 / 1, anything else (empty excluded by the callers) -> -1
inline int parse_01(const char* v) noexcept {
    if (!v || v[0] == '\0' || v[1] != '\0') return -1;
    return v[0] == '0' ? 0 : v[0] == '1' ? 1 : -1;
}
// STRATA_GLM_MTP_PICK_US (W233 M4): decimal digits only, 0..50000 -> the value, else -1
constexpr int kPickUsMax = 50000;
inline int parse_pick_us(const char* v) noexcept {
    if (!v || !*v) return -1;
    long n = 0;
    for (const char* c = v; *c; ++c) {
        if (*c < '0' || *c > '9') return -1;
        n = n * 10 + (*c - '0');
        if (n > kPickUsMax) return -1;
    }
    return (int) n;
}

struct Plan {
    int n_hits = 0, n_miss = 0, n_copies = 0;
    int32_t hit_r[kRoutes] = {};   // routes found in the cache
    int32_t miss_r[kRoutes] = {};  // routes whose expert is copied in this call
    int miss_dup[kRoutes] = {};    // -1: the first miss of its expert (one reservation + copy); else the earlier miss
    int miss_copy[kRoutes] = {};   // the copy (event) index miss m's launch waits for
};

// ids[i]: route i's expert; hit[i]: found READY in the byte cache (after W157 insurance 1).
inline Plan plan(const int32_t ids[kRoutes], const bool hit[kRoutes]) noexcept {
    Plan p;
    for (int i = 0; i < kRoutes; ++i) {
        if (hit[i]) { p.hit_r[p.n_hits++] = i; continue; }
        const int m = p.n_miss++;
        p.miss_r[m] = i;
        p.miss_dup[m] = -1;
        for (int q = 0; q < m; ++q)
            if (ids[p.miss_r[q]] == ids[i]) { p.miss_dup[m] = q; break; }
        p.miss_copy[m] = p.miss_dup[m] < 0 ? p.n_copies++ : p.miss_copy[p.miss_dup[m]];
    }
    return p;
}

} // namespace strata::glm::mtp_async
