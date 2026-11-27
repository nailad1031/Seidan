// Host only: no CUDA headers, libraries, contexts, model weights or arena.
//
// GLM53FLASH-125 decode hit_first: the phase tables (H / A / B) must hold exactly the groups of today's one table, each
// entry once, with the same group contents and entry order, the misses in today's gexp order (lru_take and the copies
// keep it), and B within its capacity (1 group, <= T entries).  Then every parts[t*8+r] is written once by the same
// per-entry computation and the combine sees the same values in the same order.  The engine's moe_block fills its tables
// with the same HitFirstTables / hit_first_phase calls; the grouping loop below is moe_block's (ids, remote -> gexp).
#include "strata/glm/hit_first.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::glm;

namespace {

void check(bool ok, const std::string& what) { if (!ok) throw std::runtime_error(what); }

constexpr int kEU = 8, kDecT = 4, kDecE = kDecT * kEU, kExperts = 256;

struct Tab {                                              // engine.cu's DevTab
    unsigned long long grp_ptr[kDecE];
    int32_t grp_start[kDecE + 1];
    int32_t ent_dst[kDecE];
    int32_t ent_tok[kDecE];
    int32_t n_groups;
};

/// what one grouped call writes: parts[ent_dst] from (expert blob, token, the row), independent of g / e / cap
void run_call(const Tab& t, int cap_groups, int cap_entries, std::vector<float>& parts, std::vector<int>& writes) {
    check(t.n_groups <= cap_groups, "groups beyond the cap");
    for (int g = 0; g < t.n_groups; ++g)
        for (int e = t.grp_start[g]; e < t.grp_start[g + 1]; ++e) {
            check(e < cap_entries, "entry beyond the cap");
            const int i = t.ent_dst[e];
            const float v = (float) ((t.grp_ptr[g] * 2654435761ull + (unsigned long long) t.ent_tok[e] * 40503ull) %
                                     1000003ull) * 1e-3f + 0.25f;
            parts[(size_t) i] = v;
            ++writes[(size_t) i];
        }
}

/// the rank combine's order (a fixed permutation of the 8 slots per token) with FMA, as moe_chain.cuh's finish_column
std::vector<uint32_t> combine(const std::vector<float>& parts, const std::vector<float>& w, int T, const int* rank) {
    std::vector<uint32_t> out((size_t) T);
    for (int t = 0; t < T; ++t) {
        float sum = 0.0f;
        for (int k = 0; k < kEU; ++k) { const int sl = t * kEU + rank[k]; sum = std::fma(parts[(size_t) sl], w[(size_t) sl], sum); }
        std::memcpy(&out[(size_t) t], &sum, 4);
    }
    return out;
}

struct Case {
    int T;
    std::vector<int> ids;                                 // T * 8
    std::vector<bool> remote;                             // V100 entries
    std::vector<bool> cached;                             // per expert
};

int run_case(const Case& c, int hf) {
    const int T = c.T, NE = T * kEU;
    // moe_block: group the 5090 entries by expert in first-seen order
    int ng = 0, gexp[kDecE], gcnt[kDecE], gent[kDecE][kDecT];
    for (int i = 0; i < NE; ++i) {
        if (c.remote[(size_t) i]) continue;
        int g = 0;
        while (g < ng && gexp[g] != c.ids[(size_t) i]) ++g;
        if (g == ng) { gexp[ng] = c.ids[(size_t) i]; gcnt[ng++] = 0; }
        check(gcnt[g] < kDecT, "an expert chosen twice by one token");
        gent[g][gcnt[g]++] = i;
    }
    auto ptr_of = [](int e) { return 0x10000ull + (unsigned long long) e * 0x1000ull; };
    // today's one table (add_group) and the phase tables, filled in the same loop as moe_block
    Tab old{};
    int n_groups = 0, n_ent = 0;
    old.grp_start[0] = 0;
    Tab ph[kHitFirstPhases];
    std::memset(ph, 0xab, sizeof(ph));                    // the engine's mapped table holds the previous layer's values
    HitFirstTables<Tab> hft(ph, kEU);
    int misses = 0;
    for (int g = 0; g < ng; ++g) misses += !c.cached[(size_t) gexp[g]];
    std::vector<int> take_order, take_order_old;
    int dma = 0;
    for (int g = 0; g < ng; ++g) {
        const int e = gexp[g];
        old.grp_ptr[n_groups] = ptr_of(e);
        old.grp_start[n_groups] = n_ent;
        for (int k = 0; k < gcnt[g]; ++k) { old.ent_dst[n_ent] = gent[g][k]; old.ent_tok[n_ent++] = gent[g][k] / kEU; }
        old.grp_start[++n_groups] = n_ent;
        if (c.cached[(size_t) e]) {
            if (hf) hft.add(0, ptr_of(e), gent[g], gcnt[g]);
        } else {
            take_order_old.push_back(e);
            if (hf) hft.add(hit_first_phase(hf, false, dma, misses), ptr_of(e), gent[g], gcnt[g]);
            take_order.push_back(e);
            ++dma;
        }
    }
    old.n_groups = n_groups;
    if (!hf) return 0;
    check(take_order == take_order_old, "the miss order changed");
    check(hft.caps_ok(T), "a phase exceeds its capacity");
    // (e) self-contained tables: grp_start from 0, monotone, closed by the entry count
    for (int p = 0; p < kHitFirstPhases; ++p) {
        check(ph[p].grp_start[0] == 0, "grp_start[0]");
        for (int g = 0; g < ph[p].n_groups; ++g) check(ph[p].grp_start[g] < ph[p].grp_start[g + 1], "grp_start monotone");
        check(ph[p].grp_start[ph[p].n_groups] == hft.n_ent[p], "grp_start closed");
    }
    check(hf == 2 || ph[2].n_groups == 0, "B used in mode 1");
    check(ph[2].n_groups <= 1 && hft.n_ent[2] <= T, "B holds more than one group / T entries");
    if (hf == 2 && misses > 0) check(ph[2].n_groups == 1 && ph[2].grp_ptr[0] == ptr_of(take_order.back()), "B is not the last miss");
    // (d) the misses in A then B are the gexp order; the hits in H too
    std::vector<int> a_b, h;
    for (int p = 1; p <= 2; ++p)
        for (int g = 0; g < ph[p].n_groups; ++g) a_b.push_back((int) ((ph[p].grp_ptr[g] - 0x10000ull) / 0x1000ull));
    check(a_b == take_order, "A + B differ from the copy order");
    for (int g = 0; g < ph[0].n_groups; ++g) h.push_back((int) ((ph[0].grp_ptr[g] - 0x10000ull) / 0x1000ull));
    std::vector<int> h_old;
    for (int g = 0; g < ng; ++g) if (c.cached[(size_t) gexp[g]]) h_old.push_back(gexp[g]);
    check(h == h_old, "H differs from the hits in gexp order");
    // (b) every group of the old table, same entries in the same order, in exactly one phase
    int found = 0;
    for (int g = 0; g < old.n_groups; ++g) {
        int hits = 0;
        for (int p = 0; p < kHitFirstPhases; ++p)
            for (int q = 0; q < ph[p].n_groups; ++q) {
                if (ph[p].grp_ptr[q] != old.grp_ptr[g]) continue;
                ++hits;
                const int n0 = old.grp_start[g + 1] - old.grp_start[g], n1 = ph[p].grp_start[q + 1] - ph[p].grp_start[q];
                check(n0 == n1, "group size");
                for (int k = 0; k < n0; ++k) {
                    check(old.ent_dst[old.grp_start[g] + k] == ph[p].ent_dst[ph[p].grp_start[q] + k], "ent_dst");
                    check(old.ent_tok[old.grp_start[g] + k] == ph[p].ent_tok[ph[p].grp_start[q] + k], "ent_tok");
                }
            }
        check(hits == 1, "a group in no phase or in two");
        ++found;
    }
    int ph_groups = 0;
    for (int p = 0; p < kHitFirstPhases; ++p) ph_groups += ph[p].n_groups;
    check(ph_groups == found, "a phase holds a group the old table does not");
    // (a) each 5090 entry written exactly once, V100 entries never; parts and the combine bitwise equal
    std::vector<float> p_old((size_t) NE, -7.0f), p_new((size_t) NE, -7.0f), w((size_t) NE);
    std::vector<int> wr_old((size_t) NE, 0), wr_new((size_t) NE, 0);
    for (int i = 0; i < NE; ++i) w[(size_t) i] = 0.03125f * (float) ((i * 7) % 13 + 1);
    run_call(old, NE, NE, p_old, wr_old);
    for (int p = 0; p < kHitFirstPhases; ++p) {
        int cg = 0, ce = 0;
        hit_first_caps(p, T, kEU, cg, ce);
        if (hf == 1 && p == 2) continue;                  // mode 1 captures no B call
        run_call(ph[p], cg, ce, p_new, wr_new);
    }
    for (int i = 0; i < NE; ++i) {
        check(wr_new[(size_t) i] == (c.remote[(size_t) i] ? 0 : 1), "an entry written " + std::to_string(wr_new[(size_t) i]) + " times");
        check(wr_old[(size_t) i] == wr_new[(size_t) i], "write counts differ");
    }
    check(std::memcmp(p_old.data(), p_new.data(), (size_t) NE * sizeof(float)) == 0, "parts differ");
    const int rank[kEU] = {3, 0, 7, 1, 5, 2, 6, 4};
    check(combine(p_old, w, T, rank) == combine(p_new, w, T, rank), "combine differs");
    return 1;
}

}  // namespace

int main() {
    try {
        check(parse_hit_first("0") == 0 && parse_hit_first("1") == 1 && parse_hit_first("2") == 2, "parse");
        check(parse_hit_first("3") == -1 && parse_hit_first("") == -1 && parse_hit_first("12") == -1 &&
              parse_hit_first(nullptr) == -1 && parse_hit_first("x") == -1, "parse refuses");
        int cg = 0, ce = 0;
        hit_first_caps(2, 3, kEU, cg, ce);
        check(cg == 1 && ce == 3, "B caps");
        hit_first_caps(1, 3, kEU, cg, ce);
        check(cg == 24 && ce == 24, "A caps");
        check(hit_first_phase(2, true, 0, 0) == 0 && hit_first_phase(1, false, 2, 3) == 1 &&
              hit_first_phase(2, false, 1, 3) == 1 && hit_first_phase(2, false, 2, 3) == 2 &&
              hit_first_phase(2, false, 0, 1) == 2, "phase");
        std::mt19937 rng(20261019u);
        int checked = 0, empty_h = 0, empty_a = 0, no_miss = 0, all_remote = 0;
        for (int it = 0; it < 20000; ++it) {
            Case c;
            c.T = 1 + (int) (rng() % kDecT);              // T = 1, MTP verifies of 1-3 drafts (T = 2..4)
            const int NE = c.T * kEU;
            // a narrow pool makes the verify rows share experts (multi-entry groups)
            const int pool = 8 + (int) (rng() % 64);
            for (int t = 0; t < c.T; ++t) {
                std::vector<int> row;
                while ((int) row.size() < kEU) {
                    const int e = (int) (rng() % (unsigned) pool) * (kExperts / 72);
                    bool dup = false;
                    for (int x : row) dup |= x == e;
                    if (!dup) row.push_back(e);
                }
                for (int x : row) c.ids.push_back(x);
            }
            const int mode = (int) (rng() % 5);           // hit ratio patterns, incl. all hits and all misses
            c.cached.resize(kExperts);
            for (int e = 0; e < kExperts; ++e)
                c.cached[(size_t) e] = mode == 0 ? true : mode == 1 ? false : (int) (rng() % 4) < mode - 1;
            const int vmode = (int) (rng() % 4);          // V100: none, some, all
            c.remote.resize((size_t) NE);
            for (int i = 0; i < NE; ++i) c.remote[(size_t) i] = vmode == 3 ? true : vmode == 0 ? false : rng() % 3 == 0;
            run_case(c, 0);
            for (int hf = 1; hf <= 2; ++hf) checked += run_case(c, hf);
            bool any_hit = false, any_miss = false, any_local = false;
            for (int i = 0; i < NE; ++i)
                if (!c.remote[(size_t) i]) {
                    any_local = true;
                    (c.cached[(size_t) c.ids[(size_t) i]] ? any_hit : any_miss) = true;
                }
            empty_h += !any_hit; empty_a += !any_miss; no_miss += any_hit && !any_miss; all_remote += !any_local;
        }
        check(empty_h > 100 && empty_a > 100 && no_miss > 100 && all_remote > 100, "the random cases miss a pattern");
        std::printf("hit_first tables: %d cases (modes 1 / 2) ok; no hit %d, no miss %d, all V100 %d\n", checked, empty_h,
                    empty_a, all_remote);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
