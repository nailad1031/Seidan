// Host unit test for KDA pointer-state-keyed decode graph planning and env parsing.
// Pure C++17, no CUDA, no model.
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#include "strata/glm/kda_graph_plan.hpp"
#include "mtp_async_plan.hpp"
#include "sparsion_env.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <queue>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace kg = strata::glm::kda_graph;
namespace ma = strata::glm::mtp_async;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

void set_single_env(const char* key, const char* val) {
#ifdef _WIN32
    _putenv_s(key, val ? val : "");
#else
    if (val) setenv(key, val, 1);
    else unsetenv(key);
#endif
}

// Verify compile-time invariants of kPerm, kda_next_slot, kda_graph_key, segment_key.
void test_constexpr_invariants() {
    static_assert(kg::kSlots == 3, "3 canonical slots");
    static_assert(kg::kSnapModes == 2, "2 snap modes");
    static_assert(kg::kKeyCount == 6, "6 keys per (layer, T)");
    static_assert(kg::kPerm[0][0] == 0 && kg::kPerm[0][1] == 1 && kg::kPerm[0][2] == 2, "slot 0");
    static_assert(kg::kPerm[1][0] == 1 && kg::kPerm[1][1] == 0 && kg::kPerm[1][2] == 2, "slot 1");
    static_assert(kg::kPerm[2][0] == 2 && kg::kPerm[2][1] == 0 && kg::kPerm[2][2] == 1, "slot 2");
    static_assert(kg::kPerm[0][1] < kg::kPerm[0][2], "slot 0 inactive ascending");
    static_assert(kg::kPerm[1][1] < kg::kPerm[1][2], "slot 1 inactive ascending");
    static_assert(kg::kPerm[2][1] < kg::kPerm[2][2], "slot 2 inactive ascending");

    static_assert(kg::buffer_count(false, false) == 1, "no MTP = 1 buf");
    static_assert(kg::buffer_count(false, true) == 1, "no side = 1 buf");
    static_assert(kg::buffer_count(true, false) == 2, "depth-1 = 2 bufs");
    static_assert(kg::buffer_count(true, true) == 3, "depth-2 = 3 bufs");

    static_assert(kg::kda_next_slot_n(0, 1, 1) == 0, "1-buf fixed at 0");
    static_assert(kg::kda_next_slot(0, 1, false) == 1, "2-buf 0->1");
    static_assert(kg::kda_next_slot(1, 1, false) == 0, "2-buf 1->0");
    static_assert(kg::kda_next_slot(0, 2, false) == 0, "2-buf kept=2 noop");
    static_assert(kg::kda_next_slot(0, 1, true) == 1, "3-buf 0 kept=1 -> 1");
    static_assert(kg::kda_next_slot(0, 2, true) == 2, "3-buf 0 kept=2 -> 2");
    static_assert(kg::kda_next_slot(1, 1, true) == 0, "3-buf 1 kept=1 -> 0");
    static_assert(kg::kda_next_slot(1, 2, true) == 2, "3-buf 1 kept=2 -> 2");
    static_assert(kg::kda_next_slot(2, 1, true) == 0, "3-buf 2 kept=1 -> 0");
    static_assert(kg::kda_next_slot(2, 2, true) == 1, "3-buf 2 kept=2 -> 1");

    static_assert(kg::kda_graph_key(0, false) == 0, "key(0,0)");
    static_assert(kg::kda_graph_key(2, false) == 2, "key(2,0)");
    static_assert(kg::kda_graph_key(0, true) == 3, "key(0,1)");
    static_assert(kg::kda_graph_key(2, true) == 5, "key(2,1)");
    static_assert(kg::segment_key(false, 2, true, 3, true) == 0, "non-KDA always 0");
    static_assert(kg::segment_key(true, 2, true, 1, true) == 2, "T=1 ignores snap");
    static_assert(kg::segment_key(true, 2, false, 3, true) == 2, "snap=0 in [0,3)");
    static_assert(kg::segment_key(true, 2, true, 3, true) == 5, "snap=1 in [3,6)");
    static_assert(kg::effective_kda_graph_keyed(true, true), "effective ON");
    static_assert(!kg::effective_kda_graph_keyed(true, false), "effective OFF when graphs=0");
    static_assert(!kg::effective_kda_graph_keyed(false, true), "effective OFF when req=0");

    // Out-of-bounds safety checks at runtime.
    check(kg::kda_next_slot_n(-1, 1, 3) == -1, "oob negative slot leaves unchanged");
    check(kg::kda_next_slot_n(3, 1, 3) == 3, "oob slot>=n_bufs leaves unchanged");
    check(kg::kda_next_slot_n(0, 0, 3) == 0, "kept=0 leaves unchanged");
    check(kg::kda_next_slot_n(0, 3, 3) == 0, "kept>=n_bufs leaves unchanged");
    check(kg::kda_next_slot_n(2, 1, 2) == 2, "slot 2 invalid for 2-buf");
    check(kg::kda_graph_key(-1, true) == 0, "oob key negative");
    check(kg::kda_graph_key(3, true) == 0, "oob key >=3");
}

// Exhaustive BFS over reachable (legacy_perm, canonical_slot) pairs for n_bufs in {1, 2, 3}.
// Checks:
//   - Exact reachable pair counts: 1 / 2 / 18
//   - Exact valid rollback edge counts: 0 / 4 / 54
//   - On every valid rollback edge, logical active state and all 3 conv histories match
//     between legacy std::swap and canonical kPerm normalization.
//   - Confirms physical active buffer indices can legitimately differ while logical active
//     content matches.
void test_exhaustive_state_space() {
    struct CaseSpec {
        int n_bufs;
        int expected_pairs;
        int expected_edges;
    };
    const CaseSpec specs[] = {
        {1, 1, 0},
        {2, 2, 4},
        {3, 18, 54},
    };

    for (const CaseSpec& cs : specs) {
        using Perm = std::array<int, 3>;
        using PairState = std::pair<Perm, int>;  // (legacy_perm, canon_slot)

        Perm init_legacy = {0, cs.n_bufs >= 2 ? 1 : -1, cs.n_bufs >= 3 ? 2 : -1};
        const PairState start = {init_legacy, 0};

        std::set<PairState> visited;
        std::queue<PairState> q;
        visited.insert(start);
        q.push(start);

        int edge_count = 0;
        bool saw_physical_divergence = false;

        // Valid rollback events (T, kept) where kept < T and the promoted side buffer exists.
        struct RollbackEvent {
            int T;
            int kept;
        };
        std::vector<RollbackEvent> events;
        if (cs.n_bufs >= 2) {
            events.push_back({2, 1});
            events.push_back({3, 1});
        }
        if (cs.n_bufs >= 3) {
            events.push_back({3, 2});
        }

        while (!q.empty()) {
            const PairState cur = q.front();
            q.pop();
            const Perm& lp = cur.first;
            const int cslot = cur.second;
            const Perm cp = {
                kg::kPerm[static_cast<size_t>(cslot)][0],
                cs.n_bufs >= 2 ? kg::kPerm[static_cast<size_t>(cslot)][1] : -1,
                cs.n_bufs >= 3 ? kg::kPerm[static_cast<size_t>(cslot)][2] : -1,
            };

            if (lp[0] != cp[0]) saw_physical_divergence = true;

            for (const RollbackEvent& ev : events) {
                ++edge_count;

                // Simulate one verify pass of T tokens with snap=true from identical logical
                // active content (state = 1000, hist[k] = 2000 + k).
                // Token 1 snapshot -> logical (1001, 2001+k) written to side.
                // Token 2 snapshot -> logical (1002, 2002+k) written to side2 (if T==3 and has_side2).
                // End of T tokens  -> logical (1000+T, 2000+T+k) written to active.
                struct BufVal {
                    int state = -1;
                    std::array<int, 3> hist = {-1, -1, -1};
                };
                std::array<BufVal, 3> leg_bufs{};
                std::array<BufVal, 3> can_bufs{};

                auto write_verify = [&](std::array<BufVal, 3>& bufs, const Perm& p) {
                    const bool sn = ev.T >= 2 && p[1] >= 0;
                    const bool sn2 = ev.T >= 3 && p[2] >= 0;
                    bufs[static_cast<size_t>(p[0])] = {1000 + ev.T, {2000 + ev.T, 2010 + ev.T, 2020 + ev.T}};
                    if (sn)  bufs[static_cast<size_t>(p[1])] = {1001, {2001, 2011, 2021}};
                    if (sn2) bufs[static_cast<size_t>(p[2])] = {1002, {2002, 2012, 2022}};
                };
                write_verify(leg_bufs, lp);
                write_verify(can_bufs, cp);

                // Legacy rollback: std::swap(active, kept==1 ? side : side2)
                Perm next_lp = lp;
                if (ev.kept == 1 && next_lp[1] >= 0) std::swap(next_lp[0], next_lp[1]);
                else if (ev.kept == 2 && next_lp[2] >= 0) std::swap(next_lp[0], next_lp[2]);

                // Canonical rollback: kda_next_slot_n
                const int next_cslot = kg::kda_next_slot_n(cslot, ev.kept, cs.n_bufs);
                const Perm next_cp = {
                    kg::kPerm[static_cast<size_t>(next_cslot)][0],
                    cs.n_bufs >= 2 ? kg::kPerm[static_cast<size_t>(next_cslot)][1] : -1,
                    cs.n_bufs >= 3 ? kg::kPerm[static_cast<size_t>(next_cslot)][2] : -1,
                };

                // Check logical active state and all 3 conv histories match expected L_kept.
                const BufVal& la = leg_bufs[static_cast<size_t>(next_lp[0])];
                const BufVal& ca = can_bufs[static_cast<size_t>(next_cp[0])];
                const int exp_state = 1000 + ev.kept;
                check(la.state == exp_state && ca.state == exp_state, "exhaustive active state match");
                check(la.hist == ca.hist &&
                          ca.hist[0] == 2000 + ev.kept &&
                          ca.hist[1] == 2010 + ev.kept &&
                          ca.hist[2] == 2020 + ev.kept,
                      "exhaustive active hist[0..2] match");

                // Also verify convenience overload kda_next_slot agrees when n_bufs >= 2.
                if (cs.n_bufs >= 2) {
                    const int via_bool = kg::kda_next_slot(cslot, ev.kept, cs.n_bufs >= 3);
                    check(via_bool == next_cslot, "kda_next_slot agrees with kda_next_slot_n");
                }

                const PairState nxt = {next_lp, next_cslot};
                if (visited.insert(nxt).second) q.push(nxt);
            }
        }

        char msg[128];
        std::snprintf(msg, sizeof msg, "n_bufs=%d reachable pairs=%zu (expect %d), edges=%d (expect %d)",
                      cs.n_bufs, visited.size(), cs.expected_pairs, edge_count, cs.expected_edges);
        check(static_cast<int>(visited.size()) == cs.expected_pairs && edge_count == cs.expected_edges, msg);
        if (cs.n_bufs == 3) {
            check(saw_physical_divergence, "n_bufs=3 demonstrates physical index divergence with logical match");
        }
        std::printf("ok   %s\n", msg);
    }
}

// Verify {0, 1} closure from slot 0 under kept=1 only, and residual slot 2 recovery
// after switching a 3-buffer engine to depth-1 mode.
void test_closure_and_depth1_switch() {
    // From slot 0 with n_bufs=3, kept=1 only stays in {0, 1}.
    int slot = 0;
    std::set<int> seen;
    seen.insert(slot);
    for (int i = 0; i < 10; ++i) {
        slot = kg::kda_next_slot(slot, 1, true);
        seen.insert(slot);
    }
    check(seen.size() == 2 && seen.count(0) == 1 && seen.count(1) == 1 && seen.count(2) == 0,
          "kept=1 only from slot 0 closes in {0,1}");

    // Depth-2 reaches slot 2 via kept=2, then switches to depth-1 (has_side2 remains true).
    // Slot 2 stays valid until first kept=1 transitions 2 -> 0, then closes in {0, 1}.
    slot = 0;
    slot = kg::kda_next_slot(slot, 2, true);
    check(slot == 2, "depth-2 kept=2 reaches slot 2");
    // While in depth-1 on residual slot 2, T=2 snap=1 uses key 5 (distinct from T=2 snap=0 key 2).
    check(kg::segment_key(true, slot, false, 2, true) == 2, "residual slot 2 snap=0 key=2");
    check(kg::segment_key(true, slot, true, 2, true) == 5, "residual slot 2 snap=1 key=5");
    // First kept=1 on residual slot 2 promotes kPerm[2][1] = 0 -> slot 0.
    slot = kg::kda_next_slot(slot, 1, true);
    check(slot == 0, "residual slot 2 kept=1 transitions to slot 0");
    std::set<int> after_switch;
    after_switch.insert(slot);
    for (int i = 0; i < 8; ++i) {
        slot = kg::kda_next_slot(slot, 1, true);
        after_switch.insert(slot);
    }
    check(after_switch.size() == 2 && after_switch.count(0) == 1 && after_switch.count(1) == 1,
          "after 2->0 recovery, depth-1 closes in {0,1}");
}

// Verify key uniqueness across (slot, snap) and T=1..3 / is_kda / has_side matrix.
void test_key_uniqueness() {
    std::set<int> keys;
    for (int s = 0; s < kg::kSlots; ++s) {
        for (int snap = 0; snap < 2; ++snap) {
            const int k = kg::kda_graph_key(s, snap != 0);
            check(k >= 0 && k < kg::kKeyCount, "key in [0, 6)");
            check(keys.insert(k).second, "unique (slot, snap_bit) key");
        }
    }
    check(static_cast<int>(keys.size()) == kg::kKeyCount, "all 6 keys covered");

    for (int s = 0; s < kg::kSlots; ++s) {
        for (int T = 1; T <= 3; ++T) {
            for (int snap = 0; snap < 2; ++snap) {
                for (int hs = 0; hs < 2; ++hs) {
                    const int non_kda = kg::segment_key(false, s, snap != 0, T, hs != 0);
                    check(non_kda == 0, "non-KDA segment key always 0");

                    const int kda_k = kg::segment_key(true, s, snap != 0, T, hs != 0);
                    const bool want_sn = (snap != 0) && (T >= 2) && (hs != 0);
                    check(kda_k == (want_sn ? (s + 3) : s), "KDA segment_key exact formula");
                }
            }
            if (T >= 2) {
                // Same active slot must separate snap=0 and snap=1 when side buffer exists.
                const int k0 = kg::segment_key(true, s, false, T, true);
                const int k1 = kg::segment_key(true, s, true, T, true);
                check(k0 != k1 && k0 == s && k1 == s + 3, "same slot separates snap=0 vs snap=1");
            } else {
                const int k0 = kg::segment_key(true, s, false, 1, true);
                const int k1 = kg::segment_key(true, s, true, 1, true);
                check(k0 == s && k1 == s, "T=1 ignores snap");
            }
        }
    }
}

// Verify env parser semantics (raw parse_01 vs startup default, graphs OFF override,
// and SEIDAN_ > SPARSION_ > STRATA_GLM_ precedence).
void test_env_parser_and_precedence() {
    // Direct parse_01 matches mtp_async::parse_01 (rejects nullptr and "").
    check(kg::parse_01("0") == 0 && ma::parse_01("0") == 0, "parse_01 \"0\"");
    check(kg::parse_01("1") == 1 && ma::parse_01("1") == 1, "parse_01 \"1\"");
    check(kg::parse_01(nullptr) < 0 && ma::parse_01(nullptr) < 0, "parse_01 rejects nullptr");
    check(kg::parse_01("") < 0 && ma::parse_01("") < 0, "parse_01 rejects empty");

    // Startup env helper: nullptr and "" default to OFF (valid).
    bool enabled = true;
    check(kg::classify_kda_graph_keyed_env(nullptr) == kg::EnvParseStatus::UnsetOrEmpty, "classify nullptr");
    check(kg::parse_kda_graph_keyed_env(nullptr, enabled) && !enabled, "nullptr -> valid OFF");

    enabled = true;
    check(kg::classify_kda_graph_keyed_env("") == kg::EnvParseStatus::UnsetOrEmpty, "classify empty");
    check(kg::parse_kda_graph_keyed_env("", enabled) && !enabled, "empty -> valid OFF");

    enabled = true;
    check(kg::classify_kda_graph_keyed_env("0") == kg::EnvParseStatus::ExplicitOff, "classify \"0\"");
    check(kg::parse_kda_graph_keyed_env("0", enabled) && !enabled, "\"0\" -> valid OFF");

    enabled = false;
    check(kg::classify_kda_graph_keyed_env("1") == kg::EnvParseStatus::ExplicitOn, "classify \"1\"");
    check(kg::parse_kda_graph_keyed_env("1", enabled) && enabled, "\"1\" -> valid ON");

    const char* bad[] = {"2", "-1", "true", "false", "yes", "no", "on", "off", "01", "10", " 1", "1 ", "0 "};
    for (const char* b : bad) {
        check(kg::parse_01(b) < 0 && ma::parse_01(b) < 0, "parse_01 rejects invalid");
        enabled = true;
        check(kg::classify_kda_graph_keyed_env(b) == kg::EnvParseStatus::Invalid, "classify invalid");
        check(!kg::parse_kda_graph_keyed_env(b, enabled) && !enabled, "env parser rejects invalid");
    }

    // graphs == false forces OFF even when requested == true.
    check(!kg::effective_kda_graph_keyed(false, false), "req=0 graphs=0 -> OFF");
    check(!kg::effective_kda_graph_keyed(false, true), "req=0 graphs=1 -> OFF");
    check(!kg::effective_kda_graph_keyed(true, false), "req=1 graphs=0 -> forced OFF");
    check(kg::effective_kda_graph_keyed(true, true), "req=1 graphs=1 -> ON");

    // Save and test sparsion::getenv_prefixed precedence: SEIDAN_ > SPARSION_ > STRATA_GLM_.
    auto save_var = [](const char* k) -> std::pair<bool, std::string> {
        const char* v = std::getenv(k);
        return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string());
    };
    const auto old_seidan = save_var("SEIDAN_KDA_GRAPH_KEYED");
    const auto old_sparsion = save_var("SPARSION_KDA_GRAPH_KEYED");
    const auto old_strata = save_var("STRATA_GLM_KDA_GRAPH_KEYED");

    set_single_env("SEIDAN_KDA_GRAPH_KEYED", nullptr);
    set_single_env("SPARSION_KDA_GRAPH_KEYED", nullptr);
    set_single_env("STRATA_GLM_KDA_GRAPH_KEYED", nullptr);
    check(sparsion::getenv_prefixed("STRATA_GLM_KDA_GRAPH_KEYED") == nullptr, "unset -> nullptr");

    set_single_env("STRATA_GLM_KDA_GRAPH_KEYED", "1");
    {
        const char* v = sparsion::getenv_prefixed("STRATA_GLM_KDA_GRAPH_KEYED");
        check(v && std::strcmp(v, "1") == 0, "STRATA_GLM_ fallback works");
    }
    set_single_env("SPARSION_KDA_GRAPH_KEYED", "0");
    {
        const char* v = sparsion::getenv_prefixed("STRATA_GLM_KDA_GRAPH_KEYED");
        check(v && std::strcmp(v, "0") == 0, "SPARSION_ overrides STRATA_GLM_");
    }
    set_single_env("SEIDAN_KDA_GRAPH_KEYED", "1");
    {
        const char* v = sparsion::getenv_prefixed("STRATA_GLM_KDA_GRAPH_KEYED");
        check(v && std::strcmp(v, "1") == 0, "SEIDAN_ overrides SPARSION_ and STRATA_GLM_");
    }
    set_single_env("SEIDAN_KDA_GRAPH_KEYED", "bogus");
    {
        const char* v = sparsion::getenv_prefixed("STRATA_GLM_KDA_GRAPH_KEYED");
        bool en = true;
        check(v && !kg::parse_kda_graph_keyed_env(v, en) && !en, "invalid SEIDAN_ rejected");
    }

    // Restore original env vars.
    set_single_env("SEIDAN_KDA_GRAPH_KEYED", old_seidan.first ? old_seidan.second.c_str() : nullptr);
    set_single_env("SPARSION_KDA_GRAPH_KEYED", old_sparsion.first ? old_sparsion.second.c_str() : nullptr);
    set_single_env("STRATA_GLM_KDA_GRAPH_KEYED", old_strata.first ? old_strata.second.c_str() : nullptr);
}

// 45-layer (34 KDA + 11 MLA) stateful engine simulation verifying:
//   - Logical bit-exactness of active KDA state & hist[0..2] vs legacy std::swap oracle
//   - Separate instrumentation: kda_graph_updates == 0 even when orientation flips trigger
//     graph_updates > 0
//   - Exact simultaneous live_execs counts (484/607 verify-only, 688/811 with snap=0 T=2/3)
//     separated from cumulative_captures across rebuilds and clear_decode_graphs()
//   - restore_prompt_end() collecting ranges BEFORE reset_sequence() while kda_slot != 0
//   - Dynamic depth-1 toggle, short suffix snap=0/1 alternation on the same active slot,
//     and mid-layer failure (R, Rn) orientation flip recovery
void test_engine_simulation() {
    static constexpr int kLayers = 45;
    static constexpr int kNextNExecs = 7;

    struct SimLayer {
        bool kda = true;
        bool moe = false;
        // 3 physical buffers (state + 3 conv hist)
        uint64_t state_buf[3] = {0, 0, 0};
        uint64_t hist_buf[3][3] = {};
        int active = 0;
        int side = 1;
        int side2 = 2;
    };

    struct SimBound {
        bool live = false;
        int r_id = -1;
        int rn_id = -1;
        // Captured pointer indices (valid for keyed mode verification)
        int cap_active = -1;
        int cap_side = -1;
        int cap_side2 = -1;
        bool cap_sn = false;
        bool cap_sn2 = false;
        void clear() {
            live = false;
            r_id = rn_id = -1;
            cap_active = cap_side = cap_side2 = -1;
            cap_sn = cap_sn2 = false;
        }
    };

    struct SimDecodeGraphs {
        std::array<SimBound, kg::kKeyCount> prefix{};
        bool experts_live = false;
        bool finish_live = false;
        int finish_r = -1, finish_rn = -1;
        std::array<SimBound, kg::kKeyCount> bridge{};
        // Legacy single-slot KDA pointer tracking
        int legacy_prefix_active = -1, legacy_prefix_side = -1, legacy_prefix_side2 = -1;
        int legacy_bridge_active = -1, legacy_bridge_side = -1, legacy_bridge_side2 = -1;
        void clear_all() {
            for (auto& b : prefix) b.clear();
            experts_live = false;
            finish_live = false;
            finish_r = finish_rn = -1;
            for (auto& b : bridge) b.clear();
            legacy_prefix_active = legacy_prefix_side = legacy_prefix_side2 = -1;
            legacy_bridge_active = legacy_bridge_side = legacy_bridge_side2 = -1;
        }
    };

    struct SimEngine {
        bool keyed = false;
        bool bridge_on = false;
        int n_bufs = 3;
        bool depth2_on = true;
        int kda_slot = 0;
        int R = 0;
        int Rn = 1;
        std::array<SimLayer, kLayers> L{};
        std::array<std::array<SimDecodeGraphs, 3>, kLayers> graphs{};
        uint64_t graph_updates = 0;
        uint64_t kda_graph_updates = 0;
        uint64_t cumulative_captures = 0;
        std::set<std::tuple<int, int, int, int>> distinct_kda_keys;  // (is_bridge, il, T, key)

        void init(bool keyed_mode, bool bridge_mode, int bufs) {
            keyed = keyed_mode;
            bridge_on = bridge_mode;
            n_bufs = bufs;
            depth2_on = (bufs >= 3);
            kda_slot = 0;
            R = 0;
            Rn = 1;
            graph_updates = 0;
            kda_graph_updates = 0;
            cumulative_captures = 0;
            distinct_kda_keys.clear();
            for (int il = 0; il < kLayers; ++il) {
                SimLayer& l = L[static_cast<size_t>(il)];
                l.moe = (il >= 3);
                l.kda = !(l.moe && (il % 4 == 3));
                l.active = 0;
                l.side = bufs >= 2 ? 1 : -1;
                l.side2 = bufs >= 3 ? 2 : -1;
                for (int b = 0; b < 3; ++b) {
                    l.state_buf[b] = 0;
                    for (int k = 0; k < 3; ++k) l.hist_buf[b][k] = 0;
                }
                for (int t = 0; t < 3; ++t) graphs[static_cast<size_t>(il)][static_cast<size_t>(t)].clear_all();
            }
        }

        static uint64_t mix_token(uint64_t prev, uint64_t layer, uint64_t tok, uint64_t salt) {
            uint64_t x = prev ^ (tok * 0x9E3779B97F4A7C15ULL) ^ (layer * 0xBF58476D1CE4E5B9ULL) ^ salt;
            x ^= x >> 30;
            x *= 0xBF58476D1CE4E5B9ULL;
            x ^= x >> 27;
            x *= 0x94D049BB133111EBULL;
            return x ^ (x >> 31);
        }

        void run_kda_layer(int il, int T, bool snap, const uint64_t* toks) {
            SimLayer& l = L[static_cast<size_t>(il)];
            const bool sn = snap && T >= 2 && l.side >= 0;
            const bool sn2 = snap && T >= 3 && l.side2 >= 0;
            for (int t = 0; t < T; ++t) {
                l.state_buf[l.active] = mix_token(l.state_buf[l.active], static_cast<uint64_t>(il), toks[t], 1);
                for (int k = 0; k < 3; ++k) {
                    l.hist_buf[l.active][k] =
                        mix_token(l.hist_buf[l.active][k], static_cast<uint64_t>(il), toks[t], static_cast<uint64_t>(2 + k));
                }
                if (t == 0 && sn) {
                    l.state_buf[l.side] = l.state_buf[l.active];
                    for (int k = 0; k < 3; ++k) l.hist_buf[l.side][k] = l.hist_buf[l.active][k];
                }
                if (t == 1 && sn2) {
                    l.state_buf[l.side2] = l.state_buf[l.active];
                    for (int k = 0; k < 3; ++k) l.hist_buf[l.side2][k] = l.hist_buf[l.active][k];
                }
            }
        }

        void run_pass(int T, bool snap, const uint64_t* toks, int fail_layer = -1) {
            bool prefix_done = false;
            for (int il = 0; il < kLayers; ++il) {
                SimLayer& l = L[static_cast<size_t>(il)];
                SimDecodeGraphs& g = graphs[static_cast<size_t>(il)][static_cast<size_t>(T - 1)];

                if (!prefix_done) {
                    const int key = keyed ? kg::segment_key(l.kda, kda_slot, snap, T, l.side >= 0) : 0;
                    SimBound& bg = g.prefix[static_cast<size_t>(key)];
                    const bool rebuild = bg.live && (bg.r_id != R || bg.rn_id != Rn);
                    const bool capture = !bg.live || rebuild;
                    const bool sn = snap && T >= 2 && l.side >= 0;
                    const bool sn2 = snap && T >= 3 && l.side2 >= 0;
                    if (!keyed && !capture && l.kda) {
                        const int want_s0 = sn ? l.side : -1;
                        const int want_s1 = sn2 ? l.side2 : -1;
                        if (g.legacy_prefix_active != l.active ||
                            g.legacy_prefix_side != want_s0 ||
                            g.legacy_prefix_side2 != want_s1) {
                            graph_updates += 4;
                            kda_graph_updates += 4;
                            g.legacy_prefix_active = l.active;
                            g.legacy_prefix_side = want_s0;
                            g.legacy_prefix_side2 = want_s1;
                        }
                    }
                    if (capture) {
                        if (rebuild) ++graph_updates;
                        bg.live = true;
                        bg.r_id = R;
                        bg.rn_id = Rn;
                        bg.cap_active = l.active;
                        bg.cap_side = sn ? l.side : -1;
                        bg.cap_side2 = sn2 ? l.side2 : -1;
                        bg.cap_sn = sn;
                        bg.cap_sn2 = sn2;
                        ++cumulative_captures;
                        if (l.kda) distinct_kda_keys.insert({0, il, T, key});
                    } else if (keyed && l.kda) {
                        // In keyed mode, cached graph pointers MUST match current pointers with 0 updates.
                        check(bg.cap_active == l.active &&
                                  bg.cap_side == (sn ? l.side : -1) &&
                                  bg.cap_side2 == (sn2 ? l.side2 : -1) &&
                                  bg.cap_sn == sn && bg.cap_sn2 == sn2,
                              "keyed prefix graph pointer exact match");
                    }
                    if (!keyed && l.kda) {
                        g.legacy_prefix_active = l.active;
                        g.legacy_prefix_side = sn ? l.side : -1;
                        g.legacy_prefix_side2 = sn2 ? l.side2 : -1;
                    }
                    if (l.kda) run_kda_layer(il, T, snap, toks);
                    std::swap(R, Rn);
                }
                prefix_done = false;

                if (il == fail_layer) {
                    // Simulate mid-layer abort leaving (R, Rn) flipped.
                    return;
                }

                if (l.moe && !g.experts_live) {
                    g.experts_live = true;
                    ++cumulative_captures;
                }

                const bool do_bridge = bridge_on && l.moe && (il + 1 < kLayers) && L[static_cast<size_t>(il + 1)].moe;
                if (do_bridge) {
                    const SimLayer& ln = L[static_cast<size_t>(il + 1)];
                    const int key = keyed ? kg::segment_key(ln.kda, kda_slot, snap, T, ln.side >= 0) : 0;
                    SimBound& bg = g.bridge[static_cast<size_t>(key)];
                    const bool rebuild = bg.live && (bg.r_id != R || bg.rn_id != Rn);
                    const bool capture = !bg.live || rebuild;
                    const bool sn = snap && T >= 2 && ln.side >= 0;
                    const bool sn2 = snap && T >= 3 && ln.side2 >= 0;
                    if (!keyed && !capture && ln.kda) {
                        const int want_s0 = sn ? ln.side : -1;
                        const int want_s1 = sn2 ? ln.side2 : -1;
                        if (g.legacy_bridge_active != ln.active ||
                            g.legacy_bridge_side != want_s0 ||
                            g.legacy_bridge_side2 != want_s1) {
                            graph_updates += 4;
                            kda_graph_updates += 4;
                            g.legacy_bridge_active = ln.active;
                            g.legacy_bridge_side = want_s0;
                            g.legacy_bridge_side2 = want_s1;
                        }
                    }
                    if (capture) {
                        if (rebuild) ++graph_updates;
                        bg.live = true;
                        bg.r_id = R;
                        bg.rn_id = Rn;
                        bg.cap_active = ln.active;
                        bg.cap_side = sn ? ln.side : -1;
                        bg.cap_side2 = sn2 ? ln.side2 : -1;
                        bg.cap_sn = sn;
                        bg.cap_sn2 = sn2;
                        ++cumulative_captures;
                        if (ln.kda) distinct_kda_keys.insert({1, il, T, key});
                    } else if (keyed && ln.kda) {
                        check(bg.cap_active == ln.active &&
                                  bg.cap_side == (sn ? ln.side : -1) &&
                                  bg.cap_side2 == (sn2 ? ln.side2 : -1) &&
                                  bg.cap_sn == sn && bg.cap_sn2 == sn2,
                              "keyed bridge graph pointer exact match");
                    }
                    if (!keyed && ln.kda) {
                        g.legacy_bridge_active = ln.active;
                        g.legacy_bridge_side = sn ? ln.side : -1;
                        g.legacy_bridge_side2 = sn2 ? ln.side2 : -1;
                    }
                    if (ln.kda) run_kda_layer(il + 1, T, snap, toks);
                    prefix_done = true;
                    continue;
                }

                const bool fin_rebuild = g.finish_live && (g.finish_r != R || g.finish_rn != Rn);
                if (!g.finish_live || fin_rebuild) {
                    if (fin_rebuild) ++graph_updates;
                    g.finish_live = true;
                    g.finish_r = R;
                    g.finish_rn = Rn;
                    ++cumulative_captures;
                }
                std::swap(R, Rn);
            }
        }

        void rollback_to(int kept) {
            if (keyed) {
                if (kept >= 1 && kept < n_bufs) {
                    kda_slot = kg::kda_next_slot_n(kda_slot, kept, n_bufs);
                    const auto& p = kg::kPerm[static_cast<size_t>(kda_slot)];
                    for (SimLayer& l : L) {
                        if (!l.kda) continue;
                        l.active = p[0];
                        l.side = (n_bufs >= 2) ? p[1] : -1;
                        l.side2 = (n_bufs >= 3) ? p[2] : -1;
                    }
                }
                return;
            }
            for (SimLayer& l : L) {
                if (!l.kda) continue;
                int& s = (kept == 1) ? l.side : l.side2;
                if (s < 0) continue;
                std::swap(l.active, s);
            }
        }

        // Mirrors Engine::reset_sequence: zeroes current active only; never resets kda_slot or pointers.
        void reset_sequence() {
            for (SimLayer& l : L) {
                if (!l.kda) continue;
                l.state_buf[l.active] = 0;
                for (int k = 0; k < 3; ++k) l.hist_buf[l.active][k] = 0;
            }
        }

        // Mirrors save_prompt_end / restore_prompt_end: collects destination active indices BEFORE
        // reset_sequence(), then restores into those exact indices.
        struct PromptEndSnap {
            bool valid = false;
            std::array<uint64_t, kLayers> state{};
            std::array<std::array<uint64_t, 3>, kLayers> hist{};
        };
        PromptEndSnap save_prompt_end() const {
            PromptEndSnap snap;
            snap.valid = true;
            for (int il = 0; il < kLayers; ++il) {
                const SimLayer& l = L[static_cast<size_t>(il)];
                if (!l.kda) continue;
                snap.state[static_cast<size_t>(il)] = l.state_buf[l.active];
                for (int k = 0; k < 3; ++k) snap.hist[static_cast<size_t>(il)][static_cast<size_t>(k)] = l.hist_buf[l.active][k];
            }
            return snap;
        }
        void restore_prompt_end(const PromptEndSnap& snap) {
            std::array<int, kLayers> dest_active{};
            for (int il = 0; il < kLayers; ++il) dest_active[static_cast<size_t>(il)] = L[static_cast<size_t>(il)].active;
            reset_sequence();
            for (int il = 0; il < kLayers; ++il) {
                SimLayer& l = L[static_cast<size_t>(il)];
                if (!l.kda) continue;
                // Because reset_sequence did not change kda_slot/pointers, dest_active[il] == l.active.
                check(dest_active[static_cast<size_t>(il)] == l.active, "restore_prompt_end destination pointer preserved");
                l.state_buf[dest_active[static_cast<size_t>(il)]] = snap.state[static_cast<size_t>(il)];
                for (int k = 0; k < 3; ++k) {
                    l.hist_buf[dest_active[static_cast<size_t>(il)]][k] =
                        snap.hist[static_cast<size_t>(il)][static_cast<size_t>(k)];
                }
            }
        }

        void clear_decode_graphs() {
            for (auto& per_t : graphs)
                for (auto& g : per_t) g.clear_all();
        }

        std::pair<int, int> count_live_execs() const {
            int total = 0, kda_live = 0;
            for (int il = 0; il < kLayers; ++il) {
                const bool cur_kda = L[static_cast<size_t>(il)].kda;
                const bool next_kda = (il + 1 < kLayers) && L[static_cast<size_t>(il + 1)].kda;
                for (const SimDecodeGraphs& g : graphs[static_cast<size_t>(il)]) {
                    for (const SimBound& b : g.prefix) {
                        if (b.live) { ++total; if (cur_kda) ++kda_live; }
                    }
                    if (g.experts_live) ++total;
                    if (g.finish_live) ++total;
                    for (const SimBound& b : g.bridge) {
                        if (b.live) { ++total; if (next_kda) ++kda_live; }
                    }
                }
            }
            return {total, kda_live};
        }
    };

    auto assert_logical_equal = [](const SimEngine& leg, const SimEngine& key, const char* tag) {
        for (int il = 0; il < kLayers; ++il) {
            const SimLayer& a = leg.L[static_cast<size_t>(il)];
            const SimLayer& b = key.L[static_cast<size_t>(il)];
            if (!a.kda) continue;
            if (a.state_buf[a.active] != b.state_buf[b.active]) {
                check(false, tag);
                return;
            }
            for (int k = 0; k < 3; ++k) {
                if (a.hist_buf[a.active][k] != b.hist_buf[b.active][k]) {
                    check(false, tag);
                    return;
                }
            }
        }
        check(true, tag);
    };

    // Phase A & B: Exact simultaneous live exec bounds for bridge=0 and bridge=1.
    for (int bridge = 0; bridge < 2; ++bridge) {
        SimEngine leg, key;
        leg.init(false, bridge != 0, 3);
        key.init(true, bridge != 0, 3);

        const uint64_t t1[1] = {11};
        const uint64_t t2[2] = {22, 23};
        const uint64_t t3[3] = {33, 34, 35};

        // Visit all 3 canonical slots with T=1, T=2(snap=1), T=3(snap=1).
        auto hit_verify_all_t = [&]() {
            leg.run_pass(1, false, t1); key.run_pass(1, false, t1);
            leg.run_pass(2, true, t2);  key.run_pass(2, true, t2);
            leg.run_pass(3, true, t3);  key.run_pass(3, true, t3);
        };
        hit_verify_all_t();                     // slot 0
        leg.rollback_to(1); key.rollback_to(1); // -> slot 1
        hit_verify_all_t();
        leg.rollback_to(2); key.rollback_to(2); // -> slot 2
        hit_verify_all_t();
        leg.rollback_to(1); key.rollback_to(1); // -> slot 0 (physical divergence vs legacy!)
        assert_logical_equal(leg, key, "Phase A logical equality");

        const auto [live_dec, live_kda] = key.count_live_execs();
        const int live_with_nextn = live_dec + kNextNExecs;
        check(live_kda == 306, "verify-only depth-2 live KDA execs == 306");
        check(live_with_nextn == (bridge ? 484 : 607), "verify-only total live execs == 484/607");
        check(key.kda_graph_updates == 0, "Phase A keyed kda_graph_updates == 0");
        check(key.graph_updates == 0, "Phase A keyed steady graph_updates == 0");
        check(leg.kda_graph_updates > 0, "Phase A legacy kda_graph_updates > 0");

        // Phase B: Add snap=false at T=2,3 across all 3 active slots, alternating snap=0/1 on same slot.
        auto hit_nosnap_and_snap = [&]() {
            // Snapshot side buffers before snap=0 pass to verify snap=0 does not overwrite them.
            const uint64_t side_before = key.L[0].state_buf[key.L[0].side];
            const uint64_t side2_before = key.L[0].state_buf[key.L[0].side2];
            leg.run_pass(2, false, t2); key.run_pass(2, false, t2);
            leg.run_pass(3, false, t3); key.run_pass(3, false, t3);
            check(key.L[0].state_buf[key.L[0].side] == side_before &&
                      key.L[0].state_buf[key.L[0].side2] == side2_before,
                  "snap=0 preserves side and side2 untouched");
            leg.run_pass(2, true, t2);  key.run_pass(2, true, t2);
            leg.run_pass(3, true, t3);  key.run_pass(3, true, t3);
        };
        hit_nosnap_and_snap();                  // slot 0
        leg.rollback_to(1); key.rollback_to(1); // -> slot 1
        hit_nosnap_and_snap();
        leg.rollback_to(2); key.rollback_to(2); // -> slot 2
        hit_nosnap_and_snap();
        assert_logical_equal(leg, key, "Phase B logical equality");

        const auto [live_dec_max, live_kda_max] = key.count_live_execs();
        const int live_max_with_nextn = live_dec_max + kNextNExecs;
        check(live_kda_max == 510, "max (snap=0+1) live KDA execs == 510");
        check(live_max_with_nextn == (bridge ? 688 : 811), "max total live execs == 688/811");
        check(key.kda_graph_updates == 0, "Phase B keyed kda_graph_updates == 0");
    }

    // Phase C: 10,000-step randomized fuzz combining verify, snap=0 suffix, reset,
    // save/restore prompt_end, depth-1 switch, mid-layer orientation flip, and graph clears.
    SimEngine leg, key;
    leg.init(false, true, 3);
    key.init(true, true, 3);

    SimEngine::PromptEndSnap leg_saved, key_saved;
    uint64_t rng = 0x5E1DA8C0DE123456ULL;
    auto next_u64 = [&]() -> uint64_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 0x2545F4914F6CDD1DULL;
    };

    bool saw_orientation_rebuild = false;
    bool saw_non_zero_slot_restore = false;
    bool saw_clear = false;

    for (int step = 0; step < 10000; ++step) {
        const uint64_t r = next_u64() % 100;
        const uint64_t toks[3] = {next_u64(), next_u64(), next_u64()};

        if (r < 55) {
            // MTP verify pass (T=1, 2, or 3 when depth2_on).
            const int T = (r < 12) ? 1 : ((!key.depth2_on || r < 34) ? 2 : 3);
            const bool snap = (T >= 2);
            leg.run_pass(T, snap, toks);
            key.run_pass(T, snap, toks);
            if (T >= 2) {
                const int kept = static_cast<int>(1 + (next_u64() % static_cast<uint64_t>(T)));
                if (kept < T) {
                    leg.rollback_to(kept);
                    key.rollback_to(kept);
                }
            }
        } else if (r < 72) {
            // Short suffix forward(T=2 or 3, snap=false).
            const int T = (r < 64) ? 2 : 3;
            leg.run_pass(T, false, toks);
            key.run_pass(T, false, toks);
        } else if (r < 78) {
            // Toggle mtp_depth1 switch dynamically (n_bufs remains 3).
            const bool next_d2 = !key.depth2_on;
            leg.depth2_on = next_d2;
            key.depth2_on = next_d2;
        } else if (r < 85) {
            // Save prompt end.
            leg_saved = leg.save_prompt_end();
            key_saved = key.save_prompt_end();
        } else if (r < 91) {
            // Restore prompt end (or plain reset if not yet saved).
            if (leg_saved.valid) {
                if (key.kda_slot != 0) saw_non_zero_slot_restore = true;
                leg.restore_prompt_end(leg_saved);
                key.restore_prompt_end(key_saved);
            } else {
                leg.reset_sequence();
                key.reset_sequence();
            }
        } else if (r < 95) {
            // Mid-layer failure leaving (R, Rn) flipped, followed by reset_sequence.
            const int fail_l = static_cast<int>(1 + (next_u64() % 40));
            const uint64_t before_gu = key.graph_updates;
            leg.run_pass(2, true, toks, fail_l);
            key.run_pass(2, true, toks, fail_l);
            leg.reset_sequence();
            key.reset_sequence();
            // Follow-up pass hits opposite (R, Rn) orientation and triggers rebuild (graph_updates++),
            // while kda_graph_updates must stay 0.
            leg.run_pass(1, false, toks);
            key.run_pass(1, false, toks);
            if (key.graph_updates > before_gu) saw_orientation_rebuild = true;
        } else {
            // Knob/switch change clearing all decode graphs.
            leg.clear_decode_graphs();
            key.clear_decode_graphs();
            saw_clear = true;
        }

        // Check active logical state matches at every single step.
        for (int il = 0; il < kLayers; ++il) {
            const SimLayer& a = leg.L[static_cast<size_t>(il)];
            const SimLayer& b = key.L[static_cast<size_t>(il)];
            if (!a.kda) continue;
            if (a.state_buf[a.active] != b.state_buf[b.active] ||
                a.hist_buf[a.active][0] != b.hist_buf[b.active][0] ||
                a.hist_buf[a.active][1] != b.hist_buf[b.active][1] ||
                a.hist_buf[a.active][2] != b.hist_buf[b.active][2]) {
                check(false, "fuzz step logical equality");
                return;
            }
        }

        // Check live KDA exec count never exceeds 510 even when cumulative_captures grows.
        const auto [live_dec, live_kda] = key.count_live_execs();
        (void) live_dec;
        if (live_kda > 510) {
            check(false, "fuzz live_kda <= 510");
            return;
        }
    }

    check(true, "10,000-step fuzz logical equality across all 34 KDA layers");
    check(key.kda_graph_updates == 0, "fuzz keyed kda_graph_updates == 0 across 10,000 steps");
    check(key.graph_updates > 0 && saw_orientation_rebuild,
          "fuzz observed (R, Rn) orientation rebuild in graph_updates while kda_graph_updates == 0");
    check(saw_non_zero_slot_restore, "fuzz tested restore_prompt_end on non-zero kda_slot");
    check(saw_clear && key.cumulative_captures > 811,
          "fuzz distinguishes cumulative_captures from bounded simultaneous live_execs");
    check(key.distinct_kda_keys.size() <= 510, "fuzz distinct KDA keys bounded by 510");
    std::printf("ok   fuzz 10000 steps: kda_updates=%llu graph_updates=%llu cum_captures=%llu distinct_kda=%zu\n",
                static_cast<unsigned long long>(key.kda_graph_updates),
                static_cast<unsigned long long>(key.graph_updates),
                static_cast<unsigned long long>(key.cumulative_captures),
                key.distinct_kda_keys.size());
}

}  // namespace

int main() {
    test_constexpr_invariants();
    test_exhaustive_state_space();
    test_closure_and_depth1_switch();
    test_key_uniqueness();
    test_env_parser_and_precedence();
    test_engine_simulation();
    std::printf("%s (%d checks, %d failures)\n", g_failures ? "FAILED" : "OK", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
