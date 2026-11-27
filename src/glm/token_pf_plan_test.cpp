// Build 7c B7-3 host test: STRATA_GLM_TOKEN_PF env parse, token->expert table, candidate selection,
// and full ExpertAllocator hold / settle / demote / drain lifecycle (aged_lfu + two_speed + set_segment_floor).
// Host only, zero CUDA.
#include "strata/glm/token_pf_plan.hpp"
#include "strata/glm/expert_alloc.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace tp = strata::glm::token_pf;
using strata::glm::ExpertAllocator;

static int g_checks = 0;
static int g_failures = 0;

static void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

static void check_invariants(const ExpertAllocator& ea, const char* where) {
    std::string err;
    const bool ok = ea.check_invariants(err);
    if (!ok) {
        std::printf("FAIL invariants @ %s: %s\n", where, err.c_str());
        ++g_failures;
    }
    ++g_checks;
}

// ============================================================================
// T1: Environment variable parsing & validation
// ============================================================================
static void test_env_parse() {
    // OFF cases
    {
        tp::Config c;
        c.enabled = true; c.layers = 5; c.budget = 12;
        std::string err = "stale";
        check(tp::parse_env(nullptr, c, err) && !c.enabled, "nullptr -> OFF");
        c.enabled = true;
        check(tp::parse_env("", c, err) && !c.enabled, "empty -> OFF");
        c.enabled = true;
        check(tp::parse_env("0", c, err) && !c.enabled, "0 -> OFF");
    }
    // Default ON ("1" -> layers=3, budget=6)
    {
        tp::Config c;
        std::string err;
        check(tp::parse_env("1", c, err) && c.enabled && c.layers == 3 && c.budget == 6 &&
              c.last_layer() == 5, "1 -> 3,6 (L3..L5)");
        check(!c.layer_active(2) && c.layer_active(3) && c.layer_active(4) && c.layer_active(5) && !c.layer_active(6),
              "1 active layers L3..L5");
        check(c.layer_index(2) == -1 && c.layer_index(3) == 0 && c.layer_index(4) == 1 &&
              c.layer_index(5) == 2 && c.layer_index(6) == -1, "1 layer_index");
    }
    // Explicit valid "<layers>,<budget>"
    struct Good { const char* s; int layers; int budget; };
    const Good goods[] = {
        {"1,1", 1, 1},
        {"1,16", 1, 16},
        {"2,4", 2, 4},
        {"3,6", 3, 6},
        {"4,8", 4, 8},
        {"6,1", 6, 1},
        {"6,16", 6, 16},
    };
    for (const Good& g : goods) {
        tp::Config c;
        std::string err;
        const bool ok = tp::parse_env(g.s, c, err);
        char msg[96];
        std::snprintf(msg, sizeof msg, "accept \"%s\"", g.s);
        check(ok && c.enabled && c.layers == g.layers && c.budget == g.budget, msg);
    }
    // Reject 30 invalid values (must leave `out` unmodified and populate `err`)
    const char* bads[] = {
        "-1", "-1,6", "3,-1", "0,6", "3,0", "0,0", "7,6", "3,17", "10,6", "3,100",
        "2", "3", "6", "3,", ",6", "3,,6", "3,6,1", "3,6,", ",3,6", "3, 6",
        " 3,6", "3,6 ", " ", "a,b", "3,6x", "01,6", "3,06", "+3,6", "00", "01",
        "true", "on", "99999999999999999999,6", "3,99999999999999999999"
    };
    for (const char* b : bads) {
        tp::Config sentinel;
        sentinel.enabled = true; sentinel.layers = 4; sentinel.budget = 9;
        std::string err;
        const bool ok = tp::parse_env(b, sentinel, err);
        char msg[128];
        std::snprintf(msg, sizeof msg, "reject \"%s\"", b);
        check(!ok && !err.empty() && sentinel.enabled && sentinel.layers == 4 && sentinel.budget == 9, msg);
    }
    // validate_config directly
    {
        std::string err;
        check(tp::validate_config(tp::Config{false, 0, 0}, err), "validate OFF ignores values");
        check(!tp::validate_config(tp::Config{true, 0, 6}, err), "validate layers=0 rejected");
        check(!tp::validate_config(tp::Config{true, 7, 6}, err), "validate layers=7 rejected");
        check(!tp::validate_config(tp::Config{true, 3, 0}, err), "validate budget=0 rejected");
        check(!tp::validate_config(tp::Config{true, 3, 17}, err), "validate budget=17 rejected");
        check(tp::validate_config(tp::Config{true, 3, 6}, err), "validate 3,6 ok");
    }
    // Default Table (OFF) allocates 0 bytes
    {
        tp::Table tbl;
        check(tbl.empty() && tbl.bytes() == 0, "OFF table allocates 0 bytes");
        tp::Candidate out[tp::kMaxBudget];
        const int32_t toks[2] = {10, 20};
        check(tbl.select(toks, 2, 6, out, [](int, int) { return false; }) == 0, "OFF table selects 0");
    }
}

// ============================================================================
// T2: Table update, deduplication, exclusions, layer priority, budget, OOB safety
// ============================================================================
static void test_table_and_selection() {
    // Verify GLM-5.3-Flash exact memory footprint (3 layers x 154880 x 8 x 2 B = 7,434,240 B)
    {
        tp::Table full;
        full.init(3, 154880, 288);
        check(!full.empty() && full.bytes() == size_t(3) * 154880 * 8 * sizeof(uint16_t),
              "full GLM table size == 7,434,240 bytes");
    }

    constexpr int kVocab = 1000;
    constexpr int kExperts = 288;
    tp::Table tbl;
    tbl.init(3, kVocab, kExperts); // L3, L4, L5

    // Unregistered tokens return 0
    tp::Candidate out[tp::kMaxBudget];
    {
        const int32_t toks[3] = {5, 10, 15};
        check(tbl.select(toks, 3, 6, out, [](int, int) { return false; }) == 0, "empty table -> 0 candidates");
    }

    // Update L3, L4, L5 with T=2 (tokens 42 and 99) + out-of-range tokens & non-target layers
    const int32_t pass_toks[4] = {42, 99, -1, kVocab};
    const int32_t ids_l3[32] = {
        10, 11, 12, 13, 14, 15, 16, 17, // tok 42
        12, 20, 10, 21, 22, 23, 24, 25, // tok 99 (shares 12, 10 with tok 42)
        1, 2, 3, 4, 5, 6, 7, 8,         // tok -1 (ignored)
        1, 2, 3, 4, 5, 6, 7, 8          // tok kVocab (ignored)
    };
    const int32_t ids_l4[16] = {
        30, 31, -5, 288, 32, 33, 34, 35, // tok 42 (has invalid expert ids -5 and 288)
        31, 36, 37, 38, 39, 40, 41, 42   // tok 99
    };
    const int32_t ids_l5[16] = {
        50, 50, 51, 52, 53, 54, 55, 56,  // tok 42 (duplicate 50 within same row)
        57, 58, 59, 60, 61, 62, 63, 64   // tok 99
    };
    // Non-target layers L0, L2, L6 ignored safely
    tbl.update(0, pass_toks, 4, ids_l3);
    tbl.update(2, pass_toks, 4, ids_l3);
    tbl.update(6, pass_toks, 4, ids_l3);
    check(tbl.select(pass_toks, 2, 6, out, [](int, int) { return false; }) == 0, "non-target layers ignored");

    tbl.update(3, pass_toks, 4, ids_l3);
    tbl.update(4, pass_toks, 2, ids_l4);
    tbl.update(5, pass_toks, 2, ids_l5);

    // Layer priority + dedup + V100/resident/unpinned/ea_cur exclusion + budget cap
    {
        const int32_t qtoks[4] = {-7, 42, 99, 999999}; // OOB tokens skipped safely
        auto skip = [](int il, int e) -> bool {
            // Simulate:
            // L3: 10 = V100, 11 = 5090 resident, 13 = unpinned, 14 = ea_cur, 15..17 = resident, 21..25 = resident
            if (il == 3) return e == 10 || e == 11 || e == 13 || e == 14 || (e >= 15 && e <= 17) || (e >= 21 && e <= 25);
            // L4: 30 = V100, 32..35 = resident, 37..42 = resident
            if (il == 4) return e == 30 || (e >= 32 && e <= 35) || (e >= 37 && e <= 42);
            // L5: 51 = V100, 52..56 = resident
            if (il == 5) return e == 51 || (e >= 52 && e <= 56);
            return false;
        };
        // Expected eligible:
        // L3: 12 (from tok 42; 12 from tok 99 deduped!), 20 (from tok 99)
        // L4: 31 (from tok 42; -5 & 288 skipped; 31 from tok 99 deduped!), 36 (from tok 99)
        // L5: 50 (from tok 42; dup 50 deduped!), 57 (from tok 99), 58 ...
        const int nc = tbl.select(qtoks, 4, 6, out, skip);
        check(nc == 6, "select respects budget 6 across L3..L5");
        check(out[0].layer == 3 && out[0].expert == 12, "cand[0] = (L3, 12)");
        check(out[1].layer == 3 && out[1].expert == 20, "cand[1] = (L3, 20)");
        check(out[2].layer == 4 && out[2].expert == 31, "cand[2] = (L4, 31)");
        check(out[3].layer == 4 && out[3].expert == 36, "cand[3] = (L4, 36)");
        check(out[4].layer == 5 && out[4].expert == 50, "cand[4] = (L5, 50)");
        check(out[5].layer == 5 && out[5].expert == 57, "cand[5] = (L5, 57)");

        // Smaller budget stops strictly at L3
        const int nc2 = tbl.select(qtoks, 4, 2, out, skip);
        check(nc2 == 2 && out[0].layer == 3 && out[1].layer == 3, "budget=2 stays in L3");
    }

    // clear_entries preserves memory and clears predictions
    const size_t bytes_before = tbl.bytes();
    tbl.clear_entries();
    check(tbl.bytes() == bytes_before && !tbl.empty(), "clear_entries keeps allocation");
    check(tbl.select(pass_toks, 2, 6, out, [](int, int) { return false; }) == 0, "clear_entries clears rows");
}

// ============================================================================
// T3 & T4: Full lifecycle on REAL ExpertAllocator (aged_lfu + two_speed + set_segment_floor)
// ============================================================================
struct SimCache {
    static constexpr int kLayers = 12; // L0..L2 dense, L3..L11 MoE
    static constexpr int kExperts = 64;
    static constexpr uint64_t kBlob = 4096; // 4 KiB per expert (256 B aligned)

    ExpertAllocator ea;
    std::vector<std::vector<int32_t>> slot_of;
    std::vector<char> pf_flag;
    std::vector<int16_t> pf_evidx;
    std::vector<int32_t> ea_cur;
    uint32_t seg_elastic = 0;

    void init(int base_slots, int elastic_slots, bool aged_lfu, bool two_speed) {
        ea = ExpertAllocator();
        ea.add_segment(uint64_t(base_slots) * kBlob);
        seg_elastic = ea.add_segment(uint64_t(elastic_slots) * kBlob);
        slot_of.assign(kLayers, std::vector<int32_t>(kExperts, -1));
        pf_flag.assign(256, 0);
        pf_evidx.assign(256, -1);
        ea_cur.clear();
        if (aged_lfu) {
            ExpertAllocator::AgedLfuConfig cfg;
            cfg.enabled = true;
            cfg.decay = 0.95;
            cfg.max_layers = kLayers;
            cfg.max_experts = kExperts;
            cfg.two_speed = two_speed;
            cfg.decay_fast = 0.75;
            cfg.decay_slow = 0.98;
            cfg.alpha = 0.30;
            ea.configure_aged_lfu(cfg);
        }
    }

    ExpertAllocator::Policy make_policy(int il, bool count_use, int also = -1) const {
        ExpertAllocator::Policy p;
        p.mode = ea.aged_lfu_enabled() ? ExpertAllocator::Mode::aged_lfu : ExpertAllocator::Mode::lru;
        p.current_layer = -1;
        p.protect_layers.push_back(il);
        if (also >= 0) p.protect_layers.push_back(also);
        p.count_use = count_use;
        return p;
    }

    void fit_flags(uint32_t sl) {
        if (sl >= pf_flag.size()) {
            pf_flag.resize(size_t(sl) + 1, 0);
            pf_evidx.resize(size_t(sl) + 1, -1);
        }
    }

    void admit_plain(const ExpertAllocator::Result& r) {
        for (const auto& a : r.evicted) {
            int32_t& so = slot_of[size_t(a.key.layer)][size_t(a.key.expert)];
            if (so == int32_t(a.handle.index)) so = -1;
            if (a.handle.index < pf_flag.size()) { pf_flag[a.handle.index] = 0; pf_evidx[a.handle.index] = -1; }
        }
        for (const auto& v : r.reservations) {
            const auto h = v.allocation.handle;
            if (v.created) {
                fit_flags(h.index);
                pf_flag[h.index] = 0;
                pf_evidx[h.index] = -1;
                ea.commit_ready(h);
                slot_of[size_t(v.allocation.key.layer)][size_t(v.allocation.key.expert)] = int32_t(h.index);
            }
            ea.drop(h);
        }
    }

    int32_t lru_take(int il, int e, bool count_use, int also = -1) {
        const auto r = ea.reserve({{il, e}, kBlob}, make_policy(il, count_use, also));
        if (!r) return -1;
        admit_plain(r);
        return int32_t(r.reservations[0].allocation.handle.index);
    }

    ExpertAllocator::Handle tpf_take(int il, int e) {
        return tp::reserve_held(
            ea, il, e, kBlob, make_policy(il, false),
            [&](const ExpertAllocator::Allocation& a) {
                int32_t& so = slot_of[size_t(a.key.layer)][size_t(a.key.expert)];
                if (so == int32_t(a.handle.index)) so = -1;
                if (a.handle.index < pf_flag.size()) { pf_flag[a.handle.index] = 0; pf_evidx[a.handle.index] = -1; }
            },
            [&](const ExpertAllocator::Allocation& a) {
                fit_flags(a.handle.index);
                pf_flag[a.handle.index] = 0;
                pf_evidx[a.handle.index] = -1;
                slot_of[size_t(a.key.layer)][size_t(a.key.expert)] = int32_t(a.handle.index);
            });
    }

    void verify_slot_sync(const char* where) const {
        const auto allocs = ea.allocations();
        size_t live_ready = 0;
        for (const auto& a : allocs) {
            check(a.state == ExpertAllocator::State::READY, "allocation state is READY");
            check(!a.retired, "allocation is not retired");
            const int32_t so = slot_of[size_t(a.key.layer)][size_t(a.key.expert)];
            if (so != int32_t(a.handle.index)) {
                std::printf("FAIL slot_of mismatch @ %s: (%d,%d) slot_of=%d alloc=%u\n",
                            where, a.key.layer, a.key.expert, so, a.handle.index);
                ++g_failures;
            }
            ++g_checks;
            ++live_ready;
        }
        size_t table_live = 0;
        for (int il = 0; il < kLayers; ++il) {
            for (int e = 0; e < kExperts; ++e) {
                const int32_t sl = slot_of[size_t(il)][size_t(e)];
                if (sl >= 0) {
                    ++table_live;
                    const auto peeked = ea.peek({il, e});
                    check(peeked.has_value() && int32_t(peeked->handle.index) == sl,
                          "slot_of entry exists in allocator with matching index");
                }
            }
        }
        check(table_live == live_ready, "slot_of live count == allocator live count");
    }
};

static void test_lifecycle_mode(bool aged_lfu, bool two_speed, const char* tag) {
    SimCache sim;
    // Small cache (16 base + 8 elastic = 24 slots) to force continuous eviction pressure!
    sim.init(16, 8, aged_lfu, two_speed);

    tp::Config cfg{true, 3, 6}; // L3..L5, budget 6
    tp::Table tbl;
    tbl.init(cfg.layers, 128, SimCache::kExperts);
    tp::InflightTracker trk;
    trk.reserve(cfg.budget);

    // Fill cache with warm entries from L6..L11
    for (int il = 6; il <= 11; ++il) {
        for (int e = 0; e < 4; ++e) {
            const int32_t sl = sim.lru_take(il, e, true);
            check(sl >= 0, "warm fill");
        }
    }
    check_invariants(sim.ea, tag);
    sim.verify_slot_sync(tag);

    // Teach table for token 7:
    // L3: experts 0..7, L4: experts 8..15, L5: experts 16..23
    const int32_t tok7 = 7;
    const int32_t r_l3[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const int32_t r_l4[8] = {8, 9, 10, 11, 12, 13, 14, 15};
    const int32_t r_l5[8] = {16, 17, 18, 19, 20, 21, 22, 23};
    tbl.update(3, &tok7, 1, r_l3);
    tbl.update(4, &tok7, 1, r_l4);
    tbl.update(5, &tok7, 1, r_l5);

    // --- Round 1: Issue 6 across L3(2), L4(2), L5(2) (by marking L3[2..7], L4[10..15] V100) ---
    sim.ea.begin_pass();
    auto is_v100 = [](int il, int e) -> bool {
        if (il == 3) return e >= 2 && e <= 7;
        if (il == 4) return e >= 10 && e <= 15;
        return false;
    };
    tp::Candidate cands[tp::kMaxBudget];
    const int nc = tbl.select(&tok7, 1, cfg.budget, cands, [&](int il, int e) {
        return is_v100(il, e) || sim.slot_of[size_t(il)][size_t(e)] >= 0 || sim.ea.peek({il, e}).has_value();
    });
    check(nc == 6, "round1 selected 6 (2 L3, 2 L4, 2 L5)");
    ++trk.rounds;
    for (int i = 0; i < nc; ++i) {
        const int il = cands[i].layer, e = cands[i].expert;
        const int li = cfg.layer_index(il);
        const auto h = sim.tpf_take(il, e);
        check(h.index != ExpertAllocator::no_index, "tpf_take succeeds");
        trk.record_issued(li, h, il, e);
    }
    check(trk.inflight_count() == 6, "6 inflight after issue");
    check(sim.ea.stats().reserved == 0, "0 RESERVED after issue (all committed READY)");
    check(sim.ea.stats().held == 6, "6 holds after issue");
    check_invariants(sim.ea, "after tpf_issue");

    // Verify early-pf on L3 skips already-prefetched (3,0) and (3,1) and CANNOT evict held L4/L5 entries!
    {
        check(sim.slot_of[3][0] >= 0 && sim.slot_of[3][1] >= 0, "early-pf sees L3 tpf entries as resident");
        // Issue heavy demand misses on L3 (12 misses) + early-pf on L3 + prefetch for L4
        for (int e = 30; e < 42; ++e) {
            const int32_t sl = sim.lru_take(3, e, true);
            check(sl >= 0, "L3 demand miss succeeds under held L4/L5");
        }
        // L4 and L5 tpf entries MUST still be resident and held!
        check(sim.slot_of[4][8] >= 0 && sim.slot_of[4][9] >= 0, "held L4 tpf entries survived L3 eviction storm");
        check(sim.slot_of[5][16] >= 0 && sim.slot_of[5][17] >= 0, "held L5 tpf entries survived L3 eviction storm");
    }

    // Settle L3: suppose (3,0) WAS used, (3,1) was NOT used!
    {
        const int32_t sl0 = sim.slot_of[3][0];
        const int32_t sl1 = sim.slot_of[3][1];
        check(sl0 >= 0 && sl1 >= 0, "L3 tpf slots live");
        // Router selected (3,0): touch with count_use=true and mark_used
        sim.ea.touch(sim.ea.entry(uint32_t(sl0)).handle, true);
        check(trk.mark_used(0, uint32_t(sl0)), "L3 (3,0) marked used");
        check(!trk.mark_used(0, 999999u), "unknown slot not marked used");
        // Double mark_used does not double count
        const uint64_t u_before = trk.used;
        check(trk.mark_used(0, uint32_t(sl0)) && trk.used == u_before, "duplicate mark_used does not double count");
        trk.settle_layer(0, sim.ea, true);
        check(trk.layer_inflight_count(0) == 0, "L3 inflight cleared");
        check(sim.ea.stats().held == 4, "4 holds left (L4 + L5)");
        if (aged_lfu) {
            const double h_used = sim.ea.aged_lfu_entry_heat(sim.ea.entry(uint32_t(sl0)).handle);
            const double h_unused = sim.ea.aged_lfu_entry_heat(sim.ea.entry(uint32_t(sl1)).handle);
            check(h_used > 0.0, "used tpf entry has positive heat");
            check(h_unused == 0.0, "unused tpf entry demoted to heat 0.0");
        }
        // Verify demoted (3,1) gets evicted FIRST on the very next eviction from another layer!
        const int32_t ev_trigger = sim.lru_take(6, 55, true);
        check(ev_trigger >= 0, "trigger eviction");
        check(sim.slot_of[3][1] == -1, "demoted unused tpf entry (3,1) was evicted first");
        check(sim.slot_of[3][0] >= 0, "used tpf entry (3,0) survived eviction");
    }

    // Settle L4 (both used) and L5 (both unused)
    {
        const int32_t s4a = sim.slot_of[4][8], s4b = sim.slot_of[4][9];
        sim.ea.touch(sim.ea.entry(uint32_t(s4a)).handle, true);
        sim.ea.touch(sim.ea.entry(uint32_t(s4b)).handle, true);
        check(trk.mark_used(1, uint32_t(s4a)) && trk.mark_used(1, uint32_t(s4b)), "L4 both marked used");
        trk.settle_layer(1, sim.ea, true);
        trk.settle_layer(2, sim.ea, true); // neither L5 entry used
        check(!trk.has_inflight(), "all layers settled");
        check(sim.ea.stats().held == 0 && sim.ea.stats().reserved == 0, "0 holds and 0 reserved after full pass");
        check(trk.issued == 6 && trk.used == 3 && trk.wasted == 3 && trk.demoted == 3,
              "exact counters: issued=6 used=3 wasted=3 demoted=3");
        check_invariants(sim.ea, "after full round settle");
        sim.verify_slot_sync("after full round settle");
    }

    // --- T4: Abnormal abort mid-pass (before L3, and after L3 before L4) + set_segment_floor ---
    {
        sim.ea.begin_pass();
        // Force fresh misses on L3, L4, L5
        const int32_t tok9 = 9;
        const int32_t a3[8] = {40, 41, 42, 43, 44, 45, 46, 47};
        const int32_t a4[8] = {48, 49, 50, 51, 52, 53, 54, 55};
        const int32_t a5[8] = {56, 57, 58, 59, 60, 61, 62, 63};
        tbl.update(3, &tok9, 1, a3);
        tbl.update(4, &tok9, 1, a4);
        tbl.update(5, &tok9, 1, a5);

        const int nc2 = tbl.select(&tok9, 1, 6, cands, [&](int il, int e) {
            return (il == 3 && e >= 42) || (il == 4 && e >= 50) || sim.slot_of[size_t(il)][size_t(e)] >= 0;
        });
        check(nc2 == 6, "abort test selected 6");
        for (int i = 0; i < nc2; ++i) {
            const auto h = sim.tpf_take(cands[i].layer, cands[i].expert);
            check(h.index != ExpertAllocator::no_index, "abort test tpf_take");
            trk.record_issued(cfg.layer_index(cands[i].layer), h, cands[i].layer, cands[i].expert);
        }
        check(sim.ea.stats().held == 6, "6 holds live before simulated abort");

        // Raising elastic floor to full segment while holds might occupy it:
        // first drain_all (as pf_clear / TpfGuard does after xs sync) MUST clear all holds!
        trk.drain_all(sim.ea, true);
        check(!trk.has_inflight() && sim.ea.stats().held == 0 && sim.ea.stats().reserved == 0,
              "drain_all leaves 0 inflight, 0 holds, 0 reserved");

        // Now B7-1 set_segment_floor take-back MUST succeed (never Status::busy!)
        const auto rf = sim.ea.set_segment_floor(sim.seg_elastic, 8 * SimCache::kBlob);
        check(bool(rf), "set_segment_floor succeeds immediately after drain_all");
        sim.admit_plain(rf);
        check_invariants(sim.ea, "after drain_all + set_segment_floor take-back");
        sim.verify_slot_sync("after drain_all + set_segment_floor take-back");

        // Lower elastic floor back to 0 (re-lend)
        const auto rl = sim.ea.set_segment_floor(sim.seg_elastic, 0);
        check(bool(rl), "set_segment_floor re-lend succeeds");
        sim.admit_plain(rl);
        check_invariants(sim.ea, "after set_segment_floor re-lend");
    }
}

// ============================================================================
// T5: Randomized 5,000-pass stress test (token_pf + aged_lfu/two_speed + early-pf + prefetch + B7-1 floor + aborts)
// ============================================================================
static void test_randomized_stress() {
    SimCache sim;
    sim.init(36, 16, /*aged_lfu=*/true, /*two_speed=*/true);

    tp::Config cfg{true, 3, 6}; // L3..L5, budget 6
    tp::Table tbl;
    tbl.init(cfg.layers, 256, SimCache::kExperts);
    tp::InflightTracker trk;
    trk.reserve(cfg.budget);

    std::mt19937 rng(0xB7C2026u);
    auto is_v100 = [](int il, int e) -> bool { return ((il * 17 + e) % 7) == 0; };
    auto is_pinned = [](int il, int e) -> bool { return ((il * 13 + e) % 11) != 0; };

    uint64_t total_aborts = 0;
    uint64_t total_floor_moves = 0;
    uint64_t total_early_skips = 0;

    for (int pass = 0; pass < 5000; ++pass) {
        // Periodic B7-1 set_segment_floor changes between passes (as el_update does)
        if (pass % 25 == 0) {
            const uint64_t floor_slots = rng() % 17; // 0..16
            const auto rf = sim.ea.set_segment_floor(sim.seg_elastic, floor_slots * SimCache::kBlob);
            check(bool(rf), "stress set_segment_floor succeeds (no lingering holds)");
            sim.admit_plain(rf);
            ++total_floor_moves;
        }
        // Periodic reset_sequence(invalidate=true)
        if (pass % 500 == 499) {
            trk.drain_all(sim.ea, true);
            tbl.clear_entries();
            sim.ea.reset_heat();
        }

        sim.ea.begin_pass();
        const int T = 1 + int(rng() % 3); // T = 1..3
        int32_t toks[4] = {};
        for (int t = 0; t < T; ++t) {
            // Zipf-ish token reuse + occasional OOB token ID
            const uint32_t r = rng() % 100;
            if (r == 0) toks[t] = -1;
            else if (r == 1) toks[t] = 300;
            else if (r < 75) toks[t] = int32_t(rng() % 32);
            else toks[t] = int32_t(rng() % 256);
        }

        // 1. Start of pass (before L0): tpf_issue
        tp::Candidate cands[tp::kMaxBudget];
        const int nc = tbl.select(toks, T, cfg.budget, cands, [&](int il, int e) {
            return is_v100(il, e) || !is_pinned(il, e) ||
                   sim.slot_of[size_t(il)][size_t(e)] >= 0 || sim.ea.peek({il, e}).has_value();
        });
        ++trk.rounds;
        for (int i = 0; i < nc; ++i) {
            const auto h = sim.tpf_take(cands[i].layer, cands[i].expert);
            if (h.index == ExpertAllocator::no_index) break;
            trk.record_issued(cfg.layer_index(cands[i].layer), h, cands[i].layer, cands[i].expert);
        }

        // Simulate occasional mid-pass abort (at L1, L3, or L4)
        const int abort_layer = (rng() % 37 == 0) ? int(1 + rng() % 5) : -1;

        // 2. Trunk layers L0..L11
        for (int il = 0; il < SimCache::kLayers; ++il) {
            if (il == abort_layer) {
                // TpfGuard / pf_clear drains after xs sync
                trk.drain_all(sim.ea, true);
                ++total_aborts;
                break;
            }
            if (il < 3) continue; // dense

            const int tpf_li = cfg.layer_index(il);

            // Simulate early-pf on MLA layers (il % 4 == 3): skips anything already in slot_of!
            std::vector<int32_t> ea_cur;
            if (il % 4 == 3) {
                const int e_pred = int(rng() % SimCache::kExperts);
                if (!is_v100(il, e_pred) && is_pinned(il, e_pred)) {
                    if (sim.slot_of[size_t(il)][size_t(e_pred)] >= 0) {
                        ++total_early_skips;
                    } else {
                        const int32_t sl = sim.lru_take(il, e_pred, false);
                        if (sl >= 0) ea_cur.push_back(sl);
                    }
                }
            }

            // Generate router selections correlated with token ID
            int32_t rids[32] = {};
            for (int t = 0; t < T; ++t) {
                const uint32_t base = (toks[t] >= 0 ? uint32_t(toks[t] * 7 + il * 5) : rng()) % uint32_t(SimCache::kExperts);
                for (int r = 0; r < 8; ++r) {
                    const int e = (rng() % 10 < 7) ? int((base + uint32_t(r * 3)) % uint32_t(SimCache::kExperts))
                                                   : int(rng() % uint32_t(SimCache::kExperts));
                    rids[t * 8 + r] = e;
                }
            }

            // Deduplicate unique non-V100 experts
            int uniq[32], nu = 0;
            for (int i = 0; i < T * 8; ++i) {
                const int e = rids[i];
                if (is_v100(il, e)) continue;
                bool dup = false;
                for (int k = 0; k < nu; ++k) if (uniq[k] == e) { dup = true; break; }
                if (!dup) uniq[nu++] = e;
            }
            // Hits first (touch count_use=true)
            for (int k = 0; k < nu; ++k) {
                const int32_t sl = sim.slot_of[size_t(il)][size_t(uniq[k])];
                if (sl >= 0) {
                    sim.ea.touch(sim.ea.entry(uint32_t(sl)).handle, true);
                    if (tpf_li >= 0) (void) trk.mark_used(tpf_li, uint32_t(sl));
                    for (size_t j = 0; j < ea_cur.size(); ++j) {
                        if (ea_cur[j] == sl) { ea_cur[j] = ea_cur.back(); ea_cur.pop_back(); break; }
                    }
                }
            }
            // Demand misses
            for (int k = 0; k < nu; ++k) {
                if (sim.slot_of[size_t(il)][size_t(uniq[k])] < 0) {
                    (void) sim.lru_take(il, uniq[k], true);
                }
            }
            // Settle early-pf
            for (int32_t sl : ea_cur) sim.ea.demote(sim.ea.entry(uint32_t(sl)).handle);
            // Update table & settle token-pf for this layer
            if (tpf_li >= 0) {
                tbl.update(il, toks, T, rids);
                trk.settle_layer(tpf_li, sim.ea, true);
            }
            // Simulate next-layer prefetch (protects il, skips resident incl. held tpf!)
            if (il + 1 < SimCache::kLayers) {
                const int e_pf = int(rng() % SimCache::kExperts);
                if (!is_v100(il + 1, e_pf) && is_pinned(il + 1, e_pf) &&
                    sim.slot_of[size_t(il + 1)][size_t(e_pf)] < 0) {
                    (void) sim.lru_take(il + 1, e_pf, false, il);
                }
            }
        }

        // End of pass invariants: ZERO holds, ZERO reserved, ZERO inflight, 100% invariant & slot_of sync
        check(!trk.has_inflight(), "stress pass end: no inflight");
        const auto st = sim.ea.stats();
        check(st.held == 0, "stress pass end: holds == 0");
        check(st.reserved == 0, "stress pass end: reserved == 0");
        if (pass % 20 == 0 || abort_layer >= 0) {
            check_invariants(sim.ea, "stress pass");
            sim.verify_slot_sync("stress pass");
        }
    }

    check_invariants(sim.ea, "stress final");
    sim.verify_slot_sync("stress final");
    check(trk.issued > 0 && trk.used > 0 && trk.wasted > 0 && trk.demoted == trk.wasted,
          "stress exercised issue/use/waste/demote");
    check(total_aborts > 50 && total_floor_moves > 100 && total_early_skips > 0,
          "stress exercised aborts, floor moves, and early-pf dedup");
    std::printf("stress summary: rounds=%llu issued=%llu used=%llu (%.1f%%) wasted=%llu demoted=%llu aborts=%llu floor_moves=%llu early_skips=%llu\n",
                (unsigned long long) trk.rounds, (unsigned long long) trk.issued,
                (unsigned long long) trk.used,
                trk.issued ? 100.0 * double(trk.used) / double(trk.issued) : 0.0,
                (unsigned long long) trk.wasted, (unsigned long long) trk.demoted,
                (unsigned long long) total_aborts, (unsigned long long) total_floor_moves,
                (unsigned long long) total_early_skips);
}

int main() {
    test_env_parse();
    test_table_and_selection();
    test_lifecycle_mode(false, false, "lru");
    test_lifecycle_mode(true, false, "aged_lfu");
    test_lifecycle_mode(true, true, "aged_lfu+two_speed");
    test_randomized_stress();
    std::printf("strata-glm-token-pf-test: %s (%d checks, %d failures)\n",
                g_failures ? "FAILED" : "OK", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
