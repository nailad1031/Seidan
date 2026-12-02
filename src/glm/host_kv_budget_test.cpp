// src/glm/host_kv_budget_test.cpp - CPU-only unit tests for host-pinned sparse latent KV pin-budget policy,
// physical-RAM WDDM headroom clamping, 64-bit saturating arithmetic, and layout invariants.
//
// No CUDA or GPU calls are made.
#include "strata/glm/arena.hpp"
#include "strata/glm/dsa.hpp"
#include "strata/glm/kv_quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace strata::glm;

namespace {

int g_pass = 0;
int g_fail = 0;

void check_cond(bool ok, const char* expr, const char* file, int line) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL %s:%d: %s\n", file, line, expr);
    }
}

#define CHECK(cond) check_cond((cond), #cond, __FILE__, __LINE__)

constexpr uint64_t kGiB = 1073741824ull;

uint64_t legacy_pin_budget(const char* env) noexcept {
    return (uint64_t) ((env ? std::atof(env) : 74.0) * 1073741824.0);
}

void set_env_var(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

void test_default_policy_legacy_exact() {
    const char* envs[] = {nullptr, "", "0", "74", "80.5", "64.25"};
    const uint64_t rams[] = {
        0ull,
        4ull * kGiB,
        128ull * kGiB,
        static_cast<uint64_t>(157.644 * static_cast<double>(kGiB)),
        160ull * kGiB,
    };
    const PinBudgetPolicy def{};
    CHECK(def.reserve_bytes == 0);
    CHECK(!def.apply_phys_ram_clamp);

    for (const char* e : envs) {
        const uint64_t want = legacy_pin_budget(e);
        for (uint64_t ram : rams) {
            const PinBudgetResult res = compute_pin_budget(e, ram, def);
            CHECK(!res.host_policy_active);
            CHECK(!res.env_override_exceeds_safe);
            CHECK(res.raw_cap == want);
            CHECK(res.base_cap == want);
            CHECK(res.effective_budget == want);
        }
    }

    // Confirm empty string under default policy matches legacy std::atof("") == 0 exactly.
    CHECK(compute_pin_budget("", 160ull * kGiB, def).effective_budget == 0ull);
    CHECK(compute_pin_budget(nullptr, 160ull * kGiB, def).effective_budget == 74ull * kGiB);
    CHECK(compute_pin_budget("80.5", 128ull * kGiB, def).effective_budget ==
          static_cast<uint64_t>(80.5 * static_cast<double>(kGiB)));
}

void test_host_policy_phys_ram_clamps() {
    CHECK(std::fabs(kHostPinPhysRamRatio - 0.487) < 1e-12);
    CHECK(kExistingNonArenaPinReserveBytes == 3328599654ull);

    uint64_t kv_512k_fp16 = 0, kv_512k_q8 = 0, kv_512k_q4 = 0;
    uint64_t kv_256k_fp16 = 0, kv_256k_q8 = 0;
    CHECK(dsa_host_latent_total_bytes(12, 524288, kvq::row_bytes(kvq::kFp16), kv_512k_fp16));
    CHECK(dsa_host_latent_total_bytes(12, 524288, kvq::row_bytes(kvq::kQ8), kv_512k_q8));
    CHECK(dsa_host_latent_total_bytes(12, 524288, kvq::row_bytes(kvq::kQ4), kv_512k_q4));
    CHECK(dsa_host_latent_total_bytes(12, 262144, kvq::row_bytes(kvq::kFp16), kv_256k_fp16));
    CHECK(dsa_host_latent_total_bytes(12, 262144, kvq::row_bytes(kvq::kQ8), kv_256k_q8));

    // Exact 64-bit totals (512K FP16 exceeds UINT32_MAX; 512K Q8 exceeds INT32_MAX).
    CHECK(kv_512k_fp16 == 6442450944ull);
    CHECK(kv_512k_fp16 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)()));
    CHECK(kv_512k_q8 == 3422552064ull);
    CHECK(kv_512k_q8 > static_cast<uint64_t>((std::numeric_limits<int32_t>::max)()));
    CHECK(kv_512k_q4 == 1811939328ull);
    CHECK(kv_256k_fp16 == 3221225472ull);
    CHECK(kv_256k_q8 == 1711276032ull);

    // 1) 160 GB-class host as reported by the OS (~157.644 GiB usable) with ratio 0.487.
    const uint64_t ram_157 = static_cast<uint64_t>(157.644 * static_cast<double>(kGiB));
    const uint64_t expected_ratio_157 = static_cast<uint64_t>(static_cast<double>(ram_157) * 0.487);
    const uint64_t expected_safe_157 = expected_ratio_157 - kExistingNonArenaPinReserveBytes;
    CHECK(expected_safe_157 < 74ull * kGiB);
    CHECK(expected_safe_157 > static_cast<uint64_t>(73.60 * static_cast<double>(kGiB)));
    CHECK(expected_safe_157 < static_cast<uint64_t>(73.75 * static_cast<double>(kGiB)));

    {
        const PinBudgetResult r = compute_pin_budget(nullptr, ram_157, PinBudgetPolicy{kv_512k_q8, true});
        CHECK(r.host_policy_active);
        CHECK(!r.env_explicit);
        CHECK(!r.env_override_exceeds_safe);
        CHECK(r.raw_cap == 74ull * kGiB);
        CHECK(r.phys_safe == expected_safe_157);
        CHECK(r.base_cap == expected_safe_157);
        CHECK(r.effective_budget == expected_safe_157 - kv_512k_q8);
        const double eff_gib = static_cast<double>(r.effective_budget) / static_cast<double>(kGiB);
        CHECK(eff_gib > 70.45 && eff_gib < 70.55);
    }
    {
        const PinBudgetResult r = compute_pin_budget(nullptr, ram_157, PinBudgetPolicy{kv_512k_fp16, true});
        CHECK(r.effective_budget == expected_safe_157 - kv_512k_fp16);
        const double eff_gib = static_cast<double>(r.effective_budget) / static_cast<double>(kGiB);
        CHECK(eff_gib > 67.60 && eff_gib < 67.75);
    }
    {
        const PinBudgetResult r = compute_pin_budget(nullptr, ram_157, PinBudgetPolicy{kv_512k_q4, true});
        CHECK(r.effective_budget == expected_safe_157 - kv_512k_q4);
        const double eff_gib = static_cast<double>(r.effective_budget) / static_cast<double>(kGiB);
        CHECK(eff_gib > 71.95 && eff_gib < 72.05);
    }

    // 2) 128 GiB host RAM: ratio 0.487 leaves ~1.66 GiB margin below 64 GiB WDDM cliff.
    const uint64_t ram_128 = 128ull * kGiB;
    const uint64_t expected_ratio_128 = static_cast<uint64_t>(static_cast<double>(ram_128) * 0.487);
    const uint64_t expected_safe_128 = expected_ratio_128 - kExistingNonArenaPinReserveBytes;
    {
        const PinBudgetResult r = compute_pin_budget(nullptr, ram_128, PinBudgetPolicy{kv_512k_q8, true});
        CHECK(r.phys_safe == expected_safe_128);
        CHECK(r.base_cap == expected_safe_128);
        CHECK(r.effective_budget == expected_safe_128 - kv_512k_q8);
        const uint64_t total_pinned = r.effective_budget + kv_512k_q8 + kExistingNonArenaPinReserveBytes;
        const uint64_t cliff_64g = 64ull * kGiB;
        CHECK(total_pinned < cliff_64g);
        const double margin_gib = static_cast<double>(cliff_64g - total_pinned) / static_cast<double>(kGiB);
        CHECK(margin_gib > 1.50 && margin_gib < 1.80);
    }

    // 3) Small RAM (4 GiB): saturating subtraction yields 0 without unsigned underflow.
    const uint64_t ram_4 = 4ull * kGiB;
    {
        const PinBudgetResult r = compute_pin_budget(nullptr, ram_4, PinBudgetPolicy{kv_512k_q8, true});
        CHECK(r.phys_safe == 0ull);
        CHECK(r.base_cap == 0ull);
        CHECK(r.effective_budget == 0ull);
    }
    {
        const PinBudgetResult r = compute_pin_budget(nullptr, ram_4, PinBudgetPolicy{0ull, true});
        CHECK(r.phys_safe == 0ull);
        CHECK(r.base_cap == 0ull);
        CHECK(r.effective_budget == 0ull);
    }

    // 4) Large RAM (256 GiB): base_cap stays capped at raw_cap (74 GiB).
    {
        const PinBudgetResult r = compute_pin_budget(nullptr, 256ull * kGiB, PinBudgetPolicy{kv_512k_q8, true});
        CHECK(r.phys_safe > 74ull * kGiB);
        CHECK(r.base_cap == 74ull * kGiB);
        CHECK(r.effective_budget == 74ull * kGiB - kv_512k_q8);
    }

    // 5) phys_ram == 0 fallback (query unavailable): skip clamp, deduct reserve only.
    {
        const PinBudgetResult r = compute_pin_budget(nullptr, 0ull, PinBudgetPolicy{kv_512k_q8, true});
        CHECK(r.phys_safe == 0ull);
        CHECK(r.base_cap == 74ull * kGiB);
        CHECK(r.effective_budget == 74ull * kGiB - kv_512k_q8);
    }

    // 6) Reserve larger than base_cap saturates to 0.
    {
        const PinBudgetResult r = compute_pin_budget(nullptr, ram_128, PinBudgetPolicy{100ull * kGiB, true});
        CHECK(r.effective_budget == 0ull);
    }
    {
        const PinBudgetResult r =
            compute_pin_budget(nullptr, ram_128, PinBudgetPolicy{(std::numeric_limits<uint64_t>::max)(), true});
        CHECK(r.effective_budget == 0ull);
    }
}

void test_host_policy_env_edge_cases() {
    const uint64_t ram_157 = static_cast<uint64_t>(157.644 * static_cast<double>(kGiB));
    const uint64_t kv_res = 3422552064ull;
    const PinBudgetPolicy host_pol{kv_res, true};

    // Empty env in host policy behaves as unset (default 74 GiB clamped by phys_safe).
    const PinBudgetResult r_null = compute_pin_budget(nullptr, ram_157, host_pol);
    const PinBudgetResult r_empty = compute_pin_budget("", ram_157, host_pol);
    CHECK(!r_empty.env_explicit);
    CHECK(r_empty.raw_cap == r_null.raw_cap);
    CHECK(r_empty.base_cap == r_null.base_cap);
    CHECK(r_empty.effective_budget == r_null.effective_budget);

    // Zero, negative, and non-finite env strings clamp safely to 0 in host policy.
    const char* zero_envs[] = {"0", "-1", "-74.5", "nan", "NaN", "inf", "-inf", "abc"};
    for (const char* e : zero_envs) {
        const PinBudgetResult r = compute_pin_budget(e, ram_157, host_pol);
        CHECK(r.host_policy_active);
        CHECK(r.env_explicit);
        CHECK(r.raw_cap == 0ull);
        CHECK(r.base_cap == 0ull);
        CHECK(r.effective_budget == 0ull);
        CHECK(!r.env_override_exceeds_safe);
    }

    // Explicit env below phys_safe: honored without override warning.
    {
        const PinBudgetResult r = compute_pin_budget("50", ram_157, host_pol);
        CHECK(r.env_explicit);
        CHECK(!r.env_override_exceeds_safe);
        CHECK(r.raw_cap == 50ull * kGiB);
        CHECK(r.base_cap == 50ull * kGiB);
        CHECK(r.effective_budget == 50ull * kGiB - kv_res);
    }

    // Explicit env above phys_safe: honored with override warning flag set, still deducts reserve_bytes.
    {
        const PinBudgetResult r = compute_pin_budget("80.5", ram_157, host_pol);
        const uint64_t want_raw = static_cast<uint64_t>(80.5 * static_cast<double>(kGiB));
        CHECK(r.env_explicit);
        CHECK(r.env_override_exceeds_safe);
        CHECK(r.raw_cap == want_raw);
        CHECK(r.base_cap == want_raw);
        CHECK(r.effective_budget == want_raw - kv_res);
    }

    // Reserve-only policy (apply_phys_ram_clamp == false, reserve_bytes > 0).
    {
        const PinBudgetResult r = compute_pin_budget(nullptr, 128ull * kGiB, PinBudgetPolicy{kv_res, false});
        CHECK(r.host_policy_active);
        CHECK(r.phys_safe == 0ull);
        CHECK(r.base_cap == 74ull * kGiB);
        CHECK(r.effective_budget == 74ull * kGiB - kv_res);
    }
}

void test_layout_validation_and_abi() {
    // DsaCache ABI check: struct layout must remain invariant.
    static_assert(offsetof(DsaCache, latent) == 0, "DsaCache::latent offset");
    static_assert(offsetof(DsaCache, key) == sizeof(void*), "DsaCache::key offset");
    static_assert(offsetof(DsaCache, gate) == 2 * sizeof(void*), "DsaCache::gate offset");
    static_assert(offsetof(DsaCache, pooled) == 3 * sizeof(void*), "DsaCache::pooled offset");
    static_assert(sizeof(DsaCache) == 4 * sizeof(void*) + 2 * sizeof(int64_t) + 8, "DsaCache size");
    CHECK(sizeof(DsaCache) == 56);

    // Hot window validation: 0 or power-of-two in [64, 32768].
    const int32_t valid_wins[] = {0, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768};
    for (int32_t w : valid_wins) CHECK(dsa_host_hot_window_valid(w));
    const int32_t invalid_wins[] = {-64, -1, 1, 4, 32, 48, 63, 65, 96, 3000, 4095, 4097, 65536};
    for (int32_t w : invalid_wins) CHECK(!dsa_host_hot_window_valid(w));

    // KvOffload string parser.
    KvOffload mode = KvOffload::Host;
    CHECK(parse_kv_offload("none", mode) && mode == KvOffload::None);
    CHECK(parse_kv_offload("host", mode) && mode == KvOffload::Host);
    CHECK(!parse_kv_offload(nullptr, mode));
    CHECK(!parse_kv_offload("", mode));
    CHECK(!parse_kv_offload("NONE", mode));
    CHECK(!parse_kv_offload("Host", mode));
    CHECK(!parse_kv_offload("cpu", mode));
    CHECK(!parse_kv_offload("host ", mode));

    // Checked 64-bit latent byte aggregation bounds.
    uint64_t bytes = 12345;
    CHECK(!dsa_host_latent_total_bytes(0, 524288, 1024, bytes) && bytes == 0);
    CHECK(!dsa_host_latent_total_bytes(-1, 524288, 1024, bytes) && bytes == 0);
    CHECK(!dsa_host_latent_total_bytes(257, 524288, 1024, bytes) && bytes == 0);
    CHECK(!dsa_host_latent_total_bytes(12, 0, 1024, bytes) && bytes == 0);
    CHECK(!dsa_host_latent_total_bytes(12, 524286, 1024, bytes) && bytes == 0);
    CHECK(!dsa_host_latent_total_bytes(12, 524292, 1024, bytes) && bytes == 0);
    CHECK(!dsa_host_latent_total_bytes(12, 524288, 0, bytes) && bytes == 0);
    CHECK(!dsa_host_latent_total_bytes(12, 524288, 540, bytes) && bytes == 0);

    // 13 MLA layers (12 trunk + 1 NextN) at 512K FP16 = 6.5 GiB.
    CHECK(dsa_host_latent_total_bytes(13, 524288, kvq::row_bytes(kvq::kFp16), bytes));
    CHECK(bytes == 13ull * 524288ull * 1024ull);

    // 16-byte alignment helper.
    alignas(16) uint8_t aligned_buf[32]{};
    CHECK(!dsa_host_ptr_aligned16(nullptr));
    CHECK(dsa_host_ptr_aligned16(aligned_buf));
    CHECK(!dsa_host_ptr_aligned16(aligned_buf + 4));
    CHECK(!dsa_host_ptr_aligned16(aligned_buf + 8));
    CHECK(dsa_host_ptr_aligned16(aligned_buf + 16));

    // Split-select block count fits kSelSplitMaxBlocks at 512K (131,072 pools).
    CHECK(dsa_select_split_blocks(131072, 8192) == 16);
    CHECK(dsa_select_split_blocks(131072, 8192) <= kSelSplitMaxBlocks);
    CHECK(dsa_select_split_blocks(131072, 4096) == 32);
    CHECK(dsa_select_split_blocks(131072, 4096) <= kSelSplitMaxBlocks);
}

void test_pin_planner_and_zero_budget_arena() {
    // Synthetic 42-layer IQ3-like MoE layout (288 experts/layer, ~8.662 MiB/expert, ~88 cold experts/layer).
    const int n_layers = 42;
    const int n_expert = 288;
    const uint64_t blob_bytes = 9082752ull;   // ~8.662 MiB
    std::vector<uint64_t> blobs((size_t) n_layers, blob_bytes);
    std::vector<int> colds((size_t) n_layers, 88);   // 200 hot experts/layer -> ~71.06 GiB hot

    const uint64_t ram_157 = static_cast<uint64_t>(157.644 * static_cast<double>(kGiB));
    const uint64_t kv_512k_q8 = 3422552064ull;
    const PinBudgetResult b_none = compute_pin_budget(nullptr, ram_157, PinBudgetPolicy{});
    const PinBudgetResult b_host_q8 = compute_pin_budget(nullptr, ram_157, PinBudgetPolicy{kv_512k_q8, true});
    const PinBudgetResult b_ram_4g = compute_pin_budget(nullptr, 4ull * kGiB, PinBudgetPolicy{kv_512k_q8, true});

    std::vector<PinLayerPlan> p_none, p_host, p_zero;
    const uint64_t hot_bytes = plan_arena_pin_counts(blobs, colds, n_expert, b_none.effective_budget, p_none);
    CHECK(hot_bytes == static_cast<uint64_t>(n_layers) * 200ull * blob_bytes);

    uint64_t tot_none = 0;
    int overflow_none = 0;
    for (const auto& lp : p_none) {
        tot_none += lp.pinned_bytes;
        if (lp.n_pinned < lp.n_hot) overflow_none += (lp.n_hot - lp.n_pinned);
    }
    CHECK(tot_none <= b_none.effective_budget);
    CHECK(overflow_none == 0);   // 74 GiB covers all 71.06 GiB hot + some cold experts

    plan_arena_pin_counts(blobs, colds, n_expert, b_host_q8.effective_budget, p_host);
    uint64_t tot_host = 0;
    int overflow_host = 0;
    for (const auto& lp : p_host) {
        tot_host += lp.pinned_bytes;
        if (lp.n_pinned < lp.n_hot) overflow_host += (lp.n_hot - lp.n_pinned);
    }
    CHECK(tot_host <= b_host_q8.effective_budget);
    CHECK(overflow_host > 0 && overflow_host < 200);   // modest hot overflow on 160 GB-class host with 0.487 ratio

    plan_arena_pin_counts(blobs, colds, n_expert, b_ram_4g.effective_budget, p_zero);
    for (const auto& lp : p_zero) {
        CHECK(lp.n_pinned == 0);
        CHECK(lp.pinned_bytes == 0);
    }

    // Randomized equivalence check against verbatim legacy inline planner on valid layouts.
    // Note: std::clamp(cold_n, 0, n_expert) and skipping blob == 0 in plan_arena_pin_counts() are
    // intentional guards for malformed inputs only and never alter valid-input behavior.
    auto legacy_inline_planner = [](const std::vector<uint64_t>& layer_blobs,
                                    const std::vector<int>& layer_colds,
                                    int n_exp, uint64_t budget,
                                    std::vector<int>& out_pinned) -> uint64_t {
        const size_t nl = layer_blobs.size();
        std::vector<int> n_hot;
        n_hot.reserve(nl);
        uint64_t h_bytes = 0;
        for (size_t k = 0; k < nl; ++k) {
            const int cold_n = layer_colds[k];
            n_hot.push_back(n_exp - cold_n);
            h_bytes += layer_blobs[k] * static_cast<uint64_t>(n_exp - cold_n);
        }
        const double hot_share = h_bytes <= budget ? 1.0 : static_cast<double>(budget) / static_cast<double>(h_bytes);
        uint64_t left = budget;
        out_pinned.assign(nl, 0);
        for (size_t k = 0; k < nl; ++k) {
            out_pinned[k] = static_cast<int>(n_hot[k] * hot_share);
            left -= std::min<uint64_t>(left, layer_blobs[k] * static_cast<uint64_t>(out_pinned[k]));
        }
        for (size_t k = 0; k < nl && hot_share >= 1.0; ++k) {
            const int more = static_cast<int>(
                std::min<uint64_t>(static_cast<uint64_t>(n_exp - out_pinned[k]), left / layer_blobs[k]));
            out_pinned[k] += more;
            left -= layer_blobs[k] * static_cast<uint64_t>(more);
        }
        return h_bytes;
    };

    std::mt19937_64 rng(0x5EED1234ull);
    for (int trial = 0; trial < 200; ++trial) {
        const int nl = 1 + static_cast<int>(rng() % 48);
        const int ne = 1 + static_cast<int>(rng() % 288);
        std::vector<uint64_t> r_blobs(static_cast<size_t>(nl));
        std::vector<int> r_colds(static_cast<size_t>(nl));
        uint64_t total_bytes = 0;
        uint64_t est_hot = 0;
        for (int k = 0; k < nl; ++k) {
            r_blobs[static_cast<size_t>(k)] = 4096ull * (1ull + (rng() % 3000ull));
            r_colds[static_cast<size_t>(k)] = static_cast<int>(rng() % static_cast<uint64_t>(ne + 1));
            total_bytes += r_blobs[static_cast<size_t>(k)] * static_cast<uint64_t>(ne);
            est_hot += r_blobs[static_cast<size_t>(k)] * static_cast<uint64_t>(ne - r_colds[static_cast<size_t>(k)]);
        }
        // Span budgets across 0, sub-hot, exact hot, hot+partial cold, and >= total_bytes.
        uint64_t budget = 0;
        switch (trial % 6) {
            case 0: budget = 0; break;
            case 1: budget = est_hot > 0 ? (rng() % est_hot) : 0; break;
            case 2: budget = est_hot; break;
            case 3: budget = est_hot + (total_bytes > est_hot ? (rng() % (total_bytes - est_hot)) : 0); break;
            case 4: budget = total_bytes; break;
            default: budget = total_bytes + (rng() % (4ull * kGiB)); break;
        }
        std::vector<int> legacy_pinned;
        const uint64_t legacy_hb = legacy_inline_planner(r_blobs, r_colds, ne, budget, legacy_pinned);
        std::vector<PinLayerPlan> cur_plan;
        const uint64_t cur_hb = plan_arena_pin_counts(r_blobs, r_colds, ne, budget, cur_plan);
        bool match = (legacy_hb == cur_hb) && (cur_plan.size() == legacy_pinned.size());
        for (size_t k = 0; match && k < cur_plan.size(); ++k) {
            if (cur_plan[k].n_pinned != legacy_pinned[k]) match = false;
            if (cur_plan[k].pinned_bytes != r_blobs[k] * static_cast<uint64_t>(legacy_pinned[k])) match = false;
        }
        CHECK(match);
    }

    // Malformed-input guard checks (clamp out-of-range cold_n; skip blob == 0 without dividing by zero).
    {
        std::vector<uint64_t> bad_blobs = {0ull, 4096ull, 8192ull};
        std::vector<int> bad_colds = {-5, 20, 4};
        std::vector<PinLayerPlan> guard_plan;
        const uint64_t hb = plan_arena_pin_counts(bad_blobs, bad_colds, 8, 1024ull * 1024ull, guard_plan);
        CHECK(guard_plan.size() == 3);
        CHECK(hb == 8192ull * 4ull);
        CHECK(guard_plan[0].n_hot == 8 && guard_plan[0].n_pinned == 8 && guard_plan[0].pinned_bytes == 0);
        CHECK(guard_plan[1].n_hot == 0 && guard_plan[1].n_pinned == 8 && guard_plan[1].pinned_bytes == 8 * 4096ull);
        CHECK(guard_plan[2].n_hot == 4 && guard_plan[2].n_pinned == 8 && guard_plan[2].pinned_bytes == 8 * 8192ull);
    }

    // Verify ExpertArena::pin_hot with saturated-0 policy makes zero CUDA calls and leaves pinned_bytes == 0.
    std::vector<ArenaLayerSpec> spec(2);
    spec[1].moe = true;
    spec[1].gate_bytes = 512;
    spec[1].up_bytes = 512;
    spec[1].down_bytes = 512;
    spec[1].gu_type = 21;
    spec[1].d_type = 23;
    ExpertArena arena;
    std::string err;
    CHECK(arena.reserve_layout(spec, 8, err));
    // Force reserve_bytes > raw_cap so effective budget saturates to 0 without invoking cudaHostRegister.
    set_env_var("SEIDAN_PIN_GIB", nullptr);
    set_env_var("SPARSION_PIN_GIB", nullptr);
    set_env_var("STRATA_GLM_PIN_GIB", nullptr);
    arena.pin_hot(PinBudgetPolicy{100ull * kGiB, true});
    CHECK(arena.pinned_bytes() == 0);
    CHECK(arena.layer(1).n_pinned == 0);
    arena.close();

    // OS physical RAM query sanity check (pure Win32/POSIX, no CUDA).
    const uint64_t phys = query_phys_ram_bytes();
    CHECK(phys > 0);
    std::printf("INFO observed_phys_ram_gib=%.3f\n", static_cast<double>(phys) / static_cast<double>(kGiB));
}

}  // namespace

int main() {
    test_default_policy_legacy_exact();
    test_host_policy_phys_ram_clamps();
    test_host_policy_env_edge_cases();
    test_layout_validation_and_abi();
    test_pin_planner_and_zero_budget_arena();

    if (g_fail == 0) {
        std::printf("host_kv_budget_test PASS (%d checks)\n", g_pass);
        return 0;
    }
    std::fprintf(stderr, "host_kv_budget_test FAIL (%d failed, %d passed)\n", g_fail, g_pass);
    return 1;
}
