// src/glm/prefill_admission_test.cpp - host-only tests for Dense/Expert MMQ and native INT8 TC
// admission + dispatch decisions (no CUDA headers, no GPU, no model).
#include "strata/glm/prefill_dense_mmq.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace {

int failures = 0;

#define CHECK(cond)                                                                                     \
    do {                                                                                                \
        if (!(cond)) {                                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
            ++failures;                                                                                 \
        }                                                                                               \
    } while (0)

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

struct ScopedEnvReset {
    std::vector<std::string> names;
    std::vector<std::optional<std::string>> saved;

    explicit ScopedEnvReset(std::initializer_list<const char*> keys) {
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
        for (const char* k : keys) {
            names.emplace_back(k);
            if (const char* v = std::getenv(k)) saved.emplace_back(std::string(v));
            else saved.emplace_back(std::nullopt);
            set_env_var(k, nullptr);
        }
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    }
    ~ScopedEnvReset() {
        for (size_t i = 0; i < names.size(); ++i) {
            set_env_var(names[i].c_str(), saved[i] ? saved[i]->c_str() : nullptr);
        }
    }
};

void test_cc_table() {
    using namespace strata::glm;
    using namespace strata::kernels;

    struct CcCase {
        int major;
        int minor;
        bool mmq_ok;
        bool native_tc_ok;
    };
    const CcCase cases[] = {
        {7, 0, false, false},
        {7, 5, false, false},
        {8, 0, false, false},
        {8, 6, false, false},
        {8, 9, false, false},
        {9, 0, false, false},
        {10, 0, false, false},
        {12, 0, true, true},
        {12, 1, false, true},
    };

    for (const auto& c : cases) {
        CHECK(PrefillDenseMmq::supports_cc(c.major, c.minor) == c.mmq_ok);

        PrefillMmqResolveInput dense_in;
        dense_in.default_on = true;
        dense_in.cc_major = c.major;
        dense_in.cc_minor = c.minor;
        const PrefillMmqResolution dr = resolve_prefill_mmq(dense_in);
        CHECK(dr.requested == true);
        CHECK(dr.effective == c.mmq_ok);
        CHECK(dr.source == PrefillMmqSource::Default);
        CHECK(std::strcmp(dr.reason, c.mmq_ok ? "enabled" : "requires_sm_120") == 0);

        const NativeInt8TcProbe tp = resolve_native_int8_tc(
            0, c.major, c.minor, /*attr_ok=*/c.major >= 12, /*bin=*/120, /*ptx=*/120, /*env_disabled=*/false);
        CHECK(tp.hardware_ok == c.native_tc_ok);
        CHECK(tp.available == c.native_tc_ok);
        CHECK(std::strcmp(tp.reason, c.native_tc_ok ? "enabled" : "requires_sm_120") == 0);
    }

    // CC 12.0 with lower PTX JIT (e.g. binaryVersion=120, ptxVersion=89/80/70) must reject native INT8 TC.
    for (int low_ptx : {70, 75, 80, 86, 89, 90, 100}) {
        const NativeInt8TcProbe tp = resolve_native_int8_tc(
            0, 12, 0, /*attr_ok=*/true, /*bin=*/120, /*ptx=*/low_ptx, /*env_disabled=*/false);
        CHECK(tp.hardware_ok == true);
        CHECK(tp.image_ok == false);
        CHECK(tp.available == false);
        CHECK(tp.binary_version == 120);
        CHECK(tp.ptx_version == low_ptx);
        CHECK(std::strcmp(tp.reason, "image_unavailable") == 0);
    }

    // CC 12.0 with missing image attribute (e.g. cudaErrorNoKernelImageForDevice).
    {
        const NativeInt8TcProbe tp = resolve_native_int8_tc(
            0, 12, 0, /*attr_ok=*/false, /*bin=*/120, /*ptx=*/120, /*env_disabled=*/false);
        CHECK(tp.hardware_ok == true);
        CHECK(tp.image_ok == false);
        CHECK(tp.available == false);
        CHECK(tp.binary_version == 0);
        CHECK(tp.ptx_version == 0);
        CHECK(std::strcmp(tp.reason, "image_unavailable") == 0);
    }

    // CC 12.0 with lower binary version despite high PTX.
    {
        const NativeInt8TcProbe tp = resolve_native_int8_tc(
            0, 12, 0, /*attr_ok=*/true, /*bin=*/89, /*ptx=*/120, /*env_disabled=*/false);
        CHECK(tp.image_ok == false);
        CHECK(tp.available == false);
        CHECK(std::strcmp(tp.reason, "image_unavailable") == 0);
    }
}

void test_mmq_precedence_switch_and_validate() {
    using namespace strata::glm;

    ScopedEnvReset guard({
        "SEIDAN_PREFILL_DENSE_MMQ",
        "SPARSION_PREFILL_DENSE_MMQ",
        "STRATA_GLM_PREFILL_DENSE_MMQ",
    });

    // Env precedence: SEIDAN_ > SPARSION_ > STRATA_GLM_ > default ON.
    {
        const auto none = lookup_prefill_dense_mmq_env();
        CHECK(none.value == nullptr && none.name == nullptr);

        set_env_var("STRATA_GLM_PREFILL_DENSE_MMQ", "0");
        auto l1 = lookup_prefill_dense_mmq_env();
        CHECK(l1.value != nullptr && std::strcmp(l1.value, "0") == 0 &&
              l1.name != nullptr && std::strcmp(l1.name, "STRATA_GLM_PREFILL_DENSE_MMQ") == 0);

        set_env_var("SPARSION_PREFILL_DENSE_MMQ", "1");
        auto l2 = lookup_prefill_dense_mmq_env();
        CHECK(l2.value != nullptr && std::strcmp(l2.value, "1") == 0 &&
              l2.name != nullptr && std::strcmp(l2.name, "SPARSION_PREFILL_DENSE_MMQ") == 0);

        set_env_var("SEIDAN_PREFILL_DENSE_MMQ", "0");
        auto l3 = lookup_prefill_dense_mmq_env();
        CHECK(l3.value != nullptr && std::strcmp(l3.value, "0") == 0 &&
              l3.name != nullptr && std::strcmp(l3.name, "SEIDAN_PREFILL_DENSE_MMQ") == 0);

        // Resolve using matched env on sm_120: env 0 disables and disables validate.
        PrefillMmqResolveInput in;
        in.default_on = true;
        in.env_value = l3.value;
        in.env_name = l3.name;
        in.validate_requested = true;
        in.cc_major = 12;
        in.cc_minor = 0;
        const auto r = resolve_prefill_mmq(in);
        CHECK(!r.requested && !r.effective && !r.validate_effective);
        CHECK(r.source == PrefillMmqSource::Env && r.env_name == "SEIDAN_PREFILL_DENSE_MMQ");
        CHECK(std::strcmp(r.reason, "requested_off") == 0);

        // Explicit CLI 1 overrides SEIDAN_PREFILL_DENSE_MMQ=0 on sm_120.
        in.explicit_request = true;
        const auto r_cli_on = resolve_prefill_mmq(in);
        CHECK(r_cli_on.requested && r_cli_on.effective && r_cli_on.validate_effective);
        CHECK(r_cli_on.source == PrefillMmqSource::Explicit);
        CHECK(std::strcmp(r_cli_on.reason, "enabled") == 0);

        // Explicit CLI 1 overrides env on sm_70 -> still effective OFF and validate OFF.
        in.cc_major = 7;
        in.cc_minor = 0;
        const auto r_v100_on = resolve_prefill_mmq(in);
        CHECK(r_v100_on.requested && !r_v100_on.effective && !r_v100_on.validate_effective);
        CHECK(r_v100_on.source == PrefillMmqSource::Explicit);
        CHECK(std::strcmp(r_v100_on.reason, "requires_sm_120") == 0);

        // Explicit CLI 0 on sm_70 -> reason is requested_off (not requires_sm_120).
        in.explicit_request = false;
        const auto r_v100_off = resolve_prefill_mmq(in);
        CHECK(!r_v100_off.requested && !r_v100_off.effective && !r_v100_off.validate_effective);
        CHECK(std::strcmp(r_v100_off.reason, "requested_off") == 0);
    }

    // Existing integer interpretation for env ("2" -> ON, "0" -> OFF, "invalid" -> atoi==0 -> OFF).
    {
        PrefillMmqResolveInput in;
        in.default_on = true;
        in.cc_major = 12;
        in.cc_minor = 0;
        in.env_name = "SEIDAN_PREFILL_DENSE_MMQ";
        in.env_value = "2";
        CHECK(resolve_prefill_mmq(in).effective == true);
        in.env_value = "0";
        CHECK(resolve_prefill_mmq(in).effective == false);
        in.env_value = "off";
        CHECK(resolve_prefill_mmq(in).effective == false);
    }

    // set_switch on non-sm_120 cannot bypass CC guard (Dense & Expert).
    for (bool default_on : {true, false}) {
        PrefillMmqResolveInput sw;
        sw.default_on = default_on;
        sw.explicit_request = true;
        sw.from_switch = true;
        sw.validate_requested = default_on;
        sw.cc_major = 8;
        sw.cc_minor = 9;
        const auto r = resolve_prefill_mmq(sw);
        CHECK(r.requested == true);
        CHECK(r.effective == false);
        CHECK(r.validate_effective == false);
        CHECK(r.source == PrefillMmqSource::Switch);
        CHECK(std::strcmp(r.reason, "requires_sm_120") == 0);
    }

    // Expert MMQ contract 1 requires native_grouped_tc even on sm_120.
    {
        PrefillMmqResolveInput exp;
        exp.default_on = false;
        exp.explicit_request = true;
        exp.cc_major = 12;
        exp.cc_minor = 0;
        exp.extra_requirement_ok = false;
        exp.extra_requirement_reason = "native_grouped_tc_unavailable";
        const auto r_blocked = resolve_prefill_mmq(exp);
        CHECK(r_blocked.requested && !r_blocked.effective);
        CHECK(std::strcmp(r_blocked.reason, "native_grouped_tc_unavailable") == 0);

        exp.extra_requirement_reason = "env_off";
        const auto r_env_off = resolve_prefill_mmq(exp);
        CHECK(r_env_off.requested && !r_env_off.effective);
        CHECK(std::strcmp(r_env_off.reason, "env_off") == 0);

        exp.extra_requirement_ok = true;
        const auto r_ok = resolve_prefill_mmq(exp);
        CHECK(r_ok.requested && r_ok.effective);
        CHECK(std::strcmp(r_ok.reason, "enabled") == 0);
    }
}

void test_m3_diagnostic_switch() {
    using namespace strata::kernels;

    // Pure value parser: OFF direction only.
    CHECK(native_int8_tc_env_forces_off(nullptr) == false);
    CHECK(native_int8_tc_env_forces_off("") == false);
    CHECK(native_int8_tc_env_forces_off("1") == false);
    CHECK(native_int8_tc_env_forces_off("2") == false);
    CHECK(native_int8_tc_env_forces_off("0") == true);

    ScopedEnvReset guard({
        "SEIDAN_NATIVE_INT8_TC",
        "SPARSION_NATIVE_INT8_TC",
        "STRATA_GLM_NATIVE_INT8_TC",
    });

    // Unset -> not disabled.
    {
        const auto e = read_native_int8_tc_env();
        CHECK(!e.disabled && e.name == nullptr);
    }

    // Legacy STRATA_GLM_NATIVE_INT8_TC=0 disables on sm_120 with reason=env_off.
    set_env_var("STRATA_GLM_NATIVE_INT8_TC", "0");
    {
        const auto e = read_native_int8_tc_env();
        CHECK(e.disabled && e.name != nullptr && std::strcmp(e.name, "STRATA_GLM_NATIVE_INT8_TC") == 0);
        const auto p = resolve_native_int8_tc(0, 12, 0, true, 120, 120, e.disabled, e.name);
        CHECK(!p.available && p.env_disabled && p.hardware_ok && p.image_ok);
        CHECK(p.binary_version == 120 && p.ptx_version == 120);
        CHECK(std::strcmp(p.reason, "env_off") == 0);
    }

    // SPARSION_NATIVE_INT8_TC=0 takes precedence over STRATA_GLM_.
    set_env_var("SPARSION_NATIVE_INT8_TC", "0");
    {
        const auto e = read_native_int8_tc_env();
        CHECK(e.disabled && e.name != nullptr && std::strcmp(e.name, "SPARSION_NATIVE_INT8_TC") == 0);
    }

    // SEIDAN_NATIVE_INT8_TC=1 takes precedence over lower aliases (not disabled),
    // and NEVER forces TC ON on non-sm_120.
    set_env_var("SEIDAN_NATIVE_INT8_TC", "1");
    {
        const auto e = read_native_int8_tc_env();
        CHECK(!e.disabled && e.name == nullptr);
        const auto p_v100 = resolve_native_int8_tc(1, 7, 0, false, 0, 0, e.disabled, e.name);
        CHECK(!p_v100.available && std::strcmp(p_v100.reason, "requires_sm_120") == 0);
        const auto p_5090 = resolve_native_int8_tc(0, 12, 0, true, 120, 120, e.disabled, e.name);
        CHECK(p_5090.available && std::strcmp(p_5090.reason, "enabled") == 0);
    }

    // SEIDAN_NATIVE_INT8_TC=0 disables even on sm_120.
    set_env_var("SEIDAN_NATIVE_INT8_TC", "0");
    {
        const auto e = read_native_int8_tc_env();
        CHECK(e.disabled && e.name != nullptr && std::strcmp(e.name, "SEIDAN_NATIVE_INT8_TC") == 0);
        const auto p_5090 = resolve_native_int8_tc(0, 12, 0, true, 120, 120, e.disabled, e.name);
        CHECK(!p_5090.available && p_5090.env_disabled && std::strcmp(p_5090.reason, "env_off") == 0);
    }
}

void test_dispatch_boundaries() {
    using namespace strata::kernels;

    const int64_t ts[] = {1, 4, 5, 8, 9, 15, 16, 17, 63, 64, 65, 128, 256, 2048};

    // Dense dispatch boundaries & 8-column fallback chunk offsets.
    for (int64_t nt : ts) {
        CHECK(native_gemm_use_tensor_core(nt, true) == (nt >= 64));
        CHECK(native_gemm_use_tensor_core(nt, false) == false);

        const int64_t n_in = 4096;
        const int64_t n_out = 2048;
        int64_t covered = 0;
        for (int64_t c = 0; c < nt; c += 8) {
            const NativeMmvqChunk ch = native_gemm_mmvq_chunk(c, n_in, n_out, nt);
            CHECK(ch.col_offset == c);
            CHECK(ch.q8_block_offset == c * (n_in / 32));
            CHECK(ch.y_offset == c * n_out);
            CHECK(ch.ncols >= 1 && ch.ncols <= 8);
            CHECK(ch.col_offset + ch.ncols <= nt);
            if (c + 8 < nt) CHECK(ch.ncols == 8);
            else CHECK(ch.ncols == int(nt - c));
            covered += ch.ncols;
        }
        CHECK(covered == nt);
    }

    // Specific partial-tail checks for T=9, 15, 17, 63, 65.
    CHECK(native_gemm_mmvq_chunk(8, 4096, 2048, 9).ncols == 1);
    CHECK(native_gemm_mmvq_chunk(8, 4096, 2048, 15).ncols == 7);
    CHECK(native_gemm_mmvq_chunk(16, 4096, 2048, 17).ncols == 1);
    CHECK(native_gemm_mmvq_chunk(56, 4096, 2048, 63).ncols == 7);
    CHECK(native_gemm_mmvq_chunk(64, 4096, 2048, 65).ncols == 1);

    // MoE grouped dispatch: Q3 pairs (21|22, 21|23) and Q2 pairs (16, 18|23).
    const std::pair<int, int> supported_pairs[] = {
        {21, 21}, {21, 23}, {22, 21}, {22, 23},  // Q3 / IQ3_S / IQ2_S
        {16, 18}, {16, 23},                      // Q2 / IQ2_XXS / IQ3_XXS / IQ4_XS
    };
    const std::pair<int, int> unsupported_pairs[] = {
        {16, 21}, {17, 21}, {18, 21}, {22, 18}, {22, 22}, {23, 23}, {42, 42}, {14, 14},
    };

    for (auto [gu, d] : supported_pairs) {
        CHECK(native_expert_grouped_tc_pair(gu, d) == true);
        // ce=8 (decode cap) must never select <true>; ce=9 selects <true> iff TC available.
        CHECK(native_expert_grouped_use_tensor_core(gu, d, 8, true) == false);
        CHECK(native_expert_grouped_use_tensor_core(gu, d, 8, false) == false);
        CHECK(native_expert_grouped_use_tensor_core(gu, d, 9, true) == true);
        CHECK(native_expert_grouped_use_tensor_core(gu, d, 9, false) == false);

        // Sweep full T table where moe_batch passes cap_entries = Tm * 8 (even when actual group votes differ).
        for (int64_t t : ts) {
            const int64_t cap_entries = t * 8;
            CHECK(native_expert_grouped_use_tensor_core(gu, d, cap_entries, true) == (cap_entries > 8));
            CHECK(native_expert_grouped_use_tensor_core(gu, d, cap_entries, false) == false);
        }

        // Capacity > actual entries (e.g. cap=2048*8, actual votes=15/16/17): TC OFF forces <false> DP4A.
        for (int64_t actual_votes : {int64_t(15), int64_t(16), int64_t(17)}) {
            const int64_t cap_entries = 2048 * 8;
            CHECK(cap_entries > actual_votes);
            CHECK(native_expert_grouped_use_tensor_core(gu, d, cap_entries, false) == false);
            CHECK(native_expert_grouped_use_tensor_core(gu, d, cap_entries, true) == true);
        }
    }

    for (auto [gu, d] : unsupported_pairs) {
        CHECK(native_expert_grouped_tc_pair(gu, d) == false);
        CHECK(native_expert_grouped_use_tensor_core(gu, d, 9, true) == false);
        CHECK(native_expert_grouped_use_tensor_core(gu, d, 2048 * 8, true) == false);
        CHECK(native_expert_grouped_use_tensor_core(gu, d, 2048 * 8, false) == false);
    }
}

}  // namespace

int main() {
    test_cc_table();
    test_mmq_precedence_switch_and_validate();
    test_m3_diagnostic_switch();
    test_dispatch_boundaries();
    if (failures) {
        std::fprintf(stderr, "strata-glm-prefill-admission-test: %d FAILED\n", failures);
        return 1;
    }
    std::printf("strata-glm-prefill-admission-test: all checks passed\n");
    return 0;
}
