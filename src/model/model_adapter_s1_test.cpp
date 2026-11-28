// src/model/model_adapter_s1_test.cpp - host test of the additive model-adapter pieces (no GPU, no model file).
//
//   1. strata::glm::Glm53Arch: every value against a literal, and against the existing header name (value and
//      decltype); the values that live only inside a .cu file today are pinned to their literal (the table below);
//   2. the ABI / file-format boundaries whose relation to the shape is a contract (they are not derived from
//      Glm53Arch, only checked against it);
//   3. seidan::model::ModelRegistry: one GLM entry, exact-match lookup;
//   4. seidan::model::ModelConfig from synthetic Model fixtures (NextN 0 / 1, expert_used_count 8 / not 8,
//      vocab_size 154880 / not), and the Glm53Arch conformance report, which only reports;
//   5. the record of which layer refuses each reported difference today (Model::validate, Engine::open, the V100 /
//      CPU expert tiers) or that none does.  This is the current contract written down, not a rule enforced here.
#include "seidan/model/model_config.hpp"
#include "seidan/model/model_registry.hpp"
#include "strata/glm/glm53_arch.hpp"

#include "strata/glm/cpu_experts.hpp"
#include "strata/glm/dsa.hpp"
#include "strata/glm/fast_prefill_convert.hpp"
#include "strata/glm/fast_prefill_types.hpp"
#include "strata/glm/kernels.hpp"
#include "strata/glm/kv_quant.hpp"
#include "strata/glm/model.hpp"
#include "strata/glm/token_pf_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

using strata::glm::Glm53Arch;
namespace sm = seidan::model;

// ================================================================================================================
// 1a. Glm53Arch against literals
// ================================================================================================================
#define ARCH_LITERAL(name, literal)                                                                        \
    static_assert(Glm53Arch::name == (literal), "Glm53Arch::" #name " == " #literal);                     \
    static_assert(std::is_same_v<decltype(Glm53Arch::name), const int>, "Glm53Arch::" #name " is const int")

ARCH_LITERAL(kMainLayers, 45);
ARCH_LITERAL(kNextNMax, 1);
ARCH_LITERAL(kDenseLeading, 3);
ARCH_LITERAL(kEmbd, 4096);
ARCH_LITERAL(kHc, 4);
ARCH_LITERAL(kHcMix, 24);
ARCH_LITERAL(kKdaHeads, 64);
ARCH_LITERAL(kKdaDim, 128);
ARCH_LITERAL(kKdaInner, 8192);
ARCH_LITERAL(kConv, 4);
ARCH_LITERAL(kLatent, 512);
ARCH_LITERAL(kMlaHeads, 64);
ARCH_LITERAL(kMlaHead, 256);
ARCH_LITERAL(kIdxHeads, 32);
ARCH_LITERAL(kIdxDim, 128);
ARCH_LITERAL(kPool, 4);
ARCH_LITERAL(kTopPools, 512);
ARCH_LITERAL(kSelCap, 2051);
ARCH_LITERAL(kQLora, 1536);
ARCH_LITERAL(kExperts, 288);
ARCH_LITERAL(kExpertsUsed, 8);
ARCH_LITERAL(kFfDense, 12288);
ARCH_LITERAL(kFfExpert, 2048);
ARCH_LITERAL(kVocab, 154880);
#undef ARCH_LITERAL

// The relations the existing definitions spell as comments or expressions.
static_assert(Glm53Arch::kHcMix == (2 + Glm53Arch::kHc) * Glm53Arch::kHc, "pre hc + post hc + comb hc*hc");
static_assert(Glm53Arch::kKdaInner == Glm53Arch::kKdaHeads * Glm53Arch::kKdaDim, "KDA inner width");
static_assert(Glm53Arch::kSelCap == Glm53Arch::kTopPools * Glm53Arch::kPool + Glm53Arch::kPool - 1, "selection slots");
static_assert(Glm53Arch::kTopPools * Glm53Arch::kPool == 2048, "indexer top_k 2048 = 512 pools of 4");

// ================================================================================================================
// 1b. Glm53Arch against the existing header names: value and decltype
// ================================================================================================================
#define ARCH_SAME(name, old)                                                                               \
    static_assert(Glm53Arch::name == (old), "Glm53Arch::" #name " == " #old);                              \
    static_assert(std::is_same_v<decltype(Glm53Arch::name), decltype(old)>, "decltype(Glm53Arch::" #name   \
                                                                            ") == decltype(" #old ")")

// include/strata/glm/kernels.hpp
ARCH_SAME(kEmbd, strata::glm::kEmbd);
ARCH_SAME(kHc, strata::glm::kHc);
ARCH_SAME(kHcMix, strata::glm::kHcMix);
ARCH_SAME(kKdaHeads, strata::glm::kKdaHeads);
ARCH_SAME(kKdaDim, strata::glm::kKdaDim);
ARCH_SAME(kKdaInner, strata::glm::kKdaInner);
ARCH_SAME(kConv, strata::glm::kConv);
ARCH_SAME(kExperts, strata::glm::kExperts);
ARCH_SAME(kExpertsUsed, strata::glm::kExpertsUsed);
// include/strata/glm/dsa.hpp
ARCH_SAME(kLatent, strata::glm::kLatent);
ARCH_SAME(kMlaHeads, strata::glm::kMlaHeads);
ARCH_SAME(kMlaHead, strata::glm::kMlaHead);
ARCH_SAME(kIdxHeads, strata::glm::kIdxHeads);
ARCH_SAME(kIdxDim, strata::glm::kIdxDim);
ARCH_SAME(kPool, strata::glm::kPool);
ARCH_SAME(kTopPools, strata::glm::kTopPools);
ARCH_SAME(kSelCap, strata::glm::kSelCap);
// include/strata/glm/fast_prefill_convert.hpp (a second, header-local copy of the same shape values)
ARCH_SAME(kKdaHeads, strata::glm::fastpf::kKdaHeads);
ARCH_SAME(kKdaDim, strata::glm::fastpf::kKdaDim);
ARCH_SAME(kKdaInner, strata::glm::fastpf::kKdaInner);
ARCH_SAME(kLatent, strata::glm::fastpf::kLatentDim);
ARCH_SAME(kIdxDim, strata::glm::fastpf::kIndexDim);
ARCH_SAME(kEmbd, strata::glm::fastpf::kEmbd);
ARCH_SAME(kHc, strata::glm::fastpf::kHcStreams);
ARCH_SAME(kVocab, strata::glm::fastpf::kVocab);
#undef ARCH_SAME

// include/strata/glm/cpu_experts.hpp: default member initializers of CpuExpertFormat (int members, not constants).
static_assert(strata::glm::CpuExpertFormat{}.n_embd == Glm53Arch::kEmbd, "CpuExpertFormat::n_embd == kEmbd");
static_assert(strata::glm::CpuExpertFormat{}.n_ff == Glm53Arch::kFfExpert, "CpuExpertFormat::n_ff == kFfExpert");
static_assert(std::is_same_v<decltype(strata::glm::CpuExpertFormat::n_embd), std::remove_const_t<decltype(Glm53Arch::kEmbd)>>,
              "CpuExpertFormat::n_embd is int");
static_assert(std::is_same_v<decltype(strata::glm::CpuExpertFormat::n_ff), std::remove_const_t<decltype(Glm53Arch::kFfExpert)>>,
              "CpuExpertFormat::n_ff is int");

// ================================================================================================================
// 1c. Values another TU cannot see today (file-local in a .cu / .cpp, or behind a CUDA-only header): pinned to
//     their literal.  Wiring them to Glm53Arch is a later step.  Keep this table in step with the source:
//
//     location                                   name (type)                          literal       Glm53Arch
//     src/glm/engine.cu (namespace scope)        kVocab (constexpr int)               154880        kVocab
//     src/glm/engine.cu                          kQLora (constexpr int)               1536          kQLora
//     src/glm/engine.cu                          kFfDense (constexpr int)             12288         kFfDense
//     src/glm/engine.cu                          kFfExpert (constexpr int)            2048          kFfExpert
//     src/glm/v100_tier.cu (anonymous ns)        H (constexpr int)                    4096          kEmbd
//     src/glm/v100_tier.cu V100Tier::format      expert_feed_forward_length literal   2048          kFfExpert
//     src/glm/cpu_experts.cpp from_layer         embedding_length literal             4096          kEmbd
//     src/glm/cpu_experts.cpp from_layer         expert_feed_forward_length literal   2048          kFfExpert
//     src/glm/mtp_moe.cu (anonymous ns)          routes (constexpr int)               8             kExpertsUsed
//     src/glm/mtp_moe.cu                         max_embd (constexpr int)             4096          kEmbd (upper bound)
//     src/glm/mtp_moe.cu                         max_ff (constexpr int)               2048          kFfExpert (upper bound)
//     src/glm/mtp_draft_capture.hpp (CUDA hdr)   hidden_count (static constexpr size_t) 2 * 4096    2 * kEmbd
//     src/glm/mtp_draft_capture.hpp              logits_count (static constexpr size_t) 154880      kVocab
//     src/glm/model.cpp Model::validate          main_block_count literal             45            kMainLayers
//     src/glm/model.cpp Model::validate          nextn_predict_layers upper bound     1             kNextNMax
//     src/glm/model.cpp Model::validate          leading_dense_block_count literal    3             kDenseLeading
//     src/glm/model.cpp Model::validate          embedding_length literal             4096          kEmbd
//     src/glm/model.cpp Model::validate          attention_head_count literal         64            kKdaHeads, kMlaHeads
//     src/glm/model.cpp Model::validate          kda_head_dim literal                 128           kKdaDim
//     src/glm/model.cpp Model::validate          hyper_connection_count literal       4             kHc
//     src/glm/model.cpp Model::validate          expert_count literal                 288           kExperts
//     src/glm/model.cpp Model::validate          ssm_conv_kernel literal              4             kConv
//     src/glm/model.cpp Model::validate          attention_indexer_kpool literal      4             kPool
// ================================================================================================================
namespace unwired {
constexpr int engine_kVocab = 154880, engine_kQLora = 1536, engine_kFfDense = 12288, engine_kFfExpert = 2048;
constexpr int v100_H = 4096, v100_n_ff = 2048, cpu_n_embd = 4096, cpu_n_ff = 2048;
constexpr int mtp_routes = 8, mtp_max_embd = 4096, mtp_max_ff = 2048;
constexpr size_t capture_hidden_count = 2 * 4096, capture_logits_count = 154880;
constexpr int validate_main = 45, validate_nextn_max = 1, validate_dense = 3, validate_embd = 4096, validate_heads = 64,
              validate_kda_dim = 128, validate_hc = 4, validate_experts = 288, validate_conv = 4, validate_kpool = 4;
} // namespace unwired
static_assert(unwired::engine_kVocab == Glm53Arch::kVocab, "engine.cu kVocab");
static_assert(unwired::engine_kQLora == Glm53Arch::kQLora, "engine.cu kQLora");
static_assert(unwired::engine_kFfDense == Glm53Arch::kFfDense, "engine.cu kFfDense");
static_assert(unwired::engine_kFfExpert == Glm53Arch::kFfExpert, "engine.cu kFfExpert");
static_assert(unwired::v100_H == Glm53Arch::kEmbd && unwired::v100_n_ff == Glm53Arch::kFfExpert, "v100_tier.cu H / n_ff");
static_assert(unwired::cpu_n_embd == Glm53Arch::kEmbd && unwired::cpu_n_ff == Glm53Arch::kFfExpert, "cpu_experts.cpp");
static_assert(unwired::mtp_routes == Glm53Arch::kExpertsUsed, "mtp_moe.cu routes");
static_assert(unwired::mtp_max_embd == Glm53Arch::kEmbd && unwired::mtp_max_ff == Glm53Arch::kFfExpert, "mtp_moe.cu bounds");
static_assert(unwired::capture_hidden_count == size_t(2) * Glm53Arch::kEmbd, "mtp_draft_capture.hpp hidden_count");
static_assert(unwired::capture_logits_count == size_t(Glm53Arch::kVocab), "mtp_draft_capture.hpp logits_count");
static_assert(unwired::validate_main == Glm53Arch::kMainLayers && unwired::validate_nextn_max == Glm53Arch::kNextNMax &&
              unwired::validate_dense == Glm53Arch::kDenseLeading && unwired::validate_embd == Glm53Arch::kEmbd &&
              unwired::validate_heads == Glm53Arch::kKdaHeads && unwired::validate_heads == Glm53Arch::kMlaHeads &&
              unwired::validate_kda_dim == Glm53Arch::kKdaDim && unwired::validate_hc == Glm53Arch::kHc &&
              unwired::validate_experts == Glm53Arch::kExperts && unwired::validate_conv == Glm53Arch::kConv &&
              unwired::validate_kpool == Glm53Arch::kPool,
              "model.cpp Model::validate literals");

// ================================================================================================================
// 2. ABI / file-format boundaries: owned by their headers, checked (never derived) here
// ================================================================================================================
static_assert(strata::glm::kFastRouted == Glm53Arch::kExperts, "DLL ABI routed experts == shape experts");
static_assert(static_cast<int64_t>(strata::glm::kFastImageWidth) == Glm53Arch::kEmbd, "DLL image row width == n_embd");
static_assert(strata::glm::kvq::kWidth == Glm53Arch::kLatent, "KV quant row width == latent");
static_assert(strata::glm::token_pf::kExpertsPerToken == Glm53Arch::kExpertsUsed, "token prefetch top-k == experts used");
static_assert(strata::glm::token_pf::kFirstLayer == 3, "token prefetch first MoE layer is L3");
static_assert(strata::glm::token_pf::kFirstLayer == Glm53Arch::kDenseLeading, "token prefetch starts after the dense layers");
// The DLL view keeps 46 rows whether or not the pack has a NextN layer: it is not kMainLayers + n_nextn.
static_assert(strata::glm::kFastViewLayers == 46, "DLL ABI view rows are fixed");

// ================================================================================================================
// runtime checks
// ================================================================================================================
static int g_checks = 0;
static int g_failures = 0;

static void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

// A synthetic Model in memory, shaped as Model::open would leave a GLM-5.3-Flash pack (no file, no tensors).
static strata::glm::Model make_fixture(int64_t nextn, int64_t expert_used, int64_t vocab) {
    using strata::glm::LayerKind;
    strata::glm::Model m;
    m.architecture = "glm5next";
    auto& h = m.hparams;
    h.main_block_count = Glm53Arch::kMainLayers;
    h.nextn_predict_layers = nextn;
    h.block_count = h.main_block_count + nextn;
    h.context_length = 131072;
    h.embedding_length = Glm53Arch::kEmbd;
    h.feed_forward_length = Glm53Arch::kFfDense;
    h.vocab_size = vocab;
    h.attention_head_count = Glm53Arch::kKdaHeads;
    h.attention_q_lora_rank = Glm53Arch::kQLora;
    h.attention_kv_lora_rank = Glm53Arch::kLatent;
    h.rope_dimension_count = 0;
    h.attention_key_length = Glm53Arch::kLatent;
    h.attention_value_length = Glm53Arch::kLatent;
    h.attention_key_length_mla = Glm53Arch::kMlaHead;
    h.attention_value_length_mla = Glm53Arch::kMlaHead;
    h.ssm_conv_kernel = Glm53Arch::kConv;
    h.kda_head_dim = Glm53Arch::kKdaDim;
    h.attention_indexer_head_count = Glm53Arch::kIdxHeads;
    h.attention_indexer_key_length = Glm53Arch::kIdxDim;
    h.attention_indexer_top_k = int64_t(Glm53Arch::kTopPools) * Glm53Arch::kPool;
    h.attention_indexer_kpool = Glm53Arch::kPool;
    h.hyper_connection_count = Glm53Arch::kHc;
    h.hyper_connection_sinkhorn_iterations = 10;
    h.expert_count = Glm53Arch::kExperts;
    h.expert_used_count = expert_used;
    h.expert_group_count = 1;
    h.expert_group_used_count = 1;
    h.expert_gating_func = 2;
    h.expert_feed_forward_length = Glm53Arch::kFfExpert;
    h.expert_shared_count = 1;
    h.expert_shared_feed_forward_length = Glm53Arch::kFfExpert;
    h.leading_dense_block_count = Glm53Arch::kDenseLeading;
    h.attention_layer_norm_rms_epsilon = 1e-5;
    h.attention_layer_norm_epsilon = 2e-5;
    h.kda_gate_lower_bound = -4.0;
    h.hyper_connection_epsilon = 1e-6;
    h.expert_weights_scale = 1.5;
    h.expert_weights_norm = true;
    for (int64_t il = 0; il < h.block_count; ++il) {
        const bool is_nextn = il >= h.main_block_count;
        const bool mla = is_nextn || il % 4 == 3;
        LayerKind k;
        k.attention = mla ? LayerKind::Attention::MLA_DSA : LayerKind::Attention::KDA;
        k.moe = il >= h.leading_dense_block_count;
        k.nextn = is_nextn;
        k.hyper_connection = !is_nextn;
        m.layers.push_back(k);
        h.attention_head_count_kv.push_back(mla ? 1 : 0);
        h.swiglu_clamp_exp.push_back(7.0);
        h.swiglu_clamp_shexp.push_back(7.0);
        h.attention_indexer_types.push_back(true);
    }
    return m;
}

static bool same_names(const std::vector<const char*>& got, const std::vector<const char*>& want) {
    if (got.size() != want.size()) return false;
    for (size_t i = 0; i < got.size(); ++i)
        if (!got[i] || !want[i] || std::strcmp(got[i], want[i]) != 0) return false;
    return true;
}

static void print_names(const char* label, const std::vector<const char*>& v) {
    std::printf("  %s:", label);
    for (const char* s : v) std::printf(" %s", s ? s : "(null)");
    std::printf("\n");
}

// ---- 3. registry ------------------------------------------------------------------------------------------------
static void test_registry() {
    check(sm::model_registry_size() == 1, "registry has exactly one entry");
    const sm::ModelRegistryEntry* e0 = sm::model_registry_entry(0);
    check(e0 != nullptr, "registry entry 0 exists");
    check(sm::model_registry_entry(1) == nullptr, "registry entry 1 is out of range");
    check(sm::model_registry_entry(static_cast<size_t>(-1)) == nullptr, "registry entry SIZE_MAX is out of range");
    if (!e0) return;
    check(e0->family == sm::ModelFamily::glm53_flash, "entry 0 is the GLM-5.3-Flash family");
    check(e0->canonical_arch && std::strcmp(e0->canonical_arch, "glm5next") == 0, "canonical arch is glm5next");
    check(e0->arch_spelling_count == 2, "two accepted spellings");
    if (e0->arch_spelling_count == 2 && e0->arch_spellings) {
        check(std::strcmp(e0->arch_spellings[0], "glm5next") == 0, "spelling 0 is glm5next");
        check(std::strcmp(e0->arch_spellings[1], "glm5-next") == 0, "spelling 1 is glm5-next");
        check(e0->arch_spellings[0] == e0->canonical_arch, "canonical arch is spelling 0");
    }

    const sm::ModelRegistryEntry* a = sm::find_model_by_arch("glm5next");
    const sm::ModelRegistryEntry* b = sm::find_model_by_arch("glm5-next");
    check(a != nullptr && a == e0, "glm5next resolves to entry 0");
    check(b != nullptr && b == a, "glm5-next resolves to the same entry");
    check(sm::find_model_by_arch(std::string("glm5next")) == a, "std::string argument resolves");

    const std::string_view rejected[] = {
        std::string_view(),           // default: null data, size 0
        "",
        "GLM5NEXT",
        "Glm5next",
        "GLM5-NEXT",
        " glm5next",
        "glm5next ",
        "\tglm5next",
        "glm5next\n",
        "glm5-next ",
        "glm5",
        "glm5nex",
        "glm5nextx",
        "glm5_next",
        "glm5 next",
        "glm-5-next",
        "deepseek2",
        std::string_view("glm5next\0", 9),   // embedded NUL: the full length is compared
    };
    for (const std::string_view s : rejected) {
        const bool ok = sm::find_model_by_arch(s) == nullptr;
        if (!ok) std::printf("  unexpected match for \"%.*s\" (size %zu)\n", int(s.size()), s.data() ? s.data() : "", s.size());
        check(ok, "unknown / case / whitespace / empty arch returns nullptr");
    }
}

// ---- 4. ModelConfig ---------------------------------------------------------------------------------------------
static_assert(std::is_trivial_v<sm::ModelConfig> && std::is_standard_layout_v<sm::ModelConfig>, "ModelConfig is a POD");
static_assert(std::is_trivially_copyable_v<sm::ModelConfig>, "ModelConfig copies as bytes");

static void test_make_config() {
    for (int64_t nextn : {int64_t(0), int64_t(1)}) {
        const strata::glm::Model m = make_fixture(nextn, Glm53Arch::kExpertsUsed, Glm53Arch::kVocab);
        const auto& h = m.hparams;
        const sm::ModelConfig c = sm::make_model_config(m);
        check(sm::find_model_by_arch(m.architecture) != nullptr, "fixture arch is registered");
        check(c.n_layer_main == h.main_block_count && c.n_nextn == nextn && c.n_dense_leading == h.leading_dense_block_count,
              "layer counts copied");
        check(c.context_length == h.context_length && c.vocab_size == h.vocab_size && c.n_embd == h.embedding_length &&
                  c.n_hc == h.hyper_connection_count && c.n_head == h.attention_head_count,
              "widths copied");
        check(c.kda_head_dim == h.kda_head_dim && c.ssm_conv_kernel == h.ssm_conv_kernel, "KDA copied");
        check(c.q_lora_rank == h.attention_q_lora_rank && c.kv_lora_rank == h.attention_kv_lora_rank &&
                  c.mla_key_length == h.attention_key_length_mla && c.mla_value_length == h.attention_value_length_mla,
              "MLA copied");
        check(c.idx_head_count == h.attention_indexer_head_count && c.idx_key_length == h.attention_indexer_key_length &&
                  c.idx_top_k == h.attention_indexer_top_k && c.idx_kpool == h.attention_indexer_kpool,
              "indexer copied");
        check(c.n_ff_dense == h.feed_forward_length && c.n_expert == h.expert_count && c.n_expert_used == h.expert_used_count &&
                  c.n_ff_expert == h.expert_feed_forward_length,
              "FFN / MoE copied");
        check(c.expert_weights_scale == h.expert_weights_scale && c.rms_eps == h.attention_layer_norm_rms_epsilon &&
                  c.norm_eps == h.attention_layer_norm_epsilon && c.hc_eps == h.hyper_connection_epsilon &&
                  c.kda_gate_lower_bound == h.kda_gate_lower_bound,
              "numerics copied");
        // the fixture's layer table follows the shape it claims
        int dense = 0, mla = 0, nextn_layers = 0;
        for (const auto& l : m.layers) {
            dense += l.moe ? 0 : 1;
            mla += l.attention == strata::glm::LayerKind::Attention::MLA_DSA ? 1 : 0;
            nextn_layers += l.nextn ? 1 : 0;
        }
        check(int64_t(m.layers.size()) == Glm53Arch::kMainLayers + nextn, "fixture layer count");
        check(dense == Glm53Arch::kDenseLeading, "fixture dense layers");
        check(mla == Glm53Arch::kMainLayers / 4 + int(nextn), "fixture MLA layers (il % 4 == 3, and NextN)");
        check(nextn_layers == int(nextn), "fixture NextN layers");

        const auto mm = sm::glm53_mismatches(c);
        if (!mm.empty()) print_names("unexpected mismatches", mm);
        check(mm.empty(), "GLM-5.3-Flash fixture conforms (NextN 0 and 1)");
    }

    // A default Model (what Model::open leaves after a failure) still converts; every field but n_nextn differs.
    const strata::glm::Model empty;
    const sm::ModelConfig z = sm::make_model_config(empty);
    const bool all_zero =
        z.n_layer_main == 0 && z.n_nextn == 0 && z.n_dense_leading == 0 && z.context_length == 0 &&
        z.vocab_size == 0 && z.n_embd == 0 && z.n_hc == 0 && z.n_head == 0 && z.kda_head_dim == 0 &&
        z.ssm_conv_kernel == 0 && z.q_lora_rank == 0 && z.kv_lora_rank == 0 && z.mla_key_length == 0 &&
        z.mla_value_length == 0 && z.idx_head_count == 0 && z.idx_key_length == 0 && z.idx_top_k == 0 &&
        z.idx_kpool == 0 && z.n_ff_dense == 0 && z.n_expert == 0 && z.n_expert_used == 0 && z.n_ff_expert == 0 &&
        z.expert_weights_scale == 0.0 && z.rms_eps == 0.0 && z.norm_eps == 0.0 && z.hc_eps == 0.0 &&
        z.kda_gate_lower_bound == 0.0;
    check(all_zero, "default Model gives the all-zero ModelConfig");
    const auto zm = sm::glm53_mismatches(z);
    check(zm.size() == sm::glm53_compared_field_count() - 1, "all-zero config: every compared field but n_nextn differs");
}

// ---- 5. the conformance report and the current refusal layers ---------------------------------------------------
enum Refuser : unsigned {
    kNone = 0,                  // not pinned to the Glm53Arch constant by the 3 baseline layers below
    kModelValidate = 1u << 0,   // src/glm/model.cpp Model::validate (Model::open fails)
    kEngineOpen = 1u << 1,      // src/glm/engine.cu Engine::open geometry check
    kExpertTiers = 1u << 2,     // V100Tier::format / CpuExpertFormat::from_layer, only when that tier is enabled
};

struct ContractRow {
    const char* field;
    int64_t sm::ModelConfig::*member;
    unsigned refused_by;
};

// The current contract, field by field (in glm53_compared_field() order).  For values that satisfy range and
// structural consistency rules (e.g. Model::validate still checks positive bounds and idx_top_k % idx_kpool == 0),
// this table records which of the 3 baseline layers (Model::validate, Engine::open, V100/CPU expert tiers) pin
// the field to the Glm53Arch reference dimension.  Optional paths such as Fast Prefill's build_model_table() apply
// their own fixed-dimension checks outside this baseline table.  A field with kNone is not pinned to Glm53Arch by
// those 3 baseline layers today.
static const ContractRow kContract[] = {
    {"n_layer_main", &sm::ModelConfig::n_layer_main, kModelValidate},
    {"n_nextn", &sm::ModelConfig::n_nextn, kModelValidate},
    {"n_dense_leading", &sm::ModelConfig::n_dense_leading, kModelValidate},
    {"n_embd", &sm::ModelConfig::n_embd, kModelValidate | kEngineOpen | kExpertTiers},
    {"n_hc", &sm::ModelConfig::n_hc, kModelValidate | kEngineOpen},
    {"n_head", &sm::ModelConfig::n_head, kModelValidate},
    {"kda_head_dim", &sm::ModelConfig::kda_head_dim, kModelValidate | kEngineOpen},
    {"ssm_conv_kernel", &sm::ModelConfig::ssm_conv_kernel, kModelValidate},
    {"q_lora_rank", &sm::ModelConfig::q_lora_rank, kNone},
    {"kv_lora_rank", &sm::ModelConfig::kv_lora_rank, kEngineOpen},
    {"mla_key_length", &sm::ModelConfig::mla_key_length, kNone},
    {"mla_value_length", &sm::ModelConfig::mla_value_length, kNone},
    {"idx_head_count", &sm::ModelConfig::idx_head_count, kNone},
    {"idx_key_length", &sm::ModelConfig::idx_key_length, kNone},
    {"idx_top_k", &sm::ModelConfig::idx_top_k, kNone},
    {"idx_kpool", &sm::ModelConfig::idx_kpool, kModelValidate},
    {"n_ff_dense", &sm::ModelConfig::n_ff_dense, kNone},
    {"n_expert", &sm::ModelConfig::n_expert, kModelValidate | kEngineOpen},
    {"n_expert_used", &sm::ModelConfig::n_expert_used, kEngineOpen},
    {"n_ff_expert", &sm::ModelConfig::n_ff_expert, kExpertTiers},
    {"vocab_size", &sm::ModelConfig::vocab_size, kNone},
};
constexpr size_t kContractRows = sizeof(kContract) / sizeof(kContract[0]);

static void test_contract_table() {
    check(kContractRows == sm::glm53_compared_field_count(), "contract table covers every compared field");
    for (size_t i = 0; i < kContractRows; ++i) {
        const char* f = sm::glm53_compared_field(i);
        check(f && std::strcmp(f, kContract[i].field) == 0, "contract table follows the report order");
    }
    check(sm::glm53_compared_field(kContractRows) == nullptr, "compared field past the end is nullptr");

    // Diagnostic-only check: changing one field by arbitrary deltas reports exactly that field without throwing
    // (does not test Model::validate range/divisibility or optional Fast Prefill guards).
    const sm::ModelConfig base = sm::make_model_config(make_fixture(1, Glm53Arch::kExpertsUsed, Glm53Arch::kVocab));
    for (const ContractRow& row : kContract) {
        for (int64_t delta : {int64_t(1), int64_t(-1), int64_t(1000)}) {
            sm::ModelConfig c = base;
            c.*row.member += delta;
            if (row.member == &sm::ModelConfig::n_nextn && c.n_nextn >= 0 && c.n_nextn <= Glm53Arch::kNextNMax) continue;
            const auto mm = sm::glm53_mismatches(c);
            const bool ok = same_names(mm, {row.field});
            if (!ok) {
                std::printf("  field %s delta %lld:\n", row.field, static_cast<long long>(delta));
                print_names("got", mm);
            }
            check(ok, "a single-field difference reports exactly that field");
        }
    }

    // Fields not pinned to the Glm53Arch constant by the 3 baseline layers (Model::validate / Engine::open / tiers).
    std::vector<const char*> unpinned;
    for (const ContractRow& row : kContract)
        if (row.refused_by == kNone) unpinned.push_back(row.field);
    const bool gap_ok = same_names(unpinned, {"q_lora_rank", "mla_key_length", "mla_value_length", "idx_head_count",
                                              "idx_key_length", "idx_top_k", "n_ff_dense", "vocab_size"});
    if (!gap_ok) print_names("unpinned", unpinned);
    check(gap_ok, "baseline-unpinned fields: q_lora, MLA head, indexer heads / dim / top-k, dense ff, vocab");

    // Engine::open's geometry check is these six (and only these).
    std::vector<const char*> engine;
    for (const ContractRow& row : kContract)
        if (row.refused_by & kEngineOpen) engine.push_back(row.field);
    check(same_names(engine, {"n_embd", "n_hc", "kda_head_dim", "kv_lora_rank", "n_expert", "n_expert_used"}),
          "Engine::open checks embd, hc, KDA dim, latent, experts, experts used");

    // expert_used_count: Model::validate accepts 1..expert_count, only Engine::open pins 8.
    for (const ContractRow& row : kContract)
        if (row.member == &sm::ModelConfig::n_expert_used)
            check(row.refused_by == kEngineOpen, "expert_used_count is pinned by Engine::open only");
}

static void test_fixture_variants() {
    struct Variant {
        int64_t nextn, expert_used, vocab;
        std::vector<const char*> want;
    };
    const Variant variants[] = {
        {0, 8, 154880, {}},
        {1, 8, 154880, {}},
        {0, 6, 154880, {"n_expert_used"}},
        {1, 16, 154880, {"n_expert_used"}},
        {1, 8, 151552, {"vocab_size"}},
        {0, 8, 200000, {"vocab_size"}},
        {1, 6, 151552, {"n_expert_used", "vocab_size"}},
        {0, 288, 1, {"n_expert_used", "vocab_size"}},
    };
    for (const Variant& v : variants) {
        const strata::glm::Model m = make_fixture(v.nextn, v.expert_used, v.vocab);
        const auto mm = sm::glm53_mismatches(sm::make_model_config(m));
        const bool ok = same_names(mm, v.want);
        if (!ok) {
            std::printf("  variant nextn %lld used %lld vocab %lld:\n", static_cast<long long>(v.nextn),
                        static_cast<long long>(v.expert_used), static_cast<long long>(v.vocab));
            print_names("got", mm);
        }
        check(ok, "fixture variant reports the expected fields");
    }

    // n_nextn outside [0, kNextNMax]; n_head is checked against both the KDA and the MLA head count.
    sm::ModelConfig c = sm::make_model_config(make_fixture(0, 8, 154880));
    c.n_nextn = 2;
    check(same_names(sm::glm53_mismatches(c), {"n_nextn"}), "NextN 2 is reported");
    c.n_nextn = -1;
    check(same_names(sm::glm53_mismatches(c), {"n_nextn"}), "NextN -1 is reported");
    c.n_nextn = 0;
    c.n_head = 32;
    check(same_names(sm::glm53_mismatches(c), {"n_head"}), "head count 32 is reported");
}

int main() {
    test_registry();
    test_make_config();
    test_contract_table();
    test_fixture_variants();
    if (g_failures) {
        std::printf("model_adapter_s1_test: %d of %d checks FAILED\n", g_failures, g_checks);
        return 1;
    }
    std::printf("model_adapter_s1_test: PASS (%d checks)\n", g_checks);
    return 0;
}
