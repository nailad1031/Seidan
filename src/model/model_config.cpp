// src/model/model_config.cpp - ModelConfig from an opened Model, and the Glm53Arch conformance report.
#include "seidan/model/model_config.hpp"

#include "strata/glm/glm53_arch.hpp"
#include "strata/glm/model.hpp"

namespace seidan::model {
namespace {

using strata::glm::Glm53Arch;

// Report order; glm53_mismatches() below checks the fields in exactly this order.
constexpr const char* kCompared[] = {
    "n_layer_main", "n_nextn",        "n_dense_leading", "n_embd",         "n_hc",           "n_head",
    "kda_head_dim", "ssm_conv_kernel", "q_lora_rank",    "kv_lora_rank",   "mla_key_length", "mla_value_length",
    "idx_head_count", "idx_key_length", "idx_top_k",     "idx_kpool",      "n_ff_dense",     "n_expert",
    "n_expert_used", "n_ff_expert",    "vocab_size",
};
constexpr size_t kComparedCount = sizeof(kCompared) / sizeof(kCompared[0]);

} // namespace

ModelConfig make_model_config(const strata::glm::Model& model) noexcept {
    const strata::glm::Hparams& h = model.hparams;
    ModelConfig c{};
    c.n_layer_main = h.main_block_count;
    c.n_nextn = h.nextn_predict_layers;
    c.n_dense_leading = h.leading_dense_block_count;
    c.context_length = h.context_length;
    c.vocab_size = h.vocab_size;
    c.n_embd = h.embedding_length;
    c.n_hc = h.hyper_connection_count;
    c.n_head = h.attention_head_count;
    c.kda_head_dim = h.kda_head_dim;
    c.ssm_conv_kernel = h.ssm_conv_kernel;
    c.q_lora_rank = h.attention_q_lora_rank;
    c.kv_lora_rank = h.attention_kv_lora_rank;
    c.mla_key_length = h.attention_key_length_mla;
    c.mla_value_length = h.attention_value_length_mla;
    c.idx_head_count = h.attention_indexer_head_count;
    c.idx_key_length = h.attention_indexer_key_length;
    c.idx_top_k = h.attention_indexer_top_k;
    c.idx_kpool = h.attention_indexer_kpool;
    c.n_ff_dense = h.feed_forward_length;
    c.n_expert = h.expert_count;
    c.n_expert_used = h.expert_used_count;
    c.n_ff_expert = h.expert_feed_forward_length;
    c.expert_weights_scale = h.expert_weights_scale;
    c.rms_eps = h.attention_layer_norm_rms_epsilon;
    c.norm_eps = h.attention_layer_norm_epsilon;
    c.hc_eps = h.hyper_connection_epsilon;
    c.kda_gate_lower_bound = h.kda_gate_lower_bound;
    return c;
}

size_t glm53_compared_field_count() noexcept { return kComparedCount; }

const char* glm53_compared_field(size_t i) noexcept { return i < kComparedCount ? kCompared[i] : nullptr; }

std::vector<const char*> glm53_mismatches(const ModelConfig& c) {
    using A = Glm53Arch;
    const bool differs[kComparedCount] = {
        c.n_layer_main != A::kMainLayers,
        c.n_nextn < 0 || c.n_nextn > A::kNextNMax,
        c.n_dense_leading != A::kDenseLeading,
        c.n_embd != A::kEmbd,
        c.n_hc != A::kHc,
        c.n_head != A::kKdaHeads || c.n_head != A::kMlaHeads,
        c.kda_head_dim != A::kKdaDim,
        c.ssm_conv_kernel != A::kConv,
        c.q_lora_rank != A::kQLora,
        c.kv_lora_rank != A::kLatent,
        c.mla_key_length != A::kMlaHead,
        c.mla_value_length != A::kMlaHead,
        c.idx_head_count != A::kIdxHeads,
        c.idx_key_length != A::kIdxDim,
        c.idx_top_k != int64_t(A::kTopPools) * A::kPool,
        c.idx_kpool != A::kPool,
        c.n_ff_dense != A::kFfDense,
        c.n_expert != A::kExperts,
        c.n_expert_used != A::kExpertsUsed,
        c.n_ff_expert != A::kFfExpert,
        c.vocab_size != A::kVocab,
    };
    std::vector<const char*> out;
    for (size_t i = 0; i < kComparedCount; ++i)
        if (differs[i]) out.push_back(kCompared[i]);
    return out;
}

} // namespace seidan::model
