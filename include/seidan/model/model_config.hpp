// include/seidan/model/model_config.hpp - a read-only, model-independent view of an opened pack's shape.
//
// ModelConfig is a plain struct of scalars made from a strata::glm::Model that Model::open has already accepted.
// It adds no parsing and no acceptance rule of its own: the loader (Model::open / Model::validate) and the engine
// (Engine::open) keep deciding what is accepted.  Its fields are only the values the current GLM-5.3-Flash path
// reads; the per-layer arrays (layer kinds, SwiGLU clamps, ...) stay on Model and are not copied.
//
// glm53_mismatches() reports, by field name, where a ModelConfig differs from the compile-time shape in
// strata::glm::Glm53Arch.  It never refuses anything: it is a diagnostic for tests and logs.  Which layer refuses a
// given difference today (if any) is recorded by the host test, not decided here.
//
// C++17, no virtual functions, no std::function, no registration at start-up.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::glm {
class Model;
} // namespace strata::glm

namespace seidan::model {

// A POD (trivial and standard-layout): `ModelConfig c{};` is all zeros.
struct ModelConfig {
    // layers
    int64_t n_layer_main;            // hparams.main_block_count
    int64_t n_nextn;                 // hparams.nextn_predict_layers
    int64_t n_dense_leading;         // hparams.leading_dense_block_count
    // widths
    int64_t context_length;          // hparams.context_length
    int64_t vocab_size;              // hparams.vocab_size
    int64_t n_embd;                  // hparams.embedding_length
    int64_t n_hc;                    // hparams.hyper_connection_count
    int64_t n_head;                  // hparams.attention_head_count (KDA and MLA heads)
    // KDA
    int64_t kda_head_dim;            // hparams.kda_head_dim
    int64_t ssm_conv_kernel;         // hparams.ssm_conv_kernel
    // MLA + DSA indexer
    int64_t q_lora_rank;             // hparams.attention_q_lora_rank
    int64_t kv_lora_rank;            // hparams.attention_kv_lora_rank
    int64_t mla_key_length;          // hparams.attention_key_length_mla
    int64_t mla_value_length;        // hparams.attention_value_length_mla
    int64_t idx_head_count;          // hparams.attention_indexer_head_count
    int64_t idx_key_length;          // hparams.attention_indexer_key_length
    int64_t idx_top_k;               // hparams.attention_indexer_top_k
    int64_t idx_kpool;               // hparams.attention_indexer_kpool
    // FFN / MoE
    int64_t n_ff_dense;              // hparams.feed_forward_length
    int64_t n_expert;                // hparams.expert_count
    int64_t n_expert_used;           // hparams.expert_used_count
    int64_t n_ff_expert;             // hparams.expert_feed_forward_length
    double expert_weights_scale;     // hparams.expert_weights_scale
    // numerics
    double rms_eps;                  // hparams.attention_layer_norm_rms_epsilon
    double norm_eps;                 // hparams.attention_layer_norm_epsilon
    double hc_eps;                   // hparams.hyper_connection_epsilon
    double kda_gate_lower_bound;     // hparams.kda_gate_lower_bound
};

/// The read-only view of `model`, which must be one Model::open accepted.  Copies scalars only; never throws.
ModelConfig make_model_config(const strata::glm::Model& model) noexcept;

/// The ModelConfig field names glm53_mismatches() compares, in report order (stable, no duplicates).
size_t glm53_compared_field_count() noexcept;
const char* glm53_compared_field(size_t i) noexcept;   // nullptr when i is out of range

/// The names of the fields (from the list above, in that order) whose value differs from Glm53Arch.  n_nextn is a
/// difference when it is outside [0, Glm53Arch::kNextNMax]; idx_top_k is compared with kTopPools * kPool; n_head is
/// compared with both kKdaHeads and kMlaHeads.  Empty for a GLM-5.3-Flash pack.  Reports only, never refuses.
std::vector<const char*> glm53_mismatches(const ModelConfig& config);

} // namespace seidan::model
