#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::glm {

// GGUF metadata names with '.' replaced by '_'. All arrays include NextN.
struct Hparams {
    int64_t block_count = 0, main_block_count = 0, nextn_predict_layers = 0;
    int64_t context_length = 0, embedding_length = 0, feed_forward_length = 0, vocab_size = 0;
    int64_t attention_head_count = 0, attention_q_lora_rank = 0, attention_kv_lora_rank = 0;
    int64_t rope_dimension_count = 0, attention_key_length = 0, attention_value_length = 0;
    int64_t attention_key_length_mla = 0, attention_value_length_mla = 0;
    int64_t ssm_conv_kernel = 0, kda_head_dim = 0;
    int64_t attention_indexer_head_count = 0, attention_indexer_key_length = 0;
    int64_t attention_indexer_top_k = 0, attention_indexer_kpool = 0;
    int64_t hyper_connection_count = 0, hyper_connection_sinkhorn_iterations = 0;
    int64_t expert_count = 0, expert_used_count = 0, expert_group_count = 0;
    int64_t expert_group_used_count = 0, expert_gating_func = 0;
    int64_t expert_feed_forward_length = 0, expert_shared_feed_forward_length = 0;
    int64_t expert_shared_count = 0, leading_dense_block_count = 0;
    double attention_layer_norm_rms_epsilon = 0, attention_layer_norm_epsilon = 0;
    double kda_gate_lower_bound = 0, hyper_connection_epsilon = 0, expert_weights_scale = 0;
    bool expert_weights_norm = false, attention_indexer_kpool_select_tail = true;
    bool attention_indexer_index_share_mtp = false;
    std::vector<int64_t> attention_head_count_kv;
    std::vector<double> swiglu_clamp_exp, swiglu_clamp_shexp;
    std::vector<bool> attention_indexer_types; // true = full
};

struct TensorRef {
    std::string name;
    int type = -1;
    int64_t ne[4] = {1, 1, 1, 1};
    int shard = -1;
    uint64_t offset = 0, bytes = 0;
    int n_dims = 0; // preserves 3D vs 4D singleton dimensions
};

enum class Role { gate = 0, up = 1, down = 2 };
const char* role_name(Role role);
struct ExpertRole {
    int type = -1, shard = -1;
    uint64_t offset = 0, slice_bytes = 0;
};
struct Slice { int shard = -1; uint64_t offset = 0, bytes = 0; };
struct LayerKind {
    enum class Attention { KDA, MLA_DSA };
    Attention attention = Attention::KDA;
    bool moe = false, nextn = false, hyper_connection = true;
};
struct TokenizerInfo {
    std::string model, pre;
    std::string pre_pattern, pre_pattern_source, export_note;
    bool add_bos_token = false, add_eos_token = false;
    int64_t vocab_size = 0, n_merges = 0;
    std::map<std::string, int64_t> special_ids;
    std::map<std::string, std::string> special_tokens;
    std::vector<int64_t> eog_ids;
};
struct ShardInfo {
    std::string name;
    std::filesystem::path path;
    uint64_t bytes = 0, data_start = 0, alignment = 0, tensor_count = 0;
};
struct OffsetProbe {
    std::string name;
    int expert = -1;
    Slice slice;
};

// Small, ggml-independent type table. Unknown types/unaligned ne0 throw.
const char* type_name(int type);
uint64_t tensor_bytes(int type, const int64_t ne[4]);
// GLM53FLASH-87: the small control matrices the kernels read as BF16 (hc_*_fn, ssm_beta/f_a/f_b/g_a/g_b,
// indexer.attn_k/attn_q_b, indexer_compressor_gate).  The huihui GGUFs store them as Q8_0; the loader accepts that
// and the engine dequantizes them to BF16 at load (round to nearest even).  BF16 / F16 / F32 files are unchanged.
bool q8_0_loads_as_bf16(const std::string& tensor_name);

class Model {
public:
    // Transactional: failure clears the model and sets err, never retains stale refs.
    bool open(const std::filesystem::path& pack_dir, std::string& err);
    const TensorRef* tensor(const std::string& name) const;
    const TensorRef* layer_tensor(int il, const std::string& suffix) const;
    const ExpertRole* expert_role(int il, Role role) const;
    Slice expert_slice(int il, Role role, int e) const; // throws out_of_range on invalid request
    Slice expert_slice(int il, const std::string& role, int e) const;
    const std::vector<TensorRef>& tensors() const { return tensors_; }
    const std::vector<std::filesystem::path>& shard_paths() const { return shard_paths_; }
    void print_summary() const;

    std::filesystem::path pack_directory;
    /// Lower-case hex SHA-256 of glm_model.json, glm_tensors.tsv and glm_experts.tsv as this load read and parsed them
    /// (the bytes the tensor rows below came from).
    std::array<std::string, 3> metadata_sha256;
    Hparams hparams;
    std::string architecture, chat_template;
    TokenizerInfo tokenizer;
    std::vector<LayerKind> layers;
    std::vector<ShardInfo> shards;
    std::vector<OffsetProbe> offset_probes; // gguf_reader.py computed witnesses, seed 530
    std::map<std::string, uint64_t> bytes_by_class;

private:
    void load(const std::filesystem::path& pack_dir);
    void validate() const;
    std::vector<TensorRef> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
    std::vector<std::array<ExpertRole, 3>> experts_;
    std::vector<std::filesystem::path> shard_paths_;
};

} // namespace strata::glm
