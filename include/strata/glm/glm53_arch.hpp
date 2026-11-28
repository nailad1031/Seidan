// include/strata/glm/glm53_arch.hpp - the GLM-5.3-Flash shape constants in one place (compile time).
//
// One struct of `static constexpr` values that decide array sizes, launch shapes and register / shared memory
// layouts.  It is additive only: no existing header includes it, and the existing names (kernels.hpp, dsa.hpp and
// the file-local constants of the .cu files) keep their own definitions.  The host test
// src/model/model_adapter_s1_test.cpp checks every value here against a literal and against the existing name
// (value and decltype), so the two cannot drift apart unnoticed.
//
// Scope rules:
//   * shape constants only.  ABI and file-format constants (fast_prefill_types.hpp, prefix_image.hpp, kv_quant.hpp,
//     token_pf_plan.hpp) keep their own owners; the host test checks the few relations that are contracts at their
//     boundary instead of deriving them from here;
//   * the same number with a different meaning (a 4096-byte sector, a 2048-entry indexer top-k, ...) is not this
//     struct's business: only the shape meanings named below live here;
//   * every type is the existing name's type (int stays int);
//   * C++17 and CUDA C++17 only: no concepts, no consteval, no designated initializers.
#pragma once

namespace strata::glm {

struct Glm53Arch {
    // ---- layers (model.cpp Model::validate literals) ---------------------------------------------------------
    static constexpr int kMainLayers = 45;      // main_block_count
    static constexpr int kNextNMax = 1;         // nextn_predict_layers is 0 or 1
    static constexpr int kDenseLeading = 3;     // leading_dense_block_count: L0..L2 dense FFN, L3..L44 MoE

    // ---- residual / hyper-connections (kernels.hpp) -----------------------------------------------------------
    static constexpr int kEmbd = 4096;          // n_embd
    static constexpr int kHc = 4;               // hyper-connection streams
    static constexpr int kHcMix = 24;           // (2 + hc) * hc coefficients: pre 4, post 4, comb 16

    // ---- KDA (kernels.hpp) -----------------------------------------------------------------------------------
    static constexpr int kKdaHeads = 64;
    static constexpr int kKdaDim = 128;         // KDA head dim = state side
    static constexpr int kKdaInner = kKdaHeads * kKdaDim;   // 8192
    static constexpr int kConv = 4;             // causal conv taps (3 of history)

    // ---- MLA + DSA indexer (dsa.hpp) -------------------------------------------------------------------------
    static constexpr int kLatent = 512;         // kv_lora_rank: the cached latent width
    static constexpr int kMlaHeads = 64;
    static constexpr int kMlaHead = 256;        // key_length_mla = value_length_mla
    static constexpr int kIdxHeads = 32;
    static constexpr int kIdxDim = 128;
    static constexpr int kPool = 4;
    static constexpr int kTopPools = 512;       // indexer top_k 2048 / kpool 4
    static constexpr int kSelCap = kTopPools * kPool + kPool - 1;   // 2051: the selection's slot count
    static constexpr int kQLora = 1536;         // q_lora_rank (engine.cu file-local today)

    // ---- MoE / FFN (kernels.hpp, engine.cu file-local) -------------------------------------------------------
    static constexpr int kExperts = 288;
    static constexpr int kExpertsUsed = 8;
    static constexpr int kFfDense = 12288;      // dense FFN width of L0..L2
    static constexpr int kFfExpert = 2048;      // routed expert FFN width

    // ---- vocabulary (engine.cu file-local) -------------------------------------------------------------------
    static constexpr int kVocab = 154880;
};

} // namespace strata::glm
