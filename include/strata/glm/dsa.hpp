// include/strata/glm/dsa.hpp - the GLM-5.3-Flash sparse-attention layer (MLA + k-pool DSA indexer), decode path.
//
// Spec: design/spec/glm53_spec_codex.md §3.5-3.7; NumPy twin: ref/glm/ref.py (the DSA part of main()).
// One MLA layer caches, per position, the 512-wide RMS-normed latent (K = V), the indexer key (LayerNorm+bias, 128)
// and the raw indexer gate (128), all F16 as the oracle's default type_k.  Every 4 consecutive positions form a
// pool whose key is the feature-wise softmax(gate + ape) weighted sum of the members' keys, computed once when the
// pool's last member is appended.
//
// A query at position `pos` sees the pools completed at or before `pos` (n_complete = (pos + 1) / 4) and scores
// them as  sum_h w_h * relu(iq_h . pooled_p)  (w = indexer.proj(x) / 64, signed; iq = indexer.q_b(qr) rounded to F16
// like the oracle's F16 dot).  It keeps the 512 best pools, orders them by descending score, expands each to its 4
// cells, and appends the incomplete pool's cells (the tail, at most 3).  Attention then runs over those cells only:
//   logits[h, c] = f16(q_abs[h]) . latent[c] / 16,  p = softmax,  o_lat[h] = sum_c p * latent[c]   (F32 accumulation)
// followed by the per-head v_b expansion (see q8_0_head_gemv).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::glm {

inline constexpr int kLatent = 512;        // kv_lora_rank: the cached latent width
inline constexpr int kMlaHeads = 64;
inline constexpr int kMlaHead = 256;       // key_length_mla = value_length_mla
inline constexpr int kIdxHeads = 32;
inline constexpr int kIdxDim = 128;
inline constexpr int kPool = 4;
inline constexpr int kTopPools = 512;      // indexer top_k 2048 / kpool 4
inline constexpr int kSelCap = kTopPools * kPool + kPool - 1;   // 2051: the selection's slot count

// dsa_scores_kernel's block shape: 8 warps x 8 pools.  A block's pools are one contiguous range of the row.
inline constexpr int kScoreWarps = 8, kPoolsPerWarp = 8, kPoolsPerBlock = kScoreWarps * kPoolsPerWarp;
// Build 3 A2 (opt-in --dsa-scores-reg) dsa_scores_kernel_reg's block shape: 4 warps (128 threads), q[0..127] in
// registers, each warp 32 pools taken kScoreRegIlp at a time (independent FFMA chains) -> 128 pools per block.
inline constexpr int kScoreRegWarps = 4, kScoreRegPoolsPerWarp = 32, kScoreRegIlp = 4;
inline constexpr int kScoreRegPoolsPerBlock = kScoreRegWarps * kScoreRegPoolsPerWarp;   // 128

/// The per-layer cache.  All device pointers, F16 (uint16_t bits), capacity `cap` positions (a multiple of 4).
struct DsaCache {
    uint16_t* latent = nullptr;   // [cap][512]
    uint16_t* key = nullptr;      // [cap][128]  indexer key after LayerNorm
    uint16_t* gate = nullptr;     // [cap][128]  raw indexer gate logits
    uint16_t* pooled = nullptr;   // [cap / 4][128]
    int64_t cap = 0;
    // Immutable after allocation, copied by value into ordinary and graph kernels.
    // 0 preserves legacy full-capacity callers; latent/pooled always use absolute positions.
    int64_t raw_cap = 0;
    // KV cache quantization of `latent` (kv_quant.hpp): 0 fp16 (legacy layout and kernels), 1 q8, 2 q4.  For 1 / 2
    // `latent` holds cap rows of kvq::row_bytes(latent_quant) bytes (the pointer type is kept: the allocation, the
    // elastic segments and the graphs see one buffer); key / gate / pooled are F16 in every mode.  Fixed at open.
    // Alignment precondition: `latent` must be at least 4-byte aligned for q8 (544 B/row) and 2-byte aligned for q4
    // (288 B/row); CUDA device allocations (`cudaMalloc`) are 256-byte aligned and row strides are multiples of 32 B.
    int32_t latent_quant = 0;
};

struct DsaRawLayout {
    int64_t capacity;
    bool ring;
    const char* reason;
};

// Open-time admission, CPU only. No reallocations on append/rollback/reset. max_append
// includes all trunk and NextN entry points, not the number of chunks in a group.
inline DsaRawLayout dsa_raw_layout(int64_t context, int64_t requested, int max_batch, int max_append) {
    if (requested == 0) return {context, false, "off"};
    if (requested < 0) return {context, false, "fallback: negative raw capacity"};
    if (requested % kPool) return {context, false, "fallback: raw capacity must be a multiple of 4"};
    if (requested >= context) return {context, false, "full context fits requested capacity"};
    if (max_batch < 1 || max_batch > 2048) return {context, false, "fallback: max_batch outside 1..2048"};
    if (max_append < 1 || int64_t(max_append) + (kPool - 1) + 2 > requested)
        return {context, false, "fallback: raw capacity < max_append + 3 + 2"};
    return {requested, true, "ring admitted"};
}

#ifdef __CUDACC__
#define STRATA_DSA_HD __host__ __device__
#else
#define STRATA_DSA_HD
#endif
STRATA_DSA_HD inline int64_t dsa_raw_capacity(DsaCache c) {
    return c.raw_cap > 0 ? c.raw_cap : c.cap;
}
// Preconditions: 0 <= position < cap; layout admitted at open. Only key/gate use this.
STRATA_DSA_HD inline int64_t dsa_raw_address(DsaCache c, int64_t position) {
    const int64_t capacity = dsa_raw_capacity(c);
    return capacity < c.cap ? position % capacity : position;
}
// Retain the incomplete pool plus the conservative maximum two-row trunk rollback.
// NextN uses its own mpos with the same bound (its actual rollback is one row).
STRATA_DSA_HD inline int64_t dsa_raw_tail_begin(int64_t position) {
    return (position > 2 ? position - 2 : 0) / kPool * kPool;
}
#undef STRATA_DSA_HD

/// y[r,:] = (x - mean) / sqrt(var + eps) * w + b over rows of `width`.
void layer_norm(const float* x, const float* w, const float* b, float* y, int rows, int width, float eps, void* stream);

/// y[t, r] = sum_c W[r, c] * x[t, c].  BF16 weight [rows][cols]; x is rounded to BF16 first (the oracle's contract).
void gemv_bf16(const uint16_t* W, const float* x, float* y, int rows, int cols, int T, void* stream);

/// Up to 3 BF16 matrices that read the same x [T, cols], in one launch: matrix k (rows[k] x cols) -> y[k] [T, rows[k]].
/// Every row is computed exactly as gemv_bf16 computes it (bitwise equal); only the launches are merged.
struct Bf16Set {
    const uint16_t* W[3] = {};
    float* y[3] = {};
    int rows[3] = {};
    int n = 0;
};
void gemv_bf16_multi(const Bf16Set& set, const float* x, int cols, int T, void* stream);
/// Four-token exact-order BF16 variants. 2<=T<=2048, rows/cols positive; pairwise disjoint
/// W/x/y accessed ranges (W may be shared between matrices). Caller owns device residency,
/// capacities, finite inputs and lifetime. No allocation or synchronization; immediate errors throw.
void gemv_bf16_exact_batch(const uint16_t* W, const float* x, float* y, int rows, int cols, int T, void* stream);
void gemv_bf16_multi_exact_batch(const Bf16Set& set, const float* x, int cols, int T, void* stream);
/// The same for an F32 weight (router-like tensors: indexer.proj), x used as is; y scaled by `scale`.
void gemv_f32(const float* W, const float* x, float* y, int rows, int cols, int T, float scale, void* stream);

/// y = x passed through ggml's Q8_0 activation quantization (blocks of 32: d = max|x|/127 kept as F16,
/// q = round(x / d)) and back - the input a Q8_0 weight sees in the oracle.  n a multiple of 32; y may alias x.
void q8_0_round(const float* x, float* y, int64_t n, void* stream);

/// Per head h: y[t, h, r] = sum_c W_h[r, c] * x[t, h, c], W a Q8_0 tensor [heads][rows][cols] (GGUF ne0 = cols).
/// attn_k_b: rows 512, cols 256 (q -> q_abs).  attn_v_b: rows 256, cols 512 (o_lat -> per-head output).
void q8_0_head_gemv(const uint8_t* W, const float* x, float* y, int heads, int rows, int cols, int T, void* stream);

/// Four-token reference-order candidate; engine selection is independently opt-in.
/// W[heads,rows,cols] is Q8_0 (34-byte blocks); x[T,heads,cols] must already contain the
/// reconstructed F32 output of q8_0_round, including signed zeros. Does not round or pack x.
/// Only (heads,rows,cols)=(64,512,256)/(64,256,512), 64<=T<=2048. W requires 2-byte
/// alignment; x/y require 4-byte alignment. All accessed ranges must be pairwise disjoint.
/// Caller owns sufficient allocation capacities, finite inputs/scales, device/stream validity,
/// absence of physical aliases at distinct addresses, and buffer lifetime through completion.
/// y[T,heads,rows] is overwritten by one asynchronous 8-row/4-token grid, including token tails.
/// No allocation, copies, synchronization, shared memory or integer MMA. Host contract errors
/// throw std::invalid_argument; immediate launch errors throw std::runtime_error without clearing
/// CUDA's last error. Caller checks asynchronous failures. Explicit RN multiply/FMA and warp
/// XOR additions encode the intended reference association; compiled bitwise parity is unproven
/// and requires matching reference FMA/FTZ settings plus identical-input full-vector comparison.
void q8_0_head_gemv_exact_batch(const uint8_t* W, const float* x, float* y,
                          int heads, int rows, int cols, int T, void* stream);

/// Packed scratch bytes for H=64, K=cols in {256,512}, 64<=T<=2048.
/// Throws std::invalid_argument for other shapes; does not access CUDA.
/// Query the selected CUDA function image (no kernel launch). Require binary/PTX architectures >=120.
/// Throws runtime_error on CUDA query failure; call only during engine admission with current device selected.
bool q8_0_head_gemm_supported();
/// Exact candidates require the SM120 binary and PTX image; query only, throws on query failure.
bool q8_0_head_gemv_exact_batch_supported();
bool bf16_gemv_exact_batch_supported();
size_t q8_0_pack_heads_bytes(int heads, int cols, int T);

/// Pack unrounded F32 x[T,heads,cols] with the q8_0_round quantization expressions.
/// packed has q8_0_pack_heads_bytes() bytes, layout [heads,T,cols/32], 36 bytes/block:
/// F16 scale, F16 zero, 32 signed bytes. This is private head-GEMM scratch, not general Q8_1.
/// x and packed require 4-byte alignment and disjoint accessed ranges; no in-place packing.
/// Caller checks allocation capacity and finite, representable quantization inputs. Uses active T,
/// not allocation capacity, as the head stride. One asynchronous launch on stream, no allocation.
void q8_0_pack_heads(const float* x, void* packed, int heads, int cols, int T, void* stream);

/// y[T,heads,rows] = per-head Q8_0 W[heads,rows,cols] times the private packed activations.
/// Only (heads,rows,cols)=(64,512,256)/(64,256,512), 64<=T<=2048, and compiled SM120
/// integer MMA are supported. W requires 2-byte alignment; packed/y require 4-byte alignment.
/// All three accessed ranges must be pairwise disjoint. Caller checks capacities, device/stream
/// validity and SM120 admission before packing. One asynchronous grid, token-major F32 store.
/// Both launch APIs throw std::invalid_argument on host contract violations and std::runtime_error
/// on an immediately reported CUDA launch error. Neither synchronizes nor validates device data;
/// caller owns completion/errors and scratch lifetime. Integer-block then FP32 accumulation
/// changes GEMV's arithmetic order; numerical/token parity is not established.
void q8_0_head_gemm(const uint8_t* W, const void* packed, float* y, int heads, int rows, int cols, int T, void* stream);

/// Writes T positions starting at pos0: key [T,128], gate [T,128], latent [T,512] (F32) -> the F16 cache; then
/// computes the pooled key of every pool whose last member is among them.  ape: [4][128] F32.
void dsa_append(DsaCache c, const float* key, const float* gate, const float* latent, const float* ape, int64_t pos0,
                int T, void* stream);
/// Graph variants read pos0 from device memory; launch geometry and arithmetic match the ordinary calls.
void dsa_append_graph(DsaCache c, const float* key, const float* gate, const float* latent, const float* ape,
                      const int64_t* pos0, int T, void* stream);

/// scores[t, p] for p < max_pools: the query at pos0 + t over its visible pools, -inf beyond them.
/// iq [T, 32, 128] F32, w [T, 32] F32 (already / 64).
void dsa_scores(DsaCache c, const float* iq, const float* w, int64_t pos0, int T, int64_t max_pools, float* scores,
                void* stream);
void dsa_scores_graph(DsaCache c, const float* iq, const float* w, const int64_t* pos0, int T, int64_t max_pools,
                      float* scores, void* stream);

/// Switch dsa_scores_compact (default ON): the scores grid.x that covers the pools a prompt chunk can see.
/// A query at pos0 + t sees n_complete = (pos0 + t + 1) / kPool completed pools, so the chunk's last token
/// (t = T - 1) sees at most (pos0 + T) / kPool of them; the blocks past it would only write the -inf entries
/// that dsa_select never reads (it scans p < n_complete).  Host only; no CUDA, so a host test can check it.
inline int64_t dsa_scores_compact_blocks(int64_t pos0, int T, int64_t max_pools) {
    int64_t n_vis = (pos0 + T) / kPool;                 // the last token's n_complete, the chunk's maximum
    if (n_vis > max_pools) n_vis = max_pools;           // the cache holds max_pools pools
    const int64_t nb = (n_vis + kPoolsPerBlock - 1) / kPoolsPerBlock;
    return nb > 0 ? nb : 1;                             // a launch needs at least one block (n_vis == 0)
}

/// dsa_scores with the grid of dsa_scores_compact_blocks: same kernel, same arguments, same writes for every
/// p < n_complete.  dsa_scores itself is untouched, so the switch OFF path is unchanged.
void dsa_scores_compact(DsaCache c, const float* iq, const float* w, int64_t pos0, int T, int64_t max_pools,
                        float* scores, void* stream);

/// dsa_scores_graph with the kernel that returns before reading iq when its whole pool range is at or beyond the
/// row's n_complete (the grid is fixed at capture time, so the block itself decides).  Same writes for every
/// p < n_complete; dsa_scores_graph itself is untouched.
void dsa_scores_graph_compact(DsaCache c, const float* iq, const float* w, const int64_t* pos0, int T,
                              int64_t max_pools, float* scores, void* stream);

/// Build 3 A2 (opt-in --dsa-scores-reg): the direct launch's grid, dsa_scores_compact_blocks with 128 pools per block.
inline int64_t dsa_scores_reg_compact_blocks(int64_t pos0, int T, int64_t max_pools) {
    int64_t n_vis = (pos0 + T) / kPool;
    if (n_vis > max_pools) n_vis = max_pools;
    const int64_t nb = (n_vis + kScoreRegPoolsPerBlock - 1) / kScoreRegPoolsPerBlock;
    return nb > 0 ? nb : 1;
}

/// Build 3 A2 (opt-in --dsa-scores-reg): dsa_scores_kernel_reg, the same score for every p < n_complete, bit for bit,
/// as dsa_scores_compact / dsa_scores_graph_compact (the same 128-step FFMA chain in d order, the same ReLU, head weight
/// and xor tree); q[0..127] live in registers and kScoreRegIlp pools run as independent chains.  The pools in
/// [n_complete, the block's range end) are -inf (dsa_select never reads them).  No extra memory.  The engine uses it
/// for decode passes (T <= 4) with the compact switch ON only.
void dsa_scores_reg_compact(DsaCache c, const float* iq, const float* w, int64_t pos0, int T, int64_t max_pools,
                            float* scores, void* stream);
void dsa_scores_reg_graph_compact(DsaCache c, const float* iq, const float* w, const int64_t* pos0, int T,
                                  int64_t max_pools, float* scores, void* stream);

/// sel[t, 0..kSelCap) = the selected cells (pools by descending score, 4 cells each, then the tail), -1 padded;
/// n_sel[t] = the count.
void dsa_select(const float* scores, int64_t pos0, int T, int64_t max_pools, int32_t* sel, int32_t* n_sel,
                void* stream);
void dsa_select_graph(const float* scores, const int64_t* pos0, int T, int64_t max_pools, int32_t* sel,
                      int32_t* n_sel, void* stream);

/// W219-A1 (opt-in, switch dsa_select_split): the same sel / n_sel as dsa_select, bit for bit, from two kernels -
/// each chunk of `chunk` pools keeps its own top 512 (by order_key, ties by ascending index) in ascending index, then
/// one block per token selects among the candidates with dsa_select's rule.  A row with n_complete <= chunk is done by
/// the second kernel alone from the scores.  `scratch` needs dsa_select_split_scratch_bytes(T, max_pools, chunk).
/// The grids depend on T, max_pools and chunk only (graph-safe: pos0 may change between replays).
inline constexpr int kSelSplitMaxBlocks = 64;
inline bool dsa_select_split_chunk_ok(int chunk) { return chunk >= kTopPools && chunk <= 65536 && chunk % kTopPools == 0; }
inline int dsa_select_split_blocks(int64_t max_pools, int chunk) {
    const int64_t nb = (max_pools + chunk - 1) / chunk;
    return nb > 0 ? (int) nb : 1;
}
inline size_t dsa_select_split_scratch_bytes(int T, int64_t max_pools, int chunk) {
    const size_t cells = (size_t) T * (size_t) dsa_select_split_blocks(max_pools, chunk);
    return cells * kTopPools * (sizeof(float) + sizeof(int32_t)) + cells * sizeof(int32_t);
}
void dsa_select_split(const float* scores, int64_t pos0, int T, int64_t max_pools, int chunk, void* scratch,
                      int32_t* sel, int32_t* n_sel, void* stream);
void dsa_select_split_graph(const float* scores, const int64_t* pos0, int T, int64_t max_pools, int chunk,
                            void* scratch, int32_t* sel, int32_t* n_sel, void* stream);

/// o_lat [T, 64, 512] from q_abs [T, 64, 512] over the selected cells.  `work` needs dsa_attention_work_floats(T).
void dsa_attention(DsaCache c, const float* q_abs, const int32_t* sel, const int32_t* n_sel, float* o_lat, int T,
                   float scale, float* work, void* stream);
/// Opt-in version: an empty chunk's 512 sums are not zero-filled (the combine never reads them) and the weighted sum
/// reads 8 bytes per (cell, thread) at once.  o_lat is bitwise equal to dsa_attention's; `work` differs only in the
/// unread part of empty chunks.  Same launch geometry, arguments and work size.
void dsa_attention_lean(DsaCache c, const float* q_abs, const int32_t* sel, const int32_t* n_sel, float* o_lat, int T,
                        float scale, float* work, void* stream);
/// Opt-in version (switch dsa_partial_v2, GLM53FLASH-84): one 128-thread block covers heads_per_block (1, 2 or 4)
/// heads of one token, loading and converting (or dequantizing for q8 / q4) every latent value once for them (the
/// legacy kernel fetched a row once per head and twice per block); every per-head float operation and its order are
/// dsa_attention's, so o_lat is bitwise equal to dsa_attention's; `work` differs only in the unread part of empty
/// chunks (for fp16 vs dsa_attention; for q8 / q4 both leave empty chunks' part[2..513] untouched).  Same work size
/// and arguments; the partial grid is dim3(kMlaHeads / heads_per_block, kAttnChunks, T), the combine is unchanged.
/// For fp16, a latent base that is not 8-byte aligned or a heads_per_block outside {1, 2, 4} runs dsa_attention
/// instead.  For q8 / q4, `DsaCache::latent` must satisfy the 4-byte (q8) / 2-byte (q4) alignment precondition
/// (`cudaMalloc` is 256-byte aligned), and a heads_per_block outside {1, 2, 4} falls back to 1-head
/// dsa_attn_partial_q_kernel.
void dsa_attention_v2(DsaCache c, const float* q_abs, const int32_t* sel, const int32_t* n_sel, float* o_lat, int T,
                      float scale, float* work, int heads_per_block, void* stream);
bool dsa_attention_v2_heads_ok(int heads_per_block);   // 1, 2 or 4
int64_t dsa_attention_work_floats(int T);

/// KV cache quantization (c.latent_quant 1 / 2 only; kv_quant.hpp): rows [row0, row0 + rows) of c.latent from F16
/// rows src [rows][512] in device memory (import_prefix: the image's F16 latent, staged on the device in pieces), and
/// back to F16 rows dst [rows][512] (export_prefix: the standard PrefixImage F16 latent).  Asynchronous on `stream`.
void dsa_latent_import_f16(DsaCache c, const uint16_t* src, int64_t row0, int64_t rows, void* stream);
void dsa_latent_export_f16(DsaCache c, uint16_t* dst, int64_t row0, int64_t rows, void* stream);

// ------------------------------------------------------------------------------------ host-pinned sparse latent KV

/// Placement mode for MLA latent KV storage.
enum class KvOffload : int {
    None = 0,   // default: all latent rows reside in GPU VRAM
    Host = 1,   // latent rows reside in mapped host-pinned memory (UVA) and gather into GPU staging
};

/// Error bitmask accumulated via atomicOr into DsaHostStage::d_dedup_err on malformed selection inputs.
inline constexpr uint32_t kDsaHostErrBadNsel    = 1u << 0;
inline constexpr uint32_t kDsaHostErrBadCell    = 1u << 1;
inline constexpr uint32_t kDsaHostErrOverflow   = 1u << 2;
inline constexpr uint32_t kDsaHostErrProbeFull  = 1u << 3;
inline constexpr uint32_t kDsaHostErrLookupMiss = 1u << 4;

/// Vector load hint for UVA host-pinned gather kernels.
enum class DsaHostLoadMode : int {
    StreamCs = 0,   // __ldcs (streaming non-temporal hint, default)
    Default  = 1,   // plain 128-bit uint4 load
    GlobalCg = 2,   // __ldcg (cache in L2, bypass L1)
};

/// Per-MLA-layer host-pinned KV metadata, separated from DsaCache so DsaCache ABI stays unchanged.
struct DsaHostLayer {
    uint8_t* host_latent_h = nullptr;   // Host pointer (cudaHostAllocMapped; CPU / DMA host arg only)
    uint8_t* host_latent_d = nullptr;   // Device UVA alias (cudaHostGetDevicePointer; GPU kernel arg only)
    uint8_t* hot_ring = nullptr;        // Optional GPU VRAM recent-token ring [hot_cap][row_bytes]
    int32_t hot_cap = 0;                // 0 (disabled) or power-of-two in [64, 32768]
    bool is_nextn = false;              // false: trunk hot_valid_lo; true: NextN hot_valid_lo
};

/// Shared GPU staging and pool-dedup workspace reused across all MLA layers.
struct DsaHostStage {
    static constexpr int kDecMaxPools      = 4 * (kTopPools + 1);   // 2052 pools (T <= 4)
    static constexpr int kPfMaxPools       = 4096;                  // staged pool capacity per plane
    static constexpr int kSafePfSubBatch   = 4;                     // guaranteed-fit sub-batch (4 * 513 = 2052 <= 4096)
    static constexpr int kHotSafetyToks    = 16;                    // rollback safety margin for hot_ring
    static constexpr int kDefaultHotWindow = 4096;
    static constexpr int kMinHotWindow     = 64;
    static constexpr int kMaxHotWindow     = 32768;
    static constexpr int kMaxHostContext   = 524288;

    uint8_t*  buf[2]          = {nullptr, nullptr};   // [stage_pool_cap * 4][row_bytes] (zero-init once on alloc)
    int32_t*  sel_staged[2]   = {nullptr, nullptr};   // [max_queries][kSelCap]
    int32_t*  n_sel_staged[2] = {nullptr, nullptr};   // [max_queries] (0 on error -> no OOB read; o_lat may be NaN, host must check d_dedup_err every round)
    int32_t*  uniq_pools[2]   = {nullptr, nullptr};   // [stage_pool_cap]
    int32_t*  n_unique[2]     = {nullptr, nullptr};   // device int32 scalar
    uint32_t* bitmap[2]       = {nullptr, nullptr};   // optional batch dedup bitmap [(max_pools + 31) / 32]
    int32_t*  pool_to_slot[2] = {nullptr, nullptr};   // optional batch dedup map [max_pools]

    // Mapped error scalar readable from host at round sync without extra D2H transfers.
    uint32_t* h_dedup_err          = nullptr;   // host mapped pointer (cudaHostAllocMapped)
    uint32_t* d_dedup_err          = nullptr;   // device alias of h_dedup_err (atomicOr on error)
    int32_t*  h_overflow[2]        = {nullptr, nullptr};
    int32_t*  d_overflow[2]        = {nullptr, nullptr};
    int64_t*  d_hot_valid_lo_trunk = nullptr;   // device int64 scalar for trunk MLA layers
    int64_t*  d_hot_valid_lo_mtp   = nullptr;   // device int64 scalar for NextN MLA layer

    int32_t   stage_pool_cap = kPfMaxPools;
    int64_t   max_pools      = 0;               // context / kPool (up to 131072 at 512K)
};

/// Returns true iff `hot_window` is 0 (disabled) or a power of two in [64, 32768].
inline bool dsa_host_hot_window_valid(int32_t hot_window) noexcept {
    if (hot_window == 0) return true;
    if (hot_window < DsaHostStage::kMinHotWindow || hot_window > DsaHostStage::kMaxHotWindow) return false;
    return (hot_window & (hot_window - 1)) == 0;
}

/// Returns true iff `p` is non-null and 16-byte aligned (required for uint4 vector loads/stores).
inline bool dsa_host_ptr_aligned16(const void* p) noexcept {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

/// Checked 64-bit byte size of one host-pinned latent layer (bounds verified before multiplication).
inline bool dsa_host_latent_layer_bytes(int64_t context, int64_t row_bytes, uint64_t& out_bytes) noexcept {
    out_bytes = 0;
    if (context < kPool || (context % kPool) != 0 || context > DsaHostStage::kMaxHostContext) return false;
    if (row_bytes <= 0 || (row_bytes % 32) != 0 || row_bytes > 65536) return false;
    out_bytes = static_cast<uint64_t>(context) * static_cast<uint64_t>(row_bytes);
    return true;
}

/// Checked 64-bit total host-pinned latent bytes across `n_mla_layers` layers.
inline bool dsa_host_latent_total_bytes(int n_mla_layers, int64_t context, int64_t row_bytes,
                                        uint64_t& out_bytes) noexcept {
    out_bytes = 0;
    if (n_mla_layers <= 0 || n_mla_layers > 256) return false;
    uint64_t per_layer = 0;
    if (!dsa_host_latent_layer_bytes(context, row_bytes, per_layer)) return false;
    out_bytes = static_cast<uint64_t>(n_mla_layers) * per_layer;
    return true;
}

/// Parses "--kv-offload" / env mode string ("none" or "host", exact lower case).
inline bool parse_kv_offload(const char* s, KvOffload& out) noexcept {
    if (!s) return false;
    if (s[0] == 'n' && s[1] == 'o' && s[2] == 'n' && s[3] == 'e' && s[4] == '\0') { out = KvOffload::None; return true; }
    if (s[0] == 'h' && s[1] == 'o' && s[2] == 's' && s[3] == 't' && s[4] == '\0') { out = KvOffload::Host; return true; }
    return false;
}

/// Direct stream-ordered append of T positions starting at pos0 into GPU raw key/gate, GPU pooled keys,
/// mapped host latent (h.host_latent_d), and (when hot_cap > 0) the trailing <= hot_cap rows of h.hot_ring.
void dsa_host_append(DsaCache c, DsaHostLayer h, const float* key, const float* gate, const float* latent,
                     const float* ape, int64_t pos0, int T, void* stream);
void dsa_host_append_graph(DsaCache c, DsaHostLayer h, const float* key, const float* gate, const float* latent,
                           const float* ape, const int64_t* pos0, int T, void* stream);

/// 1-CTA device-side pool deduplication and cell remapping for T in [1, 4] queries (eager and graph-safe variants).
/// Checks n_sel and logical/physical cell range (0 <= cell < min(cap, pos_end)) before pool shifting; any non-negative
/// cell with cell >= cap or cell >= pos_end (including future cells in an incomplete trailing pool or pos_end <= 0)
/// triggers kDsaHostErrBadCell.  On any error or overflow, sets *n_unique_out = 0, atomicOr's the error bitmask into
/// d_dedup_err, fills sel_staged with -1, and sets n_sel_staged[0..T-1] = 0.
/// Both n_sel_staged and d_dedup_err must be non-null.  Setting n_sel_staged = 0 prevents OOB reads in downstream
/// attention kernels, but attention combine can produce NaN (0/0), so callers MUST inspect d_dedup_err on host
/// every round and fail-closed the sequence on any non-zero mask.
/// For the _graph variant, pos_end is computed device-side as *d_pos0 + T_append (T_append >= 0, d_pos0 non-null).
/// When sort_pools is true (default), unique pool IDs are sorted strictly ascending for full determinism.
void dsa_host_dedup_remap(const int32_t* sel, const int32_t* n_sel, int T, int64_t cap, int64_t pos_end,
                          int32_t stage_pool_cap, int32_t* sel_staged, int32_t* n_sel_staged,
                          int32_t* uniq_pools_out, int32_t* n_unique_out, uint32_t* d_dedup_err,
                          void* stream, bool sort_pools = true);
void dsa_host_dedup_remap_graph(const int32_t* sel, const int32_t* n_sel, int T, int64_t cap,
                                const int64_t* d_pos0, int T_append, int32_t stage_pool_cap,
                                int32_t* sel_staged, int32_t* n_sel_staged,
                                int32_t* uniq_pools_out, int32_t* n_unique_out, uint32_t* d_dedup_err,
                                void* stream, bool sort_pools = true);

/// Non-deduplicating per-query remap path (diagnostic / dedup-off fallback) for T in [1, 4] queries.
/// Enforces the same logical/physical cell range (cell < min(cap, pos_end)), non-null, and fail-closed contract
/// on d_dedup_err, n_unique_out, n_sel_staged, and sel_staged.
void dsa_host_nodedup_remap(const int32_t* sel, const int32_t* n_sel, int T, int64_t cap, int64_t pos_end,
                            int32_t stage_pool_cap, int32_t* sel_staged, int32_t* n_sel_staged,
                            int32_t* uniq_pools_out, int32_t* n_unique_out, uint32_t* d_dedup_err,
                            void* stream);
void dsa_host_nodedup_remap_graph(const int32_t* sel, const int32_t* n_sel, int T, int64_t cap,
                                  const int64_t* d_pos0, int T_append, int32_t stage_pool_cap,
                                  int32_t* sel_staged, int32_t* n_sel_staged,
                                  int32_t* uniq_pools_out, int32_t* n_unique_out, uint32_t* d_dedup_err,
                                  void* stream);

/// Persistent-CTA coalesced gather from hot_ring (within valid recent window) or host_latent_d (UVA) into stage_buf,
/// copying only valid_rows = min(4, pos_end - 4*pid) per pool.  T_append must be the full append width.
/// d_err must be non-null (typically DsaHostStage::d_dedup_err); if any staged pool has pid < 0 or 4*pid >= pos_end
/// (or pos_end <= 0 with *d_n_unique > 0), atomicOr's kDsaHostErrBadCell into d_err and skips copying that pool.
/// Caller preconditions: 0 <= *d_n_unique <= stage_pool_cap (stage_buf holds at least stage_pool_cap * 4 * row_bytes),
/// pos_end and row_bytes lie within the allocated host_latent / hot_ring / stage_buf bounds, and d_pos0 (for the
/// _graph variant) is a valid non-null device pointer to an int64_t position scalar.
void dsa_host_gather(DsaHostLayer h, const int64_t* d_hot_valid_lo, int64_t pos0, int T_append,
                     const int32_t* uniq_pools, const int32_t* d_n_unique, const int32_t* d_overflow,
                     uint8_t* stage_buf, int64_t row_bytes, uint32_t* d_err, void* stream,
                     DsaHostLoadMode load_mode = DsaHostLoadMode::StreamCs);
void dsa_host_gather_graph(DsaHostLayer h, const int64_t* d_hot_valid_lo, const int64_t* d_pos0, int T_append,
                           const int32_t* uniq_pools, const int32_t* d_n_unique, const int32_t* d_overflow,
                           uint8_t* stage_buf, int64_t row_bytes, uint32_t* d_err, void* stream,
                           DsaHostLoadMode load_mode = DsaHostLoadMode::StreamCs);

}  // namespace strata::glm
