// include/strata/glm/engine.hpp - the GLM-5.3-Flash decode path, end to end, one token at a time.
//
// This is the CORRECTNESS engine: the whole forward pass of the spec (design/spec/glm53_spec_codex.md §3) on one
// GPU with the kernels of include/strata/glm/{kernels,dsa}.hpp and Strata's quantized matvecs, checked against the
// CPU oracle's tokens and logits (src/glm/engine_test.cu).  Placement is deliberately simple:
//   * every non-routed tensor of layers 0-44 plus output / output_norm in VRAM (~7.4 GB), token_embd on the host
//     (one row dequantized per token);
//   * routed experts read from the GGUF shards on demand into an LRU pool of device slots.
// The fast path (pinned RAM arena, CPU expert pool, V100 tier, CUDA graphs, MTP) replaces the expert pool and the
// launch sequence later without changing the arithmetic defined here.
#pragma once
#include "strata/glm/prefill_auto.hpp"

#include "strata/glm/dsa.hpp"
#include "strata/glm/kernels.hpp"
#include "strata/glm/model.hpp"
#include "strata/glm/expert_telemetry.hpp"
#include "strata/glm/fast_prefill_types.hpp"   // GLMNEXT-26 gamma0 (opt-in): host-only types, no CUDA
#include "strata/glm/fast_lend_plan.hpp"       // GLMNEXT-83 WP2: FastPrefillStatus (host only, no CUDA)

#include <atomic>
#include <functional>
#include <cstdint>
#include "strata/glm/rank_snapshot.hpp"
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace strata::glm {

class ExpertArena;
class V100Tier;       // include/strata/glm/v100_tier.hpp
struct PrefixImage;   // include/strata/glm/prefix_image.hpp (GLMNEXT-1 P0)

/// export_prefix's options.  native_kv: with a q8 / q4 latent cache, the latent rows are
/// copied as stored (mla/<L>/latent u8 [n, row_bytes] + meta kv_cache_quant / latent_row_bytes / latent_format; an
/// in-memory image: prefix_image_write refuses it); a later import is bit exact.  No effect on an fp16 engine (the
/// image is byte for byte the 2-argument export's).  Default: the F16 image (files, prefix_bench, glmnext).
struct PrefixExportOptions {
    bool native_kv = false;
};

struct EngineOptions {
    int device = -1;               ///< CUDA device (-1: highest compute capability >= 7.0, then largest VRAM)
    int64_t context = 4096;        ///< positions in the MLA / indexer caches (multiple of 4)
    int64_t dsa_raw_capacity = 0;  ///< opt-in key/gate ring, fixed at open; 0 = full (OFF)
    /// KV cache quantization of the MLA latent (opt-in; kv_quant.hpp): 0 fp16 (default, legacy layout and kernels,
    /// bitwise-unchanged output), 1 q8 (544 B/row), 2 q4 (288 B/row).  kv_cache_quant_explicit: set by the caller;
    /// otherwise STRATA_GLM_KV_CACHE_QUANT (SEIDAN_ / SPARSION_ prefixes) = fp16|q8|q4 applies.  A bad value refuses open.
    int kv_cache_quant = 0;
    bool kv_cache_quant_explicit = false;
    int expert_slots = 256;        ///< without an arena: device slots of the on-demand (disk) expert pool
    /// With an arena (every expert in host RAM): a static VRAM cache of `vram_expert_bytes`, filled with the
    /// experts ranked highest by `profile` (a neurall llama.cpp "MEH4" activation-count file over the MoE layers,
    /// e.g. <pack>/profile/glm-expert-profile.bin); every other expert is copied from the pinned arena into a
    /// staging slot per use (DMA over PCIe) and computed on the GPU.
    const ExpertArena* arena = nullptr;
    uint64_t vram_expert_bytes = 0;
    /// >= 0: after everything else is allocated, the expert cache also takes the 5090's VRAM left minus this many MiB
    /// (Task Q: 1,104 -> ~1,360 slots, decode +5%; WDDM stops granting at ~2.3 GiB free anyway).  -1: off.
    int vram_fill_mib = -1;
    /// The same VRAM (the cache and the fill) as byte ranges of each expert's own size instead of slots of the largest
    /// blob: 39 of the 42 MoE layers' experts are 8.98 MB, a slot 11.12 MiB (Codex Task U's allocator).  Needs the LRU
    /// cache.  Knob "cache_layout" (0 slots / 1 bytes) rebuilds and re-warms it (paired A/B).
    bool byte_cache = false;
    bool byte_cache_explicit = false; // required by opt-in fixed-slot layer-major paths
    bool graphs_explicit = false, router_doorbell_explicit = false; // required by old overlap
    std::string profile;
    bool rank_combine = [] { const char* v=std::getenv("STRATA_GLM_RANK_COMBINE"); return !v || std::atoi(v)!=0; }();
    std::shared_ptr<const RankSnapshot> rank_snapshot;
    /// With an arena: CPU worker threads computing misses in place in RAM, concurrently with the GPU (0 = every
    /// miss goes over PCIe instead), and the share of each layer's misses sent over PCIe when the CPU is on.
    int cpu_threads = 0;
    float dma_share = 0.0f;
    /// true: the VRAM cache is LRU and every miss copied over PCIe is admitted into it (evicting the least recently
    /// used expert); false: a static cache (the profile's set) and misses go through staging slots.
    bool lru_cache = true;
    /// With an arena: host this many experts on the Tesla V100 (a static tier: the profile's top-ranked pairs; the
    /// 5090's LRU pool is warm-started from the next ones and never admits a V100-owned expert).  0 = no V100.
    /// V100Tier::preflight() must have run before the arena was pinned (design/findings_2gpu_pinned.md).
    int v100_experts = 0;
    /// GLMNEXT-87 (serve's STRATA_GLM_COLD_OVERLAP=1; null = OFF, the tier is opened in open as before): a tier already
    /// opened with V100Tier::open_async on the selection rank[0 .. v100_experts) of this engine's rank and on the device
    /// open would pick.  open checks both, keeps it, and waits for its upload (wait_loaded) before it returns.
    std::shared_ptr<V100Tier> v100_tier;
    /// Tokens per forward pass for prompts (prefill): every activation buffer holds this many rows.  1 = decode only.
    int max_batch = 1;
    /// A prompt chunk of at least this many tokens copies every expert of the next MoE layer ahead of its compute
    /// (batch prefetch); a shorter chunk takes its experts on demand instead.  #78 (c-1): a T=64 chunk uses 46.3% of
    /// a layer's experts, so the all-expert sweep sends 2.1x the bytes.
    /// 0 = STRATA_GLM_BATCH_PREFETCH_T, and that absent = the default 128 (GLM53FLASH-79: the historical
    /// 64 lost no length in the 2026-10-11 measurement but 128 is faster for chunks of 65..127 tokens).
    int batch_prefetch_t = 0;
    /// Decode with an arena: after each MoE layer's router, the NEXT layer's router applied to this layer's input
    /// predicts its experts (offline: 89% of the next layer's selection is in the top 16); the top `prefetch` that
    /// are neither in the 5090's pool nor on the V100 are copied into LRU slots on a second stream while this layer
    /// computes.  0 = off.
    int prefetch = 0;
    /// At most this many prefetch copies per layer (the most likely first; 0 = no limit).  A copy that misses costs
    /// PCIe time the next layer's own misses need, so the budget is about what one layer's compute hides.
    int prefetch_budget = 0;
    /// Load the NextN block (layer 45, 2.6 GB of VRAM) for self-speculative decoding: step_mtp() drafts one token
    /// with it and verifies two in one pass; prefill() also fills its cache.
    bool mtp = false;
    /// step_mtp verifies a draft only when the NextN block's probability for it is at least this; below, a plain
    /// step (a verify pass costs ~1.5 steps here, so a draft pays off above ~55% acceptance).
    float mtp_min_p = 0.0f;
    /// Depth 2: when the first draft passes mtp_min_p, a second one from the NextN block applied to its own output; if
    /// its probability is at least mtp_min_p2, three tokens are verified in one pass (KDA states kept after the first
    /// and the second; +~146 MiB of VRAM).  The output stays the greedy trunk's.
    bool mtp_depth2 = false;
    float mtp_min_p2 = 0.8f;                              // paired decode A/B 2026-10-02: 0.8 best (+2.0-2.4%)
    /// W8-VRAM (opt-in, default OFF): the NextN block's 288 routed experts are not resident (2.44 GiB of VRAM) but
    /// entries of the shared byte cache (key layer 45), copied from a pinned host copy on a miss.  The bytes the MoE
    /// kernel reads are the same, so the output is unchanged; needs the byte cache with an arena.
    bool mtp_expert_cache = false;
    /// W8-VRAM (opt-in): rows per mtp_moe call, which sizes its scratch (rows x 8 x 6144 x 4 bytes).  0 = 1152 (OFF,
    /// 216 MiB).  The rows are independent, so a smaller chunk gives the same output (a draft has 1 row).
    int mtp_moe_rows = 0;
    /// W8-VRAM (opt-in, default OFF): the group prompt's residual ring (prefill_group faces of max_batch rows, 0.5 GiB
    /// at G4 / 2048) is not allocated at open; a long prompt that takes the group path borrows the tail of the byte
    /// cache's base segment for it (its experts there are evicted) and gives it back empty afterwards.  The rest of
    /// the time that VRAM is expert cache (the fill can take it).  If the tail cannot be cut (a held entry), that prompt
    /// takes the chunk-major path, whose arithmetic is the group path's.  Needs the byte cache; not with prefill_auto.
    bool prompt_ring_lend = false;
    /// W14-VRAM256 (opt-in, default OFF): the elastic expert cache.  Rows >= 8 of the max_batch activation buffers
    /// (prompt passes only) and the MLA latent caches' blocks of 65,536 positions beyond the conversation are added to
    /// the byte cache as extra segments: lent at a decode pass, taken back (their experts evicted) before a prompt pass or
    /// a write near them.  Nothing is allocated or moved; the output is unchanged.  Needs the byte cache with an arena.
    bool elastic_cache = false;
    /// GLMNEXT-26 W226 candidate D (opt-in, default lru = unchanged): the byte cache's decode victim order.  aged_lfu:
    /// the least decayed count of decode uses (hits and demand misses; decay per decode pass, cache_decay in
    /// [0.50, 0.999]).  cache_policy_explicit: set by the caller, STRATA_GLM_CACHE_POLICY=lru|aged_lfu applies
    /// otherwise; STRATA_GLM_CACHE_DECAY overrides cache_decay.  Only the cache placement changes, not the output.
    enum class CachePolicy { lru, aged_lfu };
    CachePolicy cache_policy = CachePolicy::lru;
    bool cache_policy_explicit = false;
    double cache_decay = 0.90;
    /// GLMNEXT-26 Build 7b (opt-in, default OFF): 2-speed decaying heat for aged_lfu (fast burst + slow frequency,
    /// EMA-normalized score = alpha*(1-d_f)*h_f + (1-alpha)*(1-d_s)*h_s). STRATA_GLM_CACHE_TWO_SPEED=0|1|<d_f>,<d_s>,<alpha>
    /// (default 0.75,0.98,0.30 for =1) applies unless cache_two_speed_explicit. Requires cache_policy=aged_lfu.
    bool cache_two_speed = false;
    bool cache_two_speed_explicit = false;
    double cache_decay_fast = 0.75;
    double cache_decay_slow = 0.98;
    double cache_alpha = 0.30;
    /// GLMNEXT-26 W234 build 4 Part 3a (opt-in, default OFF): with aged_lfu, reset_heat_new_prompt() (called by serve
    /// once after a new prompt - nothing reused, not a fast restart or a failed snapshot restore - was read in full)
    /// zeroes the decayed heat (ExpertAllocator::reset_heat: no entry moves).  STRATA_GLM_AGED_RESET_NEW_PROMPT=0|1
    /// applies unless aged_reset_new_prompt_explicit.  Only the cache placement changes, not the output.
    bool aged_reset_new_prompt = false;
    bool aged_reset_new_prompt_explicit = false;
    /// W226 C1-a (opt-in, default OFF): with mtp_expert_cache, a 1-row draft's NextN MoE takes its router ids from a
    /// mapped doorbell, copies its misses on the copy stream and runs the hits first (the shared FFN ahead of it).
    /// STRATA_GLM_MTP_ASYNC_H2D=0|1 applies unless mtp_async_h2d_explicit.  The output is unchanged.
    bool mtp_async_h2d = false;
    bool mtp_async_h2d_explicit = false;
    /// GLMNEXT-26 W234 build 4 C1-b (opt-in, default OFF): a one-row NextN draft as two CUDA graphs (prefix: rows ->
    /// MLA -> router -> shared FFN; tail: combine -> head -> pick) around the C1-a host part, the pick through a mapped
    /// doorbell (STRATA_GLM_MTP_PICK_US, default 5000), step_mtp's two redundant stream syncs removed and the T <= 3
    /// trunk embeddings from pinned memory.  Needs graphs, mtp_expert_cache and mtp_async_h2d (else left OFF).
    /// STRATA_GLM_MTP_DRAFT_GRAPH=0|1 applies unless mtp_draft_graph_explicit.  Diagnostics (ON only):
    /// STRATA_GLM_MTP_PICK_DOORBELL=0 (stream sync instead of the pick doorbell), STRATA_GLM_MTP_SKIP_SYNC=0 (keep the
    /// two syncs), STRATA_GLM_MTP_EMBD_PIN=0 (pageable trunk embeddings).  The output is unchanged.
    bool mtp_draft_graph = false;
    bool mtp_draft_graph_explicit = false;
    /// Tokens that end an answer (the tokenizer's end-of-generation ids): depth 2 never drafts past one.
    std::vector<int32_t> stop_tokens;
    /// Lazily captured per-(trunk layer, T=1/2) decode graphs. Explicit assignments override the environment.
    bool graphs = [] { const char* p = std::getenv("STRATA_GLM_GRAPHS"); return p && std::atoi(p) != 0; }();
    /// Mapped router packet + bounded host polling instead of three D2H copies and a stream synchronize, independent
    /// of graphs (paired decode +1.9-2.1%, 2026-10-02; STRATA_GLM_ROUTER_DOORBELL=0: off; switch "router_plain" turns it off).
    bool router_doorbell = [] { const char* p = std::getenv("STRATA_GLM_ROUTER_DOORBELL"); return !p || std::atoi(p) != 0; }();
    /// Opt-in layer-major prompt processing; one expert load per layer across chunks.
    bool layer_major_prefill = false;
    /// B-1: the prompt's chunks processed G at a time, layers outer / the group's chunks inner, the residual
    /// in a VRAM ring (open() allocates it).  0 = off (the conventional chunk-major prompt), 1..8 = chunks per group.
    /// Text only, byte cache or fixed slots, with protected current-layer leases and next-layer preload.
    int prefill_group = [] { const char* p = std::getenv("STRATA_GLM_PREFILL_GROUP"); return p ? std::atoi(p) : 0; }();
    /// Opt-in request routing by uncached text tokens. Reserves G4 at open; 0 leaves the old path unchanged.
    /// Mutually exclusive with manual group, expert MMQ and layer-major options.
    int prefill_auto = 0;
    /// Experimental protected next-layer preload; requires layer_major_prefill and text/MTP/V100/CPU OFF.
    bool layer_major_overlap = false;
    bool mtp_prompt_cache_only = false; // NextN cache append without unused queries/FFN
    bool mtp_last_row_ffn = false; // experimental text NextN want && T==2: last FFN row only
    /// GLMNEXT-52 (W8-IMGMTP), opt-in: keep the NextN block (MTP) live for image sequences.  Each prompt row gets
    /// its NextN row (x[p], h[p-1]) like text; at an image position x[p] is the image embedding row the trunk saw
    /// there (not the placeholder token's embedding).  Drafts start only after the prompt.  OFF: unchanged.
    bool mtp_images = false;
    /// GLMNEXT-26 W27-IMGPREFIX2, opt-in: allow prefill_images_from (an image prompt suffix after a reused prefix) and
    /// let save/restore_prompt_end keep an image sequence (the snapshot records vision_sequence; without mtp_images the
    /// NextN rows of an image sequence are not live, so their position check is skipped and MTP stays off).  OFF:
    /// both refuse image sequences exactly as before.  The caller (serve Sequence) decides reuse by token ids and
    /// SHA-256 of the injected image rows; the engine trusts it, as it trusts the token ids for text.
    bool image_prefix_reuse = false;
    bool mla_head_batch = false; // prompt Q8_0 head GEMM; accumulation order differs
    bool mla_head_exact_batch = [] { const char* p = std::getenv("STRATA_GLM_MLA_HEAD_EXACT_BATCH"); return !p || std::atoi(p) != 0; }();
    bool bf16_gemv_exact_batch = [] { const char* p = std::getenv("STRATA_GLM_BF16_GEMV_EXACT_BATCH"); return !p || std::atoi(p) != 0; }();
    bool kda_regstate = true; // next default ON; STRATA_GLM_KDA_REGSTATE=0 or kda_legacy disables
    bool mtp_full_rows = false, mtp_all_ffn = false; // initial next switches, default OFF
    bool kda_value_split = false; // prompt-only sequential recurrence over four disjoint column groups
    /// Switch dsa_scores_compact (default ON): the scores grid covers only the pools a prompt chunk can see
    /// (dsa_scores_compact) and the graph kernel skips the blocks whose pools are all beyond the query's
    /// n_complete (dsa_scores_graph_compact).  sel / n_sel / o_lat are unchanged; STRATA_GLM_DSA_SCORES_COMPACT=0 disables.
    bool dsa_scores_compact = [] { const char* p = std::getenv("STRATA_GLM_DSA_SCORES_COMPACT"); return !p || std::atoi(p) != 0; }();
    /// GLMNEXT-26 W229 build 3 A2 (opt-in, default OFF): the decode passes' (T <= 4) DSA scores with
    /// dsa_scores_reg[_graph]_compact (q in registers, ILP 4), bitwise equal to the compact kernel's; applies only while
    /// dsa_scores_compact is ON.  STRATA_GLM_DSA_SCORES_REG=0|1 applies unless dsa_scores_reg_explicit.  No extra memory.
    bool dsa_scores_reg = false;
    bool dsa_scores_reg_explicit = false;
    std::optional<int> stage_buffers; // explicit 1..8; nullopt: env/knob/default 3
    bool prompt_trace = false; // NVTX ranges only, off by default
    bool prefill_expert_mmq = false; // S7b opt-in; changes prompt arithmetic/output.
    int prefill_expert_mmq_contract = 0; // 0 native q8 MMQ; 1 native IQ2 GU hybrid.
    uint64_t prompt_host_budget = 1ull << 30;

    /// Bounded transfer diagnostics. Coverage remains uncertified: a request
    /// is Rejected(SourceCoverageMissing) and leaves runtime execution intact.
    bool transfer_diagnostics = false;
    uint32_t transfer_decode_steps = 8;
    uint64_t transfer_run_id = 0;

    /// GLMNEXT-26 gamma0 (opt-in, default OFF = dll_path empty): the fast prefill DLL (prefix_native.dll) loaded into this
    /// process at open's end (sha256 check, guard, pi_open, the arena's host view, a pinned staging cell, one DLL
    /// thread); Engine::fast_prefill then reads a text prompt from position 0 with it.  OFF: open loads, allocates,
    /// starts and prints nothing for it.  Needs the byte cache with an arena (include/strata/glm/fast_prefill_types.hpp).
    FastPrefillOptions fast_prefill;
    /// Prompt-only GGML Dense MMQ override (requires sm_120). nullopt preserves env
    /// (SEIDAN_/SPARSION_/STRATA_GLM_PREFILL_DENSE_MMQ) or default ON; on non-sm_120 GPUs ON resolves to OFF.
    std::optional<bool> prefill_dense_mmq;
};

/// Projector rows indexed within a complete prompt, in increasing order.
struct ImageEmbeddings {
    std::vector<int32_t> positions;
    std::vector<float> rows; // [positions.size()][4096], finite F32
};

struct StepStats {
    double ms = 0;                 ///< wall time of the token
    int expert_loads = 0;          ///< experts read from the shards (disk pool) or copied from the arena (DMA)
    int expert_hits = 0;           ///< experts served from the VRAM cache
    int expert_cpu = 0;            ///< experts computed by the CPU in RAM
    int expert_v100 = 0;           ///< experts computed by the V100 tier
    double v100_wait_ms = 0;       ///< host time waiting for the V100 after the CPU's share was done
    int prefetched = 0;            ///< experts copied ahead of their layer (prefetch)
    int prefetch_used = 0;         ///< ... of which the layer then selected
    double cpu_ms = 0;             ///< host time inside the CPU expert pool
    double sync_ms = 0;            ///< host time waiting for the GPU (the per-layer router read-backs and the logits)
    int drafted = 0, accepted = 0; ///< step_mtp: drafts verified since reset(), and how many the trunk kept
    int skipped = 0;               ///< step_mtp: drafts below mtp_min_p (plain steps instead)
    int drafted2 = 0, accepted2 = 0; ///< step_mtp depth 2: second drafts verified (three-token passes), kept
    double draft_ms = 0;           ///< step_mtp: host time of this round's draft (the NextN block + its logits)
    uint64_t h2d_bytes = 0;        ///< host -> primary GPU over PCIe (expert copies, embeddings, CPU / V100 rows)
    uint64_t d2h_bytes = 0;        ///< primary GPU -> host (logits, layer inputs for the CPU / V100)
    uint64_t v100_bytes = 0;       ///< host <-> V100 (layer inputs in, expert rows out; PCIe 3.0 x1)
    int graph_launches = 0, graph_captures = 0, graph_updates = 0;
    uint64_t mla_exact_key_calls = 0, mla_exact_value_calls = 0;
    uint64_t bf16_exact_calls = 0, bf16_exact_multi_calls = 0;
    int doorbell_fallbacks = 0;     ///< bounded router polling expired: waited for its CUDA event
};

/// Every (layer, expert) of the trunk's MoE layers, most used first: a neurall llama.cpp "MEH4" profile's count over
/// the layer's total (every layer weighs the same); the model order when `profile` is empty.  The engine hosts the
/// head on the V100 and warm-starts the 5090's LRU pool with what follows; the arena stores the V100's share last.
std::shared_ptr<const RankSnapshot> resolve_expert_rank(const Model& model, const std::string& profile, std::string& err);
std::vector<std::pair<int, int>> rank_experts(const Model& model, const std::string& profile, std::string& err);

/// How many of `rank`'s head fit on the V100 now: its free memory minus V100Tier::margin_bytes()
/// (STRATA_GLM_V100_MARGIN_MIB, default 256).  Call after V100Tier::preflight(), and again after the arena is pinned
/// (registering it maps it into the V100's context too, ~150 MiB here) - the arena's cold set may be larger than
/// what the V100 ends up hosting (the rest are just unpinned).
int v100_fit_experts(const Model& model, const std::vector<std::pair<int, int>>& rank, int exclude_device = -1);

/// GLMNEXT-87 Phase 0: Engine::open's stages and the V100 tier's upload, in seconds (serve's INFO startup_ms line).
/// dense: open up to fill_cache (the non-routed tensors and buffers); warm: the 5090's warm start; nextn: open_mtp;
/// fast_open: the opt-in fast prefill; v100_*: the tier's allocations, upload, its DMA part and open's wait for it.
struct EngineStartupTimes {
    double dense_s = 0, warm_s = 0, nextn_s = 0, fast_open_s = 0;
    double v100_alloc_s = 0, v100_load_s = 0, v100_h2d_s = 0, v100_wait_s = 0;
};

class Engine {
public:
    Engine();
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    bool open(const Model& model, const EngineOptions& opt, std::string& err);
    std::shared_ptr<const RankSnapshot> rank_snapshot() const;
    std::vector<int> rank_hosted() const;
    bool rank_combine() const;

    /// One token through all 45 layers at the next position; `logits` gets the 154,880 logits.
    bool step(int32_t token, std::vector<float>& logits, StepStats* stats, std::string& err);

    /// A prompt: `n` tokens in chunks of max_batch; `logits` gets the last token's.  Stats are summed over chunks.
    bool prefill(const int32_t* tokens, int n, std::vector<float>& logits, StepStats* stats, std::string& err,
                 const std::atomic<bool>* stop = nullptr,
                 const std::function<void(size_t,size_t)>& progress = {});
    /// A fresh image sequence. All projector rows replace token embeddings and are copied to all four HC streams.
    /// Speculative decoding is disabled for this sequence; reset() restores text MTP.
    bool prefill_images(const int32_t* tokens, int n, const ImageEmbeddings& images,
                        std::vector<float>& logits, StepStats* stats, std::string& err,
                        const std::atomic<bool>* stop = nullptr,
                        const std::function<void(size_t,size_t)>& progress = {});

    /// W27 (opt.image_prefix_reuse only): continue the resident sequence at position `begin` (== position()) with
    /// the prompt suffix tokens[0, n) = prompt[begin, begin + n).  images.positions are ABSOLUTE prompt positions,
    /// all in [begin, begin + n) (may be empty when every image lies in the reused prefix).  Marks the sequence as an
    /// image sequence (MTP off unless mtp_images).  Refused when the option is OFF.
    bool prefill_images_from(const int32_t* tokens, int n, int64_t begin, const ImageEmbeddings& images,
                             std::vector<float>& logits, StepStats* stats, std::string& err,
                             const std::atomic<bool>* stop = nullptr,
                             const std::function<void(size_t,size_t)>& progress = {});

    /// Greedy self-speculative decoding (EngineOptions::mtp): `token` is the last emitted token, not yet fed.  The
    /// NextN block drafts the next one (with mtp_depth2 maybe two), the trunk verifies them in one pass; `emitted`
    /// gets the 1-3 tokens the trunk's argmax chose (identical to greedy step() decoding up to kernel rounding).  Call
    /// after prefill().  last_logits (optional): the logits that chose the last emitted token (a server keeps them for
    /// prompt reuse).  max_emit: the caller stops after this many more tokens - no second draft is fed when it could
    /// not be emitted (nor after a first draft in stop_tokens), so the fed tokens stay a prefix of the answer.
    bool step_mtp(int32_t token, std::vector<int32_t>& emitted, StepStats* stats, std::string& err,
                  std::vector<float>* last_logits = nullptr, int max_emit = 3);

    /// Host verification of deterministic NextN drafts. verifier has (draft_count+1) full vocabulary rows.
    /// Return accepted draft count; emitted is the accepted prefix plus replacement/bonus, or stops at EOG.
    /// The last emitted token remains unfed. Callback exceptions invalidate the sequence through guarded().
    using MtpSampler = std::function<int(const int32_t* drafts, int draft_count,
                                         const std::vector<float>& verifier, std::vector<int32_t>& emitted)>;
    bool step_mtp_sampling(int32_t token, std::vector<int32_t>& emitted, const MtpSampler& sampler,
                           StepStats* stats, std::string& err, std::vector<float>* last_logits = nullptr,
                           int max_emit = 3);

    /// W8-GPUSAMP (opt-in, default OFF).  After enable_trunk_pick(), step_mtp / step_mtp_sampling keep the verify
    /// rows on the device and read back per row only the `k` (= 64) best (score desc, id asc) ids and their float
    /// scores (all-finite rows; any non-finite value: the full rows and the unchanged host path).  The decisions are
    /// those of the full rows: greedy = ids[0]; sampling through `top` (the host law over those k, which is the whole
    /// law since top_k <= 64).  When a round decided from the device rows, *last_logits is NOT written: call
    /// fetch_last_logits() before any other Engine call that runs a pass (a pass invalidates the pending row).
    struct VerifierTopRow { const int32_t* ids; const float* vals; };
    using MtpTopSampler = std::function<int(const int32_t* drafts, int draft_count, const VerifierTopRow* rows, int k,
                                            int vocab, std::vector<int32_t>& emitted)>;
    bool step_mtp_sampling(int32_t token, std::vector<int32_t>& emitted, const MtpSampler& sampler,
                           const MtpTopSampler& top, StepStats* stats, std::string& err,
                           std::vector<float>* last_logits, int max_emit);
    bool enable_trunk_pick(std::string& err);
    bool trunk_pick() const noexcept;
    /// The pending device row (if any) into `logits` (unchanged when none is pending).
    bool fetch_last_logits(std::vector<float>& logits, std::string& err);

    /// T (1 .. max_batch) consecutive tokens in one pass; `logits` gets the last token's.
    bool forward(const int32_t* tokens, int T, std::vector<float>& logits, StepStats* stats, std::string& err);

    int64_t position() const;
    void reset();                  ///< an empty sequence (caches and recurrent states cleared)
    /// One text prompt boundary, pinned host storage. Caller retains matching tokens/logits.
    /// Absolute MLA/DSA prefixes stay in place; recurrent and ring-tail state is copied.
    /// Opt-in startup allocation, after open()/startup switches. Failure disables this optimization only.
    bool prepare_prompt_end(std::string& err);
    const char* prompt_end_error() const noexcept;
    bool prompt_end_failure_fatal() const noexcept;
    /// Public calls on an Engine must be serialized. Optional host failures do not require reset().
    bool save_prompt_end(std::string& err);
    bool restore_prompt_end(std::string& err);
    void clear_prompt_end() noexcept;
    uint64_t prompt_end_bytes() const noexcept;
    /// GLMNEXT-1 W7-P0PREP (opt-in; nothing else calls these). A text prompt boundary from a PrefixImage v1 (e.g. a
    /// layer-major prefill's state): reset, then the KDA states / conv histories, the MLA latent + DSA pooled rows,
    /// the raw key / gate tail, the NextN cache and hprev are copied in; pos = mpos = n, nothing pending. The image's
    /// logits (if any) are the caller's to sample from. Public calls must be serialized like every other one.
    /// also a native q8 / q4 image (export_prefix with PrefixExportOptions::native_kv) of the engine's own
    /// mode, bit exact.  A malformed format tag (also a duplicated or invalid kv_in_place, or kv_in_place together with
    /// the native keys), a kv_in_place image (accepted only from the engine's own fast prefill call) or a native image
    /// that does not fit (another mode, row bytes, shape, a bad row) is refused before any side effect: the resident
    /// sequence and the prompt-end snapshot stay.  Any
    /// failure after the first copy returns only once every copy from `image` has completed.
    bool import_prefix(const PrefixImage& image, std::string& err);
    /// The current text prompt boundary (after prefill(), no pending NextN rows) in the same layout, plus the last
    /// logits; the caller sets meta tokens_sha256 before writing it.
    bool export_prefix(PrefixImage& image, std::string& err);
    /// the same with options (PrefixExportOptions::native_kv).  On any failure the image is left empty and
    /// every queued copy into it has completed (no DMA into a freed buffer).
    bool export_prefix(PrefixImage& image, std::string& err, const PrefixExportOptions& opt);
    /// GLMNEXT-26 gamma0 (EngineOptions::fast_prefill, opt-in): a text prompt of n tokens from position 0 through the fast
    /// prefill DLL - the planner's passes and program, the tail of the expert cache's segment 0 lent (fast_lend), the
    /// DLL run on its thread (*stop reaches its STOP cell), the span taken back and re-warmed (fast_return), the sink's
    /// PrefixImage imported (import_prefix: the resident sequence is replaced); `logits` gets the image's logits.
    /// false + err, info->route: "refused" (nothing changed: the caller may take prefill()), "failed" (the span was given
    /// back and the sequence reset: prefill() may follow), "cancelled" (err "cancelled"), "broken" (no drain proof: the
    /// engine refuses further use).  ON only; every call prints one INFO line to stderr.
    bool fast_prefill(const int32_t* ids, int n, std::vector<float>& logits, StepStats* stats, std::string& err,
                      const std::atomic<bool>* stop = nullptr, FastPrefillInfo* info = nullptr);
    /// What fast_prefill would do for n tokens: the lend cap (segment 0's usable bytes at open), the planner's passes
    /// and span, the estimate (fast_prefill_estimate_s).  ok = false when OFF or when it would refuse the plan.
    FastPrefillPlan fast_prefill_plan(int n) const;
    bool fast_prefill_on() const noexcept;
    /// Phase 2A/2B: true when the loaded fast prefill DLL supports chunk-streamed IQ (p2_prefix_has_chunk_iq() == 1).
    bool fast_prefill_has_chunk_iq() const noexcept;
    /// R7.4 Phase 2C: true when kv_in_place is active (DLL supports v3/img_v2 + fp16 KV + NextN + env not "0").
    bool fast_prefill_has_kv_in_place() const noexcept;
    /// GLMNEXT-87 Phase 0: the stages of open (valid after a successful open).
    EngineStartupTimes startup_times() const noexcept;
    /// GLMNEXT-83 WP2: what open did with EngineOptions::fast_prefill - requested, on, skipped (optional=1 and a soft
    /// failure: the engine runs without the DLL) and the failing class / stage / code / os_error.  OFF: all default.
    FastPrefillStatus fast_prefill_status() const;
    /// A fast prefill call ended without a drain proof (route "broken", reason no_drain_proof): the DLL's workers or
    /// streams may still use the lent span, the arena's blobs, the staging cells, the weights or the call's records.
    /// The engine then refuses every call - each public entry that could touch the GPU, the expert cache or those
    /// records checks first, before any side effect (fast_entry_refused): reset() does nothing, set_knob / set_switch
    /// and the passes return false - and ~Engine synchronizes and frees nothing (the expert arena is told to keep
    /// its memory).  The process that owns it should report the request and end without the usual teardown (the serve
    /// prints its ERR, flushes and calls std::_Exit).  false while fast prefill is off.
    bool fast_quarantined() const noexcept;
    /// GLMNEXT-85 Option B1 (opt-in; the serve's --fast-prefill-vision-full 1): an image prompt of n tokens from position
    /// 0 through the DLL's p2_prefix_run_borrowed_img_v1 - the rows replace the token embedding at their positions inside
    /// the DLL (before the HC streams and the NextN cache read it), as prefill_images does here.  Refused before anything
    /// changes (info->route "refused", the caller may take Option A or prefill_images) when: fast prefill is off, the DLL
    /// lacks _img_v1 (reason no_img_v1) or api != 2 (img_v1_api), EngineOptions::mtp_images is off (image_mtp_off), the rows
    /// are not valid (images_empty / images_shape / images_order / images_range / images_nonfinite: fast_image_rows_check)
    /// and every refusal of fast_prefill.  Imported: an image sequence (vision_sequence, NextN with the image rows as with
    /// mtp_images), pos = mpos = n; `logits` gets the DLL's.  failed / cancelled / broken as fast_prefill.
    bool fast_prefill_images(const int32_t* ids, int n, const ImageEmbeddings& images, std::vector<float>& logits,
                             StepStats* stats, std::string& err, const std::atomic<bool>* stop = nullptr,
                             FastPrefillInfo* info = nullptr);
    /// GLMNEXT-85 B1: true when fast_prefill_images could run at all (fast prefill on, the DLL's _img_v1 entry with api 2,
    /// mtp_images); else false + why (off / no_img_v1 / img_v1_api / image_mtp_off).  Changes nothing.
    bool fast_prefill_images_ready(std::string* why = nullptr) const;
    /// A/B switches between passes (benchmarks; public calls on one Engine must not overlap): mtp_full_rows, ids_copy
    /// (the reference paths; all false: the defaults), kda_legacy (the old KDA recurrence kernel; "kda_regstate" is its
    /// inverse, true by default).
    /// false: unknown name.
    bool set_switch(const std::string& name, bool on);
    /// A/B settings between passes: stage_bufs (<= the 8 allocated), cache_slots (<= the cache's slots: fewer in use),
    /// mtp_min_p (percent); "defaults" restores them all.
    bool set_knob(const std::string& name, int value);

    struct Impl;

    /// Rejected or sealed diagnostics only. Externally serialize with all
    /// Engine operations; synchronize publication to readers and keep this
    /// Engine alive without reopening while its view pointers are in use.
    telemetry::View transfer_diagnostics_view() const noexcept;
    /// End diagnostics without CUDA operations; an in-flight API seals when
    /// its outer guard exits. Stopping early produces an incomplete prefix.
    void stop_transfer_diagnostics() noexcept;
    int staging_buffers() const noexcept;
    /// Allocated ring faces (0: unavailable). Manual mode may reduce G on OOM; auto reserves exactly G4 or none.
    /// In auto mode this is capacity, not the route of the current request; use prefill_auto_decision().
    int prefill_group() const noexcept;
    PrefillAutoDecision prefill_auto_decision(size_t new_tokens, bool image = false) const noexcept;
    /// The batch-prefetch threshold in effect: a chunk of at least this many tokens prefetches every expert of the
    /// next MoE layer (EngineOptions::batch_prefetch_t / STRATA_GLM_BATCH_PREFETCH_T, default 128).
    int batch_prefetch_t() const noexcept;
    bool dsa_partial_v2() const noexcept;
    int dsa_partial_v2_heads() const noexcept;
    int hit_first() const noexcept;                       // GLM53FLASH-125: the decode hit-first mode now in use
    int cache_policy() const noexcept;                    // W226: 1 = aged_lfu active in the byte cache, else 0
    double cache_decay() const noexcept;                  // W226: aged_lfu's decay per decode pass
    bool cache_two_speed() const noexcept;                // Build 7b: STRATA_GLM_CACHE_TWO_SPEED active
    double cache_decay_fast() const noexcept;             // Build 7b: 2-speed fast decay
    double cache_decay_slow() const noexcept;             // Build 7b: 2-speed slow decay
    double cache_alpha() const noexcept;                  // Build 7b: 2-speed fast weight
    bool mtp_async_h2d() const noexcept;                  // W226 C1-a: the async NextN path is in use
    bool dsa_scores_reg() const noexcept;                 // W229 A2: the register DSA scores kernel is in use (decode)
    uint64_t mtp_cache_misses() const noexcept;           // W229 (W215 Part B): NextN expert cache misses, cumulative
    bool mtp_draft_graph() const noexcept;                // W234 C1-b: the split NextN draft graphs are in use
    /// W234 Part 3a (W233 M3): serve calls this once after a new prompt was read in full.  ON (option + aged_lfu
    /// active): ExpertAllocator::reset_heat() and true; otherwise nothing happens and false.
    bool reset_heat_new_prompt() noexcept;
    bool aged_reset_new_prompt() const noexcept;          // W234 Part 3a: the option is ON and aged_lfu is active
    uint64_t aged_heat_resets() const noexcept;           // W234 Part 3a: resets done since open
    bool elastic_fine() const noexcept;                   // Build 7a B7-1: STRATA_GLM_ELASTIC_FINE=1 active
    int kv_cache_quant() const noexcept;                  // KV quant: 0 fp16, 1 q8, 2 q4 (the opened mode)
    int64_t kv_latent_row_bytes() const noexcept;         // KV quant: bytes per cached latent row (1024 / 544 / 288)
    uint64_t kv_quant_saved_bytes() const noexcept;       // KV quant: VRAM saved vs fp16 over every MLA latent cache
    bool token_pf() const noexcept;                       // Build 7c B7-3: STRATA_GLM_TOKEN_PF active
    int token_pf_layers() const noexcept;                 // Build 7c B7-3: target MoE layer count from L3 (0 when OFF)
    int token_pf_budget() const noexcept;                 // Build 7c B7-3: max prefetches per decode round (0 when OFF)
    int dsa_partial_v2_min_t() const noexcept;
    bool prefill_expert_mmq() const noexcept;
    int prefill_expert_mmq_contract() const noexcept;
    bool prefill_expert_output_changes() const noexcept;

private:
    bool forward_body(const int32_t* tokens, int T, std::vector<float>& logits, StepStats* stats, std::string& err);
    bool forward_impl(const int32_t* tokens, int T, std::vector<float>& logits, StepStats* stats, std::string& err);
    /// One trunk pass (no NextN rows); forward() adds them when the NextN block is loaded.
    bool pass(const int32_t* tokens, int T, std::vector<float>& logits, StepStats* stats, std::string& err);
    bool prefill_impl(const int32_t* tokens, int n, const ImageEmbeddings* images,
                      std::vector<float>& logits, StepStats* stats, std::string& err,
                      const std::atomic<bool>* stop,
                      const std::function<void(size_t,size_t)>& progress);
    /// fast_prefill (images == nullptr) and GLMNEXT-85 B1 fast_prefill_images (images != nullptr): one body.
    bool fast_prefill_run(const int32_t* ids, int n, const ImageEmbeddings* images, std::vector<float>& logits,
                          StepStats* stats, std::string& err, const std::atomic<bool>* stop, FastPrefillInfo* info_out);
    bool prefill_layer_major(const int32_t* tokens, int n, std::vector<float>& logits,
                             StepStats* stats, std::string& err, const std::atomic<bool>* stop,
                             const std::function<void(size_t,size_t)>& progress);
    /// B-1: the layers outer, prefill_group chunks inner, the residual in the VRAM ring (no host round trip).
    bool prefill_layer_major_group(const int32_t* tokens, int n, std::vector<float>& logits,
                                   StepStats* stats, std::string& err, const std::atomic<bool>* stop,
                                   const std::function<void(size_t,size_t)>& progress);
    bool step_mtp_body(int32_t token, std::vector<int32_t>& emitted, StepStats* stats, std::string& err,
                       std::vector<float>* last_logits, int max_emit, const MtpSampler* sampler = nullptr,
                       const MtpTopSampler* top = nullptr);
    std::unique_ptr<Impl> p_;
};

}  // namespace strata::glm
