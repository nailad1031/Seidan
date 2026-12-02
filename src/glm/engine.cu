// src/glm/engine.cu - see include/strata/glm/engine.hpp.  The order of operations is the spec's §3.3-3.10.
#include "strata/glm/engine.hpp"
#include "sparsion_env.hpp"
#include "strata/glm/prefix_image.hpp"
#include "strata/glm/kv_quant.hpp"                 // KV cache quantization (opt-in --kv-cache-quant, default fp16)
#include "moe_chain.cuh"
#include "strata/glm/hit_first.hpp"
#include "strata/glm/prompt_group.hpp"
#include "strata/glm/prefill_gate.hpp"
#include "strata/glm/prompt_trace.hpp"
#include "strata/glm/prefill_dense_mmq.hpp"
#include "strata/glm/prefill_expert_mmq.hpp"
#include "strata/glm/arena.hpp"
#include "strata/glm/cpu_experts.hpp"
#include "strata/glm/expert_alloc.hpp"
#include "strata/glm/mtp_moe.hpp"
#include "mtp_async_plan.hpp"                                 // W226 C1-a (header only)
#include "strata/glm/q8_bf16.hpp"
#include "mtp_draft_capture.hpp"
#include "gpu_pick.cuh"                 // W8-GPUSAMP: opt-in device picks between passes (default OFF)
#include "early_pf.hpp"
#include "strata/glm/token_pf_plan.hpp" // Build 7c B7-3 (opt-in, default OFF): token -> expert prefetch (host only)
#include "bridge_graph_plan.hpp"        // W247 build 6b C3 (opt-in): STRATA_GLM_BRIDGE_GRAPH's pair rule (host only)
#include "strata/glm/kda_graph_plan.hpp" // opt-in KDA pointer-state-keyed decode graphs (host only)
#include "strata/glm/miss_skip.hpp"     // W14-MISSSKIP (opt-in): the host rule            // W8-COPYADV
#include "strata/glm/v100_tier.hpp"
#include "strata/glm/expert_transfer_engine_admission.hpp"
#include "strata/glm/copy_pool.hpp"       // W239 build 5 Part 2: CopyPool, opt-in AVX2 non-temporal copies
#include "strata/glm/fast_lend_plan.hpp"   // GLMNEXT-26 gamma0 (opt-in, default OFF): the fast prefill DLL's host decisions
#include "strata/glm/fast_prefill_convert.hpp"  // R7.4 Phase 2C: check_kv_in_place_layout
#include "strata/glm/fast_prefill_plan.hpp"     // R7.4 Phase 2C: env_kv_in_place_enabled
#include "fast_prefill_dll.hpp"            // ... its loader and the DLL thread (host only)
#include "strata/glm/fast_stage_owner.hpp"  // prefix DLL v3.3 (opt-in): the staging trio's ownership token
#include "strata/glm/fast_call_guard.hpp"   // the DLL call's frame and its guard (no drain proof: everything kept)
#include "strata/glm/fast_weight_table.hpp" // prefix DLL v3.3 (opt-in): the resident weights' table

#include "strata/artifact/dequant.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>
#include <cuda/atomic>
#include <nvtx3/nvToolsExt.h>   // header-only ranges for nsys (-t cuda,nvtx); no-ops without a tool attached

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <list>
#include <map>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::glm {

namespace {

namespace K = strata::kernels;

using IdsCompletionAtomic = cuda::atomic_ref<uint32_t, cuda::thread_scope_system>;
static_assert(sizeof(uint32_t) == 4);
static_assert(IdsCompletionAtomic::required_alignment <= alignof(uint32_t));
static_assert(64 % IdsCompletionAtomic::required_alignment == 0);
static_assert(IdsCompletionAtomic::is_always_lock_free);
constexpr uint32_t kIdsUnpublished = UINT32_MAX; // -1 bits; reserved, like the payload's -1 sentinel

constexpr int kTypeF32 = 0, kTypeQ8_0 = 8, kTypeQ3_K = 11, kTypeQ4_K = 12, kTypeQ6_K = 14, kTypeBF16 = 30;
constexpr int kTypeQ5_K = 13;   // GLM53FLASH-87: the huihui Q2 file's non-expert matrices
constexpr int kVocab = 154880;
constexpr int kQLora = 1536;
constexpr int kFfDense = 12288, kFfExpert = 2048;
constexpr int kAttnBatch = 32;        // queries per dsa_attention call (its work buffer)

#define ECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { err = std::string(#x) + ": " + cudaGetErrorString(e_); return false; } } while (0)
// A copy into (or the event of) a reserved cache slot: the slot is registered before its copy, so a failure leaves a
// valid-looking unfilled slot - the engine refuses further use (`broken` survives reset; Codex R-1).
#define BCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { err = std::string(#x) + ": " + cudaGetErrorString(e_); broken = err; return false; } } while (0)
#define TRANSFER_BCK(owner, x, observer) do { \
    const cudaError_t strata_transfer_result_ = (x); \
    if (STRATA_TRANSFER_ACTIVE(owner)) STRATA_TRANSFER_OBSERVER_(owner, observer) \
    if (strata_transfer_result_ != cudaSuccess) { \
        err = std::string(#x) + ": " + cudaGetErrorString(strata_transfer_result_); broken=err; return false; \
    } \
} while (0)

#include "strata/glm/expert_transfer_observer.hpp"

/// A device copy of one GGUF tensor.
struct DevW {
    void* p = nullptr;
    int type = -1;
    int64_t ne0 = 0, ne1 = 1, ne2 = 1;
    // set by upload (the prefix DLL v3.3 weight table, opt-in): ne3, the allocation's bytes, and for a Q8_0 tensor
    // expanded to BF16 at load whether every block's scale d was finite before the expansion
    int64_t ne3 = 1;
    uint64_t bytes = 0;
    bool bf16_from_q8 = false, bf16_from_q8_verified = false;
};

struct Layer {
    std::map<std::string, DevW> t;        // every non-routed tensor of the block, by suffix ("attn_q.weight")
    bool kda = true, moe = false;
    float clamp_exp = 0.0f, clamp_shexp = 0.0f;
    // state
    DsaCache cache{};                     // MLA layers
    float* kda_state = nullptr;           // KDA layers: [64][128][128]
    float* hist[3] = {nullptr, nullptr, nullptr};   // KDA q/k/v conv histories [3][8192]
    // speculative decoding: the state / histories after the first token of a 2-token verify pass; a rejected second
    // token swaps them in (no copy)
    float* kda_side = nullptr;
    float* hist_side[3] = {nullptr, nullptr, nullptr};
    float* kda_side2 = nullptr;                           // after the second token (MTP depth 2)
    float* hist_side2[3] = {nullptr, nullptr, nullptr};
    // Immutable physical KDA buffer pointers: [0]=initial state, [1]=side, [2]=side2.
    float* kda_buf[kda_graph::kSlots] = {nullptr, nullptr, nullptr};
    float* hist_buf[kda_graph::kSlots][3] = {};
    const DevW& w(const std::string& s) const {
        auto it = t.find(s);
        if (it == t.end()) { std::fprintf(stderr, "glm engine: missing tensor %s\n", s.c_str()); std::exit(3); }
        return it->second;
    }
};

/// The V100 returns one row, the router-weighted sum of its experts (V100Return::weighted_sum), written into the part
/// of its first slot r0: that slot's weight becomes 1 and its other slots' 0 (their parts rows hold finite values:
/// `parts` is zeroed at open and only ever written with expert outputs).
/// dst (mapped pinned host memory) = src: the prompt's router ids reach the host without the copy engine, so they do
/// not queue in front of (or behind) the bulk expert copies on the 5090's single copy engine (Task P #2).
__global__ void copy_i32_kernel(int32_t* dst, const int32_t* src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}
/// Switch "ids_doorbell" (default off): copy_i32_kernel's copy as ONE CTA that then publishes a completion word, the
/// GLM53FLASH-56: every thread keeps its system fence, then the CTA barrier orders its payload stores before thread
/// 0's system fence and system-scope release store.  The host's system-scope acquire load of that publication orders
/// its ordinary payload reads.  This is one CTA and one outstanding publication per Engine (serialized callers).
/// Sequence values wrap and skip 0 / kIdsUnpublished; they are not unique over the Engine's lifetime.
__global__ void ids_publish_kernel(int32_t* dst, const int32_t* src, int n, uint32_t* seq_out, uint32_t seq) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        IdsCompletionAtomic(*seq_out).store(seq, cuda::memory_order_release);
    }
}

/// The argmax of v[0, n) (the lowest index on ties, like std::max_element) and its softmax probability (float exps
/// summed in double; the host loop used double exps - p differs by ~1e-7, a speed decision only): a draft's (token, p) without copying 154,880 logits to the host and summing
/// their exps there (~0.3 ms a draft on the CPU, two drafts a round with depth 2).  One block of 1024 threads.
struct DraftPick { int32_t id; float p; };
static_assert(sizeof(DraftPick) == sizeof(ArgmaxPick) && offsetof(DraftPick, p) == offsetof(ArgmaxPick, p),
              "W8-SMALL: argmax_p_split writes DraftPick's layout");
__global__ void __launch_bounds__(1024) argmax_p_kernel(const float* __restrict__ v, int n, DraftPick* out) {
    __shared__ float smax[1024];
    __shared__ int sidx[1024];
    __shared__ double ssum[1024];
    const int t = threadIdx.x;
    float m = -INFINITY;
    int mi = 0x7fffffff;
    for (int i = t; i < n; i += blockDim.x) {
        const float x = v[i];
        if (x > m) { m = x; mi = i; }                    // i grows per thread: the first max of this thread's stride
    }
    smax[t] = m;
    sidx[t] = mi;
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h >>= 1) {
        if (t < h) {
            const float a = smax[t + h];
            const int ai = sidx[t + h];
            if (a > smax[t] || (a == smax[t] && ai < sidx[t])) { smax[t] = a; sidx[t] = ai; }
        }
        __syncthreads();
    }
    const float mx = smax[0];
    double z = 0;
    for (int i = t; i < n; i += blockDim.x) z += (double) expf(v[i] - mx);   // float exp (FP64 is 1/64 rate here)
    ssum[t] = z;
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h >>= 1) {
        if (t < h) ssum[t] += ssum[t + h];
        __syncthreads();
    }
    if (t == 0) { out->id = sidx[0]; out->p = (float) (1.0 / ssum[0]); }
}

/// dst (device) = src (a mapped host alias), n 32-bit words: the decode tables / V100 return packet reach the 5090
/// without a copy-engine memcpy node (one copy engine under WDDM: each small node cost ~30 us before its consumer -
/// Codex S).  The bytes and their consumers are unchanged.
__global__ void copy_words_kernel(uint32_t* dst, const uint32_t* src, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
/// W14-MISSSKIP (opt-in STRATA_GLM_MISS_SKIP_RANK, output changes): the decode router weights times the host's per-entry
/// scale (0 for a skipped miss, the row's renormalisation factor or 1 for the rest), in place, before the combine.
/// One block per entry; a skipped entry's part row (not written by the grouped call) is also set to 0, so a stale
/// non-finite value cannot reach the combine (0 x NaN) - review F1.
__global__ void miss_skip_scale_kernel(float* rw, const float* scale, float* parts, int width) {
    const int i = blockIdx.x;
    const float f = scale[i];
    if (threadIdx.x == 0) rw[i] *= f;
    if (f == 0.0f)
        for (int c = threadIdx.x; c < width; c += blockDim.x) parts[(size_t) i * width + c] = 0.0f;
}
/// GLM53FLASH-125 STRATA_GLM_HIT_FIRST_CHECK: the 5090 rows (the one table's entries) of the phases' parts against the
/// one call's shadow, bit for bit; the differing words are added to a mapped counter.  One block per entry.
__global__ void hit_first_compare_kernel(const float* parts, const float* shadow, const int32_t* grp_start,
                                         const int32_t* n_groups, const int32_t* ent_dst, int width, unsigned* bad) {
    const int e = blockIdx.x;
    if (e >= grp_start[*n_groups]) return;
    const size_t row = (size_t) ent_dst[e] * (size_t) width;
    unsigned n = 0;
    for (int c = threadIdx.x; c < width; c += blockDim.x)
        n += __float_as_uint(parts[row + c]) != __float_as_uint(shadow[row + c]);
    if (n) atomicAdd(bad, n);
}

/// y = a + b (+ c)
__global__ void add_kernel(float* y, const float* a, const float* b, const float* c, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i] + (c ? c[i] : 0.0f);
}

struct V100Fold { int r0[4]; unsigned mask[4]; };
/// grid (4096 / 256, T * 8): slot (t, r) of the V100: weight 1 for r0[t] (its part holds the weighted row), 0 and a
/// zeroed part for the others (so the combine never multiplies a stale value by 0).
__device__ __forceinline__ V100Fold fold_value(V100Fold f) { return f; }
__device__ __forceinline__ V100Fold fold_value(const V100Fold* f) { return *f; }
template <class Fold>
__global__ void v100_fold_kernel(float* rw, float* parts, Fold value, int T) {
    const V100Fold f = fold_value(value);
    const int t = blockIdx.y / kExpertsUsed, r = blockIdx.y % kExpertsUsed;
    if (t >= T || !((f.mask[t] >> r) & 1u)) return;
    const bool first = r == f.r0[t];
    if (blockIdx.x == 0 && threadIdx.x == 0) rw[t * kExpertsUsed + r] = first ? 1.0f : 0.0f;
    if (!first) parts[((size_t) t * kExpertsUsed + r) * kEmbd + blockIdx.x * blockDim.x + threadIdx.x] = 0.0f;
}

// One producer CTA, one host consumer. Each producer fences its payload stores before thread 0 publishes the
// naturally aligned 32-bit sequence. This is not a CPU/GPU shared atomic or an unbounded GPU wait.
struct alignas(64) RouterPacket {
    volatile uint32_t sequence;
    int32_t ids[4 * kExpertsUsed];
    float rw[4 * kExpertsUsed];
    float x[4 * kEmbd];
    uint32_t xq[4 * kEmbd / 32 * 36 / 4];                // x as q8_1 rows (the V100's input, v100_xq)
};
__global__ void router_publish_kernel(const int32_t* ids, const float* rw, const float* x, const uint32_t* xq,
                                      RouterPacket* packet, uint32_t* sequence, int T, bool need_x) {
    for (int i = threadIdx.x; i < T * kExpertsUsed; i += blockDim.x) {
        packet->ids[i] = ids[i];
        packet->rw[i] = rw[i];
    }
    if (need_x)
        for (int i = threadIdx.x; i < T * kEmbd; i += blockDim.x) packet->x[i] = x[i];
    if (xq)
        for (int i = threadIdx.x; i < T * kEmbd / 32 * 36 / 4; i += blockDim.x) packet->xq[i] = xq[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) packet->sequence = ++*sequence;
}

// GLMNEXT-26 W226 C1-a (opt-in --mtp-async-h2d): the NextN draft's 8 router ids through a mapped doorbell, published
// as router_publish_kernel does (payload, system fence, barrier, then the sequence word).
struct alignas(64) MtpRouterPacket {
    volatile uint32_t sequence;
    int32_t ids[kExpertsUsed];
};
__global__ void mtp_router_publish_kernel(const int32_t* ids, MtpRouterPacket* packet, uint32_t* sequence) {
    if (threadIdx.x < kExpertsUsed) packet->ids[threadIdx.x] = ids[threadIdx.x];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) packet->sequence = ++*sequence;
}
// GLMNEXT-26 W234 build 4 C1-b (opt-in --mtp-draft-graph): the draft's (id, p) through a mapped doorbell.  The pick
// kernels write the device word pair d_pick_tmp; this one thread reads it (stream order), stores the payload, fences
// and publishes the sequence: the single-thread release of router_publish_kernel / mtp_router_publish_kernel.
struct alignas(64) MtpPickPacket {
    int32_t id;
    float p;
    volatile uint32_t sequence;
};
__global__ void mtp_pick_publish_kernel(const DraftPick* src, MtpPickPacket* packet, uint32_t* sequence) {
    packet->id = src->id;
    packet->p = src->p;
    __threadfence_system();
    packet->sequence = ++*sequence;
}

// W8-COPYADV (opt-in STRATA_GLM_EARLY_PF): the early router.  In a decode prefix graph, beside the attention (own
// stream), the layer's own router on its attention input (U after hc_pre, normalized with ffn_norm) predicts the layer's
// experts ~0.1-0.3 ms before the real router; the host copies the predicted misses on xs while the attention runs.
// Only the cache placement changes (the real router still decides): the output is the same.
struct alignas(64) EarlyPacket {
    volatile uint32_t sequence;
    int32_t layer, tokens;
    int32_t ids[4 * kExpertsUsed];
};
__global__ void early_publish_kernel(const int32_t* ids, EarlyPacket* packet, uint32_t* sequence, int layer, int T) {
    for (int i = threadIdx.x; i < T * kExpertsUsed; i += blockDim.x) packet->ids[i] = ids[i];
    if (threadIdx.x == 0) { packet->layer = layer; packet->tokens = T; }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) packet->sequence = ++*sequence;
}

struct ReturnMeta {
    int count;
    int dst[4 * kExpertsUsed];
    V100Fold fold;
    chain::Receipt receipt;
};
struct ReturnPacket { ReturnMeta meta; float rows[4 * kExpertsUsed * kEmbd]; };
__global__ void return_scatter_kernel(const ReturnPacket* packet, float* parts, float* prefix) {
    const int r = blockIdx.y;
    if (r >= packet->meta.count) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float* dst = prefix && packet->meta.receipt.mode == chain::Mode::weighted ? prefix : parts;
    dst[(size_t) packet->meta.dst[r] * kEmbd + i] = packet->rows[(size_t) r * kEmbd + i];
}

struct GraphSegment {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    GraphSegment() = default;
    GraphSegment(const GraphSegment&) = delete;
    GraphSegment& operator=(const GraphSegment&) = delete;
    GraphSegment(GraphSegment&& g) noexcept : graph(std::exchange(g.graph, nullptr)), exec(std::exchange(g.exec, nullptr)) {}
    ~GraphSegment() { clear(); }
    void clear() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        exec = nullptr; graph = nullptr;
    }
};
/// The KDA nodes one segment captured (conv q / k / v, recurrence) and the buffers they were last pointed at.
/// W247 C3 (W244 M1): the prefix segment and the bridge segment each hold their own, never aliased.
struct KdaGraphState {
    cudaGraphNode_t nodes[4] = {};
    float* state = nullptr;
    bool snapshot = false, snapshot2 = false;
    float *side0 = nullptr, *side1 = nullptr;             // the snapshot buffers the captured nodes write (three KDA
                                                          // buffers: the active one does not determine them, Codex T-1)
    void reset() noexcept {
        state = nullptr; snapshot = snapshot2 = false; side0 = side1 = nullptr;
    }
};
struct BoundGraph {
    GraphSegment seg;
    float *r = nullptr, *rn = nullptr;
    BoundGraph() = default;
    BoundGraph(const BoundGraph&) = delete;
    BoundGraph& operator=(const BoundGraph&) = delete;
    BoundGraph(BoundGraph&& o) noexcept
        : seg(std::move(o.seg)), r(std::exchange(o.r, nullptr)), rn(std::exchange(o.rn, nullptr)) {}
    void clear() {
        seg.clear();
        r = rn = nullptr;
    }
};
struct DecodeGraphs {
    std::array<BoundGraph, kda_graph::kKeyCount> prefix_slots; // key 0..5 (non-KDA / legacy uses only [0])
    GraphSegment experts, finish;
    std::array<BoundGraph, kda_graph::kKeyCount> bridge_slots; // key 0..5 (non-KDA / legacy uses only [0])
    KdaGraphState prefix_kda, bridge_kda;                 // legacy fallback (kda_graph_keyed == false)
    float *finish_r = nullptr, *finish_rn = nullptr;
    int hit_first = 0;                                    // GLM53FLASH-125: the mode the experts segment was captured in
    /// every segment of this (layer, T); the next use captures afresh (the node handles are rewritten by then)
    void clear_all() {
        for (BoundGraph& b : prefix_slots) b.clear();
        experts.clear(); finish.clear(); finish_r = finish_rn = nullptr;
        for (BoundGraph& b : bridge_slots) b.clear();
        prefix_kda.reset(); bridge_kda.reset();
    }
};

// CopyPool (the staging copy pool): include/strata/glm/copy_pool.hpp (GLMNEXT-26 W239 build 5 Part 2)

/// Drives the V100 tier from its own host thread: begin + finish for one layer while the main thread keeps feeding the
/// 5090 (in the main thread the V100's API calls held back the 5090's work by ~40-50 us per layer).  Spins while busy,
/// sleeps after 5 ms without work.
class V100Worker {
public:
    V100Worker(V100Tier* tier, bool mapped_flag, bool rows) : tier_(tier), flag_(mapped_flag), rows_(rows), th_([this] { run(); }) {}
    ~V100Worker() {
        stop_.store(true);
        { std::lock_guard<std::mutex> g(m_); }
        cv_.notify_one();
        th_.join();
    }
    /// The entries are copied; x or xq (q8_1 rows; pinned) must stay valid until wait() returns.
    void post(int layer, const float* x, const void* xq, int tokens, const V100Entry* e, int n, uint64_t epoch = 0) {
        epoch_=epoch;
        layer_ = layer; x_ = x; xq_ = xq; tokens_ = tokens; n_ = n;
        std::copy(e, e + n, e_);
        // seq_cst on both flags (Dekker): either the worker sees state 1 before it sleeps, or this sees it sleeping
        state_.store(1);
        if (sleeping_.load()) { std::lock_guard<std::mutex> g(m_); cv_.notify_one(); }
    }
    /// Until the posted layer is done; then results() of the tier are valid.  Returns "" or the error.
    std::string wait() noexcept {

        while (state_.load(std::memory_order_acquire) != 2) _mm_pause();

        std::string result;

        result.swap(error_);

        state_.store(0, std::memory_order_relaxed);

        return result;

    }

    bool completed(uint64_t epoch,int layer,int tokens) const {return completed_.epoch==epoch && completed_.layer==layer && completed_.tokens==tokens;}
private:
    uint64_t epoch_=0;
    chain::Expected completed_{};
    void run() {
        for (;;) {
            auto idle = std::chrono::steady_clock::now();
            while (state_.load(std::memory_order_acquire) != 1) {
                if (stop_.load()) return;
                _mm_pause();
                if (std::chrono::steady_clock::now() - idle > std::chrono::milliseconds(5)) {
                    std::unique_lock<std::mutex> g(m_);
                    sleeping_.store(true);
                    cv_.wait_for(g, std::chrono::milliseconds(50), [this] { return stop_.load() || state_.load() == 1; });
                    sleeping_.store(false);
                    idle = std::chrono::steady_clock::now();
                }
            }
            error_.clear();
            try {
                const auto wait = flag_ ? V100Wait::mapped_flag : V100Wait::event;
                const auto mode = rows_ ? V100Return::expert_rows : V100Return::weighted_sum;
                if (xq_) tier_->begin_q8(layer_, xq_, tokens_, e_, n_, wait, mode);
                else tier_->begin(layer_, x_, tokens_, e_, n_, wait, mode);
                tier_->finish();
                completed_={epoch_,layer_,tokens_};
            } catch (const std::exception& ex) {
                try {
                    error_ = std::string("glm engine: V100: ") + ex.what();
                } catch (...) {
                    error_.swap(report_fallback_);
                }
            } catch (...) {
                error_.swap(report_fallback_);
            }
            state_.store(2, std::memory_order_release);
        }
    }
    V100Tier* tier_;
    bool flag_;
    bool rows_;                                           // V100Return::expert_rows (diagnostic: the slot-order sum)
    std::atomic<int> state_{0};                           // 0 idle, 1 posted, 2 done
    std::atomic<bool> sleeping_{false};
    std::atomic<bool> stop_{false};
    std::mutex m_;
    std::condition_variable cv_;
    int layer_ = 0, n_ = 0, tokens_ = 1;
    const float* x_ = nullptr;
    const void* xq_ = nullptr;
    V100Entry e_[4 * kExpertsUsed];
    std::string error_;
    // Construct before th_: failure reporting can transfer this reason without allocating.
    std::string report_fallback_{"glm engine: V100 worker failure (exception detail unavailable)"};
    std::thread th_;
};

/// D0 (diagnostic, STRATA_GLM_STAGE_TRACE=<file>; off by default): host steady_clock times of a prompt's router-ids
/// wait, `wait stager` and the stager's buffer waits / copy issues, without a profiler.  Two fixed buffers, one writer
/// each (0 the main thread, 1 the stager): no lock and no CUDA call while recording.  Written to the file at reset()
/// and at teardown - outside the timed passes - after the stager is idle (stager_drain / join order the writes).
/// Full: the block's later events are dropped and counted in its header (analyze_stage_trace.py leaves it out).
struct StageTrace {
    enum Kind : int32_t {
        pass_b, pass_e, cfg, post, ids_rec, ids_wait_b, ids_wait_e, sw_b, sw_e,      // main thread
        job_b, buf_b, buf_e, cpy_b, iss_b, iss_e, job_e,                             // stager
    };
    struct Ev { int64_t ns; int32_t kind, layer, a, b; };
    std::vector<Ev> ev[2];
    size_t n[2] = {0, 0};
    uint64_t dropped[2] = {0, 0};
    std::FILE* f = nullptr;
    int block = 0;
    explicit StageTrace(const char* path) : f(std::fopen(path, "w")) {
        ev[0].resize(size_t(1) << 16);                    // main: <= 6 a MoE layer + 9 a pass (~250 a chunk)
        ev[1].resize(size_t(1) << 20);                    // stager: <= 5 a staged copy + 2 a job (~16,800 a chunk)
    }
    ~StageTrace() {
        dump();
        if (f) std::fclose(f);
    }
    StageTrace(const StageTrace&) = delete;
    StageTrace& operator=(const StageTrace&) = delete;
    static int64_t now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
    void put(int who, Kind k, int layer, int a = 0, int b = 0) {
        if (n[who] < ev[who].size()) ev[who][n[who]++] = Ev{now_ns(), (int32_t) k, (int32_t) layer, (int32_t) a, (int32_t) b};
        else ++dropped[who];
    }
    /// One block per call (the passes since the last one); the caller makes sure the stager is idle.
    void dump() {
        if (!f || (n[0] == 0 && n[1] == 0)) return;
        static const char* const names[] = {"pass_b", "pass_e", "cfg",   "post",  "ids_rec", "ids_wait_b",
                                            "ids_wait_e", "sw_b", "sw_e", "job_b", "buf_b",   "buf_e",
                                            "cpy_b",  "iss_b",  "iss_e", "job_e"};
        std::fprintf(f, "# block %d main %zu stager %zu dropped %llu %llu\n", block, n[0], n[1],
                     (unsigned long long) dropped[0], (unsigned long long) dropped[1]);
        for (int who = 0; who < 2; ++who)
            for (size_t i = 0; i < n[who]; ++i) {
                const Ev& e = ev[who][i];
                std::fprintf(f, "%c %s %d %d %d %lld\n", who ? 'S' : 'M', names[e.kind], e.layer, e.a, e.b, (long long) e.ns);
            }
        std::fflush(f);
        n[0] = n[1] = 0;
        dropped[0] = dropped[1] = 0;
        ++block;
    }
};

/// D1 / D2 (diagnostic polls, off by default): check(now) until it returns != 0 - _mm_pause between checks, and from
/// kPollYieldUs into the wait a yield (SwitchToThread) so the core goes to a ready copy thread.  1 done, -1 the caller
/// falls back to the original blocking wait (an error), 0 timed out after kPollLimitMs (the caller falls back too).
constexpr int kPollYieldUs = 100, kPollLimitMs = 1000;
template <class Check> int poll_until(Check check) {
    using Clock = std::chrono::steady_clock;
    const Clock::time_point t0 = Clock::now(), yield_at = t0 + std::chrono::microseconds(kPollYieldUs),
                            until = t0 + std::chrono::milliseconds(kPollLimitMs);
    for (;;) {
        const Clock::time_point now = Clock::now();
        const int r = check(now);
        if (r != 0) return r;
        if (now >= until) return 0;
        if (now >= yield_at) std::this_thread::yield();
        else for (int i = 0; i < 16; ++i) _mm_pause();
    }
}
/// A cudaEventQuery / cudaStreamQuery result as a poll step: 1 done, 0 not yet, -1 an error.  cudaErrorNotReady may
/// also be left as this thread's last error: it is cleared (callers poll only when cudaPeekAtLastError() was
/// cudaSuccess, so nothing else is cleared with it; a real error is returned by the query itself).
inline int query_state(cudaError_t q) {
    if (q == cudaSuccess) return 1;
    if (q == cudaErrorNotReady) { (void) cudaGetLastError(); return 0; }
    return -1;
}

/// GLMNEXT-26 gamma0 (opt-in): the engine's device current on this thread for a fast prefill step (cudaMemGetInfo, the lend,
/// the return), the previous device restored afterwards (W134 A4).  The DLL thread itself stays on the 5090.
struct FastDeviceScope {
    int prev = -1;
    bool ok = false;
    explicit FastDeviceScope(int dev) {
        if (cudaGetDevice(&prev) != cudaSuccess) { (void) cudaGetLastError(); prev = -1; return; }
        ok = prev == dev || cudaSetDevice(dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
    }
    ~FastDeviceScope() {
        int now = -1;
        if (prev < 0) return;
        if (cudaGetDevice(&now) != cudaSuccess) { (void) cudaGetLastError(); return; }
        if (now != prev && cudaSetDevice(prev) != cudaSuccess) (void) cudaGetLastError();
    }
    FastDeviceScope(const FastDeviceScope&) = delete;
    FastDeviceScope& operator=(const FastDeviceScope&) = delete;
};
/// The fast prefill files' process tag (per-request program / report names in the report directory).
inline unsigned long fast_process_id() {
#ifdef _WIN32
    return static_cast<unsigned long>(GetCurrentProcessId());
#else
    return 0ul;
#endif
}

}  // namespace

struct Engine::Impl {
    bool open_called = false; // Failed attempts may also leave partially initialized resources.
    std::optional<telemetry::Recorder> transfer_recorder;
    telemetry::Recorder* diag = nullptr; // OFF: all hook bodies remain behind this nullable pointer
    const Model* model = nullptr;
    EngineOptions opt;
    cudaStream_t s = nullptr;
    Eps eps;
    float eps_ln = 1e-6f;
    std::vector<Layer> L;
    DevW output, output_norm;
    std::vector<uint8_t> embd_host;       // token_embd, Q6_K on the host (Q4_K: the huihui Q2 file, GLM53FLASH-87)
    int embd_type = -1;
    int q8_bf16_tensors = 0;              // control matrices dequantized Q8_0 -> BF16 at load (GLM53FLASH-87)
    int64_t pos = 0;
    std::vector<std::ifstream> shard;     // open shard files
    std::vector<float> h_embd;            // the chunk's embeddings, [T][4][4096]
    float* h_embd_pin = nullptr;          // W234 C1-b (ON only): pinned [3][4][4096] for the T <= 3 passes

    // activations and scratch (device)
    float *R = nullptr, *Rn = nullptr, *U = nullptr, *xn = nullptr, *post = nullptr, *comb = nullptr, *out = nullptr;
    // B-1 stage 1: the layer-major group prompt's residual ring, layer_group faces of Tm rows (open(), freed with allocs).
    // Face c holds the chunk currently at group position c; P.Rn stays the group loop's one scratch face.
    float *ring = nullptr;
    int layer_group = 0;                                 // faces actually allocated (0: the group path is off)
    // W8-VRAM (opt.prompt_ring_lend, default OFF): no ring at open; ring_borrow() lends it per group prompt from the
    // tail of the byte cache's base segment (segment 0), ring_return() gives that range back to the cache, empty.
    bool ring_lend = false;
    uint64_t ring_lend_bytes = 0, ring_saved_usable = 0, ring_full_usable = 0;
    uint64_t ring_lends = 0, ring_lend_refusals = 0;
    bool ring_borrow() {
        if (!ring_lend || ring || !bytes_on || ea.segment_count() < 1 || seg_base.empty()) return false;
        stager_drain();
        if (pf_last) { if (cudaStreamWaitEvent(s, pf_last, 0) != cudaSuccess) return false; pf_last = nullptr; }
        for (cudaStream_t st : {s, xs, ss, cs, ps})
            if (st && cudaStreamSynchronize(st) != cudaSuccess) return false;   // no reader of the tail in flight
        const uint64_t usable = ea.segment_usable(0);    // the whole segment as at open (a cache_slots knob shrink: refuse)
        if (usable != ring_full_usable || usable < ring_lend_bytes + 2 * (uint64_t) kExperts * pool_blob) {
            ++ring_lend_refusals; return false;
        }
        const uint64_t keep = (usable - ring_lend_bytes) & ~(uint64_t) 255;
        const auto r = ea.set_segment_usable(0, keep);
        if (!r) { ++ring_lend_refusals; return false; }
        pf_clear();                                       // the streams are drained; evicted indices lose their flags
        byte_admit(r);
        ring_saved_usable = usable;
        ring = reinterpret_cast<float*>(seg_base[0] + keep);
        ++ring_lends;
        return true;
    }
    uint64_t ring_lend_reported = 0;
    void ring_lend_report() noexcept {
        if (!ring_lend || ring_lends + ring_lend_refusals == ring_lend_reported) return;
        ring_lend_reported = ring_lends + ring_lend_refusals;
        std::fprintf(stderr, "glm engine: W8-VRAM ring lend: %llu lends, %llu refusals\n",
                     (unsigned long long) ring_lends, (unsigned long long) ring_lend_refusals);
    }
    void ring_return() noexcept {
        if (!ring_lend || !ring) return;
        bool idle = true;
        for (cudaStream_t st : {s, xs, ss})
            if (st && cudaStreamSynchronize(st) != cudaSuccess) idle = false;
        ring = nullptr;
        if (!idle) return;                                // a failed drain: the tail stays out of the cache
        try { byte_admit(ea.set_segment_usable(0, ring_saved_usable)); } catch (...) {}
    }
    // ---- W14-VRAM256 (opt.elastic_cache, default OFF): the elastic expert cache.  Memory already allocated for other
    // uses is added to the byte cache as extra allocator segments, lent while it is idle and taken back before use:
    //   S (scratch): rows >= kElRows of the max_batch activation buffers (only prompt passes of T > kElRows rows touch
    //     them; decode / verify passes are <= 3 rows) - lent at a decode pass, taken back before a prompt pass;
    //   C (context): blocks of kElBlock positions of the MLA latent caches (trunk + NextN) beyond the conversation -
    //     lent at a decode pass when the block starts >= pos + max_batch + kElMargin, taken back before any pass,
    //     prompt or import writes a position within kElMargin of it.
    // Every change first drains the streams (stager, pf_last, s / xs / ss / cs / ps / es), as ring_borrow does, so no
    // copy into or reader of a range is in flight; a take-back evicts the entries there (byte_admit fixes slot_of and
    // the prefetch flags).  The allocations, their addresses (graphs) and every kernel are unchanged.
    static constexpr int kElRows = 8;                    // decode / verify passes are <= kDecT (4); 8 rows kept
    static constexpr int64_t kElBlock = 65536, kElFineStep = 4096, kElMargin = 64;
    struct ElSeg { uint32_t seg = 0; uint64_t bytes = 0; uint64_t floor = 0; int64_t begin = -1; bool lent = false; };   // begin -1: S
    bool elastic = false, el_fine = false;               // Build 7a B7-1 (STRATA_GLM_ELASTIC_FINE=1, default OFF)
    uint64_t el_min_blob = 0;
    std::vector<ElSeg> el_scr, el_ctx;
    bool el_scr_lent = false;
    uint64_t el_lends = 0, el_takes = 0, el_reported = ~0ull, el_peak_lent = 0;
    uint64_t el_lent_bytes() const {
        uint64_t b = 0;
        for (const ElSeg& g : el_scr) if (g.lent) b += g.bytes;
        for (const ElSeg& g : el_ctx) {
            if (el_fine) b += g.bytes - g.floor;
            else if (g.lent) b += g.bytes;
        }
        return b;
    }
    static int64_t el_round_up(int64_t x) {
        if (x <= 0) return 0;
        return ((x + kElFineStep - 1) / kElFineStep) * kElFineStep;
    }
    uint64_t el_fine_floor(const ElSeg& g, int64_t pos_need) const {   // KV quant: rows of lat_row bytes
        return kvq::el_fine_floor(g.begin, g.bytes, pos_need, (uint64_t) lat_row, el_min_blob);
    }
    bool el_add(std::vector<ElSeg>& list, uint8_t* base, uint64_t bytes, int64_t begin, uint64_t min_bytes, bool fine = false) {
        bytes &= ~(uint64_t) 255;
        if (bytes < min_bytes || (reinterpret_cast<uintptr_t>(base) & 255)) return false;
        ElSeg g;
        g.seg = ea.add_segment(bytes);
        g.bytes = ea.segment_bytes(g.seg);
        g.begin = begin;
        if (fine) g.floor = g.bytes;
        seg_base.push_back(base);
        list.push_back(g);
        if (fine) (void) ea.set_segment_floor(g.seg, g.bytes);   // starts taken back (empty: cannot be busy)
        else (void) ea.set_segment_usable(g.seg, 0);             // starts taken back (empty: cannot be busy)
        return true;
    }
    /// After everything is allocated (open's end): the S and C segments, all taken back.
    bool el_setup(std::string& err) {
        bool want_fine = false;
        if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_ELASTIC_FINE"); v && *v)
            want_fine = mtp_async::parse_01(v) == 1;     // bad values were refused before CUDA in open()
        if (!opt.elastic_cache) {
            if (want_fine)
                std::fprintf(stderr, "glm engine: STRATA_GLM_ELASTIC_FINE=1 needs --elastic-cache 1: left OFF\n");
            return true;
        }
        if (!bytes_on || !opt.lru_cache || seg_base.size() != ea.segment_count()) {
            std::fprintf(stderr, "glm engine: elastic_cache=1 needs the byte cache with an arena and the LRU cache; off\n");
            return true;
        }
        uint64_t min_blob = ~0ull;
        for (size_t il = 0; il < L.size(); ++il)
            if (L[il].moe) min_blob = std::min<uint64_t>(min_blob, opt.arena->layer((int) il).blob);
        if (mtp_cached) min_blob = std::min<uint64_t>(min_blob, mtpE.blob);
        el_fine = want_fine;
        el_min_blob = ExpertAllocator::aligned_bytes(min_blob).value_or(min_blob);
        const uint64_t T = (uint64_t) Tm;
        struct B { float* p; uint64_t row; };
        std::vector<B> bufs = {{R, (uint64_t) kHc * kEmbd}, {Rn, (uint64_t) kHc * kEmbd}, {U, kEmbd}, {xn, kEmbd},
                               {out, kEmbd}, {shared_, kEmbd}, {Y, kEmbd}, {hm, kEmbd}, {hid, kEmbd},
                               {q, (uint64_t) kMlaHeads * kMlaHead}, {qround, (uint64_t) kMlaHeads * kMlaHead},
                               {kqv, (uint64_t) kMlaHeads * kMlaHead}, {qabs, (uint64_t) kMlaHeads * kLatent},
                               {olat, (uint64_t) kMlaHeads * kLatent}, {iq, (uint64_t) kIdxHeads * kIdxDim},
                               {scores, (uint64_t) opt.context / kPool}, {fg, kFfDense}, {fu, kFfDense}, {fh, kFfDense}};
        for (float* p : {pq, pk, pv, cq, ck, cv, z, g1, o, g2, ky}) bufs.push_back({p, (uint64_t) kKdaInner});
        if (has_mtp) {
            for (float* p : {m_a, m_b, m_cur, m_fin, m_y, m_hsh}) bufs.push_back({p, (uint64_t) kEmbd});
            bufs.push_back({m_cat, 2ull * kEmbd});
        }
        if (Tm > kElRows)
            for (const B& b : bufs) {
                if (!b.p) continue;
                const uint64_t off = ((uint64_t) kElRows * b.row * sizeof(float) + 255) & ~(uint64_t) 255;
                const uint64_t total = T * b.row * sizeof(float);
                if (total > off) el_add(el_scr, reinterpret_cast<uint8_t*>(b.p) + off, total - off, -1, min_blob);
            }
        std::vector<uint16_t*> lat;
        for (const Layer& l : L) if (!l.kda && l.cache.latent) lat.push_back(l.cache.latent);
        if (has_mtp && mtp.cache.latent) lat.push_back(mtp.cache.latent);
        if (el_fine) {
            if (opt.context > kElFineStep) {
                const uint64_t seg_bytes = kvq::el_fine_segment_bytes(opt.context, kElFineStep, (uint64_t) lat_row);
                for (uint16_t* p : lat)
                    el_add(el_ctx, reinterpret_cast<uint8_t*>(p) + (size_t) kElFineStep * (size_t) lat_row, seg_bytes,
                           kElFineStep, el_min_blob, true);
            }
        } else {
            for (uint16_t* p : lat)
                for (int64_t b0 = kElBlock; b0 < opt.context; b0 += kElBlock) {
                    const int64_t b1 = std::min<int64_t>(opt.context, b0 + kElBlock);
                    el_add(el_ctx, reinterpret_cast<uint8_t*>(p) + (size_t) b0 * (size_t) lat_row,
                           (uint64_t) (b1 - b0) * (uint64_t) lat_row, b0, min_blob);
                }
        }
        if (seg_base.size() != ea.segment_count()) { err = "glm engine: elastic cache segment bookkeeping"; return false; }
        elastic = !el_scr.empty() || !el_ctx.empty();
        uint64_t s_b = 0, c_b = 0;
        for (const ElSeg& g : el_scr) s_b += g.bytes;
        for (const ElSeg& g : el_ctx) c_b += g.bytes;
        if (el_fine)
            std::fprintf(stderr, "glm engine: Build7 elastic_fine=1: scratch %zu segments %.2f GiB (rows >= %d), context %zu "
                         "segments %.2f GiB (latent floor step %lld positions, base %lld); lent at decode, taken back before use\n",
                         el_scr.size(), s_b / 1073741824.0, kElRows, el_ctx.size(), c_b / 1073741824.0,
                         (long long) kElFineStep, (long long) kElFineStep);
        else
            std::fprintf(stderr, "glm engine: W14 elastic cache: scratch %zu segments %.2f GiB (rows >= %d), context %zu "
                         "segments %.2f GiB (latent blocks of %lld positions); lent at decode, taken back before use\n",
                         el_scr.size(), s_b / 1073741824.0, kElRows, el_ctx.size(), c_b / 1073741824.0, (long long) kElBlock);
        return true;
    }
    bool el_drain() {
        stager_drain();
        if (pf_last) { if (cudaStreamWaitEvent(s, pf_last, 0) != cudaSuccess) return false; pf_last = nullptr; }
        tpf_last = nullptr;
        for (cudaStream_t st : {s, xs, ss, cs, ps, es})
            if (st && cudaStreamSynchronize(st) != cudaSuccess) return false;
        tpf_clear_inflight();
        return true;
    }
    bool el_lendable(const ElSeg& g, int64_t end) const {
        return g.begin >= std::max<int64_t>(end, std::max<int64_t>(pos, mpos) + Tm) + kElMargin;
    }
    /// Before a pass / prompt / import.  end: one past the last position it writes; mode 0 prompt (S taken back),
    /// 1 decode (S and free C blocks lent), 2 context only (an import).  false: err set (the caller fails the pass).
    int el_prompt = 0;                                   // > 0: inside a prompt (no lending, even for small passes)
    struct ElPrompt {
        Impl& p; bool on;
        ElPrompt(Impl& owner, bool o) : p(owner), on(o) { if (on) ++p.el_prompt; }
        ~ElPrompt() { if (on) --p.el_prompt; }
    };
    bool el_update(int64_t end, int mode, std::string& err) {
        if (!elastic) return true;
        if (mode == 1 && el_prompt > 0) mode = 2;        // a small pass inside a prompt (NextN catch-up): no lending
        // W21 review F1: decided per segment (a lend that failed half-way leaves some S segments lent: the next prompt
        // must still take every one of them back); el_scr_lent is only the summary for el_report
        bool change = false;
        for (const ElSeg& g : el_scr) change = change || (mode == 0 && g.lent) || (mode == 1 && !g.lent);
        int64_t fine_take_pos = 0, fine_lend_pos = 0;
        if (el_fine) {
            // Take-back mirrors coarse mode (end + kElMargin) so mid-prompt NextN catch-up (mpos + T <= end)
            // never shrinks capacity inside prefill_layer_major_group; lending keeps the +Tm headroom.
            fine_take_pos = el_round_up(end + kElMargin);
            fine_lend_pos = el_round_up(std::max<int64_t>(end, std::max<int64_t>(pos, mpos) + Tm) + kElMargin);
            for (const ElSeg& g : el_ctx) {
                const uint64_t want_take = el_fine_floor(g, fine_take_pos);
                const uint64_t want_lend = el_fine_floor(g, fine_lend_pos);
                change = change || want_take > g.floor || (mode == 1 && want_lend < g.floor);
            }
        } else {
            for (const ElSeg& g : el_ctx)
                change = change || (g.lent && g.begin < end + kElMargin) || (mode == 1 && !g.lent && el_lendable(g, end));
        }
        if (!change) return true;
        if (!el_drain()) { err = "glm engine: elastic cache: stream drain failed"; return false; }
        pf_clear();                                      // drained: evicted indices must not keep prefetch flags
        auto set = [&](ElSeg& g, bool lend) -> bool {
            const auto r = ea.set_segment_usable(g.seg, lend ? g.bytes : 0);
            if (!r) { err = std::string("glm engine: elastic cache: ") + ExpertAllocator::status_name(r.status); return false; }
            byte_admit(r);
            g.lent = lend;
            if (lend) { ++el_lends; el_peak_lent = std::max(el_peak_lent, el_lent_bytes()); } else ++el_takes;
            return true;
        };
        auto set_floor = [&](ElSeg& g, uint64_t floor_bytes) -> bool {
            const bool take = floor_bytes > g.floor;
            const auto r = ea.set_segment_floor(g.seg, floor_bytes);
            if (!r) { err = std::string("glm engine: elastic cache: ") + ExpertAllocator::status_name(r.status); return false; }
            byte_admit(r);
            g.floor = floor_bytes;
            g.lent = g.floor < g.bytes;
            if (take) ++el_takes;
            else { ++el_lends; el_peak_lent = std::max(el_peak_lent, el_lent_bytes()); }
            return true;
        };
        if (el_fine) {
            for (ElSeg& g : el_ctx) {
                const uint64_t want = el_fine_floor(g, fine_take_pos);
                if (want > g.floor && !set_floor(g, want)) return false;
            }
        } else {
            for (ElSeg& g : el_ctx)
                if (g.lent && g.begin < end + kElMargin && !set(g, false)) return false;
        }
        auto scr_summary = [&] { el_scr_lent = false; for (const ElSeg& g : el_scr) el_scr_lent = el_scr_lent || g.lent; };
        if (mode == 0) {
            for (ElSeg& g : el_scr) if (g.lent && !set(g, false)) { scr_summary(); return false; }
            scr_summary();
        }
        if (mode == 1) {
            for (ElSeg& g : el_scr) if (!g.lent && !set(g, true)) { scr_summary(); return false; }
            scr_summary();
            if (el_fine) {
                for (ElSeg& g : el_ctx) {
                    const uint64_t want = el_fine_floor(g, fine_lend_pos);
                    if (want < g.floor && !set_floor(g, want)) return false;
                }
            } else {
                for (ElSeg& g : el_ctx)
                    if (!g.lent && el_lendable(g, end) && !set(g, true)) return false;
            }
        }
        el_peak_lent = std::max(el_peak_lent, el_lent_bytes());
        return true;
    }
    void el_report() noexcept {
        if (!elastic || el_lends + el_takes == el_reported) return;
        el_reported = el_lends + el_takes;
        size_t c = 0;
        for (const ElSeg& g : el_ctx) c += g.lent ? 1 : 0;
        const auto st = ea.stats();
        if (el_fine) {
            int64_t floor_pos = opt.context;
            for (const ElSeg& g : el_ctx) {
                const int64_t fp = kvq::el_floor_pos(g.begin, g.floor, (uint64_t) lat_row);
                floor_pos = std::min(floor_pos, fp);
            }
            std::fprintf(stderr, "glm engine: Build7 elastic_fine: lent now %.2f GiB (scratch %d, context segs %zu / %zu, "
                         "floor_pos %lld), peak %.2f GiB, %llu lends, %llu take-backs, cache capacity now %.2f GiB, %zu experts\n",
                         el_lent_bytes() / 1073741824.0, int(el_scr_lent), c, el_ctx.size(), (long long) floor_pos,
                         el_peak_lent / 1073741824.0, (unsigned long long) el_lends, (unsigned long long) el_takes,
                         st.capacity_bytes / 1073741824.0, st.live);
        } else {
            std::fprintf(stderr, "glm engine: W14 elastic cache: lent now %.2f GiB (scratch %d, context blocks %zu / %zu), peak "
                         "%.2f GiB, %llu lends, %llu take-backs, cache capacity now %.2f GiB, %zu experts\n",
                         el_lent_bytes() / 1073741824.0, int(el_scr_lent), c, el_ctx.size(), el_peak_lent / 1073741824.0,
                         (unsigned long long) el_lends, (unsigned long long) el_takes, st.capacity_bytes / 1073741824.0, st.live);
        }
    }
    // ---- GLMNEXT-26 gamma0 (opt.fast_prefill, opt-in, default OFF): the fast prefill DLL (prefix_native.dll) in this
    // process.  OFF (dll_path empty): fast_open returns before anything below is loaded, allocated, started or printed,
    // and nothing else here is reached.  ON: open's end runs fast_open_sequence (fast_lend_plan.hpp) - the DLL (sha256,
    // LoadLibraryW, symbols), the arena's host view, a pinned staging cell, the DLL thread, then guard and pi_open on it
    // between two cudaMemGetInfo.  Engine::fast_prefill lends segment 0's tail (fast_lend, the ring_borrow pattern), runs
    // the DLL on the DLL thread, takes the span back and re-warms it (fast_return).  No kernel is added: host code only.
    bool fast_on = false, fast_lent = false;
    int fast_dev = -1;
    FastPrefillApi fast_api;
    void* fast_handle = nullptr;                          // pi_open's pi::Context
    std::unique_ptr<FastPrefillWorker> fast_worker;       // pi_open's thread = every guard / run / pi_close
    std::vector<LeaseExpert> fast_view;                   // [46 * 288]: the arena's host view (rows 3..44 filled)
    uint8_t* fast_staging = nullptr;                      // pinned, portable: the DLL stages pageable experts in it
    uint64_t fast_staging_bytes = 0;
    volatile uint32_t fast_stop_cell = 0;                 // the lease STOP cell (borrow.h borrow_check_stop polls it)
    uint64_t fast_usable0 = 0, fast_keep = 0, fast_epoch = 0, fast_seq = 0;
    uint64_t fast_free_before = 0, fast_free_after_open = 0;
    double fast_open_ms = 0;
    FastPrefillStatus fast_status;                        // GLMNEXT-83 WP2: Engine::fast_prefill_status()
    // GLMNEXT-26 W239 build 5 Part 3 (STRATA_GLM_FAST_PREFILL_OPT=1 -> 15, or STRATA_GLM_FAST_PREFILL_OPT_MASK=0..15;
    // default 0 = OFF): bit 0 pooled image buffers, not zeroed (fast_img_pool, freed in fast_close); bit 1 no second
    // finiteness scan of a verified in-memory image; bit 2 import_prefix through the pinned staging ring; bit 3
    // fast_return's re-warm as async copies on xs.  import_skip_finite: set by fast_prefill for its one import_prefix.
    int fast_opt_mask = 0;
    PrefixBufferPool fast_img_pool;
    bool import_skip_finite = false;
    int import_kv_in_place_quant = -1;                    // armed ONLY by fast_prefill_run with sent kvq_mode (0/1/2); -1 = disarmed
    fastpf::KvInPlaceQuantPolicy fast_kv_in_place_quant_policy = fastpf::KvInPlaceQuantPolicy::Fp16Only;
    std::string fast_pack;                                // the DLL's pack argument
    // prefix DLL v3.3 (opt-in, default OFF; SEIDAN_FASTPF_V33 = the feature bits to request, unset = 0 = nothing): the
    // effective bits, why WEIGHTS is off, the bound weight table and its generation, the IQ ring's slot count.  With
    // a v3.2 DLL or the request 0 nothing below is used and every call takes the v3.2 entries as before.
    uint32_t fast_v33_request = 0, fast_v33_flags = 0;
    std::string fast_v33_weights_off;
    FastWeightTableHolder fast_weights;
    uint64_t fast_weight_generation = 0;
    bool fast_weights_bound = false;
    int fast_v33_slots = 0;
    // The staging trio (copier, the stage_buf cells, stage_next): the engine's unless a v3.3 call with IQ_RING holds it
    // (FastStageLease); quarantined for good after such a call came back without a drain proof.  Made by
    // fast_v33_setup only when IQ_RING stays on; nullptr (FastPF off, a v3.2 DLL, the default): the engine's, nothing
    // allocated.  fast_iq_need: the largest expert blob a slot must hold (set with it).
    std::unique_ptr<FastStageOwner> fast_stage_owner;
    uint64_t fast_iq_need = 0;
    // A DLL call came back (or ended) without a drain proof: from then on the engine refuses every call and ~Engine
    // keeps the whole engine state and the expert arena until the process ends (fast_teardown_keep).
    bool fast_quarantined = false;
    // The records one DLL call gets by pointer (fast_call_guard.hpp): here, not on the calling stack, so a call without
    // a drain proof leaves them alive with the rest of the state.  Empty (no allocation) until the first call.
    FastCallFrame fast_call;
    /// The staging trio is the engine's (the first check of every engine-side staging section).
    bool stage_ring_owned() noexcept { return fast_stage_ring_owned(fast_stage_owner.get()); }
    /// No drain proof (noexcept): the engine refuses further use and keeps everything at teardown.
    void fast_quarantine_mark() noexcept {
        fast_quarantined = true;
        needs_reset = true;
        try {
            if (broken.empty())
                broken = "fast prefill: the DLL returned without a drain proof; the lent span stays out of the expert "
                         "cache (restart the engine)";
        } catch (...) {}                                  // fast_quarantined alone keeps unusable() refusing
    }
    /// Safety interlock: kv_in_place is active when DLL supports v3/img_v2 + NextN loaded (12 MLA layers)
    /// + opt-in env SEIDAN_FASTPF_KV_IN_PLACE=1 + kv_in_place sink factory provided.
    /// fp16 (kvq_mode == 0) depends solely on has_kv_in_place() (caps never gates fp16);
    /// q8/q4 require matching DLL caps bit AND open-time SEIDAN_FASTPF_KV_IN_PLACE_QUANT permission.
    bool fast_kv_in_place_active() const noexcept {
        const FastPrefillOptions& fo = opt.fast_prefill;
        FastKvInPlaceGate g;                              // the rule itself: fast_kv_in_place_active_eval (host tested)
        g.fast_on = fast_on;
        g.api = fo.api;
        g.faces = fo.faces;
        g.workspaces = fo.workspaces;
        g.dll_kv_in_place = fast_api.has_kv_in_place();
        g.has_mtp = has_mtp;
        g.has_sink = static_cast<bool>(fo.make_sink_kv_in_place);
        g.kvq_mode = kvq_mode;
        if (!(g.fast_on && g.api == 2 && g.faces == 1 && g.workspaces == 1 && g.dll_kv_in_place && g.has_mtp && g.has_sink))
            return false;                                 // the environment is read only past the cheap conditions
        g.env_enabled = fastpf::env_kv_in_place_enabled();
        g.dll_supports_quant = fast_api.supports_kv_in_place_quant(kvq_mode);
        g.policy_allows_quant = fastpf::kv_in_place_quant_policy_allows(fast_kv_in_place_quant_policy, kvq_mode);
        return fast_kv_in_place_active_eval(g);
    }
    /// prefix DLL v3.3 (opt-in): the weight table from the tensors this engine already holds (trunk layers, NextN,
    /// output, output_norm, the host token embedding).  false + why: WEIGHTS stays off.
    bool fast_weight_sources(std::vector<FastWeightSource>& srcs, std::string& why) const {
        srcs.clear();
        auto add = [&](const std::string& name, const DevW& w) -> bool {
            if (!w.p || !w.bytes) { why = "weights_missing"; return false; }
            FastWeightSource s;
            s.name = name;
            s.ggml_type = w.bf16_from_q8 ? kFastGgmlQ8_0 : uint32_t(w.type);
            s.storage = w.bf16_from_q8 ? kFastWeightStorageBf16FromQ8 : kFastWeightStorageDevice;
            s.ne[0] = uint64_t(w.ne0); s.ne[1] = uint64_t(w.ne1); s.ne[2] = uint64_t(w.ne2); s.ne[3] = uint64_t(w.ne3);
            s.bytes = w.bytes;
            s.alloc_bytes = w.bytes;
            s.data = w.p;
            s.bf16_from_q8_verified = w.bf16_from_q8_verified;
            srcs.push_back(std::move(s));
            return true;
        };
        for (size_t il = 0; il < L.size(); ++il)
            for (const auto& ent : L[il].t) if (!add("blk." + std::to_string(il) + "." + ent.first, ent.second)) return false;
        if (!has_mtp || mtp_layer < 0) { why = "mtp_off"; return false; }
        for (const auto& ent : mtp.t) if (!add("blk." + std::to_string(mtp_layer) + "." + ent.first, ent.second)) return false;
        if (!add("output.weight", output) || !add("output_norm.weight", output_norm)) return false;
        FastWeightSource e;
        e.name = "token_embd.weight";
        e.ggml_type = uint32_t(embd_type);
        e.storage = kFastWeightStorageHostEmbed;
        e.ne[0] = uint64_t(kEmbd);
        e.ne[1] = uint64_t(kVocab);
        e.bytes = uint64_t(embd_host.size());
        e.alloc_bytes = uint64_t(embd_host.size());
        e.data = embd_host.data();
        srcs.push_back(std::move(e));
        return true;
    }
    /// The raw SHA-256 of a pack's three metadata files (the DLL checks the pack it is bound to against them).  The
    /// read buffer exists before a file is opened and the file closes on every exit (an exception included).
    static bool fast_pack_digests(const std::filesystem::path& dir, FastPackDigests& digests,
                                  std::string& why) {
        const char* files[3] = {"glm_model.json", "glm_tensors.tsv", "glm_experts.tsv"};
        std::vector<uint8_t> buf(size_t(1) << 16);
        struct Close { void operator()(std::FILE* f) const noexcept { if (f) std::fclose(f); } };
        for (int k = 0; k < 3; ++k) {
            const std::string path = (dir / files[k]).string();
            const std::unique_ptr<std::FILE, Close> f(prefix_detail::open_file(path, "rb"));
            if (!f) { why = "pack_metadata"; return false; }
            PrefixSha256 h;
            for (;;) {
                const size_t n = std::fread(buf.data(), 1, buf.size(), f.get());
                if (n) h.update(buf.data(), n);
                if (n < buf.size()) break;
            }
            const bool bad = std::ferror(f.get()) != 0;
            const std::string hex = h.hex();
            if (bad || hex.size() != 64) { why = "pack_metadata"; return false; }
            for (int i = 0; i < 32; ++i) digests[size_t(k)][size_t(i)] = uint8_t(std::stoi(hex.substr(size_t(2 * i), 2), nullptr, 16));
        }
        return true;
    }
    /// WEIGHTS: the lent tensors' provenance (fast_weight_provenance_check), three sides that must agree - the model as
    /// loaded (Model::metadata_sha256 of the bytes its load parsed, and its rows), the planner that writes every
    /// program's T rows (EngineOptions::fast_prefill.planner: the digests and rows of its open; a planner that shows
    /// none keeps WEIGHTS off) and the pack the DLL is bound to as it is now (fast_pack: its metadata hashed now, its
    /// manifest read again).  Shard paths are compared normalized.  digests: the agreed ones (what the table carries).
    /// false + why: planner_unproven, pack_metadata, planner_mismatch, pack_mismatch, tensor_mismatch, shard_mismatch,
    /// offset_mismatch (bind is then never called).
    bool fast_weight_origins(const std::vector<FastWeightSource>& srcs, FastPackDigests& digests, std::string& why) const {
        const FastPrefillPlanner* const planner = opt.fast_prefill.planner.get();
        const std::filesystem::path pack_dir(fast_pack);
        FastPackDigests pack_d{}, loaded_d{}, planner_d{};
        if (!fast_pack_digests(pack_dir, pack_d, why)) return false;
        const bool have_loaded = fast_pack_digests_from_hex(model->metadata_sha256[0], model->metadata_sha256[1],
                                                            model->metadata_sha256[2], loaded_d);
        const bool have_planner = planner && planner->table_digests(planner_d);
        const FastPackDigests* const loaded_p = have_loaded ? &loaded_d : nullptr;
        const FastPackDigests* const planner_p = have_planner ? &planner_d : nullptr;
        auto none = [](const std::string&) { return FastTensorOrigin{}; };
        const std::vector<FastWeightSource> no_rows;
        if (!fast_weight_provenance_check(no_rows, loaded_p, none, planner_p, none, pack_d, none, why)) return false;
        Model pack;                                       // the bound pack's manifest as it is now (the DLL reads it)
        std::string perr;
        if (!pack.open(pack_dir, perr)) { why = "pack_mismatch"; return false; }
        if (pack.metadata_sha256 != model->metadata_sha256) { why = "pack_mismatch"; return false; }
        auto canon = [](const std::filesystem::path& p) {
            std::error_code e;
            const std::filesystem::path c = std::filesystem::weakly_canonical(p, e);
            const auto u = (e ? p.lexically_normal() : c).generic_u8string();   // std::u8string in C++20
            return std::string(u.begin(), u.end());
        };
        auto shard_paths = [&](const Model& m) {
            std::vector<std::string> out;
            for (const ShardInfo& s : m.shards) out.push_back(canon(s.path));
            return out;
        };
        const std::vector<std::string> loaded_paths = shard_paths(*model), pack_paths = shard_paths(pack);
        auto origin = [](const Model& m, const std::vector<std::string>& paths, const std::string& name) {
            FastTensorOrigin o;
            const TensorRef* t = m.tensor(name);
            if (!t || t->shard < 0 || size_t(t->shard) >= m.shards.size()) return o;
            o.found = true;
            o.ggml_type = uint32_t(t->type);
            for (int d = 0; d < 4; ++d) o.ne[d] = uint64_t(t->ne[d]);
            o.shard = t->shard;
            o.shard_name = m.shards[size_t(t->shard)].name;
            o.shard_path = paths[size_t(t->shard)];
            o.offset = t->offset;
            o.bytes = t->bytes;
            return o;
        };
        auto planner_row = [&](const std::string& name) {
            FastTensorOrigin o = planner->table_row(name);
            if (o.found) o.shard_path = canon(std::filesystem::u8path(o.shard_path));
            return o;
        };
        if (!fast_weight_provenance_check(
                srcs, loaded_p, [&](const std::string& n) { return origin(*model, loaded_paths, n); }, planner_p,
                planner_row, pack_d, [&](const std::string& n) { return origin(pack, pack_paths, n); }, why))
            return false;
        digests = planner_d;
        return true;
    }
    /// After the open sequence (fast_on): reads SEIDAN_FASTPF_V33, keeps the requested bits the DLL can serve, binds
    /// the weights when WEIGHTS stays (on the DLL thread), and prints one line when the DLL has v3.3 or the request is
    /// not 0.  Never fails the open: a feature that cannot be used is dropped with its reason.
    void fast_v33_setup() {
        fast_v33_request = fast_v33_flags = 0;
        fast_v33_weights_off.clear();
        fast_v33_slots = 0;
        const char* raw = std::getenv("SEIDAN_FASTPF_V33");
        const int req = parse_fast_v33_request(raw);
        if (req < 0) {
            std::fprintf(stderr, "WARN fast_prefill: invalid SEIDAN_FASTPF_V33 (expected 0..7); no v3.3 feature requested\n");
        }
        fast_v33_request = req > 0 ? uint32_t(req) : 0u;
        if (!fast_api.has_v33() && fast_v33_request == 0) return;   // a v3.2 DLL and no request: nothing, not a line
        uint32_t flags = fast_v33_request & fast_api.v33_usable();
        const FastPrefillOptions& fo = opt.fast_prefill;
        if (fo.api != 2 || fo.faces != 1 || fo.workspaces != 1) flags = 0;   // the v3.3 entry is the api 2 single face
        fast_v33_weights_off = fast_weights_unavailable_reason(fast_api.has_v33(), fast_api.v33_features,
                                                               fast_api.bind_weights_v33 != nullptr, has_mtp,
                                                               fast_v33_request);
        if (!(flags & kFastFeatWeights) && fast_v33_weights_off.empty()) fast_v33_weights_off = "not_usable";
        if (flags & kFastFeatWeights) {
            std::string why;
            try {
                std::vector<FastWeightSource> src;
                // the provenance first (the model as loaded, the planner's table, the bound pack now), the table over
                // the agreed digests, and only then the DLL's bind
                const bool ok = fast_weights_bind_proven(
                    [&](FastPackDigests& dig, std::string& w) {
                        return fast_weight_sources(src, w) && fast_weight_origins(src, dig, w);
                    },
                    [&](const FastPackDigests& dig, std::string& w) {
                        return fast_weight_table_build(src, uint32_t(fast_dev), ++fast_weight_generation, dig, fast_weights, w);
                    },
                    [&](std::string& w) {
                        int rc = -1;
                        std::string dll_err;
                        const FastBindWeightsV33Fn bind = fast_api.bind_weights_v33;
                        const FastPiErrorFn pi_error = fast_api.pi_error;
                        void* const h = fast_handle;
                        const char* const pack = fast_pack.c_str();
                        const FastWeightTable33* const t = &fast_weights.table;
                        const int d = fast_dev;
                        fast_worker->call([&] {
                            if (cudaSetDevice(d) != cudaSuccess) { (void) cudaGetLastError(); dll_err = "cudaSetDevice"; return; }
                            rc = bind(h, pack, t);
                            if (rc != 0) { const char* m = pi_error(); dll_err = m ? m : ""; }
                        });
                        if (rc == 0) return true;
                        w = "bind_failed";
                        std::fprintf(stderr, "WARN fast_prefill: p2_prefix_bind_weights_v33 rc %d: %s\n", rc, dll_err.c_str());
                        return false;
                    },
                    why);
                if (ok) {
                    fast_weights_bound = true;
                    fast_v33_weights_off.clear();
                } else {
                    flags &= ~kFastFeatWeights;
                    fast_v33_weights_off = why.empty() ? std::string("weights_refused") : why;
                    if (!fast_weights_bound) fast_weights.clear();
                }
            } catch (...) {
                flags &= ~kFastFeatWeights;
                fast_v33_weights_off = "weights_threw";
                if (!fast_weights_bound) fast_weights.clear();
            }
        }
        if (flags & kFastFeatIqRing) {
            const int nslots = parse_fast_v33_slots(std::getenv("SEIDAN_FASTPF_V33_SLOTS"));
            if (nslots < 0)
                std::fprintf(stderr, "WARN fast_prefill: invalid SEIDAN_FASTPF_V33_SLOTS (expected 1..4); IQ_RING off\n");
            uint64_t need = 0;
            for (size_t il = 0; il < L.size(); ++il)
                if (L[il].moe) need = std::max<uint64_t>(need, opt.arena->layer(int(il)).blob);
            if (!copier || !fast_staging || nslots < 0 || need == 0) {
                flags &= ~kFastFeatIqRing;
            } else {
                // the token exists only with IQ_RING on (everywhere else the trio is the engine's without a check)
                if (!fast_stage_owner) fast_stage_owner.reset(new (std::nothrow) FastStageOwner);
                if (!fast_stage_owner) {
                    flags &= ~kFastFeatIqRing;
                    std::fprintf(stderr, "WARN fast_prefill: no memory for the staging token; IQ_RING off\n");
                } else {
                    fast_v33_slots = nslots;
                    fast_iq_need = need;
                }
            }
        }
        fast_v33_flags = flags;
        char line[kFastOpenV33LineCap];
        std::fprintf(stderr, "%s\n", fast_open_v33_line(fast_api, fast_v33_request, fast_v33_flags,
                                                       fast_v33_weights_off.c_str(),
                                                       (flags & kFastFeatIqRing) ? fast_v33_slots : 0, line, sizeof line));
    }
    /// The engine side of every copier->copy (each staging section checked stage_ring_owned first; this is the last
    /// line): false (a violation, nothing copied) while a v3.3 call holds or a quarantine keeps the staging trio.
    bool stage_copy(void* dst, const void* src, size_t n) {
        if (!stage_ring_owned()) return false;
        copier->copy(dst, src, n);
        return true;
    }
    /// The guard on the DLL thread (pi::error is thread_local there): v1 lease_guard_v1(permit, "", "", now + deadline)
    /// (empty owner / token: the DLL does not check the GPU lock), v2 lease_guard_v2(owner, now + deadline).  Before
    /// pi_open (pi::Context's constructor runs guard(): bridge.cuh:20, 32) and again before every call (the deadline is
    /// per call; set_lease_guard overwrites, borrow.h:168-178).
    bool fast_guard(std::string& err) {
        const FastPrefillOptions& fo = opt.fast_prefill;
        const FastPrefillApi& api = fast_api;
        const int64_t deadline = fast_unix_now() + fo.deadline_s;
        int rc = -1;
        std::string dll_err;
        fast_worker->call([&] {
            rc = fo.api == 2 ? api.lease_guard_v2(fo.owner.c_str(), deadline)
                             : api.lease_guard_v1(fo.permit.c_str(), "", "", deadline);
            if (rc != 0) { const char* m = api.pi_error(); dll_err = m ? m : ""; }
        });
        if (rc != 0) { err = "fast prefill guard: rc " + std::to_string(rc) + ": " + dll_err; return false; }
        return true;
    }
    /// Engine::open's end (fast_open_sequence; dev = the engine's device).  OFF returns true at once, touching nothing.
    bool fast_open(int dev, std::string& err) {
        struct Ops {
            Impl& p;
            int dev;
            FastOpenFailure* f;                           // GLMNEXT-83 WP2: the failing op names its code here
            void code(const char* c, int os = 0) { if (f) { f->code = c; f->os_error = os; } }
            bool engine_fits(std::string& err) {
                const FastPrefillOptions& fo = p.opt.fast_prefill;
                // byte_cache / lru_cache: optional=0 refused them in Engine::open already (R6), optional=1 lands here
                if (!p.opt.arena || !p.opt.byte_cache || !p.opt.lru_cache || !p.bytes_on || p.ea.segment_count() < 1 ||
                    p.seg_base.empty() || !p.seg_base[0]) {
                    err = "fast prefill needs the byte cache with an arena (byte_cache=1, lru_cache=1)";
                    code("no_byte_cache");
                    return false;
                }
                if (p.opt.transfer_diagnostics) {
                    err = "fast prefill does not combine with transfer_diagnostics";
                    code("transfer_diag");
                    return false;
                }
                // Multi-arch DLL (bridge.cuh) supports any CC >= 8.0 GPU and honors SEIDAN_FAST_PREFILL_DEVICE
                // (fallback SPARSION_FAST_PREFILL_DEVICE), otherwise uses the thread's current device (dev).
                int n = 0;
                ECK(cudaGetDeviceCount(&n));
                if (dev < 0 || dev >= n) {
                    err = "fast prefill: invalid engine CUDA device " + std::to_string(dev);
                    code("gpu_unsupported");
                    return false;
                }
                cudaDeviceProp pr{};
                ECK(cudaGetDeviceProperties(&pr, dev));
                if (pr.major < 8) {
                    err = "fast prefill requires compute capability >= 8.0, but engine device " +
                          std::to_string(dev) + " (" + pr.name + ") is cc " +
                          std::to_string(pr.major) + "." + std::to_string(pr.minor);
                    code("gpu_unsupported");
                    return false;
                }
                const char* env_dev = std::getenv("SEIDAN_FAST_PREFILL_DEVICE");
                if (!env_dev || !*env_dev) env_dev = std::getenv("SPARSION_FAST_PREFILL_DEVICE");
                if (env_dev && *env_dev) {
                    char* end = nullptr;
                    const long req = std::strtol(env_dev, &end, 10);
                    if (end == env_dev || *end != '\0' || req < 0 || req >= n || int(req) != dev) {
                        err = std::string("fast prefill: SEIDAN_FAST_PREFILL_DEVICE=") + env_dev +
                              " does not match engine device " + std::to_string(dev) + " (" + pr.name + ")";
                        code("gpu_unsupported");
                        return false;
                    }
                }
                std::error_code ec;
                if (!std::filesystem::is_directory(std::filesystem::path(fo.report_dir), ec)) {
                    err = "fast prefill: report_dir is not a directory: " + fo.report_dir;
                    code("report_dir");
                    return false;
                }
                p.fast_pack = fo.pack_dir.empty() ? p.model->pack_directory.string() : fo.pack_dir;
                if (!std::filesystem::is_directory(std::filesystem::path(p.fast_pack), ec)) {
                    err = "fast prefill: the DLL's pack directory is not a directory: " + p.fast_pack;
                    code("pack_dir");
                    return false;
                }
                p.fast_usable0 = p.ea.segment_usable(0);
                p.fast_dev = dev;
                return true;
            }
            bool load(std::string& err) {
                const FastPrefillOptions& fo = p.opt.fast_prefill;
                FastDllOpenCode c = FastDllOpenCode::None;
                int os = 0;
                const bool ok = fast_dll_open(fast_dll_system_loader(), fo.dll_path, fo.dll_sha256, fo.api, p.fast_api, err,
                                              c, os);
                if (!ok) code(fast_dll_open_code_name(c), os);
                return ok;
            }
            bool view(std::string& err) {
                std::vector<int> moe;
                for (size_t il = 0; il < p.L.size(); ++il) if (p.L[il].moe) moe.push_back(int(il));
                if (!fast_view_build(*p.opt.arena, moe, p.fast_view, err)) return false;
                for (int il : moe) {                      // borrow.h iq_plan's checks against the model's role tensors
                    uint64_t rb[3];
                    int rt[3];
                    for (int r = 0; r < 3; ++r) {
                        const ExpertRole* role = p.model->expert_role(il, static_cast<Role>(r));
                        if (!role) { err = "fast prefill view: layer " + std::to_string(il) + " has no expert roles"; return false; }
                        rb[r] = role->slice_bytes * uint64_t(kFastRouted);
                        rt[r] = role->type;
                    }
                    if (!fast_view_check_layer(il, p.fast_view.data(), rb, rt, err)) return false;
                }
                return true;
            }
            bool staging(std::string& err) {
                uint64_t big = 0;
                for (size_t il = 0; il < p.L.size(); ++il)
                    if (p.L[il].moe) big = std::max<uint64_t>(big, p.opt.arena->layer(int(il)).blob);
                p.fast_staging_bytes = fast_align_up(big, kFastAlign);
                // portable: the process holds the 5090's and the V100's contexts (as the arena's registration does)
                ECK(cudaHostAlloc((void**) &p.fast_staging, p.fast_staging_bytes, cudaHostAllocPortable));
                return true;
            }
            bool start_thread(std::string& err) {
                try { p.fast_worker = std::make_unique<FastPrefillWorker>(); }
                catch (const std::exception& e) { err = std::string("fast prefill: cannot start the DLL thread: ") + e.what(); return false; }
                return true;
            }
            bool guard(std::string& err) { return p.fast_guard(err); }
            bool dll_open(std::string& err) {
                const FastPrefillApi& api = p.fast_api;
                const int d = dev;
                cudaError_t set = cudaSuccess, m0 = cudaSuccess, m1 = cudaSuccess;
                int dev_after_open = d;
                size_t f0 = 0, f1 = 0, total = 0;
                void* h = nullptr;
                std::string dll_err;
                double ms = 0;
                p.fast_worker->call([&] {
                    // the production runtime makes the primary GPU's context current on this thread; the DLL's static
                    // runtime sets the same device in pi::Context.  This thread stays on it.
                    set = cudaSetDevice(d);
                    if (set != cudaSuccess) { (void) cudaGetLastError(); return; }
                    m0 = cudaMemGetInfo(&f0, &total);
                    const auto t0 = std::chrono::steady_clock::now();
                    h = api.pi_open();                    // EAGER: the DLL's module (~168-195 MiB) and its 7.3-8.6 s here
                    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    if (!h) { const char* e = api.pi_error(); dll_err = e ? e : ""; }
                    if (h) {
                        int cur = d;
                        if (cudaGetDevice(&cur) == cudaSuccess) dev_after_open = cur;
                        if (dev_after_open != d) (void) cudaSetDevice(d);
                    }
                    m1 = cudaMemGetInfo(&f1, &total);
                    if (m0 != cudaSuccess || m1 != cudaSuccess) (void) cudaGetLastError();
                });
                if (set != cudaSuccess) {
                    err = std::string("fast prefill: cudaSetDevice on the DLL thread: ") + cudaGetErrorString(set);
                    code("dll_device");
                    return false;
                }
                if (!h) { err = "fast prefill: pi_open failed: " + dll_err; code("pi_open"); return false; }
                p.fast_handle = h;                        // before the meminfo/device tests: a skip's close() runs pi_close
                if (dev_after_open != d) {
                    err = "fast prefill: DLL switched CUDA device from " + std::to_string(d) + " to " + std::to_string(dev_after_open);
                    code("dll_device_mismatch");
                    return false;
                }
                if (m0 != cudaSuccess || m1 != cudaSuccess) {
                    err = "fast prefill: cudaMemGetInfo around pi_open failed";
                    code("meminfo");
                    return false;
                }
                p.fast_free_before = f0;
                p.fast_free_after_open = f1;
                p.fast_open_ms = ms;
                p.fast_on = true;
                return true;
            }
            void report() {
                const FastPrefillOptions& fo = p.opt.fast_prefill;
                size_t pinned = 0, pageable = 0;
                for (const LeaseExpert& x : p.fast_view) if (x.host) ++(x.mapped ? pinned : pageable);
                // an old DLL's line stays as it was: both key groups are empty without the capabilities
                char cap_keys[kFastOpenKeysCap], tail_keys[kFastOpenKeysCap];
                (void) fast_open_cap_keys(p.fast_api, cap_keys, sizeof cap_keys);
                (void) fast_open_tail_keys(p.fast_api, p.fast_kv_in_place_active(), p.kvq_mode, tail_keys, sizeof tail_keys);
                std::fprintf(stderr, "INFO fast_prefill_open api=%d v2_exports=%s device=%d free_before=%llu "
                             "free_after_open=%llu module_bytes=%lld pi_open_ms=%.1f usable0=%llu staging_bytes=%llu "
                             "view_pinned=%zu view_pageable=%zu physical_reserve=%llu faces=%d workspaces=%d dll_thread=1%s "
                             "sha256=%s dll=%s%s\n",
                             fo.api, fast_dll_v2_exports(p.fast_api), p.fast_dev,
                             (unsigned long long) p.fast_free_before,
                             (unsigned long long) p.fast_free_after_open,
                             (long long) p.fast_free_before - (long long) p.fast_free_after_open, p.fast_open_ms,
                             (unsigned long long) p.fast_usable0, (unsigned long long) p.fast_staging_bytes, pinned, pageable,
                             (unsigned long long) fo.physical_reserve, fo.faces, fo.workspaces, cap_keys,
                             fast_lower(fo.dll_sha256).c_str(), fo.dll_path.c_str(), tail_keys);
            }
            // GLMNEXT-83 WP2 (optional=1, a soft failure only): back to the state of a run without the DLL.  The module
            // stays loaded (fast_dll_system_loader); fast_close runs pi_close when pi_open ran (fast_handle is set
            // before the meminfo test), joins the DLL thread, frees staging, clears the view, fast_on = false.
            void close() {
                p.fast_close();
                p.fast_api = FastPrefillApi{};
                p.fast_kv_in_place_quant_policy = fastpf::KvInPlaceQuantPolicy::Fp16Only;
                p.fast_v33_request = p.fast_v33_flags = 0;
                p.fast_v33_weights_off.clear();
                p.fast_v33_slots = 0;
                p.fast_dev = -1;
                p.fast_usable0 = 0;
                p.fast_staging_bytes = 0;
                p.fast_free_before = p.fast_free_after_open = 0;
                p.fast_open_ms = 0;
                p.fast_pack.clear();
            }
            void clear_cuda_error() { (void) cudaGetLastError(); }   // e.g. a failed cudaHostAlloc: no stale error for ECK
            void warn(const FastOpenFailure& x) { std::fprintf(stderr, "%s\n", fast_open_skipped_line(x).c_str()); }
        };
        fast_status = FastPrefillStatus{};
        fast_kv_in_place_quant_policy = fastpf::KvInPlaceQuantPolicy::Fp16Only;
        {
            std::string why;
            fast_status.requested = fast_prefill_mode(opt.fast_prefill, why) != FastPrefillMode::Off;
        }
        if (fast_status.requested) {
            const char* env_name = "SEIDAN_FASTPF_KV_IN_PLACE_QUANT";
            const char* raw_q = fastpf::env_kv_in_place_quant_raw(&env_name);
            const fastpf::KvInPlaceQuantPolicy pol = fastpf::parse_kv_in_place_quant_env(raw_q);
            if (pol == fastpf::KvInPlaceQuantPolicy::Invalid) {
                const std::string safe_q = fastpf::sanitize_kv_in_place_quant_env_for_log(raw_q);
                std::fprintf(stderr, "WARN fast_prefill: invalid %s='%s' "
                                     "(expected fp16, q8, or all); falling back to fp16 only\n",
                             env_name, safe_q.c_str());
                fast_kv_in_place_quant_policy = fastpf::KvInPlaceQuantPolicy::Fp16Only;
            } else {
                fast_kv_in_place_quant_policy = pol;
            }
        }
        FastOpenFailure fail;
        bool ok = false;
        try {
            Ops ops{*this, dev, &fail};
            ok = fast_open_or_skip(opt.fast_prefill, ops, err, fail);
        } catch (const std::exception& e) {               // close / warn: not expected to throw (R6's catch kept)
            err = std::string("fast prefill open: ") + e.what();
            if (fail.code.empty()) { fail.code = "threw"; fail.class_name = fast_open_class(fail); }
            ok = false;
        }
        if (ok && fast_on) {                              // prefix DLL v3.3 (opt-in): never fails the open
            try { fast_v33_setup(); } catch (...) { fast_v33_flags = 0; }
        }
        fast_status.on = fast_on;
        if (!fail.code.empty()) {
            fast_status.fail_class = fail.class_name;
            fast_status.stage = fail.stage;
            fast_status.code = fail.code;
            fast_status.os_error = fail.os_error;
        }
        fast_status.skipped = ok && !fast_on && !fail.code.empty();
        // E2: optional=1 and a hard failure, one line before the serve's "strata-glm-serve: ..." (optional=0: R6's stderr)
        if (!ok && opt.fast_prefill.optional) std::fprintf(stderr, "%s\n", fast_open_failed_line(fail).c_str());
        return ok;
    }
    /// A DLL call ended without a drain proof (fast_return's quarantine, the call guard's, or the staging trio's alone).
    bool fast_no_proof() const noexcept {
        return fast_quarantined || (fast_stage_owner && fast_stage_owner->quarantined());
    }
    /// Teardown (Engine::~Engine): pi_close on the DLL thread, the thread joined, the staging cell freed.  The module
    /// stays loaded (fast_dll_system_loader).  OFF: nothing to do.  After a call without a drain proof: nothing at all
    /// (no pi_close, the DLL thread not joined, nothing freed or cleared) - ~Engine then keeps the whole engine state.
    void fast_close() noexcept {
        if (fast_no_proof()) return;
        if (fast_worker) {
            if (fast_handle && fast_api.pi_close) {
                void* const h = fast_handle;
                const FastPiCloseFn close_fn = fast_api.pi_close;
                try { fast_worker->call([h, close_fn] { close_fn(h); }); } catch (...) {}
            }
            try { fast_worker.reset(); } catch (...) {}
        }
        fast_handle = nullptr;
        if (fast_staging) { cudaFreeHost(fast_staging); fast_staging = nullptr; }
        fast_view.clear();
        fast_img_pool.clear();                            // W239 Part 3: the kept image buffers (empty when OFF)
        fast_on = false;
    }
    /// ~Engine after a call without a drain proof (noexcept, no allocation): the WARN line, the diagnostic files closed
    /// (host only), and the expert arena told to keep its memory; the caller then releases the engine state whole.
    void fast_abandon_teardown() noexcept {
        const FastTeardownKeep k =
            fast_teardown_keep(fast_quarantined, fast_weights_bound, fast_stage_owner && fast_stage_owner->quarantined());
        std::fprintf(stderr, "WARN fast_prefill: no drain proof; the engine synchronizes and frees nothing, everything is "
                     "kept until the process ends (expert arena, device memory, pinned cells, weights=%d, stage_trio=%d, "
                     "DLL context)\n", int(k.weights), int(k.stage_trio));
        if (opt.arena) opt.arena->abandon_for_quarantine();
        for (std::FILE** f : {&route_dump, &dr_file, &state_hash, &state_logits})
            if (*f) { std::fclose(*f); *f = nullptr; }
    }
    /// fast_lend_sequence on this engine (W133 sec.3.3, the ring_borrow pattern).  Lent: b is the span [keep, usable0) of
    /// segment 0, its experts evicted; Refused: the cache is as it was (el_update may have taken segments back, as any
    /// prompt does); Failed: a drain failed.
    /// lease (an IQ_RING call, else nullptr): the staging token, taken after the drain and before the cut.
    FastLendStep fast_lend(int n, uint64_t need, uint64_t free_bytes, PrefixBorrow& b, std::string& why,
                           FastStageLease* lease = nullptr) {
        FastLendInputs in;
        in.byte_cache = bytes_on && ea.segment_count() >= 1 && !seg_base.empty() && seg_base[0] != nullptr;
        in.ring_lent = ring_lend && ring != nullptr;
        in.el_prompt = el_prompt;
        in.usable_open = fast_usable0;
        in.usable_now = in.byte_cache ? ea.segment_usable(0) : 0;
        in.need = need;
        in.free_bytes = free_bytes;
        in.physical_reserve = opt.fast_prefill.physical_reserve;
        struct Ops {
            Impl& p;
            int n;
            FastStageLease* lease;
            bool el_update0(std::string& w) { return p.el_update(n, 0, w); }
            bool drain(std::string& w) {
                if (p.el_drain()) return true;
                w = "stream_drain";
                return false;
            }
            void pf_clear() { p.pf_clear(); }
            bool cut(uint64_t keep, std::string& w) {   // the token (IQ_RING) first: stager and streams drained above
                return fast_cut_with_token(lease, [this](uint64_t k, std::string& why) {
                    const auto r = p.ea.set_segment_usable(0, k);
                    if (!r) { why = std::string("cut_") + ExpertAllocator::status_name(r.status); return false; }
                    p.byte_admit(r);
                    return true;
                }, keep, w);
            }
        } ops{*this, n, lease};
        uint64_t keep = 0;
        const FastLendStep step = fast_lend_sequence(ops, in, keep, why);
        if (step != FastLendStep::Lent) return step;
        fast_lent = true;
        fast_keep = keep;
        b = PrefixBorrow{};
        b.abi = kFastBorrowAbi;
        b.expert_count = uint32_t(kFastViewExperts);
        b.epoch = ++fast_epoch;
        b.base = seg_base[0] + keep;
        b.bytes = fast_usable0 - keep;
        b.experts = fast_view.data();
        b.staging = fast_staging;
        b.staging_bytes = fast_staging_bytes;
        b.stop = &fast_stop_cell;
        b.physical_reserve = opt.fast_prefill.physical_reserve;
        return FastLendStep::Lent;
    }
    /// fast_return_sequence on this engine: with the drain proof segment 0 is whole again (its lent range empty) and
    /// warmed from the profile's start (byte_warm, 0.5-1.5 s expected, W134 sec.4); without it the span stays lent and the
    /// engine is broken (today's fatal -> restart path).
    bool fast_return(bool proof, std::string& why) {
        struct Ops {
            Impl& p;
            void quarantine(std::string& w) {
                w = "no_drain_proof";
                p.fast_quarantine_mark();                 // ~Engine keeps what the DLL may still reference
            }
            bool restore(uint64_t usable, std::string& w) {
                const auto r = p.ea.set_segment_usable(0, usable);
                if (!r) {
                    w = std::string("restore_") + ExpertAllocator::status_name(r.status);
                    if (p.broken.empty()) p.broken = "fast prefill: segment 0 not given back to the expert cache (" + w + ")";
                    return false;
                }
                p.byte_admit(r);
                p.fast_lent = false;
                return true;
            }
            void rewind_warm() { p.warm_next = 0; }
            bool warm(std::string& w) {
                int32_t warmed = 0;
                std::string err;
                // W239 Part 3 bit 3 (W238 S6): async copies on xs only from here, never grow / rebuild / fill_cache
                if (p.byte_warm(warmed, err, (p.fast_opt_mask & kFastOptAsyncWarm) != 0)) return true;
                w = "warm_failed";
                if (p.broken.empty()) p.broken = "fast prefill: re-warming the expert cache failed: " + err;
                return false;
            }
        } ops{*this};
        return fast_return_sequence(ops, proof, fast_usable0, why);
    }
    /// One INFO line per Engine::fast_prefill call (ON only).
    void fast_report(const FastPrefillInfo& i, int n) const {
        std::string reason = i.reason.empty() ? std::string("-") : i.reason;
        for (char& c : reason) if (c == ' ' || c == '\t' || c == '\n' || c == '\r') c = '_';
        char opt_keys[64] = "";                           // W239 Part 3 (W238 M5): ON only, the OFF line is unchanged
        if (i.opt_mask) std::snprintf(opt_keys, sizeof opt_keys, " opt_mask=%d pool_mib=%.1f", i.opt_mask, i.pool_mib);
        char image_keys[64] = "";                         // GLMNEXT-85 B1: image calls only, the text line is unchanged
        if (i.vision_full) std::snprintf(image_keys, sizeof image_keys, " vision_full=1 image_rows=%llu",
                                         (unsigned long long) i.image_rows);
        char tier_keys[128] = "";                         // omit on default Tier 0 (v2_default, iq_chunk=0, kv_in_place=0)
        const bool non_default_tier = (!i.tier.empty() && i.tier != "v2_default") || i.iq_chunk != 0 || i.kv_in_place;
        if (non_default_tier) {
            std::string t = i.tier.empty() ? std::string("-") : i.tier;
            for (char& c : t) if (c == ' ' || c == '\t' || c == '\n' || c == '\r') c = '_';
            std::snprintf(tier_keys, sizeof tier_keys, " tier=%s iq_chunk=%d kv_in_place=%d",
                          t.c_str(), i.iq_chunk, int(i.kv_in_place));
        }
        std::fprintf(stderr, "INFO fast_prefill route=%s n=%d passes=%d lend_bytes=%llu free_before_call=%llu "
                     "free_after_call=%llu dll_ms=%.1f convert_ms=%.1f import_ms=%.1f warm_ms=%.1f reason=%s "
                     "warm_fix=%d warm_evicted=%llu mtp_stale=%llu%s%s%s\n",
                     i.route.c_str(), n, i.passes, (unsigned long long) i.lend_bytes,
                     (unsigned long long) i.free_before_call, (unsigned long long) i.free_after_call, i.dll_ms,
                     i.convert_ms, i.import_ms, i.warm_ms, reason.c_str(), i.warm_fix,
                     (unsigned long long) i.warm_evicted, (unsigned long long) i.mtp_stale, opt_keys, image_keys, tier_keys);
    }
    float *pq, *pk, *pv, *cq, *ck, *cv, *fa, *z, *g1, *beta, *o, *ga, *g2, *ky;
    float *qa, *qr, *q, *qround, *kv, *lat, *qabs, *ik, *ikn, *ig, *iw, *iq, *scores, *olat, *kqv, *work;
    int32_t *sel, *nsel;
    float *fg, *fu, *fh, *shared_, *Y, *rlogits, *rw;
    int32_t* rids;
    float *hm, *logits;
    float* hc_scratch = nullptr;                          // hc_pre's split path (T <= 8), this engine's own
    void* q8x = nullptr;                                  // matvec_same: one Q8_1 copy of a shared input (T <= 8)
    // the head: logits of the last n_logits tokens (a verify pass: 2); keep_hidden: every token's post-norm hidden
    // (the MTP catch-up over a prompt), in hid [Tm][4096]
    int n_logits = 1;
    bool keep_hidden = false;
    bool layer_major_active = false, vision_sequence = false, head_gemm_supported = false, head_exact_supported = false, bf16_exact_supported = false;
    bool group_lease_hold = true, group_lease_fault = false, group_lease_fault_armed = false, group_cancel_notify = false;
    bool layer_group_active = false;                     // inside prefill_layer_major_group
    bool auto_mmq_ready = false;                        // admitted at open, never changes between requests
    std::string mla_capture_path; // explicit untimed diagnostic only; never changes head_batch admission
    bool mla_capture_value = false, mla_capture_attempted = false;
    detail::MtpDraftCapture mtp_draft_capture;
    struct MlaCapture {
        uint32_t header[16] = {};
        std::vector<float> input, rounded, reference, candidate, actual;
        std::vector<uint8_t> packed, weights, actual_quantized;
        void* scratch = nullptr;
        cudaStream_t stream = nullptr;
        const char** context_error = nullptr;

        ~MlaCapture() noexcept {

            // Report cleanup failure without allocating or replacing an earlier cleanup reason.

            if(stream && cudaStreamSynchronize(stream)!=cudaSuccess && context_error && !*context_error)

                *context_error="CUDA failure draining MLA capture";

            if(scratch && cudaFree(scratch)!=cudaSuccess && context_error && !*context_error)

                *context_error="CUDA failure releasing MLA capture";

        }
    };
    // Local to one layer-major call. Separate events survive promotion and never enter legacy bpf_pending.
    struct PromptLease {
        int layer = -1;
        int32_t slots[kExperts];
        cudaEvent_t ready = nullptr;
        bool recorded = false, waited = false, next_issued = false;
        std::vector<std::pair<int32_t,int>> staged;
        PromptLease() { std::fill(slots,slots+kExperts,-1); }
        void clear() {
            layer=-1;recorded=waited=next_issued=false;staged.clear();
            std::fill(slots,slots+kExperts,-1); // retain the event, reusable only after the last reader drains
        }
    };
    struct PromptOverlap {
        PromptLease current, incoming;
        std::vector<uint8_t> held;
        bool seeded = false;
        ~PromptOverlap() {
            if(current.ready)cudaEventDestroy(current.ready);
            if(incoming.ready)cudaEventDestroy(incoming.ready);
        }
        uint64_t storage_bytes() const {
            return sizeof(*this)+held.capacity()+uint64_t(current.staged.capacity()+incoming.staged.capacity())*
                sizeof(std::pair<int32_t,int>);
        }
        void abandon() {
            std::fill(held.begin(),held.end(),0);current.clear();incoming.clear();
        }
    };
    const ImageEmbeddings* prompt_images = nullptr;
    int prompt_offset = 0;
    int prompt_base = 0;   // W27: absolute position of tokens[0] in prefill_images_from (0 everywhere else)

    bool embed_rows(const int32_t* tokens, int T, float* dst, std::string& err) {
        const size_t bytes = (size_t) kEmbd / 256 * 210;
        for (int t = 0; t < T; ++t) {
            if (tokens[t] < 0 || tokens[t] >= kVocab) { err = "glm engine: token out of range"; return false; }
            float* e = dst + (size_t) t * kHc * kEmbd;
            const float* image = nullptr;
            if (prompt_images) {
                auto it = std::lower_bound(prompt_images->positions.begin(), prompt_images->positions.end(), prompt_base+prompt_offset+t);
                if (it != prompt_images->positions.end() && *it == prompt_base+prompt_offset+t)
                    image = prompt_images->rows.data() + size_t(it-prompt_images->positions.begin()) * kEmbd;
            }
            if (image) std::memcpy(e, image, kEmbd*sizeof(float));
            else if (embd_type == kTypeQ4_K) {                         // GLM53FLASH-87: the huihui Q2 file
                const size_t row4 = (size_t) kEmbd / 256 * 144;
                for (int b = 0; b < kEmbd/256; ++b)
                    strata::dequantize_q4_K(embd_host.data() + size_t(tokens[t])*row4 + size_t(b)*144, e+b*256);
            }
            else for (int b = 0; b < kEmbd/256; ++b)
                strata::dequantize_q6_K(embd_host.data() + size_t(tokens[t])*bytes + size_t(b)*210, e+b*256);
            for (int stream=1; stream<kHc; ++stream) std::memcpy(e+size_t(stream)*kEmbd,e,kEmbd*sizeof(float));
        }
        return true;
    }

    bool snap = false;                                    // KDA side buffers written by this pass (verify)
    float* hid = nullptr;
    // MTP (NextN, layer 45): its block, all 288 routed experts in VRAM, its own MLA cache at positions mpos..
    bool has_mtp = false;
    int mtp_layer = -1;                                   // the NextN block's GGUF layer index (open_mtp)
    Layer mtp;
    uint8_t* mtp_exp = nullptr;
    MtpExperts mtpE{};
    void* mtp_scratch = nullptr;
    static constexpr int kMtpMoeRows = 1152;
    int mtp_moe_rows = kMtpMoeRows;                       // W8-VRAM: opt.mtp_moe_rows (OFF: 1152)
    // W8-VRAM (opt.mtp_expert_cache, default OFF): the NextN routed experts as byte-cache entries of key layer
    // mtp_key (= the trunk's layer count, slot_of's extra row), copied from mtp_host (pinned, the resident layout's
    // 288 blobs) on a miss; mtp_moe_blobs reads them through per-route addresses.
    bool mtp_cached = false;
    int mtp_key = -1;
    uint8_t* mtp_host = nullptr;
    int32_t* h_mtp_ids = nullptr;                         // pinned [rows * 8]
    uint64_t* h_mtp_blob = nullptr;                       // pinned [rows * 8]
    uint64_t* d_mtp_blob = nullptr;                       // device [rows * 8]
    uint64_t mtp_cache_lookups = 0, mtp_cache_misses = 0;
    // GLMNEXT-26 W226 C1-a (opt-in, needs mtp_cached): nothing below is allocated while OFF (h_mtp_blob stays
    // cudaHostAllocDefault).  ON: h_mtp_blob is mapped (h_mtp_blob_dev its alias, uploaded by upload_packet).
    bool mtp_async_h2d = false;
    uint64_t* h_mtp_blob_dev = nullptr;
    MtpRouterPacket *h_mtp_router = nullptr, *d_mtp_router = nullptr;
    uint32_t* d_mtp_router_seq = nullptr;
    uint32_t mtp_router_seq = 0;
    cudaEvent_t mtp_r_done = nullptr;                     // after the publish: the fallback's sync point
    cudaEvent_t mtp_ffn_sub = nullptr;                    // S6: after the shared FFN (submits the work on WDDM)
    cudaEvent_t mtp_copy_ev[kExpertsUsed] = {};           // xs -> s, one per miss copy
    uint64_t mtp_doorbell_fallbacks = 0, mtp_async_calls = 0;
    // GLMNEXT-26 W157: STRATA_GLM_WARM_EVICT_FIX (read once at open; unset or anything but "0" = ON, "0" = c86deb43's
    // byte_warm / mtp_moe_cached / reset).  warm_evicted: entries byte_warm evicted (fast_prefill zeroes it before its
    // warm); mtp_stale: NextN hits insurance 1 found stale since open.
    bool warm_fix = true;
    uint64_t warm_evicted = 0, mtp_stale = 0;
    float *m_a = nullptr, *m_b = nullptr, *m_cat = nullptr, *m_cur = nullptr, *m_fin = nullptr, *m_y = nullptr;
    float *m_hin = nullptr, *hprev = nullptr, *hpend = nullptr, *m_logits = nullptr, *m_hsh = nullptr;
    std::vector<float> m_hemb, m_hlog;
    int64_t mpos = 0;
    // GLMNEXT-52: the NextN rows follow the trunk (text always; an image sequence only with opt.mtp_images).
    bool nextn_live() const { return has_mtp && (!vision_sequence || opt.mtp_images); }
    int n_pend = 0;                                       // kept drafts (pend_tok[i], hpend row i) still to be written
    int32_t pend_tok[2] = {-1, -1};                       // at mpos + i (two after a depth-2 round kept all three)
    bool depth2_on = false;                               // opt.mtp_depth2, switch mtp_depth1 turns it off (A/B)
    int drafted = 0, accepted = 0, skipped = 0;
    int drafted2 = 0, accepted2 = 0;                      // depth 2: three-token verifies, all three kept
    struct PromptEnd {
        uint8_t* host = nullptr;
        size_t bytes = 0, capacity = 0;
        bool valid = false;
        cudaStream_t pending_stream = nullptr;
        int64_t pos = 0, mpos = 0;
        int n_pend = 0, pend_tok[2] = {-1,-1};
        int drafted = 0, accepted = 0, skipped = 0, drafted2 = 0, accepted2 = 0;
        bool vision = false;   // W27 (opt.image_prefix_reuse): the saved sequence was an image sequence
        ~PromptEnd() {
            if(pending_stream)cudaStreamSynchronize(pending_stream);
            if(host)cudaFreeHost(host);
        }
    };
    std::unique_ptr<PromptEnd> prompt_end;
    bool prompt_end_prepare_attempted = false;
    const char* prompt_snapshot_error = "none";
    static bool prompt_end_fault(const char* stage) {
        const char* value=sparsion::getenv_prefixed("STRATA_GLM_PROMPT_SNAPSHOT_FAIL");
        return value && std::strcmp(value,stage)==0;
    }
    static cudaError_t prompt_end_allocate(void** host,size_t bytes) {
        return prompt_end_fault("alloc") ? cudaErrorMemoryAllocation : cudaHostAlloc(host,bytes,cudaHostAllocDefault);
    }
    // At most five raw rows per ring, plus both NextN pending rows. No device addresses retained here.
    size_t prompt_end_capacity() const {
        size_t bytes=0;
        const auto raw=[](DsaCache c) -> size_t {
            return dsa_raw_capacity(c)<c.cap ? size_t(5)*2*kIdxDim*sizeof(uint16_t) : 0;
        };
        for(const auto& l:L)bytes+=l.kda ? size_t(kKdaHeads)*kKdaDim*kKdaDim*sizeof(float)+size_t(9)*kKdaInner*sizeof(float) : raw(l.cache);
        if(has_mtp)bytes+=size_t(3)*kEmbd*sizeof(float)+raw(mtp.cache);
        return bytes;
    }
    // Resolve CURRENT active KDA pointers: MTP rollback swaps them with side buffers.
    // Do not retain device addresses in a snapshot. Ring raw rows alone can wrap/overwrite.
    std::vector<std::pair<void*,size_t>> prompt_end_ranges(int64_t at,int64_t mat,int pending) {
        std::vector<std::pair<void*,size_t>> ranges;
        auto raw=[&](DsaCache c,int64_t end) {
            if(dsa_raw_capacity(c)==c.cap)return;
            for(int64_t row=dsa_raw_tail_begin(end);row<end;++row)
                for(auto base:{c.key,c.gate})
                    ranges.push_back({base+size_t(dsa_raw_address(c,row))*kIdxDim,size_t(kIdxDim)*sizeof(uint16_t)});
        };
        for(auto& l:L) {
            if(l.kda) {
                ranges.push_back({l.kda_state,size_t(kKdaHeads)*kKdaDim*kKdaDim*sizeof(float)});
                for(auto h:l.hist)ranges.push_back({h,size_t(3)*kKdaInner*sizeof(float)});
            } else raw(l.cache,at);
        }
        if(has_mtp) {
            ranges.push_back({hprev,size_t(kEmbd)*sizeof(float)});
            if(pending)ranges.push_back({hpend,size_t(pending)*kEmbd*sizeof(float)});
            raw(mtp.cache,mat);
        }
        return ranges;
    }
    // decode path: up to kDecT tokens per pass (1, or 2 for a speculative verify); the grouped call's tables are one
    // struct, copied in one piece.  The host side is pinned (pageable sources / destinations made every small copy
    // synchronous).
    static constexpr int kDecT = 4, kDecE = kDecT * kExpertsUsed;
    struct DevTab {
        unsigned long long grp_ptr[kDecE];
        int32_t grp_start[kDecE + 1];
        int32_t ent_dst[kDecE];
        int32_t ent_tok[kDecE];
        int32_t n_groups;
    };
    struct HostIo {
        int32_t ids[kDecE];
        float rw[kDecE];
        DevTab tab;
        DevTab hf_tab[kHitFirstPhases];                   // GLM53FLASH-125: the H / A / B phase tables (hit_first)
    };
    HostIo* hio = nullptr;
    HostIo* hio_dev = nullptr;                            // hio's mapped device alias (packet copies by kernel)
    bool packet_memcpy = false;                           // STRATA_GLM_PACKET_MEMCPY=1 / switch: the old memcpy nodes
    // the KDA recurrence with its state in registers, same operation order (bitwise equal, TTFT -0.34 s; default since
    // 2026-10-05, GLM53FLASH-49). STRATA_GLM_KDA_REGSTATE=0 / switch kda_legacy (or kda_regstate off): the old kernel
    bool kda_regstate = true;
    // W8-SMALL (opt-in, process-fixed at open, default off; OFF launches exactly the kernels above):
    //   STRATA_GLM_SMALL_ROUTER=1  router_par for T <= kDecT (decode, verify, NextN): one thread per expert ranks
    //   STRATA_GLM_SMALL_KDA=1     kda_recurrence_reg_split for T <= kDecT (needs kda_regstate): 256 CTAs of 32
    //   STRATA_GLM_SMALL_ARGMAX=1  argmax_p_split for the draft's (token, p): 3 kernels over 64 / 32 / 1 CTAs
    //   STRATA_GLM_SMALL_COMBINE=1 chain::combine_par for T <= kDecT (rank combine): parallel metadata reads
    //   STRATA_GLM_SMALL=1         all four
    bool small_router = false, small_kda = false, small_argmax = false, small_combine = false;
    void* small_scratch = nullptr;                        // argmax_p_split_scratch() bytes (small_argmax only)
    void route(const float* U, const float* W, const float* bias, float* logits, int32_t* ids, float* weights, int T,
               float scale, cudaStream_t st) {
        if (small_router && T <= kDecT) router_par(U, W, bias, logits, ids, weights, T, scale, st);
        else router(U, W, bias, logits, ids, weights, T, scale, st);
    }
    // rms_norm_batch (a thread's loads issued together): bitwise equal outputs, decode +1.7-1.8 %, default since
    // 2026-10-08 (GLM53FLASH-52). STRATA_GLM_RMS_BATCHLOAD=0 / switch rms_batchload off: the legacy rms_norm kernel
    bool rms_batchload = true;
    int primary_dev = -1;
    int cc_major = 0, cc_minor = 0;
    K::NativeInt8TcProbe native_dense_tc{};
    K::NativeInt8TcProbe native_grouped_tc{};
    bool prefill_dense_mmq = false, prefill_dense_mmq_requested = true;
    bool prefill_dense_mmq_validate = false, prefill_dense_mmq_validate_requested = false;
    bool prefill_expert_mmq_effective = false, prefill_expert_mmq_requested = false;
    bool dense_prompt_scope = false;
    std::unique_ptr<PrefillDenseMmq> dense_mmq;
    std::unique_ptr<PrefillExpertMmq> expert_mmq;
    void apply_prefill_dense_mmq(std::optional<bool> explicit_req, bool from_switch,
                                 bool validate_req, bool log_always) {
        PrefillDenseMmqEnv env;
        if (!explicit_req.has_value()) env = lookup_prefill_dense_mmq_env();
        PrefillMmqResolveInput in;
        in.default_on = true;
        in.explicit_request = explicit_req;
        in.from_switch = from_switch;
        in.env_value = env.value;
        in.env_name = env.name;
        in.validate_requested = validate_req;
        in.cc_major = cc_major;
        in.cc_minor = cc_minor;
        const PrefillMmqResolution next = resolve_prefill_mmq(in);
        const bool changed = log_always || next.effective != prefill_dense_mmq ||
                             next.requested != prefill_dense_mmq_requested ||
                             next.validate_effective != prefill_dense_mmq_validate;
        prefill_dense_mmq = next.effective;
        prefill_dense_mmq_requested = next.requested;
        prefill_dense_mmq_validate_requested = validate_req;
        prefill_dense_mmq_validate = next.validate_effective;
        if (changed) {
            if (next.source == PrefillMmqSource::Env && !next.env_name.empty()) {
                std::fprintf(stderr,
                             "INFO prefill_dense_mmq=%d requested=%d source=%s env=%s device=%d cc=%d.%d reason=%s\n",
                             int(next.effective), int(next.requested), prefill_mmq_source_name(next.source),
                             next.env_name.c_str(), primary_dev, cc_major, cc_minor, next.reason);
            } else {
                std::fprintf(stderr,
                             "INFO prefill_dense_mmq=%d requested=%d source=%s device=%d cc=%d.%d reason=%s\n",
                             int(next.effective), int(next.requested), prefill_mmq_source_name(next.source),
                             primary_dev, cc_major, cc_minor, next.reason);
            }
        }
    }
    void apply_prefill_expert_mmq(bool req, bool from_switch, int contract, bool log_always) {
        PrefillMmqResolveInput in;
        in.default_on = false;
        if (req || from_switch) in.explicit_request = req;
        in.from_switch = from_switch;
        in.cc_major = cc_major;
        in.cc_minor = cc_minor;
        if (contract == 1) {
            in.extra_requirement_ok = native_grouped_tc.available;
            in.extra_requirement_reason =
                native_grouped_tc.env_disabled ? "env_off" : "native_grouped_tc_unavailable";
        }
        const PrefillMmqResolution next = resolve_prefill_mmq(in);
        const bool changed = log_always || next.effective != prefill_expert_mmq_effective ||
                             next.requested != prefill_expert_mmq_requested;
        prefill_expert_mmq_effective = next.effective;
        prefill_expert_mmq_requested = next.requested;
        opt.prefill_expert_mmq = next.effective;
        if (changed && (req || from_switch || next.effective)) {
            std::fprintf(stderr,
                         "INFO prefill_expert_mmq=%d requested=%d contract=%d source=%s device=%d cc=%d.%d reason=%s\n",
                         int(next.effective), int(next.requested), next.effective ? contract : 0,
                         prefill_mmq_source_name(next.source), primary_dev, cc_major, cc_minor, next.reason);
        }
    }
    bool dsa_lean = false;                                // opt-in dsa_attention_lean (no dead stores, 8-byte loads)
    // GLM53FLASH-100: default-on dsa_attention_v2 for all pass sizes (dsa_partial_v2_heads heads per partial block; bitwise
    // equal o_lat).  STRATA_GLM_DSA_PARTIAL_V2=1 / switch dsa_partial_v2; STRATA_GLM_DSA_PARTIAL_V2_HEADS=1|2|4 /
    // knob dsa_partial_v2_heads ("defaults" restores the value read at open).  Both recapture the decode graphs.
    bool dsa_partial_v2 = true;
    bool dsa_partial_v2_quant = true;                     // SEIDAN_DSA_PARTIAL_V2_QUANT=0 rolls back quantized v2 only (FP16 v2 stays ON)
    int dsa_partial_v2_heads = 4, dsa_partial_v2_heads_default = 4;
    // the pass sizes it applies to: T >= min_t (STRATA_GLM_DSA_PARTIAL_V2_MIN_T / knob dsa_partial_v2_min_t, 1..2048;
    // 1 = all passes (default); 4 restores legacy for T = 1..3. v2 has 64 / heads blocks per T.)
    int dsa_partial_v2_min_t = 1, dsa_partial_v2_min_t_default = 1;
    // W219-A1 (opt-in): the decode passes' (T <= kDecT) DSA select in two kernels (dsa_select_split, bitwise equal).
    // STRATA_GLM_DSA_SELECT_SPLIT=1 / STRATA_GLM_DSA_SELECT_CHUNK=4096|8192 (default 8192), read at open (the scratch
    // is allocated only when ON); knob dsa_select_split 0|1 turns it off / back on and recaptures the decode graphs.
    bool dsa_select_split_on = false;
    bool dsa_select_split_default = false;                // W229 H1: the open-time state, restored by knob "defaults"
    int dsa_select_chunk = 8192, sel_split_nb = 0;
    void* sel_split_scratch = nullptr;
    // W229 build 3 A2 (opt-in): the decode passes' (T <= kDecT) DSA scores with dsa_scores_reg[_graph]_compact while
    // opt.dsa_scores_compact is ON (bitwise equal).  STRATA_GLM_DSA_SCORES_REG / EngineOptions::dsa_scores_reg at open;
    // knob dsa_scores_reg 0|1 (recaptures the decode graphs), "defaults" restores the open-time value.
    bool dsa_scores_reg_on = false, dsa_scores_reg_default = false;
    // W219-B1 (opt-in): the decode prefetch (moe_block step 6) issued after the experts graph launch instead of before.
    // STRATA_GLM_PF_AFTER_LAUNCH=1 / knob pf_after_launch; no recapture (the captured graph does not contain it).
    bool pf_after_launch = false, pf_after_launch_default = false;
    /// Every RMSNorm of the engine (eps.rms, on `s`): the legacy kernel unless rms_batchload; bitwise equal outputs.
    void rms(const float* x, const float* w, float* y, int rows, int width) {
        if (rms_batchload) rms_norm_batch(x, w, y, rows, width, eps.rms, s);
        else rms_norm(x, w, y, rows, width, eps.rms, s);
    }
    /// size bytes from a mapped host buffer (device alias src) to dst on `s`, by kernel unless packet_memcpy
    bool upload_packet(void* dst, const void* src_host, const void* src_alias, size_t bytes, std::string& err) {
        if (packet_memcpy || !src_alias) {
            ECK(cudaMemcpyAsync(dst, src_host, bytes, cudaMemcpyHostToDevice, s));
            return true;
        }
        const int n = (int) ((bytes + 3) / 4);
        copy_words_kernel<<<(unsigned) std::min(64, (n + 255) / 256), 256, 0, s>>>((uint32_t*) dst, (const uint32_t*) src_alias,
                                                                                  n);
        ECK(cudaGetLastError());
        return true;
    }
    DevTab* dtab = nullptr;                               // device copy of hio->tab
    // W14-MISSSKIP (opt-in, default OFF = 0: nothing below runs). STRATA_GLM_MISS_SKIP_RANK=k (1..8): in a decode pass
    // (moe_block, T <= kDecT, the pinned LRU arena path), an expert that would be a miss (not in the 5090 cache, not on
    // the V100) is left out of the computation when every row that selected it ranks it k-th or lower by router weight
    // (1 = the largest). STRATA_GLM_MISS_SKIP_RENORM=1: the row's kept weights (V100 rows included) are scaled so the
    // row's weight sum is unchanged; 0 (default): the skipped weights are just dropped. No copy for a skipped expert.
    // The prompt (moe_batch) and the NextN block are unchanged. Needs rank_combine (the production default).
    int miss_skip_rank = 0;
    bool miss_skip_renorm = false;
    float *h_ms_scale = nullptr, *h_ms_scale_dev = nullptr, *d_ms_scale = nullptr;
    uint64_t ms_layers = 0, ms_skipped = 0, ms_reported = 0;
    double ms_skipped_w = 0, ms_total_w = 0;
    void miss_skip_report() {
        if (!miss_skip_rank || ms_layers == ms_reported) return;
        ms_reported = ms_layers;
        std::fprintf(stderr, "glm engine: miss skip: layers=%llu skipped=%llu skipped_weight=%.4f of %.4f (%.3f%%)\n",
                     (unsigned long long) ms_layers, (unsigned long long) ms_skipped, ms_skipped_w, ms_total_w,
                     ms_total_w > 0 ? 100.0 * ms_skipped_w / ms_total_w : 0.0);
    }
    // GLM53FLASH-125 hit_first (STRATA_GLM_HIT_FIRST / knob hit_first, default 0 = the one grouped call): 1 = the hits
    // (H) without a wait, then every miss after x_ev; 2 = H, wait x_ev_a (all miss copies but the last), A, wait x_ev,
    // B (the last miss).  Same entries, same LRU order, same combine: bitwise equal.  Changes recapture the decode graphs.
    int hit_first = 0, hit_first_default = 0;           // + the value open settled on (knob "defaults" restores it)
    DevTab* dtab_hf = nullptr;                           // device copy of hio->hf_tab
    uint8_t* hf_scr[kHitFirstPhases] = {};                // per-phase scratch, carved from grp_scratch (no new buffer)
    cudaEvent_t x_ev_a = nullptr;
    // STRATA_GLM_HIT_FIRST_CHECK=1 (validation only): after B, today's one call into parts_shadow and a bitwise compare
    // of the 5090 rows; the next layer (s synchronized at its router wait) fails on a nonzero count
    bool hf_check = false;
    float* parts_shadow = nullptr;
    uint8_t* hf_check_scr = nullptr;
    unsigned *h_hf_bad = nullptr, *d_hf_bad = nullptr;
    void clear_decode_graphs() {
        for (auto& per_t : decode_graphs)
            for (DecodeGraphs& g : per_t) g.clear_all();   // W247 C3: + bridge / bridge_kda
        clear_mtp_graphs();                               // W234 C1-b: the NextN graphs hold the same DSA kernels
    }
    std::vector<std::array<DecodeGraphs, 3>> decode_graphs;   // T = 1 / 2 / 3
    int64_t *h_graph_pos = nullptr, *d_graph_pos = nullptr;
    RouterPacket *h_router = nullptr, *d_router = nullptr;
    uint32_t* d_router_sequence = nullptr;
    uint32_t router_sequence = 0;
    bool doorbell = false;                                // opt.router_doorbell, switch "router_plain" turns it off
    bool v100_xq = false;                                 // the V100 gets x as q8_1 (switch "v100_x_f32" turns it off)
    int doorbell_us = 200;                                // the bounded poll, knob "doorbell_us"
    // W219-B2a: STRATA_GLM_DOORBELL_US at open sets doorbell_us and the value "defaults" restores (unset: 200).  When
    // the env or the knob was given, stderr every 4096 doorbell waits: the cumulative waits / fallbacks.
    int doorbell_us_default = 200;
    bool doorbell_report = false;
    uint64_t db_waits = 0, db_fallbacks = 0, db_report = 0;
    cudaEvent_t router_done = nullptr;
    ReturnPacket *h_return = nullptr, *d_return = nullptr, *h_return_dev = nullptr;   // + h_return's mapped alias
    std::shared_ptr<const RankSnapshot> rank_snapshot;
    std::vector<int> rank_n;
    int32_t* rank_device = nullptr;
    float* rank_prefix = nullptr;
    chain::Receipt *rank_receipt = nullptr, *h_rank_receipt = nullptr;
    chain::Expected *rank_expected = nullptr, *h_rank_expected = nullptr; // per-layer mapped alias / host owner
    uint64_t rank_epoch = 0;
    int graph_launches = 0, graph_captures = 0, graph_updates = 0, doorbell_fallbacks = 0;
    // expert copies over PCIe on their own stream: the shared expert runs on `s` meanwhile, the grouped call waits
    cudaStream_t xs = nullptr;
    cudaEvent_t x_ev = nullptr;
    bool v100_flag = false;
    bool v100_rows = false;                               // V100Wait::mapped_flag (STRATA_GLM_V100_FLAG=1)
    void *xq = nullptr, *grp_scratch = nullptr;
    float* parts = nullptr;
    void* q8 = nullptr;
    std::vector<void*> allocs;

    // the on-demand routed-expert pool: (layer, expert) -> device slot holding [gate | up | down]
    struct Slot { uint8_t* p = nullptr; };
    std::vector<Slot> slots;
    std::list<int> lru;                                       // slot ids, most recent first
    std::unordered_map<int64_t, std::pair<int, std::list<int>::iterator>> where;
    std::vector<int64_t> slot_key;
    uint64_t slot_bytes = 0;
    std::vector<uint8_t> staging;

    // with an arena: the static VRAM cache (per layer: expert -> slot, one buffer of slots) and DMA staging slots
    std::vector<std::vector<int32_t>> slot_of;            // [layer][expert] -> slot or -1
    uint8_t* pool = nullptr;                              // n_slots x pool_blob bytes
    uint64_t pool_blob = 0;
    int32_t n_slots = 0;
    std::vector<int64_t> pool_key;                        // slot -> layer * 1024 + expert, or -1
    std::vector<int32_t> lru_prev, lru_next;
    int32_t lru_head = -1, lru_tail = -1;                 // most / least recently used
    uint8_t* stage[kExpertsUsed] = {};
    int hits = 0, cpu_n = 0;
    double cpu_ms = 0, sync_ms = 0;
    // with CPU experts: the pool, the per-layer formats, and pinned host buffers for x and the CPU's outputs
    std::unique_ptr<CpuExperts> cpu;
    std::shared_ptr<V100Tier> v100;                       // the static tier on the Tesla V100 (optional; GLMNEXT-87:
                                                          // shared, it may come opened from EngineOptions::v100_tier)
    EngineStartupTimes startup;                           // GLMNEXT-87 Phase 0 (timing only)
    std::unique_ptr<V100Worker> v100w;                    // its host thread
    int v100_n = 0;
    double v100_wait_ms = 0;
    uint64_t mla_exact_key_calls = 0, mla_exact_value_calls = 0, bf16_exact_calls = 0, bf16_exact_multi_calls = 0;
    uint64_t h2d = 0, d2h = 0, v100_io = 0;             // PCIe bytes of this forward pass (StepStats)
    std::vector<CpuExpertFormat> cpu_fmt;                 // [layer]
    float* h_x = nullptr;                                 // pinned [4096]
    float* h_parts = nullptr;                             // pinned [8][4096]
    // prefetch (decode): the next MoE layer's experts predicted from this layer's input, copied on `cs` while this
    // layer computes (a verify pass: the best of its two tokens per expert)
    cudaStream_t cs = nullptr;
    // one event per prefetch copy (two layers' sets): the next layer waits only up to the last copy it USES (a
    // wrong prediction no longer holds it back); its demand copies wait for the unused ones (slot reuse)
    static constexpr int kPfMax = 64;
    cudaEvent_t pf_cev[2][kPfMax] = {};
    int pf_set = 0, pf_issued = 0;
    std::vector<int16_t> pf_evidx;                        // [slot] its copy's index in pf_cev[pf_set], or -1
    cudaEvent_t pf_last = nullptr;                        // the newest prefetch copy: `s` joins it at the end of a pass
    std::string broken;                                   // a V100 / staging failure: unusable from now on
    bool needs_reset = false, in_pass = false;            // a failed public pass: reset() before the next one
    cudaStream_t ps = nullptr;                            // the prediction's own stream (not on the router's path)
    cudaEvent_t pr_go = nullptr, pr_done = nullptr;
    float* pred_logits = nullptr;                         // device [288]
    float* h_pred = nullptr;                              // pinned [288]
    std::vector<std::vector<float>> bias_host;            // [layer] exp_probs_b on the host
    std::vector<char> pf_flag;                            // [slot] prefetched and not yet used
    std::vector<int32_t> pf_slots;                        // the slots prefetched for the next layer
    cudaEvent_t pf_go = nullptr;                          // on s after a layer's demand copies: cs starts after it
    int pf_n = 0, pf_used = 0;
    int pf_max_t = 3;                                     // decode prefetch in passes of at most this many tokens (knob;
                                                          // 3 vs 2: paired decode +2.4-2.7%, 2026-10-02)
    int next_moe(int il) const { return il + 1 < (int) L.size() && L[(size_t) il + 1].moe ? il + 1 : -1; }

    // ---- W8-COPYADV: the early router (STRATA_GLM_EARLY_PF="<kda copies>,<mla copies>[,<max rank>[,<spin us>]]",
    // unset or 0,0: OFF and nothing below is allocated, captured or run).  Graph decode (T <= 3) only.
    int ea_kda = 0, ea_mla = 0, ea_rank = kExpertsUsed, ea_us = 250;
    bool early_on() const { return ea_kda > 0 || ea_mla > 0; }
    /// GLMNEXT-26 W245 build 6a C2: early-pf runs on a MoE layer only when its kind's budget (ea_kda / ea_mla) is > 0.
    bool early_layer(const Layer& l) const {
        early_pf::Config c;
        c.kda = ea_kda; c.mla = ea_mla; c.rank = ea_rank; c.spin_us = ea_us;
        return early_pf::layer_active(c, l.kda);
    }
    cudaStream_t es = nullptr;                            // the early router's stream inside the prefix graph
    cudaEvent_t ea_fork = nullptr, ea_read = nullptr, ea_join = nullptr;
    cudaEvent_t ea_sub = nullptr;                         // recorded on xs after the early copies (submits them on WDDM)
    cudaEvent_t ea_go = nullptr;                          // recorded on s before the early wait (submits the prefix graph)
    float *ea_x = nullptr, *ea_logits = nullptr, *ea_rw = nullptr;   // device [kDecT][kEmbd], [kDecT][288], [kDecT][8]
    int32_t* ea_ids = nullptr;                            // device [kDecT][8]
    EarlyPacket *h_early = nullptr, *d_early = nullptr;   // mapped
    uint32_t* d_early_seq = nullptr;
    uint32_t early_sequence = 0;
    int32_t ea_cur[kPfMax];                               // this layer's early copies (slots), until its placement
    int ea_cur_n = 0;
    uint64_t ea_layers = 0, ea_seen = 0, ea_late = 0, ea_issued = 0, ea_used = 0, ea_resident = 0, ea_report = 0;
    // W247 build 6b C3 (opt-in STRATA_GLM_BRIDGE_GRAPH=1, needs graphs): MoE finish(il) + prefix(il + 1) as one graph.
    // Counters since open: bridge graphs captured, bridge launches; stderr at reset / close when they changed.
    bool bridge_graph = false;
    uint64_t bridge_graphs = 0, bridge_launches = 0, bridge_reported = 0;
    void bridge_report() noexcept {
        if (!bridge_graph || bridge_launches == bridge_reported) return;
        bridge_reported = bridge_launches;
        std::fprintf(stderr, "glm engine: Build6 bridge_graph: bridge_graphs=%llu bridge_launches=%llu\n",
                     (unsigned long long) bridge_graphs, (unsigned long long) bridge_launches);
    }
    // Opt-in KDA pointer-state-keyed decode graphs (STRATA_GLM_KDA_GRAPH_KEYED=0|1, default OFF).
    // When OFF, slot 0, legacy std::swap rollback, update_kda, and existing logging are unchanged.
    bool kda_graph_keyed = false;
    int kda_buf_count = 1;                                // 1: no MTP, 2: depth-1, 3: depth-2 (fixed at open)
    int kda_slot = 0;                                     // engine-wide canonical KDA slot in [0, kda_buf_count)
    uint64_t kda_graph_updates = 0;                       // SetParams node updates inside update_kda
    uint64_t kda_keyed_captures = 0, kda_keyed_launches = 0, kda_keyed_reported = 0;
    uint64_t count_live_execs(uint64_t* live_kda_out = nullptr) const noexcept {
        uint64_t total = 0, kda_live = 0;
        for (size_t il = 0; il < decode_graphs.size(); ++il) {
            const bool cur_kda = il < L.size() && L[il].kda;
            const bool next_kda = (il + 1) < L.size() && L[il + 1].kda;
            for (const DecodeGraphs& g : decode_graphs[il]) {
                for (const BoundGraph& b : g.prefix_slots) {
                    if (b.seg.exec) { ++total; if (cur_kda) ++kda_live; }
                }
                if (g.experts.exec) ++total;
                if (g.finish.exec) ++total;
                for (const BoundGraph& b : g.bridge_slots) {
                    if (b.seg.exec) { ++total; if (next_kda) ++kda_live; }
                }
            }
        }
        for (const auto& a : mtp_graph) for (const GraphSegment& g : a) if (g.exec) ++total;
        for (const auto& a : mtp_prefix_graph) for (const GraphSegment& g : a) if (g.exec) ++total;
        for (const GraphSegment& g : mtp_tail_graph) if (g.exec) ++total;
        if (live_kda_out) *live_kda_out = kda_live;
        return total;
    }
    void kda_keyed_report(bool force = false) noexcept {
        if (!kda_graph_keyed) return;
        if (!force && kda_keyed_launches == kda_keyed_reported) return;
        kda_keyed_reported = kda_keyed_launches;
        uint64_t live_kda = 0;
        const uint64_t live_total = count_live_execs(&live_kda);
        std::fprintf(stderr,
                     "glm engine: kda_graph_keyed=1 kda_slot=%d kda_bufs=%d kda_graph_updates=%llu "
                     "kda_captures=%llu kda_launches=%llu live_execs=%llu live_kda_execs=%llu\n",
                     kda_slot, kda_buf_count,
                     (unsigned long long) kda_graph_updates,
                     (unsigned long long) kda_keyed_captures,
                     (unsigned long long) kda_keyed_launches,
                     (unsigned long long) live_total,
                     (unsigned long long) live_kda);
    }

    // ---- Build 7c B7-3 (opt-in STRATA_GLM_TOKEN_PF=1|<layers>,<budget>, default OFF):
    // token -> expert prefetch for L3..L{2+layers} issued before L0 on xs during the dense L0..L2 idle PCIe window.
    // OFF: zero host table allocated, zero CUDA events created, zero stderr output.
    token_pf::Config tpf_cfg{};
    token_pf::Table tpf_table;
    token_pf::InflightTracker tpf_tracker;
    cudaEvent_t tpf_go = nullptr;                         // recorded on s after P.R / d_graph_pos H2D -> xs waits
    std::array<cudaEvent_t, token_pf::kMaxLayers> tpf_ev{}; // per target layer (li = il - 3), recorded on xs
    cudaEvent_t tpf_last = nullptr;                       // newest tpf_ev recorded this pass -> s waits at pass end
    int32_t tpf_pass_tok[kDecT] = {};
    int tpf_pass_T = 0;
    uint64_t tpf_reported_rounds = 0, tpf_reported_issued = 0;
    bool tpf_on() const noexcept { return tpf_cfg.enabled; }
    void tpf_clear_inflight() noexcept {
        tpf_tracker.drain_all(ea, bytes_on && broken.empty());
        tpf_last = nullptr;
        tpf_pass_T = 0;
    }
    void tpf_report() noexcept {
        if (!tpf_on()) return;
        if (tpf_tracker.rounds == tpf_reported_rounds && tpf_tracker.issued == tpf_reported_issued) return;
        tpf_reported_rounds = tpf_tracker.rounds;
        tpf_reported_issued = tpf_tracker.issued;
        std::fprintf(stderr,
                     "glm engine: Build7c token_pf: rounds=%llu issued=%llu used=%llu (%.1f%%) wasted=%llu demoted=%llu\n",
                     (unsigned long long) tpf_tracker.rounds, (unsigned long long) tpf_tracker.issued,
                     (unsigned long long) tpf_tracker.used,
                     tpf_tracker.issued ? 100.0 * (double) tpf_tracker.used / (double) tpf_tracker.issued : 0.0,
                     (unsigned long long) tpf_tracker.wasted, (unsigned long long) tpf_tracker.demoted);
    }
    struct TpfGuard {
        Impl& p;
        explicit TpfGuard(Impl& owner) noexcept : p(owner) {}
        ~TpfGuard() noexcept {
            if (!p.tpf_tracker.has_inflight()) return;
            bool xs_ok = true;
            if (p.xs && cudaStreamSynchronize(p.xs) != cudaSuccess) {
                xs_ok = false;
                if (!p.cleanup_error) p.cleanup_error = "CUDA failure draining token-pf stream";
            }
            p.tpf_tracker.drain_all(p.ea, xs_ok && p.bytes_on && p.broken.empty());
            p.tpf_last = nullptr;
            p.tpf_pass_T = 0;
        }
        TpfGuard(const TpfGuard&) = delete;
        TpfGuard& operator=(const TpfGuard&) = delete;
    };

    // PublicGuard calls this only after nullable / wants_admission checks.
    void transfer_admit(telemetry::AdmissionGate& gate, int n) {
        uint32_t violations = 0;
        if (opt.prefetch != 0) violations |= telemetry::config::decode_prefetch;
        if (opt.cpu_threads != 0) violations |= telemetry::config::cpu_threads;
        if (opt.v100_experts != 0) violations |= telemetry::config::v100;
        if (opt.mtp) violations |= telemetry::config::mtp;
        if (opt.layer_major_prefill || opt.layer_major_overlap) violations |= telemetry::config::layer_major;
        if (!opt.arena || !opt.lru_cache) violations |= telemetry::config::not_arena_lru;
        if (sparsion::getenv_prefixed("STRATA_GLM_MLA_CAPTURE_FILE")) violations |= telemetry::config::mla_capture;
        if (opt.kda_value_split) violations |= telemetry::config::kda_value_split;
        if (opt.mla_head_batch) violations |= telemetry::config::mla_head_batch;
        if (stage_bufs < 1 || stage_bufs > 8) violations |= telemetry::config::stage_buffers;
        if (opt.mtp_prompt_cache_only) violations |= telemetry::config::mtp_prompt_cache_only;
        if (opt.mtp_last_row_ffn) violations |= telemetry::config::mtp_last_row_ffn;
        if (vision_sequence || prompt_images) violations |= telemetry::config::not_text_prompt;
        if (pos != 0) violations |= telemetry::config::not_fresh;
        if (opt.max_batch <= 0 || Tm <= 0 || !model) violations |= telemetry::config::other;
        if (gate.reject(violations)) return;
        uint32_t shape = 0;
        if (sparsion::getenv_prefixed("STRATA_GLM_NO_STAGING")) shape |= telemetry::shape::no_staging_env;
        if (no_bpf) shape |= telemetry::shape::no_batch_prefetch;
        if (!copier) shape |= telemetry::shape::copier_absent;
        if (!ss) shape |= telemetry::shape::ss_absent;
        if (opt.prompt_trace) shape |= telemetry::shape::prompt_trace;
        if (sparsion::getenv_prefixed("STRATA_GLM_MLA_CAPTURE_UNTIMED")) shape |= telemetry::shape::mla_untimed_env;
        if (sparsion::getenv_prefixed("STRATA_GLM_MLA_CAPTURE_ROLE")) shape |= telemetry::shape::mla_role_env;
        if (Tm < bpf_t) shape |= telemetry::shape::tm_below_prefetch;
        if (L.empty() || L.size() > telemetry::max_layers || n_slots <= 0 || uint32_t(n_slots) > telemetry::max_slots
            || slot_of.size() != L.size() || pool_key.size() != size_t(n_slots)) {
            gate.fail(telemetry::Reason::BadLayout); return;
        }
        std::unique_ptr<telemetry::EngineAdmissionTables> tables(new (std::nothrow) telemetry::EngineAdmissionTables);
        if (!tables) { gate.fail(); return; }
        tables->mapping.fill(-1); tables->inverse.fill(-1);
        for (size_t il = 0; il < L.size(); ++il) {
            if (slot_of[il].size() != size_t(kExperts)) { gate.fail(telemetry::Reason::BadLayout); return; }
            for (int e = 0; e < kExperts; ++e)
                tables->mapping[il * kExperts + size_t(e)] = slot_of[il][size_t(e)];
            if (!L[il].moe) continue;
            if (!opt.arena->has(int(il))) { gate.fail(telemetry::Reason::BadLayout); return; }
            const auto& al = opt.arena->layer(int(il));
            const auto* rg = model->expert_role(int(il), Role::gate);
            const auto* ru = model->expert_role(int(il), Role::up);
            const auto* rd = model->expert_role(int(il), Role::down);
            if (!rg || !ru || !rd || al.index.size() != size_t(kExperts) || al.n_pinned < 0) {
                gate.fail(telemetry::Reason::BadLayout); return;
            }
            // Independent model slice bytes: never reverse-derive bytes from arena offsets.
            tables->layer[il] = {rg->slice_bytes, ru->slice_bytes, rd->slice_bytes, al.up_off, al.down_off, al.blob, true};
            tables->pin[il] = uint32_t(al.n_pinned);
            for (int e = 0; e < kExperts; ++e) {
                const size_t key = il * kExperts + size_t(e);
                tables->order[key] = al.index[size_t(e)];
            }
        }
        for (int32_t sl = 0; sl < n_slots; ++sl) {
            const int64_t key = pool_key[size_t(sl)];
            if (key == -1) continue;
            if (key < 0 || uint64_t(key / 1024) >= L.size() || key % 1024 >= kExperts) {
                gate.fail(telemetry::Reason::BadLayout); return;
            }
            tables->inverse[size_t(sl)] = int32_t((key / 1024) * kExperts + key % 1024);
        }
        telemetry::ArenaInput arena{tables->layer.data(), tables->order.data(), tables->pin.data(),
            tables->mapping.data(), tables->inverse.data(), uint32_t(L.size()), uint32_t(kExperts), uint32_t(n_slots),
            uint64_t(L.size()) * kExperts, uint64_t(L.size()) * kExperts, pool_blob};
        gate.admit(n > 0 ? uint64_t(n) : 0, uint64_t(Tm), arena, shape);
    }

    // Prepare bookkeeping before CUDA allocation; grow geometrically with checked arithmetic.
    template <class T> static void reserve_append(std::vector<T>& values) {
        if (values.size() < values.capacity()) return;
        const size_t limit = values.max_size();
        if (values.size() >= limit)
            throw std::length_error("glm engine: device allocation bookkeeping capacity exceeded");
        const size_t needed = values.size() + 1;
        const size_t current = values.capacity();
        const size_t grown = current > limit - current ? limit : current * 2;
        values.reserve(std::max(needed, grown));
    }

    DsaRawLayout raw_layout{0, false, "uninitialized"};
    // KV cache quantization (opt.kv_cache_quant, default 0 = fp16): the latent row stride of every MLA cache, and for
    // q8 / q4 a device staging buffer of kKvqStageRows F16 rows (import_prefix / export_prefix convert through it).
    static constexpr int64_t kKvqStageRows = 4096;   // 4 MiB
    int kvq_mode = 0;
    int64_t lat_row = int64_t(kLatent) * 2;
    uint16_t* kvq_stage = nullptr;
    uint64_t kvq_saved = 0;
    // DSA allocation totals include trunk and optional NextN, excluding unrelated scratch/weights.
    void log_dsa_memory(const char* phase) {
        uint64_t raw = 0, full_raw = 0, other = 0, layers = 0;
        auto count = [&](DsaCache c) {
            if (!c.key) return;
            ++layers;
            raw += uint64_t(dsa_raw_capacity(c)) * kIdxDim * sizeof(uint16_t) * 2;
            full_raw += uint64_t(c.cap) * kIdxDim * sizeof(uint16_t) * 2;
            other += uint64_t(c.cap) * uint64_t(lat_row) + uint64_t(c.cap) * (kIdxDim / kPool) * sizeof(uint16_t);
        };
        for (const auto& l : L) if (!l.kda) count(l.cache);
        if (has_mtp) count(mtp.cache);
        size_t free = 0, total = 0;
        const auto rc = cudaMemGetInfo(&free, &total);
        std::fprintf(stderr, "glm S5 memory: phase=%s layers=%llu raw_bytes=%llu dsa_total_bytes=%llu "
                     "dsa_full_bytes=%llu saved_bytes=%llu cuda_free_bytes=%llu cuda_total_bytes=%llu cuda_status=%d\n",
                     phase, (unsigned long long)layers, (unsigned long long)raw,
                     (unsigned long long)(raw + other), (unsigned long long)(full_raw + other),
                     (unsigned long long)(full_raw - raw), (unsigned long long)free,
                     (unsigned long long)total, int(rc));
    }
    template <class T> T* dalloc(size_t n, std::string& err) {
        reserve_append(allocs);
        void* d = nullptr;
        if (cudaMalloc(&d, std::max<size_t>(1, n) * sizeof(T)) != cudaSuccess) { err = "cudaMalloc failed"; return nullptr; }
        cudaMemset(d, 0, std::max<size_t>(1, n) * sizeof(T));
        allocs.push_back(d);
        return (T*) d;
    }

    std::vector<std::filesystem::path> shard_path;
    bool read(int sh, uint64_t off, uint64_t n, void* dst, std::string& err) {
        // big reads unbuffered on several threads (through the file cache a cold start read the dense / NextN weights at
        // ~70 MB/s: startup 226 s instead of ~100 s)
        if (n >= (1u << 20) && (size_t) sh < shard_path.size()) return read_unbuffered(shard_path[(size_t) sh], off, n, dst, err);
        auto& f = shard[(size_t) sh];
        f.clear();
        f.seekg((std::streamoff) off);
        f.read((char*) dst, (std::streamsize) n);
        if ((uint64_t) f.gcount() != n) { err = "short read from shard " + std::to_string(sh); return false; }
        return true;
    }

    bool upload(const TensorRef& r, DevW& w, std::string& err) {
        std::vector<uint8_t> h(r.bytes);
        if (!read(r.shard, r.offset, r.bytes, h.data(), err)) return false;
        int type = r.type;
        if (type == kTypeQ8_0 && strata::glm::q8_0_loads_as_bf16(r.name)) {
            // GLM53FLASH-87: a control matrix stored as Q8_0 (huihui files) -> the BF16 the kernels read.  d * q is
            // exact in f32 (11-bit d times 8-bit q); then f32 -> BF16 round to nearest even.  BF16 files skip this.
            const uint64_t n = (uint64_t) r.ne[0] * r.ne[1] * r.ne[2] * r.ne[3];
            if (n % 32 || r.bytes != n / 32 * 34) { err = "glm engine: bad Q8_0 control tensor " + r.name; return false; }
            // the original bytes are gone after the expansion: their scales' finiteness, found by the expansion's own
            // pass, is recorded here (a NaN / Inf d is the only case where another Q8_0 -> BF16 could round
            // differently); the load itself goes on
            std::vector<uint8_t> b(n * 2);
            w.bf16_from_q8 = true;
            w.bf16_from_q8_verified = strata::glm::q8_0_to_bf16(h.data(), n, reinterpret_cast<uint16_t*>(b.data()));
            h.swap(b);
            type = kTypeBF16;
            ++q8_bf16_tensors;
        }
        reserve_append(allocs);
        ECK(cudaMalloc(&w.p, h.size()));
        allocs.push_back(w.p);
        ECK(cudaMemcpy(w.p, h.data(), h.size(), cudaMemcpyHostToDevice));
        w.type = type;
        w.ne0 = r.ne[0]; w.ne1 = r.ne[1]; w.ne2 = r.ne[2]; w.ne3 = r.ne[3];
        w.bytes = uint64_t(h.size());
        return true;
    }

    /// y[T][n_out] = W x[T][n_in] for a 2-D weight of any type the trunk uses.  The K / legacy quants go through
    /// Strata's native MMVQ, which takes at most 8 columns per call; the i-quants' MMVQ takes any number.
    bool matvec(const DevW& W, const float* x, float* y, std::string& err, int T = 1) {
        const int n_in = (int) W.ne0, n_out = (int) W.ne1;
        if (prefill_dense_mmq && dense_prompt_scope && T > 8 && W.ne2 == 1 && PrefillDenseMmq::supports_k(W.ne0) &&
            (W.type == kTypeQ6_K || W.type == kTypeQ8_0 || W.type == kTypeQ5_K)) {
            std::vector<float> reference;
            if (prefill_dense_mmq_validate) {
                if (W.type == kTypeQ5_K) {
                    // Native GEMM does not support Q5_K. Use the decode reference,
                    // including a partial last chunk, without changing the old types.
                    for (int c0 = 0; c0 < T; c0 += 8) {
                        const int nc = std::min(8, T - c0);
                        K::native_q5_k_f32(W.p, x + size_t(c0) * n_in, q8,
                                          y + size_t(c0) * n_out, n_in, n_out, nc, s);
                    }
                } else {
                    K::native_gemm_quantize_q8_1(x, q8, n_in, T, s);
                    K::native_gemm_q8_1_dispatch(W.type, W.p, q8, y, n_in, n_out, T, s, native_dense_tc.available);
                }
                reference.resize(size_t(T) * n_out);
                ECK(cudaMemcpyAsync(reference.data(), y, reference.size()*sizeof(float), cudaMemcpyDeviceToHost, s));
                ECK(cudaStreamSynchronize(s));
            }
            if (!dense_mmq) dense_mmq = std::make_unique<PrefillDenseMmq>();
            dense_mmq->run(W.type, W.p, x, y, n_in, n_out, T, s);
            if (prefill_dense_mmq_validate) {
                std::vector<float> actual(reference.size());
                ECK(cudaMemcpyAsync(actual.data(), y, actual.size()*sizeof(float), cudaMemcpyDeviceToHost, s));
                ECK(cudaStreamSynchronize(s));
                double absmax=0, diff2=0, ref2=0, act2=0, dot=0;
                bool finite=true;
                for (size_t i=0;i<actual.size();++i) {
                    const double a=actual[i], b=reference[i], d=a-b;
                    finite=finite && std::isfinite(a) && std::isfinite(b);
                    absmax=std::max(absmax,std::abs(d));diff2+=d*d;ref2+=b*b;act2+=a*a;dot+=a*b;
                }
                const double rel=ref2>0 ? std::sqrt(diff2/ref2) : (diff2==0 ? 0 : INFINITY);
                const double cos=ref2>0 && act2>0 ? dot/std::sqrt(ref2*act2) : (ref2==act2 ? 1 : 0);
                int layer=-1;std::string name="unknown";
                for (size_t il=0;il<L.size();++il) for (const auto& item:L[il].t)
                    if (&item.second==&W) {layer=int(il);name=item.first;}
                for (const auto& item:mtp.t) if (&item.second==&W) {layer=int(L.size());name=item.first;}
                if (&W==&output) name="output.weight";
                std::fprintf(stderr,"glm dense MMQ validate: layer=%d tensor=%s type=%d K=%d M=%d T=%d max_abs=%.9g rel_l2=%.9g cosine=%.12g finite=%d\n",
                             layer,name.c_str(),W.type,n_in,n_out,T,absmax,rel,cos,int(finite));
                if (!finite || rel>0.1 || cos<0.99) {err="dense MMQ diagnostic discrepancy";return false;}
            }
            return true;
        }
        if (T > 8 && K::native_gemm_supported(W.type)) {          // a prompt chunk: tensor-core GEMM or 8-col MMVQ
            K::native_gemm_quantize_q8_1(x, q8, n_in, T, s);
            K::native_gemm_q8_1_dispatch(W.type, W.p, q8, y, n_in, n_out, T, s, native_dense_tc.available);
            return true;
        }
        switch (W.type) {
            case kTypeBF16:
                if (opt.bf16_gemv_exact_batch && bf16_exact_supported && T>kDecT && T<=2048 && !snap) {
                    try { gemv_bf16_exact_batch((const uint16_t*)W.p,x,y,n_out,n_in,T,s); ++bf16_exact_calls; }
                    catch(const std::exception& e) { if(broken.empty())broken=std::string("BF16 exact failure: ")+e.what();unusable(err);return false; }
                } else gemv_bf16((const uint16_t*)W.p,x,y,n_out,n_in,T,s);
                return true;
            case kTypeF32:  gemv_f32((const float*) W.p, x, y, n_out, n_in, T, 1.0f, s); return true;
            case kTypeQ6_K: case kTypeQ8_0: case kTypeQ3_K: case kTypeQ4_K: case kTypeQ5_K:
                for (int c0 = 0; c0 < T; c0 += 8) {
                    const int nc = std::min(8, T - c0);
                    const float* xc = x + (size_t) c0 * n_in;
                    float* yc = y + (size_t) c0 * n_out;
                    switch (W.type) {
                        case kTypeQ6_K: K::native_q6_k_f32(W.p, xc, q8, yc, n_in, n_out, nc, s); break;
                        case kTypeQ8_0: K::native_q8_0_f32(W.p, xc, q8, yc, n_in, n_out, nc, s); break;
                        case kTypeQ3_K: K::native_q3_k_f32(W.p, xc, q8, yc, n_in, n_out, nc, s); break;
                        case kTypeQ5_K: K::native_q5_k_f32(W.p, xc, q8, yc, n_in, n_out, nc, s); break;
                        default:        K::native_q4_k_f32(W.p, xc, q8, yc, n_in, n_out, nc, s); break;
                    }
                }
                return true;
            default:
                if (!K::iq_supported(W.type)) { err = "no matvec for ggml type " + std::to_string(W.type); return false; }
                K::quantize_q8_1_rows(x, T, n_in, q8, s);
                K::iq_mmvq(W.type, W.p, q8, y, n_in, n_out, T, s);
                return true;
        }
    }

    /// The routed expert (il, e) in a device slot, reading it from the shards on a miss.
    bool expert(int il, int e, DevW& gate, DevW& up, DevW& down, int& loads, std::string& err) {

        if (disk_cache_invalid) {

            // Rebuild list nodes outside cleanup; retain the registered device allocations.

            lru.clear();

            slot_key.assign(slots.size(), -1);

            for (int sl = (int) slots.size() - 1; sl >= 0; --sl) lru.push_front(sl);

            disk_cache_invalid = false;

        }

        const int64_t key = (int64_t) il * 1024 + e;
        const ExpertRole* rg = model->expert_role(il, Role::gate);
        const ExpertRole* ru = model->expert_role(il, Role::up);
        const ExpertRole* rd = model->expert_role(il, Role::down);
        int slot;
        auto it = where.find(key);
        if (it != where.end()) {
            slot = it->second.first;
            lru.erase(it->second.second);
        } else {
            slot = lru.empty() ? -1 : lru.back();
            if ((int) slots.size() < opt.expert_slots) {
                reserve_append(allocs);
                reserve_append(slots);
                reserve_append(slot_key);
                Slot sl;
                ECK(cudaMalloc(&sl.p, slot_bytes));
                allocs.push_back(sl.p);
                slots.push_back(sl);
                slot_key.push_back(-1);
                slot = (int) slots.size() - 1;
            } else {
                lru.pop_back();
                where.erase(slot_key[(size_t) slot]);
            }
            uint64_t at = 0;
            for (Role r : {Role::gate, Role::up, Role::down}) {
                const Slice sl = model->expert_slice(il, r, e);
                if (!read(sl.shard, sl.offset, sl.bytes, staging.data() + at, err)) return false;
                at += sl.bytes;
            }
            ECK(cudaMemcpyAsync(slots[(size_t) slot].p, staging.data(), at, cudaMemcpyHostToDevice, s));
            ECK(cudaStreamSynchronize(s));                    // `staging` is reused by the next load
            slot_key[(size_t) slot] = key;
            ++loads;
        }
        lru.push_front(slot);
        where[key] = {slot, lru.begin()};
        uint8_t* base = slots[(size_t) slot].p;
        gate = DevW{base, rg->type, kEmbd, kFfExpert};
        up = DevW{base + rg->slice_bytes, ru->type, kEmbd, kFfExpert};
        down = DevW{base + rg->slice_bytes + ru->slice_bytes, rd->type, kFfExpert, kEmbd};
        return true;
    }

    // ---- the VRAM expert cache: one pool of equal slots (the largest blob) shared by every MoE layer, in LRU order.
    // A miss sent over PCIe is copied into the least recently used slot and stays cached (with lru_cache); the pool is
    // warm-started from the profile's highest-ranked (layer, expert) pairs.
    uint8_t* slot_ptr(int32_t sl) const {
        if (bytes_on) {
            const auto& a = ea.entry((uint32_t) sl);
            return seg_base[a.range.segment] + a.range.offset;
        }
        if (sl < n_base) return pool + (uint64_t) sl * pool_blob;
        const int32_t k = sl - n_base;
        return pool2[(size_t) (k / kGrowChunk)] + (uint64_t) (k % kGrowChunk) * pool_blob;
    }
    // ---- filling the 5090 (STRATA_GLM_5090_FILL_MIB=<margin>, like the V100 fill): after everything else is allocated,
    // a second region of slots takes the VRAM left minus the margin (the display and other processes share the 5090
    // under WDDM), warmed with the next-ranked experts at the cold end.  n_usable (knob cache_slots) limits the slots in
    // use, for paired A/Bs.
    static constexpr int32_t kGrowChunk = 32;             // slots per allocation (~350 MiB: WDDM refuses big ones)
    std::vector<uint8_t*> pool2;
    int32_t n_base = 0, n_usable = 0;
    std::vector<std::pair<int, int>> warm_rank;           // the profile ranking after the V100's part
    size_t warm_next = 0;                                 // its first pair not warmed yet
    bool grow_cache(uint64_t margin, std::string& err) {
        size_t fr = 0, tot = 0;
        ECK(cudaMemGetInfo(&fr, &tot));
        int moe_n = 0;
        for (const Layer& l : L) moe_n += l.moe ? 1 : 0;
        if (fr <= margin) return true;
        const int32_t want = (int32_t) std::min<uint64_t>((fr - margin) / pool_blob, (uint64_t) moe_n * kExperts - n_slots);
        int32_t extra = 0;
        while (extra + kGrowChunk <= want) {              // whole chunks, while they fit
            uint8_t* c = nullptr;
            if (cudaMalloc(&c, (uint64_t) kGrowChunk * pool_blob) != cudaSuccess) { cudaGetLastError(); break; }
            allocs.push_back(c);
            pool2.push_back(c);
            extra += kGrowChunk;
        }
        if (extra <= 0) return true;
        const int32_t n0 = n_slots;
        n_slots += extra;
        pool_key.resize((size_t) n_slots, -1);
        lru_prev.resize((size_t) n_slots, -1);
        lru_next.resize((size_t) n_slots, -1);
        if (!pf_flag.empty()) { pf_flag.resize((size_t) n_slots, 0); pf_evidx.resize((size_t) n_slots, -1); }
        const ExpertArena& A = *opt.arena;
        int32_t sl = n0, warmed = 0;
        if (bytes_on) {                                   // a segment per chunk, warmed at the cold end
            for (size_t c = pool2.size() - (size_t) (extra / kGrowChunk); c < pool2.size(); ++c) {
                ea.add_segment((uint64_t) kGrowChunk * pool_blob);
                seg_base.push_back(pool2[c]);
            }
            n_usable = n_slots;
            if (!byte_warm(warmed, err)) return false;
            ECK(cudaMemGetInfo(&fr, &tot));
            std::fprintf(stderr, "glm engine: VRAM expert cache grown by %.2f GiB (%d experts warmed) to %.2f GiB, %zu "
                         "experts; %.2f GiB of VRAM left\n", (double) extra * pool_blob / 1073741824.0, warmed,
                         (double) n_slots * pool_blob / 1073741824.0, ea.stats().live, fr / 1073741824.0);
            return true;
        }
        for (; warm_next < warm_rank.size() && sl < n_slots; ++warm_next) {
            const auto [il, e] = warm_rank[warm_next];
            if (slot_of[(size_t) il][(size_t) e] >= 0) continue;
            pool_key[(size_t) sl] = (int64_t) il * 1024 + e;
            slot_of[(size_t) il][(size_t) e] = sl;
            ECK(cudaMemcpy(slot_ptr(sl), A.blob(il, e), A.layer(il).blob, cudaMemcpyHostToDevice));
            ++sl;
            ++warmed;
        }
        for (int32_t k = n0; k < n_slots; ++k) lru_demote_new(k);   // the cold end, warmed ones first
        n_usable = n_slots;
        ECK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "glm engine: VRAM expert cache grown by %d slots (%.2f GiB, %d warmed) to %d = %.2f GiB; "
                     "%.2f GiB of VRAM left\n", extra, (double) extra * pool_blob / 1073741824.0, warmed, n_slots,
                     (double) n_slots * pool_blob / 1073741824.0, fr / 1073741824.0);
        return true;
    }
    /// A slot not linked yet, appended at the cold end of the LRU.
    void lru_demote_new(int32_t sl) {
        lru_prev[(size_t) sl] = lru_tail;
        lru_next[(size_t) sl] = -1;
        if (lru_tail >= 0) lru_next[(size_t) lru_tail] = sl; else lru_head = sl;
        lru_tail = sl;
    }
    /// Only the first n slots in use (between passes): the others are emptied and unlinked; raising it links them back
    /// at the cold end, empty.
    void set_usable(int32_t n) {
        n = std::clamp<int32_t>(n, 2 * kExperts + 2 * kExpertsUsed, n_slots);
        if (bytes_on) {                                   // the same bytes: a usable prefix of the segments, in order
            uint64_t left = (uint64_t) n * pool_blob;
            for (uint32_t sg = 0; sg < (uint32_t) ea.segment_count(); ++sg) {
                const uint64_t want = std::min(left, ea.segment_bytes(sg));
                left -= want;
                byte_admit(ea.set_segment_usable(sg, want));
            }
            n_usable = n;
            return;
        }
        for (int32_t sl = n; sl < n_usable; ++sl) {
            const int64_t old = pool_key[(size_t) sl];
            if (old >= 0) slot_of[(size_t) (old / 1024)][(size_t) (old % 1024)] = -1;
            pool_key[(size_t) sl] = -1;
            lru_unlink(sl);
            if ((size_t) sl < pf_flag.size()) { pf_flag[(size_t) sl] = 0; pf_evidx[(size_t) sl] = -1; }   // W-2
        }
        for (int32_t sl = n_usable; sl < n; ++sl) lru_demote_new(sl);
        n_usable = n;
        sweep_cursor = 0;
    }
    void lru_unlink(int32_t sl) {
        const int32_t p = lru_prev[(size_t) sl], n = lru_next[(size_t) sl];
        if (p >= 0) lru_next[(size_t) p] = n; else lru_head = n;
        if (n >= 0) lru_prev[(size_t) n] = p; else lru_tail = p;
    }
    void lru_front(int32_t sl) {
        lru_prev[(size_t) sl] = -1;
        lru_next[(size_t) sl] = lru_head;
        if (lru_head >= 0) lru_prev[(size_t) lru_head] = sl;
        lru_head = sl;
        if (lru_tail < 0) lru_tail = sl;
    }
    /// count_use (W226 M1): a genuine decode use, counted by aged_lfu only while heat_on (a decode pass / a draft)
    void lru_touch(int32_t sl, bool count_use = true) {
        if (bytes_on) { ea.touch(ea.entry((uint32_t) sl).handle, count_use && heat_on); return; }
        lru_unlink(sl);
        lru_front(sl);
    }
    /// Least recently used, keeping its expert (a prefetched expert its layer did not select goes first).
    void lru_demote(int32_t sl) {
        if (bytes_on) { ea.demote(ea.entry((uint32_t) sl).handle); return; }
        lru_unlink(sl);
        lru_prev[(size_t) sl] = lru_tail;
        lru_next[(size_t) sl] = -1;
        if (lru_tail >= 0) lru_next[(size_t) lru_tail] = sl; else lru_head = sl;
        lru_tail = sl;
    }
    // A prompt pass sweeps every layer in order, so LRU is the wrong victim order there: it evicts the cached experts of
    // the layers still ahead (the warm decode set) and copies them again later.  While sweep_cur >= 0 (the layer being
    // computed), a take prefers a free slot or one of a finished layer (< sweep_cur), else the farthest layer ahead
    // (Belady for a sweep, Task P #5: ~4.8 GB fewer prompt copies in Codex's replay).  Slots of sweep_cur and of the
    // layer being filled are never chosen here; readers of a reused slot are ordered as for the LRU (`go`, stream order).
    int sweep_cur = -1;
    int32_t sweep_cursor = 0;
    int32_t sweep_victim(int il) {
        for (int32_t k = 0; k < n_usable; ++k) {
            const int32_t sl = (sweep_cursor + k) % n_usable;
            const int64_t key = pool_key[(size_t) sl];
            if (key < 0 || key / 1024 < sweep_cur) { sweep_cursor = sl; return sl; }
        }
        int32_t best = -1;
        int64_t ahead = std::max<int64_t>(il, sweep_cur);
        for (int32_t sl = 0; sl < n_usable; ++sl) {
            const int64_t layer = pool_key[(size_t) sl] / 1024;
            if (layer > ahead) { ahead = layer; best = sl; }
        }
        return best;                                      // -1: none ahead either - the LRU's
    }
    /// Evicts the least recently used slot (in a prompt pass: sweep_victim's) and gives it to (il, e); the caller fills it.
    /// -1 only with the byte cache (no range could be made: the caller fails the pass).
    /// count_use (W226 M2): true only for a decode demand miss
    int32_t lru_take(int il, int e, int also = -1, bool count_use = false) {
        if (bytes_on) {
            set_policy(il, count_use);
            // W226 M3: `also` (the layer being computed) is protected in every non-sweep mode (lru and aged_lfu)
            if (also >= 0 && ea_policy.mode != ExpertAllocator::Mode::prompt_sweep) ea_policy.protect_layers.push_back(also);
            const auto r = ea.reserve({{il, e}, opt.arena->layer(il).blob}, ea_policy);
            if (!r) return -1;
            byte_admit(r);
            return (int32_t) r.reservations[0].allocation.handle.index;
        }
        int32_t sl = lru_tail;
        if (sweep_cur >= 0)
            if (const int32_t v = sweep_victim(il); v >= 0) sl = v;
        return lru_take_slot(sl, il, e);
    }
    int32_t lru_take_slot(int32_t sl, int il, int e) {
        const int64_t old = pool_key[(size_t) sl];
        STRATA_TRANSFER_WORK(*this, strata_w_.prepare_owner(uint32_t(sl), old >= 0,
            uint32_t(old >= 0 ? old / 1024 : 0), uint32_t(old >= 0 ? old % 1024 : 0)));
        if (old >= 0) slot_of[(size_t) (old / 1024)][(size_t) (old % 1024)] = -1;
        pool_key[(size_t) sl] = (int64_t) il * 1024 + e;
        slot_of[(size_t) il][(size_t) e] = sl;
        if ((size_t) sl < pf_flag.size()) pf_flag[(size_t) sl] = 0;
        lru_touch(sl);
        return sl;
    }

    // ---- the byte cache (EngineOptions::byte_cache, knob "cache_layout"): the same VRAM - the base pool and the fill
    // chunks, one allocator segment each - holds every expert in a range of its own size (Codex Task U's ExpertAllocator)
    // instead of a slot of the largest blob.  A slot id is then the allocator's entry index.  The slots' rules stay:
    // decode evicts the least recently used outside the current layer (earlier readers are done: router_wait), a prompt
    // sweep a finished layer or the farthest ahead (copies follow their `go` point on s), a V100 temporary is handed
    // back after the next layer's reservation.  A reservation is READY at once and keeps no hold, as a taken slot was.
    // Decode prefetch: its per-slot flags are indexed by entry index (pf_fit, cleared when an index is evicted or reused)
    // and a prefetch take protects the layer being computed as well as the next one.
    bool bytes_on = false;
    ExpertAllocator ea;
    std::vector<uint8_t*> seg_base;                       // allocator segment -> its device memory
    ExpertAllocator::Policy ea_policy;                    // reused per take (its protect list)
    void set_policy(int il, bool count_use = false) {
        ea_policy.protect_layers.clear();
        if (sweep_cur >= 0) {                             // protects sweep_cur and sweep_cur + 1
            ea_policy.mode = ExpertAllocator::Mode::prompt_sweep;
            ea_policy.current_layer = sweep_cur;
            ea_policy.count_use = false;
        } else {
            ea_policy.mode = decode_alloc_mode();
            ea_policy.current_layer = -1;
            ea_policy.protect_layers.push_back(il);
            ea_policy.count_use = count_use && heat_on;
        }
    }
    // ---- GLMNEXT-26 W226 candidate D (opt-in --cache-policy aged_lfu): heat_on is true only inside a decode pass
    // (pass() with T <= kDecT) and a drafting mtp_forward (want); only then a take uses aged_lfu and a use counts.
    // Everything else (prompts, warm, batch prefetch, catch-up rows) keeps the LRU rules and adds no heat.
    int cache_policy = 0, cache_policy_default = 0;       // 0 lru, 1 aged_lfu (knob "cache_policy"; "defaults")
    double cache_decay = 0.90;
    bool cache_two_speed = false;                         // Build 7b (STRATA_GLM_CACHE_TWO_SPEED, default OFF)
    double cache_decay_fast = 0.75;
    double cache_decay_slow = 0.98;
    double cache_alpha = 0.30;
    bool heat_on = false;
    struct HeatScope {
        Impl& p;
        bool prev;
        HeatScope(Impl& owner, bool on) : p(owner), prev(owner.heat_on) { p.heat_on = on; }
        ~HeatScope() { p.heat_on = prev; }
        HeatScope(const HeatScope&) = delete;
        HeatScope& operator=(const HeatScope&) = delete;
    };
    ExpertAllocator::Mode decode_alloc_mode() const noexcept {
        return heat_on && cache_policy == 1 && ea.aged_lfu_enabled() ? ExpertAllocator::Mode::aged_lfu
                                                                     : ExpertAllocator::Mode::lru;
    }
    /// The allocator's aged_lfu state to cache_policy: a fresh allocator (fill / rebuild) or a knob switch.  S1: built
    /// from the live entries, never through rebuild_cache (the W14 elastic segments stay).  S5: keys up to slot_of's rows.
    void apply_aged_lfu_config() {
        if (!bytes_on) return;
        ExpertAllocator::AgedLfuConfig c;
        c.enabled = cache_policy == 1;
        c.decay = cache_decay;
        c.max_layers = (int32_t) slot_of.size();
        c.max_experts = kExperts;
        c.two_speed = cache_two_speed;
        c.decay_fast = cache_decay_fast;
        c.decay_slow = cache_decay_slow;
        c.alpha = cache_alpha;
        const auto& now = ea.aged_lfu_config();
        if (c.enabled == now.enabled && (!c.enabled || (now.decay == c.decay && now.max_layers == c.max_layers &&
                                                        now.max_experts == c.max_experts &&
                                                        now.two_speed == c.two_speed &&
                                                        (!c.two_speed || (now.decay_fast == c.decay_fast &&
                                                                          now.decay_slow == c.decay_slow &&
                                                                          now.alpha == c.alpha)))))
            return;                                       // unchanged: keep the history
        ea.configure_aged_lfu(c);
        aged_reported = 0;                                // W229 H2 (W227 Should #1): the new counters report afresh
    }
    /// W226 S2: one NextN call's misses share one pass over the protected NextN entries at the heap's root (a no-op
    /// unless aged_lfu is enabled; the lru path is untouched)
    struct DeferSkips {
        ExpertAllocator& a;
        explicit DeferSkips(ExpertAllocator& owner) : a(owner) { a.begin_deferred_skips(); }
        ~DeferSkips() { a.end_deferred_skips(); }
        DeferSkips(const DeferSkips&) = delete;
        DeferSkips& operator=(const DeferSkips&) = delete;
    };
    uint64_t aged_reported = 0;
    // GLMNEXT-26 W234 Part 3a (opt-in): serve's new-prompt heat reset (Engine::reset_heat_new_prompt)
    bool aged_reset_new_prompt = false;
    uint64_t aged_heat_resets = 0, aged_resets_reported = 0;
    bool reset_heat_new_prompt() noexcept {
        if (!aged_reset_new_prompt || !bytes_on || !broken.empty() || !ea.aged_lfu_enabled()) return false;
        ea.reset_heat();
        ++aged_heat_resets;
        return true;
    }
    void aged_lfu_report() noexcept {                     // S3 (aged_lfu only): evictions per miss, restored victims
        const bool resets_new = aged_reset_new_prompt && aged_heat_resets != aged_resets_reported;   // W234 (ON only)
        if (!bytes_on || !ea.aged_lfu_enabled() || !ea.aged_lfu_evict_misses() ||
            (ea.aged_lfu_evict_misses() == aged_reported && !resets_new))
            return;
        aged_reported = ea.aged_lfu_evict_misses();
        std::fprintf(stderr, "glm engine: aged_lfu: evict_misses=%llu evictions=%llu evicted_per_miss=%.3f restored=%llu",
                     (unsigned long long) ea.aged_lfu_evict_misses(), (unsigned long long) ea.aged_lfu_evictions(),
                     double(ea.aged_lfu_evictions()) / double(ea.aged_lfu_evict_misses()),
                     (unsigned long long) ea.aged_lfu_restored_victims());
        if (aged_reset_new_prompt) {                      // W234 Part 3a (ON only)
            aged_resets_reported = aged_heat_resets;
            std::fprintf(stderr, " heat_resets=%llu", (unsigned long long) aged_heat_resets);
        }
        std::fputc('\n', stderr);
    }
    /// Forgets the decode prefetch's inventory (after the streams were drained: no copy of it is in flight).  A failed
    /// pass can leave a prefetched set unprocessed; reset() and a layout rebuild must not carry its indices into the
    /// next layout or past a shrink (Codex W-1 / W-2).
    void pf_clear() {
        pf_slots.clear();
        std::fill(pf_flag.begin(), pf_flag.end(), 0);
        std::fill(pf_evidx.begin(), pf_evidx.end(), (int16_t) -1);
        pf_issued = 0;
        pf_last = nullptr;
        ea_cur_n = 0;   // W245 C2 (W244 M5): a failed pass's early copies must not reach a later layer's hit check
        tpf_clear_inflight();   // Build 7c B7-3: xs is already drained; release any remaining token-pf holds
    }
    /// The decode prefetch's per-slot flags cover entry index sl (the byte cache's indices outgrow n_slots).
    void pf_fit(int32_t sl) {
        if ((size_t) sl >= pf_flag.size()) {
            pf_flag.resize((size_t) sl + 1, 0);
            pf_evidx.resize((size_t) sl + 1, -1);
        }
    }
    /// A result's inventory: evicted keys leave slot_of, new ones enter it READY; no hold is kept.  An index evicted or
    /// reused loses its prefetch flags.
    void byte_admit(const ExpertAllocator::Result& r) {
        for (const auto& a : r.evicted) {
            int32_t& so = slot_of[(size_t) a.key.layer][(size_t) a.key.expert];
            if (so == (int32_t) a.handle.index) so = -1;
            if (a.handle.index < pf_flag.size()) { pf_flag[a.handle.index] = 0; pf_evidx[a.handle.index] = -1; }
        }
        for (const auto& v : r.reservations) {
            const auto h = v.allocation.handle;
            if (v.created) {
                if (h.index < pf_flag.size()) { pf_flag[h.index] = 0; pf_evidx[h.index] = -1; }
                ea.commit_ready(h);
                slot_of[(size_t) v.allocation.key.layer][(size_t) v.allocation.key.expert] = (int32_t) h.index;
            }
            ea.drop(h);
        }
    }
    /// Warms the byte cache from warm_rank[warm_next] on into free space only (no eviction), each one less recent than
    /// the ones before it; stops at the first that does not fit.
    /// W239 build 5 Part 3 (W238 S6): async_copy = true only from fast_return with STRATA_GLM_FAST_PREFILL_OPT bit 3 - the
    /// copies go on xs (when it exists) without a host wait each, one stream sync at the end; the allocator and slot_of
    /// steps (W157) are the same.  A failed async copy or sync leaves registered, unfilled slots: BCK (broken).
    bool byte_warm(int32_t& warmed, std::string& err, bool async_copy = false) {
        const ExpertArena& A = *opt.arena;
        ExpertAllocator::Policy keep;
        for (size_t il = 0; il < L.size(); ++il) if (L[il].moe) keep.protect_layers.push_back((int32_t) il);
        // GLMNEXT-26 W157 (STRATA_GLM_WARM_EVICT_FIX, default ON): (a) the NextN entries are protected too, so the warm
        // really takes free space only; gamma0's fast_return is the first caller with NextN entries alive (W154/W156).
        if (warm_fix && mtp_cached) keep.protect_layers.push_back(mtp_key);
        const bool use_async = async_copy && xs != nullptr;
        int32_t warmed_async = 0;
        for (; warm_next < warm_rank.size(); ++warm_next) {
            const auto [il, e] = warm_rank[warm_next];
            if (slot_of[(size_t) il][(size_t) e] >= 0) continue;
            const auto r = ea.reserve({{il, e}, A.layer(il).blob}, keep);
            if (!r) break;
            warm_evicted += r.evicted.size();             // counted in both modes (the INFO's warm_evicted)
            if (warm_fix) {                               // (b) byte_admit's eviction loop: an evicted key leaves slot_of
                for (const auto& a : r.evicted) {
                    int32_t& so = slot_of[(size_t) a.key.layer][(size_t) a.key.expert];
                    if (so == (int32_t) a.handle.index) so = -1;
                    if (a.handle.index < pf_flag.size()) { pf_flag[a.handle.index] = 0; pf_evidx[a.handle.index] = -1; }
                }
            }
            const auto h = r.reservations[0].allocation.handle;
            ea.commit_ready(h);
            ea.demote(h);
            ea.drop(h);
            slot_of[(size_t) il][(size_t) e] = (int32_t) h.index;
            if (use_async) {
                BCK(cudaMemcpyAsync(slot_ptr((int32_t) h.index), A.blob(il, e), A.layer(il).blob, cudaMemcpyHostToDevice, xs));
                ++warmed_async;
            } else {
                ECK(cudaMemcpy(slot_ptr((int32_t) h.index), A.blob(il, e), A.layer(il).blob, cudaMemcpyHostToDevice));
            }
            ++warmed;
        }
        if (warmed_async > 0) BCK(cudaStreamSynchronize(xs));   // every warmed slot filled before the caller goes on
        return true;
    }
    /// Between passes: the cache as slots or as byte ranges over the same memory, emptied and warmed again from the
    /// profile ranking, the best most recent (both layouts start alike: a paired A/B compares the layouts, not states).
    bool rebuild_cache(bool bytes, std::string& err) {
        if (elastic) {                                    // W14: the rebuilt allocator has no lent segments
            elastic = false; el_fine = false; el_scr.clear(); el_ctx.clear(); el_scr_lent = false;
            std::fprintf(stderr, "glm engine: W14 elastic cache stopped (knob cache_layout rebuilt the cache)\n");
        }
        stager_drain();
        ECK(cudaDeviceSynchronize());                     // no copy or reader of the old layout in flight
        pf_clear();
        for (auto& v : slot_of) std::fill(v.begin(), v.end(), -1);
        for (auto& b : bpf) { b.layer = -1; b.pending = false; b.temp.clear(); b.staged.clear(); }
        warm_next = 0;
        int32_t warmed = 0;
        bytes_on = bytes;
        if (bytes) {
            ea = ExpertAllocator();
            apply_aged_lfu_config();                      // W226 (aged_lfu only): the new allocator's heap
            seg_base.clear();
            ea.add_segment((uint64_t) n_base * pool_blob);
            seg_base.push_back(pool);
            for (uint8_t* c : pool2) {
                ea.add_segment((uint64_t) kGrowChunk * pool_blob);
                seg_base.push_back(c);
            }
            if (!byte_warm(warmed, err)) return false;
        } else {
            const ExpertArena& A = *opt.arena;
            std::fill(pool_key.begin(), pool_key.end(), -1);
            lru_head = lru_tail = -1;
            for (int32_t sl = n_slots - 1; sl >= 0; --sl) lru_front(sl);
            const int32_t warm = std::min<int32_t>(n_slots, (int32_t) warm_rank.size());
            for (int32_t i = warm - 1; i >= 0; --i) {
                const auto [il, e] = warm_rank[(size_t) i];
                ECK(cudaMemcpy(slot_ptr(lru_take(il, e)), A.blob(il, e), A.layer(il).blob, cudaMemcpyHostToDevice));
            }
            warm_next = (size_t) warm;
            warmed = warm;
        }
        n_usable = n_slots;
        sweep_cursor = 0;
        ECK(cudaDeviceSynchronize());                     // the warm copies landed (a pageable source returns early, V-1)
        std::fprintf(stderr, "glm engine: VRAM expert cache rebuilt as %s: %d experts warmed in %.2f GiB\n",
                     bytes ? "byte ranges" : "slots", warmed, (double) n_slots * pool_blob / 1073741824.0);
        return true;
    }

    bool fill_cache(std::string& err) {
        const ExpertArena& A = *opt.arena;
        const int n_main = (int) L.size();
        // W8-VRAM: one more row (the NextN experts, key layer n_main) only with the opt-in; OFF keeps n_main rows
        const bool nextn_row = opt.mtp && opt.mtp_expert_cache && opt.byte_cache && opt.lru_cache;
        slot_of.assign((size_t) n_main + (nextn_row ? 1 : 0), std::vector<int32_t>((size_t) kExperts, -1));
        std::vector<int> moe;
        for (int il = 0; il < n_main; ++il) if (L[(size_t) il].moe) moe.push_back(il);
        std::vector<std::pair<int, int>> rank = opt.rank_combine ? rank_snapshot->global : rank_experts(*model, opt.profile, err);
        if (!err.empty()) return false;
        pool_blob = 0;
        for (int il : moe) pool_blob = std::max(pool_blob, A.layer(il).blob);
        pool_blob = (pool_blob + 255) / 256 * 256;
        n_slots = (int32_t) std::min<uint64_t>(opt.vram_expert_bytes / pool_blob, (uint64_t) moe.size() * kExperts);
        if (n_slots < 2 * kExpertsUsed) { err = "glm engine: the VRAM expert cache needs at least 16 slots"; return false; }
        if(opt.layer_major_overlap && n_slots<2*kExperts+2*kExpertsUsed) {
            err="layer-major overlap needs at least592 expert slots";return false;
        }
        reserve_append(allocs);
        ECK(cudaMalloc(&pool, (uint64_t) n_slots * pool_blob));
        allocs.push_back(pool);
        n_base = n_usable = n_slots;
        pool_key.assign((size_t) n_slots, -1);
        lru_prev.assign((size_t) n_slots, -1);
        lru_next.assign((size_t) n_slots, -1);
        lru_head = lru_tail = -1;
        for (int32_t sl = n_slots - 1; sl >= 0; --sl) lru_front(sl);            // slot 0 most recent
        // the V100 tier: the profile's top-ranked pairs, fixed for the whole run
        size_t skip = 0;
        if (opt.v100_experts > 0) {
            skip = std::min<size_t>((size_t) opt.v100_experts, rank.size());
            V100Tier::Selection sel;
            for (size_t i = 0; i < skip; ++i) sel.push_back(rank[i]);
            std::vector<V100Tier::Format> fmts(L.size());
            for (int il : moe) fmts[(size_t) il] = V100Tier::format(*model, il);
            try {
                if (opt.v100_tier) {                      // GLMNEXT-87 (cold overlap): opened by the caller, loading
                    std::shared_ptr<V100Tier> pre = std::move(opt.v100_tier);
                    opt.v100_tier.reset();
                    if (pre->selection() != sel) throw std::invalid_argument("pre-opened tier: selection != rank[0..N)");
                    if (pre->device() != V100Tier::find_device(opt.device))
                        throw std::invalid_argument("pre-opened tier: not on the V100 open would pick");
                    v100 = std::move(pre);
                    if (opt.rank_combine) rank_n = rank_snapshot->prefix(sel);
                } else {
                    v100 = std::make_unique<V100Tier>();
                    if (opt.rank_combine) rank_n = rank_snapshot->prefix(sel);
                    v100->open(V100Tier::find_device(opt.device), sel, A, fmts);
                }
                if (opt.rank_combine) v100->set_rank_combine(true,rank_snapshot->local);
            } catch (const std::exception& ex) {
                err = std::string("V100 tier: ") + ex.what();
                return false;
            }
            if (v100->loaded())
                std::fprintf(stderr, "glm engine: V100 tier %zu experts, %.2f GiB, loaded in %.1f s\n", skip,
                             v100->hosted_bytes() / 1073741824.0, v100->load_seconds());
            else
                std::fprintf(stderr, "glm engine: V100 tier %zu experts, %.2f GiB, loading in the background\n", skip,
                             v100->hosted_bytes() / 1073741824.0);
        } else if (opt.v100_tier) {
            opt.v100_tier.reset();                        // unused pre-opened tier when v100_experts <= 0
        }
        const auto warm_start = std::chrono::steady_clock::now();   // GLMNEXT-87 Phase 0 (timing only)
        // warm start: the next ranked pairs, the best one ending up most recently used
        const int32_t warm = std::min<int32_t>(n_slots, (int32_t) (rank.size() - skip));
        warm_rank.assign(rank.begin() + (ptrdiff_t) skip, rank.end());
        if (opt.byte_cache) {
            bytes_on = true;
            ea = ExpertAllocator();
            apply_aged_lfu_config();                      // W226 (aged_lfu only): slot_of has its rows here (S5)
            ea.add_segment((uint64_t) n_slots * pool_blob);
            seg_base.assign(1, pool);
            warm_next = 0;
            int32_t warmed = 0;
            if (!byte_warm(warmed, err)) return false;
        } else {
            warm_next = (size_t) warm;
            for (int32_t i = warm - 1; i >= 0; --i) {
                const int il = rank[skip + (size_t) i].first, e = rank[skip + (size_t) i].second;
                const int32_t sl = lru_take(il, e);
                ECK(cudaMemcpy(slot_ptr(sl), A.blob(il, e), A.layer(il).blob, cudaMemcpyHostToDevice));
            }
        }
        startup.warm_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_start).count();
        for (auto& st : stage) {
            reserve_append(allocs);
            ECK(cudaMalloc(&st, pool_blob));
            allocs.push_back(st);
        }
        std::fprintf(stderr, "glm engine: VRAM expert cache %d slots of %.2f MiB = %.2f GiB (%s)\n", n_slots,
                     pool_blob / 1048576.0, (double) n_slots * pool_blob / 1073741824.0,
                     opt.lru_cache ? "LRU, misses over PCIe are admitted" : "static");
        if (bytes_on)
            std::fprintf(stderr, "glm engine: ... as byte ranges of each expert's size: %zu experts warmed\n", ea.stats().live);
        return true;
    }

    /// Matvecs that read the same input x: for T <= 8 (decode) x is quantized to Q8_1 once for all of them (the f32
    /// entry points quantize per call: the same bytes, so bitwise equal results); otherwise one matvec each.
    bool matvec_same(const float* x, std::initializer_list<std::pair<const DevW*, float*>> ws, std::string& err,
                     int T) {
        bool pre = T <= 8 && q8x;
        int n_in = -1;
        for (const auto& [W, y] : ws) {
            if (W->type != kTypeQ6_K && W->type != kTypeQ8_0 && W->type != kTypeQ3_K && W->type != kTypeQ4_K &&
                W->type != kTypeQ5_K) pre = false;
            if (n_in < 0) n_in = (int) W->ne0; else if (n_in != (int) W->ne0) pre = false;
        }
        if (!pre) {
            for (const auto& [W, y] : ws) if (!matvec(*W, x, y, err, T)) return false;
            return true;
        }
        K::native_quantize_q8_1(x, q8x, n_in, T, s);
        for (const auto& [W, y] : ws) {
            const int n_out = (int) W->ne1;
            switch (W->type) {
                case kTypeQ6_K: K::native_q6_k_mmvq(W->p, q8x, y, n_in, n_out, T, s); break;
                case kTypeQ8_0: K::native_q8_0_mmvq(W->p, q8x, y, n_in, n_out, T, s); break;
                case kTypeQ3_K: K::native_q3_k_mmvq(W->p, q8x, y, n_in, n_out, T, s); break;
                case kTypeQ5_K: K::native_q5_k_mmvq(W->p, q8x, y, n_in, n_out, T, s); break;
                default:        K::native_q4_k_mmvq(W->p, q8x, y, n_in, n_out, T, s); break;
            }
        }
        return true;
    }
    /// BF16 matrices that read the same x in one launch (bitwise equal to one gemv_bf16 each); other types: matvec.
    bool bf16_same(const float* x, std::initializer_list<std::pair<const DevW*, float*>> ws, std::string& err, int T) {
        Bf16Set set;
        int cols = -1;
        bool ok = ws.size() <= 3;
        for (const auto& [W, y] : ws) {
            if (W->type != kTypeBF16 || (cols >= 0 && cols != (int) W->ne0)) ok = false;
            cols = (int) W->ne0;
        }
        if (!ok) {
            for (const auto& [W, y] : ws) if (!matvec(*W, x, y, err, T)) return false;
            return true;
        }
        for (const auto& [W, y] : ws) {
            set.W[set.n] = (const uint16_t*) W->p;
            set.y[set.n] = y;
            set.rows[set.n++] = (int) W->ne1;
        }
        if (opt.bf16_gemv_exact_batch && bf16_exact_supported && T>kDecT && T<=2048 && !snap) {
            try { gemv_bf16_multi_exact_batch(set,x,cols,T,s); ++bf16_exact_multi_calls; }
            catch(const std::exception& e) { if(broken.empty())broken=std::string("BF16 multi exact failure: ")+e.what();unusable(err);return false; }
        } else gemv_bf16_multi(set, x, cols, T, s);
        return true;
    }

    bool capture_last(cudaGraphNode_t& node, std::string& err) {
        cudaStreamCaptureStatus status;
        const cudaGraphNode_t* deps = nullptr;
        size_t n = 0;
        ECK(cudaStreamGetCaptureInfo(s, &status, nullptr, nullptr, &deps, &n));
        if (status != cudaStreamCaptureStatusActive || n != 1) { err = "glm graph: expected one captured kernel"; return false; }
        node = deps[0];
        return true;
    }

    bool kda_block(Layer& l, int T, std::string& err, KdaGraphState* graph = nullptr) {   // W247 C3: the segment's KDA nodes
        PromptTrace trace(opt.prompt_trace && T>kDecT,"GLM.prompt.KDA");
        if (!matvec_same(xn, {{&l.w("attn_q.weight"), pq}, {&l.w("attn_k.weight"), pk}, {&l.w("attn_v.weight"), pv}}, err, T))
            return false;
        // the three small projections of xn (f_a, g_a, beta) in one launch
        if (!bf16_same(xn, {{&l.w("ssm_f_a.weight"), fa}, {&l.w("ssm_g_a.weight"), ga}, {&l.w("ssm_beta.weight"), beta}},
                       err, T))
            return false;
        // verify passes keep the states after the first (and, T = 3, the second) token for a rollback
        const bool sn = snap && T >= 2 && l.kda_side, sn2 = snap && T >= 3 && l.kda_side2;
        const char* conv_w[3] = {"ssm_conv1d_q.weight", "ssm_conv1d_k.weight", "ssm_conv1d_v.weight"};
        float* conv_in[3] = {pq, pk, pv};
        float* conv_out[3] = {cq, ck, cv};
        for (int k = 0; k < 3; ++k) {
            kda_conv(conv_in[k], (const float*) l.w(conv_w[k]).p, l.hist[k], conv_out[k], T, s,
                     sn ? l.hist_side[k] : nullptr, sn2 ? l.hist_side2[k] : nullptr);
            if (graph && !capture_last(graph->nodes[k], err)) return false;
        }
        if (!matvec(l.w("ssm_f_b.weight"), fa, z, err, T)) return false;
        kda_gates(z, (const float*) l.w("ssm_dt.bias").p, (const float*) l.w("ssm_a").p, g1, beta, T,
                  (float) model->hparams.kda_gate_lower_bound, s);
        if (opt.kda_value_split && !snap && &l != &mtp && T >= 64 && T <= std::min(Tm, 2048)) {
            PromptTrace trace(opt.prompt_trace, "GLM.prompt.KDA.recurrence");
            kda_prepare_prompt(cq, ck, g1, T, eps.l2, s);
            ECK(cudaGetLastError());
            kda_recurrence_value_split(l.kda_state, cq, ck, cv, g1, beta, o, T, s);
            ECK(cudaGetLastError());
        } else {
            if (kda_regstate && small_kda && T <= kDecT)      // W8-SMALL (opt-in): same arithmetic, 4 CTAs per head
                kda_recurrence_reg_split(l.kda_state, cq, ck, cv, g1, beta, o, T, eps.l2, s, sn ? l.kda_side : nullptr,
                                         sn2 ? l.kda_side2 : nullptr);
            else if (kda_regstate)
                kda_recurrence_reg(l.kda_state, cq, ck, cv, g1, beta, o, T, eps.l2, s, sn ? l.kda_side : nullptr,
                                   sn2 ? l.kda_side2 : nullptr);
            else
                kda_recurrence(l.kda_state, cq, ck, cv, g1, beta, o, T, eps.l2, s, sn ? l.kda_side : nullptr,
                               sn2 ? l.kda_side2 : nullptr);
        }
        if (graph && !capture_last(graph->nodes[3], err)) return false;
        if (!matvec(l.w("ssm_g_b.weight"), ga, g2, err, T)) return false;
        kda_out_gate(o, (const float*) l.w("ssm_norm.weight").p, g2, ky, T, eps.rms, s);
        return matvec(l.w("attn_output.weight"), ky, out, err, T);
    }

    /// T queries at positions pos .. pos+T-1: every token's key / gate / latent is appended first, and each query
    /// then scores only the pools completed at or before its own position (dsa_scores / dsa_select take pos0 + t),
    /// so a chunk is causal without a mask.  Attention runs in batches of kAttnBatch queries (its work buffer).
    static void capture_check(cudaError_t result) {
        if(result!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(result));
    }
    bool mla_capture_begin(Layer& l,bool value,const float* x,int T,int64_t pos,bool head_batch,
                           std::unique_ptr<MlaCapture>& capture,std::string& err) {
        if(mla_capture_path.empty() || mla_capture_attempted || value!=mla_capture_value ||
           &l==&mtp || vision_sequence || prompt_images || T<64 || T>2048)return true;
        mla_capture_attempted=true; // one attempt per engine; reset() cannot silently retry a failed capture
        try {
            const DevW& w=l.w(value?"attn_v_b.weight":"attn_k_b.weight");
            const int rows=value?kMlaHead:kLatent,cols=value?kLatent:kMlaHead;
            if(w.type!=kTypeQ8_0 || w.ne0!=cols || w.ne1!=rows || w.ne2!=kMlaHeads)
                throw std::runtime_error("MLA capture requires the supported Q8_0 head shape");
            const auto layer=std::find_if(L.begin(),L.end(),[&](const Layer& a){return &a==&l;});
            if(layer==L.end())throw std::runtime_error("MLA capture is trunk-only");
            constexpr int window=64;
            const size_t in=size_t(window)*kMlaHeads*cols,out=size_t(window)*kMlaHeads*rows;
            const size_t pb=q8_0_pack_heads_bytes(kMlaHeads,cols,window);
            const size_t wb=size_t(kMlaHeads)*rows*(cols/32)*34;
            const size_t ib=in*sizeof(float),ob=out*sizeof(float),qb=head_batch?pb:ib;
            if(72+2*ib+pb+wb+3*ob+qb>(64ull<<20) || 2*ib+pb+2*ob>(32ull<<20))
                throw std::runtime_error("MLA capture exceeds bounded storage");
            capture=std::make_unique<MlaCapture>();
            auto& c=*capture;c.stream=s;c.context_error=&cleanup_error;
            const uint64_t position=uint64_t(pos);
            const uint32_t header[16]={1,uint32_t(value),uint32_t(layer-L.begin()),uint32_t(T),window,
                kMlaHeads,uint32_t(rows),uint32_t(cols),uint32_t(head_batch),uint32_t(position),
                uint32_t(position>>32),8,kTypeQ8_0,0,0,0};
            std::copy(header,header+16,c.header);
            c.input.resize(in);c.rounded.resize(in);c.reference.resize(out);c.candidate.resize(out);c.actual.resize(out);
            c.packed.resize(pb);c.weights.resize(wb);c.actual_quantized.resize(qb);
            const uint64_t host_bytes=sizeof(c)+sizeof(float)*uint64_t(c.input.capacity()+c.rounded.capacity()+
                c.reference.capacity()+c.candidate.capacity()+c.actual.capacity())+c.packed.capacity()+
                c.weights.capacity()+c.actual_quantized.capacity();
            if(host_bytes>(64ull<<20))throw std::runtime_error("MLA capture allocated host capacity exceeds64MiB");
            capture_check(cudaMemcpyAsync(c.input.data(),x,ib,cudaMemcpyDeviceToHost,s));
            capture_check(cudaMemcpyAsync(c.weights.data(),w.p,wb,cudaMemcpyDeviceToHost,s));
            capture_check(cudaStreamSynchronize(s));
            // Fail before the diagnostic's signed-byte conversion on non-finite/unusable quantization inputs.
            for(size_t b=0;b<in;b+=32) {
                float amax=0;
                for(size_t j=0;j<32;++j) {
                    const float v=c.input[b+j];
                    if(!std::isfinite(v))throw std::runtime_error("non-finite MLA capture input");
                    amax=std::max(amax,std::fabs(v));
                }
                const float d=amax/127.0f;
                if(d>65504.0f || (d!=0 && !std::isfinite(1.0f/d)))
                    throw std::runtime_error("MLA capture quantization scale/reciprocal is unusable");
            }
            for(size_t b=0;b<wb;b+=34)
                if((c.weights[b+1]&0x7c)==0x7c)throw std::runtime_error("non-finite MLA capture weight scale");
            capture_check(cudaMalloc(&c.scratch,2*ib+pb+2*ob));
            capture_check(cudaMemsetAsync(c.scratch,0xff,2*ib+pb+2*ob,s)); // private NaN sentinels expose missing writes
            auto* base=static_cast<uint8_t*>(c.scratch);
            float* raw=reinterpret_cast<float*>(base);
            float* rounded=reinterpret_cast<float*>(base+ib);
            void* packed=base+2*ib;
            float* reference=reinterpret_cast<float*>(base+2*ib+pb);
            float* candidate=reinterpret_cast<float*>(base+2*ib+pb+ob);
            capture_check(cudaMemcpyAsync(raw,c.input.data(),ib,cudaMemcpyHostToDevice,s));
            q8_0_round(raw,rounded,int64_t(in),s);
            q8_0_head_gemv(static_cast<const uint8_t*>(w.p),rounded,reference,kMlaHeads,rows,cols,window,s);
            q8_0_pack_heads(raw,packed,kMlaHeads,cols,window,s);
            q8_0_head_gemm(static_cast<const uint8_t*>(w.p),packed,candidate,kMlaHeads,rows,cols,window,s);
            capture_check(cudaGetLastError());
            capture_check(cudaMemcpyAsync(c.rounded.data(),rounded,ib,cudaMemcpyDeviceToHost,s));
            capture_check(cudaMemcpyAsync(c.packed.data(),packed,pb,cudaMemcpyDeviceToHost,s));
            capture_check(cudaMemcpyAsync(c.reference.data(),reference,ob,cudaMemcpyDeviceToHost,s));
            capture_check(cudaMemcpyAsync(c.candidate.data(),candidate,ob,cudaMemcpyDeviceToHost,s));
            capture_check(cudaStreamSynchronize(s));
            return true;
        } catch(const std::exception& failure) {

            if(broken.empty() && !cleanup_error)broken=std::string("MLA diagnostic capture: ")+failure.what();

            unusable(err);return false;

        }

    }

    bool mla_capture_finish(std::unique_ptr<MlaCapture>& capture,const float* output,const void* quantized,
                            std::string& err) {
        if(!capture)return true;
        try {
            auto& c=*capture;
            capture_check(cudaMemcpyAsync(c.actual.data(),output,c.actual.size()*sizeof(float),cudaMemcpyDeviceToHost,s));
            if(c.header[8]) {
                const size_t per_head=size_t(c.header[4])*(c.header[7]/32)*36;
                const size_t stride=size_t(c.header[3])*(c.header[7]/32)*36;
                for(size_t h=0;h<kMlaHeads;++h)
                    capture_check(cudaMemcpyAsync(c.actual_quantized.data()+h*per_head,
                        static_cast<const uint8_t*>(quantized)+h*stride,per_head,cudaMemcpyDeviceToHost,s));
            } else capture_check(cudaMemcpyAsync(c.actual_quantized.data(),quantized,c.actual_quantized.size(),
                                                 cudaMemcpyDeviceToHost,s));
            capture_check(cudaStreamSynchronize(s));
            for(const auto* values:{&c.rounded,&c.reference,&c.candidate,&c.actual})
                for(float v:*values)if(!std::isfinite(v))throw std::runtime_error("non-finite MLA diagnostic output");
#ifdef _WIN32
            struct File {
                std::string path;HANDLE h=INVALID_HANDLE_VALUE;bool complete=false;
                explicit File(const std::string& p):path(p) {
                    h=CreateFileA(path.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
                    if(h==INVALID_HANDLE_VALUE)throw std::runtime_error("cannot exclusively create MLA capture file");
                }
                ~File(){if(h!=INVALID_HANDLE_VALUE)CloseHandle(h);if(!complete)DeleteFileA(path.c_str());}
                void write(const void* data,size_t bytes) {
                    DWORD written=0;
                    if(bytes>DWORD(-1) || !WriteFile(h,data,DWORD(bytes),&written,nullptr) || written!=bytes)
                        throw std::runtime_error("cannot write MLA capture file");
                }
            } file(mla_capture_path);
            const char magic[8]={'M','L','A','C','A','P','1',0};
            file.write(magic,sizeof(magic));file.write(c.header,sizeof(c.header));
            file.write(c.input.data(),c.input.size()*sizeof(float));
            file.write(c.rounded.data(),c.rounded.size()*sizeof(float));
            file.write(c.packed.data(),c.packed.size());file.write(c.weights.data(),c.weights.size());
            file.write(c.reference.data(),c.reference.size()*sizeof(float));
            file.write(c.candidate.data(),c.candidate.size()*sizeof(float));
            file.write(c.actual.data(),c.actual.size()*sizeof(float));
            file.write(c.actual_quantized.data(),c.actual_quantized.size());
            if(!FlushFileBuffers(file.h))throw std::runtime_error("cannot flush MLA capture file");
            if(!CloseHandle(file.h))throw std::runtime_error("cannot close MLA capture file");
            file.h=INVALID_HANDLE_VALUE;file.complete=true;
#else
            throw std::runtime_error("MLA capture file writer requires Windows");
#endif
            std::fprintf(stderr,"MLA_CAPTURE saved role=%s layer=%u actual_T=%u window_T=64 untimed=1 file=%s\n",
                c.header[1]?"value":"key",c.header[2],c.header[3],mla_capture_path.c_str());
            capture.reset(); // both normal and replay readers have completed before scratch/host cleanup

            if(unusable(err))return false;
            return true;
        } catch(const std::exception& failure) {

            if(broken.empty() && !cleanup_error)broken=std::string("MLA diagnostic capture: ")+failure.what();

            unusable(err);return false;

        }

    }

    bool mla_head_project(const DevW& w,const float* x,float* y,int rows,int cols,int T,std::string& err) {
        try {
            q8_0_pack_heads(x,qround,kMlaHeads,cols,T,s);
            q8_0_head_gemm((const uint8_t*)w.p,qround,y,kMlaHeads,rows,cols,T,s);
            return true;
        } catch(const std::exception& failure) {
            if(broken.empty() && !cleanup_error)broken=std::string("MLA head component failure: ")+failure.what();

            unusable(err);return false; // the enclosing failure scope drains and prevents reuse
        }
    }
    bool mla_head_exact_project(const DevW& w,const float* rounded,float* y,int rows,int cols,int T,std::string& err) {
        try { q8_0_head_gemv_exact_batch((const uint8_t*)w.p,rounded,y,kMlaHeads,rows,cols,T,s);return true; }
        catch(const std::exception& e) {
            if(broken.empty() && !cleanup_error)broken=std::string("MLA exact failure: ")+e.what();
            unusable(err);return false;
        }
    }
    bool mla_block(Layer& l, int T, std::string& err, int64_t p0 = -1, const int64_t* graph_pos = nullptr, bool cache_only = false) {
        PromptTrace trace(opt.prompt_trace && T>kDecT,"GLM.prompt.MLA");
        const int64_t pos = p0 >= 0 ? p0 : this->pos;     // the NextN block's own cache positions
        // Admission is decided before either new launch; disabled/NextN/decode adds no weight lookups.
        bool head_batch=opt.mla_head_batch && head_gemm_supported && !cache_only && &l!=&mtp &&
            T>=64 && T<=Tm && T<=2048;
        bool head_exact=opt.mla_head_exact_batch && head_exact_supported && !cache_only && !snap &&
            !l.kda && &l!=&mtp && !vision_sequence && !prompt_images && T>=64 && T<=Tm && T<=2048;
        const DevW *exact_kb=nullptr,*exact_vb=nullptr;
        if(head_exact) {
            exact_kb=&l.w("attn_k_b.weight");exact_vb=&l.w("attn_v_b.weight");
            head_exact=exact_kb->type==kTypeQ8_0 && exact_vb->type==kTypeQ8_0 &&
                exact_kb->ne0==kMlaHead && exact_kb->ne1==kLatent && exact_kb->ne2==kMlaHeads &&
                exact_vb->ne0==kLatent && exact_vb->ne1==kMlaHead && exact_vb->ne2==kMlaHeads;
        }
        const DevW *kb=nullptr,*vb=nullptr;
        std::unique_ptr<MlaCapture> capture;
        if(head_batch) {
            kb=&l.w("attn_k_b.weight");vb=&l.w("attn_v_b.weight");
            head_batch=kb->type==kTypeQ8_0 && vb->type==kTypeQ8_0 &&
                kb->ne0==kMlaHead && kb->ne1==kLatent && kb->ne2==kMlaHeads &&
                vb->ne0==kLatent && vb->ne1==kMlaHead && vb->ne2==kMlaHeads;
        }
        if(head_batch && q8_0_pack_heads_bytes(kMlaHeads,kLatent,T)>size_t(Tm)*kMlaHeads*kMlaHead*sizeof(float)) {
            err="MLA head packed scratch capacity exceeded";return false;
        }
        if (!matvec_same(xn, {{&l.w("attn_q_a.weight"), qa}, {&l.w("attn_kv_a_mqa.weight"), kv}}, err, T)) return false;
        if (!cache_only) {
            rms(qa, (const float*) l.w("attn_q_a_norm.weight").p, qr, T, kQLora);
            if (!matvec(l.w("attn_q_b.weight"), qr, q, err, T)) return false;
        }
        rms(kv, (const float*) l.w("attn_kv_a_norm.weight").p, lat, T, kLatent);
        if (!cache_only) {
            if(!mla_capture_begin(l,false,q,T,pos,head_batch,capture,err))return false;
            if(head_batch) {
                PromptTrace head_trace(opt.prompt_trace,"GLM.prompt.MLA.key_head");
                if(!mla_head_project(*kb,q,qabs,kLatent,kMlaHead,T,err))return false;
            } else {
                q8_0_round(q, qround, (int64_t) T * kMlaHeads * kMlaHead, s);
                PromptTrace head_trace(opt.prompt_trace && T>kDecT,"GLM.prompt.MLA.key_head");
                if(head_exact) {
                    if(!mla_head_exact_project(*exact_kb,qround,qabs,kLatent,kMlaHead,T,err))return false;
                    ++mla_exact_key_calls;
                } else q8_0_head_gemv((const uint8_t*) l.w("attn_k_b.weight").p, qround, qabs, kMlaHeads, kLatent, kMlaHead, T, s);
            }
            if(!mla_capture_finish(capture,qabs,qround,err))return false;
        }
        // indexer: per-token key (LayerNorm + bias) and gate into the cache, then each query's selection
        if (!bf16_same(xn, {{&l.w("indexer.attn_k.weight"), ik}, {&l.w("indexer_compressor_gate.weight"), ig}}, err, T))
            return false;
        layer_norm(ik, (const float*) l.w("indexer.k_norm.weight").p, (const float*) l.w("indexer.k_norm.bias").p, ikn, T,
                   kIdxDim, eps_ln, s);
        if (graph_pos) dsa_append_graph(l.cache, ikn, ig, lat, (const float*) l.w("indexer_compressor_ape.weight").p,
                                       graph_pos, T, s);
        else dsa_append(l.cache, ikn, ig, lat, (const float*) l.w("indexer_compressor_ape.weight").p, pos, T, s);
        if (cache_only) return true;
        const DevW& proj = l.w("indexer.proj.weight");
        gemv_f32((const float*) proj.p, xn, iw, kIdxHeads, kEmbd, T, 1.0f / 64.0f, s);   // / sqrt(128 * 32)
        if (!matvec(l.w("indexer.attn_q_b.weight"), qr, iq, err, T)) return false;
        const int64_t max_pools = l.cache.cap / kPool;
        // W219-A1 (opt-in): decode-sized passes only, and only when the open-time scratch covers this cache
        const bool split_sel = dsa_select_split_on && sel_split_scratch && T <= kDecT &&
                               dsa_select_split_blocks(max_pools, dsa_select_chunk) <= sel_split_nb;
        // W229 A2 (opt-in): decode-sized passes with the compact switch ON only (the prompt keeps the compact kernel)
        const bool reg_scores = dsa_scores_reg_on && opt.dsa_scores_compact && T <= kDecT;
        if (graph_pos) {
            if (reg_scores) dsa_scores_reg_graph_compact(l.cache, iq, iw, graph_pos, T, max_pools, scores, s);
            else (opt.dsa_scores_compact ? dsa_scores_graph_compact : dsa_scores_graph)(l.cache, iq, iw, graph_pos, T,
                                                                                         max_pools, scores, s);
            if (split_sel) dsa_select_split_graph(scores, graph_pos, T, max_pools, dsa_select_chunk, sel_split_scratch,
                                                  sel, nsel, s);
            else dsa_select_graph(scores, graph_pos, T, max_pools, sel, nsel, s);
        } else {
            if (reg_scores) dsa_scores_reg_compact(l.cache, iq, iw, pos, T, max_pools, scores, s);
            else (opt.dsa_scores_compact ? dsa_scores_compact : dsa_scores)(l.cache, iq, iw, pos, T, max_pools, scores,
                                                                            s);
            if (split_sel) dsa_select_split(scores, pos, T, max_pools, dsa_select_chunk, sel_split_scratch, sel, nsel, s);
            else dsa_select(scores, pos, T, max_pools, sel, nsel, s);
        }
        const bool use_v2 = dsa_partial_v2 && T >= dsa_partial_v2_min_t && (l.cache.latent_quant == 0 || dsa_partial_v2_quant);
        for (int q0 = 0; q0 < T; q0 += kAttnBatch) {
            const int nq = std::min(kAttnBatch, T - q0);
            if (use_v2)   // GLM53FLASH-84: the same arguments, plus the heads per block
                dsa_attention_v2(l.cache, qabs + (size_t) q0 * kMlaHeads * kLatent, sel + (size_t) q0 * kSelCap, nsel + q0,
                                 olat + (size_t) q0 * kMlaHeads * kLatent, nq, 1.0f / 16.0f, work, dsa_partial_v2_heads, s);
            else
            (dsa_lean ? dsa_attention_lean : dsa_attention)(
                l.cache, qabs + (size_t) q0 * kMlaHeads * kLatent, sel + (size_t) q0 * kSelCap, nsel + q0,
                olat + (size_t) q0 * kMlaHeads * kLatent, nq, 1.0f / 16.0f, work, s);             // 1 / sqrt(256)
        }
        if(!mla_capture_begin(l,true,olat,T,pos,head_batch,capture,err))return false;
        if(head_batch) {
            PromptTrace head_trace(opt.prompt_trace,"GLM.prompt.MLA.value_head");
            if(!mla_head_project(*vb,olat,kqv,kMlaHead,kLatent,T,err))return false;
        } else {
            q8_0_round(olat, olat, (int64_t) T * kMlaHeads * kLatent, s);
            { PromptTrace head_trace(opt.prompt_trace && T>kDecT,"GLM.prompt.MLA.value_head");
              if(head_exact) {
                  if(!mla_head_exact_project(*exact_vb,olat,kqv,kMlaHead,kLatent,T,err))return false;
                  ++mla_exact_value_calls;
              } else q8_0_head_gemv((const uint8_t*) l.w("attn_v_b.weight").p, olat, kqv, kMlaHeads, kMlaHead, kLatent, T, s); }
        }
        if(!mla_capture_finish(capture,kqv,head_batch?qround:olat,err))return false;
        return matvec(l.w("attn_output.weight"), kqv, out, err, T);
    }

    bool ffn(const DevW& G, const DevW& Up, const DevW& D, float limit, float* y, std::string& err, int T = 1) {
        const int n_ff = (int) G.ne1;
        if (!matvec_same(xn, {{&G, fg}, {&Up, fu}}, err, T)) return false;
        swiglu_clamp(fg, fu, fh, (int64_t) T * n_ff, limit, s);
        return matvec(D, fh, y, err, T);
    }

    template <class Enqueue>
    bool run_graph(GraphSegment& g, Enqueue enqueue, std::string& err, bool rebuild = false) {
        if (!g.exec || rebuild) {
            ECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            bool ok = false;
            try {
                ok = enqueue();
            } catch (...) {                               // a native kernel's validation throws: end the capture first
                cudaGraph_t partial = nullptr;
                cudaStreamEndCapture(s, &partial);
                if (partial) cudaGraphDestroy(partial);
                cudaGetLastError();
                g.clear();                                // capture_last() may have kept handles of the dropped graph:
                throw;                                    // the old exec must not run with them (Codex R-4)
            }
            cudaGraph_t captured = nullptr;
            const cudaError_t ended = cudaStreamEndCapture(s, &captured); // also ends an invalidated capture
            if (!ok || ended != cudaSuccess) {
                if (captured) cudaGraphDestroy(captured);
                if (ok) err = std::string("cudaStreamEndCapture: ") + cudaGetErrorString(ended);
                g.clear();                                // the next use captures afresh (see the catch above)
                return false;
            }
            if (g.exec) {                                 // a rebuild: a fresh exec, so the node handles kept from this
                cudaGraphExecDestroy(g.exec);             // capture (update_kda) belong to the exec's own graph (Task O-3)
                g.exec = nullptr;
                ++graph_updates;
            }
            if (!g.exec) {
                const cudaError_t instantiated = cudaGraphInstantiate(&g.exec, captured, 0);
                if (instantiated != cudaSuccess) {
                    cudaGraphDestroy(captured);
                    err = std::string("cudaGraphInstantiate: ") + cudaGetErrorString(instantiated);
                    g.clear();
                    return false;
                }
            }
            if (g.graph) cudaGraphDestroy(g.graph);
            g.graph = captured;
            ++graph_captures;
        }
        ECK(cudaGraphLaunch(g.exec, s));
        ++graph_launches;
        return true;
    }

    /// Points the KDA nodes `kda` holds in the exec of `seg` (the prefix segment, or W247 C3's bridge) at l's active and
    /// snapshot buffers.  W247 C3 (W244 M1): the exec and the nodes come from the arguments, never g.prefix directly.
    bool update_kda(GraphSegment& seg, KdaGraphState& kda, Layer& l, int T, std::string& err) {
        const bool sn = snap && T >= 2 && l.kda_side, sn2 = snap && T >= 3 && l.kda_side2;
        float* want0 = sn ? l.kda_side : nullptr;
        float* want1 = sn2 ? l.kda_side2 : nullptr;
        if (kda.state == l.kda_state && kda.side0 == want0 && kda.side1 == want1) return true;
        for (int k = 0; k < 4; ++k) {
            cudaKernelNodeParams p{};
            ECK(cudaGraphKernelNodeGetParams(kda.nodes[k], &p));
            void* args[11];
            const int n = k < 3 ? 7 : 11;                 // conv: x w hist y T hist0 hist1; recurrence: ... state0 state1
            std::copy(p.kernelParams, p.kernelParams + n, args);
            float* active = k < 3 ? l.hist[k] : l.kda_state;
            float* side = sn ? (k < 3 ? l.hist_side[k] : l.kda_side) : nullptr;
            float* side2 = sn2 ? (k < 3 ? l.hist_side2[k] : l.kda_side2) : nullptr;
            args[k < 3 ? 2 : 0] = &active;
            args[k < 3 ? 5 : 9] = &side;
            args[k < 3 ? 6 : 10] = &side2;
            p.kernelParams = args;
            ECK(cudaGraphExecKernelNodeSetParams(seg.exec, kda.nodes[k], &p));
            ++graph_updates;
            ++kda_graph_updates;
        }
        kda.state = l.kda_state;
        kda.snapshot = sn;
        kda.snapshot2 = sn2;
        kda.side0 = want0;
        kda.side1 = want1;
        return true;
    }
    /// after a launch of the segment holding `kda`: the buffers its KDA nodes now point at (as update_kda leaves them)
    void kda_launched(KdaGraphState& kda, const Layer& l, int T) const noexcept {
        kda.state = l.kda_state;
        kda.snapshot = snap && T >= 2 && l.kda_side;
        kda.snapshot2 = snap && T >= 3 && l.kda_side2;
        kda.side0 = kda.snapshot ? l.kda_side : nullptr;
        kda.side1 = kda.snapshot2 ? l.kda_side2 : nullptr;
    }

    bool router_readback(int T, std::string& err) {
        // the V100's input as q8_1 (bitwise the bytes its own quantize would make: iq_kernels.cu, IEEE math on both)
        if (v100_xq) K::quantize_q8_1_rows(xn, T, kEmbd, xq, s);
        if (doorbell) {
            router_publish_kernel<<<1, 256, 0, s>>>(rids, rw, xn, v100_xq ? (const uint32_t*) xq : nullptr, d_router,
                                                    d_router_sequence, T, cpu || (v100 && !v100_xq));
        } else {
            ECK(cudaMemcpyAsync(hio->ids, rids, (size_t) T * kExpertsUsed * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
            if (v100) ECK(cudaMemcpyAsync(hio->rw, rw, (size_t) T * kExpertsUsed * sizeof(float), cudaMemcpyDeviceToHost, s));
            if (cpu || (v100 && !v100_xq))
                ECK(cudaMemcpyAsync(h_x, xn, (size_t) T * kEmbd * sizeof(float), cudaMemcpyDeviceToHost, s));
            if (v100_xq) ECK(cudaMemcpyAsync(h_router->xq, xq, (size_t) T * kEmbd / 32 * 36, cudaMemcpyDeviceToHost, s));
        }
        return true;
    }

    bool router_wait(std::string& err) {
        if (!doorbell) { STRATA_TRANSFER_ECK(*this, cudaStreamSynchronize(s), strata_w_.stream_sync(telemetry::lane::s, STRATA_TRANSFER_OK)); return true; }
        const uint32_t expected = ++router_sequence;
        // Recording an event submits work on WDDM too. Polling is bounded even if submission is deferred.
        ECK(cudaEventRecord(router_done, s));
        const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(doorbell_us);
        int spins = 0;
        while (h_router->sequence != expected) {
            _mm_pause();
            if ((++spins & 63) == 0 && std::chrono::steady_clock::now() >= until) {
                ++doorbell_fallbacks;
                ++db_fallbacks;
                ECK(cudaEventSynchronize(router_done));
                if (h_router->sequence != expected) { err = "glm router: completion sequence mismatch"; return false; }
                break;
            }
        }
        if (++db_waits - db_report >= 4096 && doorbell_report) {   // W219-B2a: host only
            db_report = db_waits;
            std::fprintf(stderr, "glm doorbell: doorbell_us=%d waits=%llu fallbacks=%llu (%.1f%%)\n", doorbell_us,
                         (unsigned long long) db_waits, (unsigned long long) db_fallbacks,
                         100.0 * (double) db_fallbacks / (double) db_waits);
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        _mm_lfence();
        return true;
    }

    /// The prefix's work for layer l on `s` (captured by decode_prefix, and by W247 C3's decode_bridge after the previous
    /// layer's finish): reads r_in, writes rn_out (attention hc_post), then the FFN's hc_pre / rms / router from rn_out.
    bool decode_prefix_enqueue(KdaGraphState* kda, Layer& l, float* r_in, float* rn_out, int T, std::string& err) {
        hc_pre(r_in, (const uint16_t*) l.w("hc_attn_fn.weight").p, (const float*) l.w("hc_attn_scale.weight").p,
               (const float*) l.w("hc_attn_base.weight").p, U, post, comb, T, eps, s, hc_scratch);
        rms(U, (const float*) l.w("attn_norm.weight").p, xn, T, kEmbd);
        const bool early = early_on() && l.moe && early_layer(l) && T <= kDecT;   // W8-COPYADV (OFF: not captured; W245 C2: 0-budget kind not either)
        if (early) {
            const int il = (int) (&l - L.data());
            ECK(cudaEventRecord(ea_fork, s));
            ECK(cudaStreamWaitEvent(es, ea_fork, 0));
            if (rms_batchload) rms_norm_batch(U, (const float*) l.w("ffn_norm.weight").p, ea_x, T, kEmbd, eps.rms, es);
            else rms_norm(U, (const float*) l.w("ffn_norm.weight").p, ea_x, T, kEmbd, eps.rms, es);
            ECK(cudaEventRecord(ea_read, es));            // U is read: the second hc_pre below may overwrite it
            router(ea_x, (const float*) l.w("ffn_gate_inp.weight").p, (const float*) l.w("exp_probs_b.bias").p,
                   ea_logits, ea_ids, ea_rw, T, (float) model->hparams.expert_weights_scale, es);
            early_publish_kernel<<<1, 32, 0, es>>>(ea_ids, d_early, d_early_seq, il, T);
            ECK(cudaGetLastError());
            ECK(cudaEventRecord(ea_join, es));
        }
        if (!(l.kda ? kda_block(l, T, err, kda) : mla_block(l, T, err, -1, d_graph_pos))) return false;
        hc_post(out, r_in, post, comb, rn_out, T, s);
        if (early) ECK(cudaStreamWaitEvent(s, ea_read, 0));
        hc_pre(rn_out, (const uint16_t*) l.w("hc_ffn_fn.weight").p, (const float*) l.w("hc_ffn_scale.weight").p,
               (const float*) l.w("hc_ffn_base.weight").p, U, post, comb, T, eps, s, hc_scratch);
        rms(U, (const float*) l.w("ffn_norm.weight").p, xn, T, kEmbd);
        if (l.moe) {
            route(xn, (const float*) l.w("ffn_gate_inp.weight").p, (const float*) l.w("exp_probs_b.bias").p,
                   rlogits, rids, rw, T, (float) model->hparams.expert_weights_scale, s);
            if (!router_readback(T, err)) return false;
        }
        if (early) ECK(cudaStreamWaitEvent(s, ea_join, 0));   // the early branch rejoins the capture
        return true;
    }

    bool decode_prefix(DecodeGraphs& g, Layer& l, int T, std::string& err) {
        const int key = kda_graph_keyed
            ? kda_graph::segment_key(l.kda, kda_slot, snap, T, l.kda_side != nullptr)
            : 0;
        BoundGraph& bg = g.prefix_slots[(size_t) key];
        const bool rebuild = bg.seg.exec && (bg.r != R || bg.rn != Rn);
        const bool capture = !bg.seg.exec || rebuild;
        if (!kda_graph_keyed && !capture && l.kda &&
            !update_kda(bg.seg, g.prefix_kda, l, T, err)) return false;
        KdaGraphState* kda_arg = kda_graph_keyed ? nullptr : &g.prefix_kda;
        if (!run_graph(bg.seg, [&] { return decode_prefix_enqueue(kda_arg, l, R, Rn, T, err); }, err, rebuild)) {
            bg.r = bg.rn = nullptr;
            return false;
        }
        bg.r = R; bg.rn = Rn;
        if (!kda_graph_keyed) {
            kda_launched(g.prefix_kda, l, T);
        } else if (l.kda) {
            if (capture) ++kda_keyed_captures;
            ++kda_keyed_launches;
        }
        return true;
    }

    void rank_combine_layer(int il, int T, const chain::Receipt* receipt = nullptr) {
        if (small_combine && T <= kDecT) {                // W8-SMALL (opt-in): same order / traps / output
            chain::combine_par<<<dim3((kEmbd+255)/256,T),256,0,s>>>(parts,rw,rids,
                rank_device + (size_t)il*kExperts,rank_n[(size_t)il],rank_prefix,shared_,Y,kEmbd,T,
                receipt,receipt?rank_expected+il:nullptr);
            return;
        }
        chain::combine<<<dim3((kEmbd+255)/256,T),256,0,s>>>(parts,rw,rids,
            rank_device + (size_t)il*kExperts,rank_n[(size_t)il],rank_prefix,shared_,Y,kEmbd,T,
            receipt,receipt?rank_expected+il:nullptr);
    }

    /// The finish's work for layer l on `s` (captured by decode_finish, and by W247 C3's decode_bridge before the next
    /// layer's prefix): the MoE return / combine (or the dense FFN) into Y, then hc_post from r_in into rn_out.
    bool decode_finish_enqueue(Layer& l, float* r_in, float* rn_out, int T, std::string& err) {
        if (l.moe) {
            if (h_return) {
                const int cap = v100_rows || cpu ? T * kExpertsUsed : T;
                if (!upload_packet(d_return, h_return, h_return_dev,
                                   sizeof(ReturnMeta) + (size_t) cap * kEmbd * sizeof(float), err))
                    return false;
                return_scatter_kernel<<<dim3(kEmbd / 256, cap), 256, 0, s>>>(d_return, parts, opt.rank_combine ? rank_prefix : nullptr);
                if (!opt.rank_combine) v100_fold_kernel<<<dim3(kEmbd / 256, T * kExpertsUsed), 256, 0, s>>>(rw, parts,
                                                                                 &d_return->meta.fold, T);
            }
            if (opt.rank_combine) rank_combine_layer(int(&l-L.data()),T,h_return ? &d_return->meta.receipt : nullptr);
            else if (T == 1) K::native_moe_combine(parts, rw, shared_, Y, kEmbd, kExpertsUsed, s);
            else K::native_moe_combine_multi(parts, rw, shared_, Y, kEmbd, kExpertsUsed, T, s);
        } else if (!ffn(l.w("ffn_gate.weight"), l.w("ffn_up.weight"), l.w("ffn_down.weight"), l.clamp_shexp,
                        Y, err, T)) return false;
        hc_post(Y, r_in, post, comb, rn_out, T, s);
        return true;
    }
    /// the return packet's bytes one launched finish uploads (decode_finish and decode_bridge count the same)
    void finish_h2d(const Layer& l, int T) noexcept {
        if (l.moe && h_return) {
            const int cap = v100_rows || cpu ? T * kExpertsUsed : T;
            h2d += sizeof(ReturnMeta) + (uint64_t) cap * kEmbd * sizeof(float);
        }
    }

    bool decode_finish(DecodeGraphs& g, Layer& l, int T, std::string& err) {
        const bool rebuild = g.finish.exec && (g.finish_r != R || g.finish_rn != Rn);
        if (!run_graph(g.finish, [&] { return decode_finish_enqueue(l, R, Rn, T, err); }, err, rebuild)) return false;
        g.finish_r = R; g.finish_rn = Rn;
        finish_h2d(l, T);
        return true;
    }

    /// W247 build 6b C3 (opt-in STRATA_GLM_BRIDGE_GRAPH=1): decode_finish(l) and decode_prefix(l_next) of two MoE layers
    /// as one graph, g.bridge (g = l's DecodeGraphs for T): the same two enqueues on `s`, nothing on the host between
    /// them (W244 N6).  finish reads R and writes Rn, the prefix reads Rn and writes R, so (R, Rn) is left as the
    /// standalone path's two swaps leave it and the caller does not swap.  The next layer's KDA nodes are bridge_kda.
    /// A failure fails the pass, as the standalone segments' run_graph does (W244 M2: no fallback, no second enqueue).
    bool decode_bridge(DecodeGraphs& g, Layer& l, Layer& l_next, int T, std::string& err) {
        const int key = kda_graph_keyed
            ? kda_graph::segment_key(l_next.kda, kda_slot, snap, T, l_next.kda_side != nullptr)
            : 0;
        BoundGraph& bg = g.bridge_slots[(size_t) key];
        const bool rebuild = bg.seg.exec && (bg.r != R || bg.rn != Rn);
        const bool capture = !bg.seg.exec || rebuild;
        if (!kda_graph_keyed && !capture && l_next.kda &&
            !update_kda(bg.seg, g.bridge_kda, l_next, T, err)) return false;
        KdaGraphState* kda_arg = kda_graph_keyed ? nullptr : &g.bridge_kda;
        if (!run_graph(bg.seg, [&] {
            return decode_finish_enqueue(l, R, Rn, T, err) && decode_prefix_enqueue(kda_arg, l_next, Rn, R, T, err);
        }, err, rebuild)) {
            bg.r = bg.rn = nullptr;
            return false;
        }
        bg.r = R; bg.rn = Rn;
        if (!kda_graph_keyed) {
            kda_launched(g.bridge_kda, l_next, T);
        } else if (l_next.kda) {
            if (capture) ++kda_keyed_captures;
            ++kda_keyed_launches;
        }
        finish_h2d(l, T);
        if (capture) ++bridge_graphs;
        ++bridge_launches;
        return true;
    }

    /// W8-COPYADV: waits (bounded, and never past the real router's publish) for this layer's early router packet, then
    /// copies up to ea_kda / ea_mla of its predicted, non-resident, pinned, 5090-side experts into LRU slots on `xs`,
    /// ahead of the demand copies.  Order: experts predicted for more tokens first, then the better rank.  The experts
    /// graph waits on x_ev (recorded on xs after every copy of the layer), so a used slot has landed before it is read.
    bool early_issue(int il, Layer& l, int T, std::string& err) {
        ea_cur_n = 0;
        ++ea_layers;
        ECK(cudaEventRecord(ea_go, s));                   // submits the prefix graph's launch on WDDM (as router_wait)
        // a packet is this layer's when its sequence is new and it names (il, T): no host / device counter to keep in
        // step, and a stale or missed packet only costs the lead (the real router still decides)
        const uint32_t router_next = router_sequence + 1;
        const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(ea_us);
        int spins = 0;
        bool seen = false;
        for (;;) {
            const uint32_t sq = h_early->sequence;
            if (sq != early_sequence) {
                std::atomic_thread_fence(std::memory_order_acquire);
                _mm_lfence();
                if (*(volatile int32_t*) &h_early->layer == il && *(volatile int32_t*) &h_early->tokens == T) {
                    early_sequence = sq; seen = true; break;
                }
            }
            if (doorbell && h_router->sequence == router_next) break;   // the real router is out: no lead left
            _mm_pause();
            if ((++spins & 63) == 0 && std::chrono::steady_clock::now() >= until) break;
        }
        if (!seen) { ++ea_late; return true; }
        ++ea_seen;
        const int budget = std::min<int>(l.kda ? ea_kda : ea_mla, kPfMax);
        if (budget <= 0) return true;
        int32_t ids[kDecE];
        for (int i = 0; i < T * kExpertsUsed; ++i) ids[i] = ((volatile int32_t*) h_early->ids)[i];
        int cand[kDecE];
        const int nc = early_pf::candidates(ids, T, kExpertsUsed, ea_rank, kExperts, cand);
        const ArenaLayer& al = opt.arena->layer(il);
        for (int ci = 0; ci < nc && ea_cur_n < budget; ++ci) {
            const int e = cand[ci];
            if (v100 && v100->slot_of(il, e) >= 0) continue;
            if (slot_of[(size_t) il][(size_t) e] >= 0) { ++ea_resident; continue; }
            if (!opt.arena->pinned(il, e)) continue;
            // `s` has passed the previous layer's experts (this packet is published inside this layer's prefix
            // graph), so no kernel still reads an evicted slot; a take protects this layer's own experts
            const int32_t sl = lru_take(il, e);
            if (sl < 0) break;
            pf_fit(sl);
            BCK(cudaMemcpyAsync(slot_ptr(sl), opt.arena->blob(il, e), al.blob, cudaMemcpyHostToDevice, xs));
            h2d += al.blob;
            ea_cur[ea_cur_n++] = sl;
            ++ea_issued;
        }
        if (ea_cur_n > 0) BCK(cudaEventRecord(ea_sub, xs));   // "recording an event submits work on WDDM" (router_wait)
        return true;
    }
    /// W8-COPYADV: after the placement, an early copy the router did not select is evicted first; stderr every 4096
    /// early layers: the counters (cumulative).
    void early_settle() {
        for (int k = 0; k < ea_cur_n; ++k) lru_demote(ea_cur[k]);
        ea_cur_n = 0;
        if (ea_layers - ea_report >= 4096) {
            ea_report = ea_layers;
            std::fprintf(stderr, "glm early-pf: layers=%llu seen=%llu late=%llu issued=%llu used=%llu (%.1f%%) skipped_resident=%llu\n",
                         (unsigned long long) ea_layers, (unsigned long long) ea_seen, (unsigned long long) ea_late,
                         (unsigned long long) ea_issued, (unsigned long long) ea_used,
                         ea_issued ? 100.0 * (double) ea_used / (double) ea_issued : 0.0, (unsigned long long) ea_resident);
        }
    }

    /// Build 7c B7-3 (opt-in STRATA_GLM_TOKEN_PF): before L0 dense runs on a decode pass (T <= kDecT),
    /// select up to `tpf_cfg.budget` predicted experts for L3..L{2+layers} from `tpf_table`, reserve each
    /// with an explicit hold in `ea` (immune to eviction by intervening layers), and issue async H2D copies
    /// on `xs` after `tpf_go` (so P.R / d_graph_pos land first). Records `tpf_ev[li]` per layer on `xs`.
    bool tpf_issue(const int32_t* tokens, int T, std::string& err) {
        if (!tpf_on() || !bytes_on || !opt.arena || !opt.lru_cache) return true;
        token_pf::Candidate cand[token_pf::kMaxBudget];
        auto should_skip = [&](int il, int e) -> bool {
            if (il < 0 || il >= (int) L.size() || !L[(size_t) il].moe || !opt.arena->has(il)) return true;
            if (v100 && v100->slot_of(il, e) >= 0) return true;
            if (slot_of[(size_t) il][(size_t) e] >= 0) return true;
            if (!opt.arena->pinned(il, e)) return true;
            if (ea.peek({il, e}).has_value()) return true;
            return false;
        };
        const int nc = tpf_table.select(tokens, T, tpf_cfg.budget, cand, should_skip);
        ++tpf_tracker.rounds;
        if (nc <= 0) return true;
        ECK(cudaEventRecord(tpf_go, s));
        ECK(cudaStreamWaitEvent(xs, tpf_go, 0));
        int cur_li = -1;
        int cur_layer_copies = 0;
        auto finish_layer = [&]() -> bool {
            if (cur_li >= 0 && cur_layer_copies > 0) {
                BCK(cudaEventRecord(tpf_ev[(size_t) cur_li], xs));
                tpf_last = tpf_ev[(size_t) cur_li];
            }
            cur_layer_copies = 0;
            return true;
        };
        for (int ci = 0; ci < nc; ++ci) {
            const int il = cand[ci].layer;
            const int e = cand[ci].expert;
            const int li = tpf_cfg.layer_index(il);
            if (li < 0) continue;
            if (li != cur_li) {
                if (!finish_layer()) return false;
                cur_li = li;
            }
            set_policy(il, false);                         // W226 M2: speculative prefetch adds no heat
            const ArenaLayer& al = opt.arena->layer(il);
            const auto h = token_pf::reserve_held(
                ea, il, e, al.blob, ea_policy,
                [&](const ExpertAllocator::Allocation& a) {
                    int32_t& so = slot_of[(size_t) a.key.layer][(size_t) a.key.expert];
                    if (so == (int32_t) a.handle.index) so = -1;
                    if (a.handle.index < pf_flag.size()) {
                        pf_flag[a.handle.index] = 0;
                        pf_evidx[a.handle.index] = -1;
                    }
                },
                [&](const ExpertAllocator::Allocation& a) {
                    if (a.handle.index < pf_flag.size()) {
                        pf_flag[a.handle.index] = 0;
                        pf_evidx[a.handle.index] = -1;
                    }
                    slot_of[(size_t) a.key.layer][(size_t) a.key.expert] = (int32_t) a.handle.index;
                });
            if (h.index == ExpertAllocator::no_index) break;
            const int32_t sl = (int32_t) h.index;
            pf_fit(sl);
            tpf_tracker.record_issued(li, h, il, e);
            BCK(cudaMemcpyAsync(slot_ptr(sl), opt.arena->blob(il, e), al.blob, cudaMemcpyHostToDevice, xs));
            h2d += al.blob;
            ++cur_layer_copies;
        }
        if (!finish_layer()) return false;
        return true;
    }

    /// The routed experts, then native_moe_combine: sum_slot w * part in slot order, + the shared expert.
    /// Each selected expert is served by one of: the V100's static tier (started first, runs concurrently), the
    /// 5090's VRAM cache, a DMA from the pinned arena into a cache / staging slot (both computed by Strata's grouped
    /// native-expert kernel), or - with CPU threads - the CPU pool reading the arena in place while the GPUs work.
    /// Without an arena, experts come from the on-demand disk pool.
    bool moe_block(int il, Layer& l, int T, int& loads, std::string& err, DecodeGraphs* graph = nullptr) {
        if (T > kDecT || layer_major_active) return moe_batch(il, l, T, loads, err);
        const bool early = graph && early_on() && early_layer(l) && opt.arena && opt.lru_cache;   // W8-COPYADV (OFF: false; W245 C2: as decode_prefix)
        if (early && !early_issue(il, l, T, err)) return false;
        const int NE = T * kExpertsUsed;
        // decode prefetch only with room to spare: it must not evict a slot this layer's grouped call will read
        const int nl = T <= pf_max_t && opt.prefetch > 0 && opt.arena && n_slots >= 4 * (NE + opt.prefetch) ? next_moe(il) : -1;
        if (nl >= 0) {            // the next layer's router on this layer's input (each token), beside the router on `ps`
            ECK(cudaEventRecord(pr_go, s));
            ECK(cudaStreamWaitEvent(ps, pr_go, 0));
            gemv_f32((const float*) L[(size_t) nl].w("ffn_gate_inp.weight").p, xn, pred_logits, kExperts, kEmbd, T, 1.0f, ps);
            ECK(cudaMemcpyAsync(h_pred, pred_logits, (size_t) T * kExperts * sizeof(float), cudaMemcpyDeviceToHost, ps));
            ECK(cudaEventRecord(pr_done, ps));
        }
        if (opt.arena && !opt.lru_cache && T > 1) { err = "glm engine: the static cache decodes one token per pass"; return false; }
        // every expert of this call keeps its slot until the grouped call has read it: the pool must hold them all
        if (opt.arena && opt.lru_cache && n_slots < 2 * NE) { err = "glm engine: the VRAM cache is too small"; return false; }
        if (!opt.arena && opt.expert_slots < NE) { err = "glm engine: expert_slots is smaller than one pass's experts"; return false; }
        if (!graph) {
            route(xn, (const float*) l.w("ffn_gate_inp.weight").p, (const float*) l.w("exp_probs_b.bias").p, rlogits, rids, rw,
                   T, (float) model->hparams.expert_weights_scale, s);
            if (!router_readback(T, err)) return false;
        }
        const int32_t* ids = doorbell ? h_router->ids : hio->ids;
        const float* weights = doorbell ? h_router->rw : hio->rw;
        if (cpu || (v100 && !v100_xq)) d2h += (uint64_t) T * kEmbd * sizeof(float);
        if (v100_xq) d2h += (uint64_t) T * kEmbd / 32 * 36;
        {
            const auto t0 = std::chrono::steady_clock::now();
            if (!router_wait(err)) return false;
            sync_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }

        // placement (host only), then the PCIe copies first - the longest chain - then the V100, then the rest.
        // Entry i = t * 8 + r (token t, slot r) writes part i; the 5090's entries are grouped by expert (a verify
        // pass's two tokens often share experts: one copy, one weight read).
        DevTab& tb = hio->tab;
        CpuExpertEntry cpu_e[kExpertsUsed];
        int n_cpu = 0, n_remote = 0;
        bool remote[kDecE] = {};
        V100Entry re[kDecE];
        chain::Receipt receipt{};
        if (opt.rank_combine) {
            if (++rank_epoch == 0) { err="rank epoch exhausted"; return false; }
            receipt.epoch=rank_epoch;receipt.layer=il;receipt.tokens=T;
            // router_wait observes s after the preceding finish: its mapped Expected
            // reads have completed before this host write. Graphs retain only the alias,
            // so every replay checks the current epoch independently of the return packet.
            h_rank_expected[il]={rank_epoch,il,T};
        }
        V100Fold fold{};
        for (int t = 0; t < kDecT; ++t) fold.r0[t] = -1;
        if (v100)
            for (int i = 0; i < NE; ++i)
                if (v100->slot_of(il, ids[i]) >= 0) {
                    const int t = i / kExpertsUsed, r = i % kExpertsUsed;
                    remote[i] = true;
                    if (opt.rank_combine) ++receipt.k[t];
                    fold.mask[t] |= 1u << r;
                    if (fold.r0[t] < 0) fold.r0[t] = r;
                    re[n_remote++] = V100Entry{ids[i], t, i, weights[i]};
                }
        // W14-MISSSKIP (opt-in): which misses leave this pass's computation, and every entry's weight scale
        bool ms_skip[kDecE] = {};
        const bool ms_on = miss_skip_rank > 0 && opt.arena && opt.lru_cache && !(cpu && T == 1) && h_ms_scale;
        if (ms_on) {
            bool miss[kDecE] = {};
            for (int i = 0; i < NE; ++i) miss[i] = !remote[i] && slot_of[(size_t) il][(size_t) ids[i]] < 0;
            ++ms_layers;
            ms_skipped += (uint64_t) missskip::plan(NE, kExpertsUsed, ids, weights, miss, miss_skip_rank, miss_skip_renorm,
                                                    ms_skip, h_ms_scale, &ms_skipped_w, &ms_total_w);
            for (int i = NE; i < kDecE; ++i) h_ms_scale[i] = 1.0f;
            if (miss_skip_renorm)                         // the V100 rows carry their weight to the V100 side
                for (int k = 0; k < n_remote; ++k) re[k].weight *= h_ms_scale[re[k].output_slot];
        }
        // The V100 job first (its thread; Codex Q: its return ends ~1.5 ms a round after the 5090's experts), then the
        // 5090's placement and miss copies (measured +-0 to +0.5% decode vs after them).
        struct Drain {                                        // a posted V100 job is collected on every return
            V100Worker* w = nullptr;
            Impl& p;
            ~Drain() noexcept { if(w){auto failure=w->wait();if(!failure.empty() && p.broken.empty() && !p.cleanup_error)p.broken.swap(failure);} }
        } drain{nullptr,*this};
        auto post_v100 = [&] {
            if (n_remote <= 0) return;                        // the V100 (its thread): one weighted row per token
            v100w->post(il, v100_xq ? nullptr : h_x, v100_xq ? h_router->xq : nullptr, T, re, n_remote, opt.rank_combine?receipt.epoch:0);
            drain.w = v100w.get();
            v100_io += v100_xq ? (uint64_t) T * kEmbd / 32 * 36 : (uint64_t) T * kEmbd * sizeof(float);
            v100_n += n_remote;
        };
        post_v100();
        int ng = 0, gexp[kDecE], gcnt[kDecE], gent[kDecE][kDecT];
        for (int i = 0; i < NE; ++i) {
            if (remote[i]) continue;
            int g = 0;
            while (g < ng && gexp[g] != ids[i]) ++g;
            if (g == ng) { gexp[ng] = ids[i]; gcnt[ng++] = 0; }
            gent[g][gcnt[g]++] = i;
        }
        STRATA_TRANSFER_WORK(*this, strata_w_.begin_call(uint32_t(il), telemetry::Execution::DecodeMmvq);
            for (int g = 0; g < ng; ++g) strata_w_.intent(uint32_t(gexp[g]), uint32_t(gcnt[g])));
        int n_groups = 0, n_ent = 0;
        auto add_group = [&](uint8_t* ptr, int g) {
            tb.grp_ptr[n_groups] = (unsigned long long) ptr;
            tb.grp_start[n_groups] = n_ent;
            for (int k = 0; k < gcnt[g]; ++k) {
                tb.ent_dst[n_ent] = gent[g][k];
                tb.ent_tok[n_ent++] = gent[g][k] / kExpertsUsed;
            }
            tb.grp_start[++n_groups] = n_ent;
        };
        tb.grp_start[0] = 0;
        // GLM53FLASH-125 hit_first: the same groups also go to the H / A / B phase tables (the one table above stays
        // filled as before).  Only the pinned LRU decode path: no CPU entries, no static cache, no transfer telemetry.
        const int hf = hit_first && opt.arena && opt.lru_cache && !(cpu && T == 1) && !diag && hf_scr[0] ? hit_first : 0;
        HitFirstTables<DevTab> hft(hio->hf_tab, kExpertsUsed);
        unsigned hf_rec = 0;                              // this layer's records: bit 0 x_ev, bit 1 x_ev_a
        if (hf_check && h_hf_bad && *(volatile unsigned*) h_hf_bad) {
            err = "glm engine: hit_first check: " + std::to_string(*(volatile unsigned*) h_hf_bad) +
                  " words of parts differ from the one call";
            return false;
        }
        char dsrc[kDecE];                                 // W10-ROUTES: each entry's source (dr_file only)
        if (dr_file) for (int i = 0; i < NE; ++i) dsrc[i] = remote[i] ? 'V' : '?';
        auto dmark = [&](int g, char c) { if (dr_file) for (int k = 0; k < gcnt[g]; ++k) dsrc[gent[g][k]] = c; };
        bool copied = false;
        bool ea_hit = false;                              // W10-STACK: an early (W8-COPYADV) copy is read as a hit
        const int tpf_li = tpf_cfg.layer_index(il);       // Build 7c B7-3: >= 0 iff token_pf active on this layer
        bool tpf_hit = false;
        int pf_wait = -1;                                 // the last prefetch copy this layer uses
        if (opt.arena) {
            const ArenaLayer& al = opt.arena->layer(il);
            int misses = 0;
            for (int g = 0; g < ng; ++g) misses += slot_of[(size_t) il][(size_t) gexp[g]] < 0 && !(ms_on && ms_skip[gent[g][0]]);
            // a layer the driver refused to pin is left to the CPU: a pageable copy is slow and synchronous
            const bool use_cpu = cpu && T == 1;
            const int n_dma = !use_cpu ? misses : (int) (opt.dma_share * misses + 0.5f);
            int dma = 0;
            for (int g = 0; g < ng; ++g) {                                    // hits first: they become recent
                const int32_t sl = slot_of[(size_t) il][(size_t) gexp[g]];
                if (sl >= 0) lru_touch(sl);
            }
            for (int g = 0; g < ng; ++g) {
                const int e = gexp[g];
                const int32_t sl = slot_of[(size_t) il][(size_t) e];
                if (ms_on && ms_skip[gent[g][0]]) {           // W14-MISSSKIP: not copied, not computed (weight 0)
                    dmark(g, 'S');
                    continue;
                }
                if (sl >= 0) {
                    add_group(slot_ptr(sl), g);
                    if (hf) hft.add(0, (unsigned long long) slot_ptr(sl), gent[g], gcnt[g]);
                    STRATA_TRANSFER_WORK(*this, strata_w_.bind_group(uint32_t(g), uint32_t(sl)));
                    hits += gcnt[g];
                    dmark(g, 'H');
                    if ((size_t) sl < pf_flag.size() && pf_flag[(size_t) sl]) {
                        dmark(g, 'P');
                        ++pf_used;
                        pf_flag[(size_t) sl] = 0;
                        pf_wait = std::max<int>(pf_wait, pf_evidx[(size_t) sl]);
                    }
                    for (int k = 0; k < ea_cur_n; ++k)                     // W8-COPYADV: an early copy used
                        if (ea_cur[k] == sl) { ++ea_used; ea_hit = true; dmark(g, 'E'); ea_cur[k] = ea_cur[--ea_cur_n]; break; }
                    if (tpf_li >= 0 && tpf_tracker.mark_used(tpf_li, (uint32_t) sl)) tpf_hit = true;
                } else if (dma < n_dma && (!use_cpu || opt.arena->pinned(il, e))) {
                    // over PCIe on `xs`: into the least recently used slot (admitted) or a staging slot (static
                    // cache).  `s` was synchronized above, so every earlier kernel that read the evicted slot is done.
                    if (hf == 2 && dma == misses - 1) {   // hit_first 2: A waits for every copy before the last one
                        ECK(cudaEventRecord(x_ev_a, xs));
                        hf_rec |= 2u;
                    }
                    const int32_t taken = opt.lru_cache ? lru_take(il, e, -1, true) : 0;   // W226 M2: a demand miss
                    if (taken < 0) { err = "glm engine: no room in the byte cache for a decode miss"; return false; }
                    if (!bytes_on) STRATA_TRANSFER_WORK(*this, strata_w_.reserve(
                        uint32_t(opt.lru_cache ? taken : -1), uint32_t(il), uint32_t(e), telemetry::Cause::Demand,
                        opt.arena->pinned(il,e) ? telemetry::Origin::PinnedDirect : copier ? telemetry::Origin::Staged : telemetry::Origin::PageableDirect));
                    const int32_t strata_slot_ = opt.lru_cache ? taken : -1;
                    uint8_t* dst = opt.lru_cache ? slot_ptr(taken) : stage[dma];
                    if (opt.arena->pinned(il, e) || !copier) {
                        TRANSFER_BCK(*this, cudaMemcpyAsync(dst, opt.arena->blob(il, e), al.blob, cudaMemcpyHostToDevice, xs), strata_w_.issue(telemetry::lane::xs, STRATA_TRANSFER_OK));
                    } else {                      // outside the pinned arena: via a pinned staging buffer, not pageable
                        if (!stage_ring_owned()) {    // before the cursor, the slot's event and the copy
                            err = "glm engine: the staging ring is not the engine's (fast prefill holds it)";
                            return false;
                        }
                        const int k = stage_next;
                        stage_next = (stage_next + 1) % stage_bufs;
                        if (stage_used[k]) TRANSFER_BCK(*this, cudaEventSynchronize(stage_ev[k]), strata_w_.event_sync(telemetry::fence_id::stage0 + uint32_t(k), STRATA_TRANSFER_OK));   // dst is already registered
                        {telemetry::HostStageGuard strata_host_(diag);
                            if (!stage_copy(stage_buf[k], opt.arena->blob(il, e), al.blob)) {
                                err = "glm engine: the staging ring is not the engine's (fast prefill holds it)";
                                return false;
                            }}
                        TRANSFER_BCK(*this, cudaMemcpyAsync(dst, stage_buf[k], al.blob, cudaMemcpyHostToDevice, xs), strata_w_.issue(telemetry::lane::xs, STRATA_TRANSFER_OK));
                        TRANSFER_BCK(*this, cudaEventRecord(stage_ev[k], xs), strata_w_.record(telemetry::lane::xs, telemetry::fence_id::stage0 + uint32_t(k), STRATA_TRANSFER_OK));
                        stage_used[k] = true;
                    }
                    copied = true;
                    h2d += al.blob;
                    add_group(dst, g);
                    dmark(g, 'M');
                    if (hf) hft.add(hit_first_phase(hf, false, dma, misses), (unsigned long long) dst, gent[g], gcnt[g]);
                    STRATA_TRANSFER_WORK(*this, strata_w_.bind_group(uint32_t(g), uint32_t(strata_slot_)));
                    ++dma;
                    ++loads;
                } else {                                                      // T == 1: one entry
                    dmark(g, 'C');
                    cpu_e[n_cpu++] = CpuExpertEntry{opt.arena->blob(il, e), 0, gent[g][0]};
                }
            }
            if (copied) TRANSFER_BCK(*this, cudaEventRecord(x_ev, xs), strata_w_.record(telemetry::lane::xs, telemetry::fence_id::x_ev, STRATA_TRANSFER_OK));
            if (copied) hf_rec |= 1u;
            if (hf == 2 && !(hf_rec & 2u)) {              // no miss: x_ev_a completes at once (the graph waits on it)
                ECK(cudaEventRecord(x_ev_a, xs));
                hf_rec |= 2u;
            }
        } else {
            for (int g = 0; g < ng; ++g) {
                DevW G, Up, D;
                if (!expert(il, gexp[g], G, Up, D, loads, err)) return false;
                add_group((uint8_t*) G.p, g);
                dmark(g, 'D');
            }
        }
        if (dr_file) {                                    // W10-ROUTES: one line per decode MoE layer (host only)
            std::fprintf(dr_file, "D %llu %lld %c %d %d ", (unsigned long long) dr_pass, (long long) dr_pos, dr_kind, il, T);
            for (int t = 0; t < T; ++t) std::fprintf(dr_file, t ? ",%d" : "%d", t < dr_T ? dr_tok[t] : -1);
            for (int i = 0; i < NE; ++i)
                std::fprintf(dr_file, i % kExpertsUsed ? " %d%c:%.5g" : " | %d%c:%.5g", ids[i], dsrc[i],
                             (double) weights[i]);       // W14-ROUTEW (v2): the router weight combine uses
            std::fputc('\n', dr_file);
        }
        if (early) early_settle();                        // W8-COPYADV: unused early copies are evicted first
        if (tpf_li >= 0) {                                // Build 7c B7-3: record decode routes and release layer holds
            if (tpf_pass_T == T) tpf_table.update(il, tpf_pass_tok, T, ids);
            tpf_tracker.settle_layer(tpf_li, ea, bytes_on && broken.empty());
        }
        for (int32_t sl : pf_slots) {                     // prefetched for this layer but not selected: evict first
            if (pf_flag[(size_t) sl]) { pf_flag[(size_t) sl] = 0; lru_demote(sl); }
            pf_evidx[(size_t) sl] = -1;
        }
        pf_slots.clear();
        if (pf_wait >= 0) ECK(cudaStreamWaitEvent(s, pf_cev[pf_set][pf_wait], 0));   // the used copies have landed
        // W10-STACK: hit_first's H phase reads hits with no wait on x_ev; an early copy (on xs, before ea_sub) read as a
        // hit must have landed first (as the prefetch's pf_wait above).  Only hit_first with early-pf: else unchanged.
        if (hf && ea_hit) ECK(cudaStreamWaitEvent(s, ea_sub, 0));
        // Build 7c B7-3: a token-pf copy on xs read as a hit (in H phase or non-graph 0-miss compute) must have landed first.
        if (tpf_hit) ECK(cudaStreamWaitEvent(s, tpf_ev[(size_t) tpf_li], 0));
        if (pf_issued > 0) {                              // a demoted slot may be reused only after its copy
            ECK(cudaStreamWaitEvent(xs, pf_cev[pf_set][pf_issued - 1], 0));
            pf_issued = 0;
        }
        // W219-B1: step 6 (the prefetch) as one lambda, issued here (default) or right after the experts launch
        // (pf_after_launch).  It shares no host state with the launch and adds / removes no device edge: pf_go and
        // x_ev are both records on xs with no xs op between them, cs waits only on pf_go (DESIGN w240 §1.1).
        auto issue_prefetch = [&]() -> bool {
        if (nl >= 0) {                                    // prefetch the next layer's predicted experts on `cs`
            // after this layer's demand copies (they are on the critical path; the prefetch overlaps the compute)
            ECK(cudaEventRecord(pf_go, xs));
            ECK(cudaStreamWaitEvent(cs, pf_go, 0));
            ECK(cudaEventSynchronize(pr_done));           // the prediction (off the router's path, normally done)
            std::vector<std::pair<float, int>> sc((size_t) kExperts);
            for (int e = 0; e < kExperts; ++e) {          // the best of the pass's tokens
                float lg = h_pred[e];
                for (int t = 1; t < T; ++t) lg = std::max(lg, h_pred[(size_t) t * kExperts + e]);
                sc[(size_t) e] = {1.0f / (1.0f + std::exp(-lg)) + bias_host[(size_t) nl][(size_t) e], e};
            }
            std::partial_sort(sc.begin(), sc.begin() + opt.prefetch, sc.end(),
                              [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
            const ArenaLayer& nal = opt.arena->layer(nl);
            int issued = 0;
            pf_set ^= 1;
            for (int k = 0; k < opt.prefetch && issued < kPfMax; ++k) {
                if (opt.prefetch_budget > 0 && issued >= opt.prefetch_budget) break;
                const int e = sc[(size_t) k].second;
                if (v100 && v100->slot_of(nl, e) >= 0) continue;
                const int32_t sl = slot_of[(size_t) nl][(size_t) e];
                if (sl >= 0) { lru_touch(sl, false); continue; }   // W226 M1: a predicted use is not a use
                if (!opt.arena->pinned(nl, e)) continue;
                // this layer's grouped call may still read its experts: the byte cache protects both layers
                const int32_t ns = lru_take(nl, e, il);
                if (ns < 0) break;
                pf_fit(ns);
                BCK(cudaMemcpyAsync(slot_ptr(ns), opt.arena->blob(nl, e), nal.blob, cudaMemcpyHostToDevice, cs));
                BCK(cudaEventRecord(pf_cev[pf_set][issued], cs));
                pf_last = pf_cev[pf_set][issued];
                h2d += nal.blob;
                pf_flag[(size_t) ns] = 1;
                pf_evidx[(size_t) ns] = (int16_t) issued;
                pf_slots.push_back(ns);
                ++issued;
            }
            pf_issued = issued;
            pf_n += issued;
        }
        return true;
        };
        const bool pf_late = pf_after_launch;             // fixed for this layer
        if (!pf_late && !issue_prefetch()) return false;
        // the 5090's share: the shared expert first (it overlaps the expert copies), then the entry tables and the
        // grouped call.  The tables' small H2D queues behind the bulk copies on the copy engine: issued before the
        // shared expert it held that back for the whole transfer (Task L: kernel / copy overlap was 0).
        tb.n_groups = n_groups;
        const ExpertRole* rg = model->expert_role(il, Role::gate);
        const ExpertRole* rd = model->expert_role(il, Role::down);
        K::NativeExpertLayout E = K::native_expert_layout(rg->type, rd->type, kEmbd, kFfExpert);
        E.clamp = l.clamp_exp;
        if (graph && !copied) TRANSFER_BCK(*this, cudaEventRecord(x_ev, xs), strata_w_.record(telemetry::lane::xs, telemetry::fence_id::x_ev, STRATA_TRANSFER_OK)); // every replay waits on this layer's recorded generation
        if (graph && !copied) hf_rec |= 1u;
        if (hf) {   // GLM53FLASH-125: a wait on an event not recorded for this layer would read slots before their copy
            if ((graph || copied) && !(hf_rec & 1u)) { err = "glm engine: hit_first: x_ev not recorded"; return false; }
            if (hf == 2 && !(hf_rec & 2u)) { err = "glm engine: hit_first: x_ev_a not recorded"; return false; }
            if (!hft.caps_ok(T)) { err = "glm engine: hit_first: a phase table exceeds its capacity"; return false; }
        }
        auto compute = [&] {
            if (!v100_xq) K::quantize_q8_1_rows(xn, T, kEmbd, xq, s);   // else router_readback did
            if (!ffn(l.w("ffn_gate_shexp.weight"), l.w("ffn_up_shexp.weight"), l.w("ffn_down_shexp.weight"),
                     l.clamp_shexp, shared_, err, T)) return false;
            if (!upload_packet(dtab, &hio->tab, hio_dev ? &hio_dev->tab : nullptr, sizeof(DevTab), err)) return false;
            if (ms_on) {                                  // W14-MISSSKIP (opt-in)
                if (!upload_packet(d_ms_scale, h_ms_scale, h_ms_scale_dev, kDecE * sizeof(float), err)) return false;
                miss_skip_scale_kernel<<<(unsigned) NE, 256, 0, s>>>(rw, d_ms_scale, parts, kEmbd);
                ECK(cudaGetLastError());
            }
            if (copied || graph) STRATA_TRANSFER_ECK(*this, cudaStreamWaitEvent(s, x_ev, graph ? cudaEventWaitExternal : 0), strata_w_.wait(telemetry::lane::s, telemetry::fence_id::x_ev, STRATA_TRANSFER_OK));
            // Fixed decode capacity, dynamic group counts / entry tables live in dtab (no routing captured by value).
            STRATA_TRANSFER_WORK(*this, strata_w_.use_attempt());
            K::native_expert_grouped_mmvq(E, dtab->grp_ptr, dtab->grp_start, &dtab->n_groups, dtab->ent_dst,
                                          dtab->ent_tok, NE, NE, xq, grp_scratch, parts, s);
            STRATA_TRANSFER_WORK(*this, strata_w_.use_returned());
            return true;
        };
        // GLM53FLASH-125: H (no wait), wait, A, [wait, B]: the same per-entry kernels, each phase its own table / scratch
        auto compute_hf = [&] {
            if (!v100_xq) K::quantize_q8_1_rows(xn, T, kEmbd, xq, s);   // else router_readback did
            if (!ffn(l.w("ffn_gate_shexp.weight"), l.w("ffn_up_shexp.weight"), l.w("ffn_down_shexp.weight"),
                     l.clamp_shexp, shared_, err, T)) return false;
            if (!upload_packet(dtab_hf, hio->hf_tab, hio_dev ? hio_dev->hf_tab : nullptr,
                               kHitFirstPhases * sizeof(DevTab), err)) return false;
            if (ms_on) {                                  // W14-MISSSKIP (opt-in)
                if (!upload_packet(d_ms_scale, h_ms_scale, h_ms_scale_dev, kDecE * sizeof(float), err)) return false;
                miss_skip_scale_kernel<<<(unsigned) NE, 256, 0, s>>>(rw, d_ms_scale, parts, kEmbd);
                ECK(cudaGetLastError());
            }
            const unsigned flag = graph ? cudaEventWaitExternal : 0;
            auto grouped = [&](int p) {
                int cg = 0, ce = 0;
                hit_first_caps(p, T, kExpertsUsed, cg, ce);
                DevTab* d = dtab_hf + p;
                K::native_expert_grouped_mmvq(E, d->grp_ptr, d->grp_start, &d->n_groups, d->ent_dst, d->ent_tok, cg, ce,
                                              xq, hf_scr[p], parts, s);
            };
            grouped(0);
            if (copied || graph) ECK(cudaStreamWaitEvent(s, hf == 2 ? x_ev_a : x_ev, flag));
            grouped(1);
            if (hf == 2) {
                if (copied || graph) ECK(cudaStreamWaitEvent(s, x_ev, flag));
                grouped(2);
            }
            if (hf_check) {                               // today's one call on the one table, then the compare
                if (!upload_packet(dtab, &hio->tab, hio_dev ? &hio_dev->tab : nullptr, sizeof(DevTab), err)) return false;
                K::native_expert_grouped_mmvq(E, dtab->grp_ptr, dtab->grp_start, &dtab->n_groups, dtab->ent_dst,
                                              dtab->ent_tok, NE, NE, xq, hf_check_scr, parts_shadow, s);
                hit_first_compare_kernel<<<(unsigned) NE, 256, 0, s>>>(parts, parts_shadow, dtab->grp_start, &dtab->n_groups,
                                                                       dtab->ent_dst, kEmbd, d_hf_bad);
                ECK(cudaGetLastError());
            }
            return true;
        };
        auto run_compute = [&] { return hf ? compute_hf() : compute(); };
        if (graph) {
            if (!run_graph(graph->experts, run_compute, err, graph->experts.exec && graph->hit_first != hf)) return false;
            graph->hit_first = hf;
        } else if (!run_compute()) return false;
        // W219-B1: a failure here returns with the experts already on `s`; the pass fails (guarded: needs_reset, BCK:
        // broken) and reset_sequence synchronizes s / xs / ss / cs / ps before any slot is released or reused.
        if (pf_late && !issue_prefetch()) return false;
        if (graph && h_return) {
            h_return->meta = {};
            for (int t = 0; t < kDecT; ++t) h_return->meta.fold.r0[t] = -1;
        }
        auto returned_row = [&](int dst, const float* row) {
            const int r = h_return->meta.count++;
            h_return->meta.dst[r] = dst;
            std::memcpy(h_return->rows + (size_t) r * kEmbd, row, kEmbd * sizeof(float));
        };
        if (n_cpu > 0) {
            const auto t0 = std::chrono::steady_clock::now();
            cpu->compute(cpu_fmt[(size_t) il], cpu_e, (size_t) n_cpu, h_x, 1, h_parts, kExpertsUsed);
            cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            cpu_n += n_cpu;
            for (int i = 0; i < n_cpu; ++i) {
                const int r = cpu_e[i].output_slot;
                if (graph) returned_row(r, h_parts + (size_t) r * kEmbd);
                else {
                    ECK(cudaMemcpyAsync(parts + (size_t) r * kEmbd, h_parts + (size_t) r * kEmbd, kEmbd * sizeof(float),
                                        cudaMemcpyHostToDevice, s));
                    h2d += kEmbd * sizeof(float);
                }
            }
        }
        if (n_remote > 0) {                                   // each token's V100 row into its first V100 slot's part
            const auto t0 = std::chrono::steady_clock::now();
            std::string verr = v100w->wait();

            drain.w = nullptr;
            v100_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!verr.empty()) {

                if (broken.empty() && !cleanup_error) broken.swap(verr);

                unusable(err);return false;

            }
            const float* rows = v100->results();
            if (opt.rank_combine) {
                if (!v100w->completed(receipt.epoch,il,T)) { err="rank stale/incomplete worker return";return false; }
                if (!rows || v100->result_rows() != (v100_rows ? n_remote : T)) { err="rank return row count"; return false; }
                receipt.mode=v100_rows?chain::Mode::rows:chain::Mode::weighted;
                for(int t=0;t<T;++t)if(receipt.k[t])receipt.valid |= 1u<<t;
            }
            if (v100_rows) {                                  // one row per expert into its own slot's part
                for (int i = 0; i < v100->result_rows(); ++i) {
                    if (graph) returned_row(v100->output_slot(i), rows + (size_t) i * kEmbd);
                    else ECK(cudaMemcpyAsync(parts + (size_t) v100->output_slot(i) * kEmbd, rows + (size_t) i * kEmbd,
                                             kEmbd * sizeof(float), cudaMemcpyHostToDevice, s));
                }
                if (!graph) h2d += (uint64_t) v100->result_rows() * kEmbd * sizeof(float);
                v100_io += (uint64_t) v100->result_rows() * kEmbd * sizeof(float);
            } else {
                for (int t = 0; t < T; ++t) {
                    if (fold.r0[t] < 0) continue;
                    if (graph) returned_row(opt.rank_combine ? t : t * kExpertsUsed + fold.r0[t], rows + (size_t) t * kEmbd);
                    else {
                        ECK(cudaMemcpyAsync((opt.rank_combine ? rank_prefix + (size_t)t*kEmbd : parts + (size_t) (t * kExpertsUsed + fold.r0[t]) * kEmbd), rows + (size_t) t * kEmbd,
                                            kEmbd * sizeof(float), cudaMemcpyHostToDevice, s));
                        h2d += kEmbd * sizeof(float);
                    }
                    v100_io += kEmbd * sizeof(float);
                }
                if (graph && !opt.rank_combine) h_return->meta.fold = fold;
                else if (!opt.rank_combine) v100_fold_kernel<<<dim3(kEmbd / 256, T * kExpertsUsed), 256, 0, s>>>(rw, parts, fold, T);
            }
        }
        if (opt.rank_combine) {
            receipt.complete=true;
            if (!chain::valid(receipt,h_rank_expected[il])) { err="rank invalid return receipt";return false; }
            if (graph && h_return) h_return->meta.receipt=receipt;
            else {
                *h_rank_receipt=receipt;
                ECK(cudaMemcpyAsync(rank_receipt,h_rank_receipt,sizeof(chain::Receipt),cudaMemcpyHostToDevice,s));
            }
        }
        if (!graph) {
            if (opt.rank_combine) rank_combine_layer(il,T,rank_receipt);
            else if (T == 1) K::native_moe_combine(parts, rw, shared_, Y, kEmbd, kExpertsUsed, s);
            else K::native_moe_combine_multi(parts, rw, shared_, Y, kEmbd, kExpertsUsed, T, s);
        }
        return true;
    }

    /// T > 1 (a prompt chunk): every expert the chunk selects is one group of its (token, slot) entries, computed
    /// by one grouped call - an expert's weights are read once for all the tokens that chose it.  Every expert must
    /// be in VRAM: a cache hit, or a copy over PCIe into the LRU pool (admitted; a V100-owned expert's slot is handed
    /// back to the LRU tail after the call, so the prompt does not fill the 5090 with the V100's experts).  The CPU
    /// and the V100 serve single tokens only (T <= 4) and sit out here.  Without an arena: the disk pool.
    bool moe_batch(int il, Layer& l, int T, int& loads, std::string& err,
                   PromptOverlap* overlap=nullptr, const std::atomic<bool>* stop=nullptr) {
        PromptTrace trace(opt.prompt_trace,"GLM.prompt.MoE");
        router(xn, (const float*) l.w("ffn_gate_inp.weight").p, (const float*) l.w("exp_probs_b.bias").p, rlogits, rids, rw,
               T, (float) model->hparams.expert_weights_scale, s);
        std::vector<int32_t> ids((size_t) T * kExpertsUsed);
        {
            struct Range {                                // popped on every return (Codex R-6)
                Range() { nvtxRangePushA("prompt: router sync"); }
                ~Range() { nvtxRangePop(); }
            } range;
            if (h_ids_seq && !ids_copy && ids_doorbell) { // switch "ids_doorbell": no event record, a completion word
                const int n = T * kExpertsUsed;
                const uint32_t expected = ids_next_sequence();
                // Ordinary payload sentinel, before launch; valid ids are [0, kExperts).  The completion sentinel
                // is separate and uses the same atomic path as publication and polling (no raw word accesses).
                std::memset(h_ids, 0xff, (size_t) n * sizeof(int32_t));
                IdsCompletionAtomic(*h_ids_seq).store(kIdsUnpublished, cuda::memory_order_release);
                ids_publish_kernel<<<1, 256, 0, s>>>(d_ids, rids, n, d_ids_seq, expected);
                if (stage_trace) stage_trace->put(0, StageTrace::ids_rec, il, 4);
                if (stage_trace) stage_trace->put(0, StageTrace::ids_wait_b, il, 4);
                bool fell_back = false, natural_timeout = false;
                if (!ids_doorbell_wait(expected, fell_back, natural_timeout, err, il, T)) return false;
                if (stage_trace) stage_trace->put(0, StageTrace::ids_wait_e, il, 4, fell_back ? 1 : 0);
                if (!ids_doorbell_read(expected, ids, fell_back, err)) return false;
                if (ids_doorbell_verify && !ids_doorbell_check(expected, ids, fell_back, err)) return false;
                if (natural_timeout) ids_doorbell_disable_on_timeout(); // only after successful sync + valid data
            } else if (h_ids && !ids_copy) {              // written by a kernel into mapped memory: no copy engine
                const int n = T * kExpertsUsed;
                const int poll = ids_db_auto_disabled ? 0 : ids_poll; // auto OFF always uses the old event wait
                if (poll >= 2) std::memset(h_ids, 0xff, (size_t) n * sizeof(int32_t));   // the sentinel -1 (ids >= 0)
                copy_i32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(d_ids, rids, n);
                if (stage_trace) stage_trace->put(0, StageTrace::ids_rec, il, poll);
                if (poll != 3) ECK(cudaEventRecord(ids_ev, s));
                if (stage_trace) stage_trace->put(0, StageTrace::ids_wait_b, il, poll);
                bool fell_back = false;
                if (poll == 0) ECK(cudaEventSynchronize(ids_ev));
                else if (!ids_poll_wait(poll, n, fell_back, err)) return false;
                if (stage_trace) stage_trace->put(0, StageTrace::ids_wait_e, il, poll, fell_back ? 1 : 0);
                std::memcpy(ids.data(), h_ids, ids.size() * sizeof(int32_t));
            } else {
                ECK(cudaMemcpyAsync(ids.data(), rids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
                STRATA_TRANSFER_ECK(*this, cudaStreamSynchronize(s), strata_w_.stream_sync(telemetry::lane::s, STRATA_TRANSFER_OK));
            }
        }
        if (route_dump) {                                 // STRATA_GLM_DUMP_ROUTES: per expert, its rows in this pass
            std::vector<int> n(kExperts, 0);
            for (int32_t e : ids) ++n[(size_t) e];
            std::fprintf(route_dump, "%d %d", il, T);
            for (int e = 0; e < kExperts; ++e)
                std::fprintf(route_dump, " %d:%d:%d:%d", e, n[(size_t) e], v100 && v100->slot_of(il, e) >= 0 ? 1 : 0,
                             opt.arena && opt.arena->pinned(il, e) ? 1 : 0);
            std::fprintf(route_dump, "\n");
        }
        // group the entries by expert (in order of first use)
        std::vector<int> first(kExperts, -1), order;
        std::vector<std::vector<int32_t>> ents;          // per group: entry indices t * 8 + r
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < kExpertsUsed; ++r) {
                const int e = ids[(size_t) t * kExpertsUsed + r];
                if (first[e] < 0) { first[e] = (int) order.size(); order.push_back(e); ents.emplace_back(); }
                ents[(size_t) first[e]].push_back(t * kExpertsUsed + r);
            }
        const int U = (int) order.size();
        STRATA_TRANSFER_WORK(*this, strata_w_.begin_call(uint32_t(il), telemetry::Execution::BatchGrouped);
            for (int g = 0; g < U; ++g) strata_w_.intent(uint32_t(order[(size_t) g]), uint32_t(ents[(size_t) g].size())));
        h_bptr.resize((size_t) U);
        h_bstart.assign(1, 0);
        h_btok.clear();
        h_bdst.clear();
        std::vector<SlotRef> temp;                        // V100-owned experts copied into LRU slots for this call
        // this layer's experts copied ahead (and its V100 temps): a layer-major prompt owns its lease itself
        Bpf* mine = (layer_major_active || layer_group_active) ? nullptr : bpf_of(il);
        if (mine) temp.swap(mine->temp);
        if (opt.arena) {
            for (int e : order) if (slot_of[(size_t) il][(size_t) e] >= 0) lru_touch(slot_of[(size_t) il][(size_t) e], false);
            if (U > n_slots - kExpertsUsed) { err = "glm engine: the VRAM cache is smaller than one layer's experts"; return false; }
        } else if (U > opt.expert_slots) {
            err = "glm engine: expert_slots is smaller than one prompt chunk's experts";
            return false;
        }
        if(layer_group_active && group_lease_fault_armed && !order.empty()) {
            // One-shot lease-loss test: retire a selected expert after chunk0.
            group_lease_fault_armed=false;
            const int32_t slot=slot_of[size_t(il)][size_t(order.front())];
            if(slot>=0) {const SlotRef ref=slot_ref(slot);lru_release(ref.sl,ref.gen);}
        }
        // GLMNEXT-26 W239 build 5 Part 1 (STRATA_GLM_MOE_BATCH_STAGE=1, default OFF; DESIGN_BUILD5 sec.1 + W238 M1/M2/S1-S3).
        // A chunk with demand misses and no sweep (sweep_cur < 0 and pass()'s own sweep expression false, no copy-ahead
        // entry for this layer: the stager has no job) copies them on xs (pinned, or unstaged) and through the staging
        // ring on ss (pageable) instead of on s, and the shared expert's FFN runs on s meanwhile.  The reservations (LRU
        // order), the bytes, the tables and the expert / combine kernels are the ones below; only the copy streams and
        // the FFN's place in the stream change.  Not with transfer diagnostics, layer-major / group, overlap; all hits:
        // the path as it was.
        bool demand_stage = false;
        if (moe_batch_stage && opt.arena && opt.lru_cache && !overlap && !(layer_major_active || layer_group_active) &&
            sweep_cur < 0 && !(T >= bpf_t && batch_prefetch_fits()) && !mine && !diag && xs && demand_go && demand_ev_x &&
            demand_ev_s)
            for (int e : order) if (slot_of[(size_t) il][(size_t) e] < 0) { demand_stage = true; break; }
        const bool can_stage_pageable = demand_stage && copier && ss && stage_bufs > 0 && stage_alloc >= stage_bufs;
        struct DemandStaged { int32_t sl; int e; uint8_t* dst; };
        std::vector<DemandStaged> demand_staged;          // pageable misses reserved, copied in phase 3 (lru_take order)
        bool copied_x = false, copied_s = false;
        // W238 M1: before an error return that leaves the engine recoverable, every reserved slot has its copy issued
        // (as today, where the copy on s follows each reservation): the staged slots not yet copied go straight over xs.
        // Only a failure of that copy itself marks the engine broken.
        auto demand_flush = [&]() -> bool {
            const ArenaLayer& al = opt.arena->layer(il);
            for (const DemandStaged& st : demand_staged)
                BCK(cudaMemcpyAsync(st.dst, opt.arena->blob(il, st.e), al.blob, cudaMemcpyHostToDevice, xs));
            demand_staged.clear();
            return true;
        };
        auto demand_fail = [&]() -> bool {                // the recoverable return false of the path below, after the flush
            const std::string why = err;
            if (demand_flush()) err = why;
            return false;
        };
        if (demand_stage) {           // before any reservation (Codex V-2): xs / ss after every earlier reader on s
            ECK(cudaEventRecord(demand_go, s));
            ECK(cudaStreamWaitEvent(xs, demand_go, 0));
        }
        for (int g = 0; g < U; ++g) {
            const int e = order[(size_t) g];
            if (opt.arena) {
                const ArenaLayer& al = opt.arena->layer(il);
                int32_t sl = slot_of[(size_t) il][(size_t) e];
                if (sl >= 0) {
                    ++hits;
                } else {
                    if(layer_major_active||layer_group_active){err="layer-major expert lease lost";return false;}
                    sl = lru_take(il, e);
                    if (sl < 0) {
                        err = "glm engine: no room in the byte cache for a prompt layer";
                        if (demand_stage) return demand_fail();   // W238 M1: recoverable, as OFF
                        return false;
                    }
                    if (!bytes_on) STRATA_TRANSFER_WORK(*this, strata_w_.reserve(uint32_t(sl), uint32_t(il), uint32_t(e), telemetry::Cause::Demand,
                        opt.arena->pinned(il,e) ? telemetry::Origin::PinnedDirect : telemetry::Origin::PageableDirect));
                    if (demand_stage) {           // W239 Part 1 phase 1: no host wait here (W238 S3: the same TRANSFER_BCK)
                        if (opt.arena->pinned(il, e) || !can_stage_pageable) {
                            TRANSFER_BCK(*this, cudaMemcpyAsync(slot_ptr(sl), opt.arena->blob(il, e), al.blob, cudaMemcpyHostToDevice, xs), strata_w_.issue(telemetry::lane::xs, STRATA_TRANSFER_OK));
                            copied_x = true;
                        } else {
                            demand_staged.push_back({sl, e, slot_ptr(sl)});
                        }
                    } else
                    TRANSFER_BCK(*this, cudaMemcpyAsync(slot_ptr(sl), opt.arena->blob(il, e), al.blob, cudaMemcpyHostToDevice, s), strata_w_.issue(telemetry::lane::s, STRATA_TRANSFER_OK));
                    h2d += al.blob;
                    ++loads;
                    if (v100 && v100->slot_of(il, e) >= 0) temp.push_back(slot_ref(sl));
                }
                h_bptr[(size_t) g] = (unsigned long long) slot_ptr(sl);
                STRATA_TRANSFER_WORK(*this, strata_w_.bind_group(uint32_t(g), uint32_t(sl)));
            } else {
                DevW G, Up, D;
                if (!expert(il, e, G, Up, D, loads, err)) return false;
                h_bptr[(size_t) g] = (unsigned long long) G.p;
            }
            for (int32_t en : ents[(size_t) g]) { h_btok.push_back(en / kExpertsUsed); h_bdst.push_back(en); }
            h_bstart.push_back((int32_t) h_btok.size());
        }
        h_bn = U;
        if (overlap) {
            PromptLease& current = overlap->current;
            if (current.layer != il || !current.recorded) { err="overlap current lease is not ready"; return false; }
            if (!current.waited) { ECK(cudaStreamWaitEvent(s,current.ready,0)); current.waited=true; }
            if (!current.next_issued) {
                const int next=next_moe(il);
                if(next>=0 && !prompt_preload(*overlap,next,err,stop))return false;
                current.next_issued=true;
            }
        }
        if (mine) {                                       // this layer's experts copied ahead must have landed
            if (mine->pending) ECK(cudaStreamWaitEvent(s, mine->ev, 0));
            if (mine->staged_state.load() != 0) {         // its staged copies, once the stager has issued them
                nvtxRangePushA("prompt: wait stager");
                if (stage_trace) stage_trace->put(0, StageTrace::sw_b, il);
                const bool issued = stager_wait(mine);
                if (stage_trace) stage_trace->put(0, StageTrace::sw_e, il, issued ? 0 : -1);
                nvtxRangePop();
                if (!issued) {                 // slots reserved but never filled: unusable from now on
                    broken = "staged expert copies failed";
                    err = "glm engine: " + broken;
                    return false;
                }
                ECK(cudaStreamWaitEvent(s, mine->ev_s, 0));
                mine->staged_state.store(0);
            }
            mine->pending = false;
            mine->layer = -1;
        }
        // this layer's group tables before the next layer's bulk copies: the 5090 has one copy engine (WDDM), so
        // tables queued behind ~2 GB of next-layer copies would hold this layer's experts back (Task P;
        // STRATA_GLM_META_LATE=1: the old order, A/B)
        auto tables = [&] {
            ECK(cudaMemcpyAsync(bgrp_ptr, h_bptr.data(), (size_t) U * sizeof(unsigned long long), cudaMemcpyHostToDevice, s));
            ECK(cudaMemcpyAsync(bgrp_start, h_bstart.data(), h_bstart.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            ECK(cudaMemcpyAsync(bent_tok, h_btok.data(), h_btok.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            ECK(cudaMemcpyAsync(bent_dst, h_bdst.data(), h_bdst.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            ECK(cudaMemcpyAsync(bn_groups, &h_bn, sizeof(int32_t), cudaMemcpyHostToDevice, s));
            return true;
        };
        if (demand_stage) {
            // overlap / mine are null here: nothing above waited or issued for this layer
            auto demand_ck = [&](cudaError_t r, const char* what) -> bool {
                if (r == cudaSuccess) return true;
                err = std::string(what) + ": " + cudaGetErrorString(r);
                return false;
            };
            // phase 2 (W238 S1): independent work on s while xs copies - the q8_1 rows of xn, then the shared expert's
            // FFN (reads xn, writes fg / fu / fh / q8 / q8x / shared_; the expert call reads xq / tables / slots), then a
            // submission flush.  The tables come in phase 4: their small H2D would queue behind the xs copies on the
            // 5090's one copy engine and hold the FFN back.
            if (copied_x && !demand_ck(cudaEventRecord(demand_ev_x, xs), "cudaEventRecord(demand_ev_x, xs)")) return demand_fail();
            K::quantize_q8_1_rows(xn, T, kEmbd, xq, s);
            if (!ffn(l.w("ffn_gate_shexp.weight"), l.w("ffn_up_shexp.weight"), l.w("ffn_down_shexp.weight"), l.clamp_shexp,
                     shared_, err, T))
                return demand_fail();
            const cudaError_t sq = cudaStreamQuery(s);
            if (sq != cudaSuccess && sq != cudaErrorNotReady && !demand_ck(sq, "cudaStreamQuery(s)")) return demand_fail();
            // phase 3 (W238 S2): the pageable misses through the staging ring on ss (moe_block's ring protocol); the
            // stager has no job without a sweep, drained here so that this holds by code
            if (!demand_staged.empty()) {
                if (!stage_ring_owned()) {        // before the ss wait, the cursor, the slots' events and the copies
                    err = "glm engine: the staging ring is not the engine's (fast prefill holds it)";
                    return demand_fail();
                }
                stager_drain();
                if (!demand_ck(cudaStreamWaitEvent(ss, demand_go, 0), "cudaStreamWaitEvent(ss, demand_go)")) return demand_fail();
                const ArenaLayer& al = opt.arena->layer(il);
                for (const DemandStaged& st : demand_staged) {
                    const int k = stage_next;
                    stage_next = (stage_next + 1) % stage_bufs;
                    if (stage_used[k]) BCK(cudaEventSynchronize(stage_ev[k]));   // st.dst is already registered
                    if (!stage_copy(stage_buf[k], opt.arena->blob(il, st.e), al.blob)) {
                        err = "glm engine: the staging ring is not the engine's (fast prefill holds it)";
                        return demand_fail();
                    }
                    BCK(cudaMemcpyAsync(st.dst, stage_buf[k], al.blob, cudaMemcpyHostToDevice, ss));
                    BCK(cudaEventRecord(stage_ev[k], ss));
                    stage_used[k] = true;
                }
                demand_staged.clear();
                BCK(cudaEventRecord(demand_ev_s, ss));
                copied_s = true;
            }
            // phase 4 (W238 M2 / S1): the tables, s waits for both copy streams, then the expert call below as it is
            if (!tables()) return false;
            if (copied_x) ECK(cudaStreamWaitEvent(s, demand_ev_x, 0));
            if (copied_s) ECK(cudaStreamWaitEvent(s, demand_ev_s, 0));
        } else if (!tables()) return false;
        std::vector<Bpf*> fresh;                          // the next layers', overlapping this layer's compute
        if (!(layer_major_active || layer_group_active) && T >= bpf_t && batch_prefetch_fits() &&
            !batch_prefetch_ahead(il, fresh, err)) return false;
        const ExpertRole* rg = model->expert_role(il, Role::gate);
        const ExpertRole* rd = model->expert_role(il, Role::down);
        K::NativeExpertLayout E = K::native_expert_layout(rg->type, rd->type, kEmbd, kFfExpert);
        E.clamp = l.clamp_exp;
        if (!demand_stage) K::quantize_q8_1_rows(xn, T, kEmbd, xq, s);   // demand_stage: done in phase 2 (same xn -> xq)
        STRATA_TRANSFER_WORK(*this, strata_w_.use_attempt());
        if ((prefill_expert_mmq_effective || (opt.prefill_auto > 0 && layer_group_active)) && T > kDecT) {
            if (!PrefillExpertMmq::supports(E)) { err="expert MMQ unsupported routed type/shape"; return false; }
            if (!expert_mmq) expert_mmq=std::make_unique<PrefillExpertMmq>();
            expert_mmq->run(E,h_bptr.data(),h_bstart.data(),U,bgrp_ptr,bgrp_start,bn_groups,
                bent_tok,bent_dst,xq,grp_scratch,K::native_expert_scratch_bytes((int64_t)Tm*kExpertsUsed,kFfExpert),
                parts,opt.prefill_auto > 0 ? 0 : opt.prefill_expert_mmq_contract,s);
        } else {
            K::native_expert_grouped_dispatch(E, bgrp_ptr, bgrp_start, bn_groups, bent_dst, bent_tok, kExperts, (int64_t) Tm * kExpertsUsed,
                                 xq, grp_scratch, parts, s, native_grouped_tc.available);
        }
        STRATA_TRANSFER_WORK(*this, strata_w_.use_returned());
        if (!demand_stage &&                              // demand_stage: enqueued in phase 2, before the expert call
            !ffn(l.w("ffn_gate_shexp.weight"), l.w("ffn_up_shexp.weight"), l.w("ffn_down_shexp.weight"), l.clamp_shexp,
                 shared_, err, T))
            return false;
        if (opt.rank_combine) rank_combine_layer(il,T);
        else K::native_moe_combine_multi(parts, rw, shared_, Y, kEmbd, kExpertsUsed, T, s);
        if (overlap && !prompt_stage(*overlap,err,stop)) return false;
        for (Bpf* b : fresh) if (!batch_prefetch_staged(b, err)) return false;
        for (const SlotRef& t : temp) lru_release(t.sl, t.gen);   // after the next layer's slots were taken
        // the host vectors above were copied from pageable memory, which the driver stages before returning
        return true;
    }

    /// A slot id as a later release sees it: with the byte cache the index may be recycled for another key, so the
    /// reference carries its generation (Codex V-5).
    struct SlotRef { int32_t sl; uint64_t gen; };
    SlotRef slot_ref(int32_t sl) const { return {sl, bytes_on ? ea.entry((uint32_t) sl).handle.generation : 0}; }
    /// Hands a slot back: no expert, least recently used (the next lru_take reuses it; stream order protects readers).
    void lru_release(int32_t sl, uint64_t gen = 0) {
        if (bytes_on) {                                   // a stale reference (reset paths) is skipped: free, or reused
            const auto a = ea.entry((uint32_t) sl);       // a copy: release reclaims the entry
            if (a.state == ExpertAllocator::State::FREE || a.retired || a.key.layer < 0 || a.handle.generation != gen) return;
            int32_t& so = slot_of[(size_t) a.key.layer][(size_t) a.key.expert];
            if (so == sl) so = -1;
            ea.release(a.handle);
            return;
        }
        const int64_t old = pool_key[(size_t) sl];
        STRATA_TRANSFER_WORK_OR_CLEANUP(*this, if (old >= 0)
            strata_w_.release(uint32_t(sl), uint32_t(old / 1024), uint32_t(old % 1024)));
        if (old >= 0) slot_of[(size_t) (old / 1024)][(size_t) (old % 1024)] = -1;
        pool_key[(size_t) sl] = -1;
        lru_unlink(sl);
        lru_prev[(size_t) sl] = lru_tail;
        lru_next[(size_t) sl] = -1;
        if (lru_tail >= 0) lru_next[(size_t) lru_tail] = sl; else lru_head = sl;
        lru_tail = sl;
    }

    /// The last verify pass of T tokens keeps only its first `kept` (1 or 2): back to the state after them.  KDA: the
    /// side buffers written during the pass after that token become the state (pointer swap); MLA / DSA caches:
    /// positions >= pos are rewritten.
    void rollback_to(int kept, int T) {
        if (kda_graph_keyed) {
            if (kept >= 1 && kept < kda_buf_count) {
                kda_slot = kda_graph::kda_next_slot_n(kda_slot, kept, kda_buf_count);
                const auto& p = kda_graph::kPerm[(size_t) kda_slot];
                for (Layer& l : L) {
                    if (!l.kda) continue;
                    l.kda_state = l.kda_buf[(size_t) p[0]];
                    l.kda_side  = l.kda_buf[(size_t) p[1]];
                    l.kda_side2 = l.kda_buf[(size_t) p[2]];
                    for (int k = 0; k < 3; ++k) {
                        l.hist[k]       = l.hist_buf[(size_t) p[0]][k];
                        l.hist_side[k]  = l.hist_buf[(size_t) p[1]][k];
                        l.hist_side2[k] = l.hist_buf[(size_t) p[2]][k];
                    }
                }
            }
            pos -= T - kept;
            return;
        }
        for (Layer& l : L) {
            if (!l.kda) continue;
            float*& side = kept == 1 ? l.kda_side : l.kda_side2;
            float** hside = kept == 1 ? l.hist_side : l.hist_side2;
            if (!side) continue;
            std::swap(l.kda_state, side);
            for (int k = 0; k < 3; ++k) std::swap(l.hist[k], hside[k]);
        }
        pos -= T - kept;
    }

    static int32_t argmax(const float* v, int n) {
        return (int32_t) (std::max_element(v, v + n) - v);
    }

    /// The NextN block over T rows: row t = (token x[p], the trunk's post-norm hidden h[p - 1]; zero for p = 0) at
    /// position p = mpos + t, as llama.cpp's MTP (common/speculative.cpp) - it predicts x[p + 1].  With want: the last
    /// row's logits -> the draft token.
    ///   e = enorm(embd(tok)), hh = hnorm(h), cur = eh_proj([e | hh]); cur += MLA_DSA(attn_norm(cur));
    ///   cur += MoE(ffn_norm(cur)) + shared(ffn_norm(cur));  logits = output(shared_head_norm(cur))
    float draft_p = 0;                                    // the last draft's softmax probability
    DraftPick *h_pick = nullptr, *d_pick = nullptr;       // argmax_p_kernel's result: mapped host + device alias
    bool draft_cpu = false;                               // STRATA_GLM_DRAFT_CPU=1 / switch: the host argmax / softmax
    // W8-GPUSAMP (opt-in, default OFF).  draft_wide (STRATA_GLM_DRAFT_PICK_WIDE=1 at open): the same (id, p) as
    // argmax_p_kernel from gpupick::draft_pick_wide (many SMs).  trunk_pick (Engine::enable_trunk_pick, serve
    // STRATA_GLM_TRUNK_PICK=1): step_mtp's passes keep their logits rows on the device and bring back only
    // gpupick::RowPick (top 64, argmax, finite flag); last_row: the row of `logits` (device) that chose the last
    // emitted token when the caller's last_logits was not filled (fetch_last_logits copies it).
    bool draft_wide = false;
    gpupick::ArgPart *dp_part = nullptr, *dp_best = nullptr;
    double* dp_lane = nullptr;
    bool trunk_pick = false, pick_rows = false;
    int last_row = -1;
    uint64_t* rp_cand = nullptr;
    int32_t* rp_bad = nullptr;
    gpupick::RowPick *h_rowpick = nullptr, *d_rowpick = nullptr;
    uint64_t mtp_image_rows = 0;                          // GLMNEXT-52: NextN rows given an image embedding (total)
    uint64_t mtp_h2d = 0, mtp_d2h = 0;                    // the NextN block's copies, running totals (Codex S: the
                                                          // per-pass PCIe counters missed them)
    bool mtp_full_rows = false;                           // STRATA_GLM_MTP_FULL_ROWS=1: the FFN even when unused (A/B)
    bool mtp_all_ffn = false;                             // switch mtp_all_ffn: a draft's FFN over the pending rows too
    float* m_d2 = nullptr;                                // the depth-2 draft's input row
    struct MtpStatsScope {
        Impl& p;StepStats* stats;uint64_t h0,d0;
        MtpStatsScope(Impl& owner,StepStats* out):p(owner),stats(out),h0(owner.mtp_h2d),d0(owner.mtp_d2h){}
        ~MtpStatsScope(){if(stats){stats->h2d_bytes+=p.mtp_h2d-h0;stats->d2h_bytes+=p.mtp_d2h-d0;}}
    };
    /// W8-VRAM opt-in: the NextN MoE over rows [r0, r0 + nr) with its experts taken from the shared byte cache.  The
    /// router's ids come to the host (one stream sync), each expert not cached is reserved as key (mtp_key, e) and
    /// copied on `s` from the pinned host copy, then mtp_moe_blobs reads every route's blob by address.  Readers of an
    /// evicted entry are ordered before the copy by `s` (the pass that used it ended, joined its prefetch, and this
    /// chunk's sync passed it).  The blob bytes are the resident path's, so y is bitwise the same.
    uint64_t mtp_cache_reported = 0;
    void mtp_cache_report() noexcept {
        if (!mtp_cached || mtp_cache_lookups == mtp_cache_reported) return;
        mtp_cache_reported = mtp_cache_lookups;
        std::fprintf(stderr, "glm engine: W8-VRAM NextN expert cache: %llu lookups, %llu misses (%.1f%%), %.2f GiB copied",
                     (unsigned long long) mtp_cache_lookups, (unsigned long long) mtp_cache_misses,
                     100.0 * double(mtp_cache_misses) / double(mtp_cache_lookups),
                     double(mtp_cache_misses) * double(mtpE.blob) / 1073741824.0);
        if (mtp_async_h2d)                                // W226 C1-a (ON only): the async calls, S6's fallbacks
            std::fprintf(stderr, ", async_calls=%llu, doorbell_fallbacks=%llu", (unsigned long long) mtp_async_calls,
                         (unsigned long long) mtp_doorbell_fallbacks);
        if (mtp_split_graph)                              // W234 C1-b (ON only): split drafts, pick fallbacks (M4)
            std::fprintf(stderr, ", split_drafts=%llu, pick_fallbacks=%llu", (unsigned long long) mtp_split_drafts,
                         (unsigned long long) mtp_pick_fallbacks);
        std::fputc('\n', stderr);
    }
    bool mtp_moe_cached(int r0, int nr, float clamp, std::string& err) {
        const size_t n = (size_t) nr * kExpertsUsed;
        ECK(cudaMemcpyAsync(h_mtp_ids, rids + (size_t) r0 * kExpertsUsed, n * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
        ECK(cudaStreamSynchronize(s));                    // the ids, and the previous chunk's address upload, are done
        mtp_d2h += n * sizeof(int32_t);
        ExpertAllocator::Policy keep;
        keep.mode = decode_alloc_mode();                  // W226: aged_lfu only in a draft (heat_on = want)
        keep.protect_layers.push_back(mtp_key);           // the experts this call already placed stay
        keep.count_use = heat_on;                         // W226 M2: a draft's miss is a demand miss
        DeferSkips defer_skips{ea};                       // W226 S2 (aged_lfu only): the NextN skips once per call
        for (size_t i = 0; i < n; ++i) {
            const int e = h_mtp_ids[i];
            if (e < 0 || e >= kExperts) { err = "glm engine: NextN router id out of range"; return false; }
            ++mtp_cache_lookups;
            int32_t sl = slot_of[(size_t) mtp_key][(size_t) e];
            if (sl >= 0 && warm_fix) {                    // W157 insurance 1: a hit must be (mtp_key, e) READY
                const auto& a = ea.entry((uint32_t) sl);  // (entries never shrink: a stale index is still in range)
                if (a.state != ExpertAllocator::State::READY || a.retired || a.key.layer != mtp_key || a.key.expert != e) {
                    ++mtp_stale;
                    slot_of[(size_t) mtp_key][(size_t) e] = -1;   // the index belongs to its current owner, untouched
                    sl = -1;                              // -> the miss path below
                }
            }
            if (sl >= 0) {
                lru_touch(sl);
            } else {
                const auto r = ea.reserve({{mtp_key, e}, mtpE.blob}, keep);
                if (!r) {
                    err = std::string("glm engine: NextN expert cache: ") + ExpertAllocator::status_name(r.status);
                    return false;
                }
                byte_admit(r);
                sl = (int32_t) r.reservations[0].allocation.handle.index;
                slot_of[(size_t) mtp_key][(size_t) e] = sl;
                BCK(cudaMemcpyAsync(slot_ptr(sl), mtp_host + (size_t) e * mtpE.blob, mtpE.blob, cudaMemcpyHostToDevice, s));
                mtp_h2d += mtpE.blob;
                ++mtp_cache_misses;
            }
            h_mtp_blob[i] = (uint64_t) (uintptr_t) slot_ptr(sl);
        }
        ECK(cudaMemcpyAsync(d_mtp_blob, h_mtp_blob, n * sizeof(uint64_t), cudaMemcpyHostToDevice, s));
        mtp_moe_blobs(mtpE, d_mtp_blob, xn + (size_t) r0 * kEmbd, rw + (size_t) r0 * kExpertsUsed, clamp,
                      m_y + (size_t) r0 * kEmbd, nr, mtp_scratch, s);
        return true;
    }
    /// GLMNEXT-26 W226 C1-a (opt-in): mtp_moe_cached for the one row of a draft (want, FT == 1), without the stream
    /// sync.  The ids come through the mapped doorbell (published right after the router; the shared FFN is already
    /// queued behind it), the hits are touched and launched first (no wait), each miss is reserved, copied on xs and
    /// launched after its own copy event; one combine at the end.  The same entries' bytes and the same kernels' lines
    /// (route-subset launches of mtp_moe_blobs, T = 1 layout) give bitwise mtp_moe_cached's m_y.  Only the touch /
    /// reserve order differs (hits first), i.e. the cache placement, never the output.
    /// W234 C1-b: run_combine = false leaves the combine to the split draft's tail graph (the rest is unchanged).
    bool mtp_moe_cached_async(float clamp, std::string& err, bool run_combine = true) {
        if (!heat_on_draft_ok()) { err = "glm engine: NextN async path outside a one-row draft"; return false; }
        ++mtp_async_calls;
        // Step A: the doorbell, a bounded poll from here (after the shared FFN and its submit event, S6)
        const uint32_t expected = ++mtp_router_seq;
        const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(doorbell_us);
        int spins = 0;
        while (h_mtp_router->sequence != expected) {
            _mm_pause();
            if ((++spins & 63) == 0 && std::chrono::steady_clock::now() >= until) {
                ++mtp_doorbell_fallbacks;
                ECK(cudaEventSynchronize(mtp_r_done));
                if (h_mtp_router->sequence != expected) { err = "glm engine: NextN router completion sequence mismatch"; return false; }
                break;
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        _mm_lfence();
        // Step B: ids (range checked, M6-2), W157 insurance 1 (M6-1), hit / miss split
        int32_t ids[kExpertsUsed];
        for (int i = 0; i < kExpertsUsed; ++i) {
            ids[i] = ((volatile int32_t*) h_mtp_router->ids)[i];
            if (ids[i] < 0 || ids[i] >= kExperts) { err = "glm engine: NextN router id out of range"; return false; }
        }
        bool hit[kExpertsUsed];
        int32_t route_sl[kExpertsUsed];
        for (int i = 0; i < kExpertsUsed; ++i) {
            const int e = ids[i];
            ++mtp_cache_lookups;
            int32_t sl = slot_of[(size_t) mtp_key][(size_t) e];
            if (sl >= 0 && warm_fix) {                    // W157 insurance 1: a hit must be (mtp_key, e) READY
                const auto& a = ea.entry((uint32_t) sl);
                if (a.state != ExpertAllocator::State::READY || a.retired || a.key.layer != mtp_key || a.key.expert != e) {
                    ++mtp_stale;
                    slot_of[(size_t) mtp_key][(size_t) e] = -1;
                    sl = -1;
                }
            }
            hit[i] = sl >= 0;
            route_sl[i] = sl;
        }
        const mtp_async::Plan pl = mtp_async::plan(ids, hit);
        // Step C: the hits become recent first, then each distinct missing expert is reserved and copied on xs
        MtpRouteList hit_list{};
        for (int k = 0; k < pl.n_hits; ++k) {
            const int r = pl.hit_r[k];
            hit_list.r[k] = r;
            lru_touch(route_sl[r]);
            h_mtp_blob[r] = (uint64_t) (uintptr_t) slot_ptr(route_sl[r]);
        }
        ExpertAllocator::Policy keep;
        keep.mode = decode_alloc_mode();
        keep.protect_layers.push_back(mtp_key);           // the experts this call already placed stay
        keep.count_use = heat_on;
        DeferSkips defer_skips{ea};                       // W226 S2 (aged_lfu only): the NextN skips once per call
        for (int m = 0; m < pl.n_miss; ++m) {
            const int r = pl.miss_r[m], e = ids[r];
            if (pl.miss_dup[m] >= 0) {                    // as the old path: a hit of this call's copy (touched)
                lru_touch(slot_of[(size_t) mtp_key][(size_t) e]);
                h_mtp_blob[r] = h_mtp_blob[pl.miss_r[pl.miss_dup[m]]];
                continue;
            }
            const auto rr = ea.reserve({{mtp_key, e}, mtpE.blob}, keep);
            if (!rr) {
                err = std::string("glm engine: NextN expert cache: ") + ExpertAllocator::status_name(rr.status);
                return false;
            }
            byte_admit(rr);
            const int32_t sl = (int32_t) rr.reservations[0].allocation.handle.index;
            slot_of[(size_t) mtp_key][(size_t) e] = sl;
            BCK(cudaMemcpyAsync(slot_ptr(sl), mtp_host + (size_t) e * mtpE.blob, mtpE.blob, cudaMemcpyHostToDevice, xs));
            BCK(cudaEventRecord(mtp_copy_ev[pl.miss_copy[m]], xs));
            mtp_h2d += mtpE.blob;
            ++mtp_cache_misses;
            h_mtp_blob[r] = (uint64_t) (uintptr_t) slot_ptr(sl);
        }
        // Step D: the addresses, the hits (no wait, beside the copies), each miss after its copy, the combine
        if (!upload_packet(d_mtp_blob, h_mtp_blob, h_mtp_blob_dev, kExpertsUsed * sizeof(uint64_t), err)) return false;
        if (pl.n_hits > 0) mtp_moe_blobs_routes(mtpE, d_mtp_blob, xn, clamp, 1, hit_list, pl.n_hits, mtp_scratch, s);   // M6-4
        for (int m = 0; m < pl.n_miss; ++m) {
            ECK(cudaStreamWaitEvent(s, mtp_copy_ev[pl.miss_copy[m]], 0));
            MtpRouteList one{};
            one.r[0] = pl.miss_r[m];
            mtp_moe_blobs_routes(mtpE, d_mtp_blob, xn, clamp, 1, one, 1, mtp_scratch, s);
        }
        if (run_combine) mtp_moe_combine(mtpE, rw, m_y, 1, mtp_scratch, s);
        ECK(cudaGetLastError());
        return true;
    }
    bool heat_on_draft_ok() const noexcept { return mtp_cached && mtp_async_h2d && h_mtp_router && heat_on; }
    bool mtp_forward(const int32_t* tok, const float* h, int T, bool want, int32_t* draft, std::string& err) {
        HeatScope heat_scope{*this, want};                // W226 M1: a draft's NextN uses count (no begin_pass here)
        Layer& l = mtp;
        for (int t = 0; t < T; ++t)
            if (tok[t] < 0 || tok[t] >= kVocab) { err = "glm engine: token out of range"; return false; }
        if (mpos + T > opt.context) { err = "glm engine: the context is full"; return false; }
        if (!el_update(mpos + T, T > kElRows ? 0 : 1, err)) return false;   // W14 elastic cache (opt-in)
        // W10-STACK: not with the W8-VRAM NextN expert cache (mtp_moe_cached syncs and reads host state per call;
        // the graph would read the resident mtpE, which that mode does not allocate) nor with image rows (GLMNEXT-52)
        if (want && draft_graph && !draft_cpu && h_pick && T <= 3 && (h == m_hin || h == m_d2) && !mtp_cached &&
            !(opt.mtp_images && prompt_images && vision_sequence))
            return mtp_draft_graph(tok, h, T, draft, err);   // W8-GPUSAMP (opt-in): the same work as one CUDA graph
        // W234 C1-b (opt-in): a one-FFN-row draft of the C1-a path as prefix graph + host part + tail graph
        if (mtp_async::split_applies(mtp_split_graph, want, T, mtp_all_ffn,
                                     opt.mtp_last_row_ffn && want && T == 2 && !vision_sequence, mtp_cached,
                                     mtp_async_h2d, draft_cpu, h_mtp_pick != nullptr, h == m_hin || h == m_d2,
                                     opt.mtp_images && prompt_images && vision_sequence, dr_file != nullptr))
            return mtp_split_draft(tok, h, T, draft, err);
        m_hemb.resize((size_t) T * kEmbd);
        const size_t row = (size_t) kEmbd / 256 * 210;
        if (embd_type == kTypeQ4_K) {                                  // GLM53FLASH-87: the huihui Q2 file
            const size_t row4 = (size_t) kEmbd / 256 * 144;
            for (int t = 0; t < T; ++t)
                for (int b = 0; b < kEmbd / 256; ++b)
                    strata::dequantize_q4_K(embd_host.data() + (size_t) tok[t] * row4 + (size_t) b * 144,
                                            m_hemb.data() + (size_t) t * kEmbd + b * 256);
        } else
        for (int t = 0; t < T; ++t)
            for (int b = 0; b < kEmbd / 256; ++b)
                strata::dequantize_q6_K(embd_host.data() + (size_t) tok[t] * row + (size_t) b * 210,
                                        m_hemb.data() + (size_t) t * kEmbd + b * 256);
        // GLMNEXT-52 (opt.mtp_images): rows at image positions take the image embedding the trunk was given there
        // (embed_rows), as the shared input embedding of the model; prompt rows only (prompt_images is cleared after
        // the prompt, and an image prompt starts at position 0, so mpos + t is the prompt position).
        if (opt.mtp_images && prompt_images && vision_sequence) {
            const auto& ip = prompt_images->positions;
            for (int t = 0; t < T; ++t) {
                const auto it = std::lower_bound(ip.begin(), ip.end(), int(mpos + t));
                if (it != ip.end() && *it == int(mpos + t)) {
                    std::memcpy(m_hemb.data() + (size_t) t * kEmbd,
                                prompt_images->rows.data() + size_t(it - ip.begin()) * kEmbd, kEmbd * sizeof(float));
                    ++mtp_image_rows;
                }
            }
        }
        ECK(cudaMemcpyAsync(m_a, m_hemb.data(), m_hemb.size() * sizeof(float), cudaMemcpyHostToDevice, s));
        mtp_h2d += m_hemb.size() * sizeof(float);
        rms(m_a, (const float*) l.w("nextn.enorm.weight").p, m_b, T, kEmbd);
        ECK(cudaMemcpy2DAsync(m_cat, 2 * kEmbd * sizeof(float), m_b, kEmbd * sizeof(float), kEmbd * sizeof(float), T,
                              cudaMemcpyDeviceToDevice, s));
        rms(h, (const float*) l.w("nextn.hnorm.weight").p, m_b, T, kEmbd);
        ECK(cudaMemcpy2DAsync(m_cat + kEmbd, 2 * kEmbd * sizeof(float), m_b, kEmbd * sizeof(float), kEmbd * sizeof(float),
                              T, cudaMemcpyDeviceToDevice, s));
        if (!matvec(l.w("nextn.eh_proj.weight"), m_cat, m_cur, err, T)) return false;
        rms(m_cur, (const float*) l.w("attn_norm.weight").p, xn, T, kEmbd);
        // Without `want` no row's output is used (the prompt: attention, router, MoE and shared FFN over all its rows,
        // ~0.2 s): only the rows' MLA / DSA cache entries matter, for later drafts.
        const bool cache_only = !want && (opt.mtp_prompt_cache_only || !mtp_full_rows);
        if (!mla_block(l, T, err, mpos, nullptr, cache_only)) return false;
        if (cache_only) {
            mpos += T;
            return true;
        }
        // A draft reads only the last row: the pending rows before it (a decode round's catch-up) only needed their
        // cache entries above, so the FFN takes the last row alone (switch mtp_all_ffn: every row, A/B)
        const bool vision_last = opt.mtp_last_row_ffn && want && T == 2 && !vision_sequence;
        const int f0 = want && (!mtp_all_ffn || vision_last) ? T - 1 : 0, FT = T - f0;
        float* fin = m_fin + (size_t) f0 * kEmbd;
        const int64_t n = (int64_t) FT * kEmbd;
        add_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(fin, out + (size_t) f0 * kEmbd, m_cur + (size_t) f0 * kEmbd,
                                                               nullptr, n);
        rms(fin, (const float*) l.w("ffn_norm.weight").p, xn, FT, kEmbd);
        route(xn, (const float*) l.w("ffn_gate_inp.weight").p, (const float*) l.w("exp_probs_b.bias").p, rlogits, rids, rw,
               FT, (float) model->hparams.expert_weights_scale, s);
        // W226 C1-a (opt-in): the one condition (M5); FT == 1 means one chunk of nr == 1 below
        const bool mtp_async = mtp_async::applies(want, FT, mtp_cached, mtp_async_h2d);   // W229 H3: one definition
        if (mtp_async) {
            mtp_router_publish_kernel<<<1, 32, 0, s>>>(rids, d_mtp_router, d_mtp_router_seq);
            ECK(cudaGetLastError());
            ECK(cudaEventRecord(mtp_r_done, s));
            // the shared FFN moves here (it reads xn only and writes q8x / fg / fu / fh / shared_: no MoE buffer)
            if (!ffn(l.w("ffn_gate_shexp.weight"), l.w("ffn_up_shexp.weight"), l.w("ffn_down_shexp.weight"), l.clamp_shexp,
                     shared_, err, 1))
                return false;
            ECK(cudaEventRecord(mtp_ffn_sub, s));         // S6: recording submits the queued work on WDDM
            if (!mtp_moe_cached_async(l.clamp_exp, err)) return false;
        } else
        for (int r0 = 0; r0 < FT; r0 += mtp_moe_rows) {   // mtp_moe takes at most 1152 rows per call (OFF: 1152)
            const int nr = std::min(mtp_moe_rows, FT - r0);
            if (mtp_cached) {                             // W8-VRAM opt-in: the experts from the shared cache
                if (!mtp_moe_cached(r0, nr, l.clamp_exp, err)) return false;
                continue;
            }
            mtp_moe(mtpE, xn + (size_t) r0 * kEmbd, rids + (size_t) r0 * kExpertsUsed, rw + (size_t) r0 * kExpertsUsed,
                    l.clamp_exp, m_y + (size_t) r0 * kEmbd, nr, mtp_scratch, s);
        }
        if (dr_file) {                                    // W10-ROUTES (dump only): the NextN rows' experts to the host
            std::vector<int32_t> nid((size_t) FT * kExpertsUsed);
            std::vector<float> nw(nid.size());           // W14-ROUTEW (v2): and their router weights
            ECK(cudaMemcpyAsync(nid.data(), rids, nid.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
            ECK(cudaMemcpyAsync(nw.data(), rw, nw.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
            ECK(cudaStreamSynchronize(s));
            std::fprintf(dr_file, "N %llu %lld %c 45 %d -", (unsigned long long) dr_pass, (long long) (mpos + f0), dr_kind, FT);
            for (size_t i = 0; i < nid.size(); ++i)
                std::fprintf(dr_file, i % kExpertsUsed ? " %d%c:%.5g" : " | %d%c:%.5g", nid[i], mtp_cached ? 'X' : 'R',
                             (double) nw[i]);
            std::fputc('\n', dr_file);
        }
        if (!mtp_async &&                                 // W226 C1-a ON ran it above (OFF: this place, unchanged)
            !ffn(l.w("ffn_gate_shexp.weight"), l.w("ffn_up_shexp.weight"), l.w("ffn_down_shexp.weight"), l.clamp_shexp,
                 shared_, err, FT))
            return false;
        add_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(fin, m_y, shared_, fin, n);
        mpos += T;
        if (!want) return true;
        rms(m_fin + (size_t) (T - 1) * kEmbd, (const float*) l.w("nextn.shared_head_norm.weight").p, m_b, 1, kEmbd);
        if (!matvec(output, m_b, m_logits, err)) return false;
        if (!draft_cpu && h_pick) {                       // (token, p) on the GPU, into mapped memory
            if (draft_wide)                               // W8-GPUSAMP: the same id and p, from many SMs
                ECK(gpupick::draft_pick_wide(m_logits, kVocab, dp_part, dp_lane, dp_best,
                                             (gpupick::DraftPickOut*) d_pick, s));
            else if (small_argmax && small_scratch)       // W8-SMALL (opt-in): same (id, p), over 64 / 32 / 1 CTAs
                argmax_p_split(m_logits, kVocab, reinterpret_cast<ArgmaxPick*>(d_pick), small_scratch, s);
            else                                          // W10-STACK: draft_wide wins when both are ON
                argmax_p_kernel<<<1, 1024, 0, s>>>(m_logits, kVocab, d_pick);
            ECK(cudaGetLastError());
            ECK(cudaStreamSynchronize(s));
            *draft = h_pick->id;
            draft_p = h_pick->p;
            return true;
        }
        m_hlog.resize(kVocab);
        ECK(cudaMemcpyAsync(m_hlog.data(), m_logits, kVocab * sizeof(float), cudaMemcpyDeviceToHost, s));
        mtp_d2h += kVocab * sizeof(float);
        ECK(cudaStreamSynchronize(s));
        *draft = argmax(m_hlog.data(), kVocab);
        const float mx = m_hlog[(size_t) *draft];
        double z = 0;
        for (int i = 0; i < kVocab; ++i) z += std::exp((double) (m_hlog[(size_t) i] - mx));
        draft_p = (float) (1.0 / z);
        if (T == 2 && !vision_sequence &&
            !mtp_draft_capture.capture(mpos - T, tok, opt.mtp_last_row_ffn, *draft, draft_p,
                                       h, m_hlog, s, mtp_d2h, broken, err)) return false;
        return true;
    }

    // W8-GPUSAMP (opt-in, STRATA_GLM_DRAFT_GRAPH=1 with graphs): mtp_forward(want) as one CUDA graph per (input row
    // buffer, T). The same launches in the same order as the code above; the token rows come through pinned staging
    // and the NextN cache position through d_mtp_pos (the trunk's graph DSA variants, as the decode graphs use them).
    bool draft_graph = false;
    float* h_memb = nullptr;                              // pinned: the token rows of a draft (<= 3 x kEmbd)
    int64_t *h_mtp_pos = nullptr, *d_mtp_pos = nullptr;
    GraphSegment mtp_graph[2][3];                         // [h == m_d2][T - 1]
    bool mtp_draft_graph(const int32_t* tok, const float* h, int T, int32_t* draft, std::string& err) {
        const size_t row = (size_t) kEmbd / 256 * 210;
        if (embd_type == kTypeQ4_K) {
            const size_t row4 = (size_t) kEmbd / 256 * 144;
            for (int t = 0; t < T; ++t)
                for (int b = 0; b < kEmbd / 256; ++b)
                    strata::dequantize_q4_K(embd_host.data() + (size_t) tok[t] * row4 + (size_t) b * 144,
                                            h_memb + (size_t) t * kEmbd + b * 256);
        } else
        for (int t = 0; t < T; ++t)
            for (int b = 0; b < kEmbd / 256; ++b)
                strata::dequantize_q6_K(embd_host.data() + (size_t) tok[t] * row + (size_t) b * 210,
                                        h_memb + (size_t) t * kEmbd + b * 256);
        *h_mtp_pos = mpos;
        ECK(cudaMemcpyAsync(d_mtp_pos, h_mtp_pos, sizeof(int64_t), cudaMemcpyHostToDevice, s));
        GraphSegment& g = mtp_graph[h == m_d2 ? 1 : 0][T - 1];
        if (!run_graph(g, [&] { return mtp_draft_enqueue(h, T, err); }, err)) return false;
        mtp_h2d += (uint64_t) T * kEmbd * sizeof(float) + sizeof(int64_t);
        mpos += T;
        ECK(cudaStreamSynchronize(s));
        *draft = h_pick->id;
        draft_p = h_pick->p;
        return true;
    }
    bool mtp_draft_enqueue(const float* h, int T, std::string& err) {
        Layer& l = mtp;
        ECK(cudaMemcpyAsync(m_a, h_memb, (size_t) T * kEmbd * sizeof(float), cudaMemcpyHostToDevice, s));
        rms(m_a, (const float*) l.w("nextn.enorm.weight").p, m_b, T, kEmbd);
        ECK(cudaMemcpy2DAsync(m_cat, 2 * kEmbd * sizeof(float), m_b, kEmbd * sizeof(float), kEmbd * sizeof(float), T,
                              cudaMemcpyDeviceToDevice, s));
        rms(h, (const float*) l.w("nextn.hnorm.weight").p, m_b, T, kEmbd);
        ECK(cudaMemcpy2DAsync(m_cat + kEmbd, 2 * kEmbd * sizeof(float), m_b, kEmbd * sizeof(float), kEmbd * sizeof(float),
                              T, cudaMemcpyDeviceToDevice, s));
        if (!matvec(l.w("nextn.eh_proj.weight"), m_cat, m_cur, err, T)) return false;
        rms(m_cur, (const float*) l.w("attn_norm.weight").p, xn, T, kEmbd);
        if (!mla_block(l, T, err, mpos, d_mtp_pos, false)) return false;
        const bool vision_last = opt.mtp_last_row_ffn && T == 2 && !vision_sequence;
        const int f0 = (!mtp_all_ffn || vision_last) ? T - 1 : 0, FT = T - f0;
        float* fin = m_fin + (size_t) f0 * kEmbd;
        const int64_t n = (int64_t) FT * kEmbd;
        add_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(fin, out + (size_t) f0 * kEmbd, m_cur + (size_t) f0 * kEmbd,
                                                               nullptr, n);
        rms(fin, (const float*) l.w("ffn_norm.weight").p, xn, FT, kEmbd);
        route(xn, (const float*) l.w("ffn_gate_inp.weight").p, (const float*) l.w("exp_probs_b.bias").p, rlogits, rids, rw,
              FT, (float) model->hparams.expert_weights_scale, s);   // W10-STACK: as mtp_forward (W8-SMALL router_par)
        for (int r0 = 0; r0 < FT; r0 += mtp_moe_rows) {  // W10-STACK: W8-VRAM's row chunk (OFF: 1152), the scratch size
            const int nr = std::min(mtp_moe_rows, FT - r0);
            mtp_moe(mtpE, xn + (size_t) r0 * kEmbd, rids + (size_t) r0 * kExpertsUsed, rw + (size_t) r0 * kExpertsUsed,
                    l.clamp_exp, m_y + (size_t) r0 * kEmbd, nr, mtp_scratch, s);
        }
        if (!ffn(l.w("ffn_gate_shexp.weight"), l.w("ffn_up_shexp.weight"), l.w("ffn_down_shexp.weight"), l.clamp_shexp,
                 shared_, err, FT))
            return false;
        add_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(fin, m_y, shared_, fin, n);
        rms(m_fin + (size_t) (T - 1) * kEmbd, (const float*) l.w("nextn.shared_head_norm.weight").p, m_b, 1, kEmbd);
        if (!matvec(output, m_b, m_logits, err)) return false;
        if (draft_wide)
            ECK(gpupick::draft_pick_wide(m_logits, kVocab, dp_part, dp_lane, dp_best, (gpupick::DraftPickOut*) d_pick, s));
        else if (small_argmax && small_scratch)           // W10-STACK: as mtp_forward (W8-SMALL, same (id, p))
            argmax_p_split(m_logits, kVocab, reinterpret_cast<ArgmaxPick*>(d_pick), small_scratch, s);
        else
            argmax_p_kernel<<<1, 1024, 0, s>>>(m_logits, kVocab, d_pick);
        ECK(cudaGetLastError());
        return true;
    }
    // GLMNEXT-26 W234 build 4 C1-b (opt-in --mtp-draft-graph / STRATA_GLM_MTP_DRAFT_GRAPH, needs graphs +
    // mtp_expert_cache + mtp_async_h2d).  Nothing below is allocated while OFF.  A one-FFN-row draft (T = 1..3, input
    // m_hin or m_d2) runs mtp_forward's C1-a launches in the same order on `s`:
    //   prefix graph [h == m_d2][T - 1]: rows (mapped h_memb) and position (mapped h_mtp_pos -> d_mtp_pos) uploads,
    //     enorm / hnorm / eh_proj / attn_norm, mla_block(d_mtp_pos), the last row's residual add, ffn_norm, router,
    //     mtp_router_publish_kernel, shared FFN;  then (outside) mtp_r_done (the doorbell's fallback + WDDM submit)
    //   host: mtp_moe_cached_async without its combine (hits, miss copies on xs + waits: unchanged)
    //   tail graph [T - 1]: combine, add, shared_head_norm, output, the pick into d_pick_tmp, mtp_pick_publish_kernel;
    //     then (outside) mtp_pick_done and the bounded poll of h_mtp_pick (STRATA_GLM_MTP_PICK_US, W233 M4).
    // The kernels and their arguments are mtp_forward's, so (id, p) and every buffer are bitwise the same.
    bool mtp_split_graph = false;                         // settled by open_mtp (requested + conditions)
    bool mtp_split_requested = false;                     // open(): the option / STRATA_GLM_MTP_DRAFT_GRAPH
    bool mtp_pick_doorbell = true;                        // W233 S2 diagnostics (ON only): STRATA_GLM_MTP_PICK_DOORBELL=0
    bool mtp_skip_sync = true;                            //   STRATA_GLM_MTP_SKIP_SYNC=0 keeps step_mtp's two syncs
    bool mtp_embd_pin = true;                             //   STRATA_GLM_MTP_EMBD_PIN=0 keeps the pageable embeddings
    int mtp_pick_us = 5000;                               // W233 M4: STRATA_GLM_MTP_PICK_US 0..50000 (0: event sync)
    float* h_memb_dev = nullptr;                          // mapped aliases (h_memb / h_mtp_pos are mapped when ON)
    int64_t* h_mtp_pos_dev = nullptr;
    MtpPickPacket *h_mtp_pick = nullptr, *d_mtp_pick = nullptr;
    DraftPick* d_pick_tmp = nullptr;                      // 8 B VRAM: the pick kernels' output, read by the publish
    uint32_t* d_mtp_pick_seq = nullptr;
    uint32_t mtp_pick_seq = 0;
    cudaEvent_t mtp_pick_done = nullptr;
    uint64_t mtp_split_drafts = 0, mtp_pick_fallbacks = 0;
    GraphSegment mtp_prefix_graph[2][3];                  // [h == m_d2][T - 1] (used: (0,0) (0,1) (0,2) (1,0))
    GraphSegment mtp_tail_graph[3];                       // [T - 1] (Draft-2 shares [0])
    bool mtp_split_draft(const int32_t* tok, const float* h, int T, int32_t* draft, std::string& err) {
        Layer& l = mtp;
        const size_t row = (size_t) kEmbd / 256 * 210;    // the rows as mtp_forward dequantizes them
        if (embd_type == kTypeQ4_K) {
            const size_t row4 = (size_t) kEmbd / 256 * 144;
            for (int t = 0; t < T; ++t)
                for (int b = 0; b < kEmbd / 256; ++b)
                    strata::dequantize_q4_K(embd_host.data() + (size_t) tok[t] * row4 + (size_t) b * 144,
                                            h_memb + (size_t) t * kEmbd + b * 256);
        } else
        for (int t = 0; t < T; ++t)
            for (int b = 0; b < kEmbd / 256; ++b)
                strata::dequantize_q6_K(embd_host.data() + (size_t) tok[t] * row + (size_t) b * 210,
                                        h_memb + (size_t) t * kEmbd + b * 256);
        *h_mtp_pos = mpos;
        GraphSegment& pg = mtp_prefix_graph[mtp_async::split_prefix_row(h == m_d2)][mtp_async::split_t_index(T)];
        if (!run_graph(pg, [&] { return mtp_split_prefix_enqueue(h, T, err); }, err)) return false;
        ECK(cudaEventRecord(mtp_r_done, s));             // outside the graph: the doorbell fallback, submits on WDDM
        mtp_h2d += (uint64_t) T * kEmbd * sizeof(float) + sizeof(int64_t);
        ++mtp_split_drafts;
        if (!mtp_moe_cached_async(l.clamp_exp, err, /*run_combine=*/false)) return false;
        GraphSegment& tg = mtp_tail_graph[mtp_async::split_t_index(T)];
        if (!run_graph(tg, [&] { return mtp_split_tail_enqueue(T, err); }, err)) return false;
        mpos += T;
        const uint32_t expected = ++mtp_pick_seq;
        if (!mtp_pick_wait(expected, err)) return false;
        *draft = *(volatile const int32_t*) &h_mtp_pick->id;   // W233 S1: volatile reads of the payload
        draft_p = *(volatile const float*) &h_mtp_pick->p;
        return true;
    }
    bool mtp_split_prefix_enqueue(const float* h, int T, std::string& err) {
        Layer& l = mtp;
        if (!upload_packet(d_mtp_pos, h_mtp_pos, h_mtp_pos_dev, sizeof(int64_t), err)) return false;
        if (!upload_packet(m_a, h_memb, h_memb_dev, (size_t) T * kEmbd * sizeof(float), err)) return false;
        rms(m_a, (const float*) l.w("nextn.enorm.weight").p, m_b, T, kEmbd);
        ECK(cudaMemcpy2DAsync(m_cat, 2 * kEmbd * sizeof(float), m_b, kEmbd * sizeof(float), kEmbd * sizeof(float), T,
                              cudaMemcpyDeviceToDevice, s));
        rms(h, (const float*) l.w("nextn.hnorm.weight").p, m_b, T, kEmbd);
        ECK(cudaMemcpy2DAsync(m_cat + kEmbd, 2 * kEmbd * sizeof(float), m_b, kEmbd * sizeof(float), kEmbd * sizeof(float),
                              T, cudaMemcpyDeviceToDevice, s));
        if (!matvec(l.w("nextn.eh_proj.weight"), m_cat, m_cur, err, T)) return false;
        rms(m_cur, (const float*) l.w("attn_norm.weight").p, xn, T, kEmbd);
        if (!mla_block(l, T, err, mpos, d_mtp_pos, false)) return false;
        float* fin = m_fin + (size_t) (T - 1) * kEmbd;   // f0 = T - 1, FT = 1 (split_applies)
        add_kernel<<<(unsigned) ((kEmbd + 255) / 256), 256, 0, s>>>(fin, out + (size_t) (T - 1) * kEmbd,
                                                                     m_cur + (size_t) (T - 1) * kEmbd, nullptr, kEmbd);
        rms(fin, (const float*) l.w("ffn_norm.weight").p, xn, 1, kEmbd);
        route(xn, (const float*) l.w("ffn_gate_inp.weight").p, (const float*) l.w("exp_probs_b.bias").p, rlogits, rids, rw,
              1, (float) model->hparams.expert_weights_scale, s);
        mtp_router_publish_kernel<<<1, 32, 0, s>>>(rids, d_mtp_router, d_mtp_router_seq);
        ECK(cudaGetLastError());
        return ffn(l.w("ffn_gate_shexp.weight"), l.w("ffn_up_shexp.weight"), l.w("ffn_down_shexp.weight"), l.clamp_shexp,
                   shared_, err, 1);
    }
    bool mtp_split_tail_enqueue(int T, std::string& err) {
        Layer& l = mtp;
        float* fin = m_fin + (size_t) (T - 1) * kEmbd;
        mtp_moe_combine(mtpE, rw, m_y, 1, mtp_scratch, s);
        add_kernel<<<(unsigned) ((kEmbd + 255) / 256), 256, 0, s>>>(fin, m_y, shared_, fin, kEmbd);
        rms(fin, (const float*) l.w("nextn.shared_head_norm.weight").p, m_b, 1, kEmbd);
        if (!matvec(output, m_b, m_logits, err)) return false;
        if (draft_wide)
            ECK(gpupick::draft_pick_wide(m_logits, kVocab, dp_part, dp_lane, dp_best, (gpupick::DraftPickOut*) d_pick_tmp, s));
        else if (small_argmax && small_scratch)
            argmax_p_split(m_logits, kVocab, reinterpret_cast<ArgmaxPick*>(d_pick_tmp), small_scratch, s);
        else
            argmax_p_kernel<<<1, 1024, 0, s>>>(m_logits, kVocab, d_pick_tmp);
        ECK(cudaGetLastError());
        mtp_pick_publish_kernel<<<1, 1, 0, s>>>(d_pick_tmp, d_mtp_pick, d_mtp_pick_seq);
        ECK(cudaGetLastError());
        return true;
    }
    /// The tail's pick: a bounded poll of the mapped sequence (W233 M4: its own limit, mtp_pick_us; every 4096 spins
    /// cudaEventQuery reports a failed launch), then mtp_pick_done as the fallback.  Diagnostics: mtp_pick_doorbell =
    /// false waits with cudaStreamSynchronize(s) as before.  The sequence must match after either wait.
    bool mtp_pick_wait(uint32_t expected, std::string& err) {
        if (!mtp_pick_doorbell) {
            ECK(cudaStreamSynchronize(s));
        } else {
            ECK(cudaEventRecord(mtp_pick_done, s));      // submits the tail on WDDM; the fallback's sync point
            bool fallback = mtp_pick_us <= 0;
            if (!fallback) {
                const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(mtp_pick_us);
                unsigned spins = 0;
                while (h_mtp_pick->sequence != expected) {
                    _mm_pause();
                    if ((++spins & 63) != 0) continue;
                    if ((spins & 4095) == 0) {
                        const cudaError_t qe = cudaEventQuery(mtp_pick_done);
                        if (qe != cudaSuccess && qe != cudaErrorNotReady) ECK(qe);
                        if (qe == cudaSuccess) break;     // done: the sequence is checked below
                    }
                    if (std::chrono::steady_clock::now() >= until) { fallback = true; break; }
                }
            }
            if (fallback) {
                ++mtp_pick_fallbacks;
                ECK(cudaEventSynchronize(mtp_pick_done));
            }
        }
        if (h_mtp_pick->sequence != expected) { err = "glm engine: NextN pick completion sequence mismatch"; return false; }
        std::atomic_thread_fence(std::memory_order_acquire);
        _mm_lfence();
        return true;
    }
    void clear_mtp_graphs() {
        for (auto& a : mtp_graph) for (GraphSegment& g : a) g.clear();
        for (auto& a : mtp_prefix_graph) for (GraphSegment& g : a) g.clear();   // W234 C1-b
        for (GraphSegment& g : mtp_tail_graph) g.clear();
    }

    /// Loads the NextN block (layer 45): its non-routed tensors, all 288 routed experts into one VRAM buffer
    /// ([gate | up | down] per expert), its MLA cache and the MTP scratch.
    bool open_mtp(int il, std::string& err) {
        mtp_layer = il;
        for (const TensorRef& r : model->tensors()) {
            if (r.name.rfind("blk." + std::to_string(il) + ".", 0) != 0) continue;
            const std::string suffix = r.name.substr(r.name.find('.', 4) + 1);
            if (suffix.find("_exps.") != std::string::npos) continue;
            if (!upload(r, mtp.t[suffix], err)) return false;
        }
        mtp.kda = false;
        mtp.moe = true;
        mtp.clamp_exp = (float) model->hparams.swiglu_clamp_exp[(size_t) il];
        mtp.clamp_shexp = (float) model->hparams.swiglu_clamp_shexp[(size_t) il];
        mtp.cache.cap = opt.context;
        mtp.cache.raw_cap = raw_layout.capacity;
        mtp.cache.latent_quant = kvq_mode;
        mtp.cache.latent = dalloc<uint16_t>((size_t) opt.context * (size_t) (lat_row / 2), err);   // KV quant stride
        mtp.cache.key = dalloc<uint16_t>((size_t) mtp.cache.raw_cap * kIdxDim, err);
        mtp.cache.gate = dalloc<uint16_t>((size_t) mtp.cache.raw_cap * kIdxDim, err);
        mtp.cache.pooled = dalloc<uint16_t>((size_t) opt.context / kPool * kIdxDim, err);
        const ExpertRole* rr[3] = {model->expert_role(il, Role::gate), model->expert_role(il, Role::up),
                                   model->expert_role(il, Role::down)};
        if (!rr[0] || !rr[1] || !rr[2]) { err = "glm engine: the NextN block has no routed experts"; return false; }
        mtpE.up_off = rr[0]->slice_bytes;
        mtpE.down_off = rr[0]->slice_bytes + rr[1]->slice_bytes;
        mtpE.blob = (mtpE.down_off + rr[2]->slice_bytes + 255) / 256 * 256;
        mtpE.gu_type = rr[0]->type;
        mtpE.d_type = rr[2]->type;
        mtpE.n_embd = kEmbd;
        mtpE.n_ff = kFfExpert;
        const uint64_t at[3] = {0, mtpE.up_off, mtpE.down_off};
        if (opt.mtp_moe_rows > 0) mtp_moe_rows = std::clamp(opt.mtp_moe_rows, 1, (int) kMtpMoeRows);   // W8-VRAM
        // W8-VRAM opt-in: the byte cache's extra slot_of row (fill_cache made it) holds the NextN experts
        mtp_cached = opt.mtp_expert_cache && bytes_on && opt.lru_cache && slot_of.size() == L.size() + 1 &&
                     il == (int) L.size();
        if (opt.mtp_expert_cache && !mtp_cached)
            std::fprintf(stderr, "glm engine: mtp_expert_cache=1 needs the byte cache with an arena and the LRU cache; "
                                 "the NextN experts stay resident\n");
        if (mtp_async_h2d && !mtp_cached) {               // W226 C1-a needs the NextN experts in the byte cache
            std::fprintf(stderr, "glm engine: mtp_async_h2d=1 needs mtp_expert_cache=1 (the byte cache): left OFF\n");
            mtp_async_h2d = false;
        }
        if (mtp_cached) {
            mtp_key = il;
            ECK(cudaHostAlloc((void**) &mtp_host, mtpE.blob * kExperts, cudaHostAllocDefault));
            std::memset(mtp_host, 0, mtpE.blob * kExperts);   // the resident buffer's padding is zero (dalloc) too
            for (int k = 0; k < 3; ++k) {                 // the resident path's scatter, into host blobs
                std::vector<uint8_t> h(rr[k]->slice_bytes * kExperts);
                if (!read(rr[k]->shard, rr[k]->offset, h.size(), h.data(), err)) return false;
                for (int e = 0; e < kExperts; ++e)
                    std::memcpy(mtp_host + (size_t) e * mtpE.blob + at[k], h.data() + (size_t) e * rr[k]->slice_bytes,
                                rr[k]->slice_bytes);
            }
            const size_t routes = (size_t) std::min(Tm, mtp_moe_rows) * kExpertsUsed;
            ECK(cudaHostAlloc((void**) &h_mtp_ids, routes * sizeof(int32_t), cudaHostAllocDefault));
            if (!mtp_async_h2d) {                         // W226 M6-3: OFF exactly as before
                ECK(cudaHostAlloc((void**) &h_mtp_blob, routes * sizeof(uint64_t), cudaHostAllocDefault));
            } else {                                      // W226 C1-a: mapped addresses + the doorbell + events
                ECK(cudaHostAlloc((void**) &h_mtp_blob, routes * sizeof(uint64_t), cudaHostAllocMapped | cudaHostAllocPortable));
                ECK(cudaHostGetDevicePointer((void**) &h_mtp_blob_dev, h_mtp_blob, 0));
                ECK(cudaHostAlloc((void**) &h_mtp_router, sizeof(MtpRouterPacket), cudaHostAllocMapped | cudaHostAllocPortable));
                std::memset((void*) h_mtp_router, 0, sizeof(MtpRouterPacket));
                ECK(cudaHostGetDevicePointer((void**) &d_mtp_router, h_mtp_router, 0));
                d_mtp_router_seq = dalloc<uint32_t>(1, err);
                if (!err.empty()) return false;
                ECK(cudaMemset(d_mtp_router_seq, 0, sizeof(uint32_t)));
                ECK(cudaEventCreateWithFlags(&mtp_r_done, cudaEventDisableTiming));
                ECK(cudaEventCreateWithFlags(&mtp_ffn_sub, cudaEventDisableTiming));
                for (auto& ev : mtp_copy_ev) ECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
                mtp_router_seq = 0;
                std::fprintf(stderr, "glm engine: W226 mtp_async_h2d=1 (NextN draft: doorbell ids, copies on xs, hits first)\n");
            }
            d_mtp_blob = dalloc<uint64_t>(routes, err);
            if (!err.empty()) return false;
            mtpE.base = nullptr;
        } else {
        mtp_exp = dalloc<uint8_t>(mtpE.blob * kExperts, err);
        if (!err.empty()) return false;
        mtpE.base = mtp_exp;
        for (int k = 0; k < 3; ++k) {                     // one role tensor at a time, scattered into the blobs
            std::vector<uint8_t> h(rr[k]->slice_bytes * kExperts);
            if (!read(rr[k]->shard, rr[k]->offset, h.size(), h.data(), err)) return false;
            ECK(cudaMemcpy2D(mtp_exp + at[k], mtpE.blob, h.data(), rr[k]->slice_bytes, rr[k]->slice_bytes, kExperts,
                             cudaMemcpyHostToDevice));
        }
        }
        const size_t T = (size_t) Tm;
        for (float** b : {&m_a, &m_b, &m_cur, &m_fin, &m_y}) *b = dalloc<float>(T * kEmbd, err);
        m_cat = dalloc<float>(T * 2 * kEmbd, err);
        m_hsh = dalloc<float>(T * kEmbd, err);
        m_hin = dalloc<float>(3 * kEmbd, err);
        ECK(cudaHostAlloc((void**) &h_pick, sizeof(DraftPick), cudaHostAllocMapped));
        ECK(cudaHostGetDevicePointer((void**) &d_pick, h_pick, 0));
        draft_cpu = sparsion::getenv_prefixed("STRATA_GLM_DRAFT_CPU") != nullptr;
        if (const char* w = sparsion::getenv_prefixed("STRATA_GLM_DRAFT_PICK_WIDE"); w && *w && std::atoi(w) != 0) {
            static_assert(sizeof(DraftPick) == sizeof(gpupick::DraftPickOut), "the wide pick writes a DraftPick");
            dp_part = dalloc<gpupick::ArgPart>(gpupick::kArgBlocks, err);
            dp_best = dalloc<gpupick::ArgPart>(1, err);
            dp_lane = dalloc<double>(gpupick::kLanes, err);
            draft_wide = err.empty();
            std::fprintf(stderr, "INFO draft_pick_wide=%d\n", int(draft_wide));
        }
        if (const char* w = sparsion::getenv_prefixed("STRATA_GLM_DRAFT_GRAPH"); w && *w && std::atoi(w) != 0) {
            if (opt.graphs && !mtp_cached) {             // W10-STACK: not with W8-VRAM's NextN expert cache
                ECK(cudaHostAlloc((void**) &h_memb, sizeof(float) * 3 * kEmbd, cudaHostAllocDefault));
                ECK(cudaHostAlloc((void**) &h_mtp_pos, sizeof(int64_t), cudaHostAllocDefault));
                d_mtp_pos = dalloc<int64_t>(1, err);
                draft_graph = err.empty();
            }
            std::fprintf(stderr, "INFO draft_graph=%d%s\n", int(draft_graph),
                         !opt.graphs ? " reason=graphs_off" : mtp_cached ? " reason=mtp_expert_cache" : "");
        }
        {                                                 // W8-SMALL (opt-in): the split argmax_p's scratch, ON only
            const char* one = sparsion::getenv_prefixed("STRATA_GLM_SMALL_ARGMAX");
            const char* all = sparsion::getenv_prefixed("STRATA_GLM_SMALL");
            small_argmax = one ? std::atoi(one) != 0 : (all && std::atoi(all) != 0);
            if (small_argmax) small_scratch = dalloc<uint8_t>(argmax_p_split_scratch(), err);
        }
        if (mtp_split_requested) {                        // W234 C1-b (opt-in): nothing is allocated while OFF
            const char* reason = !opt.graphs ? "graphs_off"
                               : !(mtp_cached && mtp_async_h2d) ? "needs_mtp_expert_cache_and_mtp_async_h2d"
                               : draft_graph ? "draft_graph_on" : nullptr;
            if (!reason) {
                ECK(cudaHostAlloc((void**) &h_memb, sizeof(float) * 3 * kEmbd, cudaHostAllocMapped | cudaHostAllocPortable));
                ECK(cudaHostGetDevicePointer((void**) &h_memb_dev, h_memb, 0));
                ECK(cudaHostAlloc((void**) &h_mtp_pos, sizeof(int64_t), cudaHostAllocMapped | cudaHostAllocPortable));
                *h_mtp_pos = 0;
                ECK(cudaHostGetDevicePointer((void**) &h_mtp_pos_dev, h_mtp_pos, 0));
                ECK(cudaHostAlloc((void**) &h_mtp_pick, sizeof(MtpPickPacket), cudaHostAllocMapped | cudaHostAllocPortable));
                std::memset((void*) h_mtp_pick, 0, sizeof(MtpPickPacket));
                ECK(cudaHostGetDevicePointer((void**) &d_mtp_pick, h_mtp_pick, 0));
                d_mtp_pos = dalloc<int64_t>(1, err);
                d_pick_tmp = dalloc<DraftPick>(1, err);
                d_mtp_pick_seq = dalloc<uint32_t>(1, err);
                if (!err.empty()) return false;
                ECK(cudaMemset(d_mtp_pick_seq, 0, sizeof(uint32_t)));
                ECK(cudaEventCreateWithFlags(&mtp_pick_done, cudaEventDisableTiming));
                mtp_pick_seq = 0;
                if (mtp_embd_pin)                         // the trunk's T <= 3 embeddings, pinned (192 KiB)
                    ECK(cudaHostAlloc((void**) &h_embd_pin, sizeof(float) * 3 * kHc * kEmbd, cudaHostAllocDefault));
                mtp_split_graph = true;
                std::fprintf(stderr, "glm engine: W234 mtp_draft_graph=1 (split NextN graphs, pick_doorbell=%d pick_us=%d "
                                     "skip_sync=%d embd_pin=%d)\n", int(mtp_pick_doorbell), mtp_pick_us,
                             int(mtp_skip_sync), int(mtp_embd_pin));
            } else {
                std::fprintf(stderr, "glm engine: mtp_draft_graph=1 left OFF reason=%s\n", reason);
            }
        }
        m_d2 = dalloc<float>(kEmbd, err);
        hprev = dalloc<float>(kEmbd, err);
        hpend = dalloc<float>(2 * kEmbd, err);
        m_logits = dalloc<float>(kVocab, err);
        mtp_scratch = dalloc<uint8_t>(mtp_moe_scratch_bytes(std::min(Tm, mtp_moe_rows)), err);
        depth2_on = opt.mtp_depth2 && Tm >= 3;
        kda_buf_count = depth2_on ? 3 : 2;
        for (Layer& l : L) {
            if (!l.kda) continue;
            l.kda_side = dalloc<float>((size_t) kKdaHeads * kKdaDim * kKdaDim, err);
            l.kda_buf[1] = l.kda_side;
            for (int k = 0; k < 3; ++k) {
                l.hist_side[k] = dalloc<float>((size_t) 3 * kKdaInner, err);
                l.hist_buf[1][k] = l.hist_side[k];
            }
            if (!depth2_on) continue;
            l.kda_side2 = dalloc<float>((size_t) kKdaHeads * kKdaDim * kKdaDim, err);
            l.kda_buf[2] = l.kda_side2;
            for (int k = 0; k < 3; ++k) {
                l.hist_side2[k] = dalloc<float>((size_t) 3 * kKdaInner, err);
                l.hist_buf[2][k] = l.hist_side2[k];
            }
        }
        if (!err.empty()) return false;
        has_mtp = true;
        if (mtp_cached)
            std::fprintf(stderr, "glm engine: MTP (NextN layer %d): %.2f GiB of routed experts in the shared expert cache "
                         "(W8-VRAM opt-in, pinned host copy), MoE rows %d\n", il,
                         (double) mtpE.blob * kExperts / 1073741824.0, mtp_moe_rows);
        else
        std::fprintf(stderr, "glm engine: MTP (NextN layer %d): %.2f GiB of routed experts in VRAM\n", il,
                     (double) mtpE.blob * kExperts / 1073741824.0);
        if (!mtp_cached && mtp_moe_rows != kMtpMoeRows)
            std::fprintf(stderr, "glm engine: W8-VRAM: NextN MoE rows %d\n", mtp_moe_rows);
        return true;
    }

    // prompt-chunk (T > 1) grouped-expert arrays, separate from the single-token ones
    int Tm = 1;
    // A chunk of >= bpf_t tokens selects nearly every expert of a layer (1137 tokens: 96% of the bytes), so
    // while one layer computes, every expert of the next MoE layer not in VRAM is copied on `xs` (after this layer's
    // own copies); the next layer waits for them before its grouped call.  V100-owned experts among them are handed
    // back after that call, like the demand-copied ones.
    // Two layers ahead when the pool holds three layers' experts: with one, the copy engine sat idle 25-50 ms per
    // layer waiting for the next layer's router (1.45 s of a 5.2 s prompt).
    // bpf_t is that threshold: EngineOptions::batch_prefetch_t, else STRATA_GLM_BATCH_PREFETCH_T, else
    // kBatchPrefetchT (below it a chunk takes its experts on demand; #78 (c-1) measured a T=64 chunk at 46.3% of a
    // layer's experts, i.e. 2.1x the bytes on the copy engine).
    // GLM53FLASH-79: the default was 64; measured TTFT (production argv, thresholds 64/96/128/192/256/512,
    // prompts 64..4096, 2026-10-11, design/analysis/bpf_threshold_20261010/results.md) made 128 the default:
    // chunks of 65..127 tokens take the demand path, which measured faster there (a 64-token chunk 1.35-1.55 s
    // against the 64 threshold's sweep 2.53-2.88 s; a 100-token chunk 1.65-1.83 s against 2.54-2.65 s), and no
    // measured length is slower than the 64 threshold (512 is: a 500-token demand chunk 2.99 s vs sweep 2.73 s).
    static constexpr int kBatchPrefetchT = 128;
    int bpf_t = kBatchPrefetchT;
    static constexpr int kBpfSlots = 3;
    // The staged (pageable) part of an entry is copied by the stager thread: the parallel memcpy into the pinned
    // staging buffers held the main thread ~30 ms per layer, so it could not enqueue the next layer meanwhile
    // (Task N: the async-staging replay -1.1 s TTFT).  Each entry has its own events, so the main thread and the
    // stager never order each other's work on a shared stream.
    struct Bpf {
        int layer = -1;                                   // the layer copied ahead, -1 = free
        bool pending = false;                             // ev not yet waited for
        cudaEvent_t ev = nullptr;                         // after its pinned copies (xs)
        cudaEvent_t go = nullptr;                         // on s when its slots were taken: copies follow it
        cudaEvent_t ev_s = nullptr;                       // after its staged copies (ss, recorded by the stager)
        std::atomic<int> staged_state{0};                 // 0 none, 1 posted, 2 issued, 3 failed
        std::vector<SlotRef> temp;                        // V100-owned slots (handed back after its grouped call)
        // (slot, expert, its device address) copied by the stager: the address is resolved on the host thread (the
        // byte cache's metadata is not the stager's to read)
        struct Staged { int32_t sl; int e; uint8_t* dst; uint64_t gen; };
        std::vector<Staged> staged;
    };
    Bpf bpf[kBpfSlots];
    // GLMNEXT-26 W239 build 5 Part 1 (STRATA_GLM_MOE_BATCH_STAGE=1, default OFF): moe_batch's demand misses of a non-sweep
    // prompt chunk over xs (pinned) / the staging ring on ss (pageable), the shared expert's FFN on s meanwhile.  The
    // three events exist only when ON with an arena (open); OFF nothing below is created or used.
    bool moe_batch_stage = false;
    cudaEvent_t demand_go = nullptr;                      // on s before the first reservation: xs / ss wait for it
    cudaEvent_t demand_ev_x = nullptr;                    // on xs after the pinned (or unstaged) demand copies
    cudaEvent_t demand_ev_s = nullptr;                    // on ss after the staged demand copies
    Bpf* bpf_of(int layer) { for (auto& b : bpf) if (b.layer == layer && layer >= 0) return &b; return nullptr; }
    Bpf* bpf_free() { for (auto& b : bpf) if (b.layer < 0) return &b; return nullptr; }
    // One layer ahead.  Two (in a prompt sweep, safe with sweep_victim) measured no better in a paired A/B (Task Q:
    // 4.416 vs 4.434, 4.493 vs 4.460 s): with one copy engine and shared RAM bandwidth the layer after next only
    // delays the next one.  LRU two-ahead was also unsafe (Task O-1).
    int bpf_depth() const { return 1; }
    // Experts outside the pinned part of the arena (the V100's, stored last) would be pageable copies: 12.7 GB/s and
    // blocking the host (the 1137-token prompt: 31 GB in 2.4 s, no overlap with compute).  They go through pinned
    // staging buffers instead - a parallel memcpy, then an async copy - after the layer's compute is enqueued.
    static constexpr int kStage = 96;                     // at most; stage_bufs of them are allocated
    uint8_t* stage_buf[kStage] = {};
    cudaEvent_t stage_ev[kStage] = {};
    bool stage_used[kStage] = {};
    int stage_next = 0;
    // STRATA_GLM_STAGE_BUFS: the ring the stager uses, default 3 (8 allocated, more if asked).  A short ring keeps the
    // CPU copies from running far ahead of the DMA: the 5090 has one copy engine under WDDM and a CPU copy running during
    // a DMA halves its rate (design/tools/dma_source_probe.cu).  Paired A/B (q_capture_20261002/ring2): 2 / 3 / 4 / 6 / 8
    // buffers 4.65 / 4.63 / 4.68 / 4.78 / 5.12 and 4.59 / 4.62 / 4.63 / 4.78 / 4.89 s; 32 / 64 were far worse.
    int stage_bufs = 3;
    int stage_priority = 0; // 3 explicit option/CLI, 2 env, 1 knob, 0 default
    int stage_alloc = 0;                                  // buffers allocated (set_knob may use fewer)
    int knob_default_bufs = 3;                            // stage_bufs at open
    float knob_default_min_p = 0, knob_default_min_p2 = 0; // opt.mtp_min_p / mtp_min_p2 at open
    std::unique_ptr<CopyPool> copier;
    int copy_threads = 8;                                 // W239 Part 2: STRATA_GLM_COPY_THREADS (default 8 = 8fd12da5)
    bool copy_nt = false;                                 // W239 Part 2: STRATA_GLM_COPY_NT=1 and cpu_avx2_nt_ok()
    bool copy_custom = false;                             // either env given (the one stderr line at open)
    cudaStream_t ss = nullptr;                            // the staged copies (in parallel with the pinned ones on xs)
    int first_moe() const {
        for (size_t il = 0; il < L.size(); ++il) if (L[il].moe) return (int) il;
        return -1;
    }
    bool no_bpf = false;                                  // STRATA_GLM_NO_BATCH_PREFETCH=1 (ablation)
    bool batch_prefetch_fits() const { return opt.arena && !no_bpf && n_slots >= 2 * kExperts + 2 * kExpertsUsed; }
    /// Phase 1 for layer nl: every expert not in VRAM gets a slot now; the pinned ones are copied on `xs` right away
    /// (after the work enqueued on `s` so far: a slot taken now may have been read by it), the pageable ones in
    /// batch_prefetch_staged().  `b` gets the entry (nullptr: no free entry).
    bool batch_prefetch(int nl, Bpf*& b, std::string& err) {
        b = bpf_free();
        if (!b) return true;
        const ArenaLayer& al = opt.arena->layer(nl);
        if (bytes_on && sweep_cur < 0) { b = nullptr; return true; }
        // before any reservation: a failure after the byte cache publishes READY entries would leave them uncopied
        // (Codex V-2); recording `go` for an entry that then goes unused is harmless
        ECK(cudaEventRecord(b->go, s));
        ECK(cudaStreamWaitEvent(xs, b->go, 0));
        b->temp.clear();
        b->staged.clear();
        b->temp.reserve(kExperts);
        b->staged.reserve(kExperts);
        // the byte cache: the whole layer in one transaction (its cached experts held first, one sweep order); if it
        // cannot be made, no copy-ahead - moe_batch takes them on demand.  From byte_admit on, a failure leaves the
        // engine broken (BCK, or guarded() on an exception).
        int32_t made[kExperts];
        if (bytes_on) {
            std::vector<ExpertAllocator::Request> rq((size_t) kExperts);
            for (int e = 0; e < kExperts; ++e) rq[(size_t) e] = {{nl, e}, al.blob};
            set_policy(nl);
            const auto r = ea.reserve_all(rq, ea_policy);
            if (!r) { b = nullptr; return true; }
            for (int e = 0; e < kExperts; ++e)
                made[e] = r.reservations[(size_t) e].created ? (int32_t) r.reservations[(size_t) e].allocation.handle.index : -1;
            byte_admit(r);
        }
        b->layer = nl;
        int n = 0;
        // the layer's cached experts first: the takes below must not evict them (they came back by demand, Task P #4)
        if (!bytes_on)
            for (int e = 0; e < kExperts; ++e)
                if (slot_of[(size_t) nl][(size_t) e] >= 0) lru_touch(slot_of[(size_t) nl][(size_t) e], false);
        for (int e = 0; e < kExperts; ++e) {
            if (bytes_on ? made[e] < 0 : slot_of[(size_t) nl][(size_t) e] >= 0) continue;
            const int32_t sl = bytes_on ? made[e] : lru_take(nl, e);
            if (opt.arena->pinned(nl, e) || !copier) {
                BCK(cudaMemcpyAsync(slot_ptr(sl), opt.arena->blob(nl, e), al.blob, cudaMemcpyHostToDevice, xs));
            } else {
                b->staged.push_back({sl, e, slot_ptr(sl), slot_ref(sl).gen});
            }
            h2d += al.blob;
            ++n;
            if (v100 && v100->slot_of(nl, e) >= 0) b->temp.push_back(slot_ref(sl));
        }
        pf_n += n;
        b->pending = n > 0;
        if (n > 0) BCK(cudaEventRecord(b->ev, xs));
        return true;
    }
    /// Phase 2: the pageable experts through the pinned staging buffers (the host is busy here, so call it once the
    /// GPU has work queued), then the event its layer waits for.
    bool batch_prefetch_staged(Bpf* b, std::string& err) {
        if (!b || b->staged.empty()) return true;
        b->staged_state.store(1);
        if (stage_trace) stage_trace->put(0, StageTrace::post, b->layer, (int) b->staged.size());
        {
            std::lock_guard<std::mutex> g(stage_m);
            stage_q.push_back(b);
        }
        stage_cv.notify_one();
        if (sync_staging) {
            if (stage_trace) stage_trace->put(0, StageTrace::sw_b, b->layer, 0, 1);
            const bool issued = stager_wait(b);
            if (stage_trace) stage_trace->put(0, StageTrace::sw_e, b->layer, issued ? 0 : -1, 1);
            if (!issued) {
                broken = "staged expert copies failed";
                err = "glm engine: " + broken;
                return false;
            }
        }
        return true;
    }
    /// The stager thread: per posted entry, after its `go` point on s, the pageable experts through the pinned staging
    /// buffers on `ss`, then ev_s.  The only user of copier / stage_buf / ss while a prompt pass runs.
    void stager_run() {
        cudaSetDevice(device);
        for (;;) {
            Bpf* b = nullptr;
            {
                std::unique_lock<std::mutex> g(stage_m);
                stage_cv.wait(g, [this] { return stage_stop || !stage_q.empty(); });
                if (stage_q.empty()) return;              // stopping
                b = stage_q.front();
                stage_q.pop_front();
                stage_busy = true;
            }
            // the owner first, right after the job left the queue: a ring that is not the engine's is not touched at
            // all (no ss wait, no cursor, no event, no copy) and the job fails through its usual end (staged_state 3)
            const bool ring_owned = stage_ring_owned();
            bool ok = ring_owned && cudaStreamWaitEvent(ss, b->go, 0) == cudaSuccess;
            const ArenaLayer& al = opt.arena->layer(b->layer);
            StageTrace* const tr = stage_trace.get();     // D0 (nullptr: off); copy numbers i from 1 in job order
            if (tr) tr->put(1, StageTrace::job_b, b->layer, (int) b->staged.size());
            const bool poll = stage_poll;                 // D2 (set only while the stager is idle: set_knob drains)
            int i = 0;
            if (ring_owned) for (const auto& st : b->staged) {   // each expert through the ring of stage_bufs buffers
                const int k = stage_next;
                stage_next = (stage_next + 1) % stage_bufs;
                ++i;
                if (stage_used[k]) {
                    nvtxRangePushA("stage: buffer free");
                    if (tr) tr->put(1, StageTrace::buf_b, b->layer, i, k);
                    bool fell_back = false;
                    ok = poll ? stage_wait_poll(stage_ev[k], fell_back) : cudaEventSynchronize(stage_ev[k]) == cudaSuccess;
                    if (tr) tr->put(1, StageTrace::buf_e, b->layer, i, !ok ? -1 : fell_back ? 1 : 0);
                    nvtxRangePop();
                }
                if (!ok) break;
                nvtxRangePushA("stage: cpu copy");
                if (tr) tr->put(1, StageTrace::cpy_b, b->layer, i, k);
                const bool owned = stage_copy(stage_buf[k], opt.arena->blob(b->layer, st.e), al.blob);
                nvtxRangePop();
                if (!owned) { ok = false; break; }        // the job fails as a failed copy would
                if (tr) tr->put(1, StageTrace::iss_b, b->layer, i, k);
                ok = cudaMemcpyAsync(st.dst, stage_buf[k], al.blob, cudaMemcpyHostToDevice, ss) == cudaSuccess &&
                     cudaEventRecord(stage_ev[k], ss) == cudaSuccess;
                if (tr) tr->put(1, StageTrace::iss_e, b->layer, i, ok ? 0 : -1);
                stage_used[k] = true;
                if (!ok) break;
            }
            ok = ok && cudaEventRecord(b->ev_s, ss) == cudaSuccess;
            if (tr) tr->put(1, StageTrace::job_e, b->layer, i, ok ? 0 : -1);
            b->staged.clear();
            {
                std::lock_guard<std::mutex> g(stage_m);
                b->staged_state.store(ok ? 2 : 3);
                stage_busy = false;
            }
            stage_cv.notify_all();
        }
    }
    // D2 (diagnostic; STRATA_GLM_STAGE_POLL=1 / knob "stage_poll", "defaults" -> 0): the stager's buffer wait as a
    // cudaEventQuery poll every poll_us instead of cudaEventSynchronize.
    bool stage_poll = false;
    int stage_fallbacks = 0;                              // stager thread; read once it is idle (poll_report)
    /// D2 (stager thread): until stage_ev[k] e has completed.  The same event and the same buffer reuse after it; on
    /// a pending error, an unexpected query result or kPollLimitMs the original cudaEventSynchronize decides `ok`.
    bool stage_wait_poll(cudaEvent_t e, bool& fell_back) {
        int r = -1;
        if (cudaPeekAtLastError() == cudaSuccess) {
            std::chrono::steady_clock::time_point last{};
            const auto every = std::chrono::microseconds(std::max(1, poll_us));
            r = poll_until([&](std::chrono::steady_clock::time_point now) -> int {
                if (now - last < every) return 0;
                last = now;
                return query_state(cudaEventQuery(e));
            });
        }
        fell_back = r != 1;
        if (!fell_back) return true;
        ++stage_fallbacks;
        return cudaEventSynchronize(e) == cudaSuccess;
    }
    /// Until the stager has issued entry b's copies (its ev_s is recorded); false if they failed.
    bool stager_wait(Bpf* b) {
        std::unique_lock<std::mutex> g(stage_m);
        stage_cv.wait(g, [b] { return b->staged_state.load() >= 2; });
        return b->staged_state.load() == 2;
    }
    /// Until the stager is idle with nothing queued (reset, teardown).
    void stager_drain() {
        std::unique_lock<std::mutex> g(stage_m);
        stage_cv.wait(g, [this] { return stage_q.empty() && !stage_busy; });
    }
    std::thread stager;
    int32_t *h_ids = nullptr, *d_ids = nullptr;           // the prompt's router ids, mapped (STRATA_GLM_IDS_COPY=1: off)
    cudaEvent_t ids_ev = nullptr;
    bool ids_copy = false;                                // STRATA_GLM_IDS_COPY=1 (A/B): the pageable D2H
    // D1 (diagnostic; STRATA_GLM_IDS_POLL=<mode> / knob "ids_poll", "defaults" -> 0): the prompt's ids wait without a
    // blocking CUDA wait.  1: cudaEventQuery(ids_ev) every poll_us; 2: the mapped ids themselves (set to -1 before
    // copy_i32_kernel, ids_ev still recorded); 3: as 2 without the record, one cudaStreamQuery(s) as the submission
    // flush.  STRATA_GLM_POLL_US / knob "poll_us" (default 20): the query interval (D1 mode 1, D2).
    int ids_poll = 0;
    int poll_us = 20;
    int ids_fallbacks = 0;                                // polls that ended in the original wait (main thread)
    /// D1 / D2: the polls that fell back to the blocking wait since the last report (reset, teardown: stager idle).
    void poll_report() {
        if (!ids_fallbacks && !stage_fallbacks) return;
        std::fprintf(stderr, "glm engine: diagnostic polls fell back to the blocking wait: ids %d, stage %d\n",
                     ids_fallbacks, stage_fallbacks);
        ids_fallbacks = stage_fallbacks = 0;
    }
    /// D1: the wait for copy_i32_kernel's n ids in h_ids.  Same kernels, streams and ids as the blocking wait; on a
    /// pending error, an unexpected query result or kPollLimitMs the original wait (cudaEventSynchronize, mode 3
    /// cudaStreamSynchronize: nothing follows copy_i32_kernel on s) runs, so failures report as before (ECK).
    bool ids_poll_wait(int mode, int n, bool& fell_back, std::string& err) {
        int r = -1;
        if (cudaPeekAtLastError() == cudaSuccess) {       // else the original wait below reports it
            r = mode == 3 ? std::min(0, query_state(cudaStreamQuery(s))) : 0;   // done or not: poll the ids
            if (r == 0) {
                const volatile int32_t* const v = h_ids;
                int seen = 0;                             // ids [0, seen) have landed (each is written once, >= 0)
                std::chrono::steady_clock::time_point last{};
                const auto every = std::chrono::microseconds(std::max(1, poll_us));
                r = poll_until([&](std::chrono::steady_clock::time_point now) -> int {
                    if (mode == 1) {
                        if (now - last < every) return 0;
                        last = now;
                        return query_state(cudaEventQuery(ids_ev));
                    }
                    while (seen < n && v[seen] != -1) ++seen;
                    return seen == n ? 1 : 0;
                });
            }
        }
        fell_back = r != 1;
        if (fell_back) {
            ++ids_fallbacks;
            if (mode == 3) ECK(cudaStreamSynchronize(s));
            else ECK(cudaEventSynchronize(ids_ev));
        }
        std::atomic_thread_fence(std::memory_order_acquire);   // the ids are read after this (as router_wait)
        _mm_lfence();
        return true;
    }
    // Switch "ids_doorbell" (STRATA_GLM_IDS_DOORBELL=1; default off, GLM53FLASH-53): the prompt's ids wait without an
    // event record and without a blocking CUDA wait.  ids_publish_kernel writes the ids and then a completion word (a
    // mapped cache line of its own, allocated when first enabled).  Starting OFF preserves the old CUDA calls; after
    // ON -> OFF the allocation is retained until destruction (cudaFreeHost is then an additional CUDA call).  The host flushes the
    // submission with one cudaStreamQuery(s) and reads that word until it is this wait's sequence number.  After
    // ids_doorbell_ms (knob, default kPollLimitMs; 0: at once), on a pending error or an unexpected query result:
    // cudaStreamSynchronize(s) - nothing follows the kernel on s - and the word must then match (else an error).
    // A valid natural timeout (default 1000 ms) latches OFF for later layers / requests until an explicit switch ON.
    bool ids_doorbell = true;
    bool ids_db_auto_disabled = false;                  // reset / knob defaults do not clear this latch
    uint32_t *h_ids_seq = nullptr, *d_ids_seq = nullptr;  // the completion word (64 mapped bytes), see ids_doorbell_prepare
    /// The completion word, once (set_switch / the env at open).  false: no word, the switch stays off.
    bool ids_doorbell_prepare() {
        if (h_ids_seq || !h_ids) return true;             // no mapped ids (max_batch <= kDecT): the switch has no effect
        // Portable as h_router: set_switch may run on a thread whose current device is not the engine's
        if (cudaHostAlloc((void**) &h_ids_seq, 64, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            reinterpret_cast<uintptr_t>(h_ids_seq) % 64 != 0 ||
            cudaHostGetDevicePointer((void**) &d_ids_seq, h_ids_seq, 0) != cudaSuccess ||
            reinterpret_cast<uintptr_t>(d_ids_seq) % IdsCompletionAtomic::required_alignment != 0) {
            if (h_ids_seq) cudaFreeHost(h_ids_seq);
            h_ids_seq = d_ids_seq = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        ::new (static_cast<void*>(h_ids_seq)) uint32_t;  // start the plain scalar's lifetime, without a raw word store
        IdsCompletionAtomic(*h_ids_seq).store(kIdsUnpublished, cuda::memory_order_relaxed);
        return true;
    }
    uint32_t ids_sequence = 0;                            // host only; wraps, skips 0 / -1 bits; serialized callers only
    int ids_doorbell_ms = kPollLimitMs;                   // knob "ids_doorbell_ms": the bounded poll
    int ids_spin_us = 0;                       // knob "ids_spin_us": _mm_pause this long, then yield between reads
    bool ids_doorbell_verify = false;                     // knob "ids_doorbell_verify" (validation): re-read after a sync
    bool ids_doorbell_injected = false;                   // validation knob: injected timeouts must not latch auto OFF
    uint64_t ids_db_waits = 0, ids_db_fallbacks = 0, ids_db_verified = 0, ids_db_mismatch = 0;
    uint64_t ids_db_timeouts = 0, ids_db_auto_offs = 0, ids_db_forced = 0, ids_db_injected = 0;
    // W8-SMALL (opt-in, default off; OFF keeps every call and line above as it was):
    //   STRATA_GLM_IDS_DOORBELL_CLASSIFY=1 / knob "ids_doorbell_classify": at the deadline one cudaStreamQuery(s)
    //     decides.  s still running ("busy": the GPU's own time) -> the stream-sync fallback for this wait only, no
    //     latch.  s complete and the word still unseen -> the old latch (auto OFF).  One stderr line per timeout.
    //   STRATA_GLM_IDS_REQUERY_MS=<n> / knob "ids_requery_ms" (0 = off): cudaStreamQuery(s) again every n ms of a
    //     poll (the first query flushes the WDDM submission once; this repeats it).
    bool ids_doorbell_classify = false;
    int ids_requery_ms = 0;
    uint64_t ids_db_busy = 0, ids_db_late = 0, ids_db_requeries = 0;
    uint32_t ids_next_sequence() {
        do { ++ids_sequence; } while (ids_sequence == 0 || ids_sequence == kIdsUnpublished);
        return ids_sequence;
    }
    bool ids_doorbell_wait(uint32_t expected, bool& fell_back, bool& natural_timeout, std::string& err,
                           int il = -1, int T = 0) {
        const IdsCompletionAtomic word(*h_ids_seq);
        natural_timeout = false;
        ++ids_db_waits;
        bool published = false;
        const cudaError_t launch_error = cudaPeekAtLastError();
        const cudaError_t query_error = launch_error == cudaSuccess ? cudaStreamQuery(s) : cudaSuccess;
        const bool cuda_error = launch_error != cudaSuccess || (query_error != cudaSuccess && query_error != cudaErrorNotReady);
        if (!cuda_error) {                              // query flushes submission (WDDM); even "done" must publish
            if (ids_doorbell_ms == 0) ++ids_db_forced;   // force a sync even if the word already matches
            else {
                using Clock = std::chrono::steady_clock;
                const Clock::time_point t0 = Clock::now(), yield_at = t0 + std::chrono::microseconds(ids_spin_us),
                                        until = t0 + std::chrono::milliseconds(ids_doorbell_ms);
                Clock::time_point requery_at = t0 + std::chrono::milliseconds(ids_requery_ms);
                for (;;) {
                    if (word.load(cuda::memory_order_acquire) == expected) { published = true; break; }
                    const Clock::time_point now = Clock::now();
                    if (now >= until) {
                        if (ids_doorbell_injected) ++ids_db_injected;
                        else if (ids_doorbell_classify) {
                            // W8-SMALL (opt-in): a timeout while s is still running is the GPU's time, not a lost
                            // completion word: no latch.  Only "s complete and the word still not seen" latches.
                            const cudaError_t q = cudaStreamQuery(s);
                            ++ids_db_timeouts;
                            db_diag.query = q;
                            db_diag.t_deadline = now;
                            db_diag.elapsed_ms = std::chrono::duration<double, std::milli>(now - t0).count();
                            if (q == cudaErrorNotReady) { ++ids_db_busy; db_diag.cls = "gpu_busy(no latch)"; }
                            else if (q == cudaSuccess && word.load(cuda::memory_order_acquire) == expected) {
                                ++ids_db_late; published = true;     // published between the read and the query
                                db_diag.cls = "word_after_query(no latch)";
                            } else {                                 // complete (or an error): the old latch
                                natural_timeout = true;
                                db_diag.cls = q == cudaSuccess ? "complete_no_word(latch)" : "query_error(latch)";
                            }
                            db_diag.pending = true;
                        } else { ++ids_db_timeouts; natural_timeout = true; }
                        break;
                    }
                    if (ids_requery_ms > 0 && now >= requery_at) {   // W8-SMALL (opt-in): re-flush the submission
                        const cudaError_t q = cudaStreamQuery(s);
                        ++ids_db_requeries;
                        if (q != cudaSuccess && q != cudaErrorNotReady) break;   // an error: the fallback reports it
                        requery_at = now + std::chrono::milliseconds(ids_requery_ms);
                    }
                    if (now >= yield_at) std::this_thread::yield();
                    else for (int i = 0; i < 16; ++i) _mm_pause();
                }
            }
        }
        fell_back = !published;
        if (fell_back) {
            ++ids_db_fallbacks;
            ECK(cudaStreamSynchronize(s));
            if (cuda_error) {
                err = std::string("glm engine: prompt ids ") + (launch_error != cudaSuccess ? "launch: " : "query: ") +
                      cudaGetErrorString(launch_error != cudaSuccess ? launch_error : query_error);
                return false;                          // a later successful sync never masks a CUDA error
            }
            if (word.load(cuda::memory_order_acquire) != expected) {
                ++ids_db_mismatch;
                err = "glm engine: prompt ids completion sequence mismatch"; return false;
            }
        }
        if (db_diag.pending) ids_doorbell_timeout_line(il, T);
        return true;
    }
    /// W8-SMALL (opt-in "ids_doorbell_classify"): one stderr line per timeout - where (layer, chunk rows, the wait's
    /// index in this request), the poll's length, s at the deadline (busy / complete) and how long the stream sync then
    /// took.  A long sync after "busy" is the GPU's own time (paging, another process); a short one after a long busy
    /// poll is work that only the sync pushed out.
    struct DbDiag {
        bool pending = false;
        cudaError_t query = cudaSuccess;
        double elapsed_ms = 0;
        const char* cls = "";
        std::chrono::steady_clock::time_point t_deadline;
    } db_diag;
    void ids_doorbell_timeout_line(int il, int T) {
        const double sync_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - db_diag.t_deadline).count();
        std::fprintf(stderr, "glm engine: ids doorbell timeout: layer=%d T=%d wait=%llu poll_ms=%.1f at_deadline=%s "
                     "after_ms=%.1f class=%s\n", il, T, (unsigned long long) ids_db_waits, db_diag.elapsed_ms,
                     db_diag.query == cudaErrorNotReady ? "busy" : db_diag.query == cudaSuccess ? "complete" : "error",
                     sync_ms, db_diag.cls);
        db_diag.pending = false;
    }
    void ids_doorbell_disable_on_timeout() {
        ids_doorbell = false;
        ids_db_auto_disabled = true;
        ++ids_db_auto_offs;
        std::fprintf(stderr, "glm engine: ids doorbell auto OFF: natural timeout (%d ms), valid synchronized ids; "
                     "event wait until explicit re-enable\n", ids_doorbell_ms);
    }
    /// The ids after the word (or after the fallback's stream sync).  A -1 left after the word: counted, then the
    /// documented wait (cudaStreamSynchronize) and a re-read; a -1 after a stream sync is an error (never used).
    uint64_t ids_db_sentinel = 0;                         // words seen with a -1 still in the ids (re-read after a sync)
    bool ids_doorbell_read(uint32_t expected, std::vector<int32_t>& ids, bool& fell_back, std::string& err) {
        std::memcpy(ids.data(), h_ids, ids.size() * sizeof(int32_t));
        auto incomplete = [&] { for (int32_t e : ids) if (e < 0) return true; return false; };
        if (incomplete() && !fell_back) {
            ++ids_db_sentinel;
            ++ids_db_fallbacks;
            ECK(cudaStreamSynchronize(s));
            fell_back = true;
            if (IdsCompletionAtomic(*h_ids_seq).load(cuda::memory_order_acquire) != expected) {
                ++ids_db_mismatch;
                err = "glm engine: prompt ids completion sequence mismatch after sentinel re-read"; return false;
            }
            std::memcpy(ids.data(), h_ids, ids.size() * sizeof(int32_t));
        }
        if (incomplete()) { err = "glm engine: prompt ids incomplete after a stream sync"; return false; }
        for (int32_t e : ids) if (e >= kExperts) { err = "glm engine: prompt ids expert out of range"; return false; }
        return true;
    }
    /// Validation only (knob "ids_doorbell_verify"): after the documented wait (cudaStreamSynchronize), the mapped ids
    /// must be the ones read at the completion word; a difference is counted, reported and fails the pass.
    bool ids_doorbell_check(uint32_t expected, const std::vector<int32_t>& seen, bool fell_back, std::string& err) {
        if (fell_back) return true;                       // already read after the blocking wait
        ECK(cudaStreamSynchronize(s));
        ++ids_db_verified;
        if (IdsCompletionAtomic(*h_ids_seq).load(cuda::memory_order_acquire) != expected ||
            std::memcmp(seen.data(), h_ids, seen.size() * sizeof(int32_t)) != 0) {
            ++ids_db_mismatch;
            err = "glm engine: prompt ids read at the completion word differ from the ids after a stream sync";
            return false;
        }
        return true;
    }
    void ids_doorbell_report() {
        if (!ids_db_waits) return;
        std::fprintf(stderr, "glm engine: ids doorbell: %llu waits, %llu fallbacks, %llu verified, %llu mismatches, "
                     "%llu sentinel re-reads, %llu natural timeouts, %llu auto OFFs, %llu forced fallbacks, "
                     "%llu injected timeouts, auto OFF reason: %s\n",
                     (unsigned long long) ids_db_waits, (unsigned long long) ids_db_fallbacks,
                     (unsigned long long) ids_db_verified, (unsigned long long) ids_db_mismatch,
                     (unsigned long long) ids_db_sentinel, (unsigned long long) ids_db_timeouts,
                     (unsigned long long) ids_db_auto_offs, (unsigned long long) ids_db_forced,
                     (unsigned long long) ids_db_injected, ids_db_auto_disabled ? "natural timeout" : "none");
        if (ids_doorbell_classify || ids_requery_ms > 0)  // W8-SMALL: only with the opt-in (OFF: the line above alone)
            std::fprintf(stderr, "glm engine: ids doorbell classify: %llu busy timeouts (no latch), %llu words after "
                         "the query, %llu requeries\n", (unsigned long long) ids_db_busy,
                         (unsigned long long) ids_db_late, (unsigned long long) ids_db_requeries);
        ids_db_busy = ids_db_late = ids_db_requeries = 0;
        ids_db_waits = ids_db_fallbacks = ids_db_verified = ids_db_mismatch = ids_db_sentinel = 0;
        ids_db_timeouts = ids_db_auto_offs = ids_db_forced = ids_db_injected = 0;
    }
    std::FILE* route_dump = nullptr;                      // STRATA_GLM_DUMP_ROUTES=<file>: prompt routing per layer
    // W10-ROUTES (opt-in STRATA_GLM_DUMP_DECODE_ROUTES=<file>, default OFF: nullptr, nothing below runs): one line per
    // decode pass (T <= kDecT) and MoE layer from moe_block, and per NextN MoE call from mtp_forward (host path):
    //   D <pass> <pos> <kind> <layer> <T> <tok,...> | <expert><src>:<weight> x8 | ...   (one '|' group per row)
    //   N <pass> <mpos> <kind> 45 <rows> - | <expert>R:<weight> x8 | ...                (NextN; R resident, X cache)
    //   (v2, W14-ROUTEW: <weight> = the router weight combine uses, %.5g; v1 had no ":<weight>")
    //   R <pass>                                                                    (reset_sequence)
    // src: H 5090 cache hit, P hit on a prefetched slot, E hit on an early (W8-COPYADV) copy, V V100, M miss copied,
    // C CPU, D on-demand pool.  kind: d plain step / forward, s MTP round's plain step (unlikely draft), v MTP verify
    // pass (row 0 the confirmed token, rows >= 1 drafts).  Host-only writes: no CUDA call is added on the trunk.
    std::FILE* dr_file = nullptr;
    uint64_t dr_pass = 0;
    int64_t dr_pos = 0;
    int dr_T = 0;
    char dr_kind = 'd';
    int32_t dr_tok[4] = {};
    // STRATA_GLM_PROMPT_STATE_HASH=<file> (diagnostic, off by default): one line per hashed block of a prompt, so two
    // runs can be compared without moving every activation to the host (GLM53FLASH-82's bitwise A/B).
    std::FILE* state_hash = nullptr;
    bool state_hash_decode = false; // optional post-rollback snapshots; old diagnostic schedule stays the default
    std::FILE* state_logits = nullptr;
    std::vector<uint8_t> hash_stage;
    /// FNV-1a 64 over `bytes` at `p`, chained from `h` (the same bytes always give the same hash).
    static uint64_t fnv1a(uint64_t h, const uint8_t* p, size_t bytes) {
        for (size_t i = 0; i < bytes; ++i) { h ^= p[i]; h *= 1099511628211ull; }
        return h;
    }
    /// Hashes a device range in 2 MiB slices (a synchronous D2H each); returns false on a CUDA error.
    bool hash_range(const void* dev, size_t bytes, uint64_t& out, std::string& err) {
        out = 14695981039346656037ull;
        const size_t slice = 2u << 20;
        if (hash_stage.size() < std::min(bytes, slice)) hash_stage.resize(std::min(bytes, slice));
        for (size_t off = 0; off < bytes; off += slice) {
            const size_t n = std::min(slice, bytes - off);
            if (cudaMemcpy(hash_stage.data(), (const char*) dev + off, n, cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = std::string("hash D2H: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            out = fnv1a(out, hash_stage.data(), n);
        }
        return true;
    }
    void state_note(const char* kind, int64_t a, uint64_t h, int64_t bytes) {
        if (!state_hash) return;
        std::fprintf(state_hash, "%s %lld %016llx %lld\n", kind, (long long) a, (unsigned long long) h,
                     (long long) bytes);
    }
    /// One prompt chunk's residual after the 45 layers (the group path's ring face, the chunk-major pass's P.R).
    bool state_hash_chunk(int64_t at, const float* rows, int T, std::string& err) {
        if (!state_hash) return true;
        const auto rc = cudaStreamSynchronize(s);
        if (rc != cudaSuccess) { err = std::string("state hash sync: ") + cudaGetErrorString(rc); return false; }
        uint64_t h = 0;
        if (!hash_range(rows, size_t(T) * kHc * kEmbd * sizeof(float), h, err)) return false;
        state_note("chunk", at, h, int64_t(T));
        return true;
    }
    // Copy the logical tail in order, including a possible physical ring split. This
    // diagnostic deliberately excludes evicted history and speculative future rows.
    bool state_raw_tail(DsaCache c, int64_t end, const char* key_label, const char* gate_label,
                        int64_t layer, std::string& err) {
        const int64_t begin = dsa_raw_tail_begin(end), rows = end - begin;
        const size_t row_bytes = kIdxDim * sizeof(uint16_t);
        std::vector<uint8_t> tail(size_t(rows) * row_bytes);
        for (int k = 0; k < 2; ++k) {
            const uint16_t* dev = k == 0 ? c.key : c.gate;
            for (int64_t at = begin; at < end;) {
                const int64_t address = dsa_raw_address(c, at);
                const int64_t count = std::min(end - at, dsa_raw_capacity(c) - address);
                if (cudaMemcpy(tail.data() + size_t(at - begin) * row_bytes,
                               dev + address * kIdxDim, size_t(count) * row_bytes,
                               cudaMemcpyDeviceToHost) != cudaSuccess) {
                    err = "state raw tail D2H failed"; return false;
                }
                at += count;
            }
            state_note(k == 0 ? key_label : gate_label, layer,
                       fnv1a(14695981039346656037ull, tail.data(), tail.size()), rows);
        }
        return true;
    }
    /// The prompt's logits and every layer's recurrent / cache state: the parts the next decode pass reads.
    bool state_hash_final(std::string& err) {
        if (!state_hash) return true;
        const auto rc = cudaStreamSynchronize(s);
        if (rc != cudaSuccess) { err = std::string("state hash sync: ") + cudaGetErrorString(rc); return false; }
        std::fprintf(state_hash, "snapshot %lld %lld\n", (long long)pos, (long long)mpos);
        std::vector<float> values(kVocab);
        if (cudaMemcpy(values.data(), logits, size_t(kVocab) * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) { err = "state logits D2H failed"; return false; }
        const int64_t header[2] = {pos, kVocab};
        if (std::fwrite(header, sizeof(header), 1, state_logits) != 1 ||
            std::fwrite(values.data(), sizeof(float), values.size(), state_logits) != values.size()) { err = "state logits write failed"; return false; }
        std::fflush(state_logits);
        uint64_t head = 0;
        if (!hash_range(logits, size_t(kVocab) * sizeof(float), head, err)) return false;
        state_note("logits", 0, head, kVocab);
        for (size_t il = 0; il < L.size(); ++il) {
            const Layer& l = L[il];
            if (l.kda) {
                uint64_t h = 0;
                if (!hash_range(l.kda_state, size_t(kKdaHeads) * kKdaDim * kKdaDim * sizeof(float), h, err)) return false;
                state_note("kda_state", int64_t(il), h, int64_t(kKdaHeads) * kKdaDim * kKdaDim);
                for (int k = 0; k < 3; ++k) {
                    if (!hash_range(l.hist[k], size_t(3) * kKdaInner * sizeof(float), h, err)) return false;
                    state_note("kda_hist", int64_t(il) * 8 + k, h, int64_t(3) * kKdaInner);
                }
            } else {
                const int64_t pools = pos / kPool; // only completed pools are initialized
                uint64_t h = 0;
                if (!hash_range(l.cache.latent, size_t(pos) * size_t(lat_row), h, err)) return false;
                state_note("mla_latent", int64_t(il), h, int64_t(pos));
                if (dsa_raw_capacity(l.cache) == l.cache.cap) {
                    if (!hash_range(l.cache.key, size_t(pos) * kIdxDim * sizeof(uint16_t), h, err)) return false;
                    state_note("dsa_key", int64_t(il), h, int64_t(pos));
                    if (!hash_range(l.cache.gate, size_t(pos) * kIdxDim * sizeof(uint16_t), h, err)) return false;
                    state_note("dsa_gate", int64_t(il), h, int64_t(pos));
                }
                if (!state_raw_tail(l.cache, pos, "dsa_key_tail", "dsa_gate_tail", int64_t(il), err)) return false;
                if (!hash_range(l.cache.pooled, size_t(pools) * kIdxDim * sizeof(uint16_t), h, err)) return false;
                state_note("dsa_pooled", int64_t(il), h, pools);
            }
        }
        if (has_mtp) {
            uint64_t h = 0;
            if (!hash_range(mtp.cache.latent, size_t(mpos) * size_t(lat_row), h, err)) return false;
            state_note("mtp_latent", 0, h, int64_t(mpos));
            if (!hash_range(hprev, size_t(kEmbd) * sizeof(float), h, err)) return false;
            state_note("hprev", 0, h, kEmbd);
            for (int k = 0; k < 3; ++k) {
                if (k < 2 && dsa_raw_capacity(mtp.cache) != mtp.cache.cap) continue;
                const auto* dev = k == 0 ? mtp.cache.key : k == 1 ? mtp.cache.gate : mtp.cache.pooled;
                const int64_t rows = k == 2 ? mpos / kPool : mpos;
                if (!hash_range(dev, size_t(rows) * kIdxDim * sizeof(uint16_t), h, err)) return false;
                state_note(k == 0 ? "mtp_key" : k == 1 ? "mtp_gate" : "mtp_pooled", 0, h, rows);
            }
            if (!state_raw_tail(mtp.cache, mpos, "mtp_key_tail", "mtp_gate_tail", 0, err)) return false;
        }
        std::fflush(state_hash);
        return true;
    }
    std::mutex stage_m;
    std::condition_variable stage_cv;
    std::deque<Bpf*> stage_q;
    bool stage_stop = false, stage_busy = false;
    bool sync_staging = false;                            // STRATA_GLM_SYNC_STAGING=1: wait like before (A/B)
    std::unique_ptr<StageTrace> stage_trace;              // D0: STRATA_GLM_STAGE_TRACE=<file> (diagnostic), else null
    int device = 0;
    /// Copies ahead for the layers after `il` (or from the first MoE layer, il = -1) that are not in flight yet, up to
    /// bpf_depth() layers; phase 1 now, the entries for phase 2 into `fresh`.
    bool batch_prefetch_ahead(int il, std::vector<Bpf*>& fresh, std::string& err) {
        int nl = il < 0 ? first_moe() : next_moe(il);
        for (int d = 0; d < bpf_depth() && nl >= 0; ++d, nl = next_moe(nl)) {
            if (bpf_of(nl)) continue;
            Bpf* b = nullptr;
            if (!batch_prefetch(nl, b, err)) return false;
            if (!b) break;
            fresh.push_back(b);
        }
        return true;
    }
    // Protect all existing incoming hits before taking any misses. No eviction may touch either lease.
    bool prompt_preload(PromptOverlap& o, int il, std::string& err, const std::atomic<bool>* stop) {
        PromptTrace trace(opt.prompt_trace,"GLM.prompt.overlap.preload");
        PromptLease& incoming=o.incoming;
        if(incoming.layer>=0 || !incoming.staged.empty()) {err="overlap incoming lease already occupied";return false;}
        if(stop && stop->load()) {err="prompt canceled";return false;}
        incoming.layer=il;
        for(int e=0;e<kExperts;++e) {
            const int32_t sl=slot_of[size_t(il)][size_t(e)];
            if(sl<0)continue;
            if(sl>=n_slots || pool_key[size_t(sl)]!=int64_t(il)*1024+e || o.held[size_t(sl)]) {
                err="overlap cached expert ownership mismatch";return false;
            }
            o.held[size_t(sl)]=1;incoming.slots[e]=sl;lru_touch(sl,false);
        }
        ECK(cudaEventRecord(overlap_go,s));
        ECK(cudaStreamWaitEvent(xs,overlap_go,0));
        ECK(cudaStreamWaitEvent(ss,overlap_go,0));
        const ArenaLayer& al=opt.arena->layer(il);
        for(int e=0;e<kExperts;++e) {
            if(stop && stop->load()) {err="prompt canceled";return false;}
            if(incoming.slots[e]>=0)continue;
            int32_t sl=lru_tail;
            while(sl>=0 && o.held[size_t(sl)])sl=lru_prev[size_t(sl)];
            if(sl<0) {err="overlap has no unprotected expert slot";return false;}
            lru_take_slot(sl,il,e);o.held[size_t(sl)]=1;incoming.slots[e]=sl;
            if(opt.arena->pinned(il,e)) {
                ECK(cudaMemcpyAsync(slot_ptr(sl),opt.arena->blob(il,e),al.blob,cudaMemcpyHostToDevice,xs));
            } else incoming.staged.emplace_back(sl,e);
            h2d+=al.blob;++pf_n;
        }
        if(incoming.staged.empty()) {
            ECK(cudaEventRecord(incoming.ready,xs));incoming.recorded=true;
        }
        return true;
    }
    // Called only once compute has been queued. Existing stage events protect every host-buffer overwrite.
    bool prompt_stage(PromptOverlap& o, std::string& err, const std::atomic<bool>* stop) {
        PromptLease& incoming=o.incoming;
        if(incoming.layer<0 || incoming.recorded)return true;
        if(!stage_ring_owned()) {                         // before the cursor, the events, the copies and ss
            err="glm engine: the staging ring is not the engine's (fast prefill holds it)";return false;
        }
        PromptTrace trace(opt.prompt_trace,"GLM.prompt.overlap.staging");
        const ArenaLayer& al=opt.arena->layer(incoming.layer);
        for(auto [sl,e]:incoming.staged) {
            if(stop && stop->load()) {err="prompt canceled";return false;}
            const int k=stage_next;stage_next=(stage_next+1)%stage_bufs;
            if(stage_used[k])ECK(cudaEventSynchronize(stage_ev[k]));
            if(stop && stop->load()) {err="prompt canceled";return false;}
            if(!stage_copy(stage_buf[k],opt.arena->blob(incoming.layer,e),al.blob)) {
                err="glm engine: the staging ring is not the engine's (fast prefill holds it)";return false;
            }
            if(stop && stop->load()) {err="prompt canceled";return false;}
            ECK(cudaMemcpyAsync(slot_ptr(sl),stage_buf[k],al.blob,cudaMemcpyHostToDevice,ss));
            ECK(cudaEventRecord(stage_ev[k],ss));stage_used[k]=true;
        }
        incoming.staged.clear();
        ECK(cudaEventRecord(overlap_done,ss));ECK(cudaStreamWaitEvent(xs,overlap_done,0));
        ECK(cudaEventRecord(incoming.ready,xs));incoming.recorded=true;
        return true;
    }
    bool prompt_lease_valid(const PromptOverlap& o, const PromptLease& lease, std::string& err) const {
        for(int e=0;e<kExperts;++e) {
            const int32_t sl=lease.slots[e];
            if(sl<0 || sl>=n_slots || !o.held[size_t(sl)] ||
               pool_key[size_t(sl)]!=int64_t(lease.layer)*1024+e ||
               slot_of[size_t(lease.layer)][size_t(e)]!=sl) {
                err="overlap protected expert lease lost";return false;
            }
        }
        return true;
    }
    bool prompt_promote(PromptOverlap& o, int il, std::string& err) {
        if(o.current.layer>=0 || o.incoming.layer!=il || !o.incoming.recorded ||
           !o.incoming.staged.empty() || !prompt_lease_valid(o,o.incoming,err)) {
            if(err.empty())err="overlap invalid layer transition";return false;
        }
        std::swap(o.current,o.incoming);
        return true; // attention may run now; the first expert chunk waits on current.ready
    }
    bool prompt_release(PromptOverlap& o, std::string& err) {
        if(!o.current.waited || !prompt_lease_valid(o,o.current,err)) {
            if(err.empty())err="overlap current lease was never consumed";return false;
        }
        // The caller has synchronized the final chunk. Retain valid cache hits; V100 temporaries are forbidden.
        for(int32_t sl:o.current.slots)o.held[size_t(sl)]=0;
        o.current.clear();
        return true;
    }
    std::vector<unsigned long long> h_bptr;
    std::vector<int32_t> h_bstart, h_btok, h_bdst;
    int32_t h_bn = 0;
    unsigned long long* bgrp_ptr = nullptr;

    int32_t *bgrp_start = nullptr, *bn_groups = nullptr, *bent_tok = nullptr, *bent_dst = nullptr;

    const char* cleanup_error = nullptr; // sticky literal; cleanup never allocates an error string

    bool disk_cache_invalid = false;

    bool failure_scope_active = false, failure_scope_failed = false;
    bool failure_invalidate = false;
    cudaEvent_t overlap_go = nullptr, overlap_done = nullptr;

    bool unusable(std::string& err) const {

        if (!broken.empty()) {

            err = "glm engine: unusable after an earlier engine failure (" + broken + ")";

            return true;

        }

        if (cleanup_error) {

            err = std::string("glm engine: unusable after an earlier engine failure (") + cleanup_error + ")";

            return true;

        }

        if (fast_quarantined) {                           // broken's text could not be set (fast_quarantine_mark)
            err = "glm engine: unusable after an earlier engine failure (fast prefill: no drain proof)";
            return true;
        }

        return false;

    }

    void reset_sequence(bool invalidate) noexcept {
        if(diag)diag->reset_begin(invalidate ? telemetry::ResetCause::FailureReset : telemetry::ResetCause::PublicReset);
        sweep_cur=-1; n_logits=1; snap=false; keep_hidden=false;
        // Drain every posted host job before touching router generations or releasing ownership.
        stager_drain();
        if(stage_trace)stage_trace->dump();
        if (dr_file) { std::fprintf(dr_file, "R %llu\n", (unsigned long long) dr_pass); std::fflush(dr_file); }   // W10-ROUTES
        miss_skip_report();                               // W14-MISSSKIP (opt-in only)
        poll_report();
        ids_doorbell_report(); // GLM53FLASH-56: public and failure resets share this drain path
        ring_lend_report();   // W8-VRAM opt-in only (running totals, printed when they changed)
        mtp_cache_report();   // W8-VRAM opt-in only (running totals since open, printed when they changed)
        aged_lfu_report();    // W226 aged_lfu only (running totals, printed when they changed)
        el_report();          // W14 opt-in only (printed when it changed)
        bridge_report();      // W247 C3 opt-in only (running totals, printed when they changed)
        kda_keyed_report();   // opt-in only (kda_slot / pointer roles are intentionally preserved across reset)
        tpf_report();         // Build 7c B7-3 opt-in only (running totals, printed when they changed)
        for(auto& b:bpf)if(b.staged_state.load()==3 && broken.empty())broken="staged expert copies failed (found at reset)";
        bool cuda_ok=true;
        auto note=[&](cudaError_t result){cuda_ok=(result==cudaSuccess)&&cuda_ok;};
        for(cudaStream_t st:{s,xs,ss,cs,ps})if(st)note(STRATA_TRANSFER_OBSERVE(*this,cudaStreamSynchronize(st),
            strata_w_.stream_sync(st==s?telemetry::lane::s:st==xs?telemetry::lane::xs:st==ss?telemetry::lane::ss:st==cs?telemetry::lane::cs:telemetry::lane::ps,STRATA_TRANSFER_OK)));
        if(es)note(cudaStreamSynchronize(es));          // W245 C2 (W244 S6): the early router's stream, not a telemetry lane
        if(h_router)router_sequence=h_router->sequence;
        if(h_early)early_sequence=h_early->sequence;     // W245 C2: as h_router (W8-COPYADV, ON only)
        if(h_mtp_router)mtp_router_seq=h_mtp_router->sequence;   // W226 C1-a (ON only), as h_router
        if(h_mtp_pick)mtp_pick_seq=h_mtp_pick->sequence;         // W234 C1-b (ON only), as h_mtp_router
        for(auto& b:bpf){
            for(const auto& t:b.temp)lru_release(t.sl,t.gen);
            for(const auto& st:b.staged)lru_release(st.sl,st.gen);
            b.temp.clear();b.staged.clear();b.pending=false;b.staged_state.store(0);b.layer=-1;
        }
        pf_clear();
        // Raw storage is not cleared/reallocated: no pool reads a row until this
        // sequence has written it. Positions also bound visible pooled/latent rows.
        pos=0;mpos=0;n_pend=0;
        vision_sequence=false;prompt_images=nullptr;prompt_offset=0;layer_major_active=false;layer_group_active=false;
        if(invalidate){
            // A broken byte allocator is never repaired or traversed speculatively by reset.
            if(!bytes_on || broken.empty()){
                for(auto& layer:slot_of)for(auto& slot:layer)if(slot>=0){const SlotRef ref=slot_ref(slot);lru_release(ref.sl,ref.gen);
                    if(warm_fix&&bytes_on)slot=-1;}       // W157 insurance 2: a stale row (not its index's owner) goes too
            }else for(auto& layer:slot_of)std::fill(layer.begin(),layer.end(),-1);
            if(bytes_on && broken.empty())ea.reset_heat();   // W226 (aged_lfu only; a no-op otherwise)
            if (tpf_on()) tpf_table.clear_entries();         // Build 7c B7-3: clear learned hints on invalidating reset
            where.clear();lru.clear();std::fill(slot_key.begin(),slot_key.end(),-1);
            // D1: rebuild disk reservations lazily after explicit invalidating reset.
            disk_cache_invalid=true;
        }
        // A failed stream drain cannot order any subsequent reset writes.
        if(cuda_ok){
            for(Layer& l:L)if(l.kda){
                note(cudaMemsetAsync(l.kda_state,0,(size_t)kKdaHeads*kKdaDim*kKdaDim*sizeof(float),s));
                for(auto& h:l.hist)note(cudaMemsetAsync(h,0,(size_t)3*kKdaInner*sizeof(float),s));
            }
            if(hprev)note(cudaMemsetAsync(hprev,0,kEmbd*sizeof(float),s));
            note(STRATA_TRANSFER_OBSERVE(*this,cudaStreamSynchronize(s),strata_w_.stream_sync(telemetry::lane::s,STRATA_TRANSFER_OK)));
        }
        drafted=accepted=skipped=0;drafted2=accepted2=0;
        if(!cuda_ok && !cleanup_error)cleanup_error="CUDA failure resetting engine sequence";
        needs_reset=!cuda_ok;failure_invalidate=false;
    }

    struct FailureReset {

        Impl& p;

        bool outer, ok = false;

        explicit FailureReset(Impl& owner) : p(owner), outer(!owner.failure_scope_active) {

            if (outer) { p.failure_scope_active = true; p.failure_scope_failed = false; }

        }

        ~FailureReset() noexcept {

            if (!ok) p.failure_scope_failed = true;

            if (!outer) return;

            if (p.failure_scope_failed) { p.needs_reset=true; p.failure_invalidate=true; }

            p.failure_scope_active = p.failure_scope_failed = false;

        }

        bool commit(std::string& err) {

            if (p.unusable(err)) return false;

            if (p.failure_scope_failed) {

                if (err.empty()) err = "glm engine: an inner operation failed";

                return false;

            }

            ok = true;

            return true;

        }

    };

};

std::shared_ptr<const RankSnapshot> resolve_expert_rank(const Model& model,const std::string& profile,std::string& err) {
    std::vector<int> moe;
    for(int il=0;il<int(model.hparams.main_block_count);++il)if(model.layers[(size_t)il].moe)moe.push_back(il);
    try {
        if(moe.size()!=42)throw std::runtime_error("rank requires 42 trunk MoE layers");
        return resolve_rank(moe,int(model.hparams.main_block_count),profile,(model.pack_directory/"glm_model.json").string());
    } catch(const std::exception& e) {err=e.what();return {};}
}
std::shared_ptr<const RankSnapshot> Engine::rank_snapshot() const {return p_?p_->rank_snapshot:nullptr;}
EngineStartupTimes Engine::startup_times() const noexcept { return p_ ? p_->startup : EngineStartupTimes{}; }
std::vector<int> Engine::rank_hosted() const {return p_?p_->rank_n:std::vector<int>{};}
bool Engine::rank_combine() const {return p_ && p_->opt.rank_combine;}

std::vector<std::pair<int, int>> rank_experts(const Model& model, const std::string& profile, std::string& err) {
    std::vector<int> moe;
    for (int il = 0; il < (int) model.hparams.main_block_count; ++il) if (model.layers[(size_t) il].moe) moe.push_back(il);
    std::vector<std::pair<double, std::pair<int, int>>> rank;   // (share of the layer's routings, (layer, expert))
    if (!profile.empty()) {
        std::ifstream f(profile, std::ios::binary);
        uint32_t hdr[2] = {};
        f.read((char*) hdr, sizeof(hdr));
        if (!f || hdr[0] != 0x3448454Du || hdr[1] != moe.size()) { err = "profile: not a MEH4 file over the MoE layers"; return {}; }
        for (int il : moe) {
            uint32_t n = 0;
            f.read((char*) &n, 4);
            std::vector<uint32_t> c(n);
            f.read((char*) c.data(), 4 * (std::streamsize) n);
            if (!f || n != (uint32_t) kExperts) { err = "profile: bad layer record"; return {}; }
            double tot = 0;
            for (uint32_t x : c) tot += x;
            for (int e = 0; e < kExperts; ++e) rank.push_back({tot > 0 ? c[(size_t) e] / tot : 0.0, {il, e}});
        }
    } else {
        for (int il : moe) for (int e = 0; e < kExperts; ++e) rank.push_back({0.0, {il, e}});
    }
    std::stable_sort(rank.begin(), rank.end(), [](auto& a, auto& b) { return a.first > b.first; });
    std::vector<std::pair<int, int>> out;
    out.reserve(rank.size());
    for (auto& r : rank) out.push_back(r.second);
    return out;
}

int v100_fit_experts(const Model& model, const std::vector<std::pair<int, int>>& rank, int exclude_device) {
    const size_t free = V100Tier::free_bytes(-1, exclude_device), margin = V100Tier::margin_bytes();
    const size_t avail = free > margin ? free - margin : 0;
    size_t total = 0;
    int n = 0;
    for (const auto& [il, e] : rank) {
        const size_t b = (V100Tier::format(model, il).bytes + 255) & ~(size_t) 255;   // the tier's slot alignment
        if (total + b > avail) break;
        total += b;
        ++n;
    }
    return n;
}

Engine::Engine() : p_(new Impl) {}
Engine::~Engine() {
    if (!p_) return;
    // a fast prefill call without a drain proof: its DLL workers or streams may still use anything the engine gave it
    // (device memory, the arena's blobs, pinned cells, the CopyPool, weights, the call frame, the pi context).  Nothing
    // is synchronized, joined or freed: the whole engine state is released (no allocation) and the arena keeps its
    // memory, until the process ends.  Default / proven calls: the teardown below, as before.
    if (p_->fast_no_proof()) {
        p_->fast_abandon_teardown();
        (void) p_.release();
        return;
    }
    clear_prompt_end();
    p_->prompt_end.reset(); // drain pending snapshot DMA while its stream is still alive
    if (p_->stager.joinable()) {
        {
            std::lock_guard<std::mutex> g(p_->stage_m);
            p_->stage_stop = true;
        }
        p_->stage_cv.notify_all();
        p_->stager.join();
    }
    p_->fast_close();                                     // GLMNEXT-26 gamma0 (opt-in only): pi_close, the DLL thread, staging
    p_->poll_report();                                    // D1 / D2: the last passes' fallbacks
    p_->ids_doorbell_report();
    p_->mtp_cache_report();                               // W8-VRAM opt-in only: the last decode's NextN totals
    p_->el_report();                                      // W14 opt-in only
    p_->ring_lend_report();
    p_->aged_lfu_report();                                // W229 H2: the last decode's aged_lfu totals (aged_lfu only)
    p_->bridge_report();                                  // W247 C3 opt-in only
    p_->kda_keyed_report(true);                           // opt-in only (emitted before decode_graphs.clear())
    p_->tpf_report();                                     // Build 7c B7-3 opt-in only
    // Graph nodes retain pointers to device / pinned buffers and events. Drain their users, destroy execs first.
    for (cudaStream_t st : {p_->s, p_->xs, p_->ss, p_->cs, p_->ps}) if (st) cudaStreamSynchronize(st);
    p_->dense_mmq.reset();
    p_->v100w.reset();
    p_->decode_graphs.clear();
    p_->clear_mtp_graphs();                               // W234 C1-b: the NextN execs before the buffers they hold
    p_->v100.reset();
    for (void* d : p_->allocs) cudaFree(d);
    if (p_->h_x && !p_->h_router) cudaFreeHost(p_->h_x);
    if (p_->h_router) cudaFreeHost(p_->h_router);
    if (p_->h_return) cudaFreeHost(p_->h_return);
    if (p_->h_rank_receipt) cudaFreeHost(p_->h_rank_receipt);
    if (p_->h_rank_expected) cudaFreeHost(p_->h_rank_expected);
    if (p_->h_graph_pos) cudaFreeHost(p_->h_graph_pos);
    if (p_->router_done) cudaEventDestroy(p_->router_done);
    if (p_->h_parts) cudaFreeHost(p_->h_parts);
    if (p_->h_pred) cudaFreeHost(p_->h_pred);
    if (p_->hio) cudaFreeHost(p_->hio);
    if (p_->h_hf_bad) cudaFreeHost(p_->h_hf_bad);
    if (p_->h_pick) cudaFreeHost(p_->h_pick);
    if (p_->h_ms_scale) { p_->miss_skip_report(); cudaFreeHost(p_->h_ms_scale); }   // W14-MISSSKIP
    if (p_->mtp_host) cudaFreeHost(p_->mtp_host);           // W8-VRAM (opt-in only)
    if (p_->h_mtp_ids) cudaFreeHost(p_->h_mtp_ids);
    if (p_->h_mtp_blob) cudaFreeHost(p_->h_mtp_blob);
    if (p_->h_mtp_router) cudaFreeHost((void*) p_->h_mtp_router);   // W226 C1-a (ON only)
    for (cudaEvent_t ev : {p_->mtp_r_done, p_->mtp_ffn_sub}) if (ev) cudaEventDestroy(ev);
    for (cudaEvent_t ev : p_->mtp_copy_ev) if (ev) cudaEventDestroy(ev);
    if (p_->h_rowpick) cudaFreeHost(p_->h_rowpick);
    if (p_->h_memb) cudaFreeHost(p_->h_memb);
    if (p_->h_mtp_pos) cudaFreeHost(p_->h_mtp_pos);
    if (p_->h_mtp_pick) cudaFreeHost((void*) p_->h_mtp_pick);     // W234 C1-b (ON only)
    if (p_->h_embd_pin) cudaFreeHost(p_->h_embd_pin);
    if (p_->mtp_pick_done) cudaEventDestroy(p_->mtp_pick_done);
    if (p_->x_ev) cudaEventDestroy(p_->x_ev);
    if (p_->x_ev_a) cudaEventDestroy(p_->x_ev_a);
    for (auto& b : p_->bpf) for (cudaEvent_t e : {b.ev, b.go, b.ev_s}) if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : {p_->demand_go, p_->demand_ev_x, p_->demand_ev_s}) if (e) cudaEventDestroy(e);   // W239 Part 1 (ON only)
    if (p_->ss) cudaStreamDestroy(p_->ss);
    for (int k = 0; k < Impl::kStage; ++k) {
        if (p_->stage_buf[k]) cudaFreeHost(p_->stage_buf[k]);
        if (p_->stage_ev[k]) cudaEventDestroy(p_->stage_ev[k]);
    }
    if (p_->route_dump) std::fclose(p_->route_dump);
    if (p_->dr_file) std::fclose(p_->dr_file);           // W10-ROUTES
    if (p_->state_hash) std::fclose(p_->state_hash);
    if (p_->state_logits) std::fclose(p_->state_logits);
    if (p_->h_ids) cudaFreeHost(p_->h_ids);
    if (p_->h_ids_seq) cudaFreeHost(p_->h_ids_seq);
    if (p_->ids_ev) cudaEventDestroy(p_->ids_ev);
    if (p_->xs) cudaStreamDestroy(p_->xs);
    for (auto& set : p_->pf_cev)
        for (auto& ev : set) if (ev) cudaEventDestroy(ev);
    if (p_->pr_go) cudaEventDestroy(p_->pr_go);
    if (p_->pr_done) cudaEventDestroy(p_->pr_done);
    if (p_->ps) cudaStreamDestroy(p_->ps);
    if (p_->pf_go) cudaEventDestroy(p_->pf_go);
    if (p_->cs) cudaStreamDestroy(p_->cs);
    if (p_->h_early) cudaFreeHost((void*) p_->h_early);  // W8-COPYADV (the graphs that wrote it are gone above)
    for (cudaEvent_t e : {p_->ea_fork, p_->ea_read, p_->ea_join, p_->ea_sub, p_->ea_go}) if (e) cudaEventDestroy(e);
    if (p_->es) cudaStreamDestroy(p_->es);
    if (p_->tpf_go) cudaEventDestroy(p_->tpf_go);         // Build 7c B7-3 (ON only)
    for (cudaEvent_t e : p_->tpf_ev) if (e) cudaEventDestroy(e);
    if(p_->overlap_go)cudaEventDestroy(p_->overlap_go);
    if(p_->overlap_done)cudaEventDestroy(p_->overlap_done);
    if (p_->s) cudaStreamDestroy(p_->s);
}

int64_t Engine::position() const { return p_->pos; }

static bool set_knob_body(Engine::Impl& P, const std::string& name, int v);
bool Engine::set_knob(const std::string& name, int v) {
    if (fast_entry_refused(p_.get())) return false;        // no drain proof: before any side effect
    clear_prompt_end();
    p_->clear_mtp_graphs();                               // W8-GPUSAMP: draft graphs are recaptured
    try {
        return set_knob_body(*p_, name, v);
    } catch (const std::exception& e) {                   // the byte cache's metadata may be half-updated (V-3)
        if (p_->bytes_on && p_->broken.empty()) p_->broken = std::string("set_knob ") + name + ": " + e.what();
        return false;
    }
}
static bool set_knob_body(Engine::Impl& P, const std::string& name, int v) {
    if (name == "prefill_expert_mmq_contract") {
        if (P.opt.prefill_auto>0 || P.pos!=0 || P.needs_reset || v<0 || v>1) return false;
        P.opt.prefill_expert_mmq_contract = v;
        P.apply_prefill_expert_mmq(P.prefill_expert_mmq_requested, true, v, false);
        return true;
    }
    if (!P.copier) return false;                          // no staging in this engine
    P.stager_drain();                                     // the stager reads them per job
    if (name == "cache_slots") {
        if (P.elastic) return false;                      // W14: lent segments are not part of the usable prefix
        P.set_usable(v);
        return true;
    }
    if (name == "dsa_partial_v2_heads") {                 // GLM53FLASH-84: heads per partial block (1, 2 or 4)
        if (!dsa_attention_v2_heads_ok(v)) return false;
        if (P.dsa_partial_v2 && P.dsa_partial_v2_heads != v)   // the prefix graphs hold the other kernel: recapture
            P.clear_decode_graphs();                  // W247 C3: every segment incl. the bridge
        P.dsa_partial_v2_heads = v;
        return true;
    }
    if (name == "dsa_partial_v2_min_t") {                 // GLM53FLASH-84: v2 for passes of T >= v
        if (v < 1 || v > 2048) return false;
        if (P.dsa_partial_v2 && P.dsa_partial_v2_min_t != v)   // the prefix graphs may hold the other kernel: recapture
            P.clear_decode_graphs();                  // W247 C3: every segment incl. the bridge
        P.dsa_partial_v2_min_t = v;
        return true;
    }
    if (name == "hit_first") {                            // GLM53FLASH-125: 0 / 1 (H, M) / 2 (H, A, B)
        if (v < 0 || v > 2) return false;
        if (v != 0 && !P.hf_scr[0]) return false;         // open found no room in grp_scratch
        if (P.hit_first != v) P.clear_decode_graphs();    // the experts graphs hold the other call structure
        P.hit_first = v;
        return true;
    }
    if (name == "pf_max_t") {                             // decode prefetch in passes of at most this many tokens
        P.pf_max_t = std::clamp(v, 1, Engine::Impl::kDecT);
        return true;
    }
    if (name == "doorbell_us") {                          // the router doorbell's bounded poll
        P.doorbell_us = std::clamp(v, 0, 100000);
        P.doorbell_report = true;                         // W219-B2a: given explicitly, report the fallbacks
        return true;
    }
    if (name == "pf_after_launch") {                      // W219-B1: host issue order only, no recapture
        P.pf_after_launch = v != 0;
        return true;
    }
    if (name == "cache_policy") {                         // W226 (S1): 0 lru / 1 aged_lfu, never through rebuild_cache
        if (!P.bytes_on || v < 0 || v > 1) return false;
        P.cache_policy = v;
        P.apply_aged_lfu_config();                        // the heap from the live entries; VRAM and elastic unchanged
        return true;
    }
    if (name == "dsa_select_split") {                     // W219-A1: needs the open-time scratch to turn on
        const bool on = v != 0;
        if (on && !P.sel_split_scratch) return false;
        if (P.dsa_select_split_on != on) P.clear_decode_graphs();   // the prefix graphs hold the other select
        P.dsa_select_split_on = on;
        return true;
    }
    if (name == "dsa_scores_reg") {                       // W229 A2: no resource needed (no extra memory)
        if (v < 0 || v > 1) return false;
        const bool on = v != 0;
        if (P.dsa_scores_reg_on != on) P.clear_decode_graphs();     // the prefix graphs hold the other scores kernel
        P.dsa_scores_reg_on = on;
        return true;
    }
    if (name == "ids_poll") {                             // D1 (diagnostic): the prompt's ids wait, 0 = blocking
        P.ids_poll = std::clamp(v, 0, 3);
        return true;
    }
    if (name == "ids_doorbell_ms") {                      // switch "ids_doorbell": the bounded poll (0: fall back at once)
        P.ids_doorbell_ms = std::clamp(v, 0, 600000);
        return true;
    }
    if (name == "ids_spin_us") {                          // switch "ids_doorbell": pause-spin before yielding between reads
        P.ids_spin_us = std::clamp(v, 0, 600000000);
        return true;
    }
    if (name == "ids_doorbell_verify") {                  // validation: compare with the ids after a stream sync
        P.ids_doorbell_verify = v != 0;
        return true;
    }
    if (name == "ids_doorbell_injected") {                // validation: tag injected waits, not a natural timeout
        P.ids_doorbell_injected = v != 0;
        return true;
    }
    if (name == "ids_doorbell_classify") {                // W8-SMALL (opt-in): no latch on a timeout while s is busy
        P.ids_doorbell_classify = v != 0;
        return true;
    }
    if (name == "ids_requery_ms") {                       // W8-SMALL (opt-in): re-flush the poll every n ms (0: off)
        P.ids_requery_ms = std::clamp(v, 0, 600000);
        return true;
    }
    if (name == "poll_us") {                              // D1 / D2 (diagnostic): the query interval
        P.poll_us = std::clamp(v, 1, 100000);
        return true;
    }
    if (name == "stage_poll") {                           // D2 (diagnostic): the stager's buffer wait, 0 = blocking
        P.stage_poll = v != 0;                            // (the stager is idle: drained above)
        return true;
    }
    if (name == "cache_layout") {
        if(v!=0 && P.opt.layer_major_prefill)return false;                         // 0 slots, 1 byte ranges: rebuilt and re-warmed on every call
        if (!P.opt.arena || !P.opt.lru_cache || !P.pool) return false;
        std::string err;
        bool ok = false;
        try {
            ok = P.rebuild_cache(v != 0, err);
        } catch (const std::exception& e) {
            err = e.what();
        }
        if (!ok) {                                        // the old layout is gone and the new one incomplete (V-4)
            std::fprintf(stderr, "glm engine: cache_layout: %s\n", err.c_str());
            if (P.broken.empty()) P.broken = "cache layout rebuild failed: " + err;
            return false;
        }
        return true;
    }
    if (name == "defaults") {
        P.set_usable(P.n_slots);
        if (P.dsa_partial_v2 && (P.dsa_partial_v2_heads != P.dsa_partial_v2_heads_default ||
                                 P.dsa_partial_v2_min_t != P.dsa_partial_v2_min_t_default))   // GLM53FLASH-84
            P.clear_decode_graphs();                  // W247 C3: every segment incl. the bridge
        P.dsa_partial_v2_heads = P.dsa_partial_v2_heads_default;
        P.dsa_partial_v2_min_t = P.dsa_partial_v2_min_t_default;
        if (P.hit_first != P.hit_first_default) P.clear_decode_graphs();   // GLM53FLASH-125
        P.hit_first = P.hit_first_default;
        if (!(P.fast_stage_owner && P.fast_stage_owner->knob_locked())) {   // lent / quarantined cells: ring kept
            P.stage_bufs = P.knob_default_bufs;
            if(P.stage_priority<2)P.stage_priority=0;
        }
        P.opt.mtp_min_p = P.knob_default_min_p;
        P.opt.mtp_min_p2 = P.knob_default_min_p2;
        P.depth2_on = P.opt.mtp_depth2 && P.Tm >= 3 && P.has_mtp;
        P.doorbell_us = P.doorbell_us_default;            // W219-B2a: 200 unless STRATA_GLM_DOORBELL_US at open
        P.pf_after_launch = P.pf_after_launch_default;    // W219-B1
        if (P.dsa_select_split_on != P.dsa_select_split_default) {   // W229 H1 (W224 Should #2): the open-time select
            P.clear_decode_graphs();
            P.dsa_select_split_on = P.dsa_select_split_default;
        }
        if (P.dsa_scores_reg_on != P.dsa_scores_reg_default) {       // W229 A2: the open-time scores kernel
            P.clear_decode_graphs();
            P.dsa_scores_reg_on = P.dsa_scores_reg_default;
        }
        if (P.cache_policy != P.cache_policy_default) {   // W226: the open-time policy
            P.cache_policy = P.cache_policy_default;
            P.apply_aged_lfu_config();
        }
        P.pf_max_t = 3;
        P.ids_poll = 0;                                   // D1: off (the env value applies only until here)
        P.poll_us = 20;
        P.stage_poll = false;                             // D2: off
        P.ids_doorbell_ms = kPollLimitMs;                 // switch "ids_doorbell": its knobs (the switch itself stays)
        P.ids_spin_us = 0;
        P.ids_doorbell_verify = false;
        P.ids_doorbell_injected = false;
    } else if (name == "stage_bufs") {
        if(P.stage_priority>=2)return false;
        if(P.fast_stage_owner && P.fast_stage_owner->knob_locked())return false;   // cells past the ring may be lent
        P.stage_bufs=std::clamp(v,2,P.stage_alloc);P.stage_priority=1;
    } else if (name == "mtp_min_p") {                     // percent
        P.opt.mtp_min_p = (float) std::clamp(v, 0, 100) / 100.0f;
    } else if (name == "mtp_min_p2") {                    // percent
        P.opt.mtp_min_p2 = (float) std::clamp(v, 0, 100) / 100.0f;
    } else {
        return false;
    }
    if (!P.fast_stage_owner || P.fast_stage_owner->engine_owned()) P.stage_next = 0;   // a lent / kept ring: untouched
    return true;
}

bool Engine::set_switch(const std::string& name, bool on) {
    if (fast_entry_refused(p_.get())) return false;        // no drain proof: before any side effect
    clear_prompt_end();
    p_->clear_mtp_graphs();                               // W8-GPUSAMP: draft graphs are recaptured
    Impl& P = *p_;
    if (name == "mtp_full_rows") {
        if(on && (P.opt.mtp_prompt_cache_only || P.opt.mtp_last_row_ffn))return false;
        P.mtp_full_rows=on;
    }
    else if (name == "mtp_all_ffn") {
        if(on && P.opt.mtp_last_row_ffn)return false;
        P.mtp_all_ffn=on;
    }
    else if (name == "mtp_depth1") P.depth2_on = !on && P.opt.mtp_depth2 && P.Tm >= 3;
    else if (name == "draft_cpu") P.draft_cpu = on;
    else if (name == "packet_memcpy") {
        if (P.packet_memcpy != on) {                      // captured graphs hold the other kind of node: recapture
            P.clear_decode_graphs();                  // W247 C3: every segment incl. the bridge
        }
        P.packet_memcpy = on;
    }
    else if (name == "kda_regstate" || name == "kda_legacy") {
        if (name == "kda_legacy") on = !on; // legacy recurrence; graphs recaptured below
        if (on && P.opt.kda_value_split) return false;
        if (P.kda_regstate != on)
            P.clear_decode_graphs();                  // W247 C3: every segment incl. the bridge
        P.kda_regstate = on;
    }
    else if (name == "rms_batchload" || name == "dsa_lean") {
        bool& flag = name == "rms_batchload" ? P.rms_batchload : P.dsa_lean;
        if (flag != on)                                   // the prefix graphs hold the other kernel's nodes: recapture
            P.clear_decode_graphs();                  // W247 C3: every segment incl. the bridge
        flag = on;
    }
    else if (name == "dsa_partial_v2") {                  // GLM53FLASH-84
        if (P.dsa_partial_v2 != on)                       // the prefix graphs hold the other kernel's nodes: recapture
            P.clear_decode_graphs();                  // W247 C3: every segment incl. the bridge
        P.dsa_partial_v2 = on;
    }
    else if (name == "dsa_partial_v2_quant") {            // rollback switch for quantized v2q only (FP16 v2 stays ON)
        if (P.dsa_partial_v2_quant != on)
            P.clear_decode_graphs();
        P.dsa_partial_v2_quant = on;
    }
    else if (name == "dsa_scores_compact") {
        if (P.opt.dsa_scores_compact != on)                // the prefix graphs hold the other kernel's nodes: recapture
            P.clear_decode_graphs();                  // W247 C3: every segment incl. the bridge
        P.opt.dsa_scores_compact = on;
    }
    else if (name == "mla_head_exact_batch" || name == "bf16_gemv_exact_batch") {
        if(P.pos!=0 || P.needs_reset || P.opt.layer_major_overlap || (on && name=="mla_head_exact_batch" && P.opt.mla_head_batch))return false;
        try {
            if(name=="mla_head_exact_batch") {if(on)P.head_exact_supported=q8_0_head_gemv_exact_batch_supported();P.opt.mla_head_exact_batch=on;}
            else {if(on)P.bf16_exact_supported=bf16_gemv_exact_batch_supported();P.opt.bf16_gemv_exact_batch=on;}
        } catch(const std::exception&) {return false;}
    }
    else if (name == "prefill_dense_mmq") {
        P.apply_prefill_dense_mmq(on, true, P.prefill_dense_mmq_validate_requested, false);
    }
    else if (name == "prefill_expert_mmq") {
        if (P.opt.prefill_auto>0 || P.pos!=0 || P.needs_reset) return false;
        P.apply_prefill_expert_mmq(on, true, P.opt.prefill_expert_mmq_contract, false);
    }
    else if (name == "ids_copy") P.ids_copy = on;
    else if (name == "ids_doorbell") {                    // prompt chunks only (no graph holds the ids kernel)
        if (on && !P.ids_doorbell_prepare()) return false;
        P.ids_doorbell = on;
        if (on) P.ids_db_auto_disabled = false;           // only explicit re-enable clears the persistent latch
    }
    else if (name == "router_plain") {                    // the D2H copies + stream sync instead of the doorbell (A/B)
        if(!on && P.opt.layer_major_overlap)return false;
        on = !on;                                         // the doorbell's state; the prefix graphs hold the other
        if (P.doorbell != on)                             // readback: recapture
            P.clear_decode_graphs();                  // W247 C3: every segment incl. the bridge
        P.doorbell = on;
    }
    else if (name == "v100_x_f32") {                      // the V100's input as fp32 again (A/B); graphs recaptured
        const bool xq = !on && P.v100 != nullptr;
        if (P.v100_xq != xq)
            P.clear_decode_graphs();                  // W247 C3: every segment incl. the bridge
        P.v100_xq = xq;
    }
    else if (name == "v100_rows_old") {                   // the V100's experts with iq_kernels.cu's kernels (A/B)
        if (!P.v100) return false;
        P.v100->set_old_rows(on);
    }
    else return false;
    return true;
}

telemetry::View Engine::transfer_diagnostics_view() const noexcept {
    return p_->diag ? p_->diag->view() : telemetry::View{};
}

int Engine::staging_buffers() const noexcept {return p_->stage_bufs;}
int Engine::prefill_group() const noexcept {return p_->layer_group;}
PrefillAutoDecision Engine::prefill_auto_decision(size_t new_tokens, bool image) const noexcept {
    const Impl& P=*p_;
    if(P.opt.prefill_auto<=0)return {};
    return select_prefill_auto(P.opt.prefill_auto,new_tokens,image || P.vision_sequence,
        {P.layer_group,P.Tm,P.bpf_t,
         P.ring && P.opt.lru_cache && P.opt.cpu_threads==0 && P.batch_prefetch_fits(),P.auto_mmq_ready,Impl::kDecT});
}

int Engine::batch_prefetch_t() const noexcept {return p_->bpf_t;}
bool Engine::dsa_partial_v2() const noexcept {return p_->dsa_partial_v2;}
int Engine::dsa_partial_v2_heads() const noexcept {return p_->dsa_partial_v2_heads;}
int Engine::hit_first() const noexcept {return p_->hit_first;}
int Engine::cache_policy() const noexcept { return p_->bytes_on && p_->ea.aged_lfu_enabled() ? 1 : 0; }   // W226
double Engine::cache_decay() const noexcept { return p_->cache_decay; }
bool Engine::cache_two_speed() const noexcept { return p_ && p_->bytes_on && p_->ea.aged_lfu_two_speed(); }   // Build 7b
double Engine::cache_decay_fast() const noexcept { return p_ ? p_->cache_decay_fast : 0.75; }
double Engine::cache_decay_slow() const noexcept { return p_ ? p_->cache_decay_slow : 0.98; }
double Engine::cache_alpha() const noexcept { return p_ ? p_->cache_alpha : 0.30; }
bool Engine::mtp_async_h2d() const noexcept { return p_->mtp_async_h2d && p_->mtp_cached; }
bool Engine::dsa_scores_reg() const noexcept { return p_->dsa_scores_reg_on && p_->opt.dsa_scores_compact; }   // W229
uint64_t Engine::mtp_cache_misses() const noexcept { return p_ ? p_->mtp_cache_misses : 0; }   // W229 (W215 Part B)
bool Engine::mtp_draft_graph() const noexcept { return p_ && p_->mtp_split_graph; }   // W234 C1-b
bool Engine::reset_heat_new_prompt() noexcept {   // W234 Part 3a (no drain proof: the cache is not touched)
    if (fast_entry_refused(p_.get())) return false;
    return p_ && p_->reset_heat_new_prompt();
}
bool Engine::aged_reset_new_prompt() const noexcept {
    return p_ && p_->aged_reset_new_prompt && p_->bytes_on && p_->ea.aged_lfu_enabled();
}
uint64_t Engine::aged_heat_resets() const noexcept { return p_ ? p_->aged_heat_resets : 0; }
bool Engine::elastic_fine() const noexcept { return p_ && p_->elastic && p_->el_fine; }   // Build 7a B7-1
int Engine::kv_cache_quant() const noexcept { return p_ ? p_->kvq_mode : 0; }                // KV quant
int64_t Engine::kv_latent_row_bytes() const noexcept { return p_ ? p_->lat_row : int64_t(kLatent) * 2; }
uint64_t Engine::kv_quant_saved_bytes() const noexcept { return p_ ? p_->kvq_saved : 0; }
bool Engine::token_pf() const noexcept { return p_ && p_->tpf_on() && p_->bytes_on; }       // Build 7c B7-3
int Engine::token_pf_layers() const noexcept { return p_ && p_->tpf_on() && p_->bytes_on ? p_->tpf_cfg.layers : 0; }
int Engine::token_pf_budget() const noexcept { return p_ && p_->tpf_on() && p_->bytes_on ? p_->tpf_cfg.budget : 0; }
int Engine::dsa_partial_v2_min_t() const noexcept {return p_->dsa_partial_v2_min_t;}
bool Engine::prefill_expert_mmq() const noexcept { return p_ && p_->prefill_expert_mmq_effective; }
int Engine::prefill_expert_mmq_contract() const noexcept {
    return p_ && p_->prefill_expert_mmq_effective ? p_->opt.prefill_expert_mmq_contract : 0;
}
bool Engine::prefill_expert_output_changes() const noexcept {
    if (!p_) return false;
    if (p_->prefill_expert_mmq_effective) return true;
    return p_->opt.prefill_auto > 0 && p_->auto_mmq_ready && p_->layer_group == 4 &&
           (p_->ring != nullptr || p_->ring_lend);
}

void Engine::stop_transfer_diagnostics() noexcept {
    if (p_->diag) p_->diag->explicit_stop();
}

bool Engine::open(const Model& model, const EngineOptions& opt, std::string& err) {
    if (fast_entry_refused(p_.get(), &err)) return false;  // no drain proof: before any side effect
    if (opt.prefill_auto < 0 || (opt.prefill_auto > 0 &&
        (opt.prefill_group != 0 || opt.prefill_expert_mmq || opt.prefill_expert_mmq_contract != 0 ||
         opt.layer_major_prefill || opt.layer_major_overlap))) {
        err="prefill_auto requires threshold>=0 and manual group/MMQ/layer-major options OFF";return false;
    }
    if (opt.prefill_expert_mmq_contract<0 || opt.prefill_expert_mmq_contract>1) {
        err="expert MMQ contract must be 0 or 1";return false;
    }
    if (p_->open_called) {
        err = "glm engine: open was already called on this Engine; create a new Engine";
        return false;
    }
    p_->open_called = true;
    token_pf::Config tpf_req;                             // Build 7c B7-3: validated below before any CUDA call
    bool kda_graph_keyed_req = false;                     // validated below before any CUDA call, settled once at open
    {   // KV cache quantization (opt-in, default fp16): the option, else STRATA_GLM_KV_CACHE_QUANT; refused before CUDA
        int mode = 0;
        if (!kvq::resolve(opt.kv_cache_quant, opt.kv_cache_quant_explicit,
                          sparsion::getenv_prefixed("STRATA_GLM_KV_CACHE_QUANT"), mode, err)) return false;
        p_->kvq_mode = mode;
        p_->lat_row = kvq::row_bytes(mode);
    }
    if (const char* w = sparsion::getenv_prefixed("STRATA_GLM_WARM_EVICT_FIX"); w && std::strcmp(w, "0") == 0) p_->warm_fix = false;   // W157
    {   // W239 build 5 Part 3 (opt-in, default OFF; serve options() checks the same values before any CUDA call)
        int mask = 0;
        if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_FAST_PREFILL_OPT"); v && *v) {
            const int b = mtp_async::parse_01(v);
            if (b < 0) { err = "STRATA_GLM_FAST_PREFILL_OPT must be 0 or 1"; return false; }
            mask = b ? 15 : 0;
        }
        if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_FAST_PREFILL_OPT_MASK"); v && *v) {   // the split (PMO note 4) wins
            const int m = parse_fast_opt_mask(v);
            if (m < 0) { err = "STRATA_GLM_FAST_PREFILL_OPT_MASK must be in 0..15"; return false; }
            mask = m;
        }
        int64_t cap_mb = 0;
        if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_FAST_PREFILL_POOL_MAX_MB"); v && *v) {
            cap_mb = parse_fast_pool_max_mb(v);
            if (cap_mb < 0) { err = "STRATA_GLM_FAST_PREFILL_POOL_MAX_MB must be in 0..16777216 (0: no limit)"; return false; }
        }
        // W245 build 6a C1: STRATA_GLM_FAST_FINITE_SWAR=0|1 is applied by the sink's maker (serve: ConvertOptions), which
        // also logs it (W244 S1); open() only refuses a bad value, as serve options() does
        if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_FAST_FINITE_SWAR"); v && *v && mtp_async::parse_01(v) < 0) {
            err = "STRATA_GLM_FAST_FINITE_SWAR must be 0 or 1";
            return false;
        }
        // W247 build 6b C3: STRATA_GLM_BRIDGE_GRAPH=0|1, refused here before any CUDA call (applied with the graphs)
        if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_BRIDGE_GRAPH"); v && *v && mtp_async::parse_01(v) < 0) {
            err = "STRATA_GLM_BRIDGE_GRAPH must be 0 or 1";
            return false;
        }
        // Opt-in KDA pointer-state-keyed decode graphs (default OFF; invalid values refused before any CUDA call)
        if (!kda_graph::parse_kda_graph_keyed_env(
                sparsion::getenv_prefixed("STRATA_GLM_KDA_GRAPH_KEYED"), kda_graph_keyed_req)) {
            err = "STRATA_GLM_KDA_GRAPH_KEYED must be 0 or 1";
            return false;
        }
        // Build 7a B7-1: STRATA_GLM_ELASTIC_FINE=0|1, refused here before any CUDA call (applied in el_setup)
        if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_ELASTIC_FINE"); v && *v && mtp_async::parse_01(v) < 0) {
            err = "STRATA_GLM_ELASTIC_FINE must be 0 or 1";
            return false;
        }
        // Build 7b: STRATA_GLM_CACHE_TWO_SPEED=0|1|<d_f>,<d_s>,<alpha>, refused here before any CUDA call
        {
            int eff_policy = opt.cache_policy == EngineOptions::CachePolicy::aged_lfu ? 1 : 0;
            if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_CACHE_POLICY"); v && *v) {
                if (std::strcmp(v, "lru") != 0 && std::strcmp(v, "aged_lfu") != 0) {
                    err = "STRATA_GLM_CACHE_POLICY must be lru or aged_lfu";
                    return false;
                }
                if (!opt.cache_policy_explicit) eff_policy = std::strcmp(v, "aged_lfu") == 0 ? 1 : 0;
            }
            TwoSpeedConfig ts;
            if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_CACHE_TWO_SPEED"); v && *v) {
                if (!parse_two_speed_env(v, ts, err)) return false;
            }
            if (opt.cache_two_speed_explicit) {
                ts.enabled = opt.cache_two_speed;
                ts.decay_fast = opt.cache_decay_fast;
                ts.decay_slow = opt.cache_decay_slow;
                ts.alpha = opt.cache_alpha;
                if (ts.enabled && !validate_two_speed_config(ts, err)) return false;
            }
            if (ts.enabled && eff_policy != 1) {
                err = "STRATA_GLM_CACHE_TWO_SPEED requires --cache-policy aged_lfu (or STRATA_GLM_CACHE_POLICY=aged_lfu)";
                return false;
            }
            if (ts.enabled && !(opt.arena && opt.byte_cache && opt.lru_cache)) {
                err = "STRATA_GLM_CACHE_TWO_SPEED requires --cache-policy aged_lfu with byte cache";
                return false;
            }
        }
        // Build 7c B7-3: STRATA_GLM_TOKEN_PF=0|1|<layers>,<budget>, refused here before any CUDA call
        {
            if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_TOKEN_PF"); v && *v) {
                if (!token_pf::parse_env(v, tpf_req, err)) return false;
                if (tpf_req.enabled && !(opt.arena && opt.byte_cache && opt.lru_cache)) {
                    err = "STRATA_GLM_TOKEN_PF requires byte cache with an arena and LRU cache";
                    return false;
                }
            }
        }
        p_->fast_opt_mask = mask;
        p_->fast_img_pool.max_bytes = uint64_t(cap_mb) << 20;
        if (mask)
            std::fprintf(stderr, "glm engine: Build5 fast_prefill_opt mask=%d (pool=%d skip_dup_finite=%d staged_import=%d "
                         "async_warm=%d) pool_max_mib=%lld%s\n", mask, (mask & kFastOptPool) ? 1 : 0,
                         (mask & kFastOptSkipFinite) ? 1 : 0, (mask & kFastOptStagedImport) ? 1 : 0,
                         (mask & kFastOptAsyncWarm) ? 1 : 0, (long long) cap_mb, cap_mb ? "" : " (no limit)");
    }
    if (!p_->transfer_recorder && opt.transfer_diagnostics) {
        p_->transfer_recorder.emplace(telemetry::Request{true, opt.transfer_decode_steps, opt.transfer_run_id});
        p_->diag = &*p_->transfer_recorder;
    }
    telemetry::PublicGuard strata_api_(p_->diag, telemetry::Api::Open);
    const auto open_start = std::chrono::steady_clock::now();   // GLMNEXT-87 Phase 0 (timing only)
    return strata_api_.result([&]() -> bool {
    if (opt.stage_buffers && (*opt.stage_buffers < 1 || *opt.stage_buffers > 8)) {
        err = "glm engine: stage_buffers must be in 1..8";
        return false;
    }
    if(opt.mla_head_batch && opt.mla_head_exact_batch) {
        err="glm engine: mla_head_batch and mla_head_exact_batch are mutually exclusive";return false;
    }
    {   // GLMNEXT-26 gamma0 (opt-in): a refused fast prefill configuration fails before any allocation (OFF: no effect)
        std::string why;
        const FastPrefillMode fm = fast_prefill_mode(opt.fast_prefill, why);
        if (fm == FastPrefillMode::Refuse) {
            if (opt.fast_prefill.optional) {              // GLMNEXT-83 WP2: a refused configuration is hard (config)
                FastOpenFailure f;
                f.stage = "mode";
                f.code = "mode";
                f.msg = why;
                f.class_name = fast_open_class(f);
                p_->fast_status = FastPrefillStatus{};
                p_->fast_status.requested = true;
                p_->fast_status.fail_class = f.class_name;
                p_->fast_status.stage = f.stage;
                p_->fast_status.code = f.code;
                std::fprintf(stderr, "%s\n", fast_open_failed_line(f).c_str());
            }
            err = why;
            return false;
        }
        // optional=1 (GLMNEXT-83 WP2): no refusal here - fast_open's engine_fits classifies these as soft (environment)
        if (fm == FastPrefillMode::On && !opt.fast_prefill.optional &&
            (!opt.arena || !opt.byte_cache || !opt.lru_cache || opt.transfer_diagnostics)) {
            err = "fast prefill needs the byte cache with an arena and the LRU cache, without transfer_diagnostics";
            return false;
        }
    }
    const char* reg_env=sparsion::getenv_prefixed("STRATA_GLM_KDA_REGSTATE");
    const bool reg_requested=reg_env ? std::atoi(reg_env)!=0 : opt.kda_regstate;
    const bool full_requested=opt.mtp_full_rows || sparsion::getenv_prefixed("STRATA_GLM_MTP_FULL_ROWS")!=nullptr;
    if(reg_requested && opt.kda_value_split){err="glm engine: kda_regstate and kda_value_split cannot both be enabled";return false;}
    if(full_requested && (opt.mtp_prompt_cache_only || opt.mtp_last_row_ffn)){
        err="glm engine: mtp_full_rows conflicts with the requested vision NextN option";return false;
    }
    if(opt.mtp_all_ffn && opt.mtp_last_row_ffn){err="glm engine: mtp_all_ffn conflicts with mtp_last_row_ffn";return false;}
    if(opt.layer_major_prefill && (opt.byte_cache || !opt.byte_cache_explicit)){
        err="glm engine: layer-major prefill requires explicit byte_cache=0";return false;
    }
    // B-1: VRAM residual ring, current-layer leases and next-layer preload.
    if(opt.prefill_group!=0 && (opt.prefill_group<0 || opt.prefill_group>8)){
        err="glm engine: prefill_group must be 0 (off) or 1..8";return false;
    }
    if(opt.prefill_group!=0 && opt.layer_major_overlap){
        err="glm engine: prefill_group does not combine with layer_major_overlap (the older host-residual overlap port)";return false;
    }

    if(opt.layer_major_overlap && (opt.graphs || opt.router_doorbell || !opt.graphs_explicit || !opt.router_doorbell_explicit)){
        err="glm engine: layer-major overlap requires explicit graphs=0 and router_doorbell=0";return false;
    }
    if(opt.layer_major_overlap && (!opt.layer_major_prefill || !opt.arena || !opt.lru_cache ||
       opt.mtp || opt.v100_experts!=0 || opt.cpu_threads!=0 || opt.prefetch!=0 ||
       opt.mtp_prompt_cache_only || opt.mla_head_batch || opt.mla_head_exact_batch || opt.bf16_gemv_exact_batch || opt.kda_value_split ||
       opt.dsa_scores_compact ||
       opt.max_batch<64 || opt.max_batch>2048 || sparsion::getenv_prefixed("STRATA_GLM_NO_BATCH_PREFETCH") ||
       sparsion::getenv_prefixed("STRATA_GLM_NO_STAGING"))) {
        err="layer-major overlap requires B1, arena/LRU, batch64..2048, MTP/V100/CPU/prefetch/other candidates OFF and staging";
        return false;
    }
    Impl& P = *p_;
    if (opt.context < kPool || opt.context % kPool || opt.max_batch < 1) {
        err = "glm engine: context must be a positive multiple of 4 and max_batch must be positive";
        return false;
    }
    P.raw_layout = dsa_raw_layout(opt.context, opt.dsa_raw_capacity, opt.max_batch,
                                  std::max(3, opt.max_batch));
    std::fprintf(stderr, "glm S5 raw: requested=%lld effective=%lld context=%lld max_append=%d ring=%d reason=%s\n",
                 (long long)opt.dsa_raw_capacity, (long long)P.raw_layout.capacity,
                 (long long)opt.context, std::max(3, opt.max_batch), int(P.raw_layout.ring), P.raw_layout.reason);
    if(const char* file=sparsion::getenv_prefixed("STRATA_GLM_MLA_CAPTURE_FILE")) {
        try {
#ifndef _WIN32
            throw std::runtime_error("MLA capture currently requires Windows");
#endif
            const char* untimed=sparsion::getenv_prefixed("STRATA_GLM_MLA_CAPTURE_UNTIMED");
            const char* role=sparsion::getenv_prefixed("STRATA_GLM_MLA_CAPTURE_ROLE");
            if(!untimed || std::strcmp(untimed,"1")!=0 || !*file || std::strlen(file)>240 ||
               std::any_of(file,file+std::strlen(file),[](unsigned char c){return c<32 || c>126;}))
                throw std::runtime_error("capture requires UNTIMED=1 and an absolute ASCII path of1..240bytes");
            if(role && std::strcmp(role,"key")!=0 && std::strcmp(role,"value")!=0)
                throw std::runtime_error("capture ROLE must be key or value");
            const std::filesystem::path path(file);
            if(!path.is_absolute() || !std::filesystem::is_directory(path.parent_path()) || std::filesystem::exists(path))
                throw std::runtime_error("capture parent must exist and destination must be a new absolute file");
            P.mla_capture_path=file;P.mla_capture_value=role && std::strcmp(role,"value")==0;
        } catch(const std::exception& failure) {err=std::string("MLA capture options: ")+failure.what();return false;}
    }
    P.kda_regstate=reg_requested;P.mtp_full_rows=full_requested;P.mtp_all_ffn=opt.mtp_all_ffn;
    if (opt.stage_buffers) {P.stage_bufs=*opt.stage_buffers;P.stage_priority=3;}
    else if (const char* v=sparsion::getenv_prefixed("STRATA_GLM_STAGE_BUFS")) {P.stage_bufs=std::clamp(std::atoi(v),2,Impl::kStage);P.stage_priority=2;}
    else {P.stage_bufs=3;P.stage_priority=0;}
    P.model = &model;
    P.opt = opt;
    if (opt.rank_combine) {
        if (opt.cpu_threads) { err="rank combine requires CPU experts=0";return false; }
        P.rank_snapshot=opt.rank_snapshot ? opt.rank_snapshot : resolve_expert_rank(model,opt.profile,err);
        if (!P.rank_snapshot || !err.empty()) return false;
        P.rank_n=P.rank_snapshot->prefix({});
    }
    const Hparams& hp = model.hparams;
    if (hp.embedding_length != kEmbd || hp.hyper_connection_count != kHc || hp.expert_count != kExperts ||
        hp.expert_used_count != kExpertsUsed || hp.kda_head_dim != kKdaDim || hp.attention_kv_lora_rank != kLatent) {
        err = "glm engine: the model's geometry is not GLM-5.3-Flash's";
        return false;
    }
    int dev = opt.device;
    if (dev < 0) {
        int n = 0;
        ECK(cudaGetDeviceCount(&n));
        int best_major = -1, best_minor = -1;
        size_t best_mem = 0;
        for (int i = 0; i < n; ++i) {
            cudaDeviceProp pr{};
            ECK(cudaGetDeviceProperties(&pr, i));
            if (pr.major < 7) continue;
            if (pr.major > best_major ||
                (pr.major == best_major && pr.minor > best_minor) ||
                (pr.major == best_major && pr.minor == best_minor && pr.totalGlobalMem > best_mem)) {
                best_major = pr.major;
                best_minor = pr.minor;
                best_mem = pr.totalGlobalMem;
                dev = i;
            }
        }
        if (dev < 0) dev = 0;
    }
    ECK(cudaSetDevice(dev));
    {
        cudaDeviceProp primary_props{};
        ECK(cudaGetDeviceProperties(&primary_props, dev));
        P.primary_dev = dev;
        P.cc_major = primary_props.major;
        P.cc_minor = primary_props.minor;
        try {
            P.native_dense_tc = K::native_dense_tensor_core_probe(dev);
            P.native_grouped_tc = K::native_grouped_tensor_core_probe(dev);
        } catch (const std::exception& e) {
            err = std::string("native INT8 TC admission: ") + e.what();
            return false;
        }
        if (P.native_dense_tc.env_name != nullptr && *P.native_dense_tc.env_name) {
            std::fprintf(stderr,
                         "INFO native_dense_tc=%d binaryVersion=%d ptxVersion=%d device=%d cc=%d.%d reason=%s env=%s\n",
                         int(P.native_dense_tc.available), P.native_dense_tc.binary_version,
                         P.native_dense_tc.ptx_version, dev, P.cc_major, P.cc_minor, P.native_dense_tc.reason,
                         P.native_dense_tc.env_name);
        } else {
            std::fprintf(stderr,
                         "INFO native_dense_tc=%d binaryVersion=%d ptxVersion=%d device=%d cc=%d.%d reason=%s\n",
                         int(P.native_dense_tc.available), P.native_dense_tc.binary_version,
                         P.native_dense_tc.ptx_version, dev, P.cc_major, P.cc_minor, P.native_dense_tc.reason);
        }
        if (P.native_grouped_tc.env_name != nullptr && *P.native_grouped_tc.env_name) {
            std::fprintf(stderr,
                         "INFO native_grouped_tc=%d binaryVersion=%d ptxVersion=%d device=%d cc=%d.%d reason=%s env=%s\n",
                         int(P.native_grouped_tc.available), P.native_grouped_tc.binary_version,
                         P.native_grouped_tc.ptx_version, dev, P.cc_major, P.cc_minor, P.native_grouped_tc.reason,
                         P.native_grouped_tc.env_name);
        } else {
            std::fprintf(stderr,
                         "INFO native_grouped_tc=%d binaryVersion=%d ptxVersion=%d device=%d cc=%d.%d reason=%s\n",
                         int(P.native_grouped_tc.available), P.native_grouped_tc.binary_version,
                         P.native_grouped_tc.ptx_version, dev, P.cc_major, P.cc_minor, P.native_grouped_tc.reason);
        }
        const char* val_env = sparsion::getenv_prefixed("STRATA_GLM_PREFILL_DENSE_MMQ_VALIDATE");
        const bool validate_req = val_env != nullptr && std::atoi(val_env) != 0;
        P.apply_prefill_dense_mmq(opt.prefill_dense_mmq, false, validate_req, true);
        P.apply_prefill_expert_mmq(opt.prefill_expert_mmq, false, opt.prefill_expert_mmq_contract, true);
    }
    try {
        if(opt.mla_head_exact_batch)P.head_exact_supported=q8_0_head_gemv_exact_batch_supported();
        if(opt.bf16_gemv_exact_batch)P.bf16_exact_supported=bf16_gemv_exact_batch_supported();
    } catch(const std::exception& e) {err=std::string("exact kernel admission: ")+e.what();return false;}
    if(opt.mla_head_exact_batch && !P.head_exact_supported)std::fprintf(stderr,"glm engine: MLA exact SM120 image unavailable; original projections retained\n");
    if(opt.bf16_gemv_exact_batch && !P.bf16_exact_supported)std::fprintf(stderr,"glm engine: BF16 exact SM120 image unavailable; original projections retained\n");
    if(opt.mla_head_batch) {
        cudaDeviceProp properties{};ECK(cudaGetDeviceProperties(&properties,dev));
        try {P.head_gemm_supported=properties.major>=12 && q8_0_head_gemm_supported();}
        catch(const std::exception& failure){err=std::string("MLA kernel admission: ")+failure.what();return false;}
        if(!P.head_gemm_supported)std::fprintf(stderr,"glm engine: MLA head GEMM unavailable in selected CUDA image; original projections retained\n");
    }
    if(!P.mla_capture_path.empty()) {
        try {
            if(!q8_0_head_gemm_supported()){err="MLA capture requires the SM120 head-GEMM image";return false;}
        } catch(const std::exception& failure){err=std::string("MLA capture admission: ")+failure.what();return false;}
    }
    ECK(cudaStreamCreateWithFlags(&P.s, cudaStreamNonBlocking));
    P.eps.rms = (float) hp.attention_layer_norm_rms_epsilon;
    P.eps.hc = (float) hp.hyper_connection_epsilon;
    P.eps_ln = (float) hp.attention_layer_norm_epsilon;

    for (const auto& path : model.shard_paths()) {
        P.shard_path.push_back(path);
        P.shard.emplace_back(path, std::ios::binary);
        if (!P.shard.back()) { err = "cannot open " + path.string(); return false; }
    }

    // non-routed tensors of the 45 trunk layers
    const int n_main = (int) hp.main_block_count;
    P.L.resize((size_t) n_main);
    for (const TensorRef& r : model.tensors()) {
        if (r.name.rfind("blk.", 0) != 0) continue;
        const size_t dot = r.name.find('.', 4);
        const int il = std::stoi(r.name.substr(4, dot - 4));
        if (il >= n_main) continue;                                          // the NextN block (MTP) comes later
        const std::string suffix = r.name.substr(dot + 1);
        if (suffix.find("_exps.") != std::string::npos) continue;           // routed experts: on demand
        if (!P.upload(r, P.L[(size_t) il].t[suffix], err)) return false;
    }
    for (int il = 0; il < n_main; ++il) {
        Layer& l = P.L[(size_t) il];
        l.kda = model.layers[(size_t) il].attention == LayerKind::Attention::KDA;
        l.moe = model.layers[(size_t) il].moe;
        l.clamp_exp = (float) hp.swiglu_clamp_exp[(size_t) il];
        l.clamp_shexp = (float) hp.swiglu_clamp_shexp[(size_t) il];
        if (l.kda) {
            l.kda_state = P.dalloc<float>((size_t) kKdaHeads * kKdaDim * kKdaDim, err);
            l.kda_buf[0] = l.kda_state;
            for (int k = 0; k < 3; ++k) {
                l.hist[k] = P.dalloc<float>((size_t) 3 * kKdaInner, err);
                l.hist_buf[0][k] = l.hist[k];
            }
        } else {
            l.cache.cap = opt.context;
            l.cache.raw_cap = P.raw_layout.capacity;
            l.cache.latent_quant = P.kvq_mode;
            l.cache.latent = P.dalloc<uint16_t>((size_t) opt.context * (size_t) (P.lat_row / 2), err);   // KV quant stride
            l.cache.key = P.dalloc<uint16_t>((size_t) l.cache.raw_cap * kIdxDim, err);
            l.cache.gate = P.dalloc<uint16_t>((size_t) l.cache.raw_cap * kIdxDim, err);
            l.cache.pooled = P.dalloc<uint16_t>((size_t) opt.context / kPool * kIdxDim, err);
        }
        if (!err.empty()) return false;
    }
    if (P.kvq_mode) {                                     // KV quant: import / export staging (4 MiB, before the fill)
        P.kvq_stage = P.dalloc<uint16_t>((size_t) P.kKvqStageRows * kLatent, err);
        if (!err.empty()) return false;
    }
    const TensorRef* out = model.tensor("output.weight");
    const TensorRef* outn = model.tensor("output_norm.weight");
    const TensorRef* emb = model.tensor("token_embd.weight");
    if (!out || !outn || !emb) { err = "glm engine: output / output_norm / token_embd missing"; return false; }
    if (!P.upload(*out, P.output, err) || !P.upload(*outn, P.output_norm, err)) return false;
    P.embd_host.resize(emb->bytes);
    P.embd_type = emb->type;
    if (!P.read(emb->shard, emb->offset, emb->bytes, P.embd_host.data(), err)) return false;
    if (P.embd_type != kTypeQ6_K && P.embd_type != kTypeQ4_K) { err = "glm engine: token_embd is expected as Q6_K or Q4_K"; return false; }
    if (P.embd_type != kTypeQ6_K || P.q8_bf16_tensors)            // GLM53FLASH-87: only for the non-production formats
        std::fprintf(stderr, "glm engine: token_embd type %d; %d trunk Q8_0 control matrices dequantized to BF16 at load\n",
                     P.embd_type, P.q8_bf16_tensors);

    // the expert pool: a slot holds the largest [gate | up | down] of any MoE layer
    for (int il = 0; il < n_main; ++il) {
        if (!P.L[(size_t) il].moe) continue;
        uint64_t b = 0;
        for (Role r : {Role::gate, Role::up, Role::down}) b += model.expert_role(il, r)->slice_bytes;
        P.slot_bytes = std::max(P.slot_bytes, b);
    }
    P.staging.resize(P.slot_bytes);
    if (opt.byte_cache && (!opt.arena || !opt.lru_cache)) {
        err = "glm engine: the byte cache needs an arena and the LRU cache";
        return false;
    }
    {   // GLMNEXT-26 W226 (opt-in, defaults unchanged): read before fill_cache / open_mtp, which use them
        int policy = opt.cache_policy == EngineOptions::CachePolicy::aged_lfu ? 1 : 0;
        if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_CACHE_POLICY"); v && *v) {
            if (std::strcmp(v, "lru") != 0 && std::strcmp(v, "aged_lfu") != 0) {
                err = "STRATA_GLM_CACHE_POLICY must be lru or aged_lfu"; return false;
            }
            if (!opt.cache_policy_explicit) policy = std::strcmp(v, "aged_lfu") == 0 ? 1 : 0;
        }
        double decay = opt.cache_decay;
        if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_CACHE_DECAY"); v && *v) {
            char* end = nullptr;
            decay = std::strtod(v, &end);
            if (!end || *end) { err = "STRATA_GLM_CACHE_DECAY must be a number in [0.50, 0.999]"; return false; }
        }
        if (!std::isfinite(decay) || decay < 0.50 || decay > 0.999) {
            err = "STRATA_GLM_CACHE_DECAY / cache_decay must be in [0.50, 0.999]"; return false;
        }
        bool async = opt.mtp_async_h2d;
        if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_MTP_ASYNC_H2D"); v && *v) {
            if (std::strcmp(v, "0") != 0 && std::strcmp(v, "1") != 0) { err = "STRATA_GLM_MTP_ASYNC_H2D must be 0 or 1"; return false; }
            if (!opt.mtp_async_h2d_explicit) async = v[0] == '1';
        }
        if (policy == 1 && !(opt.arena && opt.byte_cache && opt.lru_cache)) {
            std::fprintf(stderr, "glm engine: cache_policy=aged_lfu needs the byte cache: left lru\n");
            policy = 0;
        }
        P.cache_policy = P.cache_policy_default = policy;
        P.cache_decay = decay;
        {   // Build 7b (opt-in, default OFF): 2-speed heat (already validated before any CUDA call)
            TwoSpeedConfig ts;
            if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_CACHE_TWO_SPEED"); v && *v) {
                if (!parse_two_speed_env(v, ts, err)) return false;
            }
            if (opt.cache_two_speed_explicit) {
                ts.enabled = opt.cache_two_speed;
                ts.decay_fast = opt.cache_decay_fast;
                ts.decay_slow = opt.cache_decay_slow;
                ts.alpha = opt.cache_alpha;
                if (ts.enabled && !validate_two_speed_config(ts, err)) return false;
            }
            if (ts.enabled && policy != 1) {
                err = "STRATA_GLM_CACHE_TWO_SPEED requires --cache-policy aged_lfu (or STRATA_GLM_CACHE_POLICY=aged_lfu)";
                return false;
            }
            P.cache_two_speed = ts.enabled;
            P.cache_decay_fast = ts.decay_fast;
            P.cache_decay_slow = ts.decay_slow;
            P.cache_alpha = ts.alpha;
        }
        P.mtp_async_h2d = async;                          // open_mtp settles it (needs mtp_cached)
        // W234 C1-b (opt-in): the option wins when explicit; the env values are checked either way
        bool split = opt.mtp_draft_graph;
        if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_MTP_DRAFT_GRAPH"); v && *v) {
            const int b = mtp_async::parse_01(v);
            if (b < 0) { err = "STRATA_GLM_MTP_DRAFT_GRAPH must be 0 or 1"; return false; }
            if (!opt.mtp_draft_graph_explicit) split = b == 1;
        }
        auto diag_flag = [&](const char* name, bool& flag) {   // W233 S2 diagnostics (default 1)
            const char* v = sparsion::getenv_prefixed(name);
            if (!v || !*v) return true;
            const int b = mtp_async::parse_01(v);
            if (b < 0) { err = std::string(name) + " must be 0 or 1"; return false; }
            flag = b == 1;
            return true;
        };
        if (!diag_flag("STRATA_GLM_MTP_PICK_DOORBELL", P.mtp_pick_doorbell) ||
            !diag_flag("STRATA_GLM_MTP_SKIP_SYNC", P.mtp_skip_sync) ||
            !diag_flag("STRATA_GLM_MTP_EMBD_PIN", P.mtp_embd_pin))
            return false;
        if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_MTP_PICK_US"); v && *v) {
            const int us = mtp_async::parse_pick_us(v);
            if (us < 0) { err = "STRATA_GLM_MTP_PICK_US must be in 0..50000"; return false; }
            P.mtp_pick_us = us;
        }
        P.mtp_split_requested = split;                    // open_mtp settles mtp_split_graph (needs the conditions)
        // W234 Part 3a (opt-in): the option wins when explicit; the env value is checked either way
        bool heat_reset = opt.aged_reset_new_prompt;
        if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_AGED_RESET_NEW_PROMPT"); v && *v) {
            const int b = mtp_async::parse_01(v);
            if (b < 0) { err = "STRATA_GLM_AGED_RESET_NEW_PROMPT must be 0 or 1"; return false; }
            if (!opt.aged_reset_new_prompt_explicit) heat_reset = b == 1;
        }
        P.aged_reset_new_prompt = heat_reset;
        if (heat_reset && policy != 1)
            std::fprintf(stderr, "glm engine: aged_reset_new_prompt=1 needs cache_policy=aged_lfu: no effect while lru\n");
        if (policy == 1)
            std::fprintf(stderr, "glm engine: W226 cache_policy=aged_lfu decay=%.3f\n", decay);
        if (policy == 1 && P.cache_two_speed)
            std::fprintf(stderr, "glm engine: Build7b two_speed_heat=1 d_fast=%.4f d_slow=%.4f alpha=%.4f\n",
                         P.cache_decay_fast, P.cache_decay_slow, P.cache_alpha);
    }
    P.startup.dense_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - open_start).count();
    if (opt.arena && !P.fill_cache(err)) return false;
    if (opt.arena && opt.cpu_threads > 0) {
        P.cpu = std::make_unique<CpuExperts>(opt.cpu_threads);
        P.cpu_fmt.resize(P.L.size());
        for (size_t il = 0; il < P.L.size(); ++il)
            if (P.L[il].moe) P.cpu_fmt[il] = CpuExpertFormat::from_layer(model, (int) il);
        ECK(cudaHostAlloc((void**) &P.h_parts, (size_t) kExpertsUsed * kEmbd * sizeof(float), cudaHostAllocDefault));
        std::fprintf(stderr, "glm engine: CPU experts on %d threads (%s), %.0f%% of misses over PCIe\n", opt.cpu_threads,
                     P.cpu->uses_avx512() ? "AVX-512" : "ggml", opt.dma_share * 100.0f);
    }
    // the router packet always (switch "router_plain" flips the mode between passes); x for the CPU / V100 lands
    // in it either way (the plain path copies into it)
    {
        ECK(cudaHostAlloc((void**) &P.h_router, sizeof(RouterPacket), cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(P.h_router, 0, sizeof(RouterPacket));
        ECK(cudaHostGetDevicePointer((void**) &P.d_router, P.h_router, 0));
        P.d_router_sequence = P.dalloc<uint32_t>(1, err);
        ECK(cudaEventCreateWithFlags(&P.router_done, cudaEventDisableTiming));
        if (P.cpu || P.v100) P.h_x = P.h_router->x;
        P.doorbell = opt.router_doorbell;
    }
    ECK(cudaHostAlloc((void**) &P.hio, sizeof(Impl::HostIo), cudaHostAllocMapped));
    std::memset(P.hio, 0, sizeof(Impl::HostIo));
    ECK(cudaHostGetDevicePointer((void**) &P.hio_dev, P.hio, 0));
    P.packet_memcpy = sparsion::getenv_prefixed("STRATA_GLM_PACKET_MEMCPY") != nullptr;
    P.kda_regstate = reg_requested;
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_RMS_BATCHLOAD")) P.rms_batchload = std::atoi(v) != 0;
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_DSA_LEAN")) P.dsa_lean = std::atoi(v) != 0;
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_DSA_PARTIAL_V2")) P.dsa_partial_v2 = std::atoi(v) != 0;   // GLM53FLASH-84
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_DSA_PARTIAL_V2_QUANT"); v && *v)
        P.dsa_partial_v2_quant = std::atoi(v) != 0;
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_DSA_PARTIAL_V2_HEADS")) {
        const int heads = std::atoi(v);
        if (!dsa_attention_v2_heads_ok(heads)) { err = "STRATA_GLM_DSA_PARTIAL_V2_HEADS must be 1, 2 or 4"; return false; }
        P.dsa_partial_v2_heads = P.dsa_partial_v2_heads_default = heads;
    }
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_HIT_FIRST")) {   // GLM53FLASH-125
        const int hf = parse_hit_first(v);
        if (hf < 0) { err = "STRATA_GLM_HIT_FIRST must be 0, 1 or 2"; return false; }
        P.hit_first = hf;
    }
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_DSA_SELECT_SPLIT"); v && *v) {   // W219-A1 (opt-in)
        if (std::strcmp(v, "0") != 0 && std::strcmp(v, "1") != 0) { err = "STRATA_GLM_DSA_SELECT_SPLIT must be 0 or 1"; return false; }
        P.dsa_select_split_on = v[0] == '1';
    }
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_DSA_SELECT_CHUNK"); v && *v) {   // W219-A1
        const int c = std::atoi(v);
        if (c != 4096 && c != 8192) { err = "STRATA_GLM_DSA_SELECT_CHUNK must be 4096 or 8192"; return false; }
        P.dsa_select_chunk = c;
    }
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_PF_AFTER_LAUNCH"); v && *v) {    // W219-B1 (opt-in)
        if (std::strcmp(v, "0") != 0 && std::strcmp(v, "1") != 0) { err = "STRATA_GLM_PF_AFTER_LAUNCH must be 0 or 1"; return false; }
        P.pf_after_launch = P.pf_after_launch_default = v[0] == '1';
    }
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_DOORBELL_US"); v && *v) {        // W219-B2a
        char* end = nullptr;
        const long us = std::strtol(v, &end, 10);
        if (!end || *end || us < 0 || us > 2000) { err = "STRATA_GLM_DOORBELL_US must be in 0..2000"; return false; }
        P.doorbell_us = P.doorbell_us_default = (int) us;
        P.doorbell_report = true;
    }
    if (P.pf_after_launch || P.doorbell_report || P.dsa_select_split_on)
        std::fprintf(stderr, "glm engine: W219 pf_after_launch=%d doorbell_us=%d dsa_select_split=%d dsa_select_chunk=%d\n",
                     int(P.pf_after_launch), P.doorbell_us, int(P.dsa_select_split_on), P.dsa_select_chunk);
    if (opt.dsa_scores_reg_explicit) {                    // W229 A2 (opt-in): the caller's value wins
        P.dsa_scores_reg_on = opt.dsa_scores_reg;
    } else if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_DSA_SCORES_REG"); v && *v) {
        if (std::strcmp(v, "0") != 0 && std::strcmp(v, "1") != 0) { err = "STRATA_GLM_DSA_SCORES_REG must be 0 or 1"; return false; }
        P.dsa_scores_reg_on = v[0] == '1';
    } else {
        P.dsa_scores_reg_on = opt.dsa_scores_reg;
    }
    P.dsa_scores_reg_default = P.dsa_scores_reg_on;
    if (P.dsa_scores_reg_on)
        std::fprintf(stderr, "glm engine: W229 dsa_scores_reg=1 (applies with dsa_scores_compact=%d, decode T<=%d)\n",
                     int(opt.dsa_scores_compact), Impl::kDecT);
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_DSA_PARTIAL_V2_MIN_T")) {
        const int min_t = std::atoi(v);
        if (min_t < 1 || min_t > 2048) { err = "STRATA_GLM_DSA_PARTIAL_V2_MIN_T must be in 1..2048"; return false; }
        P.dsa_partial_v2_min_t = P.dsa_partial_v2_min_t_default = min_t;
    }
    std::fprintf(stderr, "glm engine: kda_regstate=%d (KDA recurrence: %s)\n", P.kda_regstate,
                 P.kda_regstate ? "register state" : "legacy kernel");
    {                                                     // W8-SMALL (opt-in, process-fixed; before any graph capture)
        const char* all = sparsion::getenv_prefixed("STRATA_GLM_SMALL");
        const bool all_on = all && std::atoi(all) != 0;
        auto flag = [&](const char* name) { const char* v = sparsion::getenv_prefixed(name); return v ? std::atoi(v) != 0 : all_on; };
        P.small_router = flag("STRATA_GLM_SMALL_ROUTER");
        P.small_kda = flag("STRATA_GLM_SMALL_KDA");
        P.small_combine = flag("STRATA_GLM_SMALL_COMBINE");
        if (P.small_router || P.small_kda || P.small_combine || flag("STRATA_GLM_SMALL_ARGMAX"))
            std::fprintf(stderr, "glm engine: small kernels (W8-SMALL opt-in): router=%d kda_split=%d argmax_split=%d "
                         "combine=%d\n", P.small_router ? 1 : 0, P.small_kda && P.kda_regstate ? 1 : 0,
                         flag("STRATA_GLM_SMALL_ARGMAX") ? 1 : 0, P.small_combine && opt.rank_combine ? 1 : 0);
    }
    if (P.dsa_partial_v2) {
        if (P.kvq_mode == 0)
            std::fprintf(stderr, "glm engine: dsa_partial_v2=1 (dsa_attn_partial_v2_kernel, %d heads per block, passes of T >= %d)\n",
                         P.dsa_partial_v2_heads, P.dsa_partial_v2_min_t);
        else if (P.dsa_partial_v2_quant)
            std::fprintf(stderr, "glm engine: dsa_partial_v2=1 (dsa_attn_partial_v2_q_kernel<%s>, %d heads per block, passes of T >= %d)\n",
                         kvq::name(P.kvq_mode), P.dsa_partial_v2_heads, P.dsa_partial_v2_min_t);
        else
            std::fprintf(stderr, "glm engine: dsa_partial_v2=1 (dsa_partial_v2_quant=0: %s uses 1-head dsa_attn_partial_q_kernel)\n",
                         kvq::name(P.kvq_mode));
    }
    if (opt.rank_combine) {
        // Immutable rank is fully initialized by its upload on s. dalloc's default-stream
        // memset would be an unordered second writer against this nonblocking stream.
        Impl::reserve_append(P.allocs);
        ECK(cudaMalloc((void**)&P.rank_device,P.rank_snapshot->local.size()*sizeof(int32_t)));
        P.allocs.push_back(P.rank_device);
        P.rank_prefix=P.dalloc<float>(Impl::kDecT*kEmbd,err);
        P.rank_receipt=P.dalloc<chain::Receipt>(1,err);
        if(!err.empty())return false;
        ECK(cudaHostAlloc((void**)&P.h_rank_receipt,sizeof(chain::Receipt),cudaHostAllocDefault));
        // Read Expected directly, avoiding a tiny copy queued behind bulk prefetch DMA.
        // It is independently owned and freed with cudaFreeHost, never in P.allocs.
        ECK(cudaHostAlloc((void**)&P.h_rank_expected,P.L.size()*sizeof(chain::Expected),cudaHostAllocMapped));
        ECK(cudaHostGetDevicePointer((void**)&P.rank_expected,P.h_rank_expected,0));
        std::fill_n(P.h_rank_expected,P.L.size(),chain::Expected{0,-1,0});
        ECK(cudaMemcpyAsync(P.rank_device,P.rank_snapshot->local.data(),P.rank_snapshot->local.size()*sizeof(int32_t),cudaMemcpyHostToDevice,P.s));
        int hosted=0;for(auto n:P.rank_n)hosted+=n;
        std::fprintf(stderr,"glm rank: profile_sha256=%s pack_metadata_sha256=%s resolved_rank_version=%s N=%d N_l=",
            P.rank_snapshot->profile_hash.c_str(),P.rank_snapshot->metadata_hash.c_str(),RankSnapshot::version,
            hosted);
        for(auto n:P.rank_n)std::fprintf(stderr,"%d,",n);std::fprintf(stderr,"\n");
    }
    P.dtab = P.dalloc<Impl::DevTab>(1, err);
    P.dtab_hf = P.dalloc<Impl::DevTab>(kHitFirstPhases, err);   // GLM53FLASH-125: 3 x 648 B
    if (opt.graphs) {
        P.decode_graphs.resize(P.L.size());
        ECK(cudaHostAlloc((void**) &P.h_graph_pos, sizeof(int64_t), cudaHostAllocDefault));
        *P.h_graph_pos = 0;
        P.d_graph_pos = P.dalloc<int64_t>(1, err);
        if (P.cpu || P.v100) {
            ECK(cudaHostAlloc((void**) &P.h_return, sizeof(ReturnPacket), cudaHostAllocMapped));
            std::memset(P.h_return, 0, sizeof(ReturnPacket));
            ECK(cudaHostGetDevicePointer((void**) &P.h_return_dev, P.h_return, 0));
            P.d_return = P.dalloc<ReturnPacket>(1, err);
        }
    }
    if (opt.graphs || opt.router_doorbell)
        std::fprintf(stderr, "glm engine: decode graphs=%d, router doorbell=%d (200 us bounded poll)\n",
                     opt.graphs, opt.router_doorbell);
    // W247 build 6b C3 (opt-in, default OFF): STRATA_GLM_BRIDGE_GRAPH=0|1 (serve options() checks the same value)
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_BRIDGE_GRAPH"); v && *v) {
        const int b = mtp_async::parse_01(v);             // a bad value was refused before any CUDA call (above)
        if (b == 1 && opt.graphs) {
            P.bridge_graph = true;
            std::fprintf(stderr, "glm engine: Build6 bridge_graph=1 (MoE decode_finish(il) + decode_prefix(il+1) as one "
                         "graph, T 1..3)\n");
        } else if (b == 1) {
            std::fprintf(stderr, "glm engine: STRATA_GLM_BRIDGE_GRAPH=1 needs the decode graphs (--graphs 1): left OFF\n");
        }
    }
    ECK(cudaStreamCreateWithFlags(&P.xs, cudaStreamNonBlocking));
    ECK(cudaEventCreateWithFlags(&P.x_ev, cudaEventDisableTiming));
    ECK(cudaEventCreateWithFlags(&P.x_ev_a, cudaEventDisableTiming));   // GLM53FLASH-125: hit_first 2's A phase
    for (auto& b : P.bpf) {
        ECK(cudaEventCreateWithFlags(&b.ev, cudaEventDisableTiming));
        ECK(cudaEventCreateWithFlags(&b.go, cudaEventDisableTiming));
        ECK(cudaEventCreateWithFlags(&b.ev_s, cudaEventDisableTiming));
    }
    // W239 build 5 Part 1 (opt-in, default OFF): STRATA_GLM_MOE_BATCH_STAGE=0|1 (serve options() checks it too)
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_MOE_BATCH_STAGE"); v && *v) {
        const int b = mtp_async::parse_01(v);
        if (b < 0) { err = "STRATA_GLM_MOE_BATCH_STAGE must be 0 or 1"; return false; }
        if (b == 1 && opt.arena && opt.lru_cache) {
            ECK(cudaEventCreateWithFlags(&P.demand_go, cudaEventDisableTiming));
            ECK(cudaEventCreateWithFlags(&P.demand_ev_x, cudaEventDisableTiming));
            ECK(cudaEventCreateWithFlags(&P.demand_ev_s, cudaEventDisableTiming));
            P.moe_batch_stage = true;
            std::fprintf(stderr, "glm engine: Build5 moe_batch_stage=1 (demand misses on xs / ss staging + shared FFN overlap)\n");
        } else if (b == 1) {
            std::fprintf(stderr, "glm engine: STRATA_GLM_MOE_BATCH_STAGE=1 needs the arena and the LRU cache: left OFF\n");
        }
    }
    // ablation switches (design/tools/run_ablation.sh): no next-layer copies during a prompt / no pinned staging
    P.no_bpf = sparsion::getenv_prefixed("STRATA_GLM_NO_BATCH_PREFETCH") != nullptr;
    P.sync_staging = sparsion::getenv_prefixed("STRATA_GLM_SYNC_STAGING") != nullptr;
    // Group-only diagnostic controls; G=0 retains its existing staging semantics.
    if(opt.prefill_group!=0) {
        if(const char* v=sparsion::getenv_prefixed("STRATA_GLM_SYNC_STAGING"))P.sync_staging=std::atoi(v)!=0;
        if(const char* v=sparsion::getenv_prefixed("STRATA_GLM_GROUP_LEASE_HOLD"))P.group_lease_hold=std::atoi(v)!=0;
        if(const char* v=sparsion::getenv_prefixed("STRATA_GLM_GROUP_LEASE_FAULT"))P.group_lease_fault=std::atoi(v)!=0;
        if(const char* v=sparsion::getenv_prefixed("STRATA_GLM_GROUP_CANCEL_NOTIFY"))P.group_cancel_notify=std::atoi(v)!=0;
    }

    P.mtp_full_rows=full_requested;
    if (const char* f = sparsion::getenv_prefixed("STRATA_GLM_DUMP_ROUTES")) P.route_dump = std::fopen(f, "w");
    if (const char* f = sparsion::getenv_prefixed("STRATA_GLM_DUMP_DECODE_ROUTES"); f && *f) {   // W10-ROUTES (opt-in)
        P.dr_file = std::fopen(f, "w");
        if (!P.dr_file) { err = std::string("glm engine: cannot open STRATA_GLM_DUMP_DECODE_ROUTES ") + f; return false; }
        std::fprintf(P.dr_file, "# W10-ROUTES decode routes v2: D pass pos kind layer T toks | e+src:weight x8 per row; "
                                "N = NextN; R = reset\n");
        std::fprintf(stderr, "glm engine: decode routes dump to %s (W10-ROUTES opt-in)\n", f);
    }
    // GLM53FLASH-82: the prompt bitwise A/B's evidence (per-chunk residual, logits, per-layer state and caches)
    if (const char* f = sparsion::getenv_prefixed("STRATA_GLM_PROMPT_STATE_HASH")) {
        if (const char* decode = sparsion::getenv_prefixed("STRATA_GLM_STATE_HASH_DECODE")) P.state_hash_decode = std::atoi(decode) != 0;
        P.state_hash = std::fopen(f, "w");
        P.state_logits = std::fopen((std::string(f) + ".logits").c_str(), "wb");
        if (!P.state_hash || !P.state_logits) { err = std::string("glm engine: cannot open STRATA_GLM_PROMPT_STATE_HASH ") + f; return false; }
    }
    // D0 (diagnostic): before the stager starts (it reads the pointer, set once here)
    if (const char* f = sparsion::getenv_prefixed("STRATA_GLM_STAGE_TRACE")) {
        P.stage_trace = std::make_unique<StageTrace>(f);
        if (!P.stage_trace->f) { err = std::string("glm engine: cannot open STRATA_GLM_STAGE_TRACE ") + f; return false; }
    }
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_STAGE_POLL")) P.stage_poll = std::atoi(v) != 0;   // D2 (diagnostic)
    // GLM53FLASH-79: the batch-prefetch threshold.  The staging ring below is still sized against the default
    // kBatchPrefetchT, not against bpf_t: the ring is an engine resource, not part of the threshold, so a higher
    // threshold must not disable the pageable (V100-owned) copy path for the chunks that still sweep.
    {
        const int hi = std::max(Impl::kBatchPrefetchT, opt.max_batch);
        int t = Impl::kBatchPrefetchT;
        bool bad = false;
        std::string given;
        const char* what = "STRATA_GLM_BATCH_PREFETCH_T";
        if (opt.batch_prefetch_t != 0) {
            t = opt.batch_prefetch_t; given = std::to_string(t); what = "batch_prefetch_t";
        } else if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_BATCH_PREFETCH_T")) {
            char* end = nullptr;
            const long parsed = std::strtol(v, &end, 10);
            given = v;
            if (*v && end && *end == '\0' && parsed >= 1 && parsed <= hi) t = (int) parsed;
            else bad = true;
        }
        if (bad || t < 1 || t > hi) {
            std::fprintf(stderr, "glm engine: %s=%s is outside 1..%d, using %d\n", what, given.c_str(), hi,
                         Impl::kBatchPrefetchT);
            t = Impl::kBatchPrefetchT;
        }
        P.bpf_t = t;
    }
    // W239 build 5 Part 2 (opt-in, default OFF): the staging copy pool's thread count and its AVX2 non-temporal stores.
    // Checked whether or not staging is allocated (serve options() checks the same before any CUDA call).
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_COPY_THREADS"); v && *v) {
        const int t = parse_copy_threads(v);
        if (t < 0) { err = "STRATA_GLM_COPY_THREADS must be in 1..16"; return false; }
        P.copy_threads = t;
        P.copy_custom = true;
    }
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_COPY_NT"); v && *v) {
        const int b = mtp_async::parse_01(v);
        if (b < 0) { err = "STRATA_GLM_COPY_NT must be 0 or 1"; return false; }
        if (b == 1) {
            P.copy_custom = true;
            if (cpu_avx2_nt_ok()) P.copy_nt = true;
            else std::fprintf(stderr, "glm engine: STRATA_GLM_COPY_NT=1 ignored (this CPU / OS has no AVX2)\n");
        }
    }
    // GLM53FLASH-79: the staging ring stays tied to a literal 64, not to kBatchPrefetchT: it is an engine
    // resource (design/analysis/bpf_threshold_20261010/design.md 2-4), so a threshold change must not add or
    // remove the pageable (V100-owned) copy path for engines with a smaller max_batch.
    if (opt.arena && opt.max_batch >= 64 && !sparsion::getenv_prefixed("STRATA_GLM_NO_STAGING")) {
        bool ok = true;
        const int alloc = std::max(8, P.stage_bufs);      // set_knob("stage_bufs") may use up to these
        for (int k = 0; k < alloc && ok; ++k) {
            ok = cudaHostAlloc((void**) &P.stage_buf[k], P.pool_blob, cudaHostAllocDefault) == cudaSuccess &&
                 cudaEventCreateWithFlags(&P.stage_ev[k], cudaEventDisableTiming) == cudaSuccess;
        }
        ok = ok && cudaStreamCreateWithFlags(&P.ss, cudaStreamNonBlocking) == cudaSuccess;
        if (ok) {
            // 8 threads, whole experts (Task Q: 4 threads, 4 MiB pieces and non-temporal stores all measured worse).
            // W239 build 5 Part 2 (opt-in): STRATA_GLM_COPY_THREADS=1..16 / STRATA_GLM_COPY_NT=0|1 (checked above)
            try { P.copier = std::make_unique<CopyPool>(P.copy_threads, P.copy_nt); }
            catch (...) { err="glm engine: cannot start expert staging copy workers"; return false; }
            if (P.copy_custom)
                std::fprintf(stderr, "glm engine: Build5 CopyPool threads=%d nt=%d (avx2_nt_ok=%d)\n", P.copier->threads(),
                             int(P.copier->non_temporal()), int(cpu_avx2_nt_ok()));
            P.stage_alloc = alloc;
            P.knob_default_bufs = P.stage_bufs;
            P.knob_default_min_p = opt.mtp_min_p;
            P.knob_default_min_p2 = opt.mtp_min_p2;
            P.device = dev;
            P.stager = std::thread([&P] { P.stager_run(); });
        } else {
            cudaGetLastError();
            std::fprintf(stderr, "glm engine: no pinned staging for the prompt's pageable experts (direct copies)\n");
        }
    }
    if(opt.layer_major_overlap && !P.copier) {
        err="layer-major overlap requires allocated pinned expert staging";return false;
    }
    if (const char* f = sparsion::getenv_prefixed("STRATA_GLM_V100_FLAG")) P.v100_flag = std::atoi(f) != 0;
    // STRATA_GLM_V100_ROWS=1 (diagnostic): the V100 returns one row per expert, combined in slot order with the rest
    // (the default folds a router-weighted sum into one slot: fewer bytes over its x1 link, another addition order)
    P.v100_rows = sparsion::getenv_prefixed("STRATA_GLM_V100_ROWS") != nullptr;
    if (P.v100) P.v100w = std::make_unique<V100Worker>(P.v100.get(), P.v100_flag, P.v100_rows);
    P.v100_xq = P.v100 && !sparsion::getenv_prefixed("STRATA_GLM_V100_X_F32");   // the V100's input as q8_1 (one H2D, 4.5 KiB a token)
    if (opt.arena && opt.prefetch > 0) {
        ECK(cudaStreamCreateWithFlags(&P.cs, cudaStreamNonBlocking));
        for (auto& set : P.pf_cev)
            for (auto& ev : set) ECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        ECK(cudaStreamCreateWithFlags(&P.ps, cudaStreamNonBlocking));
        ECK(cudaEventCreateWithFlags(&P.pr_go, cudaEventDisableTiming));
        ECK(cudaEventCreateWithFlags(&P.pr_done, cudaEventDisableTiming));
        ECK(cudaEventCreateWithFlags(&P.pf_go, cudaEventDisableTiming));
        P.pred_logits = P.dalloc<float>((size_t) Impl::kDecT * kExperts, err);
        ECK(cudaHostAlloc((void**) &P.h_pred, (size_t) Impl::kDecT * kExperts * sizeof(float), cudaHostAllocDefault));
        P.bias_host.assign(P.L.size(), {});
        for (size_t il = 0; il < P.L.size(); ++il) {
            if (!P.L[il].moe) continue;
            P.bias_host[il].resize(kExperts);
            ECK(cudaMemcpy(P.bias_host[il].data(), P.L[il].w("exp_probs_b.bias").p, kExperts * sizeof(float),
                           cudaMemcpyDeviceToHost));
        }
        P.pf_flag.assign((size_t) P.n_slots, 0);
        P.pf_evidx.assign((size_t) P.n_slots, -1);
        std::fprintf(stderr, "glm engine: prefetch the next layer's top %d predicted experts (at most %d copies)\n",
                     opt.prefetch, opt.prefetch_budget > 0 ? opt.prefetch_budget : opt.prefetch);
    }
    // W8-COPYADV: the early router, opt-in (process-fixed).  Unset: nothing allocated, no graph node, no host step.
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_EARLY_PF")) {
        early_pf::Config ec;
        if (!early_pf::parse(v, ec, Impl::kPfMax, kExpertsUsed)) {
            err = "glm engine: STRATA_GLM_EARLY_PF wants <kda copies>,<mla copies>[,<max rank 1..8>[,<spin us 0..5000>]]";
            return false;
        }
        const int a = ec.kda, b = ec.mla, r = ec.rank, us = ec.spin_us;
        if (ec.on() && !(opt.arena && opt.lru_cache && opt.graphs)) {
            std::fprintf(stderr, "glm engine: STRATA_GLM_EARLY_PF ignored (needs the arena, the LRU cache and graphs)\n");
        } else if (ec.on()) {
            P.ea_kda = a; P.ea_mla = b; P.ea_rank = r; P.ea_us = us;
            ECK(cudaStreamCreateWithFlags(&P.es, cudaStreamNonBlocking));
            ECK(cudaEventCreateWithFlags(&P.ea_fork, cudaEventDisableTiming));
            ECK(cudaEventCreateWithFlags(&P.ea_read, cudaEventDisableTiming));
            ECK(cudaEventCreateWithFlags(&P.ea_join, cudaEventDisableTiming));
            ECK(cudaEventCreateWithFlags(&P.ea_sub, cudaEventDisableTiming));
            ECK(cudaEventCreateWithFlags(&P.ea_go, cudaEventDisableTiming));
            P.ea_x = P.dalloc<float>((size_t) Impl::kDecT * kEmbd, err);
            P.ea_logits = P.dalloc<float>((size_t) Impl::kDecT * kExperts, err);
            P.ea_rw = P.dalloc<float>((size_t) Impl::kDecT * kExpertsUsed, err);
            P.ea_ids = P.dalloc<int32_t>((size_t) Impl::kDecT * kExpertsUsed, err);
            P.d_early_seq = P.dalloc<uint32_t>(1, err);
            if (!P.ea_x || !P.ea_logits || !P.ea_rw || !P.ea_ids || !P.d_early_seq) return false;
            ECK(cudaHostAlloc((void**) &P.h_early, sizeof(EarlyPacket), cudaHostAllocMapped | cudaHostAllocPortable));
            std::memset((void*) P.h_early, 0, sizeof(EarlyPacket));
            P.h_early->layer = -1;
            ECK(cudaHostGetDevicePointer((void**) &P.d_early, P.h_early, 0));
            std::fprintf(stderr, "glm engine: early router prefetch (W8-COPYADV) kda=%d mla=%d rank<=%d spin=%dus\n",
                         a, b, r, us);
        }
    }
    // Build 7c B7-3 (opt-in, default OFF): token -> expert prefetch for L3..L{2+layers}.
    // OFF: zero host table allocated, zero CUDA events created, zero stderr output.
    if (tpf_req.enabled) {
        if (token_pf::kFirstLayer + tpf_req.layers > (int) P.L.size()) {
            err = "glm engine: STRATA_GLM_TOKEN_PF layers exceed model trunk layer count";
            return false;
        }
        for (int li = 0; li < tpf_req.layers; ++li) {
            const int il = token_pf::kFirstLayer + li;
            if (!P.L[(size_t) il].moe) {
                err = "glm engine: STRATA_GLM_TOKEN_PF target layer is not MoE";
                return false;
            }
        }
        ECK(cudaEventCreateWithFlags(&P.tpf_go, cudaEventDisableTiming));
        for (int li = 0; li < tpf_req.layers; ++li)
            ECK(cudaEventCreateWithFlags(&P.tpf_ev[(size_t) li], cudaEventDisableTiming));
        P.tpf_table.init(tpf_req.layers, kVocab, kExperts);
        P.tpf_tracker.reserve(tpf_req.budget);
        P.tpf_cfg = tpf_req;
        std::fprintf(stderr, "glm engine: Build7c token_pf=1 layers=%d..%d budget=%d\n",
                     token_pf::kFirstLayer, P.tpf_cfg.last_layer(), P.tpf_cfg.budget);
    }
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_MISS_SKIP_RANK"); v && *v && std::atoi(v) != 0) {   // W14-MISSSKIP
        const int k = std::atoi(v);
        if (k < 1 || k > kExpertsUsed) { err = "glm engine: STRATA_GLM_MISS_SKIP_RANK must be in 1..8"; return false; }
        const char* rn = sparsion::getenv_prefixed("STRATA_GLM_MISS_SKIP_RENORM");
        if (!opt.rank_combine || !opt.arena || !opt.lru_cache) {
            std::fprintf(stderr, "glm engine: STRATA_GLM_MISS_SKIP_RANK ignored (needs rank_combine, the arena and the LRU cache)\n");
        } else {
            ECK(cudaHostAlloc((void**) &P.h_ms_scale, Impl::kDecE * sizeof(float), cudaHostAllocMapped));
            ECK(cudaHostGetDevicePointer((void**) &P.h_ms_scale_dev, P.h_ms_scale, 0));
            for (int i = 0; i < Impl::kDecE; ++i) P.h_ms_scale[i] = 1.0f;
            P.d_ms_scale = P.dalloc<float>(Impl::kDecE, err);
            if (!P.d_ms_scale) return false;
            P.miss_skip_rank = k;
            P.miss_skip_renorm = rn && std::atoi(rn) != 0;
            std::fprintf(stderr, "glm engine: miss skip (W14-MISSSKIP opt-in, output changes): rank>=%d renorm=%d\n",
                         P.miss_skip_rank, int(P.miss_skip_renorm));
        }
    }

    // scratch, for up to Tm tokens per forward pass
    const int Tm = P.Tm = std::max(1, opt.max_batch);
    const size_t T = (size_t) Tm;
    P.ids_copy = sparsion::getenv_prefixed("STRATA_GLM_IDS_COPY") != nullptr;
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_IDS_POLL")) P.ids_poll = std::clamp(std::atoi(v), 0, 3);   // D1
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_POLL_US")) P.poll_us = std::clamp(std::atoi(v), 1, 100000);
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_IDS_DOORBELL")) P.ids_doorbell = std::atoi(v) != 0;   // default on; explicit 0 restores the event path
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_IDS_DOORBELL_VERIFY")) P.ids_doorbell_verify = std::atoi(v) != 0;
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_IDS_DOORBELL_MS")) P.ids_doorbell_ms = std::clamp(std::atoi(v), 0, 600000);
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_IDS_SPIN_US")) P.ids_spin_us = std::clamp(std::atoi(v), 0, 600000000);
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_IDS_DOORBELL_CLASSIFY")) P.ids_doorbell_classify = std::atoi(v) != 0;   // W8-SMALL
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_IDS_REQUERY_MS")) P.ids_requery_ms = std::clamp(std::atoi(v), 0, 600000); // W8-SMALL
    if (P.ids_doorbell_classify || P.ids_requery_ms > 0)
        std::fprintf(stderr, "glm engine: ids doorbell classify=%d requery_ms=%d (W8-SMALL opt-in)\n",
                     P.ids_doorbell_classify ? 1 : 0, P.ids_requery_ms);
    if (Tm > Impl::kDecT) {                                             // the prompt's router ids, mapped
        ECK(cudaHostAlloc((void**) &P.h_ids, T * kExpertsUsed * sizeof(int32_t), cudaHostAllocMapped));
        ECK(cudaHostGetDevicePointer((void**) &P.d_ids, P.h_ids, 0));
        ECK(cudaEventCreateWithFlags(&P.ids_ev, cudaEventDisableTiming));
        if (P.ids_doorbell && !P.ids_doorbell_prepare()) { err = "glm engine: cannot map the ids completion word"; return false; }
    }
    P.R = P.dalloc<float>(T * kHc * kEmbd, err); P.Rn = P.dalloc<float>(T * kHc * kEmbd, err);
    P.U = P.dalloc<float>(T * kEmbd, err); P.xn = P.dalloc<float>(T * kEmbd, err); P.out = P.dalloc<float>(T * kEmbd, err);
    P.post = P.dalloc<float>(T * kHc, err); P.comb = P.dalloc<float>(T * kHc * kHc, err);
    for (float** b : {&P.pq, &P.pk, &P.pv, &P.cq, &P.ck, &P.cv, &P.z, &P.g1, &P.o, &P.g2, &P.ky})
        *b = P.dalloc<float>(T * kKdaInner, err);
    P.fa = P.dalloc<float>(T * kKdaDim, err); P.ga = P.dalloc<float>(T * kKdaDim, err);
    P.beta = P.dalloc<float>(T * kKdaHeads, err);
    P.qa = P.dalloc<float>(T * kQLora, err); P.qr = P.dalloc<float>(T * kQLora, err);
    P.q = P.dalloc<float>(T * kMlaHeads * kMlaHead, err); P.qround = P.dalloc<float>(T * kMlaHeads * kMlaHead, err);
    P.kv = P.dalloc<float>(T * kLatent, err); P.lat = P.dalloc<float>(T * kLatent, err);
    P.qabs = P.dalloc<float>(T * kMlaHeads * kLatent, err); P.olat = P.dalloc<float>(T * kMlaHeads * kLatent, err);
    P.ik = P.dalloc<float>(T * kIdxDim, err); P.ikn = P.dalloc<float>(T * kIdxDim, err); P.ig = P.dalloc<float>(T * kIdxDim, err);
    P.iw = P.dalloc<float>(T * kIdxHeads, err); P.iq = P.dalloc<float>(T * kIdxHeads * kIdxDim, err);
    P.scores = P.dalloc<float>(T * (size_t) opt.context / kPool, err);
    P.kqv = P.dalloc<float>(T * kMlaHeads * kMlaHead, err);
    P.work = P.dalloc<float>((size_t) dsa_attention_work_floats(std::min(Tm, kAttnBatch)), err);
    P.sel = P.dalloc<int32_t>(T * kSelCap, err); P.nsel = P.dalloc<int32_t>(T, err);
    if (P.dsa_select_split_on) {                          // W219-A1: one scratch for the trunk and NextN (same stream s)
        const int64_t pools = std::max<int64_t>((int64_t) opt.context / kPool, 1);
        P.sel_split_nb = dsa_select_split_blocks(pools, P.dsa_select_chunk);
        if (P.sel_split_nb > kSelSplitMaxBlocks) {
            std::fprintf(stderr, "glm engine: dsa_select_split: %d chunks exceed %d: off\n", P.sel_split_nb, kSelSplitMaxBlocks);
            P.dsa_select_split_on = false;
            P.sel_split_nb = 0;
        } else {
            const size_t bytes = dsa_select_split_scratch_bytes(Impl::kDecT, pools, P.dsa_select_chunk);
            P.sel_split_scratch = P.dalloc<uint8_t>(bytes, err);
            std::fprintf(stderr, "glm engine: dsa_select_split=1 chunk=%d blocks=%d scratch=%zu B\n", P.dsa_select_chunk,
                         P.sel_split_nb, bytes);
        }
    }
    P.dsa_select_split_default = P.dsa_select_split_on;   // W229 H1: after the chunk-limit fallback
    for (float** b : {&P.fg, &P.fu, &P.fh}) *b = P.dalloc<float>(T * kFfDense, err);
    for (float** b : {&P.shared_, &P.Y}) *b = P.dalloc<float>(T * kEmbd, err);
    P.hm = P.dalloc<float>(T * kEmbd, err);
    P.hid = P.dalloc<float>(T * kEmbd, err);
    P.rlogits = P.dalloc<float>(T * kExperts, err); P.rw = P.dalloc<float>(T * kExpertsUsed, err);
    P.rids = P.dalloc<int32_t>(T * kExpertsUsed, err);
    P.logits = P.dalloc<float>((size_t) Impl::kDecT * kVocab, err);
    // activation quantization scratch: native MMVQ (<= 8 columns of up to 16384) or the i-quants' T columns
    P.q8 = P.dalloc<uint8_t>(K::native_gemm_q8_1_bytes(std::max(kMlaHeads * kMlaHead, kFfDense), std::max<int>(8, Tm)) + 65536,
                             err);
    P.hc_scratch = P.dalloc<float>(hc_pre_scratch_floats(), err);
    P.q8x = P.dalloc<uint8_t>(K::native_q8_1_bytes(kEmbd, 8) + 256, err);
    P.xq = P.dalloc<uint8_t>(T * kEmbd / 32 * 36 + 256, err);
    P.grp_scratch = P.dalloc<uint8_t>(K::native_expert_scratch_bytes((int64_t) T * kExpertsUsed, kFfExpert), err);
    {   // GLM53FLASH-125: hit_first's three decode phases each get a 256 B aligned slice of grp_scratch (decode and the
        // prompt never overlap on `s`); too small (a short prompt chunk) leaves hit_first off
        const size_t one = (K::native_expert_scratch_bytes((int64_t) Impl::kDecE, kFfExpert) + 255) / 256 * 256;
        if (P.grp_scratch &&
            K::native_expert_scratch_bytes((int64_t) T * kExpertsUsed, kFfExpert) >= (size_t) kHitFirstPhases * one) {
            for (int p = 0; p < kHitFirstPhases; ++p) P.hf_scr[p] = (uint8_t*) P.grp_scratch + (size_t) p * one;
        } else if (P.hit_first) {
            std::fprintf(stderr, "glm engine: hit_first=%d needs %zu B of grp_scratch: off\n", P.hit_first,
                         (size_t) kHitFirstPhases * one);
            P.hit_first = 0;
        }
        if (P.hit_first)
            std::fprintf(stderr, "glm engine: hit_first=%d (%s)\n", P.hit_first,
                         P.hit_first == 2 ? "H/A/B, x_ev_a" : "H/M, x_ev");
        if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_HIT_FIRST_CHECK"); v && std::atoi(v) != 0 && P.hf_scr[0]) {
            P.hf_check = true;                            // validation only: 512 KB + one decode scratch
            P.parts_shadow = P.dalloc<float>((size_t) Impl::kDecE * kEmbd, err);
            P.hf_check_scr = P.dalloc<uint8_t>(K::native_expert_scratch_bytes((int64_t) Impl::kDecE, kFfExpert), err);
            ECK(cudaHostAlloc((void**) &P.h_hf_bad, sizeof(unsigned), cudaHostAllocMapped));
            *P.h_hf_bad = 0;
            ECK(cudaHostGetDevicePointer((void**) &P.d_hf_bad, P.h_hf_bad, 0));
            std::fprintf(stderr, "glm engine: hit_first check on (shadow one call + bitwise compare)\n");
        }
        P.hit_first_default = P.hit_first;
    }
    P.parts = P.dalloc<float>(T * kExpertsUsed * kEmbd, err);
    if (P.parts) ECK(cudaMemset(P.parts, 0, (size_t) T * kExpertsUsed * kEmbd * sizeof(float)));
    P.bgrp_ptr = P.dalloc<unsigned long long>(kExperts, err);
    P.bgrp_start = P.dalloc<int32_t>(kExperts + 1, err);
    P.bn_groups = P.dalloc<int32_t>(1, err);
    P.bent_tok = P.dalloc<int32_t>(T * kExpertsUsed, err);
    P.bent_dst = P.dalloc<int32_t>(T * kExpertsUsed, err);
    if (!err.empty()) return false;
    if (!err.empty()) return false;
    if (opt.mtp) {
        if (hp.nextn_predict_layers < 1) { err = "glm engine: the model has no NextN (MTP) block"; return false; }
        if (Tm < 2) { err = "glm engine: MTP verifies two tokens per pass: max_batch must be >= 2"; return false; }
        if (opt.arena ? !opt.lru_cache || P.n_slots < 4 * kExpertsUsed : opt.expert_slots < 2 * kExpertsUsed) {
            err = "glm engine: MTP's verify pass needs an LRU expert cache of >= 32 slots (or 16 disk slots)";
            return false;
        }
        const auto nextn_start = std::chrono::steady_clock::now();   // GLMNEXT-87 Phase 0 (timing only)
        if (!P.open_mtp(n_main, err)) return false;
        P.startup.nextn_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - nextn_start).count();
    }
    P.kda_graph_keyed = kda_graph::effective_kda_graph_keyed(kda_graph_keyed_req, opt.graphs);
    if (P.kda_graph_keyed) {
        std::fprintf(stderr, "glm engine: kda_graph_keyed=1 (canonical %d-slot KDA decode graph keying, kda_bufs=%d)\n",
                     kda_graph::kSlots, P.kda_buf_count);
    }
    // B-1 stage 1: the group prompt's residual ring, G faces of Tm rows, allocated before the expert cache's fill so
    // cudaMemGetInfo already accounts for the allocated ring. A configuration that cannot use the path (no arena, CPU
    // experts, a decode-sized max_batch, the no-prefetch ablation, fewer expert slots than one layer's lease needs)
    // keeps its VRAM for the expert cache instead: batch_prefetch_fits() is the same test prefill_impl applies.  A
    // too-large G is halved; when even one face does not fit the conventional chunk-major prompt path stays in use
    // (prefill_group() reports the effective G).
    const int requested_group=opt.prefill_auto>0 ? 4 : opt.prefill_group;
    if(opt.prefill_auto>0) {
        P.auto_mmq_ready = PrefillDenseMmq::supports_cc(P.cc_major, P.cc_minor);
        for(int il=0;il<n_main && P.auto_mmq_ready;++il)if(P.L[size_t(il)].moe) {
            const auto* gate=model.expert_role(il,Role::gate);
            const auto* down=model.expert_role(il,Role::down);
            P.auto_mmq_ready=gate && down && (gate->type==22 || gate->type==21) &&
                             (down->type==21 || down->type==23);
        }
        if(!P.auto_mmq_ready)std::fprintf(stderr,"glm engine: prefill_auto: expert MMQ unavailable; G0 retained\n");
    }
    if (requested_group != 0 && (!opt.prefill_auto || P.auto_mmq_ready) && opt.lru_cache && opt.cpu_threads == 0 && Tm >= 64 && Tm >= P.bpf_t && Tm <= 2048 &&
        P.batch_prefetch_fits()) {
        const uint64_t face = prompt_ring_face_bytes(Tm);
        int groups = requested_group;
        // W8-VRAM opt-in: lend the ring from the byte cache per long prompt instead of allocating it here
        const bool lend = opt.prompt_ring_lend && opt.prefill_auto == 0 && P.bytes_on && requested_group > 0 &&
                          P.ea.segment_count() >= 1 &&
                          P.ea.segment_bytes(0) >= (uint64_t) requested_group * face + 2 * (uint64_t) kExperts * P.pool_blob;
        if (opt.prompt_ring_lend && !lend)
            std::fprintf(stderr, "glm engine: prompt_ring_lend=1 needs the byte cache, prefill_auto 0 and a base cache "
                                 "larger than the ring plus two layers; the ring is allocated at open\n");
        if (lend) {
            P.ring_lend = true;
            P.ring_lend_bytes = (uint64_t) requested_group * face;
            P.ring_full_usable = P.ea.segment_usable(0);
            P.layer_group = requested_group;
            std::fprintf(stderr, "glm engine: layer-major group prompt: G=%d, residual ring %.2f GiB lent from the expert "
                         "cache per group prompt (W8-VRAM opt-in)\n", requested_group,
                         (double) prompt_ring_bytes(requested_group, Tm) / 1073741824.0);
            groups = 0;                                   // skip the allocation below and its reports
        }
        while (!lend && groups > 0) {
            Impl::reserve_append(P.allocs);
            const auto allocated=cudaMalloc(&P.ring, (uint64_t) groups * face);
            if (allocated == cudaSuccess) break;
            if(opt.prefill_auto>0 && allocated!=cudaErrorMemoryAllocation)ECK(allocated);
            (void) cudaGetLastError();                    // a WDDM refusal is not an engine failure
            P.ring = nullptr;
            groups = opt.prefill_auto>0 ? 0 : groups/2; // auto requires G4; never run a reduced G with S7b
        }
        if (lend) {
            // W8-VRAM: nothing allocated; layer_group already set
        } else if (groups <= 0) {
            std::fprintf(stderr, "glm engine: prefill_group=%d: no VRAM for the residual ring; the conventional "
                                 "chunk-major prompt path stays in use\n", requested_group);
        } else {
            P.allocs.push_back(P.ring);
            P.layer_group = groups;
            if (groups != requested_group)
                std::fprintf(stderr, "glm engine: prefill_group=%d: only %d ring faces fit in VRAM\n",
                             requested_group, groups);
            // Main MMQ scratch is already grp_scratch. Reserve the bounded Stream-K
            // fixup before cache fill as well, so no workspace OOM occurs on a later switch.
            size_t fixup_bytes=0;
            if(opt.prefill_auto>0) {
                P.expert_mmq=std::make_unique<PrefillExpertMmq>();
                if(!P.expert_mmq->reserve_workspace(fixup_bytes)) {
                    P.expert_mmq.reset();ECK(cudaFree(P.ring));P.allocs.pop_back();
                    P.ring=nullptr;P.layer_group=0;P.auto_mmq_ready=false;
                    std::fprintf(stderr,"glm engine: prefill_auto: no VRAM for MMQ fixup; ring released, G0 retained\n");
                } else std::fprintf(stderr,"glm engine: prefill_auto: reserved MMQ fixup %zu bytes\n",fixup_bytes);
            }
            if(P.layer_group>0)std::fprintf(stderr, "glm engine: layer-major group prompt: G=%d, residual ring %.2f GiB\n", groups,
                         (double) prompt_ring_bytes(groups, Tm) / 1073741824.0);
        }
    } else if (requested_group != 0) {
        // not a silent fallback: the requested G cannot run here, so say which admission test failed
        std::fprintf(stderr, "glm engine: prefill_group=%d: this configuration cannot run the group prompt (it needs "
                             "an arena, the LRU cache, no CPU experts, 64<=max_batch<=2048, max_batch>=batch_prefetch_t and an expert cache of at "
                             "least %d slots); the conventional chunk-major prompt path is used\n",
                     requested_group, 2 * kExperts + 2 * kExpertsUsed);
    }
    if (P.kvq_mode) {                                     // KV quant: stderr only when ON (fp16 output unchanged)
        int layers = 0;
        for (const Layer& l : P.L) if (!l.kda && l.cache.latent) ++layers;
        if (P.has_mtp && P.mtp.cache.latent) ++layers;
        P.kvq_saved = kvq::saved_bytes(P.kvq_mode, opt.context, layers);
        std::fprintf(stderr, "glm engine: kv_cache_quant=%s latent_row_bytes=%lld (fp16 %d) layers=%d context=%lld "
                     "latent_bytes=%llu saved_bytes=%llu\n", kvq::name(P.kvq_mode), (long long) P.lat_row, kLatent * 2,
                     layers, (long long) opt.context,
                     (unsigned long long) kvq::latent_bytes(P.kvq_mode, opt.context, layers),
                     (unsigned long long) P.kvq_saved);
    }
    P.log_dsa_memory("before-fill");
    if (opt.arena && opt.lru_cache && opt.vram_fill_mib >= 0 &&
        !P.grow_cache((uint64_t) opt.vram_fill_mib << 20, err))
        return false;
    if (P.v100 && !P.v100->loaded()) {                    // GLMNEXT-87 (cold overlap): the background upload, joined
        const auto t = std::chrono::steady_clock::now();
        try { P.v100->wait_loaded(); }
        catch (const std::exception& ex) { err = std::string("V100 tier: ") + ex.what(); return false; }
        P.startup.v100_wait_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    }
    ECK(cudaDeviceSynchronize());
    if (!P.el_setup(err)) return false;                   // W14 elastic cache (opt-in): after every allocation
    // GLMNEXT-26 gamma0 (opt-in, default OFF): DLL, view, staging, DLL thread, guard, pi_open; OFF returns at once
    const auto fast_start = std::chrono::steady_clock::now();   // GLMNEXT-87 Phase 0 (timing only)
    if (!P.fast_open(dev, err)) return false;
    P.startup.fast_open_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - fast_start).count();
    if (P.v100) {
        const V100LoadStats ls = P.v100->load_stats();
        P.startup.v100_alloc_s = ls.alloc_s;
        P.startup.v100_load_s = ls.load_s;
        P.startup.v100_h2d_s = ls.h2d_s;
    }
    P.log_dsa_memory("ready");
    return true;
    }());
}

/// Every public pass: refuses while the engine is broken or needs a reset; converts exceptions (native kernels validate
/// by throwing) into errors; any failure marks the engine as needing reset() (a pass may have half-advanced its state,
/// posted stager jobs or left a capture behind) - Task O-4 / O-7.
template <class F> static bool guarded(Engine::Impl& P, std::string& err, F f) {
    if (fast_entry_refused(&P, &err)) return false;
    if (!P.broken.empty()) { err = "glm engine: unusable after an earlier failure (" + P.broken + ")"; return false; }
    if (P.cleanup_error) { return !P.unusable(err); }
    if (P.needs_reset && !P.in_pass) { err = "glm engine: an earlier pass failed; reset() first"; return false; }
    const bool outer = !P.in_pass;                        // step_mtp -> forward nests: only the outer call decides
    P.in_pass = true;
    bool ok = false, threw = false;
    try {
        ok = f();
    } catch (const std::exception& e) {
        err = std::string("glm engine: ") + e.what();
        threw = true;
    } catch (...) {                                       // in_pass must not stay set
        err = "glm engine: unknown exception";
        threw = true;
    }
    // an exception may have left the byte cache's metadata half-updated (allocator vs slot_of, READY entries never
    // copied); reset() does not rebuild it (Codex V-3)
    if (threw && P.bytes_on && P.broken.empty()) P.broken = err;
    if (outer) {
        if(!ok)P.failure_invalidate=true;
        P.in_pass = false;
        if (!ok) P.needs_reset = true;
    }
    return ok;
}

void Engine::reset() {
    // no drain proof: no stager wait, no stream synchronize, no cache update (the DLL may still use them)
    if (fast_entry_refused(p_.get())) return;
    clear_prompt_end();
    telemetry::PublicGuard strata_api_(p_->diag,telemetry::Api::Reset);
    p_->reset_sequence(p_->needs_reset || p_->failure_invalidate);
    p_->last_row = -1;                                    // W8-GPUSAMP: no pending device row
}

void Engine::clear_prompt_end() noexcept { if(p_ && p_->prompt_end)p_->prompt_end->valid=false; }
const char* Engine::prompt_end_error() const noexcept { return p_ ? p_->prompt_snapshot_error : "unavailable"; }
bool Engine::prompt_end_failure_fatal() const noexcept {
    return p_ && (p_->needs_reset || p_->cleanup_error || !p_->broken.empty());
}
bool Engine::prepare_prompt_end(std::string& err) {
    if (fast_entry_refused(p_.get(), &err)) return false;  // no drain proof: before any side effect
    Impl& P=*p_;
    if(P.prompt_end_prepare_attempted) {
        err=P.prompt_snapshot_error;return bool(P.prompt_end && P.prompt_end->host);
    }
    P.prompt_end_prepare_attempted=true;
    try {
        auto saved=std::make_unique<Impl::PromptEnd>();
        saved->capacity=P.prompt_end_capacity();
        const auto code=Impl::prompt_end_allocate(reinterpret_cast<void**>(&saved->host),saved->capacity);
        if(code!=cudaSuccess) {
            (void)cudaGetLastError();P.prompt_snapshot_error="alloc";err="alloc";return false;
        }
        P.prompt_end=std::move(saved);P.prompt_snapshot_error="none";return true;
    } catch(const std::bad_alloc&) {
        (void)cudaGetLastError();P.prompt_snapshot_error="host_alloc";err="host_alloc";return false;
    }
}
uint64_t Engine::prompt_end_bytes() const noexcept {
    return p_ && p_->prompt_end && p_->prompt_end->valid ? p_->prompt_end->bytes : 0;
}
bool Engine::save_prompt_end(std::string& err) {
    if (fast_entry_refused(p_.get(), &err)) return false;  // no drain proof: before any side effect
    clear_prompt_end();
    Impl& P=*p_;
    auto optional_failure=[&](const char* reason) {
        (void)cudaGetLastError();P.prompt_snapshot_error=reason;err=reason;return false;
    };
    if(!P.prompt_end || !P.prompt_end->host)return optional_failure("unavailable");
    // W27: an image sequence only with opt.image_prefix_reuse; its NextN rows are checked only when they are live
    // (mtp_images).  OFF: the original condition (vision refused, NextN position checked whenever has_mtp).
    const bool image_snapshot=P.vision_sequence && P.opt.image_prefix_reuse;
    if((P.vision_sequence && !image_snapshot) || P.pos<=0 || P.n_pend<0 || P.n_pend>2 ||
       (P.has_mtp && !(image_snapshot && !P.nextn_live()) && P.mpos+P.n_pend!=P.pos))return optional_failure("boundary");
    std::vector<std::pair<void*,size_t>> ranges;
    try {
        if(Impl::prompt_end_fault("save_bad_alloc"))throw std::bad_alloc();
        ranges=P.prompt_end_ranges(P.pos,P.mpos,P.n_pend);
    } catch(const std::bad_alloc&) {return optional_failure("host_alloc");}
    size_t bytes=0;for(const auto& r:ranges)bytes+=r.second;
    if(bytes>P.prompt_end->capacity)return optional_failure("capacity");
    if(Impl::prompt_end_fault("save"))return optional_failure("injected");
    P.prompt_snapshot_error="none";
    bool optional=false;
    const bool ok=guarded(*p_,err,[&]() -> bool {
        auto* saved=P.prompt_end.get();saved->bytes=bytes;
        saved->pos=P.pos;saved->mpos=P.mpos;saved->n_pend=P.n_pend;
        std::copy(P.pend_tok,P.pend_tok+2,saved->pend_tok);
        saved->drafted=P.drafted;saved->accepted=P.accepted;saved->skipped=P.skipped;saved->vision=P.vision_sequence;
        saved->drafted2=P.drafted2;saved->accepted2=P.accepted2;
        saved->pending_stream=P.s;
        size_t offset=0;
        for(const auto& r:ranges) {
            const auto copied=cudaMemcpyAsync(saved->host+offset,r.first,r.second,cudaMemcpyDeviceToHost,P.s);
            if(copied!=cudaSuccess) {
                (void)cudaGetLastError(); // clear the host API error before testing whether the stream is healthy
                const auto drained=cudaStreamSynchronize(P.s);
                (void)cudaGetLastError();P.prompt_snapshot_error="copy";err="copy";
                if(drained==cudaSuccess)saved->pending_stream=nullptr;
                // No engine state was written. An ordered non-sticky OOM only loses the optional copy.
                optional=copied==cudaErrorMemoryAllocation && drained==cudaSuccess;
                return optional;
            }
            offset+=r.second;
        }
        // Publish only after every byte is complete; save's storage outlives all queued copies on failure too.
        const auto copied=cudaStreamSynchronize(P.s);
        if(copied!=cudaSuccess) {
            (void)cudaGetLastError();P.prompt_snapshot_error="sync";err="sync";return false;
        }
        saved->pending_stream=nullptr;
        saved->valid=true;return true;
    });
    return ok && !optional;
}
bool Engine::restore_prompt_end(std::string& err) {
    if (fast_entry_refused(p_.get(), &err)) return false;  // no drain proof: before any side effect
    Impl& P=*p_;
    if(!P.prompt_end || !P.prompt_end->valid || (P.vision_sequence && !P.opt.image_prefix_reuse) || P.pos<P.prompt_end->pos ||
       (P.prompt_end->vision && !P.opt.image_prefix_reuse)) {
        P.prompt_snapshot_error="unavailable";err="unavailable";return false;
    }
    std::vector<std::pair<void*,size_t>> ranges;
    try {
        if(Impl::prompt_end_fault("restore_bad_alloc"))throw std::bad_alloc();
        ranges=P.prompt_end_ranges(P.prompt_end->pos,P.prompt_end->mpos,P.prompt_end->n_pend);
    } catch(const std::bad_alloc&) {
        (void)cudaGetLastError();clear_prompt_end();P.prompt_snapshot_error="host_alloc";err="host_alloc";return false;
    }
    return guarded(*p_,err,[&]() -> bool {
        auto& saved=*P.prompt_end;
        // Drain stager/streams and discard future expert-prefetch ownership. Cache rows below the boundary survive.
        P.reset_sequence(false);
        if(P.unusable(err) || P.needs_reset)return false;
        saved.pending_stream=P.s;
        size_t offset=0;
        for(const auto& r:ranges) {
            if(offset+r.second>saved.bytes){err="prompt snapshot layout changed";return false;}
            ECK(cudaMemcpyAsync(r.first,saved.host+offset,r.second,cudaMemcpyHostToDevice,P.s));offset+=r.second;
        }
        ECK(cudaStreamSynchronize(P.s));
        saved.pending_stream=nullptr;
        if(offset!=saved.bytes){err="prompt snapshot size changed";return false;}
        P.pos=saved.pos;P.mpos=saved.mpos;P.n_pend=saved.n_pend;
        std::copy(saved.pend_tok,saved.pend_tok+2,P.pend_tok);
        P.drafted=saved.drafted;P.accepted=saved.accepted;P.skipped=saved.skipped;
        P.drafted2=saved.drafted2;P.accepted2=saved.accepted2;
        if(saved.vision)P.vision_sequence=true;   // W27: reset_sequence(false) cleared it; OFF never saves vision
        return true;
    });
}

// ---- GLMNEXT-1 W7-P0PREP: a prompt boundary state from / to a PrefixImage v1 (include/strata/glm/prefix_image.hpp) ----
// Additive: no existing path calls these; an engine that never calls them behaves exactly as before.
// import_prefix = reset_sequence(false) + plain H2D copies into the CURRENT active KDA pointers (MTP rollback swaps them
// with side buffers), the MLA / DSA caches' absolute rows [0,n) and pools [0,n/4), the raw key / gate tail rows
// n-R..n-1 at dsa_raw_address (full or ring layout), the NextN cache (mpos = n) and hprev; then pos = n, n_pend = 0.
// Expert caches, graphs and prompt-end storage are not touched (graphs read pos from d_graph_pos at launch).
static PrefixLayout engine_prefix_layout(const Engine::Impl& P);
// W239 build 5 Part 3 bit 2: import_prefix stages arrays of kImportStageMin bytes and more, in pieces of at most
// kImportStageChunk (and at most pool_blob, one staging buffer)
constexpr size_t kImportStageMin = size_t(1) << 20, kImportStageChunk = size_t(4) << 20;
// A native image's whole check (format, mode, shape, bytes, rows, every cache's capacity and stride) on the host
// only, with no side effect: import_prefix runs it before clear_prompt_end / guarded / reset_sequence, so a refusal
// leaves the resident sequence and the prompt-end snapshot as they were.  Returns n.
static int64_t native_import_precheck(const Engine::Impl& P, const PrefixImage& image, const PrefixImageFormatInfo& fmt,
                                      bool check_finite, bool* ignored_nextn, std::string& err) {
    if(P.kvq_mode==0 || fmt.kv_quant!=P.kvq_mode || fmt.latent_row_bytes!=P.lat_row) {
        err=std::string("prefix import: kv_cache_quant ")+kvq::name(fmt.kv_quant)+" (native) does not match the engine's "+
            kvq::name(P.kvq_mode);
        return -1;
    }
    const int64_t n=prefix_image_check_layout(image,engine_prefix_layout(P),P.opt.context,ignored_nextn,err,check_finite);
    if(n<1)return -1;
    auto cache_ok=[&](const DsaCache& c) {
        if(n>c.cap || c.latent_quant!=P.kvq_mode || !c.latent){err="prefix import: native latent does not fit an MLA cache";return false;}
        return true;
    };
    for(const Layer& l:P.L)if(!l.kda && !cache_ok(l.cache))return -1;
    if(P.has_mtp && !cache_ok(P.mtp.cache))return -1;
    return n;
}
bool Engine::import_prefix(const PrefixImage& image, std::string& err) {
    if (fast_entry_refused(p_.get(), &err)) return false;  // no drain proof: before any side effect
    Impl& P=*p_;
    // W239 build 5 Part 3 bit 1: fast_prefill sets import_skip_finite for its own call (a verified in-memory image);
    // read and cleared here, so every other import (files, callers) keeps the finiteness scan.  Both one-shot
    // permissions are consumed first, also when the image is refused below.
    const bool check_finite = !P.import_skip_finite;
    P.import_skip_finite = false;
    const int allow_kv_in_place_quant = P.import_kv_in_place_quant;
    P.import_kv_in_place_quant = -1;
    // The format is decided once (prefix_image_classify).  A call without the fast prefill's kv_in_place permission
    // (every public call: nothing has written the device for it) is classified - a native image fully checked, a
    // kv_in_place image refused - before any side effect, so a refusal keeps the resident sequence and the prompt-end
    // snapshot (no clear_prompt_end, no guarded failure, no reset_sequence).  An exception there (the checks allocate)
    // becomes err outside guarded.  Only the fast prefill's own kv_in_place call (the DLL may already have written the
    // device) is classified inside guarded(), its cleanup after a refusal unchanged.
    const bool fast_in_place = allow_kv_in_place_quant >= 0;
    PrefixImageFormatInfo fmt;
    int64_t native_n=0;
    bool native_ignored=false;
    if(!fast_in_place) {
        try {
            if(!prefix_image_classify(image,fmt,err))return false;
            if(fmt.format==PrefixImageFormat::KvInPlace) {
                err="prefix import: kv_in_place image is only accepted from an in-flight fast prefill call";
                return false;
            }
            if(fmt.native()) {
                native_n=native_import_precheck(P,image,fmt,check_finite,&native_ignored,err);
                if(native_n<1)return false;
            }
        } catch(const std::exception& e) {
            try { err=std::string("prefix import: ")+e.what(); } catch(...) { err.clear(); }
            return false;
        } catch(...) {
            try { err="prefix import: unknown exception in the image check"; } catch(...) { err.clear(); }
            return false;
        }
    }
    clear_prompt_end();
    return guarded(*p_,err,[&]() -> bool {
        P.reset_sequence(false);
        if(P.unusable(err) || P.needs_reset){if(err.empty())err="engine needs reset";return false;}
        // once a copy from `image` is queued, every return (a failed ECK, a size refusal, an exception unwinding
        // through guarded) first drains P.s - the ring pieces and the re-quantize staging are on it - so the caller may
        // free the image as soon as this returns.
        struct ImportDrain {
            cudaStream_t stream = nullptr;
            bool synced = false;
            ~ImportDrain() noexcept {
                if (!synced && stream) { (void)cudaStreamSynchronize(stream); (void)cudaGetLastError(); }
            }
        } drain{P.s, false};
        if(fast_in_place) {
            if(!prefix_image_classify(image,fmt,err))return false;
            if(fmt.native()) {
                native_n=native_import_precheck(P,image,fmt,check_finite,&native_ignored,err);
                if(native_n<1)return false;
            }
        }
        const bool native=fmt.native();
        bool ignored_nextn=native_ignored;
        const bool kv_in_place = fmt.format == PrefixImageFormat::KvInPlace;
        if (kv_in_place && allow_kv_in_place_quant < 0) {
            err = "prefix import: kv_in_place image is only accepted from an in-flight fast prefill call";
            return false;
        }
        if (kv_in_place && !fast_kv_in_place_import_three_way(allow_kv_in_place_quant,
                                                              image.find_meta(kFastKvInPlaceQuantMeta), P.kvq_mode)) {
            err = "prefix import: kv_in_place image quant mode does not match engine kv_cache_quant";
            return false;
        }
        const int64_t n = native ? native_n : kv_in_place
            ? fastpf::check_kv_in_place_layout(image, engine_prefix_layout(P), P.opt.context, &ignored_nextn, err, check_finite)
            : prefix_image_check_layout(image, engine_prefix_layout(P), P.opt.context, &ignored_nextn, err, check_finite);
        if(n<1)return false;
        const int64_t R=std::min<int64_t>(kPrefixRawRows,n);
        if(!P.el_update(n,2,err))return false;           // W14 elastic cache (opt-in): latent rows 0..n are written
        // W239 build 5 Part 3 bit 2 (opt-in): arrays of 1 MiB and more through the pinned staging ring (stage_buf +
        // copier, the ring protocol of moe_block) in min(pool_blob, 4 MiB) pieces on P.s: no new VRAM / pinned memory.
        // reset_sequence above drained the stager and every stream, so nothing else uses the ring meanwhile; the
        // stream sync at the end lands every piece before the image is released.  Else the direct pageable copy.
        const bool can_stage=(P.fast_opt_mask & kFastOptStagedImport) && P.copier && P.stage_bufs > 0 &&
                             P.stage_alloc >= P.stage_bufs && P.pool_blob > 0;
        const size_t chunk_cap=can_stage ? std::min<size_t>(size_t(P.pool_blob),kImportStageChunk) : 0;
        auto h2d=[&](void* dst,const PrefixArray* a,size_t bytes) -> bool {
            if(!a || a->data.size()!=bytes){err="prefix import: size of "+(a?a->name:std::string("?"));return false;}
            if(can_stage && bytes>=kImportStageMin) {
                if(!P.stage_ring_owned()) {                // before the cursor, the events and the copies
                    err="prefix import: the staging ring is not the engine's (fast prefill holds it)";return false;
                }
                const uint8_t* src=a->data.data();
                uint8_t* out=static_cast<uint8_t*>(dst);
                for(size_t off=0;off<bytes;off+=chunk_cap) {
                    const size_t take=std::min(chunk_cap,bytes-off);
                    const int k=P.stage_next;
                    P.stage_next=(P.stage_next+1)%P.stage_bufs;
                    if(P.stage_used[k])ECK(cudaEventSynchronize(P.stage_ev[k]));
                    if(!P.stage_copy(P.stage_buf[k],src+off,take)) {
                        err="prefix import: the staging ring is not the engine's (fast prefill holds it)";return false;
                    }
                    ECK(cudaMemcpyAsync(out+off,P.stage_buf[k],take,cudaMemcpyHostToDevice,P.s));
                    ECK(cudaEventRecord(P.stage_ev[k],P.s));
                    P.stage_used[k]=true;
                }
                return true;
            }
            if(bytes)ECK(cudaMemcpyAsync(dst,a->data.data(),bytes,cudaMemcpyHostToDevice,P.s));
            return true;
        };
        auto mla=[&](DsaCache c,const std::string& p) -> bool {
            if(n>c.cap){err="prefix import: n exceeds the MLA cache";return false;}
            if(!kv_in_place) {
                if(native) {                              // the stored rows byte for byte (precheck: mode, stride, cap)
                    if(c.latent_quant!=P.kvq_mode){err="prefix import: native latent mode of "+p;return false;}
                    if(!h2d(c.latent,image.find(p+"latent"),size_t(n)*size_t(P.lat_row)))return false;
                } else if(P.kvq_mode) {                   // KV quant: F16 image rows -> staged on the device -> quantized
                    const PrefixArray* a=image.find(p+"latent");
                    const size_t row=size_t(kLatent)*sizeof(uint16_t);
                    if(!a || a->data.size()!=size_t(n)*row){err="prefix import: size of "+(a?a->name:std::string("?"));return false;}
                    for(int64_t r0=0;r0<n;r0+=P.kKvqStageRows) {
                        const int64_t rows=std::min<int64_t>(P.kKvqStageRows,n-r0);
                        ECK(cudaMemcpyAsync(P.kvq_stage,a->data.data()+size_t(r0)*row,size_t(rows)*row,cudaMemcpyHostToDevice,P.s));
                        dsa_latent_import_f16(c,P.kvq_stage,r0,rows,P.s);
                        ECK(cudaGetLastError());
                    }
                } else if(!h2d(c.latent,image.find(p+"latent"),size_t(n)*kLatent*sizeof(uint16_t)))return false;
                if(!h2d(c.pooled,image.find(p+"pooled"),size_t(n/kPool)*kIdxDim*sizeof(uint16_t)))return false;
            }
            const PrefixArray* key=image.find(p+"raw_key");const PrefixArray* gate=image.find(p+"raw_gate");
            if(!key || !gate){err="prefix import: raw tail of "+p;return false;}
            for(int64_t i=0;i<R;++i) {
                const size_t row=size_t(dsa_raw_address(c,n-R+i))*kIdxDim,bytes=size_t(kIdxDim)*sizeof(uint16_t);
                ECK(cudaMemcpyAsync(c.key+row,key->data.data()+size_t(i)*bytes,bytes,cudaMemcpyHostToDevice,P.s));
                ECK(cudaMemcpyAsync(c.gate+row,gate->data.data()+size_t(i)*bytes,bytes,cudaMemcpyHostToDevice,P.s));
            }
            return true;
        };
        for(size_t il=0;il<P.L.size();++il) {
            Layer& l=P.L[il];
            if(l.kda) {
                const std::string p="kda/"+std::to_string(il)+"/";
                if(!h2d(l.kda_state,image.find(p+"state"),size_t(kKdaHeads)*kKdaDim*kKdaDim*sizeof(float)))return false;
                const PrefixArray* h=image.find(p+"hist");
                const size_t one=size_t(3)*kKdaInner*sizeof(float);
                if(!h || h->data.size()!=3*one){err="prefix import: "+p+"hist";return false;}
                for(int k=0;k<3;++k)ECK(cudaMemcpyAsync(l.hist[k],h->data.data()+size_t(k)*one,one,cudaMemcpyHostToDevice,P.s));
            } else if(!mla(l.cache,"mla/"+std::to_string(il)+"/"))return false;
        }
        if(P.has_mtp) {
            if(!mla(P.mtp.cache,"mla/"+std::to_string(kPrefixNextN)+"/"))return false;
            if(!h2d(P.hprev,image.find("hprev"),size_t(kEmbd)*sizeof(float)))return false;
        }
        if(const PrefixArray* lg=image.find("logits"))
            if(!h2d(P.logits,lg,size_t(kVocab)*sizeof(float)))return false;
        ECK(cudaStreamSynchronize(P.s));
        drain.synced=true;
        P.pos=n;P.mpos=P.has_mtp?n:0;P.n_pend=0;P.pend_tok[0]=P.pend_tok[1]=-1;
        if(ignored_nextn)std::fprintf(stderr,"glm engine: prefix import ignored the image's NextN state (NextN not loaded)\n");
        return P.state_hash_final(err);
    });
}
bool Engine::export_prefix(PrefixImage& image, std::string& err) {
    if (fast_entry_refused(p_.get(), &err)) return false;  // no drain proof: before any side effect
    return export_prefix(image, err, PrefixExportOptions{});
}
bool Engine::export_prefix(PrefixImage& image, std::string& err, const PrefixExportOptions& opt) {
    if (fast_entry_refused(p_.get(), &err)) return false;  // no drain proof: before any side effect
    Impl& P=*p_;
    image=PrefixImage{};
    // the stored rows of a q8 / q4 latent cache as they are (an fp16 engine ignores the option: no change)
    const bool native=opt.native_kv && P.kvq_mode!=0;
    if(P.vision_sequence || P.pos<1 || P.n_pend!=0 || (P.has_mtp && P.mpos!=P.pos)) {
        err="prefix export needs a text prompt boundary (pos >= 1, no pending NextN rows, mpos == pos)";return false;
    }
    if(!P.broken.empty() || P.needs_reset){err="prefix export: engine needs reset";return false;}
    const int64_t n=P.pos,R=std::min<int64_t>(kPrefixRawRows,n);
    // GLMNEXT-32: guarantee any queued D2H copies on P.s are drained before `image` can be cleared/destroyed on error
    // or std::bad_alloc (prevents async DMA writes into freed host buffers).
    struct ExportDrain {
        cudaStream_t stream = nullptr;
        bool synced = false;
        ~ExportDrain() noexcept {
            if (!synced && stream) { (void)cudaStreamSynchronize(stream); (void)cudaGetLastError(); }
        }
    } drain{P.s, false};
    try {
    auto fail_clear=[&]() -> bool {
        if(!drain.synced && P.s){(void)cudaStreamSynchronize(P.s);(void)cudaGetLastError();drain.synced=true;}
        image=PrefixImage{};
        return false;
    };
    auto d2h=[&](PrefixArray& a,const void* src) -> bool {
        if(!a.data.empty())ECK(cudaMemcpyAsync(a.data.data(),src,a.data.size(),cudaMemcpyDeviceToHost,P.s));
        return true;
    };
    auto mla=[&](const DsaCache& c,int layer) -> bool {
        const std::string p="mla/"+std::to_string(layer)+"/";
        if(native) {                                      // one D2H of the stored rows (no kernel, no staging)
            if(n>c.cap || c.latent_quant!=P.kvq_mode || !c.latent){err="prefix export: native latent of "+p+" unsuitable";return false;}
            if(!d2h(image.put(p+"latent","u8",{n,P.lat_row},false),c.latent))return false;
        } else if(P.kvq_mode) {                           // KV quant: dequantized to the standard F16 image rows
            PrefixArray& a=image.put(p+"latent","f16",{n,kLatent},false);
            const size_t row=size_t(kLatent)*sizeof(uint16_t);
            for(int64_t r0=0;r0<n;r0+=P.kKvqStageRows) {
                const int64_t rows=std::min<int64_t>(P.kKvqStageRows,n-r0);
                dsa_latent_export_f16(c,P.kvq_stage,r0,rows,P.s);
                ECK(cudaGetLastError());
                ECK(cudaMemcpyAsync(a.data.data()+size_t(r0)*row,P.kvq_stage,size_t(rows)*row,cudaMemcpyDeviceToHost,P.s));
            }
        } else if(!d2h(image.put(p+"latent","f16",{n,kLatent},false),c.latent))return false;
        if(!d2h(image.put(p+"pooled","f16",{n/kPool,kIdxDim},false),c.pooled))return false;
        PrefixArray& key=image.put(p+"raw_key","f16",{R,kIdxDim},false);
        PrefixArray& gate=image.put(p+"raw_gate","f16",{R,kIdxDim},false);
        for(int64_t i=0;i<R;++i) {
            const size_t row=size_t(dsa_raw_address(c,n-R+i))*kIdxDim,bytes=size_t(kIdxDim)*sizeof(uint16_t);
            ECK(cudaMemcpyAsync(key.data.data()+size_t(i)*bytes,c.key+row,bytes,cudaMemcpyDeviceToHost,P.s));
            ECK(cudaMemcpyAsync(gate.data.data()+size_t(i)*bytes,c.gate+row,bytes,cudaMemcpyDeviceToHost,P.s));
        }
        return true;
    };
    image.arrays.reserve(P.L.size()*4+8);   // put() returns references: no reallocation while copies are queued
    for(size_t il=0;il<P.L.size();++il) {
        const Layer& l=P.L[il];
        if(l.kda) {
            const std::string p="kda/"+std::to_string(il)+"/";
            if(!d2h(image.put(p+"state","f32",{kKdaHeads,kKdaDim,kKdaDim},false),l.kda_state))return fail_clear();
            PrefixArray& h=image.put(p+"hist","f32",{3,3,kKdaInner},false);
            const size_t one=size_t(3)*kKdaInner*sizeof(float);
            for(int k=0;k<3;++k) {
                if(cudaMemcpyAsync(h.data.data()+size_t(k)*one,l.hist[k],one,cudaMemcpyDeviceToHost,P.s)!=cudaSuccess) {
                    err=cudaGetErrorString(cudaGetLastError());return fail_clear();
                }
            }
        } else if(!mla(l.cache,int(il))) return fail_clear();
    }
    if(P.has_mtp) {
        if(!mla(P.mtp.cache,kPrefixNextN)) return fail_clear();
        if(!d2h(image.put("hprev","f32",{kEmbd},false),P.hprev)) return fail_clear();
    }
    if(!d2h(image.put("logits","f32",{kVocab},false),P.logits)) return fail_clear();
    if(cudaStreamSynchronize(P.s)!=cudaSuccess){err=cudaGetErrorString(cudaGetLastError());drain.synced=true;image=PrefixImage{};return false;}
    drain.synced=true;
    int64_t raw_cap=0;
    for(const Layer& l:P.L)if(!l.kda){raw_cap=dsa_raw_capacity(l.cache);break;}
    image.meta={{"position",std::to_string(n)},{"mpos",P.has_mtp?std::to_string(n):"0"},{"nextn",P.has_mtp?"1":"0"},
                {"raw_rows",std::to_string(R)},{"raw_begin",std::to_string(n-R)},{"producer","strata-glm-prod-export"},
                {"layout","prod-v1"},{"dsa_raw_capacity",std::to_string(raw_cap)}};
    if(native) {                                          // the three native keys (fp16 / F16 images: none)
        image.meta.emplace_back(kPrefixMetaKvQuant,kvq::name(P.kvq_mode));
        image.meta.emplace_back(kPrefixMetaLatentRowBytes,std::to_string(P.lat_row));
        image.meta.emplace_back(kPrefixMetaLatentFormat,kvq::latent_format(P.kvq_mode));
    }
    return true;
    } catch(const std::bad_alloc&) {
        if(!drain.synced && P.s){(void)cudaStreamSynchronize(P.s);(void)cudaGetLastError();drain.synced=true;}
        image=PrefixImage{};
        err="prefix export: host_alloc";
        return false;
    }
}
static PrefixLayout engine_prefix_layout(const Engine::Impl& P) {
    PrefixLayout lay;
    for(size_t il=0;il<P.L.size();++il)(P.L[il].kda?lay.kda:lay.mla).push_back(int(il));
    lay.nextn=P.has_mtp;
    lay.kda_heads=kKdaHeads;lay.kda_dim=kKdaDim;lay.kda_inner=kKdaInner;lay.latent=kLatent;lay.idx=kIdxDim;
    lay.embd=kEmbd;lay.vocab=kVocab;
    lay.kv_quant=P.kvq_mode;lay.latent_row_bytes=P.lat_row;   // a native image only in its own mode
    return lay;
}

// ---- GLMNEXT-26 gamma0 (opt-in, EngineOptions::fast_prefill): a text prompt from position 0 through the fast prefill DLL.
// Additive: nothing else calls these; OFF refuses at the first test without printing.  DESIGN sec.3.3 / 3.5 (w160), the
// order and the refusals in fast_lend_plan.hpp; the DLL call on the DLL thread (Impl::fast_worker).
bool Engine::fast_prefill(const int32_t* ids, int n, std::vector<float>& logits, StepStats* stats, std::string& err,
                          const std::atomic<bool>* stop, FastPrefillInfo* info_out) {
    return fast_prefill_run(ids, n, nullptr, logits, stats, err, stop, info_out);
}
// GLMNEXT-85 Option B1 (opt-in): the same body with the image rows handed to the DLL's _img_v1 entry.
bool Engine::fast_prefill_images(const int32_t* ids, int n, const ImageEmbeddings& images, std::vector<float>& logits,
                                 StepStats* stats, std::string& err, const std::atomic<bool>* stop, FastPrefillInfo* info_out) {
    return fast_prefill_run(ids, n, &images, logits, stats, err, stop, info_out);
}
bool Engine::fast_prefill_images_ready(std::string* why) const {
    const Impl& P = *p_;
    const char* r = !P.fast_on ? "off" : !P.fast_api.has_img_v1() ? "no_img_v1" : P.opt.fast_prefill.api != 2 ? "img_v1_api" :
                    !P.opt.mtp_images ? "image_mtp_off" : "";
    if (why) *why = r;
    return !*r;
}
// images == nullptr: Engine::fast_prefill, unchanged.  images != nullptr (GLMNEXT-85 B1): the additions marked B1 -
// the refusals before anything changes, the _img_v1 entry instead of v2, vision_sequence after the import, the INFO keys.
bool Engine::fast_prefill_run(const int32_t* ids, int n, const ImageEmbeddings* images, std::vector<float>& logits,
                              StepStats* stats, std::string& err, const std::atomic<bool>* stop, FastPrefillInfo* info_out) {
    Impl& P = *p_;
    using Clock = std::chrono::steady_clock;
    const auto t_begin = Clock::now();
    auto ms_since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    FastPrefillInfo info;
    info.free_before = P.fast_free_before;
    info.free_after_open = P.fast_free_after_open;
    auto finish = [&](bool ok, const char* route, const std::string& reason, const std::string& detail) -> bool {
        info.route = route;
        info.reason = ok ? std::string() : reason;
        info.warm_fix = P.warm_fix ? 1 : 0;               // W157
        info.mtp_stale = P.mtp_stale;
        if (!ok) err = !detail.empty() ? detail : "fast prefill: " + reason;
        // GLMNEXT-83 WP2 (design sec.3.4.2): a closed-vocabulary token on failure only ("" when imported / cancelled);
        // the raw text goes to the engine log only (stderr), never into info.detail
        const std::string route_s = route;
        if (!ok && (route_s == "failed" || route_s == "refused" || route_s == "broken")) {
            info.detail = fast_detail_token(reason, detail);
            if (P.fast_on) std::fprintf(stderr, "%s\n", fast_fallback_line(route_s, reason, info.detail, detail).c_str());
        } else {
            info.detail.clear();
        }
        if (stats) { *stats = StepStats{}; stats->ms = ms_since(t_begin); }
        if (P.fast_opt_mask) return ok;                   // W239 Part 3: reported below, after the buffers went back
        if (info_out) *info_out = info;
        if (P.fast_on) P.fast_report(info, n);
        return ok;
    };
    // C3 (C1 README sec.9 #3): the same guard as prefill() - the telemetry entry (a no-op without diagnostics; ON refuses
    // transfer_diagnostics at open) and guarded()'s exception rule: an exception that escapes marks the engine broken
    // (the byte cache's metadata may be half-updated, Codex V-3).  in_pass is not set here: import_prefix's own
    // guarded() stays the outer pass, as it was.  C1 README sec.9 #2: every route but "refused" (nothing changed) and
    // "fast" ends like a failed prefill - needs_reset + failure_invalidate, so the caller's reset() (Sequence's
    // reset_sequence: clear_prompt_end, then the invalidating reset_sequence(true)) runs before the current prefill.
    telemetry::PublicGuard strata_api_(p_->diag, images ? telemetry::Api::Images : telemetry::Api::Prefill);
    bool body_ok = false;
    auto body = [&]() -> bool {
    if (images) {
        info.vision_full = 1;
        info.image_rows = images->positions.size();
    }
    if (!P.fast_on) return finish(false, "refused", "off", "fast prefill is off (EngineOptions::fast_prefill.dll_path)");
    const FastPrefillOptions& fo = P.opt.fast_prefill;
    std::string why;
    // ---- refusals before anything changes (the caller may take prefill())
    if (P.unusable(why)) return finish(false, "refused", "engine_unusable", why);
    if (P.needs_reset || P.in_pass) return finish(false, "refused", "needs_reset", "glm engine: an earlier pass failed; reset() first");
    if (P.fast_lent) return finish(false, "refused", "span_lent", "");
    if (P.fast_no_proof()) return finish(false, "refused", "quarantined", "");   // the frame below may still be the DLL's
    if (!ids || n < 1 || int64_t(n) > P.opt.context || n > kFastMaxTotal) return finish(false, "refused", "prompt_length", "");
    // The records the DLL gets by pointer live in the engine (fast_call_guard.hpp), never on this stack: a call without a
    // drain proof leaves them with everything else the DLL may still use.  Cleared here; the sink goes at this call's end
    // unless the call left no proof (frame_scrub).
    FastCallFrame& F = P.fast_call;
    F.begin();
    struct FrameScrub {
        Impl& p;
        ~FrameScrub() {
            if (p.fast_no_proof()) return;                // the DLL may still read all of it
            p.fast_call.sink.reset();
            p.fast_call.release_image();
        }
    } frame_scrub{P};
    PrefixImageRows& image_rows = F.image_rows;           // B1: the DLL's view of the frame's copy of *images
    if (images) {                                         // B1: refusals before anything changes (the caller falls back)
        if (!fast_prefill_images_ready(&why)) return finish(false, "refused", why, "");
        if (!fast_image_rows_check(images->positions.data(), images->positions.size(), images->rows.data(),
                                   images->rows.size(), n, why))
            return finish(false, "refused", why, "");
        // the positions and rows are copied into the frame: a call without a drain proof may leave a DLL transfer of
        // them in flight after the caller freed its vectors
        if (!F.hold_image(images->positions.data(), images->positions.size(), images->rows.data(), images->rows.size()))
            return finish(false, "refused", "frame", "fast prefill frame: the image rows could not be copied");
    }
    if (stop && stop->load()) return finish(false, "cancelled", "stop", "cancelled");
    const bool allow_chunk_iq = fo.api == 2 && fo.faces == 1 && P.fast_api.has_chunk_iq();
    const bool allow_kv_in_place = P.fast_kv_in_place_active();
    FastPrefillPassPlan plan;
    try { plan = fo.planner->plan_for(n, P.fast_usable0, allow_chunk_iq, fo.max_passes, allow_kv_in_place); }
    catch (const std::exception& e) { return finish(false, "refused", "planner_threw", std::string("fast prefill planner: ") + e.what()); }
    if (!fast_check_plan(plan, n, fo, P.fast_usable0, why)) return finish(false, "refused", why, "");
    if (plan.iq_chunk != 0 && !allow_chunk_iq) return finish(false, "refused", "chunk_iq_unsupported", "");
    if (plan.kv_in_place && !allow_kv_in_place) return finish(false, "refused", "kv_in_place_unsupported", "");
    std::array<PrefixKvLayer, kFastKvInPlaceLayers>& kv_layers = F.kv_layers;
    PrefixKvInPlace& kv_in_place_arg = F.kv;
    int sent_kv_in_place_quant = -1;
    if (plan.kv_in_place) {
        size_t idx = 0;
        const int64_t need_cap = int64_t(fast_align_up(uint64_t(n), 4));
        // each latent / pooled base is device memory of the DLL's device (fast_kv_in_place_device_ok); a failed query
        // refuses too, and its error is cleared so it cannot surface in a later call
        const int kv_dev = P.fast_dev;
        bool kv_off_device = false;
        auto on_kv_device = [kv_dev](const void* p) -> bool {
            cudaPointerAttributes a{};
            const cudaError_t e = cudaPointerGetAttributes(&a, p);
            if (e != cudaSuccess) (void) cudaGetLastError();
            return fast_kv_in_place_device_ok(e == cudaSuccess, a.type == cudaMemoryTypeDevice, a.device, kv_dev);
        };
        auto push_layer = [&](int32_t layer_id, const DsaCache& c) -> bool {
            if (idx >= kFastKvInPlaceLayers || !c.latent || !c.pooled || c.cap < need_cap || c.latent_quant != P.kvq_mode ||
                (reinterpret_cast<uintptr_t>(c.latent) % kFastAlign) != 0 ||
                (reinterpret_cast<uintptr_t>(c.pooled) % kFastAlign) != 0) {
                return false;
            }
            if (!on_kv_device(c.latent) || !on_kv_device(c.pooled)) {
                kv_off_device = true;
                return false;
            }
            kv_layers[idx++] = PrefixKvLayer{layer_id, int32_t(c.cap), c.latent, c.pooled};
            return true;
        };
        auto kv_refused = [&](const char* layout_detail) {
            return kv_off_device
                ? finish(false, "refused", "kv_in_place_device", "fast prefill: an MLA cache is not device memory of the fast prefill device")
                : finish(false, "refused", "kv_in_place_layout", layout_detail);
        };
        for (size_t il = 0; il < P.L.size(); ++il) {
            if (!P.L[il].kda && !push_layer(int32_t(il), P.L[il].cache))
                return kv_refused("fast prefill: trunk MLA cache unsuitable for kv_in_place");
        }
        if (!P.has_mtp || !push_layer(kPrefixNextN, P.mtp.cache) || idx != kFastKvInPlaceLayers)
            return kv_refused("fast prefill: expected 12 MLA layers (11 trunk + NextN) for kv_in_place");
        kv_in_place_arg = fast_make_kv_in_place_arg(P.kvq_mode, kv_layers.data());
        if (kv_in_place_arg.struct_size != sizeof(PrefixKvInPlace))
            return finish(false, "refused", "kv_in_place_unsupported", "fast prefill: unsupported kv_cache_quant mode for kv_in_place");
        sent_kv_in_place_quant = P.kvq_mode;
    }
    info.passes = int(plan.passes.size());
    info.iq_chunk = plan.iq_chunk;
    info.kv_in_place = plan.kv_in_place;
    info.tier = plan.tier;
    try {                                                 // the DLL's tokens and passes, in the frame
        F.ids.assign(ids, ids + n);
        F.passes.assign(plan.passes.begin(), plan.passes.end());
    } catch (const std::exception& e) {
        return finish(false, "refused", "frame", std::string("fast prefill frame: ") + e.what());
    }
    std::string& program = F.program;
    std::string& report = F.report;
    try {                                                 // the per-request program (model.tsv) and the DLL's report
        const std::string stem = "fp-" + std::to_string(fast_process_id()) + "-" + std::to_string(++P.fast_seq);
        const std::filesystem::path dir(fo.report_dir);
        program = (dir / (stem + "-model.tsv")).string();
        report = (dir / (stem + "-report.json")).string();
        if (!fo.planner->write_program(program, plan, why)) return finish(false, "refused", "program", "fast prefill program: " + why);
    } catch (const std::exception& e) {
        return finish(false, "refused", "program", std::string("fast prefill program: ") + e.what());
    }
    std::unique_ptr<FastPrefillSink>& sink = F.sink;      // emit's user, in the frame
    // W239 Part 3 bit 0: the pooled, unzeroed image arrays (the sink gives them back if it never hands out an image)
    const bool pooled = (P.fast_opt_mask & kFastOptPool) &&
                        static_cast<bool>(plan.kv_in_place ? fo.make_sink_kv_in_place_pooled : fo.make_sink_pooled);
    try {
        if (plan.kv_in_place) {
            sink = pooled ? fo.make_sink_kv_in_place_pooled(ids, n, &P.fast_img_pool, true)
                          : fo.make_sink_kv_in_place(ids, n);
        } else {
            sink = pooled ? fo.make_sink_pooled(ids, n, &P.fast_img_pool, true) : fo.make_sink(ids, n);
        }
    }
    catch (const std::exception& e) { why = e.what(); }
    if (!sink) return finish(false, "refused", "sink", "fast prefill: no sink (" + why + ")");
    if (plan.kv_in_place) sink->set_kv_in_place_quant(sent_kv_in_place_quant);   // written into the image (3-way check)
    if (!P.fast_guard(why)) return finish(false, "refused", "guard", why);   // a fresh deadline for this call
    size_t free_b = 0, total_b = 0;
    {
        FastDeviceScope on5090(P.fast_dev);
        const cudaError_t m = on5090.ok ? cudaMemGetInfo(&free_b, &total_b) : cudaErrorInvalidDevice;
        if (m != cudaSuccess) { (void) cudaGetLastError(); return finish(false, "refused", "meminfo", ""); }
    }
    info.free_before_call = free_b;                       // the reserve check's value; the DLL thread's replaces it
    // ---- prefix DLL v3.3 (opt-in; fast_v33_flags 0 by default: the v3.2 entries below as before).  The call's options
    // are built and checked here, before the lend changes anything: an IQ stage that cannot be set up (its state's
    // allocation, a slot, the stage check) drops IQ_RING for this call only; options that do not pass refuse the call.
    FastV33CallIn v33_in;
    v33_in.flags = P.fast_v33_flags;
    v33_in.weight_generation = P.fast_weight_generation;
    v33_in.images = images ? &image_rows : nullptr;
    v33_in.kv = plan.kv_in_place ? &kv_in_place_arg : nullptr;
    v33_in.owner = P.fast_stage_owner.get();
    v33_in.staging = P.fast_staging;
    v33_in.staging_bytes = P.fast_staging_bytes;
    v33_in.stage_bufs = P.stage_bufs;
    v33_in.stage_alloc = P.stage_alloc;
    v33_in.slots = P.fast_v33_slots;
    v33_in.cell_bytes = P.pool_blob;
    v33_in.need = P.fast_iq_need;
    v33_in.pool = P.copier.get();
    v33_in.pool_copy = [](void* pool, void* d, const void* src, uint64_t bytes) {
        static_cast<CopyPool*>(pool)->copy(d, src, size_t(bytes));
    };
    const FastV33CallOut v33c = fast_v33_preflight(
        v33_in, [&P](int k) noexcept -> void* { return k >= 0 && k < Impl::kStage ? P.stage_buf[k] : nullptr; }, F.iq,
        F.v33, []() noexcept { return new (std::nothrow) FastIqCallState; });
    if (*v33c.refused) return finish(false, "refused", "v33_options", std::string("fast prefill v3.3: ") + v33c.refused);
    if (*v33c.dropped) std::fprintf(stderr, "WARN fast_prefill: IQ_RING off for this call (%s)\n", v33c.dropped);
    const uint32_t v33 = v33c.flags;
    // ---- lend: el_update(n, 0), drain, pf_clear, (IQ_RING: the staging token), segment 0 cut at keep.  From the lend
    // on, call_guard gives the span back on an exit before the dispatch (or after a proven call) and quarantines a
    // dispatched call that has no proof, whatever its features; stage_lease does the same for the staging token.
    FastStageLease stage_lease(P.fast_stage_owner.get());
    struct CallOps {
        Impl& p;
        bool give_back() noexcept {                       // as a call that never reached the DLL: fast_return(proof)
            try {
                std::string w;
                FastDeviceScope on5090(p.fast_dev);
                return p.fast_return(true, w);
            } catch (...) {
                p.needs_reset = true;
                try { if (p.broken.empty()) p.broken = "fast prefill return: threw"; } catch (...) {}
                return false;
            }
        }
        void quarantine() noexcept { p.fast_quarantine_mark(); }
    } call_ops{P};
    FastCallGuard<CallOps> call_guard(call_ops);
    PrefixBorrow& borrow = F.borrow;
    // ---- the DLL call's two closures, built before the lend: from the cut to the dispatch nothing allocates (a
    // failure here refuses the call with nothing lent; the closures read borrow / done through the frame)
    PrefixCompletion& done = F.done;
    int rc = -1;
    bool called = false;
    std::string dll_err;
    size_t fb = 0, fa = 0, tb = 0;
    double dll_ms = 0;
    const FastRunBorrowedFn run = fo.api == 2 ? P.fast_api.run_borrowed_v2 : P.fast_api.run_borrowed_v1;
    const FastRunBorrowedImgFn run_img = images ? P.fast_api.run_borrowed_img_v1 : nullptr;   // B1
    const FastRunBorrowedV3Fn run_v3 = (!images && plan.kv_in_place) ? P.fast_api.run_borrowed_v3 : nullptr;
    const FastRunBorrowedImgV2Fn run_img_v2 = (images && plan.kv_in_place) ? P.fast_api.run_borrowed_img_v2 : nullptr;
    const PrefixImageRows* const img_arg = images ? &image_rows : nullptr;
    const PrefixKvInPlace* const kv_arg = plan.kv_in_place ? &kv_in_place_arg : nullptr;
    const FastRunBorrowedV33Fn run_v33 = v33 ? P.fast_api.run_borrowed_v33 : nullptr;
    const FastRunOptions33* const v33_arg = &F.v33;
    const FastPiErrorFn pi_error = P.fast_api.pi_error;
    const int dev = P.fast_dev;
    void* const handle = P.fast_handle;
    const char* const pack = P.fast_pack.c_str();
    const char* const program_c = program.c_str();
    const char* const report_c = report.c_str();
    const int32_t* const tokens = F.ids.data();
    const int* const pass_data = F.passes.data();
    const int pass_count = int(F.passes.size());
    FastPrefillSink* const user = sink.get();
    volatile uint32_t* const cell = &P.fast_stop_cell;
    std::function<void()> job, tick;
    try {
        job = [&] {
            if (cudaSetDevice(dev) != cudaSuccess) { (void) cudaGetLastError(); dll_err = "cudaSetDevice on the DLL thread"; return; }
            if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) { (void) cudaGetLastError(); fb = 0; }
            called = true;
            const auto t0 = Clock::now();
            rc = run_v33    ? run_v33(handle, program_c, pack, tokens, n, pass_data, pass_count, report_c,
                                      &fast_prefill_emit, user, &borrow, &done, v33_arg)
               : run_img_v2 ? run_img_v2(handle, program_c, pack, tokens, n, pass_data, pass_count, report_c,
                                         &fast_prefill_emit, user, &borrow, &done, img_arg, kv_arg)
               : run_v3     ? run_v3(handle, program_c, pack, tokens, n, pass_data, pass_count, report_c,
                                     &fast_prefill_emit, user, &borrow, &done, kv_arg)
               : run_img    ? run_img(handle, program_c, pack, tokens, n, pass_data, pass_count, report_c,
                                      &fast_prefill_emit, user, &borrow, &done, img_arg)
                            : run(handle, program_c, pack, tokens, n, pass_data, pass_count, report_c,
                                  &fast_prefill_emit, user, &borrow, &done);
            dll_ms = ms_since(t0);
            if (rc != 0) { const char* m = pi_error(); dll_err = m ? m : ""; }   // pi::error: this thread's
            if (cudaMemGetInfo(&fa, &tb) != cudaSuccess) { (void) cudaGetLastError(); fa = 0; }
        };
        tick = [&] { if (stop && stop->load(std::memory_order_relaxed)) *cell = 1u; };
    } catch (const std::exception& e) {
        return finish(false, "refused", "dispatch", std::string("fast prefill dispatch: ") + e.what());
    }
    FastLendStep step = FastLendStep::Refused;
    try {
        FastDeviceScope on5090(P.fast_dev);
        step = P.fast_lend(n, fast_plan_need(plan), free_b, borrow, why, (v33 & kFastFeatIqRing) ? &stage_lease : nullptr);
    } catch (const std::exception& e) {                   // the allocator's metadata may be half-updated (Codex V-3)
        if (P.broken.empty()) P.broken = std::string("fast prefill lend: ") + e.what();
        P.needs_reset = true;
        return finish(false, "broken", "lend_threw", P.broken);
    }
    if (step == FastLendStep::Refused) return finish(false, "refused", why, "");
    if (step == FastLendStep::Failed) { P.reset_sequence(false); return finish(false, "failed", why, "fast prefill lend: " + why); }
    // ---- FAST-CUT-TO-DISPATCH (begin): no allocation from here to the dispatch (the closures exist already, the
    // worker call posts a pointer to them); the host test scans this region
    call_guard.lent();
    info.lend_bytes = borrow.bytes;
    // ---- the DLL on its thread; meanwhile this thread copies *stop into the STOP cell every 2 ms
    P.fast_stop_cell = 0;
    P.last_row = -1;                                      // the sequence is replaced or reset below
    stage_lease.enter_call();                             // from here an exit without a proof keeps the trio ...
    call_guard.dispatched();                              // ... and everything else the DLL was given (any feature)
    P.fast_worker->call(job, tick);
    // ---- FAST-CUT-TO-DISPATCH (end)
    if (fb) info.free_before_call = fb;
    info.free_after_call = fa;
    info.dll_ms = dll_ms;
    // ---- return: the drain proof gives segment 0 back and re-warms it; without it the engine is broken
    // not called: nothing was enqueued.  The v3.3 entry also needs its worker threads joined and no CUDA error.
    const bool proof = !called || (v33 ? fast_completion_proof_v33(done, borrow.epoch) : fast_completion_proof(done, borrow.epoch));
    stage_lease.note_proof(proof);
    call_guard.proof(proof);                              // no proof: quarantined now, even if fast_return throws
    bool returned = false;
    P.warm_evicted = 0;                                   // W157: this return's warm only (the INFO's warm_evicted)
    const auto t_warm = Clock::now();
    try {
        FastDeviceScope on5090(P.fast_dev);
        returned = P.fast_return(proof, why);
    } catch (const std::exception& e) {
        if (P.broken.empty()) P.broken = std::string("fast prefill return: ") + e.what();
        P.needs_reset = true;
        why = "return_threw";
    }
    call_guard.returned();                                // fast_return ran: the guard has nothing left to do
    info.warm_ms = ms_since(t_warm);
    info.warm_evicted = P.warm_evicted;                   // W157: set by this return's warm (0 when it did not run)
    (void) stage_lease.settle();                          // the trio back to the engine before import_prefix uses it
    if (!returned) return finish(false, "broken", why, P.broken.empty() ? std::string("fast prefill: span not returned") : P.broken);
    if (!called || rc != 0) {
        const bool cancelled = stop && stop->load();       // STOP reached the cell (PREFIX_LEASE_STOP) or came meanwhile
        P.reset_sequence(false);
        if (cancelled) return finish(false, "cancelled", "stop", "cancelled");
        return finish(false, "failed", "dll_rc_" + std::to_string(rc), "fast prefill DLL: rc " + std::to_string(rc) + ": " + dll_err);
    }
    // ---- the image: convert, check against this prompt, import
    PrefixImage img;
    struct ImgRecycle {                                   // W239 Part 3 bit 0: the image's buffers back to the pool
        Impl& p;
        PrefixImage& img;
        bool on;
        ~ImgRecycle() { if (on) p.fast_img_pool.recycle(img); }
    } img_recycle{P, img, pooled};
    bool converted = false;
    const auto t_conv = Clock::now();
    try { converted = sink->finish(img, why); }
    catch (const std::exception& e) { why = e.what(); converted = false; }
    info.convert_ms = ms_since(t_conv);
    const bool sink_verified_finite = sink->verified_finite();   // W239 Part 3 bit 1 (FastSinkC2: true)
    sink.reset();
    const PrefixArray* lg = converted ? img.find("logits") : nullptr;
    if (converted && img.get("position") != std::to_string(n)) { converted = false; why = "image position is not the prompt's length"; }
    if (converted && img.get("tokens_sha256") != prefix_tokens_sha256(ids, size_t(n))) { converted = false; why = "image tokens_sha256 is not the prompt's"; }
    if (converted && (!lg || lg->dtype != "f32" || lg->data.size() != size_t(kVocab) * sizeof(float))) { converted = false; why = "image logits"; }
    if (!converted) { P.reset_sequence(false); return finish(false, "failed", "convert", "fast prefill convert: " + why); }
    std::string ierr;
    const auto t_imp = Clock::now();
    // W239 Part 3 bit 1: this import only skips the second finiteness scan, when the sink verified every element
    P.import_skip_finite = (P.fast_opt_mask & kFastOptSkipFinite) && sink_verified_finite;
    P.import_kv_in_place_quant = info.kv_in_place ? sent_kv_in_place_quant : -1;
    const bool imported = import_prefix(img, ierr);
    P.import_skip_finite = false;
    P.import_kv_in_place_quant = -1;
    info.import_ms = ms_since(t_imp);
    if (!imported) {
        // import_prefix's guarded() set needs_reset; position 0 hides any row it wrote (reset_sequence: E:4363-4365)
        if (P.broken.empty() && !P.cleanup_error) P.reset_sequence(false);
        return finish(false, "failed", "import", "fast prefill import: " + ierr);
    }
    logits.resize(size_t(kVocab));
    std::memcpy(logits.data(), lg->data.data(), lg->data.size());
    if (images) {                                         // B1: import_prefix's reset cleared it; an image sequence now
        P.vision_sequence = true;
        if (P.has_mtp) P.mtp_image_rows += uint64_t(images->positions.size());   // GLMNEXT-52's counter (the DLL's rows)
    }
    P.last_row = -1;
    return finish(true, "fast", "", "");
    };
    try {
        body_ok = body();
    } catch (const std::exception& e) {
        if (P.broken.empty()) P.broken = std::string("fast prefill: ") + e.what();
        body_ok = false;
        try { (void) finish(false, "broken", "threw", "glm engine: " + P.broken); } catch (...) {}
    } catch (...) {
        if (P.broken.empty()) P.broken = "fast prefill: unknown exception";
        body_ok = false;
        try { (void) finish(false, "broken", "threw", "glm engine: " + P.broken); } catch (...) {}
    }
    if (!body_ok && info.route != "refused") { P.needs_reset = true; P.failure_invalidate = true; }
    if (P.fast_opt_mask) {                                // W239 Part 3 (W238 M5): the pool's size once body's buffers
        info.opt_mask = P.fast_opt_mask;                  // are back (sink and image recycled at body's end)
        info.pool_mib = double(P.fast_img_pool.capacity_bytes()) / double(1u << 20);
        if (info_out) *info_out = info;
        if (P.fast_on) P.fast_report(info, n);
    }
    return strata_api_.result(body_ok);
}

FastPrefillPlan Engine::fast_prefill_plan(int n) const {
    const Impl& P = *p_;
    FastPrefillPlan r;
    r.lend_cap = P.fast_usable0;
    if (!P.fast_on) { r.reason = "off"; return r; }
    const FastPrefillOptions& fo = P.opt.fast_prefill;
    const bool allow_chunk_iq = fo.api == 2 && fo.faces == 1 && P.fast_api.has_chunk_iq();
    const bool allow_kv_in_place = P.fast_kv_in_place_active();
    FastPrefillPassPlan plan;
    try { plan = fo.planner->plan_for(n, P.fast_usable0, allow_chunk_iq, fo.max_passes, allow_kv_in_place); }
    catch (const std::exception& e) { r.reason = std::string("planner_threw: ") + e.what(); return r; }
    std::string why;
    if (!fast_check_plan(plan, n, fo, P.fast_usable0, why)) { r.reason = why; return r; }
    if (plan.iq_chunk != 0 && !allow_chunk_iq) { r.reason = "chunk_iq_unsupported"; return r; }
    if (plan.kv_in_place && !allow_kv_in_place) { r.reason = "kv_in_place_unsupported"; return r; }
    r.ok = true;
    r.need = fast_plan_need(plan);
    r.passes = plan.passes;
    r.iq_chunk = plan.iq_chunk;
    r.kv_in_place = plan.kv_in_place;
    r.tier = plan.tier;
    r.est_s = fast_prefill_estimate_s(n, int(plan.passes.size()), plan.iq_chunk);
    return r;
}

bool Engine::fast_prefill_on() const noexcept { return p_ && p_->fast_on; }

bool Engine::fast_quarantined() const noexcept { return p_ && p_->fast_no_proof(); }

bool Engine::fast_prefill_has_chunk_iq() const noexcept { return p_ && p_->fast_on && p_->fast_api.has_chunk_iq(); }

bool Engine::fast_prefill_has_kv_in_place() const noexcept { return p_ && p_->fast_kv_in_place_active(); }

FastPrefillStatus Engine::fast_prefill_status() const { return p_ ? p_->fast_status : FastPrefillStatus{}; }

bool Engine::step(int32_t token, std::vector<float>& logits, StepStats* stats, std::string& err) {
    if (fast_entry_refused(p_.get(), &err)) return false;  // no drain proof: before any side effect
    telemetry::PublicGuard strata_api_(p_->diag, telemetry::Api::Step);
    return strata_api_.result(forward_impl(&token, 1, logits, stats, err));
}

bool Engine::prefill(const int32_t* tokens, int n, std::vector<float>& logits, StepStats* stats, std::string& err,
                     const std::atomic<bool>* stop, const std::function<void(size_t,size_t)>& progress) {
    if (fast_entry_refused(p_.get(), &err)) return false;  // no drain proof: before any side effect
    telemetry::PublicGuard strata_api_(p_->diag, telemetry::Api::Prefill,
        [&](telemetry::AdmissionGate& gate) noexcept {
            try { p_->transfer_admit(gate, n); } catch (...) { gate.fail(); }
        });
    return strata_api_.result(guarded(*p_,err,[&]{return prefill_impl(tokens,n,nullptr,logits,stats,err,stop,progress);}));
}
bool Engine::prefill_images(const int32_t* tokens, int n, const ImageEmbeddings& images,
                            std::vector<float>& logits, StepStats* stats, std::string& err,
                            const std::atomic<bool>* stop, const std::function<void(size_t,size_t)>& progress) {
    if (fast_entry_refused(p_.get(), &err)) return false;  // no drain proof: before any side effect
    telemetry::PublicGuard strata_api_(p_->diag, telemetry::Api::Images);
    return strata_api_.result(guarded(*p_,err,[&]() -> bool {
    if(p_->opt.layer_major_overlap) {err="layer-major overlap currently admits text only";return false;}
    if (p_->pos != 0) { err="image prefill requires reset() and a complete prompt"; return false; }
    if (images.positions.empty() || images.rows.size()!=images.positions.size()*size_t(kEmbd)) {
        err="invalid image embedding shape"; return false;
    }
    int prev=-1;
    for(int pos:images.positions) {
        if(pos<=prev || pos>=n) {err="image positions must be sorted, unique and inside the prompt";return false;}
        prev=pos;
    }
    for(float v:images.rows) if(!std::isfinite(v)) {err="non-finite image embedding";return false;}
    p_->vision_sequence=true;
    if(!p_->opt.mtp_images) return prefill_impl(tokens,n,&images,logits,stats,err,stop,progress);
    // GLMNEXT-52: report how many NextN rows took an image embedding (expected: images.positions.size()).
    const uint64_t rows0=p_->mtp_image_rows;
    const bool ok=prefill_impl(tokens,n,&images,logits,stats,err,stop,progress);
    std::fprintf(stderr,"glm engine: image NextN rows=%llu of %zu image positions, mpos=%lld pos=%lld ok=%d\n",
                 (unsigned long long)(p_->mtp_image_rows-rows0),images.positions.size(),(long long)p_->mpos,
                 (long long)p_->pos,int(ok));
    return ok;
    }));
}
// W27-IMGPREFIX2 (opt.image_prefix_reuse): an image prompt suffix on top of a reused prefix.  Same work as
// prefill_images for positions [begin, begin + n): embed_rows / NextN look the rows up by ABSOLUTE position
// (prompt_base + prompt_offset + t, and mpos + t), which is why positions stay absolute here.  begin == 0 is the
// same call as prefill_images; the serve keeps using prefill_images for that case.
bool Engine::prefill_images_from(const int32_t* tokens, int n, int64_t begin, const ImageEmbeddings& images,
                                 std::vector<float>& logits, StepStats* stats, std::string& err,
                                 const std::atomic<bool>* stop, const std::function<void(size_t,size_t)>& progress) {
    if (fast_entry_refused(p_.get(), &err)) return false;  // no drain proof: before any side effect
    telemetry::PublicGuard strata_api_(p_->diag, telemetry::Api::Images);
    return strata_api_.result(guarded(*p_,err,[&]() -> bool {
    Impl& P=*p_;
    if(!P.opt.image_prefix_reuse) {err="image suffix prefill requires image_prefix_reuse";return false;}
    if(P.opt.layer_major_overlap) {err="layer-major overlap currently admits text only";return false;}
    if(begin<0 || begin!=P.pos || begin>int64_t(INT32_MAX)) {err="image suffix prefill must start at the sequence position";return false;}
    if(n<1 || int64_t(n)>int64_t(P.opt.context)-begin) {err="invalid prompt/context size";return false;}
    if(images.rows.size()!=images.positions.size()*size_t(kEmbd)) {err="invalid image embedding shape";return false;}
    int64_t prev=begin-1;
    for(int pos:images.positions) {
        if(pos<=prev || int64_t(pos)>=begin+n) {err="image positions must be sorted, unique and inside the suffix";return false;}
        prev=pos;
    }
    for(float v:images.rows) if(!std::isfinite(v)) {err="non-finite image embedding";return false;}
    P.vision_sequence=true;
    struct Base { Impl& p; ~Base(){p.prompt_base=0;} } base{P};
    P.prompt_base=int(begin);
    if(!P.opt.mtp_images) return prefill_impl(tokens,n,&images,logits,stats,err,stop,progress);
    const uint64_t rows0=P.mtp_image_rows;
    const bool ok=prefill_impl(tokens,n,&images,logits,stats,err,stop,progress);
    std::fprintf(stderr,"glm engine: image suffix NextN rows=%llu of %zu image positions, begin=%lld mpos=%lld pos=%lld ok=%d\n",
                 (unsigned long long)(P.mtp_image_rows-rows0),images.positions.size(),(long long)begin,(long long)P.mpos,
                 (long long)P.pos,int(ok));
    return ok;
    }));
}
bool Engine::prefill_impl(const int32_t* tokens,int n,const ImageEmbeddings* images,
                          std::vector<float>& logits,StepStats* stats,std::string& err,
                          const std::atomic<bool>* stop,const std::function<void(size_t,size_t)>& progress) {
    Impl& P=*p_;
    if(n<1 || !tokens || P.pos<0 || P.pos>P.opt.context || n>P.opt.context-P.pos) {err="invalid prompt/context size";return false;}
    Impl::ElPrompt el_prompt{P,true};                    // W14 elastic cache (opt-in): the whole prompt, no lending
    if(!P.el_update(P.pos+n,0,err))return false;
    struct DensePromptScope {
        Impl& p; bool previous;
        explicit DensePromptScope(Impl& owner):p(owner),previous(owner.dense_prompt_scope) {p.dense_prompt_scope=true;}
        ~DensePromptScope() {p.dense_prompt_scope=previous;}
    } dense_scope{P};
    P.prompt_images=images;P.prompt_offset=0;
    struct Clear { Impl& p; ~Clear(){p.prompt_images=nullptr;p.prompt_offset=0;} } clear{P};
    const int tail=n%P.Tm;
    // B-1: the layers outer, prefill_group chunks inner, the residual in the VRAM ring.  Same admission as the
    // older host-residual port, except: byte cache is supported, images / vision wait for stage 4.  The old port is checked
    // second, so a prompt the group path refuses (a tail of <= kDecT tokens, an image prompt) still reaches it.
    // W46-G4CROSS: a prompt that would end past kLayerMajorPositionLimit (262144, which prefill_layer_major_group refuses)
    // takes the chunk-major loop below instead of failing; the test is group_prefill_gate (prefill_gate.hpp).
    GroupPrefillGateInputs gate_in;
    gate_in.requested=P.opt.prefill_group!=0 || (P.opt.prefill_auto>0 && prefill_auto_decision(size_t(n),images!=nullptr).enabled);
    gate_in.layer_group=P.layer_group;gate_in.ring_or_lend=P.ring || P.ring_lend;gate_in.n=n;gate_in.Tm=P.Tm;
    gate_in.batch_prefetch_fits=P.batch_prefetch_fits();gate_in.lru_cache=P.opt.lru_cache;gate_in.cpu_threads=P.opt.cpu_threads;
    gate_in.bpf_t=P.bpf_t;gate_in.dec_t=Impl::kDecT;gate_in.vision_sequence=P.vision_sequence;
    gate_in.prompt_images=P.prompt_images!=nullptr;gate_in.pos=P.pos;
    const GroupPrefillGate gate=group_prefill_gate(gate_in);
    if(gate==GroupPrefillGate::PastPositionLimit)
        std::fprintf(stderr,"glm engine: group prefill not used: absolute position past %lld (pos=%lld n=%d); chunk-major path\n",
                     (long long)kLayerMajorPositionLimit,(long long)P.pos,n);
    if(gate==GroupPrefillGate::Group) {
        // W8-VRAM opt-in (ring_lend): borrow the ring from the cache for this prompt, give it back after (also on a
        // failure or an exception); if it cannot be borrowed this prompt takes the chunk-major path below
        struct RingLease { Impl& p; bool held; ~RingLease(){ if(held)p.ring_return(); } } lease{P, P.ring_lend && P.ring_borrow()};
        if(!P.ring_lend || lease.held) {
            if(!prefill_layer_major_group(tokens,n,logits,stats,err,stop,progress))return false;
            if(!P.state_hash_final(err))return false;      // no-op unless STRATA_GLM_PROMPT_STATE_HASH
            return true;
        }
        std::fprintf(stderr,"glm engine: W8-VRAM ring lend refused for this prompt; chunk-major path\n");
    }
    if(P.opt.layer_major_prefill && n>P.Tm && P.batch_prefetch_fits() && P.opt.lru_cache &&
       P.opt.cpu_threads==0 && P.Tm>=64 && P.Tm<=2048 && (tail==0 || tail>Impl::kDecT) &&
       legacy_layer_major_position_fits(P.pos, n)) {
        if(!prefill_layer_major(tokens,n,logits,stats,err,stop,progress))return false;
        if(!P.state_hash_final(err))return false;
        return true;
    }
    StepStats total,st;
    for(int i=0;i<n;i+=P.Tm) {
        if(stop && stop->load()) {err="prompt canceled";return false;}
        P.prompt_offset=i;
        const int T=std::min(P.Tm,n-i);
        if(!forward_impl(tokens+i,T,logits,&st,err)) return false;
        total.mla_exact_key_calls+=st.mla_exact_key_calls;total.mla_exact_value_calls+=st.mla_exact_value_calls;
        total.bf16_exact_calls+=st.bf16_exact_calls;total.bf16_exact_multi_calls+=st.bf16_exact_multi_calls;
        total.ms+=st.ms;total.expert_loads+=st.expert_loads;total.expert_hits+=st.expert_hits;
        total.expert_cpu+=st.expert_cpu;total.cpu_ms+=st.cpu_ms;total.sync_ms+=st.sync_ms;
        total.expert_v100+=st.expert_v100;total.v100_wait_ms+=st.v100_wait_ms;
        total.prefetched+=st.prefetched;total.prefetch_used+=st.prefetch_used;
        total.h2d_bytes+=st.h2d_bytes;total.d2h_bytes+=st.d2h_bytes;total.v100_bytes+=st.v100_bytes;
        total.graph_launches+=st.graph_launches;total.graph_captures+=st.graph_captures;
        total.graph_updates+=st.graph_updates;total.doorbell_fallbacks+=st.doorbell_fallbacks;
        if(progress) progress(size_t(i+T),size_t(n));
    }
    if(!P.state_hash_final(err))return false;
    if(stats) *stats=total;
    return true;
}

bool Engine::prefill_layer_major(const int32_t* tokens,int n,std::vector<float>& logits,
                                 StepStats* stats,std::string& err,const std::atomic<bool>* stop,
                                 const std::function<void(size_t,size_t)>& progress) {
    Impl& P=*p_;
    const uint64_t bytes=uint64_t(n)*kHc*kEmbd*sizeof(float);
    const uint64_t image_bytes=P.prompt_images?uint64_t(P.prompt_images->rows.size())*sizeof(float):0;
    const uint64_t overlap_metadata=P.opt.layer_major_overlap ? sizeof(Impl::PromptOverlap)+uint64_t(P.n_slots)+
        2ull*kExperts*sizeof(std::pair<int32_t,int>) : 0;
    const uint64_t metadata=uint64_t(P.Tm)*kExpertsUsed*4*4+uint64_t(kExperts)*32+overlap_metadata;
    const size_t nextn_rows=P.nextn_live() ? size_t(P.Tm)*kEmbd : 0;
    const uint64_t nextn_capacity=nextn_rows ? uint64_t(std::max(nextn_rows,P.m_hemb.capacity()))*sizeof(float) : 0;
    // reserve temporarily retains the old allocation while obtaining the full new capacity.
    const uint64_t nextn_allocation=nextn_rows>P.m_hemb.capacity() ? uint64_t(nextn_rows)*sizeof(float) : 0;
    if(!legacy_layer_major_position_fits(P.pos, n)) {err="layer-major absolute position exceeds 131072";return false;}
    if(bytes+image_bytes+metadata+nextn_capacity>P.opt.prompt_host_budget) {err="layer-major prompt exceeds host storage budget";return false;}
    for(int i=0;i<n;++i)if(tokens[i]<0||tokens[i]>=kVocab){err="glm engine: token out of range";return false;}
#ifdef _WIN32
    MEMORYSTATUSEX memory{};memory.dwLength=sizeof(memory);
    if(!GlobalMemoryStatusEx(&memory) || memory.ullAvailPhys<bytes+metadata+nextn_allocation+(16ull<<30)) {
        err="layer-major host buffer needs16GiB remaining RAM";return false;
    }
#endif
    if(stop && stop->load()) {err="prompt canceled";return false;}
    if(P.unusable(err))return false;
    const auto began=std::chrono::steady_clock::now();
    const int64_t base=P.pos;
    bool success=false;
    // Allocate before the guard: all pending DMA is drained before the host array is destroyed.
    std::vector<float> residual(size_t(n)*kHc*kEmbd);
    std::unique_ptr<Impl::PromptOverlap> overlap;
    if(P.opt.layer_major_overlap) {
        try {
            overlap=std::make_unique<Impl::PromptOverlap>();
            overlap->held.assign(size_t(P.n_slots),0);
            overlap->current.staged.reserve(kExperts);overlap->incoming.staged.reserve(kExperts);
        } catch(const std::bad_alloc&) {err="cannot allocate overlap lease metadata";return false;}
        if(overlap->storage_bytes()>overlap_metadata) {err="overlap allocated metadata exceeds admission";return false;}
    }
    struct Restore {

        Impl& p;bool& ok;bool old_snap,old_keep;int old_nlog;

        ~Restore() noexcept {

            p.layer_major_active=false;

            if(ok){p.snap=old_snap;p.keep_hidden=old_keep;p.n_logits=old_nlog;}

        }

    } restore{P,success,P.snap,P.keep_hidden,P.n_logits};

    // Declared after host storage and leases, so cleanup precedes their destruction.

    struct LocalDrain {
        Impl& p;
        ~LocalDrain() noexcept {
            p.stager_drain();
            for(cudaStream_t st:{p.s,p.xs,p.ss})if(st && cudaStreamSynchronize(st)!=cudaSuccess && !p.cleanup_error)
                p.cleanup_error="CUDA failure draining local prompt storage";
        }
    } local_drain{P};
    Impl::FailureReset recovery{P};
    Impl::MtpStatsScope transfer_stats(P,stats);
    P.prompt_offset=0;
    if(!P.embed_rows(tokens,n,residual.data(),err)) return false;
    P.mla_exact_key_calls=P.mla_exact_value_calls=P.bf16_exact_calls=P.bf16_exact_multi_calls=0;
    P.hits=P.cpu_n=P.v100_n=P.pf_n=P.pf_used=0;
    P.cpu_ms=P.sync_ms=P.v100_wait_ms=0;P.h2d=P.d2h=P.v100_io=0;
    int loads=0;
    if(P.pf_last) {ECK(cudaStreamWaitEvent(P.s,P.pf_last,0));P.pf_last=nullptr;}
    for(cudaStream_t st:{P.s,P.xs,P.ss,P.cs,P.ps}) if(st) ECK(cudaStreamSynchronize(st));
    if(stop && stop->load()) {err="prompt canceled";return false;}
    if(overlap) {
        P.stager_drain();
        for(const auto& b:P.bpf)if(b.layer>=0 || b.staged_state.load()!=0){err="overlap found unfinished preload ownership";return false;}
        if(!P.overlap_go)ECK(cudaEventCreateWithFlags(&P.overlap_go,cudaEventDisableTiming));
        if(!P.overlap_done)ECK(cudaEventCreateWithFlags(&P.overlap_done,cudaEventDisableTiming));
        ECK(cudaEventCreateWithFlags(&overlap->current.ready,cudaEventDisableTiming));
        ECK(cudaEventCreateWithFlags(&overlap->incoming.ready,cudaEventDisableTiming));
    }
    // Establish NextN host storage only after prior readers drain, before any pending/cache mutation.
    if(nextn_rows) {
        try {P.m_hemb.reserve(nextn_rows);}
        catch(const std::bad_alloc&) {err="cannot reserve NextN prompt host storage";return false;}
        if(bytes+image_bytes+metadata+uint64_t(P.m_hemb.capacity())*sizeof(float)>P.opt.prompt_host_budget) {
            err="NextN allocated capacity exceeds prompt host budget";return false;
        }
    }
#ifdef _WIN32
    memory.dwLength=sizeof(memory);
    if(!GlobalMemoryStatusEx(&memory) || memory.ullAvailPhys<metadata+(16ull<<30)) {
        err="layer-major host allocation must retain16GiB RAM";return false;
    }
#endif
    if(P.n_pend>0) {
        ECK(cudaMemcpyAsync(P.m_hin,P.hpend,size_t(P.n_pend)*kEmbd*sizeof(float),cudaMemcpyDeviceToDevice,P.s));
        if(!P.mtp_forward(P.pend_tok,P.m_hin,P.n_pend,false,nullptr,err))return false;
        P.n_pend=0;
    }
    if(P.nextn_live() && P.mpos!=base) {err="NextN position mismatch before long prompt";return false;}
    P.layer_major_active=true;
    P.snap=false;
    for(size_t il=0;il<P.L.size();++il) {
        if(stop && stop->load()) {err="prompt canceled";return false;}
        Layer& l=P.L[il];
        Impl::Bpf* layer_preload=nullptr;
        if(l.moe && overlap) {
            if(!overlap->seeded) { // models with no leading dense layer have no seed overlap opportunity
                if(!P.prompt_preload(*overlap,int(il),err,stop)||!P.prompt_stage(*overlap,err,stop))return false;
                overlap->seeded=true;
            }
            if(!P.prompt_promote(*overlap,int(il),err))return false;
        } else if(l.moe) {
            // Original B1: retain the current layer across chunks, without overlapping the next preload.
            for(int e=0;e<kExperts;++e) {
                const int32_t slot=P.slot_of[il][size_t(e)];if(slot>=0)P.lru_touch(slot,false);
            }
            if(!P.batch_prefetch(int(il),layer_preload,err) || !layer_preload){err="layer-major preload unavailable";return false;}
            if(!P.batch_prefetch_staged(layer_preload,err))return false;
            if(layer_preload->pending)ECK(cudaStreamWaitEvent(P.s,layer_preload->ev,0));
            if(layer_preload->staged_state.load()!=0){
                if(!P.stager_wait(layer_preload)){P.broken="staged expert copies failed";err=P.broken;return false;}
                ECK(cudaStreamWaitEvent(P.s,layer_preload->ev_s,0));
            }
            for(int e=0;e<kExperts;++e) {
                const int32_t slot=P.slot_of[il][size_t(e)];
                if(slot<0 || P.pool_key[size_t(slot)]!=int64_t(il)*1024+e) {err="layer-major expert lease missing";return false;}
            }
        }
        for(int i=0;i<n;i+=P.Tm) {
            if(stop && stop->load()) {err="prompt canceled";return false;}
            const int T=std::min(P.Tm,n-i);
            float* rows=residual.data()+size_t(i)*kHc*kEmbd;
            const size_t count=size_t(T)*kHc*kEmbd;
            ECK(cudaMemcpyAsync(P.R,rows,count*sizeof(float),cudaMemcpyHostToDevice,P.s));P.h2d+=count*sizeof(float);
            if(overlap && !overlap->seeded && !l.moe) {
                const int first=P.first_moe();
                if(first>=0 && !P.prompt_preload(*overlap,first,err,stop))return false;
                overlap->seeded=true; // direct copies begin before dense compute; stage after it is queued
            }
            hc_pre(P.R,(const uint16_t*)l.w("hc_attn_fn.weight").p,(const float*)l.w("hc_attn_scale.weight").p,
                   (const float*)l.w("hc_attn_base.weight").p,P.U,P.post,P.comb,T,P.eps,P.s,P.hc_scratch);
            rms_norm(P.U,(const float*)l.w("attn_norm.weight").p,P.xn,T,kEmbd,P.eps.rms,P.s);
            if(!(l.kda?P.kda_block(l,T,err):P.mla_block(l,T,err,base+i)))return false;
            hc_post(P.out,P.R,P.post,P.comb,P.Rn,T,P.s);std::swap(P.R,P.Rn);
            hc_pre(P.R,(const uint16_t*)l.w("hc_ffn_fn.weight").p,(const float*)l.w("hc_ffn_scale.weight").p,
                   (const float*)l.w("hc_ffn_base.weight").p,P.U,P.post,P.comb,T,P.eps,P.s,P.hc_scratch);
            rms_norm(P.U,(const float*)l.w("ffn_norm.weight").p,P.xn,T,kEmbd,P.eps.rms,P.s);
            if(l.moe) {if(!P.moe_batch(int(il),l,T,loads,err,overlap.get(),stop))return false;}
            else if(!P.ffn(l.w("ffn_gate.weight"),l.w("ffn_up.weight"),l.w("ffn_down.weight"),l.clamp_shexp,P.Y,err,T))return false;
            hc_post(P.Y,P.R,P.post,P.comb,P.Rn,T,P.s);std::swap(P.R,P.Rn);
            if(overlap && !l.moe && !P.prompt_stage(*overlap,err,stop))return false;
            ECK(cudaMemcpyAsync(rows,P.R,count*sizeof(float),cudaMemcpyDeviceToHost,P.s));P.d2h+=count*sizeof(float);
            const auto sync=std::chrono::steady_clock::now();ECK(cudaStreamSynchronize(P.s));
            P.sync_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-sync).count();
        }
        if(overlap && l.moe && !P.prompt_release(*overlap,err))return false;
        if(layer_preload){
            for(const auto& ref:layer_preload->temp)P.lru_release(ref.sl,ref.gen);
            layer_preload->temp.clear();layer_preload->pending=false;layer_preload->staged_state.store(0);layer_preload->layer=-1;
        }
    }
    if(overlap) {
        ECK(cudaStreamSynchronize(P.xs));ECK(cudaStreamSynchronize(P.ss));
        if(overlap->current.layer>=0 || overlap->incoming.layer>=0 ||
           std::any_of(overlap->held.begin(),overlap->held.end(),[](uint8_t held){return held!=0;})) {
            err="overlap has outstanding ownership at prompt end";return false;
        }
    }
    P.layer_major_active=false;
    // Final trunk hidden rows in order. NextN reads h[p-1] from this sequence, including a preceding prefix.
    for(int i=0;i<n;i+=P.Tm) {
        if(stop && stop->load()) {err="prompt canceled";return false;}
        const int T=std::min(P.Tm,n-i);const size_t count=size_t(T)*kHc*kEmbd;
        ECK(cudaMemcpyAsync(P.R,residual.data()+size_t(i)*kHc*kEmbd,count*sizeof(float),cudaMemcpyHostToDevice,P.s));
        P.h2d+=count*sizeof(float);
        hc_mean(P.R,P.hm,T,P.s);
        rms_norm(P.hm,(const float*)P.output_norm.p,P.hid,T,kEmbd,P.eps.rms,P.s);
        if(P.nextn_live()) {
            ECK(cudaMemcpyAsync(P.m_hsh,P.hprev,kEmbd*sizeof(float),cudaMemcpyDeviceToDevice,P.s));
            if(T>1)ECK(cudaMemcpyAsync(P.m_hsh+kEmbd,P.hid,size_t(T-1)*kEmbd*sizeof(float),cudaMemcpyDeviceToDevice,P.s));
            if(!P.mtp_forward(tokens+i,P.m_hsh,T,false,nullptr,err))return false;
            ECK(cudaMemcpyAsync(P.hprev,P.hid+size_t(T-1)*kEmbd,kEmbd*sizeof(float),cudaMemcpyDeviceToDevice,P.s));
        }
        if(i+T==n) {
            if(!P.matvec(P.output,P.hid+size_t(T-1)*kEmbd,P.logits,err,1))return false;
            logits.resize(kVocab);
            ECK(cudaMemcpyAsync(logits.data(),P.logits,kVocab*sizeof(float),cudaMemcpyDeviceToHost,P.s));P.d2h+=kVocab*sizeof(float);
        }
        ECK(cudaStreamSynchronize(P.s));
    }
    ECK(cudaGetLastError());P.pos=base+n;
    if(stats) {
        *stats={};stats->ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-began).count();
        stats->expert_loads=loads;stats->expert_hits=P.hits;stats->prefetched=P.pf_n;
        stats->sync_ms=P.sync_ms;stats->h2d_bytes=P.h2d;stats->d2h_bytes=P.d2h;stats->v100_bytes=P.v100_io;
        stats->mla_exact_key_calls=P.mla_exact_key_calls;stats->mla_exact_value_calls=P.mla_exact_value_calls;
        stats->bf16_exact_calls=P.bf16_exact_calls;stats->bf16_exact_multi_calls=P.bf16_exact_multi_calls;
    }
    if(P.nextn_live() && P.mpos!=P.pos){err="NextN position mismatch after long prompt";return false;}
    if(progress)progress(size_t(n),size_t(n));

    if(!recovery.commit(err))return false;

    success=true;return true;
}

// B-1: the prompt's chunks are grouped G at a time and each group runs the 45 layers with the chunks inner.
// A chunk's residual lives in one face of the VRAM ring for the whole prompt (the embedding is copied in once, and
// every layer writes its result back into the same face), so there is no host round trip, no per-(layer,chunk)
// synchronize and no second scratch face beyond the existing P.Rn.  The arithmetic is the chunk-major one: the same
// T per chunk, the chunks in ascending order inside every layer, mla_block with the chunk's absolute position, MoE
// called once per chunk (never for G chunks at once), and the KDA / DSA / MLA states advanced in the chunk-major
// order (design/analysis/b1_grouped_20261010/stage1.md).
bool Engine::prefill_layer_major_group(const int32_t* tokens,int n,std::vector<float>& logits,
                                       StepStats* stats,std::string& err,const std::atomic<bool>* stop,
                                       const std::function<void(size_t,size_t)>& progress) {
    Impl& P=*p_;
    const int Tm=P.Tm,G=P.layer_group;
    const size_t face=size_t(Tm)*kHc*kEmbd;              // floats per ring face (a chunk's residual, Tm rows)
    if(G<1 || !P.ring || n<1 || !tokens || !layer_major_position_fits(P.pos, n)) {
        err="glm engine: layer-major group prompt is not admissible";return false;
    }
    for(int i=0;i<n;++i)if(tokens[i]<0||tokens[i]>=kVocab){err="glm engine: token out of range";return false;}
    if(stop && stop->load()) {err="prompt canceled";return false;}
    if(P.unusable(err))return false;
    const auto began=std::chrono::steady_clock::now();
    const int64_t base=P.pos;
    bool success=false;
    struct Restore {
        Impl& p;bool& ok;bool old_snap,old_keep;int old_nlog;
        ~Restore() noexcept {
            p.layer_group_active=false;p.group_lease_fault_armed=false;
            p.sweep_cur=-1;
            if(ok){p.snap=old_snap;p.keep_hidden=old_keep;p.n_logits=old_nlog;}
        }
    } restore{P,success,P.snap,P.keep_hidden,P.n_logits};
    // Drain staged copies and queued ring readers before restoring prompt mode.
    struct LocalDrain {
        Impl& p;
        ~LocalDrain() noexcept {
            p.stager_drain();
            for(cudaStream_t st:{p.s,p.xs,p.ss})if(st && cudaStreamSynchronize(st)!=cudaSuccess && !p.cleanup_error)
                p.cleanup_error="CUDA failure draining local prompt storage";
        }
    } local_drain{P};
    Impl::FailureReset recovery{P};
    Impl::MtpStatsScope transfer_stats(P,stats);
    P.prompt_offset=0;
    P.mla_exact_key_calls=P.mla_exact_value_calls=P.bf16_exact_calls=P.bf16_exact_multi_calls=0;
    const uint64_t cache_capacity=P.bytes_on?P.ea.stats().capacity_bytes:0;
    P.hits=P.cpu_n=P.v100_n=P.pf_n=P.pf_used=0;
    P.cpu_ms=P.sync_ms=P.v100_wait_ms=0;P.h2d=P.d2h=P.v100_io=0;
    int loads=0;
    if(P.pf_last) {ECK(cudaStreamWaitEvent(P.s,P.pf_last,0));P.pf_last=nullptr;}
    for(cudaStream_t st:{P.s,P.xs,P.ss,P.cs,P.ps}) if(st) ECK(cudaStreamSynchronize(st));
    if(stop && stop->load()) {err="prompt canceled";return false;}
    // Establish NextN host storage only after prior readers drain, before any pending/cache mutation.
    if(P.n_pend>0) {
        ECK(cudaMemcpyAsync(P.m_hin,P.hpend,size_t(P.n_pend)*kEmbd*sizeof(float),cudaMemcpyDeviceToDevice,P.s));
        if(!P.mtp_forward(P.pend_tok,P.m_hin,P.n_pend,false,nullptr,err))return false;
        P.n_pend=0;
    }
    if(P.has_mtp && !P.vision_sequence && P.mpos!=base) {err="NextN position mismatch before long prompt";return false;}
    P.layer_group_active=true;
    if(P.prompt_end && P.prompt_end->host)
        std::printf("INFO prompt_group_append=%d begin=%lld tokens=%d\n",G,(long long)base,n);
    P.snap=false;
    P.h_embd.resize(face);
    const std::vector<PromptGroup> plan=prompt_groups(n,Tm,G);
    for(const PromptGroup pg:plan) {
        const int g0=pg.g0,gc=pg.gc;                      // the group's first chunk index and chunk count
        if(stop && stop->load()) {err="prompt canceled";return false;}
        for(int c=0;c<gc;++c) {                          // the group's embeddings: one H2D per chunk, as chunk-major
            const int i=g0+c*Tm,T=prompt_chunk_tokens(n,Tm,i);
            P.prompt_offset=i;
            if(!P.embed_rows(tokens+i,T,P.h_embd.data(),err))return false;
            const size_t bytes=size_t(T)*kHc*kEmbd*sizeof(float);
            ECK(cudaMemcpyAsync(P.ring+size_t(c)*face,P.h_embd.data(),bytes,cudaMemcpyHostToDevice,P.s));
            P.h2d+=bytes;
        }
        for(size_t il=0;il<P.L.size();++il) {
            char range_name[64];std::snprintf(range_name,sizeof range_name,"group %d layer %zu",g0/Tm,il);
            PromptTrace layer_trace(P.opt.prompt_trace,range_name);
            if(stop && stop->load()) {err="prompt canceled";return false;}
            Layer& l=P.L[il];
            // the prompt's victim order (Belady: a free slot, a finished layer's, else the farthest layer ahead),
            // the same one pass() installs for a chunk-major sweep
            P.sweep_cur=(int)il;
            Impl::Bpf* layer_preload=P.bpf_of(int(il));
            // Holds protect the current byte-cache layer until every chunk is enqueued.
            // prompt_sweep protects the next layer while its preload is pending.
            struct LeaseRelease {
                Impl& p;Impl::Bpf*& b;bool consumable=false;
                std::vector<ExpertAllocator::Handle> held;
                ~LeaseRelease() noexcept {
                    for(const auto h:held)p.ea.drop(h);
                    if(!consumable || !b || b->layer<0)return;
                    for(const auto& ref:b->temp)p.lru_release(ref.sl,ref.gen);
                    b->temp.clear();b->pending=false;b->staged_state.store(0);b->layer=-1;
                }
            } lease{P,layer_preload,false,{}};
            if(l.moe) {
                if(!layer_preload) {
                    if(!P.batch_prefetch(int(il),layer_preload,err) || !layer_preload) {
                        err="layer-major group preload unavailable";return false;
                    }
                    if(!P.batch_prefetch_staged(layer_preload,err))return false;
                }
                if(layer_preload->pending)ECK(cudaStreamWaitEvent(P.s,layer_preload->ev,0));
                if(layer_preload->staged_state.load()!=0){
                    nvtxRangePushA("prompt: wait stager");
                    if(P.stage_trace)P.stage_trace->put(0,StageTrace::sw_b,int(il));
                    const bool issued=P.stager_wait(layer_preload);
                    if(P.stage_trace)P.stage_trace->put(0,StageTrace::sw_e,int(il),issued?0:-1);
                    nvtxRangePop();
                    if(!issued){P.broken="staged expert copies failed";err=P.broken;return false;}
                    ECK(cudaStreamWaitEvent(P.s,layer_preload->ev_s,0));
                }
                lease.consumable=true;
                lease.held.reserve(kExperts);
                for(int e=0;e<kExperts;++e) {
                    const int32_t slot=P.slot_of[il][size_t(e)];
                    if(P.bytes_on) {
                        const auto entry=P.ea.peek({int(il),e});
                        if(slot<0 || !entry || entry->state!=ExpertAllocator::State::READY ||
                           entry->retired || entry->handle.index!=uint32_t(slot) || (P.group_lease_hold && !P.ea.retain(entry->handle))) {
                            err="layer-major expert lease missing";return false;
                        }
                        if(P.group_lease_hold)lease.held.push_back(entry->handle);
                    } else if(slot<0 || size_t(slot)>=P.pool_key.size() || P.pool_key[size_t(slot)]!=int64_t(il)*1024+e) {
                        err="layer-major expert lease missing";return false;
                    }
                }
            }
            for(int c=0;c<gc;++c) {
                if(stop && stop->load()) {err="prompt canceled";return false;}
                const int i=g0+c*Tm,T=prompt_chunk_tokens(n,Tm,i);
                // this chunk's residual face, and the one scratch face (P.Rn, unchanged by the loop): the two swaps
                // below alternate between them exactly as the chunk-major pass alternates P.R and P.Rn
                float* R=P.ring+size_t(c)*face;
                float* Rn=P.Rn;
                hc_pre(R,(const uint16_t*)l.w("hc_attn_fn.weight").p,(const float*)l.w("hc_attn_scale.weight").p,
                       (const float*)l.w("hc_attn_base.weight").p,P.U,P.post,P.comb,T,P.eps,P.s,P.hc_scratch);
                P.rms(P.U,(const float*)l.w("attn_norm.weight").p,P.xn,T,kEmbd);
                if(!(l.kda?P.kda_block(l,T,err):P.mla_block(l,T,err,base+i)))return false;
                hc_post(P.out,R,P.post,P.comb,Rn,T,P.s);std::swap(R,Rn);
                hc_pre(R,(const uint16_t*)l.w("hc_ffn_fn.weight").p,(const float*)l.w("hc_ffn_scale.weight").p,
                       (const float*)l.w("hc_ffn_base.weight").p,P.U,P.post,P.comb,T,P.eps,P.s,P.hc_scratch);
                P.rms(P.U,(const float*)l.w("ffn_norm.weight").p,P.xn,T,kEmbd);
                if(l.moe) {
                    if(c==1 && P.group_lease_fault){P.group_lease_fault=false;P.group_lease_fault_armed=true;}
                    if(!P.moe_batch(int(il),l,T,loads,err,nullptr,stop))return false;
                }
                else if(!P.ffn(l.w("ffn_gate.weight"),l.w("ffn_up.weight"),l.w("ffn_down.weight"),l.clamp_shexp,P.Y,err,T))return false;
                hc_post(P.Y,R,P.post,P.comb,Rn,T,P.s);std::swap(R,Rn);
                // Copies follow chunk 0's compute and prior-layer readers on s.
                // The remaining chunks keep their current expert lease protected.
                if(l.moe && c==0) {
                    const int next=P.next_moe(int(il));
                    if(next>=0) {
                        Impl::Bpf* ahead=nullptr;
                        if(!P.batch_prefetch(next,ahead,err) || !ahead) {
                            err="layer-major group next preload unavailable";return false;
                        }
                        if(!P.batch_prefetch_staged(ahead,err))return false;
                        if(P.group_cancel_notify)std::fprintf(stderr,"glm group: next preload posted layer=%d state=%d\n",next,ahead->staged_state.load());
                    }
                }
            }
            P.sweep_cur=int(il)+1;
        }
        // the group's head: each chunk's final residual, its NextN rows, and (once) the logits of the last row
        for(int c=0;c<gc;++c) {
            if(stop && stop->load()) {err="prompt canceled";return false;}
            const int i=g0+c*Tm,T=prompt_chunk_tokens(n,Tm,i);
            const float* R=P.ring+size_t(c)*face;
            // Hash before the next group reuses this face.
            if(P.state_hash && !P.state_hash_chunk(base+i,R,T,err))return false;
            hc_mean(R,P.hm,T,P.s);
            P.rms(P.hm,(const float*)P.output_norm.p,P.hid,T,kEmbd);
            if(P.has_mtp && !P.vision_sequence) {
                ECK(cudaMemcpyAsync(P.m_hsh,P.hprev,kEmbd*sizeof(float),cudaMemcpyDeviceToDevice,P.s));
                if(T>1)ECK(cudaMemcpyAsync(P.m_hsh+kEmbd,P.hid,size_t(T-1)*kEmbd*sizeof(float),cudaMemcpyDeviceToDevice,P.s));
                if(!P.mtp_forward(tokens+i,P.m_hsh,T,false,nullptr,err))return false;
                ECK(cudaMemcpyAsync(P.hprev,P.hid+size_t(T-1)*kEmbd,kEmbd*sizeof(float),cudaMemcpyDeviceToDevice,P.s));
            }
            if(i+T==n) {
                if(!P.matvec(P.output,P.hid+size_t(T-1)*kEmbd,P.logits,err,1))return false;
                logits.resize(kVocab);
                ECK(cudaMemcpyAsync(logits.data(),P.logits,kVocab*sizeof(float),cudaMemcpyDeviceToHost,P.s));
                P.d2h+=kVocab*sizeof(float);
            }
            const auto sync=std::chrono::steady_clock::now();ECK(cudaStreamSynchronize(P.s));
            P.sync_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-sync).count();
        }
        if(progress)progress(size_t(std::min(n,g0+gc*Tm)),size_t(n));
    }
    P.sweep_cur=-1;
    if(P.bytes_on) {
        if(!P.ea.check_invariants(err)) {err="layer-major byte cache invariant: "+err;return false;}
        const auto inventory=P.ea.stats();
        if(inventory.capacity_bytes!=cache_capacity || inventory.held || inventory.reserved || inventory.retired_bytes) {
            err="layer-major byte cache lease/capacity invariant";return false;
        }
        if(P.state_hash)std::fprintf(stderr,"glm group: lease audit G=%d sweeps=%zu hold=%d capacity=%llu held=%zu reserved=%zu retired=%llu\n",
            G,plan.size(),int(P.group_lease_hold),(unsigned long long)inventory.capacity_bytes,inventory.held,inventory.reserved,(unsigned long long)inventory.retired_bytes);
    }
    ECK(cudaGetLastError());P.pos=base+n;
    if(stats) {
        *stats={};stats->ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-began).count();
        stats->expert_loads=loads;stats->expert_hits=P.hits;stats->prefetched=P.pf_n;
        stats->sync_ms=P.sync_ms;stats->h2d_bytes=P.h2d;stats->d2h_bytes=P.d2h;stats->v100_bytes=P.v100_io;
        stats->mla_exact_key_calls=P.mla_exact_key_calls;stats->mla_exact_value_calls=P.mla_exact_value_calls;
        stats->bf16_exact_calls=P.bf16_exact_calls;stats->bf16_exact_multi_calls=P.bf16_exact_multi_calls;
    }
    if(P.has_mtp && !P.vision_sequence && P.mpos!=P.pos){err="NextN position mismatch after long prompt";return false;}

    if(!recovery.commit(err))return false;

    success=true;return true;
}

bool Engine::step_mtp(int32_t token, std::vector<int32_t>& emitted, StepStats* stats, std::string& err,
                      std::vector<float>* last_logits, int max_emit) {
    if (fast_entry_refused(p_.get(), &err)) return false;  // no drain proof: before any side effect
    telemetry::PublicGuard strata_api_(p_->diag, telemetry::Api::StepMtp);
    return strata_api_.result(guarded(*p_, err, [&] {
        return step_mtp_body(token, emitted, stats, err, last_logits, max_emit) &&
               (!p_->state_hash_decode || p_->state_hash_final(err));
    }));
}

bool Engine::step_mtp_sampling(int32_t token, std::vector<int32_t>& emitted, const MtpSampler& sampler,
                               StepStats* stats, std::string& err, std::vector<float>* last_logits, int max_emit) {
    if (fast_entry_refused(p_.get(), &err)) return false;  // no drain proof: before any side effect
    telemetry::PublicGuard strata_api_(p_->diag, telemetry::Api::StepMtp);
    return strata_api_.result(guarded(*p_, err, [&] {
        if (!sampler || max_emit < 1) { err="glm engine: invalid MTP sampling callback/budget"; return false; }
        return step_mtp_body(token, emitted, stats, err, last_logits, max_emit, &sampler) &&
               (!p_->state_hash_decode || p_->state_hash_final(err));
    }));
}

// W8-GPUSAMP (opt-in) ------------------------------------------------------------------------------------------------
bool Engine::step_mtp_sampling(int32_t token, std::vector<int32_t>& emitted, const MtpSampler& sampler,
                               const MtpTopSampler& top, StepStats* stats, std::string& err,
                               std::vector<float>* last_logits, int max_emit) {
    if (fast_entry_refused(p_.get(), &err)) return false;  // no drain proof: before any side effect
    telemetry::PublicGuard strata_api_(p_->diag, telemetry::Api::StepMtp);
    return strata_api_.result(guarded(*p_, err, [&] {
        if (!sampler || !top || max_emit < 1) { err="glm engine: invalid MTP sampling callback/budget"; return false; }
        return step_mtp_body(token, emitted, stats, err, last_logits, max_emit, &sampler, &top) &&
               (!p_->state_hash_decode || p_->state_hash_final(err));
    }));
}

bool Engine::enable_trunk_pick(std::string& err) {
    if (fast_entry_refused(p_.get(), &err)) return false;  // no drain proof: before any side effect
    Impl& P = *p_;
    if (P.trunk_pick) return true;
    if (!P.logits) { err = "glm engine: not open"; return false; }
    P.rp_cand = P.dalloc<uint64_t>((size_t) Impl::kDecT * gpupick::kSort, err);
    P.rp_bad = P.dalloc<int32_t>((size_t) Impl::kDecT * gpupick::kChunks, err);
    if (!err.empty()) return false;
    ECK(cudaHostAlloc((void**) &P.h_rowpick, sizeof(gpupick::RowPick) * Impl::kDecT, cudaHostAllocMapped));
    ECK(cudaHostGetDevicePointer((void**) &P.d_rowpick, P.h_rowpick, 0));
    P.trunk_pick = true;
    return true;
}

bool Engine::trunk_pick() const noexcept { return p_ && p_->trunk_pick; }

bool Engine::fetch_last_logits(std::vector<float>& logits, std::string& err) {
    if (fast_entry_refused(p_.get(), &err)) return false;  // no drain proof: before any side effect
    Impl& P = *p_;
    if (P.last_row < 0) return true;
    std::vector<float> row((size_t) kVocab);
    ECK(cudaMemcpyAsync(row.data(), P.logits + (size_t) P.last_row * kVocab, (size_t) kVocab * sizeof(float),
                        cudaMemcpyDeviceToHost, P.s));
    ECK(cudaStreamSynchronize(P.s));
    P.d2h += (uint64_t) kVocab * sizeof(float);
    logits.swap(row);
    P.last_row = -1;
    return true;
}

bool Engine::step_mtp_body(int32_t token, std::vector<int32_t>& emitted, StepStats* stats, std::string& err,
                           std::vector<float>* last_logits, int max_emit, const MtpSampler* sampler,
                           const MtpTopSampler* top) {
    Impl& P = *p_;
    Impl::FailureReset recovery{P};
    emitted.clear();
    if (P.vision_sequence && !P.opt.mtp_images) { err="glm engine: MTP unavailable for this sequence"; return false; }
    if (!P.has_mtp) { err = "glm engine: opened without MTP"; return false; }
    // W8-GPUSAMP: device picks for this round's trunk pass (OFF: pick == false, every line below as before)
    const bool pick = P.trunk_pick && (!sampler || top);
    P.last_row = -1;
    // after a pick pass: the rows' RowPick, or (some value non-finite) the full rows into lg and the old host path
    auto picked_rows = [&](int T, std::vector<float>& lg, bool& from_device) -> bool {
        from_device = false;
        if (!lg.empty()) return true;                     // the pass copied the full rows (pick not taken)
        bool bad = false;
        for (int i = 0; i < T; ++i) bad = bad || P.h_rowpick[i].nonfinite != 0;
        if (!bad) { from_device = true; return true; }
        lg.resize((size_t) T * kVocab);
        ECK(cudaMemcpyAsync(lg.data(), P.logits, (size_t) T * kVocab * sizeof(float), cudaMemcpyDeviceToHost, P.s));
        ECK(cudaStreamSynchronize(P.s));
        P.d2h += (uint64_t) T * kVocab * sizeof(float);
        return true;
    };
    auto top_rows = [&](int T, Engine::VerifierTopRow* rows) {
        for (int i = 0; i < T; ++i) rows[i] = {P.h_rowpick[i].ids, P.h_rowpick[i].vals};
    };
    const uint64_t mtp_h2d0 = P.mtp_h2d, mtp_d2h0 = P.mtp_d2h;   // this round's NextN copies go into the stats
    // 1. draft: the MTP rows still pending (kept drafts of the last round), then (token, h[pos - 1])
    int32_t mt[3];
    int tm = 0;
    for (int i = 0; i < P.n_pend; ++i) {
        ECK(cudaMemcpyAsync(P.m_hin + (size_t) tm * kEmbd, P.hpend + (size_t) i * kEmbd, kEmbd * sizeof(float),
                            cudaMemcpyDeviceToDevice, P.s));
        mt[tm++] = P.pend_tok[i];
    }
    ECK(cudaMemcpyAsync(P.m_hin + (size_t) tm * kEmbd, P.hprev, kEmbd * sizeof(float), cudaMemcpyDeviceToDevice, P.s));
    mt[tm++] = token;
    if (P.mpos + tm != P.pos + 1) { err = "glm engine: the MTP cache is out of step"; return false; }
    if (P.pos + 2 > P.opt.context || P.Tm < 2 || (sampler && max_emit < 2)) {
        std::vector<float> lg1;
        if (!forward_impl(&token, 1, lg1, stats, err)) return false;
        if (sampler) {
            if ((*sampler)(nullptr, 0, lg1, emitted) != 0 || emitted.size() != 1) {
                err="glm engine: invalid plain sampling decision"; return false;
            }
            if (stats) { stats->drafted=P.drafted; stats->accepted=P.accepted; }
        } else emitted = {Impl::argmax(lg1.data(), kVocab)};
        if (last_logits) last_logits->swap(lg1);
        return recovery.commit(err);
    }
    int32_t draft = -1;
    const auto td = std::chrono::steady_clock::now();
    if (!P.mtp_forward(mt, P.m_hin, tm, true, &draft, err)) return false;
    const float p1 = P.draft_p;
    static const bool trace = sparsion::getenv_prefixed("GLM_MTP_TRACE") != nullptr;   // W229: read once per process, not per round
    // W8-GPUSAMP diagnostics (opt-in): every draft's (id, p bits), for a bitwise OFF / ON comparison of the draft picks
    static const bool draft_bits = [] { const char* v = sparsion::getenv_prefixed("STRATA_GLM_DRAFT_TRACE_BITS"); return v && *v && std::atoi(v) != 0; }();
    auto draft_bits_line = [&](int depth, int32_t id, float p) {
        if (!draft_bits) return;
        uint32_t b; std::memcpy(&b, &p, sizeof b);
        std::fprintf(stderr, "draft_bits d=%d pos=%lld id=%d p=%08x\n", depth, (long long) P.pos, id, b);
    };
    draft_bits_line(1, draft, p1);
    auto report = [&](double draft_ms) {
        if (!stats) return;
        stats->h2d_bytes += P.mtp_h2d - mtp_h2d0;          // pass() set the trunk's; the drafts' come on top
        stats->d2h_bytes += P.mtp_d2h - mtp_d2h0;
        stats->drafted = P.drafted; stats->accepted = P.accepted; stats->skipped = P.skipped;
        stats->drafted2 = P.drafted2; stats->accepted2 = P.accepted2; stats->draft_ms = draft_ms;
    };
    if (p1 < P.opt.mtp_min_p) {                           // an unlikely draft: a plain step (its copies would be wasted)
        const double draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td).count();
        std::vector<float> lg1;
        P.pick_rows = pick;
        P.dr_kind = 's';                                  // W10-ROUTES label (host only)
        const bool ok1 = pass(&token, 1, lg1, stats, err);
        P.dr_kind = 'd';
        P.pick_rows = false;
        if (!ok1) return false;
        bool dev1 = false;
        if (pick && !picked_rows(1, lg1, dev1)) return false;
        if (sampler) {
            Engine::VerifierTopRow tr[1];
            if (dev1) top_rows(1, tr);
            if ((dev1 ? (*top)(nullptr, 0, tr, gpupick::kTop, kVocab, emitted) : (*sampler)(nullptr, 0, lg1, emitted)) != 0 ||
                emitted.size() != 1) {
                err="glm engine: invalid skipped sampling decision"; return false;
            }
        } else emitted = {dev1 ? P.h_rowpick[0].argmax : Impl::argmax(lg1.data(), kVocab)};
        ECK(cudaMemcpyAsync(P.hprev, P.hid, kEmbd * sizeof(float), cudaMemcpyDeviceToDevice, P.s));
        // W234 C1-b (ON only): pass() synchronized P.s; this D2D's readers all run on P.s or sync first (W233 N1)
        if (!(P.mtp_split_graph && P.mtp_skip_sync)) ECK(cudaStreamSynchronize(P.s));
        P.n_pend = 0;
        ++P.skipped;
        if (dev1) P.last_row = 0;                         // the caller's last_logits: fetch_last_logits()
        else if (last_logits) last_logits->swap(lg1);
        if (trace) std::fprintf(stderr, "mtp p=%.4f skip\n", p1);
        report(draft_ms);
        return recovery.commit(err);
    }
    // depth 2: a second draft from the NextN block's own output for the first (DeepSeek-style recursion) - its row
    // (draft, that output) goes to the next NextN position and is given back at once (the real row rewrites it); three
    // tokens are verified when it is likely enough
    int32_t draft2 = -1;
    float p2 = 0;
    // (not when the caller could not emit a third token, nor past a first draft that ends the answer: the fed tokens
    // must stay a prefix of what the caller emits, or its prompt reuse breaks)
    bool deep = P.depth2_on && P.pos + 3 <= P.opt.context && P.Tm >= 3 && max_emit >= 3 &&
                std::find(P.opt.stop_tokens.begin(), P.opt.stop_tokens.end(), draft) == P.opt.stop_tokens.end();
    if (deep) {
        ECK(cudaMemcpyAsync(P.m_d2, P.m_fin + (size_t) (tm - 1) * kEmbd, kEmbd * sizeof(float), cudaMemcpyDeviceToDevice,
                            P.s));
        if (!P.mtp_forward(&draft, P.m_d2, 1, true, &draft2, err)) return false;
        P.mpos -= 1;
        p2 = P.draft_p;
        draft_bits_line(2, draft2, p2);
        P.draft_p = p1;
        deep = p2 >= P.opt.mtp_min_p2;
    }
    const double draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td).count();
    // 2. verify [token, draft (, draft2)] in one pass: the logits of every position, the KDA states after the first
    // (and the second) kept aside
    const int T = deep ? 3 : 2;
    const int32_t vt[3] = {token, draft, draft2};
    std::vector<float> lg;
    P.n_logits = T;
    P.snap = true;
    P.pick_rows = pick;
    P.dr_kind = 'v';                                      // W10-ROUTES label (host only)
    const bool ok = pass(vt, T, lg, stats, err);
    P.dr_kind = 'd';
    P.pick_rows = false;
    P.n_logits = 1;
    P.snap = false;
    if (!ok) return false;
    bool dev = false;                                     // W8-GPUSAMP: decided from the device rows
    if (pick && !picked_rows(T, lg, dev)) return false;
    Engine::VerifierTopRow trs[3];
    if (dev) top_rows(T, trs);
    // row i's greedy choice: the same lowest-index argmax as std::max_element over an all-finite row
    auto row_argmax = [&](int i) { return dev ? P.h_rowpick[i].argmax : Impl::argmax(lg.data() + (size_t) i * kVocab, kVocab); };
    int kept = 1;                                         // tokens of this pass that stay (the first always does)
    if (sampler) {
        const int accepted = dev ? (*top)(vt + 1, T - 1, trs, gpupick::kTop, kVocab, emitted)
                                 : (*sampler)(vt + 1, T - 1, lg, emitted);
        kept = int(emitted.size());
        if (accepted < 0 || accepted >= T || kept < 1 || kept > T || kept > max_emit ||
            kept > accepted + 1 || kept < accepted) {
            err="glm engine: invalid speculative sampling decision"; return false;
        }
        for (int i=0; i<kept; ++i) {
            if (emitted[i]<0 || emitted[i]>=kVocab || (i<accepted && emitted[i]!=vt[i+1])) {
                err="glm engine: invalid speculative sampling token"; return false;
            }
            if (i+1<kept && std::find(P.opt.stop_tokens.begin(),P.opt.stop_tokens.end(),emitted[i])!=P.opt.stop_tokens.end()) {
                err="glm engine: speculative sampling crossed stop token"; return false;
            }
        }
        P.drafted += T-1; P.accepted += accepted;
        if (deep) { ++P.drafted2; if (accepted==2) ++P.accepted2; }
    } else {
    ++P.drafted;
    if (deep) ++P.drafted2;
    const int32_t a0 = row_argmax(0);
    if (a0 == draft) {
        ++P.accepted;
        kept = 2;
        const int32_t a1 = row_argmax(1);
        emitted = {a0, a1};
        if (deep && a1 == draft2) {                       // all three kept
            ++P.accepted2;
            kept = 3;
            emitted.push_back(row_argmax(2));
        }
    } else {
        emitted = {a0};
    }
    }
    // the NextN rows of the kept drafts are written next round; the trunk goes back to after its last kept token
    P.n_pend = kept - 1;
    for (int i = 0; i < P.n_pend; ++i) {
        ECK(cudaMemcpyAsync(P.hpend + (size_t) i * kEmbd, P.hid + (size_t) i * kEmbd, kEmbd * sizeof(float),
                            cudaMemcpyDeviceToDevice, P.s));
        P.pend_tok[i] = vt[i + 1];
    }
    ECK(cudaMemcpyAsync(P.hprev, P.hid + (size_t) (kept - 1) * kEmbd, kEmbd * sizeof(float), cudaMemcpyDeviceToDevice,
                        P.s));
    if (kept < T) P.rollback_to(kept, T);
    if (!(P.mtp_split_graph && P.mtp_skip_sync)) ECK(cudaStreamSynchronize(P.s));   // W234 C1-b: as above
    if (dev) P.last_row = kept - 1;                       // the caller's last_logits: fetch_last_logits()
    else if (last_logits) last_logits->assign(lg.begin() + (size_t) (kept - 1) * kVocab, lg.begin() + (size_t) kept * kVocab);
    if (trace && P.dr_file && draft2 >= 0)                // W14 (dump runs only): the second draft's p at the end
        std::fprintf(stderr, "mtp p=%.4f%s %s p2=%.4f\n", p1, deep ? " (depth 2)" : "",
                     kept == T ? "accept" : kept == 1 ? "reject" : "accept 1 of 2", p2);
    else if (trace) std::fprintf(stderr, "mtp p=%.4f%s %s\n", p1, deep ? " (depth 2)" : "",
                                 kept == T ? "accept" : kept == 1 ? "reject" : "accept 1 of 2");
    report(draft_ms);
    return recovery.commit(err);
}

bool Engine::forward(const int32_t* tokens, int T, std::vector<float>& logits, StepStats* stats, std::string& err) {
    if (fast_entry_refused(p_.get(), &err)) return false;  // no drain proof: before any side effect
    telemetry::PublicGuard strata_api_(p_->diag, telemetry::Api::Forward);
    // Normal text serve sends prompt chunks through forward(), while prefill()
    // is used by layer-major/image callers. Decode/verify never exceeds 8 rows.
    struct DenseForwardScope {
        Impl& p; bool previous;
        DenseForwardScope(Impl& owner, int rows):p(owner),previous(owner.dense_prompt_scope) {
            p.dense_prompt_scope = previous || rows > 8;
        }
        ~DenseForwardScope() {p.dense_prompt_scope=previous;}
    } dense_scope{*p_,T};
    return strata_api_.result(forward_impl(tokens,T,logits,stats,err));
}

bool Engine::forward_impl(const int32_t* tokens, int T, std::vector<float>& logits, StepStats* stats, std::string& err) {
    return guarded(*p_,err,[&] { return forward_body(tokens,T,logits,stats,err) && p_->state_hash_final(err); });
}

bool Engine::forward_body(const int32_t* tokens, int T, std::vector<float>& logits, StepStats* stats, std::string& err) {
    Impl& P = *p_;
    Impl::FailureReset recovery{P};
    // W14 elastic cache (opt-in): a prompt chunk takes the scratch back first, and its NextN catch-up does not lend
    Impl::ElPrompt el_prompt{P, T > Impl::kElRows};
    if (T > Impl::kElRows && !P.el_update(P.pos + T, 0, err)) return false;
    if (!P.nextn_live()) { const bool ok=pass(tokens,T,logits,stats,err); if(ok)recovery.ok=true; return ok; }
    // with the NextN block, every token fed to the trunk also gets its NextN row (x[p], h[p-1]) at p, so step_mtp()
    // can follow any mix of prompts, plain steps and drafts
    for (int t = 0; t < T; ++t)
        if (tokens[t] < 0 || tokens[t] >= kVocab) { err = "glm engine: token out of range"; return false; }
    const uint64_t mtp_h2d0 = P.mtp_h2d, mtp_d2h0 = P.mtp_d2h;
    if (P.n_pend > 0) {                                   // kept drafts' rows from the last step_mtp
        ECK(cudaMemcpyAsync(P.m_hin, P.hpend, (size_t) P.n_pend * kEmbd * sizeof(float), cudaMemcpyDeviceToDevice, P.s));
        if (!P.mtp_forward(P.pend_tok, P.m_hin, P.n_pend, false, nullptr, err)) return false;
        P.n_pend = 0;
    }
    if (P.mpos != P.pos) { err = "glm engine: the MTP cache is out of step with the trunk"; return false; }
    P.keep_hidden = true;
    const bool ok = pass(tokens, T, logits, stats, err);
    P.keep_hidden = false;
    if (!ok) return false;
    if (P.pos - T == 0) ECK(cudaMemsetAsync(P.m_hsh, 0, kEmbd * sizeof(float), P.s));      // h[-1] = 0
    else ECK(cudaMemcpyAsync(P.m_hsh, P.hprev, kEmbd * sizeof(float), cudaMemcpyDeviceToDevice, P.s));
    if (T > 1)
        ECK(cudaMemcpyAsync(P.m_hsh + kEmbd, P.hid, (size_t) (T - 1) * kEmbd * sizeof(float), cudaMemcpyDeviceToDevice,
                            P.s));
    if (!P.mtp_forward(tokens, P.m_hsh, T, false, nullptr, err)) return false;
    ECK(cudaMemcpyAsync(P.hprev, P.hid + (size_t) (T - 1) * kEmbd, kEmbd * sizeof(float), cudaMemcpyDeviceToDevice, P.s));
    ECK(cudaStreamSynchronize(P.s));
    if (stats) {                                          // the NextN rows' copies on top of the trunk pass's
        stats->h2d_bytes += P.mtp_h2d - mtp_h2d0;
        stats->d2h_bytes += P.mtp_d2h - mtp_d2h0;
    }
    return recovery.commit(err);
}

bool Engine::pass(const int32_t* tokens, int T, std::vector<float>& logits, StepStats* stats, std::string& err) {
    Impl& P = *p_;
    Impl::HeatScope heat_scope{P, T <= Impl::kDecT};      // W226 M1: decode / verify passes only
    const auto t0 = std::chrono::steady_clock::now();
    int loads = 0;
    P.hits = 0;
    P.cpu_n = 0;
    P.cpu_ms = 0;
    P.sync_ms = 0;
    P.v100_n = 0;
    P.v100_wait_ms = 0;
    P.pf_n = 0;
    P.pf_used = 0;
    P.mla_exact_key_calls=P.mla_exact_value_calls=P.bf16_exact_calls=P.bf16_exact_multi_calls=0;
    P.h2d = P.d2h = P.v100_io = 0;
    P.graph_launches = P.graph_captures = P.graph_updates = P.doorbell_fallbacks = 0;
    if (T < 1 || T > P.Tm) { err = "glm engine: a forward pass takes 1 .. max_batch tokens"; return false; }
    if (P.pos + T > P.opt.context) { err = "glm engine: the context is full"; return false; }
    if (!P.el_update(P.pos + T, T > Impl::kElRows ? 0 : 1, err)) return false;   // W14 elastic cache (opt-in)
    if (P.bytes_on && P.heat_on) P.ea.begin_pass();       // W226: one decay per decode pass (a no-op unless aged_lfu)
    if (P.dr_file && T <= Impl::kDecT) {                  // W10-ROUTES: this decode pass's number, position, inputs
        ++P.dr_pass;
        P.dr_pos = P.pos;
        P.dr_T = T;
        for (int t = 0; t < T; ++t) P.dr_tok[t] = tokens[t];
    }
    StageTrace* const tr = T > Impl::kDecT ? P.stage_trace.get() : nullptr;   // D0: prompt passes only
    if (tr) {
        tr->put(0, StageTrace::pass_b, -1, T, (int) P.pos);
        tr->put(0, StageTrace::cfg, 0, P.stage_bufs);     // key 0 stage_bufs, 1 sync_staging (see analyze_stage_trace.py)
        tr->put(0, StageTrace::cfg, 1, P.sync_staging ? 1 : 0);
        tr->put(0, StageTrace::cfg, 5, P.kda_regstate ? 1 : 0);   // key 5 kda_regstate (3ded154 switch)
        tr->put(0, StageTrace::cfg, 2, P.ids_doorbell && !P.ids_copy ? 4 : (P.ids_db_auto_disabled ? 0 : P.ids_poll)); // actual ids wait
        tr->put(0, StageTrace::cfg, 3, P.poll_us);
        tr->put(0, StageTrace::cfg, 4, P.stage_poll ? 1 : 0);   // D2: 4 stage_poll
    }

    // embedding: each token's Q6_K row, dequantized on the host, copied into all 4 of its streams
    // W234 C1-b (ON only): T <= 3 from the pinned h_embd_pin (the pass ends with a sync before the next one writes it)
    const size_t embd_floats = (size_t) T * kHc * kEmbd;
    float* embd_src = nullptr;
    if (P.h_embd_pin && T <= 3) embd_src = P.h_embd_pin;
    else { P.h_embd.resize(embd_floats); embd_src = P.h_embd.data(); }
    STRATA_TRANSFER_WORK(P, strata_w_.mark(strata_w_.phase() == telemetry::Phase::Prefill
        ? uint64_t(P.prompt_offset / P.Tm) : uint64_t(P.diag->control().steps()), uint64_t(P.pos)));
    if (!P.embed_rows(tokens, T, embd_src, err)) return false;

    Impl::FailureReset recovery{P};

    ECK(cudaMemcpyAsync(P.R, embd_src, embd_floats * sizeof(float), cudaMemcpyHostToDevice, P.s));
    P.h2d += embd_floats * sizeof(float);
    const bool graph_decode = P.opt.graphs && T <= 3;
    if (graph_decode) {
        *P.h_graph_pos = P.pos;
        ECK(cudaMemcpyAsync(P.d_graph_pos, P.h_graph_pos, sizeof(int64_t), cudaMemcpyHostToDevice, P.s));
        P.h2d += sizeof(int64_t);
    }
    const bool sweep = T >= P.bpf_t && P.batch_prefetch_fits();
    P.sweep_cur = sweep ? 0 : -1;
    // a long chunk: the first MoE layer's experts start copying while the dense layers 0-2 compute
    if (sweep) {
        std::vector<Impl::Bpf*> fresh;
        if (!P.batch_prefetch_ahead(-1, fresh, err)) return false;
        for (Impl::Bpf* b : fresh) if (!P.batch_prefetch_staged(b, err)) return false;
    }
    // Build 7c B7-3 (opt-in): issue token -> expert prefetch on xs before L0 dense runs; TpfGuard drains any
    // unsettled holds on abnormal pass exit (after xs sync) so ExpertAllocator never leaks holds.
    Impl::TpfGuard tpf_guard{P};
    if (P.tpf_on()) {
        if (T <= Impl::kDecT && !sweep && !P.layer_major_active && P.bytes_on && P.opt.arena && P.opt.lru_cache) {
            P.tpf_pass_T = T;
            for (int t = 0; t < T; ++t) P.tpf_pass_tok[t] = tokens[t];
            if (!P.tpf_issue(tokens, T, err)) return false;
        } else {
            P.tpf_pass_T = 0;
        }
    }

    char nv_name[32];
    bool prefix_done = false;                             // W247 C3: the previous layer's bridge ran this layer's prefix
    for (size_t il = 0; il < P.L.size(); ++il) {
        Layer& l = P.L[il];
        struct NvRange {                                  // the prompt's layers (T > 2) as nsys ranges
            bool on;
            ~NvRange() { if (on) nvtxRangePop(); }
        } nv{T > 2};
        if (nv.on) { std::snprintf(nv_name, sizeof nv_name, "layer %zu", il); nvtxRangePushA(nv_name); }
        if (sweep) P.sweep_cur = (int) il;
        if (graph_decode) {
            DecodeGraphs& g = P.decode_graphs[il][(size_t) T - 1];
            if (!prefix_done) {
                if (!P.decode_prefix(g, l, T, err)) return false;
                std::swap(P.R, P.Rn);
            }
            prefix_done = false;
            if (l.moe && !P.moe_block((int) il, l, T, loads, err, &g)) return false;
            // W247 C3 (opt-in): finish(il) + prefix(il + 1) as one graph; it leaves (R, Rn) as the two swaps would
            if (bridge_graph::pair_eligible(P.bridge_graph, (int) il, (int) P.L.size(), l.moe,
                                            il + 1 < P.L.size() && P.L[il + 1].moe, T, 3 /* graph_decode's T */, sweep)) {
                if (!P.decode_bridge(g, l, P.L[il + 1], T, err)) return false;
                prefix_done = true;
                continue;
            }
            if (!P.decode_finish(g, l, T, err)) return false;
            std::swap(P.R, P.Rn);
            continue;
        }
        hc_pre(P.R, (const uint16_t*) l.w("hc_attn_fn.weight").p, (const float*) l.w("hc_attn_scale.weight").p,
               (const float*) l.w("hc_attn_base.weight").p, P.U, P.post, P.comb, T, P.eps, P.s, P.hc_scratch);
        P.rms(P.U, (const float*) l.w("attn_norm.weight").p, P.xn, T, kEmbd);
        if (!(l.kda ? P.kda_block(l, T, err) : P.mla_block(l, T, err))) return false;
        hc_post(P.out, P.R, P.post, P.comb, P.Rn, T, P.s);
        std::swap(P.R, P.Rn);

        hc_pre(P.R, (const uint16_t*) l.w("hc_ffn_fn.weight").p, (const float*) l.w("hc_ffn_scale.weight").p,
               (const float*) l.w("hc_ffn_base.weight").p, P.U, P.post, P.comb, T, P.eps, P.s, P.hc_scratch);
        P.rms(P.U, (const float*) l.w("ffn_norm.weight").p, P.xn, T, kEmbd);
        if (l.moe) {
            if (!P.moe_block((int) il, l, T, loads, err)) return false;
        } else if (!P.ffn(l.w("ffn_gate.weight"), l.w("ffn_up.weight"), l.w("ffn_down.weight"), l.clamp_shexp, P.Y, err, T)) {
            return false;
        }
        hc_post(P.Y, P.R, P.post, P.comb, P.Rn, T, P.s);
        std::swap(P.R, P.Rn);
    }
    P.sweep_cur = -1;
    // GLM53FLASH-82: this prompt chunk's residual before the head reads it (the group path dumps its ring faces)
    if (P.state_hash && !P.state_hash_chunk(P.pos, P.R, T, err)) return false;
    // every prefetch copy lands before the pass ends: a demoted (unused) slot may be read or refilled by the next pass
    // on any stream (s, xs, ss), and only xs waited for it
    if (P.pf_last) {
        ECK(cudaStreamWaitEvent(P.s, P.pf_last, 0));
        P.pf_last = nullptr;
    }
    if (P.tpf_last) {
        ECK(cudaStreamWaitEvent(P.s, P.tpf_last, 0));
        P.tpf_last = nullptr;
    }
    // the head: post-norm hidden rows (all T when kept for the MTP, else the logits rows), logits of the last
    // n_logits tokens
    const int nlog = std::min(T, P.n_logits), hr = P.keep_hidden ? T : nlog, h0 = T - hr;
    hc_mean(P.R + (size_t) h0 * kHc * kEmbd, P.hm, hr, P.s);
    P.rms(P.hm, (const float*) P.output_norm.p, P.hid, hr, kEmbd);
    if (!P.matvec(P.output, P.hid + (size_t) (hr - nlog) * kEmbd, P.logits, err, nlog)) return false;
    if (P.pick_rows && nlog <= Impl::kDecT) {             // W8-GPUSAMP (opt-in): the rows stay on the device
        ECK(gpupick::row_pick(P.logits, kVocab, nlog, P.rp_cand, P.rp_bad, P.d_rowpick, P.s));
        logits.clear();
        P.d2h += (uint64_t) nlog * sizeof(gpupick::RowPick);
    } else {
    P.pick_rows = false;
    P.last_row = -1;                                      // P.logits is rewritten: no row is pending any more
    logits.resize((size_t) nlog * kVocab);
    ECK(cudaMemcpyAsync(logits.data(), P.logits, (size_t) nlog * kVocab * sizeof(float), cudaMemcpyDeviceToHost, P.s));
    P.d2h += (uint64_t) nlog * kVocab * sizeof(float);
    }
    {
        const auto ts = std::chrono::steady_clock::now();
        STRATA_TRANSFER_TIMED_ECK(P, cudaStreamSynchronize(P.s), ts, P.sync_ms,
            strata_w_.stream_sync(telemetry::lane::s, STRATA_TRANSFER_OK));
    }
    if (tr) tr->put(0, StageTrace::pass_e, -1, T);
    ECK(cudaGetLastError());
    P.pos += T;
    if (stats) {
        stats->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats->expert_loads = loads;
        stats->expert_hits = P.hits;
        stats->expert_cpu = P.cpu_n;
        stats->cpu_ms = P.cpu_ms;
        stats->sync_ms = P.sync_ms;
        stats->expert_v100 = P.v100_n;
        stats->v100_wait_ms = P.v100_wait_ms;
        stats->prefetched = P.pf_n;
        stats->prefetch_used = P.pf_used;
        stats->h2d_bytes = P.h2d;
        stats->d2h_bytes = P.d2h;
        stats->v100_bytes = P.v100_io;
        stats->mla_exact_key_calls=P.mla_exact_key_calls;stats->mla_exact_value_calls=P.mla_exact_value_calls;
        stats->bf16_exact_calls=P.bf16_exact_calls;stats->bf16_exact_multi_calls=P.bf16_exact_multi_calls;
        stats->graph_launches = P.graph_launches;
        stats->graph_captures = P.graph_captures;
        stats->graph_updates = P.graph_updates;
        stats->doorbell_fallbacks = P.doorbell_fallbacks;
    }

    return recovery.commit(err);
}

}  // namespace strata::glm
