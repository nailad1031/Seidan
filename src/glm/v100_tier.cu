#include "strata/glm/v100_tier.hpp"
#include "sparsion_env.hpp"
#include "v100_iq_kernels.hpp"
#include "moe_chain.cuh"
#include "v100_stage.hpp"                                 // GLMNEXT-87: open_async's staging pipeline (host only)
#include <cstdlib>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <exception>
#include <thread>
#include <cstddef>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <immintrin.h>

namespace strata::glm {
namespace {
namespace K = strata::v100_kernels;
using Clock = std::chrono::steady_clock;
constexpr int H = 4096, CAP = 32;
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
struct Scope {
    int previous;
    explicit Scope(int device) { ck(cudaGetDevice(&previous)); if (previous != device) ck(cudaSetDevice(device)); }
    ~Scope() { int current = -1; if (cudaGetDevice(&current) == cudaSuccess && current != previous) cudaSetDevice(previous); }
};
bool v100(const cudaDeviceProp& p) { return p.major == 7 && p.minor == 0 && std::strstr(p.name, "V100"); }
struct Meta {
    unsigned long long ptr[CAP];
    int32_t start[CAP + 1], dst[CAP], tok[CAP], groups;
    int32_t order[CAP], row_tok[CAP];
    float weight[CAP];
    // GLMNEXT-26 W234 Part 2: the job's entry count and its layer's clamp, read on the device by the graph path (at the
    // end: every older field keeps its offset, and offsetof(Job, q8) stays 1040)
    int32_t count;
    float clamp;
};
// A job's metadata and its q8_1 activations in one buffer: begin_q8 sends both with one H2D (the x1 link's latency
// per copy and the fp32 x's bytes: 16 KiB a token against 4.5 KiB).
constexpr size_t kQ8Row = H / 32 * 36;
struct Job { Meta meta; alignas(16) uint8_t q8[4 * kQ8Row]; };
static_assert(offsetof(Job, q8) == 1040, "W234 Part 2: Meta::count / clamp fit the padding (the q8 H2D size is unchanged)");
__global__ void signal_done(volatile unsigned* flag) { __threadfence_system(); *flag = 1; }
__global__ void weighted(const float* parts, const Meta* m, int count, float* out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (r >= H) return;
    float sum = 0; bool first = true;
    for (int j = 0; j < count; ++j) {
        const int i = m->order[j];
        if (m->row_tok[i] != t) continue;
        if (first) { sum = parts[i * H + r] * m->weight[i]; first = false; }
        else sum += parts[i * H + r] * m->weight[i];
    }
    out[t * H + r] = sum;
}
__global__ void rank_weighted(const float* parts, const Meta* m, int count, float* out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (r >= H) return;
    out[t * H + r] = chain::weighted_column(parts,m,count,H,t,r);
}
// W234 Part 2 (graph path): weighted / rank_weighted with the count read from the Meta (the same loop and arithmetic)
__global__ void weighted_indirect(const float* parts, const Meta* m, float* out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (r >= H) return;
    const int count = m->count;
    float sum = 0; bool first = true;
    for (int j = 0; j < count; ++j) {
        const int i = m->order[j];
        if (m->row_tok[i] != t) continue;
        if (first) { sum = parts[i * H + r] * m->weight[i]; first = false; }
        else sum += parts[i * H + r] * m->weight[i];
    }
    out[t * H + r] = sum;
}
__global__ void rank_weighted_indirect(const float* parts, const Meta* m, float* out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (r >= H) return;
    out[t * H + r] = chain::weighted_column(parts,m,m->count,H,t,r);
}
// W234 Part 2: the bucket of a job's entry count (groups <= count <= bucket)
constexpr int graph_bucket(int count) noexcept { return count <= 4 ? 4 : count <= 8 ? 8 : count <= 16 ? 16 : CAP; }
// W234 S4: STRATA_GLM_V100_GRAPH -> 0 / 1 (unset or empty: 0); anything else throws
bool graph_env() {
    const char* g = sparsion::getenv_prefixed("STRATA_GLM_V100_GRAPH");
    if (!g || !*g) return false;
    if (std::strcmp(g, "0") != 0 && std::strcmp(g, "1") != 0)
        throw std::invalid_argument("STRATA_GLM_V100_GRAPH must be 0 or 1");
    return g[0] == '1';
}
template<class T> void device_alloc(T*& p, size_t bytes) { ck(cudaMalloc(reinterpret_cast<void**>(&p), bytes)); }
template<class T> void host_alloc(T*& p, size_t bytes, unsigned flags = cudaHostAllocPortable) {
    ck(cudaHostAlloc(reinterpret_cast<void**>(&p), bytes, flags));
}
}
struct V100Tier::Impl {
    int device = -1, n_experts = 0, rows = 0;
    uint64_t bytes = 0;
    double load_s = 0;
    bool busy = false, launched = false;
    V100Wait wait = V100Wait::event;
    V100Return mode = V100Return::expert_rows;
    std::vector<Format> formats;
    std::vector<int> slot;
    std::vector<size_t> offsets;
    std::array<int, CAP> slots{};
    uint8_t* pool = nullptr;
    float *hx = nullptr, *ho = nullptr, *dx = nullptr, *dout = nullptr, *dsum = nullptr;
    void *q8 = nullptr, *scratch = nullptr;
    Meta *hm = nullptr, *dm = nullptr;                    // inside hj / dj
    Job *hj = nullptr, *dj = nullptr;
    unsigned *flag = nullptr, *dflag = nullptr;
    cudaStream_t stream = nullptr;
    std::array<cudaEvent_t, 5> events{};
    // events[0..3] only when timed (set_timing / STRATA_GLM_V100_TIMING): five records a call cost ~41 ms of API time
    // in a 118-token decode capture (Codex Q); events[4] (completion) always
    bool timed = false;
    bool rank_combine = false;
    std::vector<int32_t> logical_rank;
    bool old_rows = false;     // set_old_rows: iq_kernels.cu's one-warp-per-row kernels (A/B)
    // GLMNEXT-26 W234 Part 2 (opt-in STRATA_GLM_V100_GRAPH=1, default OFF: nothing below is used).  A weighted_sum job
    // (not timed, not old_rows, formats of native_expert_rows, at most four entries per group) runs as a replay of the
    // graph of its key; the graph holds the job's H2D (metadata + activations), the rows kernels on bucket grids, the
    // indirect element / combine kernels, the D2H (and signal_done for mapped_flag); events[4] is recorded outside.
    struct Graph { cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr; };
    bool use_graph = false, graph_opened = false;
    std::unordered_map<uint64_t, Graph> graphs;
    uint64_t g_captures = 0, g_launches = 0, g_fallbacks = 0;
    bool graph_job(int il, bool q8, int tokens, int count, int max_group, V100Wait wait, V100Return mode);
    // GLMNEXT-87: the selection, the upload's timings, and open_async's loader (its staging blobs and events)
    Selection selected;
    V100LoadStats ls;
    std::string name;
    std::atomic<bool> is_loaded{false}, cancel{false};
    std::thread loader;
    std::exception_ptr load_error;
    uint8_t* stage_buf[2] = {nullptr, nullptr};
    cudaEvent_t stage_ev[2] = {nullptr, nullptr};
    void load(const ExpertArena& arena);
    void free_staging() noexcept {
        for (int k = 0; k < 2; ++k) {
            if (stage_ev[k]) cudaEventDestroy(stage_ev[k]);
            if (stage_buf[k]) cudaFreeHost(stage_buf[k]);
            stage_ev[k] = nullptr;
            stage_buf[k] = nullptr;
        }
    }
    ~Impl() {
        cancel = true;                                    // GLMNEXT-87: the loader stops at its next blob
        if (loader.joinable()) loader.join();
        if (device < 0) return;
        // Never throws from cleanup, including partially constructed opens.
        int previous = device; cudaGetDevice(&previous); cudaSetDevice(device);
        if (stream) cudaStreamSynchronize(stream);
        // W234 Part 2: the graph execs before the buffers, events and stream their nodes use
        for (auto& kv : graphs) {
            if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
            if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
        }
        if (graph_opened || g_captures)
            std::fprintf(stderr, "V100 graph: graphs=%zu captures=%llu launches=%llu fallbacks=%llu\n", graphs.size(),
                         (unsigned long long) g_captures, (unsigned long long) g_launches, (unsigned long long) g_fallbacks);
        graphs.clear();
        for (auto e : events) if (e) cudaEventDestroy(e);
        free_staging();
        for (void* d : {static_cast<void*>(pool), static_cast<void*>(dx), static_cast<void*>(dout),
                       static_cast<void*>(dsum), scratch, static_cast<void*>(dj)}) if (d) cudaFree(d);
        for (void* h : {static_cast<void*>(hx), static_cast<void*>(ho), static_cast<void*>(hj), static_cast<void*>(flag)})
            if (h) cudaFreeHost(h);
        if (stream) cudaStreamDestroy(stream);
        if (previous != device) cudaSetDevice(previous);
    }
};
V100Tier::V100Tier() = default;
V100Tier::~V100Tier() = default;
void V100Tier::close() noexcept { p_.reset(); }
int V100Tier::find_device(int exclude_device) {
    int n = 0; ck(cudaGetDeviceCount(&n));
    for (int d = 0; d < n; ++d) {
        if (d == exclude_device) continue;
        cudaDeviceProp prop{}; ck(cudaGetDeviceProperties(&prop, d));
        if (v100(prop)) return d;
    }
    if (exclude_device >= 0)
        throw std::runtime_error("no secondary Tesla V100 sm_70 (excluding primary device " + std::to_string(exclude_device) + ")");
    throw std::runtime_error("no visible Tesla V100 sm_70");
}
size_t V100Tier::margin_bytes() {
    const char* m = sparsion::getenv_prefixed("STRATA_GLM_V100_MARGIN_MIB");
    return (size_t) (m ? std::max(16, std::atoi(m)) : 256) << 20;   // 128 / 256 / 512 measured alike (2026-10-01)
}
size_t V100Tier::free_bytes(int d, int exclude_device) {
    if (d < 0) d = find_device(exclude_device);
    Scope scope(d);
    size_t free = 0, all = 0; ck(cudaMemGetInfo(&free, &all));
    return free;
}
int V100Tier::preflight(int d, int exclude_device) {
    if (d < 0) d = find_device(exclude_device);
    cudaDeviceProp prop{}; ck(cudaGetDeviceProperties(&prop, d));
    if (!v100(prop)) throw std::invalid_argument("V100 tier requires Tesla V100 sm_70");
    ck(cudaInitDevice(d, cudaDeviceScheduleSpin | cudaDeviceMapHost, cudaInitDeviceFlagsAreValid));
    return d;
}
V100Tier::Format V100Tier::format(const Model& m, int il) {
    const auto *g = m.expert_role(il, Role::gate), *u = m.expert_role(il, Role::up), *d = m.expert_role(il, Role::down);
    if (!g || !u || !d || g->type != u->type || m.hparams.embedding_length != H ||
        m.hparams.expert_feed_forward_length != 2048) throw std::invalid_argument("invalid GLM V100 layer");
    auto f = K::native_expert_layout(g->type, d->type, H, 2048);
    f.clamp = static_cast<float>(m.hparams.swiglu_clamp_exp.at(il));
    if (g->slice_bytes != f.up_off || u->slice_bytes != f.up_off || d->slice_bytes != f.bytes - f.down_off)
        throw std::invalid_argument("GLM V100 slice sizes");
    return f;
}
// The checks and allocations of open (unchanged order; the caller holds Scope(d)).  GLMNEXT-87: shared with open_async.
std::unique_ptr<V100Tier::Impl> V100Tier::make_impl(int d, const Selection& selected, const std::vector<Format>& formats,
                                                    int experts, bool graph_on, size_t& max_blob) {
    auto p = std::make_unique<Impl>(); p->device = d; p->n_experts = experts; p->formats = formats;
    p->slot.assign(formats.size() * experts, -1);
    size_t total = 0;
    for (const auto& pair : selected) {
        const int il = pair.first, e = pair.second;
        if (il < 0 || il >= static_cast<int>(formats.size()) || e < 0 || e >= experts)
            throw std::invalid_argument("V100 selection bounds");
        const auto& f = formats[il]; auto expected = K::native_expert_layout(f.gu_type, f.d_type, H, 2048);
        // GLM53FLASH-87: also the Q2 file's IQ2_XXS (16) gate/up and IQ3_XXS (18) down
        if ((f.gu_type != 21 && f.gu_type != 22 && f.gu_type != 16) || (f.d_type != 21 && f.d_type != 23 && f.d_type != 18) ||
            f.n_embd != H || f.n_ff != 2048 || !std::isfinite(f.clamp) || f.clamp <= 0 ||
            f.gu_row != expected.gu_row || f.d_row != expected.d_row || f.up_off != expected.up_off ||
            f.down_off != expected.down_off || f.bytes != expected.bytes)
            throw std::invalid_argument("unsupported or inconsistent V100 format (NextN excluded)");
        int& slot = p->slot[il * experts + e];
        if (slot != -1) throw std::invalid_argument("duplicate V100 selection");
        slot = static_cast<int>(p->offsets.size()); p->offsets.push_back(total);
        total += (f.bytes + 255) & ~size_t(255); max_blob = std::max(max_blob, f.bytes); p->bytes += f.bytes;
    }
    size_t free = 0, all = 0; ck(cudaMemGetInfo(&free, &all));
    if (total + margin_bytes() > free)
        throw std::runtime_error("V100 slots must leave " + std::to_string(margin_bytes() >> 20) + " MiB free");
    ck(cudaStreamCreateWithFlags(&p->stream, cudaStreamNonBlocking));
    device_alloc(p->pool, total); device_alloc(p->dx, 4 * H * sizeof(float));
    device_alloc(p->dout, CAP * H * sizeof(float)); device_alloc(p->dsum, 4 * H * sizeof(float));
    device_alloc(p->scratch, K::native_expert_scratch_bytes(CAP, 2048));
    device_alloc(p->dj, sizeof(Job)); p->dm = &p->dj->meta; p->q8 = p->dj->q8;
    host_alloc(p->hx, 4 * H * sizeof(float)); host_alloc(p->ho, CAP * H * sizeof(float)); host_alloc(p->hj, sizeof(Job));
    p->hm = &p->hj->meta;
    host_alloc(p->flag, 64, cudaHostAllocPortable | cudaHostAllocMapped);
    ck(cudaHostGetDevicePointer(reinterpret_cast<void**>(&p->dflag), p->flag, 0));
    for (auto& event : p->events) ck(cudaEventCreateWithFlags(&event, cudaEventDefault));
    p->timed = sparsion::getenv_prefixed("STRATA_GLM_V100_TIMING") != nullptr;
    p->use_graph = p->graph_opened = graph_on;            // W234 Part 2 (opt-in)
    return p;
}
void V100Tier::open(int d, const Selection& selected, const ExpertArena& arena, const std::vector<Format>& formats) {
    open(d, selected, [&](int il, int e, uint8_t* dst, size_t bytes) {
        if (!arena.has(il) || arena.layer(il).blob != bytes) throw std::invalid_argument("V100 arena blob mismatch");
        std::memcpy(dst, arena.blob(il, e), bytes);
    }, formats);
}
void V100Tier::open(int d, const Selection& selected, const Reader& reader, const std::vector<Format>& formats, int experts) {
    const bool graph_on = graph_env();                    // W234 S4: before anything is closed or allocated
    close();
    if (selected.empty() || formats.empty() || experts <= 0 || experts > 288 || !reader)
        throw std::invalid_argument("V100 needs formats and selected experts");
    if (d < 0) d = find_device();
    cudaDeviceProp prop{}; ck(cudaGetDeviceProperties(&prop, d));
    if (!v100(prop)) throw std::invalid_argument("V100 tier requires Tesla V100 sm_70");
    // Creates only this context, before our small portable pinned buffers.
    preflight(d);
    Scope scope(d);
    size_t max_blob = 0;
    const auto alloc_start = Clock::now();
    auto p = make_impl(d, selected, formats, experts, graph_on, max_blob);
    p->ls.alloc_s = std::chrono::duration<double>(Clock::now() - alloc_start).count();   // Phase 0: timing only
    uint8_t* staging = nullptr; host_alloc(staging, max_blob);
    auto start = Clock::now(); double copy_ms = 0;
    try {
        for (const auto& pair : selected) {
            const size_t bytes = formats[pair.first].bytes;
            reader(pair.first, pair.second, staging, bytes);
            const auto copy_start = Clock::now();
            const int slot = p->slot[pair.first * experts + pair.second];
            ck(cudaMemcpyAsync(p->pool + p->offsets[slot], staging, bytes, cudaMemcpyHostToDevice, p->stream));
            ck(cudaStreamSynchronize(p->stream)); // reader may reuse its single staging blob
            copy_ms += std::chrono::duration<double, std::milli>(Clock::now() - copy_start).count();
        }
    } catch (...) { cudaStreamSynchronize(p->stream); cudaFreeHost(staging); throw; }
    cudaFreeHost(staging);
    p->load_s = std::chrono::duration<double>(Clock::now() - start).count();
    p->ls.load_s = p->load_s;                             // Phase 0 (GLMNEXT-87): timing only
    p->ls.h2d_s = copy_ms / 1000;
    p->selected = selected;
    p->name = prop.name;
    p->is_loaded = true;
    std::fprintf(stderr, "V100 hosted=%zu blobs bytes=%llu load=%.3fs H2D=%.3fs %.3fGB/s (%s)\n", selected.size(),
        static_cast<unsigned long long>(p->bytes), p->load_s, copy_ms / 1000, p->bytes / (copy_ms * 1e6), prop.name);
    if (p->use_graph) std::fprintf(stderr, "V100 graph=1 (bucketed indirect)\n");
    p_ = std::move(p);
}
// GLMNEXT-87 (STRATA_GLM_COLD_OVERLAP=1): open's checks and allocations now, the upload on a loader thread.
void V100Tier::open_async(int d, const Selection& selected, const ExpertArena& arena, const std::vector<Format>& formats,
                          int stages) {
    const bool graph_on = graph_env();                    // W234 S4: before anything is closed or allocated
    close();
    constexpr int experts = 288;
    if (selected.empty() || formats.empty()) throw std::invalid_argument("V100 needs formats and selected experts");
    if (d < 0) d = find_device();
    cudaDeviceProp prop{}; ck(cudaGetDeviceProperties(&prop, d));
    if (!v100(prop)) throw std::invalid_argument("V100 tier requires Tesla V100 sm_70");
    preflight(d);
    Scope scope(d);
    size_t max_blob = 0;
    const auto alloc_start = Clock::now();
    auto p = make_impl(d, selected, formats, experts, graph_on, max_blob);
    for (const auto& pair : selected)                     // open checks this per blob while it copies
        if (!arena.has(pair.first) || arena.layer(pair.first).blob != formats[pair.first].bytes)
            throw std::invalid_argument("V100 arena blob mismatch");
    p->ls.async = true;
    p->ls.stages = stages == 2 ? 2 : 1;
    for (int k = 0; k < p->ls.stages; ++k) {
        host_alloc(p->stage_buf[k], max_blob);
        ck(cudaEventCreateWithFlags(&p->stage_ev[k], cudaEventDisableTiming));
    }
    p->ls.alloc_s = std::chrono::duration<double>(Clock::now() - alloc_start).count();
    p->selected = selected;
    p->name = prop.name;
    Impl* raw = p.get();
    const ExpertArena* a = &arena;
    p->loader = std::thread([raw, a] { raw->load(*a); });
    p_ = std::move(p);
}
// The loader thread: layer by layer as the arena's readers finish them, through StagePipeline (v100_stage.hpp).
void V100Tier::Impl::load(const ExpertArena& arena) {
    const auto start = Clock::now();
    double h2d_ms = 0, memcpy_ms = 0, wait_ms = 0;
    size_t direct = 0;
    auto since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    try {
        ck(cudaSetDevice(device));                        // this thread's device only
        struct Ops {
            Impl& p; double& h2d_ms; double& memcpy_ms;
            uint8_t* staging(int k) { return p.stage_buf[k]; }
            void host_copy(uint8_t* dst, const uint8_t* src, size_t n) {
                const auto t = Clock::now(); std::memcpy(dst, src, n);
                memcpy_ms += std::chrono::duration<double, std::milli>(Clock::now() - t).count();
            }
            void h2d(size_t off, const uint8_t* src, size_t n) {
                const auto t = Clock::now();
                ck(cudaMemcpyAsync(p.pool + off, src, n, cudaMemcpyHostToDevice, p.stream));
                h2d_ms += std::chrono::duration<double, std::milli>(Clock::now() - t).count();
            }
            void record(int k) { ck(cudaEventRecord(p.stage_ev[k], p.stream)); }
            void wait(int k) {
                const auto t = Clock::now(); ck(cudaEventSynchronize(p.stage_ev[k]));
                h2d_ms += std::chrono::duration<double, std::milli>(Clock::now() - t).count();
            }
            void sync() {
                const auto t = Clock::now(); ck(cudaStreamSynchronize(p.stream));
                h2d_ms += std::chrono::duration<double, std::milli>(Clock::now() - t).count();
            }
        } ops{*this, h2d_ms, memcpy_ms};
        v100stage::StagePipeline<Ops> pipe(ops, ls.stages);
        int current = -1;
        for (const size_t i : v100stage::layer_order(selected)) {
            if (cancel) throw std::runtime_error("V100 load cancelled");
            const int il = selected[i].first, e = selected[i].second;
            if (il != current) {
                const auto t = Clock::now();
                std::string err;
                if (!arena.wait_layer(il, &err)) throw std::runtime_error("V100 load: " + err);
                wait_ms += since(t);
                current = il;
            }
            const int sl = slot[(size_t) il * n_experts + e];
            pipe.push({arena.blob(il, e), formats[(size_t) il].bytes, offsets[(size_t) sl], ls.stages == 2 && arena.pinned(il, e)});
        }
        pipe.finish();
        direct = pipe.counts().direct;
    } catch (...) {
        cudaStreamSynchronize(stream);                    // no DMA still reading a staging blob
        load_error = std::current_exception();
    }
    free_staging();
    load_s = std::chrono::duration<double>(Clock::now() - start).count();
    ls.load_s = load_s;
    ls.h2d_s = h2d_ms / 1000;
    ls.memcpy_s = memcpy_ms / 1000;
    ls.layer_wait_s = wait_ms / 1000;
    ls.direct = direct;
}
void V100Tier::wait_loaded() {
    if (!p_) throw std::logic_error("V100 closed");
    auto& p = *p_;
    if (p.is_loaded) return;
    const auto t = Clock::now();
    if (p.loader.joinable()) p.loader.join();
    p.ls.join_s = std::chrono::duration<double>(Clock::now() - t).count();
    if (p.load_error) std::rethrow_exception(p.load_error);
    p.is_loaded = true;
    std::fprintf(stderr, "V100 hosted=%zu blobs bytes=%llu load=%.3fs H2D=%.3fs %.3fGB/s (%s)\n", p.selected.size(),
        static_cast<unsigned long long>(p.bytes), p.load_s, p.ls.h2d_s, p.bytes / (p.ls.h2d_s * 1e9), p.name.c_str());
    std::fprintf(stderr, "V100 cold_overlap=1 stages=%d direct=%zu memcpy=%.3fs layer_wait=%.3fs alloc=%.3fs wait_loaded=%.3fs\n",
        p.ls.stages, p.ls.direct, p.ls.memcpy_s, p.ls.layer_wait_s, p.ls.alloc_s, p.ls.join_s);
    if (p.use_graph) std::fprintf(stderr, "V100 graph=1 (bucketed indirect)\n");
}
bool V100Tier::loaded() const noexcept { return p_ && p_->is_loaded; }
const V100Tier::Selection& V100Tier::selection() const noexcept {
    static const Selection none;
    return p_ ? p_->selected : none;
}
V100LoadStats V100Tier::load_stats() const noexcept {
    if (!p_) return {};
    if (p_->is_loaded) return p_->ls;
    V100LoadStats s;                                      // still loading: only what open_async set
    s.alloc_s = p_->ls.alloc_s; s.stages = p_->ls.stages; s.async = p_->ls.async;
    return s;
}
int V100Tier::slot_of(int il, int e) const noexcept {
    if (!p_ || il < 0 || il >= static_cast<int>(p_->formats.size()) || e < 0 || e >= p_->n_experts) return -1;
    return p_->slot[il * p_->n_experts + e];
}
int V100Tier::device() const noexcept { return p_ ? p_->device : -1; }
uint64_t V100Tier::hosted_bytes() const noexcept { return p_ ? p_->bytes : 0; }
double V100Tier::load_seconds() const noexcept { return (p_ && p_->is_loaded) ? p_->load_s : 0; }
void V100Tier::begin(int il, const float* x, int tokens, const V100Entry* entries, int count, V100Wait wait, V100Return mode) {
    begin_impl(il, x, nullptr, tokens, entries, count, wait, mode);
}
void V100Tier::begin_q8(int il, const void* xq, int tokens, const V100Entry* entries, int count, V100Wait wait, V100Return mode) {
    begin_impl(il, nullptr, xq, tokens, entries, count, wait, mode);
}
void V100Tier::begin_impl(int il, const float* x, const void* xq, int tokens, const V100Entry* entries, int count,
                          V100Wait wait, V100Return mode) {
    if (!p_ || p_->busy) throw std::logic_error("V100 is closed or still busy");
    if (!p_->is_loaded) throw std::logic_error("V100 experts still loading (wait_loaded first)");   // GLMNEXT-87
    if (il < 0 || il >= static_cast<int>(p_->formats.size()) || tokens < 1 || tokens > 4 || count < 0 || count > CAP ||
        (count && ((!x && !xq) || !entries))) throw std::invalid_argument("V100 call bounds");
    if (wait != V100Wait::event && wait != V100Wait::mapped_flag) throw std::invalid_argument("V100 wait mode");
    if (mode != V100Return::expert_rows && mode != V100Return::weighted_sum) throw std::invalid_argument("V100 return mode");
    auto& p = *p_; std::array<int, CAP> group{}; std::array<int, 4> per_token{};
    Meta meta{}; int groups = 0;
    for (int i = 0; i < count; ++i) {
        const auto& e = entries[i]; const int slot = slot_of(il, e.expert);
        if (slot < 0 || e.token < 0 || e.token >= tokens || e.output_slot < 0 || e.output_slot >= CAP ||
            !std::isfinite(e.weight) || (mode == V100Return::weighted_sum && e.output_slot / 8 != e.token))
            throw std::invalid_argument("V100 entry not hosted or invalid token/slot/weight");
        if (++per_token[e.token] > 8) throw std::invalid_argument("V100 more than eight experts/token");
        for (int j = 0; j < i; ++j)
            if (e.output_slot == entries[j].output_slot || (e.expert == entries[j].expert && e.token == entries[j].token))
                throw std::invalid_argument("V100 duplicate entry/slot");
        int g = 0; const auto ptr = reinterpret_cast<unsigned long long>(p.pool + p.offsets[slot]);
        while (g < groups && meta.ptr[g] != ptr) ++g;
        if (g == groups) meta.ptr[groups++] = ptr;
        group[i] = g; meta.order[i] = i; meta.row_tok[i] = e.token; meta.weight[i] = e.weight;
    }
    int at = 0;
    for (int g = 0; g < groups; ++g) {
        meta.start[g] = at;
        for (int i = 0; i < count; ++i) if (group[i] == g) { meta.dst[at] = i; meta.tok[at++] = entries[i].token; }
    }
    meta.start[groups] = at; meta.groups = groups;
    meta.count = count; meta.clamp = p.formats[il].clamp;  // W234 Part 2 (read on the device by the graph path only)
    std::sort(meta.order, meta.order + count, [&](int a, int b) {
        return p.rank_combine ? p.logical_rank[il*p.n_experts+entries[a].expert] < p.logical_rank[il*p.n_experts+entries[b].expert]
                              : entries[a].output_slot < entries[b].output_slot;
    });
    p.rows = mode == V100Return::expert_rows ? count : tokens;
    p.mode = mode; p.wait = wait; p.launched = false;
    for (int i = 0; i < count; ++i) p.slots[i] = entries[i].output_slot;
    if (!count) { std::memset(p.ho, 0, p.rows * H * sizeof(float)); return; }
    *p.hm = meta;
    if (xq) std::memcpy(p.hj->q8, xq, tokens * kQ8Row);
    else std::memcpy(p.hx, x, tokens * H * sizeof(float));
    *reinterpret_cast<volatile unsigned*>(p.flag) = 0;
    Scope scope(p.device); p.busy = true;
    try {
        if (p.use_graph) {                                // W234 Part 2 (opt-in): a replay when the job qualifies
            int max_group = 0;
            for (int g = 0; g < groups; ++g) max_group = std::max(max_group, meta.start[g + 1] - meta.start[g]);
            if (p.graph_job(il, xq != nullptr, tokens, count, max_group, wait, mode)) { p.launched = true; return; }
        }
        if (p.timed) ck(cudaEventRecord(p.events[0], p.stream));
        if (xq) {                                         // metadata + the q8_1 activations: one copy
            ck(cudaMemcpyAsync(p.dj, p.hj, offsetof(Job, q8) + tokens * kQ8Row, cudaMemcpyHostToDevice, p.stream));
            if (p.timed) ck(cudaEventRecord(p.events[1], p.stream));
        } else {
            ck(cudaMemcpyAsync(p.dx, p.hx, tokens * H * sizeof(float), cudaMemcpyHostToDevice, p.stream));
            ck(cudaMemcpyAsync(p.dm, p.hm, sizeof(Meta), cudaMemcpyHostToDevice, p.stream));
            if (p.timed) ck(cudaEventRecord(p.events[1], p.stream));
            K::quantize_q8_1_rows(p.dx, tokens, H, p.q8, p.stream);
        }
        int max_group = 0;                                // the rows kernels: 4 rows a warp, one decode per entry set
        for (int g = 0; g < groups; ++g) max_group = std::max(max_group, meta.start[g + 1] - meta.start[g]);
        if (p.old_rows || !K::native_expert_rows(p.formats[il], p.dm->ptr, p.dm->start, &p.dm->groups, p.dm->dst, p.dm->tok,
                                                 groups, count, max_group, p.q8, p.scratch, p.dout, p.stream))
            K::native_expert_grouped(p.formats[il], p.dm->ptr, p.dm->start, &p.dm->groups, p.dm->dst, p.dm->tok,
                                    groups, count, p.q8, p.scratch, p.dout, p.stream);
        if (p.timed) ck(cudaEventRecord(p.events[2], p.stream));
        if (mode == V100Return::weighted_sum) { if (p.rank_combine) rank_weighted<<<dim3(H / 256, tokens), 256, 0, p.stream>>>(p.dout, p.dm, count, p.dsum);
            else weighted<<<dim3(H / 256, tokens), 256, 0, p.stream>>>(p.dout, p.dm, count, p.dsum); ck(cudaGetLastError()); }
        if (p.timed) ck(cudaEventRecord(p.events[3], p.stream));
        ck(cudaMemcpyAsync(p.ho, mode == V100Return::expert_rows ? p.dout : p.dsum, p.rows * H * sizeof(float), cudaMemcpyDeviceToHost, p.stream));
        if (wait == V100Wait::mapped_flag) { signal_done<<<1, 1, 0, p.stream>>>(p.dflag); ck(cudaGetLastError()); }
        ck(cudaEventRecord(p.events[4], p.stream)); p.launched = true;
    } catch (...) { cudaStreamSynchronize(p.stream); p.busy = false; throw; }
}
// W234 Part 2: capture (once per key, ThreadLocal: this runs on the engine's V100 worker thread while the main thread
// synchronizes 5090 work, W233 M1), then launch.  The caller holds Scope(device).  Throws on a CUDA error; a throw
// inside the capture ends and drops it first, so begin_impl's catch may synchronize the stream.
bool V100Tier::Impl::graph_job(int il, bool q8, int tokens, int count, int max_group, V100Wait w, V100Return m) {
    const Format& f = formats[il];
    if (timed || old_rows || m != V100Return::weighted_sum || max_group < 1 || max_group > 4 ||
        !K::native_expert_rows_supported(f)) { ++g_fallbacks; return false; }
    const int cap = graph_bucket(count);
    const uint64_t key = uint64_t(uint8_t(f.gu_type)) | uint64_t(uint8_t(f.d_type)) << 8 | uint64_t(tokens) << 16 |
                         uint64_t(max_group) << 24 | uint64_t(cap) << 32 |
                         uint64_t((q8 ? 1 : 0) | (rank_combine ? 2 : 0) | (w == V100Wait::mapped_flag ? 4 : 0)) << 40;
    auto it = graphs.find(key);
    if (it == graphs.end()) {
        Format L = f;
        L.clamp = 0.0f;                                   // W233 M2: the layer's clamp comes from Meta::clamp
        ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        try {
            if (q8) ck(cudaMemcpyAsync(dj, hj, offsetof(Job, q8) + tokens * kQ8Row, cudaMemcpyHostToDevice, stream));
            else {
                ck(cudaMemcpyAsync(dx, hx, tokens * H * sizeof(float), cudaMemcpyHostToDevice, stream));
                ck(cudaMemcpyAsync(dm, hm, sizeof(Meta), cudaMemcpyHostToDevice, stream));
                K::quantize_q8_1_rows(dx, tokens, H, this->q8, stream);
            }
            if (!K::native_expert_rows_graph(L, dm->ptr, dm->start, &dm->groups, dm->dst, dm->tok, &dm->count, &dm->clamp,
                                             cap, max_group, this->q8, scratch, dout, stream))
                throw std::logic_error("V100 graph: formats not handled");
            if (rank_combine) rank_weighted_indirect<<<dim3(H / 256, tokens), 256, 0, stream>>>(dout, dm, dsum);
            else weighted_indirect<<<dim3(H / 256, tokens), 256, 0, stream>>>(dout, dm, dsum);
            ck(cudaGetLastError());
            ck(cudaMemcpyAsync(ho, dsum, tokens * H * sizeof(float), cudaMemcpyDeviceToHost, stream));
            if (w == V100Wait::mapped_flag) { signal_done<<<1, 1, 0, stream>>>(dflag); ck(cudaGetLastError()); }
        } catch (...) {                                   // W233 M1: end the capture before any stream sync
            cudaGraph_t partial = nullptr;
            cudaStreamEndCapture(stream, &partial);
            if (partial) cudaGraphDestroy(partial);
            cudaGetLastError();
            throw;
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t ended = cudaStreamEndCapture(stream, &graph);
        if (ended != cudaSuccess || !graph) {
            if (graph) cudaGraphDestroy(graph);
            cudaGetLastError();
            throw std::runtime_error(std::string("V100 graph capture: ") + cudaGetErrorString(ended));
        }
        cudaGraphExec_t exec = nullptr;
        const cudaError_t made = cudaGraphInstantiate(&exec, graph, 0);
        if (made != cudaSuccess) {
            cudaGraphDestroy(graph);
            cudaGetLastError();
            throw std::runtime_error(std::string("V100 graph instantiate: ") + cudaGetErrorString(made));
        }
        it = graphs.emplace(key, Graph{graph, exec}).first;
        ++g_captures;
    }
    ck(cudaGraphLaunch(it->second.exec, stream));
    ++g_launches;
    ck(cudaEventRecord(events[4], stream));               // outside the graph: finish()'s wait / error query, WDDM submit
    return true;
}
void V100Tier::finish() {
    if (!p_) throw std::logic_error("V100 closed");
    auto& p = *p_; if (!p.busy) return;
    Scope scope(p.device);
    if (p.wait == V100Wait::event) ck(cudaEventSynchronize(p.events[4]));
    else {
        auto deadline = Clock::now() + std::chrono::seconds(30); unsigned spins = 0;
        while (!*reinterpret_cast<volatile unsigned*>(p.flag)) {
            _mm_pause();
            if (++spins % 4096 == 0) {
                auto e = cudaEventQuery(p.events[4]);
                if (e != cudaSuccess && e != cudaErrorNotReady) ck(e);
                if (Clock::now() > deadline) throw std::runtime_error("V100 completion flag timeout");
            }
        }
        // Mapped flag follows D2H and a system fence. Event may still be pending.
        _mm_mfence();
    }
    p.busy = false;
}
const float* V100Tier::results() const noexcept { return p_ ? p_->ho : nullptr; }
int V100Tier::result_rows() const noexcept { return p_ ? p_->rows : 0; }
int V100Tier::output_slot(int row) const {
    if (!p_ || row < 0 || row >= p_->rows) throw std::out_of_range("V100 result row");
    return p_->mode == V100Return::weighted_sum ? row : p_->slots[row];
}
void V100Tier::set_rank_combine(bool on,const std::vector<int32_t>& rank) {
    if (!p_ || p_->busy) throw std::logic_error("V100 rank mode while closed/busy");
    if(on) {
        if(rank.size()!=p_->slot.size())throw std::invalid_argument("V100 logical rank size");
        for(size_t l=0;l<p_->formats.size();++l) {
            int n=0;for(int e=0;e<p_->n_experts;++e)if(p_->slot[l*p_->n_experts+e]>=0)++n;
            for(int e=0;e<p_->n_experts;++e)if((p_->slot[l*p_->n_experts+e]>=0)!=(rank[l*p_->n_experts+e]>=0 && rank[l*p_->n_experts+e]<n))
                throw std::invalid_argument("V100 logical rank prefix");
        }
        p_->logical_rank=rank;
    }
    p_->rank_combine=on;
}
void V100Tier::set_old_rows(bool on) { if (p_) p_->old_rows = on; }
void V100Tier::set_graph(bool on) {                       // W234 Part 2
    if (!p_ || p_->busy) throw std::logic_error("V100 graph mode while closed/busy");
    p_->use_graph = on;
}
V100GraphStats V100Tier::graph_stats() const noexcept {
    if (!p_) return {};
    return {p_->use_graph, p_->g_captures, p_->g_launches, p_->g_fallbacks, (uint64_t) p_->graphs.size()};
}
void V100Tier::set_timing(bool on) { if (p_) p_->timed = on; }
V100Timing V100Tier::timing() const {
    V100Timing t{}; if (!p_ || !p_->launched || !p_->timed) return t;
    Scope scope(p_->device); ck(cudaEventSynchronize(p_->events[4]));
    ck(cudaEventElapsedTime(&t.input_ms, p_->events[0], p_->events[1]));
    ck(cudaEventElapsedTime(&t.compute_ms, p_->events[1], p_->events[2]));
    ck(cudaEventElapsedTime(&t.combine_ms, p_->events[2], p_->events[3]));
    ck(cudaEventElapsedTime(&t.output_ms, p_->events[3], p_->events[4])); return t;
}
}
