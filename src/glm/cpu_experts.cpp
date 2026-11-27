#include "strata/glm/cpu_experts.hpp"
#ifdef _MSC_VER
// Cache-line padding is intentional, including the reused pool's declarations.
#pragma warning(disable: 4324)
#endif
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/iq_avx512.hpp"
#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <immintrin.h>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace strata::glm {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
void initialize() {
    static std::once_flag once;
    std::call_once(once, [] { ggml_cpu_init(); });
}
const ggml_type_traits_cpu* traits(int type) {
    return ggml_get_type_traits_cpu(static_cast<ggml_type>(type));
}
}

CpuExpertFormat CpuExpertFormat::make(int gu, int down, float limit) {
    initialize();
    if ((gu != GGML_TYPE_IQ2_S && gu != GGML_TYPE_IQ3_S && gu != GGML_TYPE_Q2_K) ||
        (down != GGML_TYPE_IQ3_S && down != GGML_TYPE_IQ4_XS && down != GGML_TYPE_Q3_K) ||
        !std::isfinite(limit) || limit <= 0)
        throw std::invalid_argument("unsupported GLM CPU expert format");
    for (int type : {gu, down}) {
        const auto* t = traits(type);
        if (!t || !t->vec_dot || t->vec_dot_type != GGML_TYPE_Q8_K || !traits(GGML_TYPE_Q8_K)->from_float)
            throw std::runtime_error("GLM CPU experts require ggml Q8_K vec_dot");
    }
    CpuExpertFormat f;
    f.gate_up_type = gu; f.down_type = down; f.clamp = limit;
    f.gate_up_row = ggml_row_size(static_cast<ggml_type>(gu), f.n_embd);
    f.down_row = ggml_row_size(static_cast<ggml_type>(down), f.n_ff);
    f.up_offset = f.gate_up_row * f.n_ff;
    f.down_offset = 2 * f.up_offset;
    f.blob_bytes = f.down_offset + f.down_row * f.n_embd;
    return f;
}

CpuExpertFormat CpuExpertFormat::from_layer(const Model& m, int il) {
    const auto* g = m.expert_role(il, Role::gate);
    const auto* u = m.expert_role(il, Role::up);
    const auto* d = m.expert_role(il, Role::down);
    if (!g || !u || !d || g->type != u->type || m.hparams.embedding_length != 4096 ||
        m.hparams.expert_feed_forward_length != 2048)
        throw std::invalid_argument("invalid GLM expert layer");
    auto f = make(g->type, d->type, static_cast<float>(m.hparams.swiglu_clamp_exp.at(il)));
    if (g->slice_bytes != f.up_offset || u->slice_bytes != f.up_offset ||
        d->slice_bytes != f.blob_bytes - f.down_offset)
        throw std::invalid_argument("GLM expert slice size mismatch");
    return f;
}

struct CpuExperts::Impl {
    // ggml Q8_K block: 292 bytes per 256 values. Storage is deliberately cache-line aligned.
    struct alignas(64) Activation { std::array<uint8_t, 16 * 292> bytes{}; };
    struct alignas(64) Hidden {
        std::array<float, 2048> gate{}, up{}, h{};
        std::array<uint8_t, 8 * 292> q{};
    };
    struct Group { const uint8_t* blob = nullptr; int size = 0; int entry[4]{}; };
    std::array<Activation, max_tokens> act;
    std::array<Hidden, max_entries> hidden;
    std::array<CpuExpertEntry, max_entries> entries;
    std::array<Group, max_entries> groups;
    CpuExpertFormat format;
    float* out = nullptr;
    int n_groups = 0, phase = 0, jobs = 0, n_threads;
    bool avx512, stop = false;
    std::vector<std::thread> threads;
    alignas(64) std::atomic<int> next{0};
    alignas(64) std::atomic<int> done{0};
    alignas(64) std::atomic<uint64_t> epoch{0};
    std::mutex mutex;
    std::condition_variable cv, complete;

    Impl(int n, CpuExpertBackend backend, bool pin) : n_threads(n) {
        initialize();
        if (n < 1 || n > 64) throw std::invalid_argument("CPU expert threads must be in 1..64");
        // The ordered variant mirrors ggml's x86 AVX2/FMA reduction contract.
        // A scalar/non-FMA ggml build may accumulate differently, so retain its own vec_dot.
        avx512 = backend != CpuExpertBackend::ggml && strata::kernels::cpu::cpu_avx512_ok() &&
                 ggml_cpu_has_avx2() && ggml_cpu_has_fma();
        if (backend == CpuExpertBackend::avx512 && !avx512)
            throw std::runtime_error("AVX-512 expert backend unavailable");
        if (ggml_row_size(GGML_TYPE_Q8_K, 4096) != act[0].bytes.size() ||
            ggml_row_size(GGML_TYPE_Q8_K, 2048) != hidden[0].q.size())
            throw std::runtime_error("unexpected ggml Q8_K layout");
        auto cores = strata::kernels::cpu::physical_cores(false);
        // This target machine has one processor group. Append SMT siblings after physical cores.
        for (int i = 0; i < static_cast<int>(std::thread::hardware_concurrency()); ++i)
            if (std::find(cores.begin(), cores.end(), i) == cores.end()) cores.push_back(i);
        threads.reserve(n);
        try {
            for (int i = 0; i < n; ++i) threads.emplace_back([this, core = pin && i < static_cast<int>(cores.size()) ? cores[i] : -1] {
                strata::kernels::cpu::pin_current_thread(core);
                worker();
            });
        } catch (...) { shutdown(); throw; }
    }
    ~Impl() { shutdown(); }
    void shutdown() {
        { std::lock_guard<std::mutex> lock(mutex); stop = true; epoch.fetch_add(1, std::memory_order_release); }
        cv.notify_all();
        for (auto& thread : threads) if (thread.joinable()) thread.join();
    }
    void worker() {
        uint64_t seen = 0;
        for (;;) {
            const auto parked = Clock::now();
            unsigned spins = 0;
            while (epoch.load(std::memory_order_acquire) == seen) {
                _mm_pause();
                if ((++spins & 1023) == 0 && elapsed(parked) >= 0.1) {
                    std::unique_lock<std::mutex> lock(mutex);
                    cv.wait(lock, [&] { return epoch.load(std::memory_order_acquire) != seen; });
                }
            }
            { std::lock_guard<std::mutex> lock(mutex); if (stop) return; }
            seen = epoch.load(std::memory_order_acquire);
            for (int j; (j = next.fetch_add(1, std::memory_order_relaxed)) < jobs;) run_job(j);
            if (done.fetch_add(1, std::memory_order_acq_rel) + 1 == n_threads) {
                std::lock_guard<std::mutex> lock(mutex);
                complete.notify_one();
            }
        }
    }
    void dispatch(int p) {
        phase = p;
        jobs = n_groups * (p == 1 ? 1 : (p == 0 ? 2048 : 4096) / 32);
        next.store(0, std::memory_order_relaxed); done.store(0, std::memory_order_relaxed);
        { std::lock_guard<std::mutex> lock(mutex); epoch.fetch_add(1, std::memory_order_release); }
        cv.notify_all();
        // Short quantization phases finish while spinning. Longer phases park the caller,
        // avoiding a seventeenth busy thread when all sixteen hardware threads are workers.
        const auto waiting = Clock::now();
        unsigned spins = 0;
        while (done.load(std::memory_order_acquire) != n_threads) {
            _mm_pause();
            if ((++spins & 1023) == 0 && elapsed(waiting) >= 0.05) {
                std::unique_lock<std::mutex> lock(mutex);
                complete.wait(lock, [&] { return done.load(std::memory_order_acquire) == n_threads; });
            }
        }
    }
    void rows(int type, const uint8_t* w, size_t stride, int width, const void* const* q,
              int nt, float* const* dst, int r0, int r1) {
        if (avx512 && strata::kernels::cpu::iq512_supported(type)) {
            strata::kernels::cpu::iq512_rows_ggml(type, w, stride, width, q, nt, dst, r0, r1);
        } else {
            const auto dot = traits(type)->vec_dot;
            for (int r = r0; r < r1; ++r)
                for (int t = 0; t < nt; ++t) dot(width, dst[t] + r, 0, w + r * stride, 0, q[t], 0, 1);
        }
    }
    void run_job(int job) {
        const int per_group = phase == 1 ? 1 : (phase == 0 ? 2048 : 4096) / 32;
        const auto& g = groups[job / per_group];
        const int r0 = (job % per_group) * 32, r1 = r0 + 32;
        const void* q[4]; float* a[4]; float* b[4];
        for (int t = 0; t < g.size; ++t) {
            const int e = g.entry[t];
            if (phase == 0) {
                q[t] = act[entries[e].token].bytes.data();
                a[t] = hidden[e].gate.data(); b[t] = hidden[e].up.data();
            } else { q[t] = hidden[e].q.data(); a[t] = out + static_cast<size_t>(entries[e].output_slot) * 4096; }
        }
        if (phase == 0) {
            rows(format.gate_up_type, g.blob, format.gate_up_row, 4096, q, g.size, a, r0, r1);
            rows(format.gate_up_type, g.blob + format.up_offset, format.gate_up_row, 4096, q, g.size, b, r0, r1);
            for (int t = 0; t < g.size; ++t) {
                auto& h = hidden[g.entry[t]];
                for (int r = r0; r < r1; ++r) {
                    const float gate = (std::min)(a[t][r], format.clamp);
                    const float up = std::clamp(b[t][r], -format.clamp, format.clamp);
                    h.h[r] = (gate / (1.f + std::exp(-gate))) * up;
                }
            }
        } else if (phase == 1) {
            for (int t = 0; t < g.size; ++t) {
                auto& h = hidden[g.entry[t]];
                traits(GGML_TYPE_Q8_K)->from_float(h.h.data(), h.q.data(), 2048);
            }
        } else rows(format.down_type, g.blob + format.down_offset, format.down_row, 2048, q, g.size, a, r0, r1);
    }
};

CpuExperts::CpuExperts(int threads, CpuExpertBackend backend, bool pin) : impl_(new Impl(threads, backend, pin)) {}
CpuExperts::~CpuExperts() = default;
bool CpuExperts::uses_avx512() const noexcept { return impl_->avx512; }

void CpuExperts::compute(const CpuExpertFormat& f, const CpuExpertEntry* entries, size_t count,
                        const float* x, int tokens, float* out, size_t slots, CpuExpertTiming* timing) {
    // Validate the public format before publishing any work to persistent threads.
    const auto valid = CpuExpertFormat::make(f.gate_up_type, f.down_type, f.clamp);
    if (f.n_embd != valid.n_embd || f.n_ff != valid.n_ff || f.gate_up_row != valid.gate_up_row ||
        f.down_row != valid.down_row || f.up_offset != valid.up_offset || f.down_offset != valid.down_offset ||
        f.blob_bytes != valid.blob_bytes || count > max_entries || tokens < 1 || tokens > max_tokens ||
        (count && (!entries || !x || !out))) throw std::invalid_argument("invalid CPU expert batch");
    if (timing) *timing = {};
    if (!count) return;
    auto& p = *impl_;
    p.n_groups = 0; p.format = f; p.out = out;
    for (size_t i = 0; i < count; ++i) {
        const auto& e = entries[i];
        if (!e.blob || e.token < 0 || e.token >= tokens || e.output_slot < 0 || static_cast<size_t>(e.output_slot) >= slots)
            throw std::invalid_argument("invalid CPU expert entry");
        for (size_t j = 0; j < i; ++j) if (entries[j].output_slot == e.output_slot)
            throw std::invalid_argument("duplicate CPU expert output slot");
        p.entries[i] = e;
        int g = 0;
        while (g < p.n_groups && (p.groups[g].blob != e.blob || p.groups[g].size == 4)) ++g;
        if (g == p.n_groups) { p.groups[g] = {}; p.groups[g].blob = e.blob; ++p.n_groups; }
        p.groups[g].entry[p.groups[g].size++] = static_cast<int>(i);
    }
    auto start = timing ? Clock::now() : Clock::time_point{};
    for (int t = 0; t < tokens; ++t) traits(GGML_TYPE_Q8_K)->from_float(x + t * 4096, p.act[t].bytes.data(), 4096);
    if (timing) { timing->input_ms = elapsed(start); start = Clock::now(); }
    p.dispatch(0);
    if (timing) { timing->gate_up_ms = elapsed(start); start = Clock::now(); }
    p.dispatch(1);
    if (timing) { timing->quant_ms = elapsed(start); start = Clock::now(); }
    p.dispatch(2);
    if (timing) timing->down_ms = elapsed(start);
}
} // namespace strata::glm
