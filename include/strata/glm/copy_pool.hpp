// include/strata/glm/copy_pool.hpp - the expert staging copy pool (moved out of src/glm/engine.cu for GLMNEXT-26 W239
// build 5 Part 2) and its opt-in AVX2 non-temporal copy.  Pure C++17 host code: no CUDA, no Windows headers.
//
// *** Do NOT include this header from a translation unit compiled with /arch:AVX2 (MSVC) or -mavx2 (GCC / Clang), such as
// *** src/kernels/cpu/iq_avx2.cpp or src/kernels/cpu/q2_avx2.cpp (W238 M3-3).  The inline functions below would then be
// *** compiled with VEX encodings in that TU, the linker may keep that copy of a COMDAT for every user, and the engine
// *** would fault on a CPU without AVX.  Only copy_bytes_nt_avx2() may hold AVX2 code; it is entered only after the
// *** runtime check cpu_avx2_nt_ok() (CPUID leaf 1 OSXSAVE + AVX, XCR0 bits 1-2, leaf 7 EBX bit 5), and it is noinline
// *** so that its ymm code stays inside it (checked with dumpbin /disasm, W238 M3-2).
//
// Defaults (STRATA_GLM_COPY_THREADS unset -> 8, STRATA_GLM_COPY_NT unset / 0 -> plain std::memcpy) are the engine's
// CopyPool(8) of 8fd12da5: the same slices, the same std::memcpy per slice, the same mutex / condition variable hand-off.
#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if !defined(__CUDA_ARCH__) && (defined(_M_X64) || defined(__x86_64__))
#define STRATA_COPY_POOL_X64 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#else
#define STRATA_COPY_POOL_X64 0
#endif

#if defined(_MSC_VER)
#define STRATA_COPY_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define STRATA_COPY_NOINLINE __attribute__((noinline))
#else
#define STRATA_COPY_NOINLINE
#endif
// GCC / Clang need the target attribute to accept the AVX2 intrinsics without -mavx2 (not built or run here: the
// production build is MSVC, which accepts them without /arch:AVX2 and encodes only the intrinsics themselves as VEX;
// W238 S5: the Linux nvcc + GCC path is unverified).
#if !defined(_MSC_VER) && (defined(__GNUC__) || defined(__clang__))
#define STRATA_COPY_AVX2_TARGET __attribute__((target("avx2")))
#else
#define STRATA_COPY_AVX2_TARGET
#endif

namespace strata::glm {

/// STRATA_GLM_COPY_THREADS: decimal digits only, 1..16 -> the value, anything else (empty excluded by the callers) -> -1.
inline int parse_copy_threads(const char* v) noexcept {
    if (!v || !*v) return -1;
    int n = 0;
    for (const char* c = v; *c; ++c) {
        if (*c < '0' || *c > '9') return -1;
        n = n * 10 + (*c - '0');
        if (n > 16) return -1;
    }
    return n >= 1 ? n : -1;
}

/// True when this CPU and OS run AVX2 code: CPUID.1:ECX OSXSAVE (27) and AVX (28), XCR0 XMM (1) and YMM (2) state
/// saved by the OS, CPUID.(7,0):EBX AVX2 (5).  Scalar code only (no VEX): it decides whether VEX code may run.
inline bool cpu_avx2_nt_ok() noexcept {
#if STRATA_COPY_POOL_X64
    static const bool ok = []() noexcept -> bool {
        unsigned r1[4] = {}, r7[4] = {};
#if defined(_MSC_VER)
        int i0[4] = {}, i1[4] = {}, i7[4] = {};
        __cpuid(i0, 0);
        if (i0[0] < 7) return false;
        __cpuid(i1, 1);
        __cpuidex(i7, 7, 0);
        for (int i = 0; i < 4; ++i) { r1[i] = (unsigned) i1[i]; r7[i] = (unsigned) i7[i]; }
#else
        unsigned u0[4] = {};
        __cpuid_count(0, 0, u0[0], u0[1], u0[2], u0[3]);
        if (u0[0] < 7) return false;
        __cpuid_count(1, 0, r1[0], r1[1], r1[2], r1[3]);
        __cpuid_count(7, 0, r7[0], r7[1], r7[2], r7[3]);
#endif
        const bool osxsave = ((r1[2] >> 27) & 1u) != 0;
        const bool avx = ((r1[2] >> 28) & 1u) != 0;
        if (!osxsave || !avx) return false;
        uint64_t xcr0 = 0;
#if defined(_MSC_VER)
        xcr0 = (uint64_t) _xgetbv(0);
#else
        uint32_t eax = 0, edx = 0;
        __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
        xcr0 = (uint64_t(edx) << 32) | eax;
#endif
        if ((xcr0 & 0x6ull) != 0x6ull) return false;   // the OS saves XMM (bit 1) and YMM (bit 2)
        return ((r7[1] >> 5) & 1u) != 0;               // AVX2: leaf 7.0 EBX bit 5
    }();
    return ok;
#else
    return false;
#endif
}

#if STRATA_COPY_POOL_X64
/// dst[0, n) = src[0, n) with 32 B non-temporal stores (the destination is written around the caches: no read for
/// ownership of the pinned staging buffer).  Unaligned src (loadu) and dst (a plain head up to the next 32 B boundary,
/// a plain tail) are allowed.  Ends with sfence: every store is globally visible before it returns.  Only after
/// cpu_avx2_nt_ok().  Not inlined: the ymm code stays in this one function (W238 M3).
STRATA_COPY_NOINLINE STRATA_COPY_AVX2_TARGET inline void copy_bytes_nt_avx2(uint8_t* dst, const uint8_t* src, size_t n) noexcept {
    if (n < 64) {                                     // no NT store issued: no sfence needed
        if (n > 0) std::memcpy(dst, src, n);
        return;
    }
    const size_t mis = static_cast<size_t>(reinterpret_cast<uintptr_t>(dst) & 31u);
    if (mis != 0) {                                   // _mm256_stream_si256 needs a 32 B aligned address
        const size_t head = 32u - mis;
        std::memcpy(dst, src, head);
        dst += head;
        src += head;
        n -= head;
    }
    while (n >= 128) {                                // 4 x 32 B a step: two cache lines into the WC buffers
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 0));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 96));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 0), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 32), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 64), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 96), v3);
        dst += 128;
        src += 128;
        n -= 128;
    }
    while (n >= 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst), v);
        dst += 32;
        src += 32;
        n -= 32;
    }
    _mm256_zeroupper();                               // W238 M3: no AVX -> SSE transition penalty in the memcpy below
    if (n > 0) std::memcpy(dst, src, n);
    _mm_sfence();                                     // the NT stores leave the WC buffers before the DMA is issued
}
#endif

/// One slice: the NT copy when asked for and supported, else std::memcpy (the 8fd12da5 behaviour).
inline void copy_bytes_slice(uint8_t* dst, const uint8_t* src, size_t n, bool use_nt) noexcept {
#if STRATA_COPY_POOL_X64
    if (use_nt && cpu_avx2_nt_ok()) {                 // W245 (W241 S-1): the public helper guards itself, as documented
        copy_bytes_nt_avx2(dst, src, n);
        return;
    }
#else
    (void) use_nt;
#endif
    if (n > 0) std::memcpy(dst, src, n);
}

/// memcpy on a few persistent threads (one call at a time): pageable arena experts into pinned staging, where one
/// thread manages about 12 GB/s.  CopyPool(n) is the engine's pool of 8fd12da5; non_temporal = true copies each slice
/// with copy_bytes_nt_avx2 when the CPU supports it (else it stays false: non_temporal() tells).
class CopyPool {
public:
    explicit CopyPool(int n, bool non_temporal = false)
        : nt_(non_temporal && cpu_avx2_nt_ok()), n_threads_(n < 1 ? 1 : n) {   // W238 S4: both set before the threads
        if (n_threads_ == 1) return;                  // STRATA_GLM_COPY_THREADS=1: copy() runs inline, no worker
        try {
            for (int i = 0; i < n; ++i) th_.emplace_back([this, i, n] { work(i, n); });
        } catch (...) {
            { std::lock_guard<std::mutex> g(m_); stop_ = true; ++gen_; }
            cv_.notify_all();
            for (auto& t : th_) if (t.joinable()) t.join();
            throw;
        }
    }
    ~CopyPool() {
        { std::lock_guard<std::mutex> g(m_); stop_ = true; ++gen_; }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    CopyPool(const CopyPool&) = delete;
    CopyPool& operator=(const CopyPool&) = delete;
    void copy(void* dst, const void* src, size_t n) {
        if (n_threads_ == 1) {                        // one thread (STRATA_GLM_COPY_THREADS=1): inline, no hand-off
            copy_bytes_slice((uint8_t*) dst, (const uint8_t*) src, n, nt_);
            return;
        }
        std::unique_lock<std::mutex> g(m_);
        dst_ = (uint8_t*) dst; src_ = (const uint8_t*) src; n_ = n;
        left_ = (int) th_.size();
        ++gen_;
        cv_.notify_all();
        done_.wait(g, [this] { return left_ == 0; });
    }
    int threads() const noexcept { return n_threads_; }
    bool non_temporal() const noexcept { return nt_; }

private:
    void work(int i, int n) {
        uint64_t seen = 0;
        for (;;) {
            uint8_t* dst; const uint8_t* src; size_t len;
            {
                std::unique_lock<std::mutex> g(m_);
                cv_.wait(g, [&] { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
                dst = dst_; src = src_; len = n_;
            }
            const size_t per = ((len + (size_t) n - 1) / (size_t) n + 63) / 64 * 64, a = std::min(len, per * (size_t) i),
                         b = std::min(len, a + per);
            if (b > a) copy_bytes_slice(dst + a, src + a, b - a, nt_);   // its sfence comes before the hand-off below
            {
                std::lock_guard<std::mutex> g(m_);
                if (--left_ == 0) done_.notify_one();
            }
        }
    }
    const bool nt_;
    const int n_threads_;
    std::vector<std::thread> th_;
    std::mutex m_;
    std::condition_variable cv_, done_;
    uint64_t gen_ = 0;
    bool stop_ = false;
    uint8_t* dst_ = nullptr;
    const uint8_t* src_ = nullptr;
    size_t n_ = 0;
    int left_ = 0;
};

}  // namespace strata::glm
