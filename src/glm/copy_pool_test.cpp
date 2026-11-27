// src/glm/copy_pool_test.cpp - GLMNEXT-26 W239 build 5 Part 2: include/strata/glm/copy_pool.hpp (the engine's staging copy
// pool, its opt-in AVX2 non-temporal copy and the STRATA_GLM_COPY_THREADS parser).  Host only: no CUDA, no model.
//
//   C0  cpu_avx2_nt_ok() is printed; a CPU without AVX2 fails the run (W238 S4: the NT path must really run here)
//       unless --allow-no-avx2 is given.  CopyPool(n, true).non_temporal() == cpu_avx2_nt_ok(), (n, false) == false.
//   C1  copy_bytes_nt_avx2 and copy_bytes_slice(nt 0 / 1): dst offset x src offset x length grid (10 x 6 x 22) plus every
//       length 0..127 and 4097 at all 32 dst offsets, 128 B canaries (0xA5) before and after: memcmp == 0, canaries intact.
//   C2  CopyPool(threads 1 / 2 / 4 / 8 / 16, nt 0 / 1) over 0..127, 4097, 4 MiB, 8,980,000, 9,416,704, 11,665,408 B
//       (11.12 MiB, the production pool_blob) at dst / src offsets 0 and 0 / 4096 / 13 / 31: memcmp == 0, canaries intact.
//   C3  one CopyPool(4, true) and one (8, true): 64 calls in a row with a new pattern each time, all equal.
//   C4  parse_copy_threads: 1..16 accepted, 0 / 17 / -1 / "+1" / " 1" / "1 " / "0x4" / "08" / "abc" / "" handled.
//   C5  (info only, no verdict) 11.12 MiB copy time, memcpy vs NT, 1 and 8 threads, median of 15.
#include "strata/glm/copy_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace strata::glm;

namespace {
int failures = 0;
long long checks = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        if (failures <= 40) std::printf("FAIL %s\n", what.c_str());
    }
}

constexpr size_t kGuard = 128;
constexpr uint8_t kCanary = 0xA5;

uint64_t rng_state = 0x9E3779B97F4A7C15ull;
uint8_t next_byte() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return uint8_t(rng_state >> 24);
}

/// A source and a destination with 4096 B aligned bases (cudaHostAlloc's alignment) plus the asked offsets and canaries.
struct Bufs {
    std::vector<uint8_t> sbuf, dbuf;
    uint8_t *src = nullptr, *dst = nullptr, *dst_base = nullptr;
    size_t len = 0, doff = 0;
    void make(size_t n, size_t dst_off, size_t src_off) {
        len = n;
        doff = dst_off;
        sbuf.assign(n + src_off + 8192, 0);
        dbuf.assign(n + dst_off + 2 * kGuard + 8192, 0);
        uint8_t* sa = sbuf.data() + (4096 - (reinterpret_cast<uintptr_t>(sbuf.data()) & 4095u)) % 4096;
        uint8_t* da = dbuf.data() + (4096 - (reinterpret_cast<uintptr_t>(dbuf.data()) & 4095u)) % 4096;
        src = sa + src_off;
        // the destination starts at a 4096 B boundary + kGuard + dst_off: the guard area is in front of it
        dst_base = da;
        dst = da + kGuard + dst_off;
        for (size_t i = 0; i < n; ++i) src[i] = next_byte();
        std::memset(da, kCanary, kGuard + dst_off + n + kGuard);
        // the destination's own bytes start as the complement of the source: a skipped byte cannot pass the memcmp
        for (size_t i = 0; i < n; ++i) dst[i] = uint8_t(~src[i]);
    }
    bool ok() const {
        if (len && std::memcmp(dst, src, len) != 0) return false;
        for (size_t i = 0; i < kGuard + doff; ++i) if (dst_base[i] != kCanary) return false;
        for (size_t i = 0; i < kGuard; ++i) if (dst[len + i] != kCanary) return false;
        return true;
    }
};

std::string tag(const char* what, size_t n, size_t doff, size_t soff, int threads = 0, int nt = -1) {
    char b[160];
    std::snprintf(b, sizeof b, "%s len=%zu dst_off=%zu src_off=%zu threads=%d nt=%d", what, n, doff, soff, threads, nt);
    return b;
}
}  // namespace

int main(int argc, char** argv) {
    bool allow_no_avx2 = false;
    for (int i = 1; i < argc; ++i) if (std::strcmp(argv[i], "--allow-no-avx2") == 0) allow_no_avx2 = true;
    const bool avx2 = cpu_avx2_nt_ok();
    std::printf("copy_pool_test: cpu_avx2_nt_ok()=%d (STRATA_COPY_POOL_X64=%d)\n", int(avx2), int(STRATA_COPY_POOL_X64));

    // C0
    if (!avx2 && !allow_no_avx2) {
        std::printf("FAIL C0: this CPU / OS has no AVX2: the NT path cannot run here (pass --allow-no-avx2 to test memcpy only)\n");
        ++failures;
    }
    for (int n : {1, 2, 8}) {
        CopyPool a(n, true), b(n, false);
        check(a.non_temporal() == avx2, "C0 CopyPool(" + std::to_string(n) + ", true).non_temporal() == cpu_avx2_nt_ok()");
        check(!b.non_temporal(), "C0 CopyPool(" + std::to_string(n) + ", false).non_temporal() == false");
        check(a.threads() == n && b.threads() == n, "C0 threads()");
    }
    std::printf("C0 CopyPool(8, true).non_temporal()=%d\n", int(CopyPool(8, true).non_temporal()));

    // C1
    const size_t doffs[] = {0, 1, 7, 15, 16, 31, 32, 33, 47, 63};
    const size_t soffs[] = {0, 1, 13, 31, 32, 63};
    const size_t lens[] = {0, 1, 2, 15, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 129, 191, 255, 256, 257, 4095, 4096, 4097};
    Bufs B;
    long long c1 = 0;
    for (size_t doff : doffs)
        for (size_t soff : soffs)
            for (size_t n : lens) {
#if STRATA_COPY_POOL_X64
                if (avx2) {
                    B.make(n, doff, soff);
                    copy_bytes_nt_avx2(B.dst, B.src, n);
                    check(B.ok(), tag("C1 copy_bytes_nt_avx2", n, doff, soff));
                    ++c1;
                }
#endif
                for (int nt = 0; nt < 2; ++nt) {   // W245 S-1: nt 1 without AVX2 = the memcpy fallback, tested too
                    B.make(n, doff, soff);
                    copy_bytes_slice(B.dst, B.src, n, nt != 0);
                    check(B.ok(), tag("C1 copy_bytes_slice", n, doff, soff, 0, nt));
                    ++c1;
                }
            }
    for (size_t doff = 0; doff < 32; ++doff)
        for (size_t n = 0; n <= 128; ++n) {
            const size_t len = n == 128 ? 4097 : n;
            for (int nt = 0; nt < 2; ++nt) {
                B.make(len, doff, 5);
                copy_bytes_slice(B.dst, B.src, len, nt != 0);
                check(B.ok(), tag("C1b copy_bytes_slice", len, doff, 5, 0, nt));
                ++c1;
            }
        }
    std::printf("C1 alignment / size grid: %lld copies\n", c1);

    // C2
    std::vector<size_t> sizes;
    for (size_t n = 0; n < 128; ++n) sizes.push_back(n);
    for (size_t n : {size_t(4097), size_t(4) << 20, size_t(8980000), size_t(9416704), size_t(11665408)}) sizes.push_back(n);
    long long c2 = 0;
    for (int th : {1, 2, 4, 8, 16})
        for (int nt = 0; nt < 2; ++nt) {
            CopyPool pool(th, nt != 0);
            check(pool.non_temporal() == (nt != 0 && avx2), "C2 non_temporal()");
            for (size_t n : sizes)
                for (size_t soff : {size_t(0), size_t(4096), size_t(13), size_t(31)}) {
                    const size_t doff = soff == 13 ? 3 : 0;   // the engine's case (aligned dst) and one unaligned dst
                    if (n > 4097 && soff == 31) continue;    // keep the big sizes to 3 placements
                    B.make(n, doff, soff);
                    pool.copy(B.dst, B.src, n);
                    check(B.ok(), tag("C2 CopyPool", n, doff, soff, th, nt));
                    ++c2;
                }
        }
    std::printf("C2 CopyPool threads {1,2,4,8,16} x nt {0,1}: %lld copies (11,665,408 B included)\n", c2);

    // C3
    long long c3 = 0;
    for (int th : {4, 8}) {
        CopyPool pool(th, true);
        for (int i = 0; i < 64; ++i) {
            rng_state = 0x1234567ull + uint64_t(i) * 0x9E3779B97F4A7C15ull;
            const size_t n = (i % 3 == 0) ? 11665408 : (i % 3 == 1) ? (size_t(4) << 20) + size_t(i) : 9416704 - size_t(i) * 64;
            B.make(n, 0, size_t(i) % 7);
            pool.copy(B.dst, B.src, n);
            check(B.ok(), tag("C3 reuse", n, 0, size_t(i) % 7, th, int(pool.non_temporal())));
            ++c3;
        }
    }
    std::printf("C3 reuse: %lld copies on 2 pools\n", c3);

    // C4
    struct P { const char* v; int want; };
    const P cases[] = {{"1", 1}, {"2", 2}, {"8", 8}, {"9", 9}, {"10", 10}, {"16", 16}, {"0", -1}, {"17", -1}, {"99", -1},
                       {"-1", -1}, {"+1", -1}, {" 1", -1}, {"1 ", -1}, {"0x4", -1}, {"abc", -1}, {"", -1}, {"08", 8},
                       {"100000000000000000000", -1}};
    for (const auto& c : cases) check(parse_copy_threads(c.v) == c.want, std::string("C4 parse_copy_threads(\"") + c.v + "\")");
    check(parse_copy_threads(nullptr) == -1, "C4 parse_copy_threads(nullptr)");
    for (int i = 1; i <= 16; ++i) check(parse_copy_threads(std::to_string(i).c_str()) == i, "C4 1..16");

    // C5 (info)
    {
        const size_t n = 11665408;
        std::vector<uint8_t> s(n + 4096), d(n + 8192);
        for (size_t i = 0; i < s.size(); ++i) s[i] = uint8_t(i * 131u);
        uint8_t* da = d.data() + (4096 - (reinterpret_cast<uintptr_t>(d.data()) & 4095u)) % 4096;
        for (int th : {1, 8})
            for (int nt = 0; nt < 2; ++nt) {
                if (nt && !avx2) continue;
                CopyPool pool(th, nt != 0);
                std::vector<double> ms;
                for (int r = 0; r < 15; ++r) {
                    const auto t0 = std::chrono::steady_clock::now();
                    pool.copy(da, s.data(), n);
                    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                }
                std::sort(ms.begin(), ms.end());
                std::printf("C5 info: 11.12 MiB pageable -> pageable, threads=%d nt=%d: median %.3f ms (%.1f GB/s)\n", th,
                            int(pool.non_temporal()), ms[7], double(n) / (ms[7] * 1e6));
            }
        check(std::memcmp(da, s.data(), n) == 0, "C5 final copy equal");
    }

    std::printf("copy_pool_test: %lld checks, %d failures -> %s\n", checks, failures, failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
