// CPU contract tests: production admission/address helpers, no CUDA or model.
#include "strata/glm/dsa.hpp"
#include <algorithm>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <vector>
using namespace strata::glm;
static_assert(std::is_standard_layout<DsaCache>::value && std::is_trivially_copyable<DsaCache>::value,
              "DsaCache must remain a by-value CUDA/graph argument");
static void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }

// Independent full storage is the oracle. Symbolic identities expose any write
// destroying a still-needed row, including the full-write-before-pool ordering.
static bool address_case(int64_t p, int t, int64_t capacity, int undo = 0) {
    DsaCache c; c.cap = 131072; c.raw_cap = capacity;
    std::vector<int64_t> full(size_t(c.cap), -1), ring(size_t(capacity), -2);
    const int64_t first = std::max<int64_t>(0, p - 6) / 4 * 4;
    for (int64_t i = first; i < p; ++i) full[size_t(i)] = ring[size_t(dsa_raw_address(c, i))] = i * 4;
    auto append = [&](int64_t at, int count, int version) {
        for (int64_t i = at; i < at + count; ++i)
            full[size_t(i)] = ring[size_t(dsa_raw_address(c, i))] = i * 4 + version;
        for (int64_t end = at; end < at + count; ++end) {
            if ((end + 1) % 4) continue;
            for (int a = 0; a < 4; ++a) {
                const int64_t row = end - 3 + a;
                if (full[size_t(row)] != ring[size_t(dsa_raw_address(c, row))]) return false;
            }
        }
        return true;
    };
    if (!append(p, t, 1)) return false;
    const int64_t pos = p + t - undo;
    for (int64_t i = dsa_raw_tail_begin(pos); i < pos; ++i)
        if (full[size_t(i)] != ring[size_t(dsa_raw_address(c, i))]) return false;
    if (undo && !append(pos, 3, 2)) return false;
    // Reset position, but poison storage rather than clearing it. Every completed
    // pool must consist solely of this new sequence's writes, even with partial appends.
    std::fill(ring.begin(), ring.end(), -99);
    if (!append(0, 1, 3) || !append(1, 2, 3) || !append(3, 1, 3)) return false;
    return true;
}

int main() {
    try {
        constexpr int64_t context = 131072, R = 8256;
        auto layout = [=](int64_t r, int batch = 2048, int append = 2048) {
            return dsa_raw_layout(context, r, batch, append);
        };
        check(!layout(0).ring && layout(0).capacity == context, "OFF full");
        for (int64_t r : {-4, -1, 1, 3, 2048, 2052, 8255})
            check(!layout(r).ring && layout(r).capacity == context, "invalid/unsafe R fallback");
        check(layout(2056).ring && layout(2056).capacity == 2056, "minimum safe aligned R");
        check(layout(R).ring && layout(R).capacity == R, "8256 admitted");
        check(!layout(R, 2049).ring && !layout(R, 0).ring, "batch fallback");
        check(!layout(R, 2048, 8252).ring && !layout(R, 2048, 0).ring, "append fallback");
        check(layout(R, 2048, 8251).ring, "exact append bound");
        check(!layout(context).ring && layout(context).capacity == context, "context fits");
        check(!layout(context + 4).ring && layout(context + 4).capacity == context, "oversized request full");
        check(!dsa_raw_layout(4096, R, 4096, 4096).ring, "full even with large batch");
        check(dsa_raw_layout(4096, 8, 1, 3).ring, "small decode ring");
        DsaCache legacy; legacy.cap = context;
        for (int64_t p : {0, 8255, 8256, 8257, 65536, 131071})
            check(dsa_raw_address(legacy, p) == p, "legacy full address");
        DsaCache c; c.cap = context; c.raw_cap = R;
        check(dsa_raw_address(c, R - 1) == R - 1 && dsa_raw_address(c, R) == 0 &&
              dsa_raw_address(c, R + 1) == 1, "wrap boundary");
        check(dsa_raw_tail_begin(0) == 0 && dsa_raw_tail_begin(2) == 0 &&
              dsa_raw_tail_begin(7) == 4 && dsa_raw_tail_begin(8) == 4, "tail rollback boundary");
        std::set<int64_t> positions{0, 1, 2, 3, 8255, 8256, 8257, 16383, 16384, 65535, 65536};
        for (int k : {1, 2, 7}) for (int phase = 0; phase < 4; ++phase) positions.insert(R * k + phase);
        int cases = 0;
        for (auto p : positions) for (int t : {1, 2, 3, 32, 2048})
            for (int undo = 0; undo <= std::min(2, t - 1); ++undo) {
                check(address_case(p, t, layout(R).capacity, undo), "symbolic append/rollback/reset"); ++cases;
            }
        check(cases == 252, "108a case count");
        check(!address_case(1, 2048, 2048), "unsafe R=2048 counterexample must fail");
        for (int64_t safe : {int64_t(2056), R}) {
            check(address_case(65535, 2048, safe, 2), "minimum capacity rollback");
            c.raw_cap = safe;
            std::vector<int> seen(size_t(safe), -1);
            int generation = 0;
            // Exhaust phases: injectivity over the required append plus old raw
            // window (a stronger check than comparing modulo formula to itself).
            for (int64_t p = safe; p < 2 * safe; ++p) for (int t : {1, 2, 3, 32, 2048}) {
                ++generation;
                for (int64_t i = dsa_raw_tail_begin(p); i < p + t; ++i) {
                    const auto address = size_t(dsa_raw_address(c, i));
                    check(address < size_t(safe) && seen[address] != generation, "live-window alias");
                    seen[address] = generation;
                }
            }
        }
        std::printf("S5 host PASS: admission/boundaries, 252 append/rollback/reset cases, 51560 phase windows, R=2048 witness\n");
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "S5 host FAIL: %s\n", e.what()); return 1; }
}
