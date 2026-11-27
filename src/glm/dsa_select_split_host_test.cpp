// W219-A1 host test (CPU only): the 2-kernel exact DSA select (dsa_select_local_kernel + dsa_select_merge_kernel) against
// the 1-kernel dsa_select_kernel, both modelled step by step on the host: the 4 x 8-bit radix threshold, the gather of
// K > thr (in a shuffled order: on the GPU its positions come from atomicAdd), the equal keys by ascending index, the
// bitonic network of 512 slots and the 2,051 cells + n_sel.  Plus Lemma 3 directly: Top_512(candidates) == Top_512(row)
// under the order p < q <=> K(p) > K(q) || (K(p) == K(q) && p < q).  DESIGN: docs/notes/dec60design.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kPool = 4, kTopPools = 512, kSelCap = kTopPools * kPool + kPool - 1;

uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
float from_bits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
uint32_t order_key(float f) { const uint32_t u = bits(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }

struct Out {
    std::vector<int32_t> sel;
    int32_t n_sel = 0;
    bool operator==(const Out& o) const { return n_sel == o.n_sel && sel == o.sel; }
};

// one element of a select sequence: the raw score and its pool index
struct Elt { float v; int p; };

// radix threshold over `seq` exactly as the kernels: returns thr and the number of thr-equal keys to take
void radix(const std::vector<Elt>& seq, uint32_t& thr, uint32_t& need_eq) {
    uint32_t prefix = 0, need = kTopPools;
    for (int shift = 24; shift >= 0; shift -= 8) {
        uint32_t hist[256] = {};
        const uint32_t hi_mask = shift == 24 ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (const Elt& e : seq) {
            const uint32_t k = order_key(e.v);
            if ((k & hi_mask) == prefix) ++hist[(k >> shift) & 0xFFu];
        }
        uint32_t acc = 0;
        int b = 255;
        for (; b > 0; --b) {
            if (acc + hist[b] >= need) break;
            acc += hist[b];
        }
        need -= acc;
        prefix |= (uint32_t) b << shift;
    }
    thr = prefix;
    need_eq = need;
}

// dsa_select's rule on a sequence in ascending pool index: Top_512, then the shuffled slots, the bitonic sort, cells
Out finish(std::vector<Elt> seq, int64_t n_complete, int64_t pos, std::mt19937& rng) {
    const int n_top = (int) std::min<int64_t>(n_complete, kTopPools);
    std::vector<float> key(kTopPools, -std::numeric_limits<float>::infinity());
    std::vector<int> idx(kTopPools, 0x7FFFFFFF);
    if (n_complete <= kTopPools) {
        for (const Elt& e : seq) { key[(size_t) e.p] = e.v; idx[(size_t) e.p] = e.p; }
    } else {
        uint32_t thr = 0, need = 0;
        radix(seq, thr, need);
        std::vector<Elt> gt;
        for (const Elt& e : seq) if (order_key(e.v) > thr) gt.push_back(e);
        std::shuffle(gt.begin(), gt.end(), rng);               // atomicAdd positions: any order
        for (size_t i = 0; i < gt.size(); ++i) { key[i] = gt[i].v; idx[i] = gt[i].p; }
        const int n_eq = n_top - (int) gt.size();
        if ((uint32_t) n_eq != need) { std::printf("FAIL internal: n_eq %d != radix need %u\n", n_eq, need); std::exit(2); }
        int taken = 0;
        for (const Elt& e : seq) {
            if (taken >= n_eq) break;
            if (order_key(e.v) == thr) { key[gt.size() + taken] = e.v; idx[gt.size() + taken] = e.p; ++taken; }
        }
    }
    for (int size = 2; size <= kTopPools; size <<= 1)            // the bitonic network, the kernels' compare
        for (int stride = size >> 1; stride > 0; stride >>= 1)
            for (int i = 0; i < kTopPools; ++i) {
                const int j = i ^ stride;
                if (j <= i) continue;
                const bool desc = (i & size) == 0;
                const bool i_first = key[i] > key[j] || (key[i] == key[j] && idx[i] < idx[j]);
                if (desc != i_first) { std::swap(key[i], key[j]); std::swap(idx[i], idx[j]); }
            }
    Out o;
    o.sel.assign(kSelCap, -1);
    for (int i = 0; i < kSelCap; ++i) {
        int32_t cell = -1;
        if (i < n_top * kPool) cell = idx[i / kPool] * kPool + (i % kPool);
        else {
            const int k = i - n_top * kPool;
            const int64_t first = n_complete * kPool;
            if (k < kPool - 1 && first + k <= pos) cell = (int32_t) (first + k);
        }
        o.sel[(size_t) i] = cell;
    }
    o.n_sel = n_top * kPool + (int) (pos + 1 - n_complete * kPool);
    return o;
}

Out select_one(const std::vector<float>& sc, int64_t pos, std::mt19937& rng) {
    const int64_t n = (pos + 1) / kPool;
    std::vector<Elt> seq;
    for (int64_t p = 0; p < n; ++p) seq.push_back({sc[(size_t) p], (int) p});
    return finish(seq, n, pos, rng);
}

// K1 + K2: each chunk's Top_512 in ascending index (ordered compaction), then the same rule on the concatenation
Out select_split(const std::vector<float>& sc, int64_t pos, int chunk, std::mt19937& rng, std::vector<Elt>* cand_out) {
    const int64_t n = (pos + 1) / kPool;
    if (n <= chunk) return select_one(sc, pos, rng);             // K1 returns, K2 reads the row
    std::vector<Elt> cand;
    for (int64_t lo = 0; lo < n; lo += chunk) {
        const int64_t hi = std::min<int64_t>(lo + chunk, n);
        std::vector<Elt> part;
        for (int64_t p = lo; p < hi; ++p) part.push_back({sc[(size_t) p], (int) p});
        if (hi - lo <= kTopPools) { cand.insert(cand.end(), part.begin(), part.end()); continue; }
        uint32_t thr = 0, n_eq = 0;
        radix(part, thr, n_eq);
        uint32_t eq_seen = 0, kept = 0;
        for (const Elt& e : part) {
            const uint32_t k = order_key(e.v);
            const bool eq = k == thr;
            const bool take = k > thr || (eq && eq_seen < n_eq);
            eq_seen += eq;
            if (take) { cand.push_back(e); ++kept; }
        }
        if (kept != (uint32_t) kTopPools) { std::printf("FAIL internal: chunk kept %u\n", kept); std::exit(2); }
    }
    if (cand_out) *cand_out = cand;
    return finish(cand, n, pos, rng);
}

// Top_512 under the strict total order (an independent sort)
std::vector<int> top512(std::vector<Elt> seq) {
    std::sort(seq.begin(), seq.end(), [](const Elt& a, const Elt& b) {
        const uint32_t ka = order_key(a.v), kb = order_key(b.v);
        return ka > kb || (ka == kb && a.p < b.p);
    });
    std::vector<int> r;
    for (size_t i = 0; i < seq.size() && i < (size_t) kTopPools; ++i) r.push_back(seq[i].p);
    std::sort(r.begin(), r.end());
    return r;
}

enum Dist { Uniform, AllEqual, TieAtThreshold, TieAcrossChunks, SignedZeros, WithInf, Denormal, Increasing, Decreasing,
            OneChunkTop, FewValues, ReluLike, kDists };
const char* dist_name(int d) {
    static const char* n[] = {"uniform", "all_equal", "tie_at_threshold", "tie_across_chunks", "signed_zeros", "with_inf",
                              "denormal", "increasing", "decreasing", "one_chunk_top", "few_values", "relu_like"};
    return n[d];
}

std::vector<float> make(int d, int64_t n, int64_t max_pools, int chunk, std::mt19937& rng) {
    std::vector<float> sc((size_t) max_pools, std::numeric_limits<float>::infinity());   // beyond n: never read (+inf would win)
    std::uniform_real_distribution<float> u(-4.0f, 4.0f);
    std::uniform_int_distribution<int> small(0, 7);
    for (int64_t p = 0; p < n; ++p) {
        float v = u(rng);
        switch (d) {
        case AllEqual: v = 0.75f; break;
        case TieAtThreshold: v = (p % 3 == 0) ? 1.5f : u(rng); break;          // ~1/3 tie: the 512th falls in them
        case TieAcrossChunks: v = (p % chunk) >= chunk - 300 || (p % chunk) < 300 ? 2.0f : u(rng) - 3.0f; break;
        case SignedZeros: v = small(rng) < 4 ? (small(rng) & 1 ? 0.0f : -0.0f) : -std::fabs(u(rng)); break;
        case WithInf: v = small(rng) == 0 ? std::numeric_limits<float>::infinity()
                         : small(rng) == 1 ? -std::numeric_limits<float>::infinity() : u(rng); break;
        case Denormal: v = from_bits((uint32_t) (rng() & 0x007FFFFFu) | (small(rng) & 1 ? 0x80000000u : 0u)); break;
        case Increasing: v = (float) p * 1e-3f; break;
        case Decreasing: v = -(float) p * 1e-3f; break;
        case OneChunkTop: v = (p / chunk) == (n / chunk) / 2 ? 10.0f + u(rng) : u(rng); break;
        case FewValues: v = (float) small(rng) * 0.25f; break;
        case ReluLike: v = small(rng) < 3 ? 0.0f : std::fabs(u(rng)) * 1e-2f; break;
        default: break;
        }
        sc[(size_t) p] = v;
    }
    return sc;
}

int failures = 0;
long cases = 0;

void check(const std::vector<float>& sc, int64_t pos, int chunk, const std::string& what, std::mt19937& rng) {
    ++cases;
    std::vector<Elt> cand;
    const Out a = select_one(sc, pos, rng);
    const Out b = select_split(sc, pos, chunk, rng, &cand);
    const Out a2 = select_one(sc, pos, rng);                     // another gather order: Prop. 2 (order-free output)
    bool ok = a == b && a == a2;
    const int64_t n = (pos + 1) / kPool;
    if (ok && n > chunk) {                                       // Lemma 3 directly
        std::vector<Elt> all;
        for (int64_t p = 0; p < n; ++p) all.push_back({sc[(size_t) p], (int) p});
        ok = top512(all) == top512(cand);
    }
    if (!ok && failures++ < 20)
        std::printf("FAIL %s pos=%lld n=%lld chunk=%d\n", what.c_str(), (long long) pos, (long long) n, chunk);
}

}  // namespace

int main(int argc, char** argv) {
    const long random_cases = argc > 1 ? std::atol(argv[1]) : 100000;
    std::mt19937 rng(20261125u);
    const int64_t Ns[] = {1, 3, 511, 512, 513, 2047, 2048, 4095, 4096, 4097, 8191, 8192, 8193, 16385, 32768, 65535, 65536};
    const int chunks[] = {4096, 8192};
    long boundary = 0;
    for (int chunk : chunks)
        for (int64_t N : Ns)
            for (int d = 0; d < kDists; ++d)
                for (int64_t pos = 4 * N - 1; pos <= 4 * N + 2; ++pos) {
                    const int64_t max_pools = std::max<int64_t>(65536, N + 1);
                    const auto sc = make(d, N, max_pools, chunk, rng);
                    check(sc, pos, chunk, std::string("boundary ") + dist_name(d), rng);
                    ++boundary;
                }
    std::printf("boundary cases: %ld (N x 12 distributions x 4 positions x chunk 4096/8192)\n", boundary);
    const int any_chunk[] = {512, 1024, 4096, 8192};
    for (long c = 0; c < random_cases; ++c) {
        const int chunk = any_chunk[rng() % 4];
        const int d = (int) (rng() % kDists);
        const int64_t N = 1 + (int64_t) std::exp(std::uniform_real_distribution<double>(0.0, std::log(20000.0))(rng));
        const int64_t pos = 4 * N - 1 + (int64_t) (rng() % 4);
        const auto sc = make(d, N, N + 1, chunk, rng);
        check(sc, pos, chunk, std::string("random ") + dist_name(d), rng);
    }
    std::printf("random cases: %ld (N log-uniform 1..20000, chunk 512/1024/4096/8192)\n", random_cases);
    std::printf("%s: %ld cases, %d failures\n", failures ? "FAIL" : "PASS", cases, failures);
    return failures ? 1 : 0;
}
